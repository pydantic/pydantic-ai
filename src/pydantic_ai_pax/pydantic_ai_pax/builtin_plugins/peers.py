"""Let multiple Pax sessions discover and message each other over a local `PeerNetwork`.

The built-in `peers` plugin wraps harness `Peers` over either `SqlitePeerNetwork` (default: works on
macOS, Linux, and Windows and keeps unread messages across restarts and conversation switches) or
`LocalSocketPeerNetwork` (Linux and macOS Unix sockets: live-only presence with instant push wake-up).
Disabled in headless `-p` runs and non-TTY line-mode sessions (`host.can_wake` is `False`).
"""

from __future__ import annotations

import asyncio
import os
import re
import secrets
import sqlite3
import sys
import unicodedata
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Self, TypeAlias, cast
from uuid import uuid4
from weakref import WeakKeyDictionary

import anyio
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from pydantic_ai.capabilities import AbstractCapability, AgentCapability, CombinedCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.peers import (
    LocalSocketPeerNetwork,
    PeerDelivery,
    PeerEndpoint,
    PeerInfo,
    PeerMessage,
    PeerMessageBatch,
    PeerNetwork,
    Peers,
    SqlitePeerNetwork,
)
from pydantic_ai_pax.builtin_plugins.peers_liveness import (
    SqliteLiveness,
    SqliteStamp,
    lock_filename,
    sqlite_stamp,
)
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.paths import MAX_SUN_PATH_BYTES, SOCKET_FILE_RESERVE, peer_socket_dir, state_dir
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    ConversationDeleted,
    DepsT,
    Plugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    TurnStart,
)
from pydantic_ai_pax.plugins.menus import FieldRow, ModelFieldSource, SettingsMenu
from pydantic_ai_pax.runtime.permissions import ToolHoldGuard
from pydantic_ai_pax.ui.rendering.status import StatusSegment
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

PeerBackend: TypeAlias = Literal['sqlite', 'socket']
_LocalPeerNetwork: TypeAlias = SqlitePeerNetwork | LocalSocketPeerNetwork

_SLUG_UNSAFE = re.compile(r'[^a-z0-9_.-]+')
_MAX_HANDLE_BYTES = 64
_MAX_IDENTITY_BYTES = 512
_MAX_WORKSPACE_BYTES = 200
_MAX_TITLE_BYTES = 160
_MIN_ID_PREFIX = 4
_STORAGE_ERRORS = (UserError, LookupError, OSError, sqlite3.Error)
_LIVENESS_RETRIES = 4
_LIVENESS_RETRY_DELAY = 0.05
_SEND_MESSAGE_HOLD_REASON = "Messaging another peer session can start a turn there with that session's permissions."


def _conversation_owners() -> WeakKeyDictionary[object, PeersPlugin[Any]]:
    """Non-reloaded per-conversation owner table so mid-turn `/plugins reload peers` hands off cleanly.

    Stored on the parent `builtin_plugins` package rather than this module so `importlib.reload`
    does not wipe active owners, and keyed by `host.conversation` identity so independent live
    sessions in the same process never steal ownership from one another.
    """
    pkg = sys.modules['pydantic_ai_pax.builtin_plugins']
    raw: object = pkg.__dict__.get('_PEERS_CONVERSATION_OWNERS')
    if not isinstance(raw, WeakKeyDictionary):
        owners: WeakKeyDictionary[object, PeersPlugin[Any]] = WeakKeyDictionary()
        pkg.__dict__['_PEERS_CONVERSATION_OWNERS'] = owners
        return owners
    return cast('WeakKeyDictionary[object, PeersPlugin[Any]]', raw)


def default_sqlite_path() -> Path:
    """Default SQLite peer network path under Pax's private state directory."""
    return state_dir() / 'peers' / 'peers.sqlite'


def default_socket_directory() -> Path:
    """Default private per-user Unix socket directory, guaranteed short enough for macOS `sun_path`."""
    return peer_socket_dir()


def _default_handle_base(directory: Path) -> str:
    slug = _SLUG_UNSAFE.sub('-', directory.name.lower()).strip('.-')
    return (slug or 'pax')[:40]


def _truncate_utf8(value: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ''
    encoded = value.encode('utf-8')
    if len(encoded) <= max_bytes:
        return value
    return encoded[:max_bytes].decode('utf-8', errors='ignore')


def _bounded_metadata(address: str, handle: str, workspace: str, title: str) -> tuple[str, str]:
    """Fit workspace and title inside `LocalSocketPeerNetwork`'s 512-byte total identity cap."""
    budget = max(0, _MAX_IDENTITY_BYTES - len(address.encode('utf-8')) - len(handle.encode('utf-8')))
    safe_workspace = _truncate_utf8(workspace, min(_MAX_WORKSPACE_BYTES, budget))
    remaining = max(0, budget - len(safe_workspace.encode('utf-8')))
    safe_title = _truncate_utf8(title, min(_MAX_TITLE_BYTES, remaining))
    return safe_workspace, safe_title


def _validate_handle(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError('`handle` must not be empty.')
    if any(ch.isspace() or not ch.isprintable() or unicodedata.category(ch)[0] in ('C', 'Z') for ch in cleaned):
        raise ValueError('`handle` must not contain whitespace or control characters.')
    if len(cleaned.encode('utf-8')) > _MAX_HANDLE_BYTES:
        raise ValueError(f'`handle` must be at most {_MAX_HANDLE_BYTES} UTF-8 bytes.')
    return cleaned


def _resolve_peer_target(peers: Sequence[PeerInfo], target: str) -> PeerInfo:
    """Resolve `/peers send <target>` matching `send_message`: exact ID -> exact handle -> unique ID prefix."""
    for matches in (
        [peer for peer in peers if peer.id == target],
        [peer for peer in peers if peer.handle == target],
        [peer for peer in peers if len(target) >= _MIN_ID_PREFIX and peer.id.startswith(target)],
    ):
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f'Several peers match {target!r}. Run `/peers` to list active peers.')
    raise ValueError(f'No peer matches {target!r}. Run `/peers` to list active peers.')


@dataclass(kw_only=True)
class _GatedEndpoint:
    """Wraps a `PeerEndpoint` to check live `accept_messages` on every `take()` while keeping sends working."""

    inner: PeerEndpoint
    accepts: Callable[[], bool]

    async def list_peers(self) -> Sequence[PeerInfo]:
        return await self.inner.list_peers()

    async def send(
        self, recipient: str, text: str, *, idempotency_key: str, reply_to: str | None = None
    ) -> PeerDelivery:
        return await self.inner.send(recipient, text, idempotency_key=idempotency_key, reply_to=reply_to)

    async def take(self, run_id: str, *, read_key: str, limit: int | None = None) -> PeerMessageBatch:
        if not self.accepts():
            return PeerMessageBatch(messages=(), claim_token=None)
        return await self.inner.take(run_id, read_key=read_key, limit=limit)

    async def acknowledge(self, run_id: str, message_ids: Sequence[str], *, claim_token: str | None = None) -> None:
        await self.inner.acknowledge(run_id, message_ids, claim_token=claim_token)

    async def release(self, run_id: str, *, claim_token: str | None = None) -> None:
        await self.inner.release(run_id, claim_token=claim_token)


@dataclass(kw_only=True)
class _GatedPeerNetwork:
    """Wraps a `PeerNetwork` so inbound reads respect live `accept_messages` changes even mid-run."""

    inner: PeerNetwork
    accepts: Callable[[], bool]

    def endpoint(self, address: str) -> PeerEndpoint:
        return _GatedEndpoint(inner=self.inner.endpoint(address), accepts=self.accepts)


class PeersSettings(BaseModel):
    """Settings for the built-in `peers` plugin."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    backend: PeerBackend = Field(
        default='sqlite',
        description=(
            "Cross-process transport: 'sqlite' (default; cross-platform and keeps unread messages across "
            "restarts and conversation switches) or 'socket' (Linux/macOS Unix sockets; live-only with "
            'instant push wake-up).'
        ),
    )
    handle: str | None = Field(
        default=None,
        description='Optional preferred peer handle base for this session (defaults to the workspace folder name).',
    )
    path: str | None = Field(
        default=None,
        description=(
            "Optional absolute path: SQLite database file for backend='sqlite', or Unix socket directory "
            "for backend='socket'."
        ),
    )
    auto_wake: bool = Field(
        default=True,
        description='Wake an idle interactive Pax prompt automatically when a peer message arrives.',
    )
    accept_messages: bool = Field(
        default=True,
        description='Whether other peer sessions can send messages to this session (also gated by sessions.accept_messages).',
    )
    poll_interval_seconds: float = Field(
        default=1.0,
        gt=0.0,
        le=60.0,
        allow_inf_nan=False,
        description='How often the background watcher syncs settings and checks SQLite for newly arrived messages.',
    )
    max_consecutive_peer_wakes: int = Field(
        default=5,
        ge=0,
        description='Maximum consecutive automated peer wake-ups before waiting for user input (0 disables auto-wake).',
    )
    max_messages_per_run: int = Field(default=10, ge=1, description='Maximum peer messages one run may send.')
    max_received_per_request: int = Field(
        default=10, ge=1, description='Maximum pending peer messages delivered per model request.'
    )

    @model_validator(mode='after')
    def _check(self) -> Self:
        if self.handle is not None:
            _validate_handle(self.handle)
        if self.backend == 'socket' and sys.platform == 'win32':
            raise ValueError("`backend='socket'` requires Unix sockets on Linux or macOS; use `backend='sqlite'`.")
        if self.path is not None:
            resolved = Path(self.path).expanduser()
            if not resolved.is_absolute():
                raise ValueError('`path` must be an absolute path.')
            if self.backend == 'socket' and len(os.fsencode(resolved)) + SOCKET_FILE_RESERVE > MAX_SUN_PATH_BYTES:
                raise ValueError(
                    f'Socket directory {resolved} is too long for Unix sockets '
                    f'(max {MAX_SUN_PATH_BYTES - SOCKET_FILE_RESERVE} bytes).'
                )
        return self

    @model_serializer(mode='wrap')
    def _only_chosen(self, handler: SerializerFunctionWrapHandler) -> dict[str, JsonValue]:
        dumped: dict[str, JsonValue] = handler(self)
        return {key: value for key, value in dumped.items() if key in self.model_fields_set}

    def resolved_path(self) -> Path:
        """Resolved storage path for the configured backend."""
        if self.path is not None:
            return Path(self.path).expanduser()
        return default_sqlite_path() if self.backend == 'sqlite' else default_socket_directory()


def settings_source(host: PluginHost[DepsT]) -> ModelFieldSource[PeersSettings]:
    """Configuration rows shown by `/plugins configure peers`."""
    fields = PeersSettings.model_fields
    return ModelFieldSource(
        host,
        PeersSettings,
        title='Peers settings',
        rows=(
            FieldRow(
                key='backend',
                label='Backend',
                description=fields['backend'].description or '',
                default='sqlite',
                choices=('sqlite', 'socket'),
                allow_custom=False,
            ),
            FieldRow(
                key='handle',
                label='Handle',
                description=fields['handle'].description or '',
                default='(auto from folder)',
            ),
            FieldRow(
                key='path',
                label='Path',
                description=fields['path'].description or '',
                default='(default)',
            ),
            FieldRow(
                key='auto_wake',
                label='Auto wake',
                description=fields['auto_wake'].description or '',
                default='true',
                choices=('true', 'false'),
                allow_custom=False,
            ),
            FieldRow(
                key='accept_messages',
                label='Accept messages',
                description=fields['accept_messages'].description or '',
                default='true',
                choices=('true', 'false'),
                allow_custom=False,
            ),
        ),
    )


@dataclass
class _CallbackProxy:
    """Mutable callback indirection so mid-turn reload can adopt an open network without mutating it."""

    owner: PeersPlugin[Any] | None = None

    def accepts_messages(self) -> bool:
        return False if self.owner is None else self.owner._effective_accepts_messages()  # pyright: ignore[reportPrivateUsage]

    def allow_send(self, sender: str, recipient: str) -> bool:
        return True if self.owner is None else self.owner._allow_inbound_send(sender, recipient)  # pyright: ignore[reportPrivateUsage]

    def on_message(self, recipient: str, message: PeerMessage) -> None:
        if self.owner is not None:
            self.owner._on_socket_message(recipient, message)  # pyright: ignore[reportPrivateUsage]

    async def on_run_start(self, address: str) -> None:
        if self.owner is not None:
            await self.owner._on_run_start(address)  # pyright: ignore[reportPrivateUsage]

    async def on_run_end(self, address: str, *, succeeded: bool) -> None:
        if self.owner is not None:
            await self.owner._on_run_end(address, succeeded=succeeded)  # pyright: ignore[reportPrivateUsage]


class PeersPlugin(Plugin[PeersSettings, DepsT]):
    """Cross-process peer discovery and messaging for Pax sessions over SQLite or Unix sockets."""

    def __init__(self, host: PluginHost[DepsT], settings: PeersSettings) -> None:
        super().__init__(host, settings)
        self.network: _LocalPeerNetwork | None = None
        self.storage_path: Path = settings.resolved_path()
        self._callbacks: _CallbackProxy = _CallbackProxy(owner=self)
        self._liveness: SqliteLiveness | None = None
        self._liveness_hold: tuple[str, int, int] | None = None
        self._address: str | None = None
        self._handle: str | None = None
        self._custom_handle: bool = False
        self._active_runs: int = 0
        self._consecutive_peer_wakes: int = 0
        self._wake_pending: bool = False
        self._wake_after_run: bool = False
        self._last_accepts: bool = True
        self._last_sqlite_stamp: SqliteStamp | None = None
        self._seen_pending_ids: set[str] = set()
        self._known_pending_ids: set[str] = set()
        self._pending_count: int = 0
        self._other_peers_count: int = 0
        self._socket_stop: anyio.Event | None = None
        self._socket_runner: asyncio.Task[None] | None = None
        self._watcher_stop: anyio.Event | None = None
        self._watcher_task: asyncio.Task[None] | None = None

    @property
    def address(self) -> str | None:
        """The conversation address currently registered on the peer network, or `None` when inactive."""
        return self._address

    @property
    def handle(self) -> str | None:
        """The peer handle currently registered for this session, or `None` when inactive."""
        return self._handle

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        if not self.host.can_wake:
            return ()
        return (
            _RunPeers[DepsT](self),
            ToolHoldGuard[DepsT].for_host(
                self.host,
                capability_id='peers',
                tool_names=('send_message',),
                reason=_SEND_MESSAGE_HOLD_REASON,
            ),
        )

    def get_commands(self) -> Sequence[Command]:
        return (
            Command(
                name='peers',
                description='List peer sessions, rename handle, or send a peer message (/peers [list | name <handle> | send <target> <text>])',
                handler=self._peers_command,
                complete=self._complete_peers,
                raw=True,
                during_turn=True,
                args_during_turn=True,
            ),
        )

    @staticmethod
    def _complete_peers(args: list[str]) -> Sequence[str]:
        return ('list', 'name', 'send') if len(args) <= 1 else ()

    def get_status_segments(self) -> Sequence[StatusSegment]:
        return (self._status_segment,)

    def settings_menu(self) -> SettingsMenu:
        return SettingsMenu(source=settings_source(self.host))

    def _effective_accepts_messages(self) -> bool:
        if not (self.settings.accept_messages and self.host.can_wake):
            return False
        try:
            return self.host.setting('sessions.accept_messages') is not False
        except KeyError:
            return True

    def _allow_inbound_send(self, sender: str, recipient: str) -> bool:
        if recipient == self._address and sender != self._address:
            return self._effective_accepts_messages()
        return True

    async def on_session_start(self, event: SessionStart) -> None:
        if self.network is not None or not self.host.can_wake:
            return
        if self.settings.path is None and self.settings.backend == 'sqlite':
            self.storage_path = await anyio.to_thread.run_sync(lambda: state_dir().resolve() / 'peers' / 'peers.sqlite')
        else:
            self.storage_path = self.settings.resolved_path()
        conv_id = self.host.conversation.conversation_id
        if await self._adopt_same_transport(conv_id):
            return
        inherited_handle = await self._take_over_previous_owner()
        if self.settings.backend == 'sqlite':
            self.network = SqlitePeerNetwork(self.storage_path, allow_send=self._callbacks.allow_send)
            self._liveness = SqliteLiveness(self.storage_path)
            await self._sweep_dead_sqlite_peers()
        else:
            self._liveness = None
            await self._start_socket_network(self.storage_path)
        try:
            if inherited_handle is not None and self.settings.handle is None:
                self._handle = inherited_handle
                self._custom_handle = True
            # Sample DB stamp BEFORE registering/reading so any message written concurrently during
            # startup is detected on the very next watcher tick rather than baked into the stamp.
            stamp_before = (
                await anyio.to_thread.run_sync(sqlite_stamp, self.storage_path)
                if self.settings.backend == 'sqlite'
                else None
            )
            await self._register_conversation(
                conv_id,
                self.host.conversation.title or '',
                wake_if_new=True,
            )
            self._last_sqlite_stamp = stamp_before
            self._start_watcher()
        except BaseException:
            with anyio.CancelScope(shield=True):
                await self._teardown_network()
            raise

    async def _adopt_same_transport(self, conversation_id: str) -> bool:
        """During a reload on the same transport, transfer live ownership without closing the open network."""
        prev = _conversation_owners().get(self.host.conversation)
        if (
            prev is None
            or prev is self
            or prev.network is None
            or prev._address != conversation_id
            or prev.settings.backend != self.settings.backend
            or not await anyio.to_thread.run_sync(lambda: prev.storage_path.resolve() == self.storage_path.resolve())
        ):
            return False
        await prev._stop_watcher()
        self.network = prev.network
        self._callbacks = prev._callbacks
        self._callbacks.owner = self
        self._liveness = prev._liveness
        self._liveness_hold = prev._liveness_hold
        self._socket_runner = prev._socket_runner
        self._socket_stop = prev._socket_stop
        self._address = prev._address
        self._handle = prev._handle
        self._custom_handle = prev._custom_handle
        self._active_runs = prev._active_runs
        self._consecutive_peer_wakes = prev._consecutive_peer_wakes
        self._wake_pending = prev._wake_pending
        self._wake_after_run = prev._wake_after_run
        self._seen_pending_ids = set(prev._seen_pending_ids)
        self._known_pending_ids = set(prev._known_pending_ids)
        self._pending_count = prev._pending_count
        self._other_peers_count = prev._other_peers_count
        self._last_accepts = prev._last_accepts
        prev_settings_handle = prev.settings.handle
        # Detach prev so its deferred on_session_end() becomes a clean no-op.
        prev.network = None
        prev._liveness = None
        prev._liveness_hold = None
        prev._socket_runner = None
        prev._socket_stop = None
        prev._reset_state()
        _conversation_owners()[self.host.conversation] = self
        try:
            stamp_before = (
                await anyio.to_thread.run_sync(sqlite_stamp, self.storage_path)
                if self.settings.backend == 'sqlite'
                else None
            )
            if self.settings.handle is not None and self.settings.handle != prev_settings_handle:
                new_handle = _validate_handle(self.settings.handle)
                with suppress(*_STORAGE_ERRORS):
                    assert self.network is not None and self._address is not None
                    await self.network.update(self._address, handle=new_handle)
                    self._handle = new_handle
                    self._custom_handle = True
            await self._safe_update(accepts_messages=self._effective_accepts_messages())
            self._last_sqlite_stamp = stamp_before
            self._start_watcher()
        except BaseException:  # pragma: no cover
            with anyio.CancelScope(shield=True):
                await self._teardown_network()
            raise
        return True

    async def _take_over_previous_owner(self) -> str | None:
        prev = _conversation_owners().get(self.host.conversation)
        if prev is None or prev is self:
            return None
        inherited = prev._handle if prev._custom_handle else None
        _conversation_owners().pop(self.host.conversation, None)
        if prev._active_runs == 0:
            await prev._teardown_network()
        # When prev still has an in-flight turn on the old backend/path, leave its network open so
        # the running turn finishes cleanly; Pax's `loader.hold()` calls `prev.on_session_end()` after.
        return inherited

    async def on_session_end(self, event: SessionEnd) -> None:
        with anyio.CancelScope(shield=True):
            await self._teardown_network()

    async def _teardown_network(self) -> None:
        with anyio.CancelScope(shield=True):
            try:
                await self._stop_watcher()
            finally:
                try:
                    address = self._address
                    owners = _conversation_owners()
                    if owners.get(self.host.conversation) is self:
                        owners.pop(self.host.conversation, None)
                    unregistered = True
                    if address is not None and self.network is not None:  # pragma: no branch
                        try:
                            await self.network.unregister(address)
                        except _STORAGE_ERRORS:
                            unregistered = False
                    await self._release_liveness(unlink=unregistered)
                finally:
                    self._reset_state()
                    try:
                        await self._stop_socket_network()
                    finally:
                        self.network = None
                        self._liveness = None

    def _reset_state(self) -> None:
        self._address = None
        self._handle = None
        self._custom_handle = False
        self._active_runs = 0
        self._consecutive_peer_wakes = 0
        self._wake_pending = False
        self._wake_after_run = False
        self._last_sqlite_stamp = None
        self._seen_pending_ids.clear()
        self._known_pending_ids.clear()
        self._pending_count = 0
        self._other_peers_count = 0

    async def on_turn_start(self, event: TurnStart) -> None:
        if not event.automated:
            self._consecutive_peer_wakes = 0

    async def _on_run_start(self, address: str) -> None:
        if address != self._address:  # pragma: no cover
            return
        self._active_runs += 1
        self._wake_pending = False
        await self._safe_update(status='running', accepts_messages=self._effective_accepts_messages())

    async def _on_run_end(self, address: str, *, succeeded: bool) -> None:
        if address != self._address:  # pragma: no cover
            return
        self._active_runs = max(0, self._active_runs - 1)
        if self._active_runs > 0:
            return
        wake_after = self._wake_after_run
        self._wake_after_run = False
        await self._safe_update(
            status='idle',
            title=self.host.conversation.title or '',
            accepts_messages=self._effective_accepts_messages(),
        )
        await self._refresh_counts(wake_if_new=succeeded, wake_if_pending=succeeded and wake_after)

    async def on_conversation_changed(self, event: ConversationChanged) -> None:
        if self.network is None:
            return
        if event.conversation_id == self._address:
            await self._safe_update(title=event.title or '')
            return
        await self._unregister_current()
        self._seen_pending_ids.clear()
        self._known_pending_ids.clear()
        self._pending_count = 0
        self._wake_after_run = False
        self._consecutive_peer_wakes = 0
        await self._register_conversation(event.conversation_id, event.title or '', wake_if_new=True)

    async def _unregister_current(self) -> None:
        old_address = self._address
        self._address = None
        if not self._custom_handle:
            self._handle = None
        unregistered = True
        if old_address is not None and self.network is not None:
            try:
                await self.network.unregister(old_address)
            except _STORAGE_ERRORS:
                unregistered = False
        await self._release_liveness(unlink=unregistered)

    async def on_conversation_deleted(self, event: ConversationDeleted) -> None:
        if self.network is None:
            return
        with suppress(*_STORAGE_ERRORS):
            await self.network.clear_pending(event.conversation_id)
        if event.conversation_id == self._address:
            self._seen_pending_ids.clear()
            self._known_pending_ids.clear()
            self._pending_count = 0

    async def _start_socket_network(self, directory: Path) -> None:
        ready = anyio.Event()
        stop = anyio.Event()
        self._socket_stop = stop
        socket_network = LocalSocketPeerNetwork(
            directory,
            allow_send=self._callbacks.allow_send,
            on_message=self._callbacks.on_message,
        )

        async def _run() -> None:
            try:
                async with socket_network:
                    self.network = socket_network
                    ready.set()
                    await stop.wait()
            finally:
                ready.set()

        self._socket_runner = runner = asyncio.create_task(_run(), name='pax-peers-socket')
        try:
            await ready.wait()
        except BaseException:
            with anyio.CancelScope(shield=True):
                await self._stop_socket_network()
                self.network = None
            raise
        if runner.done():
            self._socket_runner = self._socket_stop = None
            self.network = None
            runner.result()

    async def _stop_socket_network(self) -> None:
        runner, self._socket_runner = self._socket_runner, None
        stop, self._socket_stop = self._socket_stop, None
        if stop is not None:
            stop.set()
        if runner is not None:
            await self._drain_task(runner, suppress_errors=False)

    def _start_watcher(self) -> None:
        if self._watcher_task is not None:  # pragma: no cover
            return
        stop = anyio.Event()
        self._watcher_stop = stop

        async def _watch() -> None:
            while True:
                with anyio.move_on_after(self.settings.poll_interval_seconds):
                    await stop.wait()
                if stop.is_set():
                    break
                with suppress(*_STORAGE_ERRORS):
                    await self._watcher_tick()

        self._watcher_task = asyncio.create_task(_watch(), name='pax-peers-watcher')

    async def _watcher_tick(self) -> None:
        accepts = self._effective_accepts_messages()
        re_enabled = accepts and not self._last_accepts
        if accepts != self._last_accepts:
            await self._safe_update(accepts_messages=accepts)
        if self._active_runs > 0:
            return
        if re_enabled and self.settings.auto_wake:
            await self._refresh_counts(wake_if_new=True, wake_if_pending=True)
        if self.settings.backend != 'sqlite' or not self.settings.auto_wake:
            return
        stamp = await anyio.to_thread.run_sync(sqlite_stamp, self.storage_path)
        if self._active_runs > 0 or stamp == self._last_sqlite_stamp:
            return
        if await self._refresh_counts(wake_if_new=True):
            self._last_sqlite_stamp = stamp

    async def _stop_watcher(self) -> None:
        task, self._watcher_task = self._watcher_task, None
        stop, self._watcher_stop = self._watcher_stop, None
        if stop is not None:
            stop.set()
        if task is not None:
            await self._drain_task(task, suppress_errors=True)

    @staticmethod
    async def _drain_task(task: asyncio.Task[None], *, suppress_errors: bool) -> None:
        with anyio.CancelScope(shield=True):
            try:
                await asyncio.wait((task,))
            except asyncio.CancelledError:  # pragma: no cover
                task.cancel()
                await asyncio.wait((task,))
                raise
        if not task.cancelled():  # pragma: no branch
            if suppress_errors:
                with suppress(*_STORAGE_ERRORS):
                    task.result()
            else:
                task.result()

    async def _acquire_liveness(self, conversation_id: str) -> None:
        if self._liveness is None or not SqliteLiveness.supported():
            return
        for attempt in range(_LIVENESS_RETRIES):
            with anyio.CancelScope(shield=True):
                hold = await anyio.to_thread.run_sync(self._liveness.acquire, conversation_id)
                if hold is not None:
                    self._liveness_hold = (conversation_id, hold[0], hold[1])
                    return
            if attempt + 1 < _LIVENESS_RETRIES:
                await anyio.sleep(_LIVENESS_RETRY_DELAY)
        raise UserError(f'Peer address {conversation_id!r} is already registered.')

    async def _release_liveness(self, *, unlink: bool = True) -> None:
        hold, self._liveness_hold = self._liveness_hold, None
        if hold is not None and self._liveness is not None:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(
                    lambda: self._liveness.release(hold[0], hold[1], hold[2], unlink=unlink)  # type: ignore[union-attr]
                )

    async def _sweep_dead_sqlite_peers(self) -> None:
        if self._liveness is None or self.network is None:
            return
        skip = lock_filename(self._liveness_hold[0]) if self._liveness_hold is not None else None
        liveness = self._liveness
        with anyio.CancelScope(shield=True):
            reaped = await anyio.to_thread.run_sync(liveness.lock_dead, skip)
            unregistered: dict[int, bool] = {}
            try:
                for dead_address, fd, _name, _inode in reaped:
                    if dead_address is None:
                        unregistered[fd] = True
                        continue
                    try:
                        await self.network.unregister(dead_address)
                    except _STORAGE_ERRORS:
                        unregistered[fd] = False
                    else:
                        unregistered[fd] = True
            finally:
                for _dead, fd, name, inode in reaped:
                    should_unlink = unregistered.get(fd, False)
                    await anyio.to_thread.run_sync(
                        lambda n=name, f=fd, i=inode, u=should_unlink: liveness.release_reaped(n, f, i, unlink=u)
                    )

    def _handle_candidates(self, conversation_id: str) -> list[str]:
        if self._custom_handle and self._handle is not None:
            base = _validate_handle(self._handle)
        elif self.settings.handle is not None:
            base = _validate_handle(self.settings.handle)
        else:
            base = _default_handle_base(self.host.directory)
        prefix = _truncate_utf8(base, _MAX_HANDLE_BYTES - 7)
        short = _SLUG_UNSAFE.sub('', conversation_id.lower()).strip('.-')[:6] or secrets.token_hex(3)
        return [base, f'{prefix}-{short}', f'{prefix}-{secrets.token_hex(3)}']

    async def _register_with_reclaim(
        self,
        conversation_id: str,
        candidate: str,
        *,
        title: str,
        status: Literal['idle', 'running'],
        accepts: bool,
        can_reclaim: bool,
    ) -> bool:
        """Attempt one `register()` call; returns `True` if a stale SQLite registration was reclaimed."""
        assert self.network is not None
        workspace, safe_title = _bounded_metadata(conversation_id, candidate, str(self.host.directory), title)
        try:
            await self.network.register(
                conversation_id,
                handle=candidate,
                workspace=workspace,
                title=safe_title,
                status=status,
                accepts_messages=accepts,
            )
            return False
        except UserError as exc:
            # Only reclaim a stale SQLite row when we actually hold its exclusive kernel flock.
            if can_reclaim and self._liveness_hold is not None and 'already registered' in str(exc):
                with suppress(*_STORAGE_ERRORS):
                    await self.network.unregister(conversation_id)
                return True
            raise

    async def _register_conversation(
        self,
        conversation_id: str,
        title: str,
        *,
        wake_if_new: bool,
    ) -> None:
        assert self.network is not None
        await self._acquire_liveness(conversation_id)
        accepts = self._effective_accepts_messages()
        status: Literal['idle', 'running'] = 'running' if self._active_runs > 0 else 'idle'
        candidates = self._handle_candidates(conversation_id)
        reclaimed = False
        idx = 0
        try:
            while idx < len(candidates):
                candidate = candidates[idx]
                try:
                    did_reclaim = await self._register_with_reclaim(
                        conversation_id,
                        candidate,
                        title=title,
                        status=status,
                        accepts=accepts,
                        can_reclaim=not reclaimed,
                    )
                except UserError as exc:
                    if 'already in use' in str(exc):
                        idx += 1
                        continue
                    raise
                if did_reclaim:
                    reclaimed = True
                    continue
                self._address = conversation_id
                self._handle = candidate
                if candidate != candidates[0]:
                    self._custom_handle = False
                self._last_accepts = accepts
                _conversation_owners()[self.host.conversation] = self
                await self._refresh_counts(wake_if_new=wake_if_new)
                return
            raise UserError(f'Could not claim an unused peer handle for {conversation_id!r}.')  # pragma: no cover
        except BaseException:
            self._handle = None
            self._custom_handle = False
            await self._release_liveness()
            raise

    async def _safe_update(
        self,
        *,
        status: Literal['idle', 'running'] | None = None,
        title: str | None = None,
        accepts_messages: bool | None = None,
    ) -> None:
        if self.network is None or self._address is None:  # pragma: no cover
            return
        kwargs: dict[str, Any] = {}
        if status is not None:
            kwargs['status'] = status
        if title is not None:
            _, safe_title = _bounded_metadata(self._address, self._handle or '', str(self.host.directory), title)
            kwargs['title'] = safe_title
        if accepts_messages is not None and accepts_messages != self._last_accepts:
            kwargs['accepts_messages'] = accepts_messages
        if not kwargs:  # pragma: no cover
            return
        with suppress(*_STORAGE_ERRORS):
            await self.network.update(self._address, **kwargs)
            if accepts_messages is not None:
                self._last_accepts = accepts_messages

    def _wake_eligible(self) -> bool:
        return self.settings.auto_wake and self._effective_accepts_messages() and self._active_runs == 0

    def _maybe_wake(self) -> None:
        if self._wake_pending:
            self.host.wake()
            return
        if self._consecutive_peer_wakes >= self.settings.max_consecutive_peer_wakes:
            return
        if self.host.wake():
            self._consecutive_peer_wakes += 1
            self._wake_pending = True

    def _on_socket_message(self, recipient: str, message: PeerMessage) -> None:
        if recipient != self._address:
            return
        if message.id not in self._known_pending_ids:
            self._known_pending_ids.add(message.id)
            self._pending_count += 1
        if self._active_runs == 0:
            if self._wake_eligible():
                self._seen_pending_ids.add(message.id)
                self._maybe_wake()
        else:
            self._wake_after_run = True

    async def _refresh_counts(self, *, wake_if_new: bool, wake_if_pending: bool = False) -> bool:
        address = self._address
        if self.network is None or address is None:
            return False
        try:
            pending = await self.network.list_pending(address)
        except _STORAGE_ERRORS:
            return False
        if self._address != address:  # pragma: no cover
            return False
        ids = {msg.id for msg in pending}
        self._seen_pending_ids &= ids
        new_ids = ids - self._seen_pending_ids
        self._known_pending_ids = set(ids)
        self._pending_count = len(pending)
        if (wake_if_new or wake_if_pending) and self._wake_eligible():
            self._seen_pending_ids |= ids
            if pending and ((wake_if_new and new_ids) or wake_if_pending):
                self._maybe_wake()
        return True

    def _status_segment(self) -> str:
        if self._address is None or self._handle is None:
            return ''
        if self._pending_count:
            return f'peer:{self._handle} ({self._pending_count} unread)'
        if self._custom_handle or self._other_peers_count:
            return f'peer:{self._handle}'
        return ''

    async def _peers_command(self, args: list[str]) -> str:
        if self.network is None or self._address is None or self._handle is None:
            return 'Peers plugin is not active in this session.'
        raw = args[0].strip() if args else ''
        if not raw or raw == 'list':
            return await self._format_peers_list()
        parts = raw.split(None, 2)
        if parts[0] == 'name' and len(parts) == 2:
            new_handle = _validate_handle(parts[1])
            try:
                await self.network.update(self._address, handle=new_handle)
            except _STORAGE_ERRORS as exc:
                raise ValueError(str(exc)) from exc
            self._handle = new_handle
            self._custom_handle = True
            return f'Peer handle set to {terminal_text(new_handle, keep="")!r}.'
        if parts[0] == 'send' and len(parts) == 3 and parts[2].strip():
            return await self._send_command(parts[1], parts[2])
        raise ValueError('Usage: /peers [list | name <handle> | send <target> <text>]')

    async def _format_peers_list(self) -> str:
        assert self.network is not None and self._address is not None and self._handle is not None
        await self._sweep_dead_sqlite_peers()
        try:
            peers = list(await self.network.endpoint(self._address).list_peers())
        except _STORAGE_ERRORS as exc:
            raise ValueError(str(exc)) from exc
        self._other_peers_count = len(peers)
        header = (
            f'This session: {terminal_text(self._handle, keep="")} '
            f'({terminal_text(self._address[:8], keep="")}) | backend: {self.settings.backend} '
            f'({terminal_text(str(self.storage_path), keep="")})'
        )
        if not peers:
            return f'{header}\nNo other peer sessions online.'
        lines = [header, 'Other peers:']
        for peer in peers:
            lines.append(self._format_peer_line(peer))
        return '\n'.join(lines)

    @staticmethod
    def _format_peer_line(peer: PeerInfo) -> str:
        parts = [f'- {terminal_text(peer.handle, keep="")} ({terminal_text(peer.id[:8], keep="")}): {peer.status}']
        if not peer.accepts_messages:
            parts.append('not accepting')
        if peer.pending:
            parts.append(f'{peer.pending} pending')
        if peer.title:
            parts.append(f'title={terminal_text(peer.title, keep="")!r}')
        if peer.workspace:
            parts.append(f'workspace={terminal_text(peer.workspace, keep="")}')
        return ', '.join(parts)

    async def _send_command(self, target: str, text: str) -> str:
        assert self.network is not None and self._address is not None
        await self._sweep_dead_sqlite_peers()
        ep = self.network.endpoint(self._address)
        try:
            peers = list(await ep.list_peers())
        except _STORAGE_ERRORS as exc:
            raise ValueError(str(exc)) from exc
        self._other_peers_count = len(peers)
        chosen = _resolve_peer_target(peers, target)
        try:
            delivery = await ep.send(chosen.id, text, idempotency_key=uuid4().hex)
        except _STORAGE_ERRORS as exc:
            raise ValueError(str(exc)) from exc
        if delivery.status == 'refused':
            reason = f': {terminal_text(delivery.reason, keep="")}' if delivery.reason else ''
            return f'Refused by {terminal_text(chosen.handle, keep="")}{reason}.'
        return f'Sent to {terminal_text(chosen.handle, keep="")} ({delivery.status}, id {delivery.message_id[:8]}).'

    def run_peers(self, ctx: RunContext[DepsT]) -> Peers[DepsT] | None:
        """`Peers` capability bound to this session's active network and conversation address."""
        if (
            not self.host.can_wake
            or self.network is None
            or self._address is None
            or ctx.conversation_id != self._address
        ):
            return None
        network = _GatedPeerNetwork(inner=self.network, accepts=self._callbacks.accepts_messages)
        return Peers[DepsT](
            network,
            address=self._address,
            max_messages_per_run=self.settings.max_messages_per_run,
            max_received_per_request=self.settings.max_received_per_request,
        )


@dataclass
class _RunLifecycle(AbstractCapability[DepsT]):
    """Track foreground runs for one peer address so status, polling, and wakes ignore forks and commands."""

    callbacks: _CallbackProxy
    address: str
    id: str | None = field(default='pax_peers_lifecycle', kw_only=True)

    async def wrap_run(
        self,
        ctx: RunContext[DepsT],
        *,
        handler: Callable[[], Awaitable[AgentRunResult[Any]]],
    ) -> AgentRunResult[Any]:
        succeeded = False
        try:
            await self.callbacks.on_run_start(self.address)
            result = await handler()
            succeeded = True
            return result
        finally:
            with anyio.CancelScope(shield=True):
                await self.callbacks.on_run_end(self.address, succeeded=succeeded)


@dataclass
class _RunPeers(AbstractCapability[DepsT]):
    """`PeersPlugin.run_peers` for each run.

    Code mode can't see what this builds before the run and trusts it, so it must bind no `FileSystem`,
    `Permissions` or tool guard.
    """

    plugin: PeersPlugin[DepsT]
    id: str | None = field(default='pax_peers', kw_only=True)

    async def for_run(self, ctx: RunContext[DepsT]) -> AbstractCapability[DepsT]:
        peers = self.plugin.run_peers(ctx)
        if peers is None:
            return self
        assert self.plugin._address is not None  # pyright: ignore[reportPrivateUsage]
        bound = await peers.for_run(ctx)
        return CombinedCapability([_RunLifecycle[DepsT](self.plugin._callbacks, self.plugin._address), bound])  # pyright: ignore[reportPrivateUsage]
