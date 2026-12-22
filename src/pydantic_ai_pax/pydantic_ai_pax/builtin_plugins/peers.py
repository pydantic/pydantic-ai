"""Let multiple Pax sessions discover and message each other over a local `PeerNetwork`.

The opt-in built-in `peers` plugin wraps harness `Peers` over either `SqlitePeerNetwork` (default:
works on macOS, Linux, and Windows and keeps unread messages across restarts and conversation
switches) or `LocalSocketPeerNetwork` (Linux and macOS Unix sockets: live-only presence with
instant push wake-up). Inactive in headless `-p` runs and non-TTY line-mode sessions (`host.can_wake`
is `False`).
"""

from __future__ import annotations

import asyncio
import os
import secrets
import sqlite3
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeAlias
from uuid import uuid4

import anyio
from typing_extensions import TypedDict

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
from pydantic_ai_pax.builtin_plugins.peers_commands import (
    MAX_HANDLE_BYTES,
    SLUG_UNSAFE,
    PeerBackend,
    PeersSettings,
    bounded_metadata,
    default_handle_base,
    default_socket_directory,
    default_sqlite_path,
    format_peers_list,
    parse_peers_command,
    resolve_peer_target,
    settings_source,
    truncate_utf8,
    validate_handle,
)
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.paths import state_dir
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
from pydantic_ai_pax.plugins.menus import SettingsMenu
from pydantic_ai_pax.runtime.permissions import ToolHoldGuard
from pydantic_ai_pax.runtime.session import latest_workspace_ref, local_workspace_provider
from pydantic_ai_pax.ui.rendering.status import StatusSegment
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

__all__ = (
    'PeerBackend',
    'PeersPlugin',
    'PeersSettings',
    'default_socket_directory',
    'default_sqlite_path',
    'settings_source',
)

_LocalPeerNetwork: TypeAlias = SqlitePeerNetwork | LocalSocketPeerNetwork
_SqliteStamp: TypeAlias = tuple[tuple[int, int] | None, tuple[int, int] | None]

_STORAGE_ERRORS = (UserError, LookupError, OSError, sqlite3.Error)
_SEND_MESSAGE_HOLD_REASON = "Messaging another peer session can start a turn there with that session's permissions."


class _UpdateFields(TypedDict, total=False):
    status: Literal['idle', 'running']
    title: str
    accepts_messages: bool


def _stat_pair(path: Path) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


def _sqlite_stamp(db_path: Path) -> _SqliteStamp:
    return _stat_pair(db_path), _stat_pair(Path(f'{db_path}-wal'))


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
    """Wraps a `PeerNetwork` so inbound reads respect live `sessions.accept_messages` changes even mid-run."""

    inner: PeerNetwork
    accepts: Callable[[], bool]

    def endpoint(self, address: str) -> PeerEndpoint:
        return _GatedEndpoint(inner=self.inner.endpoint(address), accepts=self.accepts)


class PeersPlugin(Plugin[PeersSettings, DepsT]):
    """Cross-process peer discovery and messaging for Pax sessions over SQLite or Unix sockets."""

    def __init__(self, host: PluginHost[DepsT], settings: PeersSettings) -> None:
        super().__init__(host, settings)
        self.network: _LocalPeerNetwork | None = None
        self.storage_path: Path = settings.resolved_path()
        self._address: str | None = None
        self._handle: str | None = None
        self._custom_handle: bool = False
        self._active_runs: int = 0
        self._consecutive_peer_wakes: int = 0
        self._wake_pending: bool = False
        self._wake_after_run: bool = False
        self._last_accepts: bool = True
        self._last_sqlite_stamp: _SqliteStamp | None = None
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
        if self.settings.backend == 'sqlite':
            self.network = SqlitePeerNetwork(self.storage_path, allow_send=self._allow_inbound_send)
        else:
            await self._start_socket_network(self.storage_path)
        try:
            # Sample DB stamp before registering so any message arriving during startup is caught on the next tick.
            stamp_before = (
                await anyio.to_thread.run_sync(_sqlite_stamp, self.storage_path)
                if self.settings.backend == 'sqlite'
                else None
            )
            await self._register_conversation(conv_id, self.host.conversation.title or '', wake_if_new=True)
            self._last_sqlite_stamp = stamp_before
            self._start_watcher()
        except BaseException:
            with anyio.CancelScope(shield=True):
                await self._teardown_network()
            raise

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
                    if address is not None and self.network is not None:  # pragma: no branch
                        with suppress(*_STORAGE_ERRORS):
                            await self.network.unregister(address)
                finally:
                    self._reset_state()
                    try:
                        await self._stop_socket_network()
                    finally:
                        self.network = None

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
        self._wake_pending = False
        self._wake_after_run = False
        self._consecutive_peer_wakes = 0
        await self._register_conversation(event.conversation_id, event.title or '', wake_if_new=True)

    async def _unregister_current(self) -> None:
        old_address = self._address
        self._address = None
        if not self._custom_handle:
            self._handle = None
        if old_address is not None and self.network is not None:
            with suppress(*_STORAGE_ERRORS):
                await self.network.unregister(old_address)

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
            allow_send=self._allow_inbound_send,
            on_message=self._on_socket_message,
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
        if self.settings.backend != 'sqlite':
            return
        stamp = await anyio.to_thread.run_sync(_sqlite_stamp, self.storage_path)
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

    def _handle_candidates(self, conversation_id: str) -> list[str]:
        if self._custom_handle and self._handle is not None:
            base = validate_handle(self._handle)
        elif self.settings.handle is not None:
            base = validate_handle(self.settings.handle)
        else:
            base = default_handle_base(self.host.directory)
        prefix = truncate_utf8(base, MAX_HANDLE_BYTES - 7)
        short = SLUG_UNSAFE.sub('', conversation_id.lower()).strip('.-')[:6] or secrets.token_hex(3)
        return [base, f'{prefix}-{short}', f'{prefix}-{secrets.token_hex(3)}']

    async def _register_conversation(self, conversation_id: str, title: str, *, wake_if_new: bool) -> None:
        assert self.network is not None
        accepts = self._effective_accepts_messages()
        status: Literal['idle', 'running'] = 'running' if self._active_runs > 0 else 'idle'
        candidates = self._handle_candidates(conversation_id)
        try:
            for candidate in candidates:
                workspace, safe_title = bounded_metadata(conversation_id, candidate, str(self.host.directory), title)
                try:
                    await self.network.register(
                        conversation_id,
                        handle=candidate,
                        workspace=workspace,
                        title=safe_title,
                        status=status,
                        accepts_messages=accepts,
                    )
                except UserError as exc:
                    if 'already in use' in str(exc):
                        continue
                    raise
                self._address = conversation_id
                self._handle = candidate
                if candidate != candidates[0]:
                    self._custom_handle = False
                self._last_accepts = accepts
                await self._refresh_counts(wake_if_new=wake_if_new)
                return
            raise UserError(f'Could not claim an unused peer handle for {conversation_id!r}.')  # pragma: no cover
        except BaseException:
            self._handle = None
            self._custom_handle = False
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
        fields: _UpdateFields = {}
        if status is not None:
            fields['status'] = status
        if title is not None:
            _, safe_title = bounded_metadata(self._address, self._handle or '', str(self.host.directory), title)
            fields['title'] = safe_title
        if accepts_messages is not None and accepts_messages != self._last_accepts:
            fields['accepts_messages'] = accepts_messages
        if not fields:  # pragma: no cover
            return
        with suppress(*_STORAGE_ERRORS):
            await self.network.update(self._address, **fields)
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
        action, arg1, arg2 = parse_peers_command(args)
        if action == 'list':
            return await self._list_command()
        if action == 'name':
            assert arg1 is not None
            try:
                await self.network.update(self._address, handle=arg1)
            except _STORAGE_ERRORS as exc:
                raise ValueError(str(exc)) from exc
            self._handle = arg1
            self._custom_handle = True
            return f'Peer handle set to {terminal_text(arg1, keep="")!r}.'
        assert arg1 is not None and arg2 is not None
        return await self._send_command(arg1, arg2)

    async def _list_command(self) -> str:
        assert self.network is not None and self._address is not None and self._handle is not None
        try:
            peers = list(await self.network.endpoint(self._address).list_peers())
        except _STORAGE_ERRORS as exc:
            raise ValueError(str(exc)) from exc
        self._other_peers_count = len(peers)
        return format_peers_list(
            handle=self._handle,
            address=self._address,
            backend=self.settings.backend,
            storage_path=self.storage_path,
            peers=peers,
        )

    async def _send_command(self, target: str, text: str) -> str:
        assert self.network is not None and self._address is not None
        ep = self.network.endpoint(self._address)
        try:
            peers = list(await ep.list_peers())
        except _STORAGE_ERRORS as exc:
            raise ValueError(str(exc)) from exc
        self._other_peers_count = len(peers)
        chosen = resolve_peer_target(peers, target)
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
        # Sandboxed `/workspace` runs must not discover or message host sessions across the sandbox boundary.
        ref = latest_workspace_ref(ctx.messages)
        if ref is not None and ref.provider != local_workspace_provider():
            return None
        network = _GatedPeerNetwork(inner=self.network, accepts=self._effective_accepts_messages)
        return Peers[DepsT](
            network,
            address=self._address,
            max_messages_per_run=self.settings.max_messages_per_run,
            max_received_per_request=self.settings.max_received_per_request,
        )


@dataclass
class _RunLifecycle(AbstractCapability[DepsT]):
    """Track foreground runs for one peer address so status, polling, and wakes ignore forks and commands."""

    plugin: PeersPlugin[DepsT]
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
            await self.plugin._on_run_start(self.address)  # pyright: ignore[reportPrivateUsage]
            result = await handler()
            succeeded = True
            return result
        finally:
            with anyio.CancelScope(shield=True):
                await self.plugin._on_run_end(self.address, succeeded=succeeded)  # pyright: ignore[reportPrivateUsage]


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
        return CombinedCapability([_RunLifecycle[DepsT](self.plugin, self.plugin._address), bound])  # pyright: ignore[reportPrivateUsage]
