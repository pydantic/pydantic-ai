"""Let multiple Pax sessions discover and message each other over a local `PeerNetwork`.

The opt-in built-in `peers` plugin wraps harness `Peers` over either `SqlitePeerNetwork` (default:
works on macOS, Linux, and Windows and keeps unread messages across restarts and conversation
switches) or `LocalSocketPeerNetwork` (Linux and macOS Unix sockets: live-only presence with
instant push wake-up). Inactive in headless `-p` runs, non-TTY line-mode sessions (`host.can_wake`
is `False`), and sandboxed `/workspace` conversations.
"""

from __future__ import annotations

import asyncio
import glob
import hashlib
import os
import secrets
import sqlite3
import sys
from collections.abc import Awaitable, Callable, Sequence

if sys.platform != 'win32':
    import fcntl
else:
    # Windows-only stdlib module for byte-range file locking.
    import msvcrt  # pragma: no cover
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeAlias
from uuid import uuid4

import anyio
from typing_extensions import TypedDict

from pydantic_ai.capabilities import AbstractCapability, AgentCapability, CombinedCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage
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


def _dir_mtime_ns(path: Path) -> int | None:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


def _peer_lock_path(db_path: Path, address: str) -> Path:
    digest = hashlib.sha256(address.encode('utf-8')).hexdigest()[:16]
    return db_path.parent / f'{db_path.name}.{digest}.lock'


def _storage_protected_globs(path: Path, backend: PeerBackend) -> tuple[str, ...]:
    forms = tuple(dict.fromkeys(glob.escape(str(form)) for form in (path.absolute(), path.resolve())))
    return tuple(f'{form}*' for form in forms) if backend == 'sqlite' else forms


def _try_acquire_windows_lock(
    lock_path: Path, *, create: bool, locking: Callable[[int, int, int], None], lk_nblck: int
) -> int | None:
    """Acquire a non-blocking exclusive byte lock on `lock_path` using Windows `msvcrt.locking`."""
    flags = os.O_RDWR | (os.O_CREAT if create else 0)
    try:
        fd = os.open(lock_path, flags, 0o600)
    except OSError:
        return None
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        locking(fd, lk_nblck, 1)
    except OSError:
        os.close(fd)
        return None
    return fd


def _release_windows_lock(fd: int, lock_path: Path, *, locking: Callable[[int, int, int], None], lk_unlck: int) -> None:
    """Unlock, close, and unlink `lock_path` (Windows requires closing before unlink)."""
    try:
        with suppress(OSError):
            os.lseek(fd, 0, os.SEEK_SET)
            locking(fd, lk_unlck, 1)
    finally:
        with suppress(OSError):
            os.close(fd)
        with suppress(OSError):
            os.unlink(lock_path)


def _try_acquire_lock(lock_path: Path, *, create: bool) -> int | None:
    """Acquire a non-blocking exclusive OS file lock on `lock_path` (POSIX flock or Windows msvcrt)."""
    # Windows branch is covered on POSIX via `_try_acquire_windows_lock`.
    if sys.platform == 'win32':  # pragma: no cover
        return _try_acquire_windows_lock(lock_path, create=create, locking=msvcrt.locking, lk_nblck=msvcrt.LK_NBLCK)
    flags = os.O_RDWR | (os.O_CREAT if create else 0) | os.O_NOFOLLOW
    for _ in range(2):
        try:
            fd = os.open(lock_path, flags, 0o600)
        except OSError:
            return None
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return None
        try:
            # Verify the locked fd still matches the directory entry in case another peer unlinked it concurrently.
            if os.fstat(fd).st_ino == os.lstat(lock_path).st_ino:  # pragma: no branch
                return fd
        except OSError:  # pragma: no cover
            pass
        # Only reached if the lock file was unlinked or replaced between open and lstat.
        os.close(fd)  # pragma: no cover
    # Only reached if the lock file was replaced on both attempts.
    return None  # pragma: no cover


def _release_lock(fd: int, lock_path: Path) -> None:
    """Release and remove `lock_path` safely for the current OS."""
    # Windows branch is covered on POSIX via `_release_windows_lock`.
    if sys.platform == 'win32':  # pragma: no cover
        _release_windows_lock(fd, lock_path, locking=msvcrt.locking, lk_unlck=msvcrt.LK_UNLCK)
        return
    try:
        with suppress(OSError):
            os.unlink(lock_path)
    finally:
        with suppress(OSError):
            os.close(fd)


@dataclass(kw_only=True)
class _GatedEndpoint:
    """Wraps a `PeerEndpoint` to check live `accept_messages` on `take()` and reap dead peers on `list_peers()`."""

    inner: PeerEndpoint
    accepts: Callable[[], bool]
    reap: Callable[[Sequence[PeerInfo]], Awaitable[list[PeerInfo]]] | None = None

    async def list_peers(self) -> Sequence[PeerInfo]:
        peers = await self.inner.list_peers()
        return await self.reap(peers) if self.reap is not None else peers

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
    reap: Callable[[Sequence[PeerInfo]], Awaitable[list[PeerInfo]]] | None = None

    def endpoint(self, address: str) -> PeerEndpoint:
        return _GatedEndpoint(inner=self.inner.endpoint(address), accepts=self.accepts, reap=self.reap)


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
        self._last_socket_mtime: int | None = None
        self._seen_pending_ids: set[str] = set()
        self._known_pending_ids: set[str] = set()
        self._pending_count: int = 0
        self._other_peers_count: int = 0
        self._lock_fd: int | None = None
        self._lock_path: Path | None = None
        self._protected_globs: tuple[str, ...] = ()
        self._reg_lock: anyio.Lock = anyio.Lock()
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

    @property
    def protected_globs(self) -> tuple[str, ...]:
        """Protected path globs for this plugin's resolved peer storage location."""
        return self._protected_globs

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

    def _is_sandboxed(self, messages: Sequence[ModelMessage] | None = None) -> bool:
        """Whether the conversation is attached to a remote/sandboxed `/workspace` provider."""
        source = self.host.conversation.messages if messages is None else messages
        ref = latest_workspace_ref(source)
        return ref is not None and ref.provider != local_workspace_provider()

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
        self._protected_globs = await anyio.to_thread.run_sync(
            _storage_protected_globs, self.storage_path, self.settings.backend
        )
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
            if self.settings.backend == 'socket':
                self._last_socket_mtime = await anyio.to_thread.run_sync(_dir_mtime_ns, self.storage_path)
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
                    await self._unregister_current()
                finally:
                    self._reset_state()
                    try:
                        await self._stop_socket_network()
                    finally:
                        self.network = None

    def _clear_conversation_state(self) -> None:
        self._seen_pending_ids.clear()
        self._known_pending_ids.clear()
        self._pending_count = 0
        self._wake_pending = False
        self._wake_after_run = False
        self._consecutive_peer_wakes = 0

    def _reset_state(self) -> None:
        self._address = None
        self._handle = None
        self._custom_handle = False
        self._active_runs = 0
        self._last_sqlite_stamp = None
        self._last_socket_mtime = None
        self._other_peers_count = 0
        self._clear_conversation_state()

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
        if self._is_sandboxed():
            await self._unregister_current()
            self._clear_conversation_state()
            return
        if event.conversation_id == self._address:
            await self._safe_update(title=event.title or '')
            return
        await self._unregister_current()
        self._clear_conversation_state()
        await self._register_conversation(event.conversation_id, event.title or '', wake_if_new=True)

    async def _release_own_lock(self) -> None:
        fd, self._lock_fd = self._lock_fd, None
        lock_path, self._lock_path = self._lock_path, None
        if fd is not None and lock_path is not None:
            await anyio.to_thread.run_sync(_release_lock, fd, lock_path)

    async def _unregister_current(self) -> None:
        async with self._reg_lock:
            old_address = self._address
            self._address = None
            if not self._custom_handle:
                self._handle = None
            try:
                if old_address is not None and self.network is not None:
                    with suppress(*_STORAGE_ERRORS):
                        await self.network.unregister(old_address)
            finally:
                await self._release_own_lock()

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

    async def _poll_backend(self) -> None:
        if self.settings.backend == 'socket':
            mtime = await anyio.to_thread.run_sync(_dir_mtime_ns, self.storage_path)
            if mtime != self._last_socket_mtime:
                self._last_socket_mtime = mtime
                await self._refresh_other_peers()
            return
        stamp = await anyio.to_thread.run_sync(_sqlite_stamp, self.storage_path)
        # Skip if a foreground run started while statting the database.
        if self._active_runs > 0:  # pragma: no cover
            return
        if stamp == self._last_sqlite_stamp:
            if self._other_peers_count > 0:
                await self._refresh_other_peers()
            return
        if await self._refresh_counts(wake_if_new=True):
            self._last_sqlite_stamp = stamp

    async def _watcher_tick(self) -> None:
        if self._is_sandboxed():
            if self._address is not None:
                await self._unregister_current()
                self._clear_conversation_state()
            return
        if self._address is None and not await self._register_conversation(
            self.host.conversation.conversation_id, self.host.conversation.title or '', wake_if_new=True
        ):
            return
        accepts = self._effective_accepts_messages()
        re_enabled = accepts and not self._last_accepts
        if accepts != self._last_accepts:
            await self._safe_update(accepts_messages=accepts)
        if self._active_runs > 0:
            return
        if re_enabled and self.settings.auto_wake:
            await self._refresh_counts(wake_if_new=True, wake_if_pending=True)
        await self._poll_backend()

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

    async def _reap_dead_peers(self, peers: Sequence[PeerInfo]) -> list[PeerInfo]:
        if self.settings.backend != 'sqlite' or self.network is None:
            return list(peers)
        live: list[PeerInfo] = []
        for peer in peers:
            lock_path = _peer_lock_path(self.storage_path, peer.id)
            fd = await anyio.to_thread.run_sync(lambda lp=lock_path: _try_acquire_lock(lp, create=False))
            if fd is None:
                live.append(peer)
                continue
            try:
                with suppress(*_STORAGE_ERRORS):
                    await self.network.unregister(peer.id)
            finally:
                await anyio.to_thread.run_sync(_release_lock, fd, lock_path)
        return live

    async def _live_peers(self, address: str) -> list[PeerInfo]:
        assert self.network is not None
        peers = await self.network.endpoint(address).list_peers()
        return await self._reap_dead_peers(peers)

    async def _refresh_other_peers(self) -> None:
        address = self._address
        if self.network is None or address is None:  # pragma: no cover
            return
        with suppress(*_STORAGE_ERRORS):
            live = await self._live_peers(address)
            if self._address == address:  # pragma: no branch
                self._other_peers_count = len(live)

    async def _acquire_sqlite_lock(self, conversation_id: str) -> bool:
        """Initialize the SQLite DB, reap dead peers, and claim the per-address OS file lock."""
        await self._live_peers(conversation_id)
        lock_path = _peer_lock_path(self.storage_path, conversation_id)
        fd = await anyio.to_thread.run_sync(lambda: _try_acquire_lock(lock_path, create=True))
        if fd is None:
            return False
        self._lock_fd = fd
        self._lock_path = lock_path
        return True

    async def _register_with_handle(
        self,
        conversation_id: str,
        candidate: str,
        title: str,
        status: Literal['idle', 'running'],
        accepts: bool,
    ) -> Literal['ok', 'handle_taken', 'address_busy']:
        assert self.network is not None
        workspace, safe_title = bounded_metadata(conversation_id, candidate, str(self.host.directory), title)
        retried = False
        while True:
            try:
                await self.network.register(
                    conversation_id,
                    handle=candidate,
                    workspace=workspace,
                    title=safe_title,
                    status=status,
                    accepts_messages=accepts,
                )
                return 'ok'
            except UserError as exc:
                message = str(exc)
                if 'already in use' in message:
                    return 'handle_taken'
                if 'already registered' in message:
                    if not retried and self.settings.backend == 'sqlite' and self._lock_fd is not None:
                        retried = True
                        await self.network.unregister(conversation_id)
                        continue
                    return 'address_busy'
                raise

    async def _register_conversation(self, conversation_id: str, title: str, *, wake_if_new: bool) -> bool:
        async with self._reg_lock:
            if self.network is None or self._is_sandboxed():
                return False
            # Guard against a concurrent `_ensure_registered` call winning the lock first.
            if self._address == conversation_id:  # pragma: no cover
                return True
            if self.settings.backend == 'sqlite' and not await self._acquire_sqlite_lock(conversation_id):
                return False
            accepts = self._effective_accepts_messages()
            status: Literal['idle', 'running'] = 'running' if self._active_runs > 0 else 'idle'
            candidates = self._handle_candidates(conversation_id)
            try:
                for candidate in candidates:
                    outcome = await self._register_with_handle(conversation_id, candidate, title, status, accepts)
                    if outcome == 'handle_taken':
                        continue
                    if outcome == 'address_busy':
                        await self._release_own_lock()
                        return False
                    self._address = conversation_id
                    self._handle = candidate
                    if candidate != candidates[0]:
                        self._custom_handle = False
                    self._last_accepts = accepts
                    await self._refresh_counts(wake_if_new=wake_if_new)
                    return True
                raise UserError(f'Could not claim an unused peer handle for {conversation_id!r}.')  # pragma: no cover
            except BaseException:
                self._handle = None
                self._custom_handle = False
                await self._release_own_lock()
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
        return (
            self._address is not None
            and not self._is_sandboxed()
            and self.settings.auto_wake
            and self._effective_accepts_messages()
            and self._active_runs == 0
        )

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
            live_peers = await self._live_peers(address)
        except _STORAGE_ERRORS:
            return False
        if self._address != address:  # pragma: no cover
            return False
        ids = {msg.id for msg in pending}
        self._seen_pending_ids &= ids
        new_ids = ids - self._seen_pending_ids
        self._known_pending_ids = set(ids)
        self._pending_count = len(pending)
        self._other_peers_count = len(live_peers)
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

    async def _ensure_registered(self, conversation_id: str | None = None, *, wake_if_new: bool = False) -> None:
        if self.network is None or self._address is not None or self._is_sandboxed():
            return
        conv_id = self.host.conversation.conversation_id
        if conversation_id is not None and conversation_id != conv_id:
            return
        with suppress(*_STORAGE_ERRORS):
            await self._register_conversation(conv_id, self.host.conversation.title or '', wake_if_new=wake_if_new)

    async def _peers_command(self, args: list[str]) -> str:
        await self._ensure_registered()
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
            peers = await self._live_peers(self._address)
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
            peers = await self._live_peers(self._address)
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
            or self._is_sandboxed(ctx.messages)
        ):
            return None
        reap = self._reap_dead_peers if self.settings.backend == 'sqlite' else None
        network = _GatedPeerNetwork(inner=self.network, accepts=self._effective_accepts_messages, reap=reap)
        return Peers[DepsT](
            network,
            address=self._address,
            max_messages_per_run=self.settings.max_messages_per_run,
            max_received_per_request=self.settings.max_received_per_request,
        )

    async def track_run(
        self, address: str, handler: Callable[[], Awaitable[AgentRunResult[Any]]]
    ) -> AgentRunResult[Any]:
        """Track a foreground run's lifecycle so status, polling, and wakes ignore forks and commands."""
        succeeded = False
        try:
            await self._on_run_start(address)
            result = await handler()
            succeeded = True
            return result
        finally:
            with anyio.CancelScope(shield=True):
                await self._on_run_end(address, succeeded=succeeded)

    async def bind_run(self, ctx: RunContext[DepsT]) -> AbstractCapability[DepsT] | None:
        """Bind `Peers` plus foreground run lifecycle tracking for `ctx`, or `None` when inactive/sandboxed."""
        if self._is_sandboxed(ctx.messages):
            if self._address is not None:
                await self._unregister_current()
                self._clear_conversation_state()
            return None
        await self._ensure_registered(ctx.conversation_id)
        peers = self.run_peers(ctx)
        if peers is None:
            return None
        assert self._address is not None
        bound = await peers.for_run(ctx)
        return CombinedCapability([_RunLifecycle[DepsT](self, self._address), bound])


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
        return await self.plugin.track_run(self.address, handler)


@dataclass
class _RunPeers(AbstractCapability[DepsT]):
    """`PeersPlugin.run_peers` for each run.

    Code mode can't see what this builds before the run and trusts it, so it must bind no `FileSystem`,
    `Permissions` or tool guard.
    """

    plugin: PeersPlugin[DepsT]
    id: str | None = field(default='pax_peers', kw_only=True)

    async def for_run(self, ctx: RunContext[DepsT]) -> AbstractCapability[DepsT]:
        bound = await self.plugin.bind_run(ctx)
        return self if bound is None else bound
