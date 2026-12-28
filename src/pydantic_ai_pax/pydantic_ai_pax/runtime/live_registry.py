"""Private process discovery and typed, same-UID Unix control frames.

The discovery file contains only process identity and socket path. A `hello` carries fresh sessions, and a `send`
delivers a peer message to one; requests are bounded at 64 KiB and replies at 1 MiB, with explicit errors for
oversized session data.
"""

import asyncio
import ctypes
import os
import secrets
import socket
import stat
import struct
import sys
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, overload

from anyio import CancelScope, to_thread
from pydantic import Field, TypeAdapter, ValidationError

from pydantic_ai import _utils
from pydantic_ai_pax.config.private_files import write_private
from pydantic_ai_pax.paths import state_dir
from pydantic_ai_pax.plugins import LiveSession, MessageDelivery

ProtocolVersion = Literal[1]
_PROTOCOL: ProtocolVersion = 1
_MAX_REQUEST = 65_536
_MAX_REPLY = 1_048_576
_TIMEOUT = 0.5
LiveStatus = Literal['idle', 'running', 'waiting']


@dataclass(frozen=True, kw_only=True)
class LiveEntry:
    """One session in a process's live listing."""

    id: str
    name: str
    conversation_id: str
    title: str
    workspace: str
    model: str
    status: LiveStatus
    waiting_for: str | None = None
    status_since: datetime | None = None
    queued: int | None = None
    """How many inputs wait for the running turn or command to end; `None` from a build that does not report it."""


@dataclass(frozen=True, kw_only=True)
class SessionStatusEntry:
    """One session in `pax sessions --json`; kept apart from `LiveEntry` so the control frame can change freely."""

    id: str
    name: str
    conversation_id: str
    title: str
    workspace: str
    model: str
    status: LiveStatus
    waiting_for: str | None
    status_since: datetime | None
    queued: int | None

    @classmethod
    def from_live(cls, entry: LiveEntry) -> 'SessionStatusEntry':
        """The public fields of one live entry."""
        return cls(
            id=entry.id,
            name=entry.name,
            conversation_id=entry.conversation_id,
            title=entry.title,
            workspace=entry.workspace,
            model=entry.model,
            status=entry.status,
            waiting_for=entry.waiting_for,
            status_since=entry.status_since,
            queued=entry.queued,
        )


@dataclass(frozen=True, kw_only=True)
class SessionsStatus:
    """What `pax sessions --json` prints: every live session this user can reach, read without a terminal."""

    version: Literal[1] = 1
    """Raised only when a field is removed or changes meaning; new fields keep it."""
    sessions: list[SessionStatusEntry]

    def dump_json(self) -> str:
        """The record as one line of JSON."""
        return _STATUS.dump_json(self).decode()


_STATUS = TypeAdapter(SessionsStatus)


@dataclass(frozen=True, kw_only=True)
class LiveRecord:
    """Static private discovery record."""

    pid: int
    instance: str
    socket: str


@dataclass(frozen=True, kw_only=True)
class LiveProcess(LiveRecord):
    """A verified process and its current sessions."""

    sessions: list[LiveEntry]


@dataclass(frozen=True, kw_only=True)
class HelloRequest:
    """Request the current process identity and sessions."""

    op: Literal['hello'] = 'hello'
    protocol: ProtocolVersion = _PROTOCOL


@dataclass(frozen=True, kw_only=True)
class Hello:
    """Current process identity and live sessions."""

    op: Literal['hello_reply']
    instance: str
    protocol: ProtocolVersion = _PROTOCOL
    sessions: list[LiveEntry]


@dataclass(frozen=True, kw_only=True)
class SendRequest:
    """Send a live session a message, which its model reads as the words of the peer `sender`, never the user's."""

    op: Literal['send'] = 'send'
    protocol: ProtocolVersion = _PROTOCOL
    session: str
    """The session's `LiveEntry.id` or `conversation_id`."""
    text: str
    sender: Annotated[str, Field(min_length=1, max_length=64)]
    """The name the message is shown as from."""
    steer: bool = False
    """Deliver it at the running turn's next model request, not when the turn would end."""


@dataclass(frozen=True, kw_only=True)
class SendReply:
    """How the session took a message, and its status after taking it."""

    op: Literal['send_reply']
    delivered: MessageDelivery
    status: LiveStatus
    waiting_for: str | None = None


@dataclass(frozen=True, kw_only=True)
class ControlError:
    """A typed control-protocol failure."""

    op: Literal['error']
    error: Literal['unsupported', 'response_too_large', 'not_found', 'refused']
    message: str


Frame = Annotated[HelloRequest | Hello | SendRequest | SendReply | ControlError, Field(discriminator='op')]
_FRAME: TypeAdapter[Frame] = TypeAdapter(Frame)
_RECORD = TypeAdapter(LiveRecord)


class ControlProtocolError(RuntimeError):
    """The peer returned a typed control-protocol error."""


class ResponseTooLargeError(ControlProtocolError):
    """The process has more session data than its reply limit permits."""


def _private_directory(path: Path) -> Path:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return _check_private_directory(path)


def _check_private_directory(path: Path) -> Path:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(f'Unsafe Pax directory {path}')
    return path


def discovery_directories() -> tuple[Path, Path] | None:
    """The folders `pax sessions` finds processes through, their records' and their control sockets'; `None` off Unix."""
    if os.name != 'posix':
        return None
    base = os.environ.get('XDG_RUNTIME_DIR') or os.environ.get('TMPDIR')
    sockets = (Path(base).absolute() if base else Path('/tmp')) / f'pydantic-clai2-{os.getuid()}'
    return state_dir() / 'live', sockets


def _socket_directory() -> Path:
    directories = discovery_directories()
    assert directories is not None, 'only Unix publishes a socket'
    return _private_directory(directories[1])


def _owned_socket(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISSOCK(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077


def _unlink_if_unchanged(path: Path, inode: int) -> None:
    try:
        if path.lstat().st_ino == inode:
            path.unlink()
    except FileNotFoundError:
        pass


def peer_uid(connection: socket.socket) -> int | None:
    """The connecting process's UID, or `None` when the platform cannot verify it."""
    if sys.platform == 'darwin':
        uid, gid = ctypes.c_uint(), ctypes.c_uint()
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.getpeereid(connection.fileno(), ctypes.byref(uid), ctypes.byref(gid)) != 0:
            return None
        return uid.value
    peercred = getattr(socket, 'SO_PEERCRED', None)
    if peercred is None:
        return None
    # Linux `ucred` uses signed `pid_t` and unsigned `uid_t`/`gid_t`.
    _, uid, _ = struct.unpack('iII', connection.getsockopt(socket.SOL_SOCKET, peercred, 12))
    return uid


@overload
async def request(path: Path, frame: HelloRequest) -> Hello: ...


@overload
async def request(path: Path, frame: SendRequest) -> SendReply: ...


async def request(path: Path, frame: HelloRequest | SendRequest) -> Hello | SendReply:
    """Exchange a typed, bounded control frame."""
    payload = _FRAME.dump_json(frame) + b'\n'
    if len(payload) > _MAX_REQUEST:
        raise ValueError('Control request exceeds 64 KiB')
    reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(str(path), limit=_MAX_REPLY + 1), _TIMEOUT)
    try:
        writer.write(payload)
        await asyncio.wait_for(writer.drain(), _TIMEOUT)
        line = await asyncio.wait_for(reader.readline(), _TIMEOUT)
        if not line or len(line) > _MAX_REPLY or not line.endswith(b'\n'):
            raise ValueError('Invalid control frame')
        try:
            reply = _FRAME.validate_json(line)
        except ValidationError as exc:
            raise ControlProtocolError('Invalid control frame') from exc
        if isinstance(reply, ControlError):
            if reply.error == 'response_too_large':
                raise ResponseTooLargeError(reply.message)
            raise ControlProtocolError(reply.message)
        if not isinstance(reply, Hello if isinstance(frame, HelloRequest) else SendReply):
            raise ControlProtocolError(f'Unexpected {reply.op} reply')
        return reply
    finally:
        writer.close()
        with suppress(OSError):
            await writer.wait_closed()


def _record_socket(record: LiveRecord) -> Path:
    path = Path(record.socket)
    if (
        not path.is_absolute()
        or path.name != f'{record.pid}.sock'
        or path.parent.name != f'pydantic-clai2-{os.getuid()}'
    ):
        raise ValueError('Invalid Pax control socket path')
    _check_private_directory(path.parent)
    return path


# Keep user-visible failures as results so simultaneous oversized replies do not become an ExceptionGroup traceback.
_ProbeResult = LiveProcess | ResponseTooLargeError | None


def _read_record(path: Path) -> tuple[LiveRecord, os.stat_result, Path, os.stat_result] | None:
    """A private record and its status, with its owned socket and that socket's status."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        return None
    record = _RECORD.validate_json(path.read_bytes())
    if path.name != f'{record.pid}.json' or record.pid <= 0:
        return None
    sock = _record_socket(record)
    if not _owned_socket(sock):
        if not sock.exists():
            _unlink_if_unchanged(path, info.st_ino)
        return None
    return record, info, sock, sock.lstat()


async def _probe_record(path: Path) -> _ProbeResult:
    try:
        found = await to_thread.run_sync(_read_record, path)
        if found is None:
            return None
        record, record_info, sock, sock_info = found
        record_inode, inode = record_info.st_ino, sock_info.st_ino
        try:
            os.kill(record.pid, 0)
        except ProcessLookupError:
            try:
                await request(sock, HelloRequest())
            except (ConnectionRefusedError, FileNotFoundError):
                await to_thread.run_sync(_unlink_if_unchanged, sock, inode)
                await to_thread.run_sync(_unlink_if_unchanged, path, record_inode)
            return None
        except PermissionError:
            return None
        try:
            hello = await request(sock, HelloRequest())
        except ConnectionRefusedError:
            # A socket newer than the record is a Pax with the reused PID that is not listening yet.
            if sock_info.st_ctime_ns <= record_info.st_mtime_ns:
                await to_thread.run_sync(_unlink_if_unchanged, sock, inode)
            await to_thread.run_sync(_unlink_if_unchanged, path, record_inode)
            return None
        except ResponseTooLargeError as exc:
            return exc
        except (OSError, ValueError, TimeoutError, ControlProtocolError, asyncio.LimitOverrunError):
            return None
        if hello.instance != record.instance:
            await to_thread.run_sync(_unlink_if_unchanged, path, record_inode)
            return None
        return LiveProcess(pid=record.pid, instance=record.instance, socket=record.socket, sessions=hello.sessions)
    except ResponseTooLargeError as exc:
        return exc
    except (OSError, ValidationError, ValueError):
        return None


def _record_paths(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    _private_directory(directory)
    return list(directory.glob('*.json'))


async def listing(*, directory: Path | None = None) -> list[LiveProcess]:
    """Fetch current sessions concurrently, retaining record order and visible oversized-reply errors."""
    directory = directory or state_dir() / 'live'
    if os.name != 'posix':
        return []
    paths = await to_thread.run_sync(_record_paths, directory)
    results = await _utils.gather(*(_probe_record(path) for path in paths))
    found: list[LiveProcess] = []
    for result in results:
        if isinstance(result, ResponseTooLargeError):
            raise result
        if result is not None:
            found.append(result)
    return found


def _socket_path(directory: Path, pid: int) -> tuple[Path, int | None]:
    """The process's socket path, with the inode of an owned socket already there."""
    _private_directory(directory)
    path = _socket_directory() / f'{pid}.sock'
    if len(os.fsencode(path)) >= 104:
        raise OSError('Pax control socket path is too long')
    if not path.exists() and not path.is_symlink():
        return path, None
    if not _owned_socket(path):
        raise PermissionError(f'Unsafe Pax socket {path}')
    return path, path.lstat().st_ino


def _staged(path: Path) -> Path:
    """A name beside `path`, no longer than it, that only this bind uses: a failure before it is in place removes only it."""
    return path.with_name(f'{path.stem}.{secrets.token_hex(2)}')


def _put_in_place(staged: Path, path: Path) -> int:
    """Link the socket bound at `staged` to `path`, failing as binding there would if one is there; its inode."""
    try:
        inode = staged.lstat().st_ino
        os.link(staged, path)
    finally:
        with suppress(OSError):  # Left over, it names no socket anyone looks for.
            staged.unlink(missing_ok=True)
    return inode


def _unlink_abandoned(path: Path, inode: int) -> None:
    _unlink_if_unchanged(path, inode)
    if path.exists():
        raise OSError(f'Pax socket changed during cleanup at {path}')


def _unlink_published(path: Path, socket_inode: int, record_path: Path, instance: str) -> None:
    _unlink_if_unchanged(path, socket_inode)
    try:
        record_info = record_path.lstat()
        record = _RECORD.validate_json(record_path.read_bytes())
        if record.instance == instance:
            _unlink_if_unchanged(record_path, record_info.st_ino)
    except (FileNotFoundError, ValidationError):
        pass


@contextmanager
def _shielded() -> Generator[None]:
    """A shielding cancel scope that type checkers know never swallows, so names bound inside stay bound."""
    with CancelScope(shield=True):
        yield


class LiveRegistry:
    """Serve one process's live sessions and maintain its static discovery record."""

    def __init__(self, sessions: Callable[[], list[LiveSession]], *, directory: Path | None = None) -> None:
        self.sessions = sessions
        self.directory = directory or state_dir() / 'live'
        self.pid = os.getpid()
        self.instance = secrets.token_hex(16)
        self.socket_path: Path | None = None
        self._server: asyncio.AbstractServer | None = None
        self._unsubscribe: Callable[[], None] | None = None
        self._statuses: dict[str, tuple[LiveStatus, datetime]] = {}

    def _track(self) -> list[LiveSession]:
        now = datetime.now(UTC)
        sessions = self.sessions()
        ids = {session.id for session in sessions}
        self._statuses = {key: value for key, value in self._statuses.items() if key in ids}
        for session in sessions:
            status: LiveStatus = (
                'waiting' if session.waiting_for is not None else 'running' if session.running else 'idle'
            )
            previous = self._statuses.get(session.id)
            if previous is None or previous[0] != status:
                self._statuses[session.id] = (status, now)
        return sessions

    def snapshot(self) -> Hello:
        """Current session metadata, with status-transition times retained between requests."""
        entries: list[LiveEntry] = []
        for session in self._track():
            status, since = self._statuses[session.id]
            entries.append(
                LiveEntry(
                    id=session.id,
                    name=session.directory.name or 'session',
                    conversation_id=session.conversation.conversation_id,
                    title=session.conversation.title or '',
                    workspace=str(session.directory),
                    model=session.status.model,
                    status=status,
                    status_since=since,
                    waiting_for=session.waiting_for,
                    queued=session.queued,
                )
            )
        return Hello(op='hello_reply', instance=self.instance, sessions=entries)

    def _send(self, frame: SendRequest) -> SendReply | ControlError:
        session = next(
            (s for s in self._track() if frame.session in (s.id, s.conversation.conversation_id)),
            None,
        )
        if session is None:
            return ControlError(op='error', error='not_found', message=f'No live session {frame.session}')
        try:
            delivered = session.send_message(frame.text, sender=frame.sender, steer=frame.steer)
        except (RuntimeError, ValueError) as exc:
            return ControlError(op='error', error='refused', message=str(exc))
        self._track()
        status, _ = self._statuses[session.id]
        return SendReply(op='send_reply', delivered=delivered, status=status, waiting_for=session.waiting_for)

    def changed(self) -> None:
        """Track session transitions in memory; discovery metadata is never rewritten."""
        self._track()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            connection = writer.get_extra_info('socket')
            if connection is None or peer_uid(connection) != os.getuid():
                return
            line = await asyncio.wait_for(reader.readline(), _TIMEOUT)
            if not line or len(line) > _MAX_REQUEST or not line.endswith(b'\n'):
                return
            try:
                frame = _FRAME.validate_json(line)
            except ValidationError:
                frame = None
            if isinstance(frame, HelloRequest):
                reply: Frame = self.snapshot()
            elif isinstance(frame, SendRequest):
                reply = self._send(frame)
            else:
                reply = ControlError(op='error', error='unsupported', message='Unsupported control request')
            payload = _FRAME.dump_json(reply) + b'\n'
            if len(payload) > _MAX_REPLY:
                payload = (
                    _FRAME.dump_json(
                        ControlError(
                            op='error', error='response_too_large', message='Live session response exceeds 1 MiB'
                        )
                    )
                    + b'\n'
                )
            writer.write(payload)
            await asyncio.wait_for(writer.drain(), _TIMEOUT)
        except TimeoutError:
            writer.transport.abort()
        except (OSError, ValueError, asyncio.LimitOverrunError):
            pass
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    @asynccontextmanager
    async def serving(self, subscribe: Callable[[Callable[[], None]], Callable[[], None]]) -> AsyncGenerator[None]:
        """Serve current sessions and track transitions until the context ends; publish discovery metadata once.

        Without Unix sockets there is no discovery, and the block runs unpublished.
        """
        if os.name != 'posix':
            yield
            return
        path, abandoned = await to_thread.run_sync(_socket_path, self.directory, self.pid)
        if abandoned is not None:
            try:
                await request(path, HelloRequest())
            except (ConnectionRefusedError, FileNotFoundError):
                await to_thread.run_sync(_unlink_abandoned, path, abandoned)
            except (ControlProtocolError, ValueError) as exc:
                raise OSError(f'Pax socket already active at {path}') from exc
            else:
                raise OSError(f'Pax socket already active at {path}')
        self.socket_path = path
        staged = _staged(path)
        listener = socket.socket(socket.AF_UNIX)
        try:
            # The umask is process-wide, so it only changes while no other task can run.
            previous_umask = os.umask(0o077)
            try:
                listener.bind(str(staged))
            finally:
                os.umask(previous_umask)
            # Shielded so no cancellation lands between binding and knowing which inode to remove.
            with _shielded():
                socket_inode = await to_thread.run_sync(_put_in_place, staged, path)
        except BaseException:
            listener.close()
            raise
        try:
            await to_thread.run_sync(path.chmod, 0o600)
            listener.listen()
            listener.setblocking(False)
            self._server = await asyncio.start_unix_server(self._serve, sock=listener, limit=_MAX_REQUEST + 1)
        except BaseException:
            listener.close()
            with CancelScope(shield=True):
                await to_thread.run_sync(_unlink_if_unchanged, path, socket_inode)
            raise
        record_path = self.directory / f'{self.pid}.json'
        try:
            await to_thread.run_sync(
                write_private,
                record_path,
                _RECORD.dump_json(LiveRecord(pid=self.pid, instance=self.instance, socket=str(path))).decode(),
            )
            self.changed()
            self._unsubscribe = subscribe(self.changed)
            yield
        finally:
            if self._unsubscribe is not None:
                self._unsubscribe()
                self._unsubscribe = None
            with CancelScope(shield=True):
                self._server.close()
                await self._server.wait_closed()
                await to_thread.run_sync(_unlink_published, path, socket_inode, record_path, self.instance)
