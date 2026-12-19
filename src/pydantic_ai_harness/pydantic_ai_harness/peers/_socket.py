"""A peer network of same-user processes on one machine, joined through a private directory of Unix sockets."""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import secrets
import socket
import stat
import struct
import sys
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import NAMESPACE_URL, uuid5

from anyio import (
    BrokenResourceError,
    CancelScope,
    CapacityLimiter,
    DelimiterNotFound,
    IncompleteRead,
    connect_unix,
    create_task_group,
    fail_after,
    sleep,
)
from anyio.abc import SocketAttribute, SocketListener, SocketStream, TaskGroup
from anyio.lowlevel import RunVar
from anyio.streams.buffered import BufferedByteReceiveStream
from anyio.to_thread import run_sync
from pydantic import Field, TypeAdapter, ValidationError

from pydantic_ai._utils import gather
from pydantic_ai.exceptions import UserError
from pydantic_ai_harness.peers._inbox import LocalPeerInbox
from pydantic_ai_harness.peers._types import (
    MAX_MESSAGE_BYTES,
    PeerConnection,
    PeerDelivery,
    PeerInfo,
    PeerMessage,
    PeerSender,
)

PROTOCOL: Literal[1] = 1

_ID = re.compile(r'[0-9a-f]{16}')

_MAX_RECORD_BYTES = 4_096
"""Bound on a registration file: join caps handle, workspace and title at 512 bytes in total."""

_ACCEPT_RETRY_SECONDS = 0.1


@dataclass(frozen=True, kw_only=True)
class Hello:
    op: Literal['hello'] = 'hello'
    protocol: Literal[1] = PROTOCOL


@dataclass(frozen=True, kw_only=True)
class HelloReply:
    op: Literal['hello_reply'] = 'hello_reply'
    protocol: Literal[1] = PROTOCOL
    instance: str
    info: PeerInfo


@dataclass(frozen=True, kw_only=True)
class Send:
    op: Literal['send'] = 'send'
    protocol: Literal[1] = PROTOCOL
    message: PeerMessage
    key: str
    """The send's key. The receiver derives the stored message id from it and the verified sender, never from `message.id`."""


@dataclass(frozen=True, kw_only=True)
class SendReply:
    op: Literal['send_reply'] = 'send_reply'
    protocol: Literal[1] = PROTOCOL
    delivery: PeerDelivery


@dataclass(frozen=True, kw_only=True)
class Error:
    op: Literal['error'] = 'error'
    protocol: Literal[1] = PROTOCOL
    error: Literal['unsupported']
    message: str = ''


Frame = Annotated[Hello | HelloReply | Send | SendReply | Error, Field(discriminator='op')]
FRAME: TypeAdapter[Frame] = TypeAdapter(Frame)


def encode_frame(frame: Frame) -> bytes:
    """One newline-terminated JSON line."""
    return FRAME.dump_json(frame) + b'\n'


def decode_frame(line: bytes, limit: int) -> Frame | None:
    """The frame in one complete line, or `None` when it is oversized, unterminated or invalid."""
    if len(line) > limit or not line.endswith(b'\n'):
        return None
    try:
        return FRAME.validate_json(line)
    except ValidationError:
        return None


@dataclass(frozen=True, kw_only=True)
class Record:
    """A member's registration: who it is and which instance serves it."""

    id: str
    handle: str
    workspace: str = ''
    title: str = ''
    pid: int
    instance: str
    """Random per join, so a reused PID is not mistaken for the member that registered."""


TRANSPORT_ERRORS = (OSError, TimeoutError, ValueError, BrokenResourceError)
"""What a missing, unresponsive, resetting or misbehaving peer raises."""

RECORD: TypeAdapter[Record] = TypeAdapter(Record)

Ping = Callable[[Path], Awaitable[HelloReply]]
"""Send `hello` to a socket and return the member's reply."""


def unlink_if_unchanged(path: Path, inode: int) -> None:
    try:
        if path.lstat().st_ino == inode:
            path.unlink()
    except FileNotFoundError:
        pass


def claim_path(directory: Path, handle: str) -> Path:
    """The file whose hard link to a registration makes `handle` unique in `directory`."""
    return directory / f'{hashlib.sha256(handle.encode("utf-8")).hexdigest()[:32]}.claim'


async def read_line(stream: SocketStream, limit: int) -> bytes:
    """One newline-terminated line, or `b''` when it runs past `limit` bytes or the stream ends before its newline."""
    try:
        line = await BufferedByteReceiveStream(stream).receive_until(b'\n', limit + 1)
    except (DelimiterNotFound, IncompleteRead):
        return b''
    return line + b'\n'


def peer_uid(connection: socket.socket) -> int | None:
    """The connecting process's effective UID, or `None` when the platform cannot say."""
    if sys.platform == 'darwin':
        uid, gid = ctypes.c_uint(), ctypes.c_uint()
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.getpeereid(connection.fileno(), ctypes.byref(uid), ctypes.byref(gid)) != 0:
            return None
        return uid.value
    peercred = getattr(socket, 'SO_PEERCRED', None)
    if peercred is None:
        return None
    # Linux `ucred` is a signed `pid_t` and unsigned `uid_t` and `gid_t`.
    _, uid_value, _ = struct.unpack('iII', connection.getsockopt(socket.SOL_SOCKET, peercred, 12))
    return uid_value


def read_registration(record_path: Path, directory: Path) -> tuple[Record, int, int] | None:
    """A private record, with its inode and its private socket's inode; a record with no socket is removed."""
    try:
        descriptor = os.open(record_path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, 'O_NOFOLLOW', 0))
    except OSError:
        return None
    try:
        record_info = os.fstat(descriptor)
        if not stat.S_ISREG(record_info.st_mode) or record_info.st_uid != os.geteuid() or record_info.st_mode & 0o077:
            return None
        data = os.read(descriptor, _MAX_RECORD_BYTES + 1)
        if len(data) > _MAX_RECORD_BYTES:
            return None
        record = RECORD.validate_json(data)
    except (OSError, ValidationError):  # A record that vanished or cannot be read is not a member.
        return None
    finally:
        os.close(descriptor)
    if not _ID.fullmatch(record.id):
        return None
    socket_path = directory / f'{record.id}.sock'
    try:
        socket_info = socket_path.lstat()
    except FileNotFoundError:
        unlink_if_unchanged(record_path, record_info.st_ino)
        unlink_if_unchanged(claim_path(directory, record.handle), record_info.st_ino)
        return None
    if not stat.S_ISSOCK(socket_info.st_mode) or socket_info.st_uid != os.geteuid() or socket_info.st_mode & 0o077:
        return None
    return record, record_info.st_ino, socket_info.st_ino


_THREAD_LIMITER = RunVar[CapacityLimiter]('pydantic_ai_harness.peers.thread_limiter')


def thread_limiter() -> CapacityLimiter:
    """The threads for the file reads of probing and sending in this event loop.

    A stalled file then cannot starve the process's other threads. Each event loop has its own limiter, because
    anyio's asyncio limiter wakes its waiters without locking and a loop that is blocked keeps its tokens.
    """
    try:
        return _THREAD_LIMITER.get()
    except LookupError:
        limiter = CapacityLimiter(16)
        _THREAD_LIMITER.set(limiter)
        return limiter


async def probe_record(record_path: Path, directory: Path, ping: Ping) -> HelloReply | None:
    """The reply of the live member a record registers, removing a stale record and its socket.

    A record is stale when its socket refuses connections or is gone. A record whose socket answers as another
    instance belongs to a reused PID: its record and handle claim are removed, and the socket stays. A record or socket that is not private to this
    user is skipped and left in place.
    """
    limiter = thread_limiter()
    registration = await run_sync(read_registration, record_path, directory, limiter=limiter)
    if registration is None:
        return None
    record, record_inode, socket_inode = registration
    socket_path = directory / f'{record.id}.sock'
    try:
        reply = await ping(socket_path)
    except (ConnectionRefusedError, FileNotFoundError):
        await run_sync(unlink_if_unchanged, socket_path, socket_inode, limiter=limiter)
        await run_sync(unlink_if_unchanged, record_path, record_inode, limiter=limiter)
        await run_sync(unlink_if_unchanged, claim_path(directory, record.handle), record_inode, limiter=limiter)
        return None
    except TRANSPORT_ERRORS:
        return None
    if reply.instance != record.instance or reply.info.id != record.id:
        await run_sync(unlink_if_unchanged, record_path, record_inode, limiter=limiter)
        await run_sync(unlink_if_unchanged, claim_path(directory, record.handle), record_inode, limiter=limiter)
        return None
    # The registration, not the socket's reply, decides how a peer is named.
    return replace(
        reply, info=replace(reply.info, handle=record.handle, workspace=record.workspace, title=record.title)
    )


def secure_socket(path: Path) -> int:
    """Restrict the socket at `path` to this user; its inode. A path that is not a socket of this user is refused.

    The mode changes through the checked inode, never through the path, so a swap after the check cannot redirect it.
    """
    if sys.platform == 'darwin':  # pragma: no cover
        info = path.lstat()
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid():
            raise UserError(f'Peer socket {path} is not a socket of this user.')
        path.chmod(0o600, follow_symlinks=False)
        return info.st_ino
    descriptor = os.open(path, os.O_PATH | os.O_NOFOLLOW)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid():
            raise UserError(f'Peer socket {path} is not a socket of this user.')
        os.chmod(f'/proc/self/fd/{descriptor}', 0o600)
    finally:
        os.close(descriptor)
    return info.st_ino


def changeable(info: os.stat_result) -> bool:
    """Whether another user or a group can change the directory `info` describes: it is theirs, or writable and not a root-owned sticky one."""
    sticky_root = info.st_uid == 0 and info.st_mode & stat.S_ISVTX
    return info.st_uid not in (os.geteuid(), 0) or bool(info.st_mode & 0o022 and not sticky_root)


def above_error(parent: Path, directory: Path) -> UserError:
    return UserError(
        f'{parent}, above peer directory {directory}, can be changed by another user or group: '
        'use a directory under one only you can change.'
    )


def read_own_link(candidate: Path, directory: Path, entered: bool) -> Path | None:
    """What `candidate` links to, `None` when it is no symlink; a missing `candidate` raises `FileNotFoundError`.

    A symlink another user owns is refused, and so is a directory the walk goes on into (`entered`) that another
    user or group can change: once every directory passed is closed to them, the lookups that follow it are stable.
    """
    try:
        info = candidate.lstat()
    except FileNotFoundError:
        raise
    except OSError as error:
        raise UserError(f'Peer directory {directory} cannot be checked at {candidate}: {error.strerror}.') from error
    if not stat.S_ISLNK(info.st_mode):
        if entered and stat.S_ISDIR(info.st_mode) and changeable(info):
            raise above_error(candidate, directory)
        return None
    if info.st_uid not in (os.geteuid(), 0):
        raise UserError(f'{candidate}, in peer directory {directory}, is a symlink another user owns.')
    return Path(os.readlink(candidate))


def resolve_checked(directory: Path) -> Path:
    """`directory` with every symlink followed, refusing one that another user owns.

    This is the one walk that both checks and resolves: `Path.resolve` would follow a symlink another user planted
    in a sticky directory, or flipped after a separate check. A component that does not exist yet keeps the rest of
    the path as written, and `prepare_directory` checks what it creates. At most 40 links are followed, as the
    kernel does.
    """
    current = Path(directory.anchor)
    parts = deque(directory.parts[1:])
    links = 0
    while parts:
        name = parts.popleft()
        if name == '..':
            current = current.parent
            continue
        candidate = current / name
        try:
            target = read_own_link(candidate, directory, entered=bool(parts))
        except FileNotFoundError:
            return candidate.joinpath(*parts)
        if target is None:
            current = candidate
            continue
        links += 1
        if links > 40:
            raise UserError(f'Peer directory {directory} passes through too many symlinks.')
        if target.is_absolute():
            current = Path(target.anchor)
            parts.extendleft(reversed(target.parts[1:]))
        else:
            parts.extendleft(reversed(target.parts))
    return current


def create_missing(resolved: Path, directory: Path) -> None:
    """Create each missing directory of `resolved` with mode 0700, refusing one that became a symlink meanwhile."""
    for missing in reversed([resolved, *resolved.parents]):
        try:
            missing.lstat()
        except FileNotFoundError:
            try:
                with suppress(FileExistsError):
                    missing.mkdir(mode=0o700)
            except OSError as error:
                raise UserError(
                    f'Peer directory {directory} cannot be created at {missing}: {error.strerror}.'
                ) from error
        if stat.S_ISLNK(missing.lstat().st_mode):  # Planted since the walk: a link goes elsewhere.
            raise above_error(missing, directory)


def prepare_directory(directory: Path) -> Path:
    """The resolved group directory, once every directory above it and the directory itself have passed the checks.

    The network uses the resolved path from here on, so a symlink in the given path cannot route around the walk.
    """
    if not directory.is_absolute():
        raise UserError(f'Peer directory {directory} must be an absolute path.')
    uid = os.geteuid()
    resolved = resolve_checked(directory)
    create_missing(resolved, directory)
    for parent in resolved.parents:
        above = parent.lstat()  # A symlink swapped in after the walk is not a directory.
        if not stat.S_ISDIR(above.st_mode) or changeable(above):
            raise above_error(parent, directory)
    info = resolved.lstat()
    mode = stat.S_IMODE(info.st_mode) & ~stat.S_ISGID  # Linux hands a setgid parent's bit to a new directory.
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != uid or mode != 0o700:
        raise UserError(f'Peer directory {directory} must be a directory only this user can access (mode 0700).')
    return resolved


def stage_record(directory: Path, record: Record) -> tuple[Path, int]:
    """Write `record` to a private temporary file; its path and inode."""
    staged = directory / f'.{record.id}.{secrets.token_hex(4)}.tmp'
    descriptor = os.open(staged, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(RECORD.dump_json(record))
    return staged, staged.lstat().st_ino


def remove_member(directory: Path, record: Record, claim_path: Path, inode: int, socket_inode: int) -> None:
    unlink_if_unchanged(directory / f'{record.id}.json', inode)
    unlink_if_unchanged(claim_path, inode)
    socket_path = directory / f'{record.id}.sock'
    if socket_inode:
        unlink_if_unchanged(socket_path, socket_inode)
    else:  # Cancelled between `bind` and `secure_socket`: the id is random, so a socket at the path is ours.
        with suppress(FileNotFoundError):
            if stat.S_ISSOCK(socket_path.lstat().st_mode):
                socket_path.unlink()
    for leftover in directory.glob(f'.{record.id}.*.tmp'):
        leftover.unlink(missing_ok=True)


@dataclass(kw_only=True)
class _Member:
    """One joined peer: what it serves, and where."""

    directory: Path
    record: Record
    inbox: LocalPeerInbox
    transport: _Transport
    closed: bool = False
    """Set when the peer leaves, so a connection still open then gets a refusal instead of the inbox."""
    accepting: CancelScope = field(default_factory=CancelScope)
    """Cancelled when the peer leaves, which stops accepting connections and leaves the open ones to finish."""

    async def accept(self, listener: SocketListener, connections: TaskGroup) -> None:
        """Serve each connection `listener` accepts in `connections`, until `accepting` is cancelled."""
        async with listener:
            with self.accepting:
                while True:
                    try:
                        stream = await listener.accept()
                    except BrokenResourceError:  # Such as no file descriptor left: try again, never end the peer.
                        await sleep(_ACCEPT_RETRY_SECONDS)
                    else:
                        connections.start_soon(self.serve, stream)

    def info(self) -> PeerInfo:
        return PeerInfo(
            id=self.record.id,
            handle=self.record.handle,
            workspace=self.record.workspace,
            title=self.record.title,
            status='running' if self.inbox.running else 'idle',
            accepts_messages=self.inbox.accepting,
        )

    async def serve(self, stream: SocketStream) -> None:
        """Answer one request, then close; a connection from another user or a bad frame gets no reply."""
        limit = self.transport.max_frame_bytes
        async with stream:
            try:
                if peer_uid(stream.extra(SocketAttribute.raw_socket)) != os.geteuid():
                    return
                with fail_after(self.transport.timeout):
                    line = await read_line(stream, limit)
                frame = decode_frame(line, limit)
                if frame is None:
                    return
                reply = await self.answer(frame)
                with fail_after(self.transport.timeout):
                    await stream.send(encode_frame(reply))
            except TRANSPORT_ERRORS:
                pass

    async def answer(self, frame: Frame) -> Frame:
        if isinstance(frame, Hello):
            pending = len(await self.inbox.pending())
            return HelloReply(instance=self.record.instance, info=replace(self.info(), pending=pending))
        if not isinstance(frame, Send):
            return Error(error='unsupported', message='Unsupported request.')
        message = frame.message
        sender = (
            await probe_record(
                self.directory / f'{message.sender.id}.json',
                self.directory,
                self.transport.ping,
            )
            if _ID.fullmatch(message.sender.id)
            else None
        )
        reason = (
            'not a recipient'
            if message.recipient != self.record.id or self.closed
            else 'too long'
            if len(message.text.encode('utf-8')) > self.transport.max_message_bytes
            else 'unknown sender'
            if sender is None
            else ''
        )
        if sender is None or reason:
            return SendReply(
                delivery=PeerDelivery(
                    message_id=message.id,
                    status='refused',
                    reason=reason,
                    pending=len(await self.inbox.pending()),
                )
            )
        trusted = replace(
            message,
            id=uuid5(NAMESPACE_URL, f'{sender.info.id}/{frame.key}').hex,
            sender=PeerSender(id=sender.info.id, handle=sender.info.handle, workspace=sender.info.workspace),
        )
        return SendReply(delivery=await self.inbox.receive(trusted))


@dataclass(kw_only=True)
class _Connection(PeerConnection):
    member: _Member

    async def peers(self) -> Sequence[PeerInfo]:
        transport = self.member.transport
        records = await run_sync(list, self.member.directory.glob('*.json'), limiter=thread_limiter())
        replies = await gather(
            *(
                probe_record(path, self.member.directory, transport.ping)
                for path in records
                if _ID.fullmatch(path.stem) and path.stem != self.member.record.id
            )
        )
        return sorted((reply.info for reply in replies if reply is not None), key=lambda info: info.handle)

    async def send(self, recipient: str, text: str, *, key: str, reply_to: str | None = None) -> PeerDelivery:
        transport = self.member.transport
        if not _ID.fullmatch(recipient):
            raise LookupError(f'No peer {recipient!r}.')
        path = self.member.directory / f'{recipient}.sock'
        try:
            socket_info = await run_sync(path.lstat, limiter=thread_limiter())
        except OSError:
            socket_info = None
        if (
            socket_info is None
            or not stat.S_ISSOCK(socket_info.st_mode)
            or socket_info.st_uid != os.geteuid()
            or socket_info.st_mode & 0o077
        ):
            raise LookupError(f'No peer {recipient!r}.')
        message = PeerMessage(
            id=uuid5(NAMESPACE_URL, f'{self.member.record.id}/{key}').hex,
            sender=PeerSender(
                id=self.member.record.id, handle=self.member.record.handle, workspace=self.member.record.workspace
            ),
            recipient=recipient,
            text=text,
            sent_at=datetime.now(UTC),
            reply_to=reply_to,
        )
        frame = Send(message=message, key=key)
        if (
            len(text.encode('utf-8')) > transport.max_message_bytes
            or len(encode_frame(frame)) > transport.max_frame_bytes
        ):
            alive = await transport.retried(path, Hello())
            if not isinstance(alive, HelloReply):
                raise LookupError(f'Peer {recipient!r} sent an unexpected reply.')
            return PeerDelivery(message_id=message.id, status='refused', reason='too long', pending=alive.info.pending)
        reply = await transport.retried(path, frame)
        if isinstance(reply, SendReply):
            return reply.delivery
        raise LookupError(f'Peer {recipient!r} sent an unexpected reply.')


@dataclass(kw_only=True)
class _Transport:
    """The requests a peer sends, and the limits they obey."""

    directory: Path
    max_message_bytes: int
    timeout: float
    max_frame_bytes: int

    async def exchange(self, path: Path, frame: Frame) -> Frame:
        """One request and its reply; the connection errors of a missing or unresponsive peer propagate."""
        limit = self.max_frame_bytes
        with fail_after(self.timeout):
            stream = await connect_unix(path)
        async with stream:
            if peer_uid(stream.extra(SocketAttribute.raw_socket)) != os.geteuid():
                raise ValueError('Unexpected peer user.')
            with fail_after(self.timeout):
                await stream.send(encode_frame(frame))
                line = await read_line(stream, limit)
        reply = decode_frame(line, limit)
        if reply is None:
            raise ValueError('Invalid peer frame.')
        return reply

    async def ping(self, path: Path) -> HelloReply:
        """The reply of the peer at `path`; the connection errors of a missing or unresponsive peer propagate."""
        reply = await self.exchange(path, Hello())
        if not isinstance(reply, HelloReply):
            raise ValueError('Unexpected peer frame.')
        return reply

    async def retried(self, path: Path, frame: Frame) -> Frame:
        """`exchange` once more after a transport failure, then `LookupError`; a resent message keeps its id."""
        failure: Exception | None = None
        for _ in range(2):
            try:
                return await self.exchange(path, frame)
            except TRANSPORT_ERRORS as exc:
                failure = exc
        raise LookupError(f'Peer at {path.name!r} is not reachable.') from failure

    async def register(self, record: Record, claim: Path) -> int:
        """Publish `record` under its handle's claim; the inode of the record file."""
        staged, inode = await run_sync(stage_record, self.directory, record)
        try:
            for _ in range(2):  # The second claim follows the removal of a stale holder's.
                try:
                    await run_sync(os.link, staged, claim)
                except FileExistsError:
                    if await probe_record(claim, self.directory, self.ping) is not None:
                        break
                else:
                    await run_sync(os.replace, staged, self.directory / f'{record.id}.json')
                    return inode
            raise UserError(f'Peer handle {record.handle!r} is already in use.')
        except BaseException:
            with CancelScope(shield=True):  # A cancelled join must not leave its claim behind.
                await run_sync(unlink_if_unchanged, claim, inode)
            raise


class LocalSocketPeerNetwork:
    """Peers of one user on one machine, found through a private directory of Unix sockets.

    Each peer calls `join()` and serves a socket in `directory` while the `async with` block runs. A peer lists
    the others by probing the sockets, so a crashed peer's leftovers disappear at the next listing. A message
    reaches the recipient's `LocalPeerInbox`, which refuses it when full. Idle recipients are never started.

    The group is whoever can open `directory`, which must be owned by the current user and closed to others
    (mode `0700`; a missing one is created). Each socket accepts only connections from the same user.
    Linux and macOS only: `join()` raises `UserError` on other platforms.
    """

    def __init__(self, directory: Path, *, max_message_bytes: int = MAX_MESSAGE_BYTES, timeout: float = 0.5) -> None:
        """Group the peers that share `directory`; every peer of a group passes the same limits.

        Args:
            directory: Absolute path of the group's directory, created when missing.
            max_message_bytes: Longest message text, in UTF-8 bytes, a peer sends or accepts.
            timeout: Seconds a peer waits for each step of one request before treating the other side as unreachable.
        """
        if max_message_bytes < 1 or timeout <= 0:
            raise UserError('Socket network limits must be positive.')
        # A text of control characters escapes to six bytes each; the rest covers the frame around it.
        self._transport = _Transport(
            directory=directory,
            max_message_bytes=max_message_bytes,
            timeout=timeout,
            max_frame_bytes=max(65_536, 6 * max_message_bytes + 4_096),
        )

    @property
    def directory(self) -> Path:
        """The group's directory."""
        return self._transport.directory

    @property
    def max_message_bytes(self) -> int:
        """Longest message text, in UTF-8 bytes, a peer of this group sends or accepts."""
        return self._transport.max_message_bytes

    @property
    def timeout(self) -> float:
        """Seconds a peer waits for each step of one request before treating the other side as unreachable."""
        return self._transport.timeout

    @asynccontextmanager
    async def join(
        self, *, handle: str, inbox: LocalPeerInbox | None = None, workspace: str = '', title: str = ''
    ) -> AsyncGenerator[PeerConnection]:
        """Join as `handle` and serve until the block ends; yield this peer's connection.

        Pass the same `inbox` to `Peers(connection, inbox=...)`. With no inbox, this peer can send but refuses
        incoming messages. Raises `UserError` when a live peer already holds `handle`.
        """
        if os.name != 'posix' or not (sys.platform == 'darwin' or sys.platform.startswith('linux')):
            raise UserError(
                '`LocalSocketPeerNetwork` needs Unix sockets with peer credentials, which only Linux and macOS provide here.'
            )
        if not handle.strip():
            raise UserError('Peer handle must not be empty.')
        if len((handle + workspace + title).encode('utf-8')) > 512:
            raise UserError('A peer handle, workspace and title must total at most 512 UTF-8 bytes.')
        directory = await run_sync(prepare_directory, self.directory)
        transport = replace(self._transport, directory=directory)
        record = Record(
            id=secrets.token_hex(8),
            handle=handle,
            workspace=workspace,
            title=title,
            pid=os.getpid(),
            instance=secrets.token_hex(16),
        )
        socket_path = directory / f'{record.id}.sock'
        if len(os.fsencode(socket_path)) > 103:  # `sun_path` on macOS and the BSDs; Linux allows 107.
            raise UserError(f'Peer socket path {socket_path} is longer than 103 bytes; use a shorter directory.')
        claim = claim_path(directory, handle)
        member = _Member(
            directory=directory, record=record, inbox=inbox or LocalPeerInbox(accepting=False), transport=transport
        )
        listener = socket.socket(socket.AF_UNIX)
        inode = socket_inode = 0
        try:
            try:
                async with create_task_group() as connections:
                    listener.bind(str(socket_path))
                    socket_inode = await run_sync(secure_socket, socket_path)
                    listener.listen()
                    connections.start_soon(member.accept, await SocketListener.from_socket(listener), connections)
                    try:
                        inode = await transport.register(record, claim)
                        yield _Connection(member=member)
                    finally:
                        member.closed = True
                        member.accepting.cancel()
            except BaseExceptionGroup as group:
                if len(group.exceptions) != 1:
                    raise
                error = group.exceptions[0]
                error.__suppress_context__ = True
                raise error
        finally:
            with CancelScope(shield=True):
                listener.close()
                await run_sync(remove_member, directory, record, claim, inode, socket_inode)
