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
import threading
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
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


def unlink_if_unchanged(directory_fd: int, name: str, inode: int) -> None:
    try:
        if os.stat(name, dir_fd=directory_fd, follow_symlinks=False).st_ino == inode:
            os.unlink(name, dir_fd=directory_fd)
    except FileNotFoundError:
        pass


def claim_name(handle: str) -> str:
    """The file whose hard link to a registration makes `handle` unique in the group directory."""
    return f'{hashlib.sha256(handle.encode("utf-8")).hexdigest()[:32]}.claim'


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


def read_registration(directory_fd: int, record_name: str) -> tuple[Record, int, int] | None:
    """A private record, with its inode and its private socket's inode; a record with no socket is removed."""
    try:
        descriptor = os.open(record_name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory_fd)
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
    try:
        socket_info = os.stat(f'{record.id}.sock', dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        unlink_if_unchanged(directory_fd, record_name, record_info.st_ino)
        unlink_if_unchanged(directory_fd, claim_name(record.handle), record_info.st_ino)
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


def stat_socket(transport: _Transport, name: str) -> os.stat_result:
    """`lstat` of `name` in the group directory, through a descriptor of this call's own."""
    fd = transport.open_directory_now()
    try:
        return os.stat(name, dir_fd=fd, follow_symlinks=False)
    finally:
        os.close(fd)


async def probe_record(transport: _Transport, fd: int, record_name: str) -> HelloReply | None:
    """The reply of the live member a record registers, removing a stale record and its socket.

    A record is stale when its socket refuses connections or is gone. A record whose socket answers as another
    instance belongs to a reused PID: its record and handle claim are removed, and the socket stays. A record or socket that is not private to this
    user is skipped and left in place.
    """
    limiter = thread_limiter()
    registration = await run_sync(read_registration, fd, record_name, limiter=limiter)
    if registration is None:
        return None
    record, record_inode, socket_inode = registration
    socket_name = f'{record.id}.sock'
    try:
        reply = await transport.ping(transport.directory / socket_name)
    except (ConnectionRefusedError, FileNotFoundError):
        await run_sync(unlink_if_unchanged, fd, socket_name, socket_inode, limiter=limiter)
        await run_sync(unlink_if_unchanged, fd, record_name, record_inode, limiter=limiter)
        await run_sync(unlink_if_unchanged, fd, claim_name(record.handle), record_inode, limiter=limiter)
        return None
    except TRANSPORT_ERRORS:
        return None
    if reply.instance != record.instance or reply.info.id != record.id:
        await run_sync(unlink_if_unchanged, fd, record_name, record_inode, limiter=limiter)
        await run_sync(unlink_if_unchanged, fd, claim_name(record.handle), record_inode, limiter=limiter)
        return None
    # The registration, not the socket's reply, decides how a peer is named.
    return replace(
        reply, info=replace(reply.info, handle=record.handle, workspace=record.workspace, title=record.title)
    )


_TRAVERSE = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0)
"""The flags are missing on Windows, where the module still has to import."""
_SEARCH_ONLY = getattr(os, 'O_PATH', 0)
"""Linux opens a directory it can search but not read with `O_PATH`; macOS has no such flag."""

_MAX_LINKS = 40


def changeable(info: os.stat_result) -> bool:
    """Whether another user or a group can change the directory `info` describes: it is theirs, or writable and not a root-owned sticky one."""
    sticky_root = info.st_uid == 0 and info.st_mode & stat.S_ISVTX
    return info.st_uid not in (os.geteuid(), 0) or bool(info.st_mode & 0o022 and not sticky_root)


def check_directory(info: os.stat_result, shown: str, directory: Path, *, group: bool) -> None:
    """Refuse a directory the walk goes on into that others can change, or a group directory that is not 0700."""
    if group:
        mode = stat.S_IMODE(info.st_mode) & ~stat.S_ISGID  # Linux hands a setgid parent's bit to a new directory.
        if info.st_uid != os.geteuid() or mode != 0o700:
            raise UserError(f'Peer directory {directory} must be a directory only this user can access (mode 0700).')
    elif changeable(info):
        raise UserError(
            f'{shown}, above peer directory {directory}, can be changed by another user or group: '
            'use a directory under one only you can change.'
        )


def create_missing(name: str, directory_fd: int, shown: str, directory: Path) -> None:
    """Create `name` with mode 0700 in the directory `directory_fd` holds; one that appeared meanwhile is read next."""
    try:
        with suppress(FileExistsError):
            os.mkdir(name, 0o700, dir_fd=directory_fd)
    except OSError as error:
        raise UserError(f'Peer directory {directory} cannot be created at {shown}: {error.strerror}.') from error


def read_symlink(name: str, info: os.stat_result, directory_fd: int, shown: str, directory: Path) -> str:
    """Where the symlink `name` points, refusing one that another user owns or that has another hard link."""
    if info.st_uid not in (os.geteuid(), 0):
        raise UserError(f'{shown}, in peer directory {directory}, is a symlink another user owns.')
    if info.st_nlink != 1:
        raise UserError(f'{shown}, in peer directory {directory}, is a symlink with other hard links.')
    return os.readlink(name, dir_fd=directory_fd)


def enter_directory(
    name: str, info: os.stat_result, directory_fd: int, shown: str, directory: Path, *, group: bool
) -> int:
    """A descriptor of the directory `name`, checked before and after it is opened; the parent's is closed on success."""
    if stat.S_ISDIR(info.st_mode):  # Anything else fails to open as a directory.
        check_directory(info, shown, directory, group=group)
    child = os.open(name, _TRAVERSE | (0 if group else _SEARCH_ONLY), dir_fd=directory_fd)
    try:
        check_directory(os.fstat(child), shown, directory, group=group)
    except BaseException:
        os.close(child)
        raise
    os.close(directory_fd)
    return child


def take_step(name: str, names: list[str], fd: int, trail: list[str], directory: Path) -> tuple[int, list[str], bool]:
    """Handle `name` in the directory `fd` holds: the descriptor and trail after it, and whether it was a link or a creation."""
    shown = '/' + '/'.join([*trail, name])
    try:
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        create_missing(name, fd, shown, directory)
        names.append(name)
        return fd, trail, True
    if not stat.S_ISLNK(info.st_mode):
        child = enter_directory(name, info, fd, shown, directory, group=not names)
        return child, trail[:-1] if name == '..' else [*trail, name], False
    target = read_symlink(name, info, fd, shown, directory)
    names.extend(part for part in reversed(target.split('/')) if part not in ('', '.'))
    if not target.startswith('/'):
        return fd, trail, True
    root = os.open('/', _TRAVERSE | _SEARCH_ONLY)
    os.close(fd)
    return root, [], True


def open_group_directory(directory: Path) -> int:
    """A descriptor of the group directory, once it and every directory the walk passes through are checked.

    The walk starts at `/` and takes one name at a time with the descriptor of the directory it is in, so a name
    another user adds, replaces or links while it runs is looked at once, by the same step that checks it. A missing
    name is created with mode 0700 and read again. A symlink is followed by the walk, never by the kernel, and only
    when you or root own it and nothing else links to it. Every directory passed through must be owned by you or
    root and closed to others, apart from a root-owned sticky one, so none can be swapped once it is accepted. The
    group directory, whatever name or link reached it, must be yours and mode 0700; its mode is never changed.
    """
    names = list(reversed(directory.parts[1:]))
    if not names:
        raise UserError(f'Peer directory {directory} must be a directory only this user can access (mode 0700).')
    trail: list[str] = []
    links = 0
    fd = os.open('/', _TRAVERSE | _SEARCH_ONLY)
    try:
        check_directory(os.fstat(fd), '/', directory, group=False)
        while names:
            fd, trail, counted = take_step(names.pop(), names, fd, trail, directory)
            links += counted
            if links > _MAX_LINKS:
                raise UserError(
                    f'Peer directory {directory} passes through too many symlinks, or entries that keep changing.'
                )
        final = os.open('.', _TRAVERSE, dir_fd=fd)
        os.close(fd)
        fd = final
        check_directory(os.fstat(fd), directory.name, directory, group=True)
    except OSError as error:
        os.close(fd)
        raise UserError(f'Peer directory {directory} cannot be checked: {error.strerror}.') from error
    except BaseException:
        os.close(fd)
        raise
    return fd


def stage_record(directory_fd: int, record: Record) -> tuple[str, int]:
    """Write `record` to a private temporary file; its name and inode."""
    staged = f'.{record.id}.{secrets.token_hex(4)}.tmp'
    descriptor = os.open(staged, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=directory_fd)
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(RECORD.dump_json(record))
        return staged, os.fstat(stream.fileno()).st_ino


def remove_member(directory_fd: int, record: Record, claim: str, inode: int, socket_inode: int) -> None:
    unlink_if_unchanged(directory_fd, f'{record.id}.json', inode)
    unlink_if_unchanged(directory_fd, claim, inode)
    socket_name = f'{record.id}.sock'
    if socket_inode:
        unlink_if_unchanged(directory_fd, socket_name, socket_inode)
    else:  # Cancelled between `bind` and its `chmod`: the id is random, so a socket at the path is ours.
        with suppress(FileNotFoundError):
            os.unlink(socket_name, dir_fd=directory_fd)
    for leftover in os.listdir(directory_fd):
        if leftover.startswith(f'.{record.id}.') and leftover.endswith('.tmp'):
            with suppress(FileNotFoundError):
                os.unlink(leftover, dir_fd=directory_fd)


@dataclass(kw_only=True)
class _Member:
    """One joined peer: what it serves, and where."""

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
            await probe_record(self.transport, self.transport.fd, f'{message.sender.id}.json')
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
        fd = await transport.open_directory()
        try:
            entries = await run_sync(os.listdir, fd, limiter=thread_limiter())
            replies = await gather(
                *(
                    probe_record(transport, fd, name)
                    for name in entries
                    if name.endswith('.json')
                    and _ID.fullmatch(name.removesuffix('.json'))
                    and name.removesuffix('.json') != self.member.record.id
                )
            )
        finally:
            os.close(fd)
        return sorted((reply.info for reply in replies if reply is not None), key=lambda info: info.handle)

    async def send(self, recipient: str, text: str, *, key: str, reply_to: str | None = None) -> PeerDelivery:
        transport = self.member.transport
        if not _ID.fullmatch(recipient):
            raise LookupError(f'No peer {recipient!r}.')
        path = transport.directory / f'{recipient}.sock'
        try:
            socket_info = await run_sync(stat_socket, transport, path.name, limiter=thread_limiter())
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
    """The group directory as the host wrote it: sockets bind and connect by this path."""
    max_message_bytes: int
    timeout: float
    max_frame_bytes: int
    fd: int = -1
    """A descriptor of the group directory, set by `join` and closed when it ends. `join` and its serving tasks
    use it, which end before it closes; every other caller opens its own through `open_directory`."""
    lock: threading.Lock = field(init=False, default_factory=threading.Lock)
    left: bool = field(init=False, default=False)

    def open_directory_now(self) -> int:
        """A descriptor of the group directory of its own, so its read offset is shared with no other call."""
        with self.lock:
            if self.left:
                raise LookupError('This peer left its group.')
            return os.open('.', _TRAVERSE, dir_fd=self.fd)

    async def open_directory(self) -> int:
        """`open_directory_now` in a worker thread; the caller closes the descriptor.

        A cancel while the call waits for a thread ends it. One after the thread opened the descriptor lands at the
        caller's next await, inside the `try` that closes it.
        """
        return await run_sync(self.open_directory_now, limiter=thread_limiter())

    def close(self) -> None:
        """End every later `open_directory` and close the group descriptor, with no call between the two."""
        with self.lock:
            self.left = True
            os.close(self.fd)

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

    async def register(self, record: Record, claim: str) -> int:
        """Publish `record` under its handle's claim; the inode of the record file."""
        fd = self.fd
        staged, inode = await run_sync(stage_record, fd, record)
        try:
            for _ in range(2):  # The second claim follows the removal of a stale holder's.
                try:
                    await run_sync(partial(os.link, staged, claim, src_dir_fd=fd, dst_dir_fd=fd))
                except FileExistsError:
                    if await probe_record(self, fd, claim) is not None:
                        break
                else:
                    await run_sync(partial(os.replace, staged, f'{record.id}.json', src_dir_fd=fd, dst_dir_fd=fd))
                    return inode
            raise UserError(f'Peer handle {record.handle!r} is already in use.')
        except BaseException:
            with CancelScope(shield=True):  # A cancelled join must not leave its claim behind.
                await run_sync(unlink_if_unchanged, fd, claim, inode)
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
        directory = self.directory
        record = Record(
            id=secrets.token_hex(8),
            handle=handle,
            workspace=workspace,
            title=title,
            pid=os.getpid(),
            instance=secrets.token_hex(16),
        )
        socket_name = f'{record.id}.sock'
        socket_path = directory / socket_name
        if len(os.fsencode(socket_path)) > 103:  # `sun_path` on macOS and the BSDs; Linux allows 107.
            raise UserError(f'Peer socket path {socket_path} is longer than 103 bytes; use a shorter directory.')
        if not directory.is_absolute():
            raise UserError(f'Peer directory {directory} must be an absolute path.')
        directory_fd = -1
        with CancelScope(shield=True):  # A cancelled walk would drop the descriptor it returns.
            directory_fd = await run_sync(open_group_directory, directory)
        try:
            listener = socket.socket(socket.AF_UNIX)
        except BaseException:  # No descriptor is left to make a socket with: give back the directory's.
            os.close(directory_fd)
            raise
        transport = replace(self._transport, fd=directory_fd)
        claim = claim_name(handle)
        member = _Member(record=record, inbox=inbox or LocalPeerInbox(accepting=False), transport=transport)
        inode = socket_inode = 0
        try:
            try:
                async with create_task_group() as connections:
                    listener.bind(str(socket_path))
                    await run_sync(partial(os.chmod, socket_name, 0o600, dir_fd=directory_fd))
                    socket_inode = (
                        await run_sync(partial(os.stat, socket_name, dir_fd=directory_fd, follow_symlinks=False))
                    ).st_ino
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
                try:
                    await run_sync(remove_member, directory_fd, record, claim, inode, socket_inode)
                finally:
                    await run_sync(transport.close)
