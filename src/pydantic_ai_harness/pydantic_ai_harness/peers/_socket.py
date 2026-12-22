"""A peer network of same-user processes on one machine, connected through a private directory of Unix sockets."""

from __future__ import annotations

import ctypes
import hashlib
import logging
import math
import os
import re
import secrets
import socket
import stat
import struct
import sys
import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import TracebackType
from typing import Annotated, Literal, Self

from anyio import (
    BrokenResourceError,
    CancelScope,
    CapacityLimiter,
    DelimiterNotFound,
    Event,
    IncompleteRead,
    Lock,
    Semaphore,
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
from pydantic_ai_harness.peers._network import (
    _UNSET,  # pyright: ignore[reportPrivateUsage]
    InMemoryPeerNetwork,
    _message_id,  # pyright: ignore[reportPrivateUsage]
    _UnsetType,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai_harness.peers._types import (
    MAX_MESSAGE_BYTES,
    MAX_PENDING,
    PeerDelivery,
    PeerEndpoint,
    PeerInfo,
    PeerMessage,
    PeerMessageBatch,
    PeerSender,
    PeerStatus,
)

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

logger = logging.getLogger(__name__)

PROTOCOL: Literal[1] = 1

_SOCKET_ID = re.compile(r'[0-9a-f]{16}')

_MAX_RECORD_BYTES = 4_096
"""Bound on a registration file: register/update cap identity strings at 512 UTF-8 bytes in total."""

_ACCEPT_RETRY_SECONDS = 0.1
_MAX_SUN_PATH_BYTES = 103
"""Maximum Unix socket path length on macOS and the BSDs (Linux allows 107)."""


@dataclass(frozen=True, kw_only=True)
class Hello:
    op: Literal['hello'] = 'hello'
    protocol: Literal[1] = PROTOCOL


@dataclass(frozen=True, kw_only=True)
class HelloReply:
    op: Literal['hello_reply'] = 'hello_reply'
    protocol: Literal[1] = PROTOCOL
    instance: str
    socket_id: str
    info: PeerInfo


@dataclass(frozen=True, kw_only=True)
class Send:
    op: Literal['send'] = 'send'
    protocol: Literal[1] = PROTOCOL
    sender_socket_id: str
    message: PeerMessage
    key: str
    """The send's idempotency key. The receiver derives the stored message id from it and the verified sender."""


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
    """A member's registration: its socket id, logical address/handle, and live process instance."""

    id: str
    address: str
    handle: str
    workspace: str = ''
    title: str = ''
    branch: str = ''
    pid: int
    instance: str
    """Random per registration, so a reused PID is not mistaken for the member that registered."""


TRANSPORT_ERRORS = (OSError, TimeoutError, ValueError, BrokenResourceError)
"""What a missing, unresponsive, resetting or misbehaving peer raises."""

RECORD: TypeAdapter[Record] = TypeAdapter(Record)


@contextmanager
def _dir_lock(directory_fd: int) -> Generator[None]:
    """Serialize directory claim, unlink, and republish mutations across processes."""
    assert fcntl is not None
    fcntl.flock(directory_fd, fcntl.LOCK_EX)
    try:
        yield
    finally:
        fcntl.flock(directory_fd, fcntl.LOCK_UN)


def unlink_if_unchanged(directory_fd: int, name: str, inode: int) -> None:
    try:
        if os.stat(name, dir_fd=directory_fd, follow_symlinks=False).st_ino == inode:
            os.unlink(name, dir_fd=directory_fd)
    except FileNotFoundError:
        pass


def claim_name(kind: Literal['addr', 'handle'], value: str) -> str:
    """The file whose hard link to a registration makes `value` unique in the group directory."""
    digest = hashlib.sha256(value.encode('utf-8')).hexdigest()[:32]
    return f'{digest}.{kind}.claim'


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


def _unlink_record_files(directory_fd: int, record: Record, record_inode: int) -> None:
    unlink_if_unchanged(directory_fd, f'{record.id}.json', record_inode)
    unlink_if_unchanged(directory_fd, claim_name('addr', record.address), record_inode)
    unlink_if_unchanged(directory_fd, claim_name('handle', record.handle), record_inode)


def _unlink_record_locked(directory_fd: int, record: Record, record_inode: int) -> None:
    with _dir_lock(directory_fd):
        _unlink_record_files(directory_fd, record, record_inode)


def _unlink_if_dead(
    directory_fd: int,
    record: Record,
    record_inode: int,
    socket_name: str,
    socket_inode: int,
) -> None:
    """Remove a stale peer's socket, record, and claims only if its registration file is not flock-held.

    macOS returns `ECONNREFUSED` when a live peer's listen backlog is full (or while suspended with Ctrl-Z);
    checking `flock(LOCK_EX | LOCK_NB)` on the registration file avoids deleting a live peer's files.
    """
    assert fcntl is not None
    rec_fd: int | None = None
    try:
        try:
            rec_fd = os.open(f'{record.id}.json', os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory_fd)
        except FileNotFoundError:  # pragma: no cover -- race: record vanished between probe and cleanup
            with _dir_lock(directory_fd):
                unlink_if_unchanged(directory_fd, socket_name, socket_inode)
                _unlink_record_files(directory_fd, record, record_inode)
            return
        if os.fstat(rec_fd).st_ino != record_inode:  # pragma: no cover -- race: record replaced before lock check
            return
        try:
            fcntl.flock(rec_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # The owning process is still alive (for example suspended or with a saturated listen backlog).
            return
        with _dir_lock(directory_fd):
            unlink_if_unchanged(directory_fd, socket_name, socket_inode)
            _unlink_record_files(directory_fd, record, record_inode)
    finally:
        if rec_fd is not None:  # pragma: no branch -- only None on the uncovered FileNotFoundError race
            os.close(rec_fd)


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
    if not _SOCKET_ID.fullmatch(record.id):
        return None
    if record_name.endswith('.json') and record_name != f'{record.id}.json':
        return None
    try:
        socket_info = os.stat(f'{record.id}.sock', dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        with _dir_lock(directory_fd):
            _unlink_record_files(directory_fd, record, record_info.st_ino)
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


async def probe_record(transport: _Transport, fd: int, record_name: str) -> HelloReply | None:
    """The reply of the live member a record registers, removing a stale record and its socket.

    A record is stale when its socket refuses connections or is gone AND its registration file is no longer
    flock-held by a live process. A record whose socket answers as another instance belongs to a reused PID:
    its record and claims are removed, and the socket stays. A record or socket that is not private to this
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
        await run_sync(_unlink_if_dead, fd, record, record_inode, socket_name, socket_inode, limiter=limiter)
        return None
    except TRANSPORT_ERRORS:
        return None
    if reply.instance != record.instance or reply.socket_id != record.id or reply.info.id != record.address:
        await run_sync(_unlink_record_locked, fd, record, record_inode, limiter=limiter)
        return None
    # The registration, not the socket's reply, decides how a peer is named.
    return replace(
        reply,
        info=replace(
            reply.info,
            id=record.address,
            handle=record.handle,
            workspace=record.workspace,
            title=record.title,
            branch=record.branch,
        ),
    )


_TRAVERSE = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0)
"""The flags are missing on Windows, where the module still has to import."""
_SEARCH_ONLY = getattr(os, 'O_PATH', 0)
"""Linux opens a directory it can search but not read with `O_PATH`; macOS has no such flag."""

_MAX_LINKS = 40


def changeable(info: os.stat_result) -> bool:
    """Whether another user or a group can change the directory `info` describes."""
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
    """A descriptor of the group directory, once it and every directory the walk passes through are checked."""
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


def stage_record(directory_fd: int, record: Record) -> tuple[str, int, int]:
    """Write `record` to a private temporary file held under `flock`; returns `(name, inode, open_fd)`."""
    assert fcntl is not None
    staged = f'.{record.id}.{secrets.token_hex(4)}.tmp'
    flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW | getattr(os, 'O_CLOEXEC', 0)
    descriptor = os.open(staged, flags, 0o600, dir_fd=directory_fd)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = RECORD.dump_json(record)
        view = memoryview(data)
        written = 0
        while written < len(data):
            written += os.write(descriptor, view[written:])
        inode = os.fstat(descriptor).st_ino
    except BaseException:  # pragma: no cover
        os.close(descriptor)
        with suppress(FileNotFoundError):
            os.unlink(staged, dir_fd=directory_fd)
        raise
    return staged, inode, descriptor


def _link_locked(directory_fd: int, source: str, target: str) -> None:
    with _dir_lock(directory_fd):
        os.link(source, target, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)


def _replace_locked(directory_fd: int, source: str, target: str) -> None:
    with _dir_lock(directory_fd):
        os.replace(source, target, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)


def _replace_claim_link(directory_fd: int, source: str, claim: str, socket_id: str) -> None:
    tmp = f'.{socket_id}.{secrets.token_hex(4)}.tmp'
    os.link(source, tmp, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
    try:
        os.replace(tmp, claim, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
    except BaseException:  # pragma: no cover
        with suppress(FileNotFoundError):
            os.unlink(tmp, dir_fd=directory_fd)
        raise


def _commit_republish_locked(
    directory_fd: int,
    staged: str,
    new_record: Record,
    old_record: Record,
    old_inode: int,
    *,
    handle_changed: bool,
) -> None:
    new_handle_claim = claim_name('handle', new_record.handle)
    old_handle_claim = claim_name('handle', old_record.handle)
    addr_claim = claim_name('addr', new_record.address)
    old_json = f'{old_record.id}.json'
    replaced_handle = False
    replaced_addr = False
    with _dir_lock(directory_fd):
        try:
            if not handle_changed:
                _replace_claim_link(directory_fd, staged, new_handle_claim, new_record.id)
                replaced_handle = True
            _replace_claim_link(directory_fd, staged, addr_claim, new_record.id)
            replaced_addr = True
            os.replace(staged, old_json, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
        except BaseException:
            # Roll back any claims already repointed to `staged` so they keep referencing `old_inode`.
            if replaced_addr:
                with suppress(OSError):
                    _replace_claim_link(directory_fd, old_json, addr_claim, old_record.id)
            if replaced_handle:
                with suppress(OSError):
                    _replace_claim_link(directory_fd, old_json, old_handle_claim, old_record.id)
            raise
        if handle_changed:
            unlink_if_unchanged(directory_fd, old_handle_claim, old_inode)


def _unlink_many_locked(directory_fd: int, entries: Sequence[tuple[str, int]]) -> None:
    with _dir_lock(directory_fd):
        for name, inode in entries:
            unlink_if_unchanged(directory_fd, name, inode)


def remove_member(directory_fd: int, record: Record, inode: int, socket_inode: int) -> None:
    with _dir_lock(directory_fd):
        if inode:
            _unlink_record_files(directory_fd, record, inode)
        socket_name = f'{record.id}.sock'
        if socket_inode:
            unlink_if_unchanged(directory_fd, socket_name, socket_inode)
        else:  # Cancelled between `bind` and its `chmod`: the id is random, so a socket at the path is ours.
            with suppress(FileNotFoundError):
                os.unlink(socket_name, dir_fd=directory_fd)
        # Open a private descriptor for `os.listdir` so concurrent calls never share a directory stream offset.
        scan_fd = os.open('.', _TRAVERSE, dir_fd=directory_fd)
        try:
            leftovers = os.listdir(scan_fd)
        finally:
            os.close(scan_fd)
        for leftover in leftovers:
            if leftover.startswith(f'.{record.id}.') and leftover.endswith('.tmp'):
                with suppress(FileNotFoundError):
                    os.unlink(leftover, dir_fd=directory_fd)


def _validate_identity(
    address: str, handle: str, workspace: str, title: str, branch: str, waiting_for: str = ''
) -> None:
    if not address.strip():
        raise UserError('Peer address must not be empty.')
    if not handle.strip():
        raise UserError('Peer handle must not be empty.')
    if len((address + handle + workspace + title + branch + waiting_for).encode('utf-8')) > 512:
        raise UserError(
            'A peer address, handle, workspace, title, branch and waiting_for must total at most 512 UTF-8 bytes.'
        )


@dataclass(kw_only=True)
class _Transport:
    """The requests a network sends, and the limits and group directory descriptor they obey."""

    directory: Path
    max_message_bytes: int
    timeout: float
    max_frame_bytes: int
    fd: int = -1
    lock: threading.Lock = field(init=False, default_factory=threading.Lock)
    closed: bool = field(init=False, default=False)

    def open_directory_now(self) -> int:
        """A descriptor of the group directory of its own, so its read offset is shared with no other call."""
        with self.lock:
            if self.closed:
                raise LookupError('This peer network is closed.')
            return os.open('.', _TRAVERSE, dir_fd=self.fd)

    async def open_directory(self) -> int:
        """`open_directory_now` in a worker thread; the caller closes the descriptor."""
        return await run_sync(self.open_directory_now, limiter=thread_limiter())

    def close(self) -> None:
        """End every later `open_directory` and close the group descriptor, with no call between the two."""
        with self.lock:
            if not self.closed:  # pragma: no branch
                self.closed = True
                os.close(self.fd)

    async def exchange(self, path: Path, frame: Frame) -> Frame:
        """One request and its reply; connection errors of a missing or unresponsive peer propagate."""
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
        """The reply of the peer at `path`; connection errors propagate."""
        reply = await self.exchange(path, Hello())
        if not isinstance(reply, HelloReply):
            raise ValueError('Unexpected peer frame.')
        return reply

    async def retried(self, path: Path, frame: Frame) -> Frame:
        """`exchange` once more after a transport failure, then `LookupError`; a resent message keeps its key."""
        failure: Exception | None = None
        for _ in range(2):
            try:
                return await self.exchange(path, frame)
            except TRANSPORT_ERRORS as exc:
                failure = exc
        raise LookupError(f'Peer at {path.name!r} is not reachable.') from failure

    async def _claim_unique(self, fd: int, staged: str, claim: str, conflict_message: str) -> None:
        for _ in range(2):
            try:
                await run_sync(_link_locked, fd, staged, claim, limiter=thread_limiter())
            except FileExistsError:
                if await probe_record(self, fd, claim) is not None:
                    break
            else:
                return
        raise UserError(conflict_message)

    async def publish(self, record: Record, *, is_closed: Callable[[], bool] | None = None) -> tuple[int, int]:
        """Publish `record` under its address and handle claims; returns `(inode, lock_fd)`."""
        fd = await self.open_directory()
        try:
            staged, inode, lock_fd = await run_sync(stage_record, fd, record, limiter=thread_limiter())
            addr_claim = claim_name('addr', record.address)
            handle_claim = claim_name('handle', record.handle)
            try:
                # Claim handle BEFORE address so a handle conflict never exposes `addr_claim` to senders.
                await self._claim_unique(fd, staged, handle_claim, f'Peer handle {record.handle!r} is already in use.')
                await self._claim_unique(
                    fd, staged, addr_claim, f'Peer address {record.address!r} is already registered.'
                )
                await run_sync(_replace_locked, fd, staged, f'{record.id}.json', limiter=thread_limiter())
                if is_closed is not None and is_closed():
                    raise UserError('`LocalSocketPeerNetwork` closed during registration.')
                return inode, lock_fd
            except BaseException as exc:
                with CancelScope(shield=True):
                    await run_sync(
                        _unlink_many_locked,
                        fd,
                        ((f'{record.id}.json', inode), (handle_claim, inode), (addr_claim, inode), (staged, inode)),
                        limiter=thread_limiter(),
                    )
                    os.close(lock_fd)
                if isinstance(exc, FileNotFoundError) and is_closed is not None and is_closed():  # pragma: no cover
                    raise UserError('`LocalSocketPeerNetwork` closed during registration.') from None
                raise
        finally:
            os.close(fd)

    async def republish(
        self,
        old_record: Record,
        old_inode: int,
        new_record: Record,
        *,
        is_closed: Callable[[], bool] | None = None,
    ) -> tuple[int, int]:
        """Atomically update an existing member's registration and claims; returns `(new_inode, new_lock_fd)`."""
        fd = await self.open_directory()
        try:
            staged, new_inode, new_lock_fd = await run_sync(stage_record, fd, new_record, limiter=thread_limiter())
            new_handle_claim = claim_name('handle', new_record.handle)
            addr_claim = claim_name('addr', new_record.address)
            handle_changed = new_record.handle != old_record.handle
            try:
                if handle_changed:
                    await self._claim_unique(
                        fd, staged, new_handle_claim, f'Peer handle {new_record.handle!r} is already in use.'
                    )
                await run_sync(
                    partial(
                        _commit_republish_locked,
                        fd,
                        staged,
                        new_record,
                        old_record,
                        old_inode,
                        handle_changed=handle_changed,
                    ),
                    limiter=thread_limiter(),
                )
                if is_closed is not None and is_closed():
                    raise UserError('`LocalSocketPeerNetwork` closed during update.')
                return new_inode, new_lock_fd
            except BaseException:
                with CancelScope(shield=True):
                    cleanup = (
                        (f'{new_record.id}.json', new_inode),
                        (addr_claim, new_inode),
                        (new_handle_claim, new_inode),
                        (staged, new_inode),
                    )
                    await run_sync(_unlink_many_locked, fd, cleanup, limiter=thread_limiter())
                    os.close(new_lock_fd)
                raise
        finally:
            os.close(fd)


@dataclass(kw_only=True, eq=False)
class _Member:
    """One locally registered peer: what it serves, and its socket lifecycle."""

    record: Record
    network: LocalSocketPeerNetwork
    transport: _Transport
    listener: socket.socket
    socket_inode: int = 0
    inode: int = 0
    lock_fd: int | None = None
    closed: bool = False
    accepting: CancelScope = field(default_factory=CancelScope)
    stopped: Event = field(default_factory=Event)
    connection_semaphore: Semaphore = field(default_factory=lambda: Semaphore(64))

    def close_lock_fd(self) -> None:
        if self.lock_fd is not None:
            fd, self.lock_fd = self.lock_fd, None
            os.close(fd)

    async def accept(self, listener: SocketListener, connections: TaskGroup) -> None:
        """Serve each connection `listener` accepts in `connections`, until `accepting` is cancelled."""
        try:
            async with listener:
                with self.accepting:
                    while True:
                        try:
                            stream = await listener.accept()
                        except BrokenResourceError:  # Such as no file descriptor left: try again, never end the peer.
                            await sleep(_ACCEPT_RETRY_SECONDS)
                        else:
                            await self.connection_semaphore.acquire()
                            connections.start_soon(self.serve, stream)
        finally:
            self.stopped.set()

    async def serve(self, stream: SocketStream) -> None:
        """Answer one request, then close; a connection from another user or a bad frame gets no reply."""
        limit = self.transport.max_frame_bytes
        try:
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
                except Exception:
                    logger.exception(
                        '`LocalSocketPeerNetwork` failed handling peer connection for %r', self.record.address
                    )
        finally:
            self.connection_semaphore.release()

    async def answer(self, frame: Frame) -> Frame:
        if isinstance(frame, Hello):
            info = await self.network._member_info(self.record)  # pyright: ignore[reportPrivateUsage]
            return HelloReply(instance=self.record.instance, socket_id=self.record.id, info=info)
        if not isinstance(frame, Send):
            return Error(error='unsupported', message='Unsupported request.')
        return await self._answer_send(frame)

    async def _probe_sender(self, sender_socket_id: str) -> HelloReply | None:
        if not _SOCKET_ID.fullmatch(sender_socket_id):
            return None
        fd = await self.transport.open_directory()
        try:
            return await probe_record(self.transport, fd, f'{sender_socket_id}.json')
        finally:
            os.close(fd)

    def _refusal_reason(self, message: PeerMessage, sender: HelloReply | None) -> str:
        # Authenticate sender and check authorization BEFORE `too long` or revealing queue depth.
        if message.recipient != self.record.address or self.closed:
            return 'not a recipient'
        if sender is None or sender.info.id != message.sender.id:
            return 'unknown sender'
        allow_send = self.network._allow_send  # pyright: ignore[reportPrivateUsage]
        if allow_send is not None and not allow_send(sender.info.id, self.record.address):
            return 'not authorized to message this peer'
        if len(message.text.encode('utf-8')) > self.transport.max_message_bytes:
            return 'too long'
        return ''

    async def _answer_send(self, frame: Send) -> SendReply:
        message = frame.message
        sender = await self._probe_sender(frame.sender_socket_id)
        reason = self._refusal_reason(message, sender)
        if sender is None or reason:
            hide_queue = reason in ('unknown sender', 'not authorized to message this peer')
            pending_count = 0 if hide_queue else len(await self.network.list_pending(self.record.address))
            return SendReply(
                delivery=PeerDelivery(
                    message_id='' if hide_queue else message.id,
                    status='refused',
                    reason=reason,
                    pending=pending_count,
                )
            )
        trusted = replace(
            message,
            id=_message_id(sender.info.id, frame.key),
            sender=PeerSender(id=sender.info.id, handle=sender.info.handle, workspace=sender.info.workspace),
        )
        try:
            delivery = await self.network._receive_local(self.record.address, trusted, create=False)  # pyright: ignore[reportPrivateUsage]
        except LookupError:  # pragma: no cover
            delivery = PeerDelivery(message_id='', status='refused', reason='not a recipient', pending=0)
        return SendReply(delivery=delivery)


@dataclass(kw_only=True)
class _LocalSocketEndpoint:
    """One address's bound `PeerEndpoint` on a `LocalSocketPeerNetwork`."""

    network: LocalSocketPeerNetwork
    address: str

    async def list_peers(self) -> Sequence[PeerInfo]:
        return await self.network._list_peers_for(self.address)  # pyright: ignore[reportPrivateUsage]

    async def send(
        self, recipient: str, text: str, *, idempotency_key: str, reply_to: str | None = None
    ) -> PeerDelivery:
        return await self.network._send_from(  # pyright: ignore[reportPrivateUsage]
            self.address, recipient, text, idempotency_key=idempotency_key, reply_to=reply_to
        )

    async def take(self, run_id: str, *, read_key: str, limit: int | None = None) -> PeerMessageBatch:
        return await self.network._local.endpoint(self.address).take(run_id, read_key=read_key, limit=limit)  # pyright: ignore[reportPrivateUsage]

    async def acknowledge(self, run_id: str, message_ids: Sequence[str], *, claim_token: str | None = None) -> None:
        await self.network._local.endpoint(self.address).acknowledge(run_id, message_ids, claim_token=claim_token)  # pyright: ignore[reportPrivateUsage]

    async def release(self, run_id: str, *, claim_token: str | None = None) -> None:
        await self.network._local.endpoint(self.address).release(run_id, claim_token=claim_token)  # pyright: ignore[reportPrivateUsage]


class LocalSocketPeerNetwork:
    """Peers of one user on one machine, connected through a private directory of Unix sockets.

    Implements `PeerNetwork` and `PeerEndpoint`, matching `InMemoryPeerNetwork` and `SqlitePeerNetwork`.
    Open the network with `async with LocalSocketPeerNetwork(directory) as network:`, register each local
    address with `await network.register(address, ...)`, and pass `Peers(network, address=...)` to each agent.

    Pending messages live in the receiving process's memory rather than on disk: if a peer crashes or exits,
    its pending messages are lost and its stale registration disappears at the next listing. Use
    `SqlitePeerNetwork` when queued messages must survive process restarts.

    The group is whoever can open `directory`, which must be owned by the current user and closed to others
    (mode `0700`; a missing one is created). Each socket accepts only connections from the same user.
    Linux and macOS only: entering the network raises `UserError` on other platforms.
    """

    def __init__(
        self,
        directory: Path | str,
        *,
        max_pending: int = MAX_PENDING,
        max_message_bytes: int = MAX_MESSAGE_BYTES,
        timeout: float = 0.5,
        claim_ttl_seconds: float | None = 300.0,
        allow_discover: Callable[[str, str], bool] | None = None,
        allow_send: Callable[[str, str], bool] | None = None,
        on_message: Callable[[str, PeerMessage], None] | None = None,
    ) -> None:
        """Group the peers that share `directory`; every peer of a group should use matching limits.

        Args:
            directory: Absolute path of the group's directory, created when missing.
            max_pending: Maximum unread messages queued per local recipient mailbox.
            max_message_bytes: Longest message text, in UTF-8 bytes, a peer sends or accepts.
            timeout: Seconds a peer waits for each step of one request before treating the other side as unreachable.
            claim_ttl_seconds: Optional lease TTL in seconds before a stale run claim can be reaped.
            allow_discover: Optional `(caller_address, target_address) -> bool` policy for `list_peers()`.
            allow_send: Optional `(sender_address, target_address) -> bool` policy for `send()`.
            on_message: Optional callback invoked with `(recipient_address, message)` after a new non-duplicate
                message is accepted into a local mailbox, useful for waking an idle recipient immediately.
        """
        if max_pending < 1 or max_message_bytes < 1 or not math.isfinite(timeout) or timeout <= 0:
            raise UserError('Socket network limits must be positive.')
        if claim_ttl_seconds is not None and (not math.isfinite(claim_ttl_seconds) or claim_ttl_seconds <= 0):
            raise UserError('`claim_ttl_seconds` must be positive.')
        self._directory = Path(directory)
        self._max_pending = max_pending
        self._max_message_bytes = max_message_bytes
        self._timeout = timeout
        self._claim_ttl_seconds = claim_ttl_seconds
        self._max_frame_bytes = max(65_536, 6 * max_message_bytes + 4_096)
        self._allow_discover = allow_discover
        self._allow_send = allow_send
        self._on_message = on_message
        self._local = InMemoryPeerNetwork(
            claim_ttl_seconds=claim_ttl_seconds,
            max_pending=max_pending,
            max_message_bytes=max_message_bytes,
        )
        self._transport: _Transport | None = None
        self._task_group: TaskGroup | None = None
        self._opening: bool = False
        self._closing: bool = False
        self._members: dict[str, _Member] = {}
        self._pending_members: set[_Member] = set()
        self._address_locks: dict[str, Lock] = {}

    @property
    def directory(self) -> Path:
        """The group's directory."""
        return self._directory

    @property
    def max_pending(self) -> int:
        """Maximum unread messages queued per local recipient mailbox."""
        return self._max_pending

    @property
    def max_message_bytes(self) -> int:
        """Longest message text, in UTF-8 bytes, a peer of this group sends or accepts."""
        return self._max_message_bytes

    @property
    def timeout(self) -> float:
        """Seconds a peer waits for each step of one request before treating the other side as unreachable."""
        return self._timeout

    @property
    def claim_ttl_seconds(self) -> float | None:
        """Optional lease TTL in seconds before a stale run claim can be reaped."""
        return self._claim_ttl_seconds

    async def __aenter__(self) -> Self:
        if os.name != 'posix' or not (sys.platform == 'darwin' or sys.platform.startswith('linux')):
            raise UserError(
                '`LocalSocketPeerNetwork` needs Unix sockets with peer credentials, which only Linux and macOS provide here.'
            )
        if not self._directory.is_absolute():
            raise UserError(f'Peer directory {self._directory} must be an absolute path.')
        sample_socket = self._directory / f'{"0" * 16}.sock'
        if len(os.fsencode(sample_socket)) > _MAX_SUN_PATH_BYTES:
            raise UserError(
                f'Peer socket path {sample_socket} is longer than {_MAX_SUN_PATH_BYTES} bytes; use a shorter directory.'
            )
        if self._opening or self._transport is not None:
            raise UserError('`LocalSocketPeerNetwork` is already open.')
        self._opening = True
        try:
            directory_fd = -1
            with CancelScope(shield=True):  # A cancelled walk would drop the descriptor it returns.
                directory_fd = await run_sync(open_group_directory, self._directory)
            transport = _Transport(
                directory=self._directory,
                max_message_bytes=self._max_message_bytes,
                timeout=self._timeout,
                max_frame_bytes=self._max_frame_bytes,
                fd=directory_fd,
            )
            try:
                task_group = create_task_group()
                await task_group.__aenter__()
            except BaseException:  # pragma: no cover
                with CancelScope(shield=True):
                    await run_sync(transport.close)
                raise
            self._closing = False
            self._transport = transport
            self._task_group = task_group
            return self
        except BaseException:
            self._opening = False
            raise

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._closing = True
        transport = self._transport
        task_group = self._task_group
        members = [*self._members.values(), *self._pending_members]
        self._members.clear()
        for member in members:
            member.closed = True
            member.accepting.cancel()
        try:
            if task_group is not None:  # pragma: no branch
                try:
                    await task_group.__aexit__(exc_type, exc_val, exc_tb)
                except BaseExceptionGroup as group:
                    if len(group.exceptions) != 1:
                        raise
                    error = group.exceptions[0]
                    error.__suppress_context__ = True
                    raise error
        finally:
            with CancelScope(shield=True):
                self._opening = False
                self._task_group = None
                self._transport = None
                # Also clean up any member added just before exit settled.
                all_members = list(
                    {id(m): m for m in (*members, *self._members.values(), *self._pending_members)}.values()
                )
                self._members.clear()
                self._pending_members.clear()
                self._address_locks.clear()
                if transport is not None:  # pragma: no branch
                    for member in all_members:
                        member.listener.close()
                        await run_sync(remove_member, transport.fd, member.record, member.inode, member.socket_inode)
                        member.close_lock_fd()
                        await self._local.unregister(member.record.address)
                    await run_sync(transport.close)

    def _address_lock(self, address: str) -> Lock:
        return self._address_locks.setdefault(address, Lock())

    def _require_open(self) -> tuple[_Transport, TaskGroup]:
        if self._closing or self._transport is None or self._task_group is None:
            raise UserError('`LocalSocketPeerNetwork` is not open; enter it with `async with`.')
        return self._transport, self._task_group

    def endpoint(self, address: str) -> PeerEndpoint:
        """Return a `PeerEndpoint` bound to `address`."""
        return _LocalSocketEndpoint(network=self, address=address)

    async def register(
        self,
        address: str,
        *,
        handle: str | None = None,
        title: str = '',
        workspace: str = '',
        branch: str = '',
        status: PeerStatus = 'idle',
        waiting_for: str = '',
        status_since: datetime | None = None,
        accepts_messages: bool = True,
    ) -> PeerEndpoint:
        """Bind a Unix socket for `address`, publish its registration, and return its `PeerEndpoint`."""
        resolved_handle = address if handle is None else handle
        _validate_identity(address, resolved_handle, workspace, title, branch, waiting_for)
        async with self._address_lock(address):
            transport, task_group = self._require_open()
            if address in self._members:
                raise UserError(f'Peer address {address!r} is already registered.')
            record = Record(
                id=secrets.token_hex(8),
                address=address,
                handle=resolved_handle,
                workspace=workspace,
                title=title,
                branch=branch,
                pid=os.getpid(),
                instance=secrets.token_hex(16),
            )
            socket_name = f'{record.id}.sock'
            socket_path = self._directory / socket_name
            listener = socket.socket(socket.AF_UNIX)
            member = _Member(record=record, network=self, transport=transport, listener=listener)
            self._pending_members.add(member)
            registered_local = False
            started_accept = False
            try:
                await self._local.register(
                    address,
                    handle=resolved_handle,
                    title=title,
                    workspace=workspace,
                    branch=branch,
                    status=status,
                    waiting_for=waiting_for,
                    status_since=status_since,
                    accepts_messages=accepts_messages,
                )
                registered_local = True
                listener.bind(str(socket_path))
                fd = await transport.open_directory()
                try:
                    await run_sync(partial(os.chmod, socket_name, 0o600, dir_fd=fd), limiter=thread_limiter())
                    member.socket_inode = (
                        await run_sync(
                            partial(os.stat, socket_name, dir_fd=fd, follow_symlinks=False), limiter=thread_limiter()
                        )
                    ).st_ino
                finally:
                    os.close(fd)
                listener.listen()
                socket_listener = await SocketListener.from_socket(listener)
                task_group.start_soon(member.accept, socket_listener, task_group)
                started_accept = True
                member.inode, member.lock_fd = await transport.publish(
                    record, is_closed=lambda: self._closing or member.closed
                )
                self._members[address] = member
                self._pending_members.discard(member)
                return self.endpoint(address)
            except BaseException:
                self._pending_members.discard(member)
                with CancelScope(shield=True):
                    member.closed = True
                    if started_accept:
                        member.accepting.cancel()
                        await member.stopped.wait()
                    listener.close()
                    with suppress(LookupError):
                        fd = await transport.open_directory()
                        try:
                            await run_sync(remove_member, fd, record, member.inode, member.socket_inode)
                        finally:
                            os.close(fd)
                    member.close_lock_fd()
                    if registered_local:
                        await self._local.unregister(address)
                raise

    async def update(
        self,
        address: str,
        *,
        handle: str | _UnsetType = _UNSET,
        title: str | _UnsetType = _UNSET,
        workspace: str | _UnsetType = _UNSET,
        branch: str | _UnsetType = _UNSET,
        status: PeerStatus | _UnsetType = _UNSET,
        waiting_for: str | _UnsetType = _UNSET,
        status_since: datetime | None | _UnsetType = _UNSET,
        accepts_messages: bool | _UnsetType = _UNSET,
    ) -> None:
        """Update metadata or status for a locally registered peer without overwriting omitted fields."""
        async with self._address_lock(address):
            transport, _ = self._require_open()
            member = self._members.get(address)
            if member is None or member.closed:
                raise LookupError(f'No peer {address!r}.')
            old_record = member.record
            local_member = self._local._members.get(address)  # pyright: ignore[reportPrivateUsage]
            current_waiting = local_member.info.waiting_for if local_member is not None else ''
            new_handle = old_record.handle if isinstance(handle, _UnsetType) else handle
            new_title = old_record.title if isinstance(title, _UnsetType) else title
            new_workspace = old_record.workspace if isinstance(workspace, _UnsetType) else workspace
            new_branch = old_record.branch if isinstance(branch, _UnsetType) else branch
            new_waiting = current_waiting if isinstance(waiting_for, _UnsetType) else waiting_for
            _validate_identity(address, new_handle, new_workspace, new_title, new_branch, new_waiting)
            new_record = replace(
                old_record,
                handle=new_handle,
                title=new_title,
                workspace=new_workspace,
                branch=new_branch,
            )
            if new_record != old_record:
                new_inode, new_lock_fd = await transport.republish(
                    old_record, member.inode, new_record, is_closed=lambda: self._closing or member.closed
                )
                old_lock_fd = member.lock_fd
                member.inode = new_inode
                member.lock_fd = new_lock_fd
                member.record = new_record
                if old_lock_fd is not None:  # pragma: no branch
                    os.close(old_lock_fd)
            await self._local.update(
                address,
                handle=handle,
                title=title,
                workspace=workspace,
                branch=branch,
                status=status,
                waiting_for=waiting_for,
                status_since=status_since,
                accepts_messages=accepts_messages,
            )

    async def unregister(self, address: str) -> None:
        """Close the socket for `address`, remove its files, and release any active claim on its mailbox."""
        async with self._address_lock(address):
            member = self._members.pop(address, None)
            if member is None:
                await self._local.unregister(address)
                return
            transport = self._transport
            member.closed = True
            member.accepting.cancel()
            with CancelScope(shield=True):
                await member.stopped.wait()
                member.listener.close()
                if transport is not None:  # pragma: no branch
                    with suppress(LookupError):
                        fd = await transport.open_directory()
                        try:
                            await run_sync(remove_member, fd, member.record, member.inode, member.socket_inode)
                        finally:
                            os.close(fd)
                member.close_lock_fd()
                await self._local.unregister(address)

    async def list_pending(self, address: str) -> list[PeerMessage]:
        """Undelivered messages waiting in this process's mailbox for `address`, oldest first."""
        return await self._local.list_pending(address)

    async def clear_pending(self, address: str) -> int:
        """Discard pending unacknowledged messages in this process's mailbox for `address`."""
        return await self._local.clear_pending(address)

    async def deliver(
        self,
        *,
        sender: PeerSender,
        recipient: str,
        text: str,
        idempotency_key: str,
        reply_to: str | None = None,
    ) -> PeerDelivery:
        """Deliver a host-authenticated message into a local mailbox for `recipient`.

        Raises `UserError` if `recipient` is registered in another process on the open socket directory
        rather than in this process, so messages are never silently queued into an unread local mailbox.
        """
        if recipient not in self._members and self._transport is not None and not self._closing:
            fd = await self._transport.open_directory()
            try:
                claim = claim_name('addr', recipient)
                remote = await run_sync(read_registration, fd, claim, limiter=thread_limiter())
                if remote is not None and remote[0].address == recipient:
                    live = await probe_record(self._transport, fd, claim)
                    if (
                        live is not None
                        or await run_sync(read_registration, fd, claim, limiter=thread_limiter()) is not None
                    ):
                        raise UserError(
                            f'Peer {recipient!r} is registered in another process; '
                            'deliver from that process or send through a registered endpoint.'
                        )
            finally:
                os.close(fd)
        message = PeerMessage(
            id=_message_id(sender.id, idempotency_key),
            sender=sender,
            recipient=recipient,
            text=text,
            sent_at=datetime.now(UTC),
            reply_to=reply_to,
        )
        return await self._receive_local(recipient, message, create=True)

    async def _receive_local(self, recipient: str, message: PeerMessage, *, create: bool) -> PeerDelivery:
        delivery, is_new = await self._local._receive_checked(recipient, message, create=create)  # pyright: ignore[reportPrivateUsage]
        if is_new and self._on_message is not None:
            try:
                self._on_message(recipient, message)
            except Exception:
                logger.exception('`LocalSocketPeerNetwork` `on_message` callback failed for %r', recipient)
        return delivery

    async def _member_info(self, record: Record) -> PeerInfo:
        member = self._local._members.get(record.address)  # pyright: ignore[reportPrivateUsage]
        if member is None:  # pragma: no cover
            return PeerInfo(
                id=record.address,
                handle=record.handle,
                title=record.title,
                workspace=record.workspace,
                branch=record.branch,
                status='idle',
                accepts_messages=False,
            )
        running = member.owner_run_id is not None or member.inbox.running
        if member.info.status == 'waiting':
            effective_status: PeerStatus = 'waiting'
        elif member.info.status == 'running' or running:
            effective_status = 'running'
        else:
            effective_status = 'idle'
        return replace(
            member.info,
            status=effective_status,
            pending=len(await member.inbox.pending()),
            accepts_messages=member.inbox.accepting,
        )

    async def _list_peers_for(self, address: str) -> list[PeerInfo]:
        transport, _ = self._require_open()
        fd = await transport.open_directory()
        try:
            entries = await run_sync(os.listdir, fd, limiter=thread_limiter())
            replies = await gather(
                *(
                    probe_record(transport, fd, name)
                    for name in entries
                    if name.endswith('.json') and _SOCKET_ID.fullmatch(name.removesuffix('.json'))
                )
            )
        finally:
            os.close(fd)
        peers = [
            reply.info
            for reply in replies
            if reply is not None
            and reply.info.id != address
            and (self._allow_discover is None or self._allow_discover(address, reply.info.id))
        ]
        return sorted(peers, key=lambda info: (info.handle, info.id))

    async def _send_from(
        self, sender_address: str, recipient: str, text: str, *, idempotency_key: str, reply_to: str | None = None
    ) -> PeerDelivery:
        # Check authorization BEFORE touching disk or probing recipients so unauthorized callers cannot probe existence.
        if self._allow_send is not None and not self._allow_send(sender_address, recipient):
            return PeerDelivery(
                message_id='',
                status='refused',
                reason='not authorized to message this peer',
                pending=0,
            )
        transport, _ = self._require_open()
        me = self._members.get(sender_address)
        if me is None:
            raise UserError(f'Peer {sender_address!r} is not registered on this network.')
        fd = await transport.open_directory()
        try:
            registration = await run_sync(
                read_registration, fd, claim_name('addr', recipient), limiter=thread_limiter()
            )
        finally:
            os.close(fd)
        if registration is None or registration[0].address != recipient:
            raise LookupError(f'No peer {recipient!r}.')
        target_record = registration[0]
        socket_path = transport.directory / f'{target_record.id}.sock'
        message = PeerMessage(
            id=_message_id(me.record.address, idempotency_key),
            sender=PeerSender(id=me.record.address, handle=me.record.handle, workspace=me.record.workspace),
            recipient=recipient,
            text=text,
            sent_at=datetime.now(UTC),
            reply_to=reply_to,
        )
        frame = Send(sender_socket_id=me.record.id, message=message, key=idempotency_key)
        if (
            len(text.encode('utf-8')) > transport.max_message_bytes
            or len(encode_frame(frame)) > transport.max_frame_bytes
        ):
            alive = await transport.retried(socket_path, Hello())
            if not isinstance(alive, HelloReply):
                raise LookupError(f'Peer {recipient!r} sent an unexpected reply.')
            return PeerDelivery(message_id=message.id, status='refused', reason='too long', pending=alive.info.pending)
        reply = await transport.retried(socket_path, frame)
        if isinstance(reply, SendReply):
            return reply.delivery
        raise LookupError(f'Peer {recipient!r} sent an unexpected reply.')
