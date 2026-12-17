"""A peer network of same-user processes on one machine, joined through a private directory of Unix sockets."""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
import os
import re
import secrets
import socket
import stat
import struct
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import NAMESPACE_URL, uuid5

from anyio import CancelScope, fail_after
from anyio.to_thread import run_sync
from pydantic import Field, TypeAdapter, ValidationError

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

MIN_FRAME_BYTES = 65_536
"""Smallest frame limit, newline included, in either direction."""

MAX_SOCKET_PATH_BYTES = 103
"""Longest socket path that fits `sun_path` on macOS and the BSDs; Linux allows 107."""

_ID = re.compile(r'[0-9a-f]{16}')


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


@dataclass(frozen=True, kw_only=True)
class SendReply:
    op: Literal['send_reply'] = 'send_reply'
    protocol: Literal[1] = PROTOCOL
    delivery: PeerDelivery


@dataclass(frozen=True, kw_only=True)
class Error:
    op: Literal['error'] = 'error'
    protocol: Literal[1] = PROTOCOL
    error: Literal['unsupported', 'refused']
    message: str = ''


Frame = Annotated[Hello | HelloReply | Send | SendReply | Error, Field(discriminator='op')]
FRAME: TypeAdapter[Frame] = TypeAdapter(Frame)


def encode_frame(frame: Frame, limit: int) -> bytes:
    """One newline-terminated JSON line; `UserError` when it exceeds `limit` bytes."""
    line = FRAME.dump_json(frame) + b'\n'
    if len(line) > limit:
        raise UserError(f'A peer frame must be at most {limit} bytes.')
    return line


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


RECORD: TypeAdapter[Record] = TypeAdapter(Record)

Ping = Callable[[Path], Awaitable[HelloReply]]
"""Send `hello` to a socket and return the member's reply."""


def check_private_directory(path: Path) -> Path:
    """`path` as an absolute directory this user owns, with no group or world access."""
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise UserError(f'Peer directory {path} must be a directory only this user can access (mode 0700).')
    return path


def check_socket_path(path: Path) -> Path:
    """`path`, or `UserError` when `sun_path` cannot hold it."""
    if len(os.fsencode(path)) > MAX_SOCKET_PATH_BYTES:
        raise UserError(
            f'Peer socket path {path} is longer than {MAX_SOCKET_PATH_BYTES} bytes; use a shorter directory.'
        )
    return path


def owned_socket(path: Path) -> bool:
    """Whether `path` is a socket this user owns with no group or world access."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISSOCK(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077


def unlink_if_unchanged(path: Path, inode: int) -> None:
    try:
        if path.lstat().st_ino == inode:
            path.unlink()
    except FileNotFoundError:
        pass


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
        record_info = record_path.lstat()
        if not stat.S_ISREG(record_info.st_mode) or record_info.st_uid != os.geteuid() or record_info.st_mode & 0o077:
            return None
        record = RECORD.validate_json(record_path.read_bytes())
    except (FileNotFoundError, ValidationError):
        return None
    if not _ID.fullmatch(record.id):
        return None
    socket_path = directory / f'{record.id}.sock'
    if not owned_socket(socket_path):
        if not socket_path.exists() and not socket_path.is_symlink():
            unlink_if_unchanged(record_path, record_info.st_ino)
        return None
    return record, record_info.st_ino, socket_path.lstat().st_ino


async def probe_record(record_path: Path, directory: Path, ping: Ping) -> HelloReply | None:
    """The reply of the live member a record registers, removing a stale record and its socket.

    A record is stale when its socket refuses connections or is gone. A record whose socket answers as another
    instance belongs to a reused PID: only the record is removed. A record or socket that is not private to this
    user is skipped and left in place.
    """
    registration = await run_sync(read_registration, record_path, directory)
    if registration is None:
        return None
    record, record_inode, socket_inode = registration
    socket_path = directory / f'{record.id}.sock'
    try:
        reply = await ping(socket_path)
    except (ConnectionRefusedError, FileNotFoundError):
        await run_sync(unlink_if_unchanged, socket_path, socket_inode)
        await run_sync(unlink_if_unchanged, record_path, record_inode)
        return None
    except (OSError, TimeoutError, ValueError):
        return None
    if reply.instance != record.instance or reply.info.id != record.id:
        await run_sync(unlink_if_unchanged, record_path, record_inode)
        return None
    return reply


def live_sender(directory: Path, sender_id: str) -> Record | None:
    """The registration of a member whose process is running, found without contacting it."""
    if not _ID.fullmatch(sender_id):
        return None
    found = read_registration(directory / f'{sender_id}.json', directory)
    if found is None:
        return None
    try:
        os.kill(found[0].pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:  # pragma: no cover
        return None
    return found[0]


def list_records(directory: Path) -> list[Path]:
    """Registration files of the group."""
    return [path for path in directory.glob('*.json') if _ID.fullmatch(path.stem)]


def secure_socket(path: Path) -> int:
    """Restrict the socket at `path` to this user; its inode."""
    path.chmod(0o600)
    return path.lstat().st_ino


def prepare_directory(directory: Path) -> None:
    if not directory.is_absolute():
        raise UserError(f'Peer directory {directory} must be an absolute path.')
    with suppress(FileExistsError):  # Not a directory: the check below reports it.
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    check_private_directory(directory)


def stage_record(directory: Path, record: Record) -> tuple[Path, int]:
    """Write `record` to a private temporary file; its path and inode."""
    staged = directory / f'.{record.id}.{secrets.token_hex(4)}.tmp'
    descriptor = os.open(staged, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(RECORD.dump_json(record))
    return staged, staged.lstat().st_ino


def claim(staged: Path, claim_path: Path) -> bool:
    """Link `staged` at `claim_path`, which succeeds for exactly one member of a handle."""
    try:
        os.link(staged, claim_path)
    except FileExistsError:
        return False
    return True


def publish(staged: Path, record_path: Path) -> None:
    os.replace(staged, record_path)


def remove_member(directory: Path, record: Record, claim_path: Path, inode: int, socket_inode: int) -> None:
    unlink_if_unchanged(directory / f'{record.id}.json', inode)
    unlink_if_unchanged(claim_path, inode)
    unlink_if_unchanged(directory / f'{record.id}.sock', socket_inode)
    for leftover in directory.glob(f'.{record.id}.*.tmp'):
        leftover.unlink(missing_ok=True)


@dataclass(kw_only=True)
class _Member:
    """One joined peer: what it serves, and where."""

    directory: Path
    record: Record
    inbox: LocalPeerInbox
    network: LocalSocketPeerNetwork

    def info(self) -> PeerInfo:
        return PeerInfo(
            id=self.record.id,
            handle=self.record.handle,
            workspace=self.record.workspace,
            title=self.record.title,
            status='running' if self.inbox.running else 'idle',
            accepts_messages=self.inbox.accepting,
        )

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Answer one request, then close; a connection from another user or a bad frame gets no reply."""
        limit = self.network.max_frame_bytes
        try:
            connection = writer.get_extra_info('socket')
            if connection is None or peer_uid(connection) != os.geteuid():
                return
            with fail_after(self.network.timeout):
                line = await reader.readline()
            frame = decode_frame(line, limit)
            if frame is None:
                return
            reply = await self.answer(frame)
            writer.write(encode_frame(reply, limit))
            with fail_after(self.network.timeout):
                await writer.drain()
        except (OSError, TimeoutError, ValueError):
            writer.transport.abort()
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    async def answer(self, frame: Frame) -> Frame:
        if isinstance(frame, Hello):
            pending = len(await self.inbox.pending())
            return HelloReply(instance=self.record.instance, info=replace(self.info(), pending=pending))
        if not isinstance(frame, Send):
            return Error(error='unsupported', message='Unsupported request.')
        message = frame.message
        sender = await run_sync(live_sender, self.directory, message.sender.id)
        reason = (
            'not a recipient'
            if message.recipient != self.record.id
            else 'too long'
            if len(message.text.encode('utf-8')) > self.network.max_message_bytes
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
        trusted = replace(message, sender=PeerSender(id=sender.id, handle=sender.handle, workspace=sender.workspace))
        return SendReply(delivery=await self.inbox.receive(trusted))


@dataclass(kw_only=True)
class _Connection(PeerConnection):
    member: _Member

    async def peers(self) -> Sequence[PeerInfo]:
        network = self.member.network
        records = await run_sync(list_records, self.member.directory)
        replies = await asyncio.gather(
            *(
                probe_record(path, self.member.directory, network.ping)
                for path in records
                if path.stem != self.member.record.id
            )
        )
        return sorted((reply.info for reply in replies if reply is not None), key=lambda info: info.handle)

    async def send(self, recipient: str, text: str, *, key: str, reply_to: str | None = None) -> PeerDelivery:
        network = self.member.network
        if not _ID.fullmatch(recipient):
            raise LookupError(f'No peer {recipient!r}.')
        path = self.member.directory / f'{recipient}.sock'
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
        if len(text.encode('utf-8')) > network.max_message_bytes:
            reply = await network.hello(path)
            return PeerDelivery(message_id=message.id, status='refused', reason='too long', pending=reply.info.pending)
        reply = await network.retried(path, Send(message=message))
        if isinstance(reply, SendReply):
            return reply.delivery
        raise LookupError(f'Peer {recipient!r} sent an unexpected reply.')


class LocalSocketPeerNetwork:
    """Peers of one user on one machine, found through a private directory of Unix sockets.

    Each peer calls `join()` and serves a socket in `directory` while the `async with` block runs. A peer lists
    the others by probing the sockets, so a crashed peer's leftovers disappear at the next listing. A message
    reaches the recipient's `LocalPeerInbox`, which refuses it when full. Idle recipients are never started.

    The group is whoever can open `directory`, which must be owned by the current user and closed to others
    (mode `0700`; a missing one is created). Each socket accepts only connections from the same user.
    Unix only: `join()` raises `UserError` on other platforms.
    """

    def __init__(self, directory: Path, *, max_message_bytes: int = MAX_MESSAGE_BYTES, timeout: float = 0.5) -> None:
        if max_message_bytes < 1 or timeout <= 0:
            raise UserError('Socket network limits must be positive.')
        self.directory = directory
        self.max_message_bytes = max_message_bytes
        self.timeout = timeout
        self.max_frame_bytes = max(MIN_FRAME_BYTES, 6 * max_message_bytes + 4_096)

    async def exchange(self, path: Path, frame: Frame) -> Frame:
        """One request and its reply; the connection errors of a missing or unresponsive peer propagate."""
        limit = self.max_frame_bytes
        with fail_after(self.timeout):
            reader, writer = await asyncio.open_unix_connection(str(path), limit=limit + 1)
        try:
            writer.write(encode_frame(frame, limit))
            with fail_after(self.timeout):
                await writer.drain()
                line = await reader.readline()
            reply = decode_frame(line, limit)
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()
        if reply is None:
            raise ValueError('Invalid peer frame.')
        return reply

    async def ping(self, path: Path) -> HelloReply:
        """The reply of the peer at `path`; the connection errors of a missing or unresponsive peer propagate."""
        reply = await self.exchange(path, Hello())
        if not isinstance(reply, HelloReply):
            raise ValueError('Unexpected peer frame.')
        return reply

    async def hello(self, path: Path) -> HelloReply:
        """The reply of the peer at `path`; `LookupError` when it is not reachable."""
        try:
            return await self.ping(path)
        except (OSError, TimeoutError, ValueError) as exc:
            raise LookupError(f'Peer at {path.name} is not reachable.') from exc

    async def retried(self, path: Path, frame: Frame) -> Frame:
        """`exchange` once more after a transport failure, then `LookupError`; a resent message keeps its id."""
        for attempt in range(2):
            try:
                return await self.exchange(path, frame)
            except (OSError, TimeoutError, ValueError) as exc:
                if attempt:
                    raise LookupError(f'Peer at {path.name} is not reachable.') from exc
        raise AssertionError('unreachable')  # pragma: no cover

    @asynccontextmanager
    async def join(
        self, *, handle: str, inbox: LocalPeerInbox | None = None, workspace: str = '', title: str = ''
    ) -> AsyncGenerator[PeerConnection]:
        """Join as `handle` and serve until the block ends; yield this peer's connection.

        Pass the same `inbox` to `Peers(connection, inbox=...)`. With no inbox, this peer can send but refuses
        incoming messages. Raises `UserError` when a live peer already holds `handle`.
        """
        if os.name != 'posix':
            raise UserError('`LocalSocketPeerNetwork` needs Unix sockets, which this platform does not provide.')
        if not handle.strip():
            raise UserError('Peer handle must not be empty.')
        directory = self.directory
        await run_sync(prepare_directory, directory)
        record = Record(
            id=secrets.token_hex(8),
            handle=handle,
            workspace=workspace,
            title=title,
            pid=os.getpid(),
            instance=secrets.token_hex(16),
        )
        socket_path = check_socket_path(directory / f'{record.id}.sock')
        claim_path = directory / f'{hashlib.sha256(handle.encode("utf-8")).hexdigest()[:32]}.claim'
        member = _Member(
            directory=directory, record=record, inbox=inbox or LocalPeerInbox(accepting=False), network=self
        )
        listener = socket.socket(socket.AF_UNIX)
        server: asyncio.AbstractServer | None = None
        inode = socket_inode = 0
        try:
            # The umask is process-wide, so it changes only while no other task can run.
            previous_umask = os.umask(0o077)
            try:
                listener.bind(str(socket_path))
            finally:
                os.umask(previous_umask)
            socket_inode = await run_sync(secure_socket, socket_path)
            listener.listen()
            listener.setblocking(False)
            server = await asyncio.start_unix_server(member.serve, sock=listener, limit=self.max_frame_bytes + 1)
            inode = await self.register(record, claim_path)
            yield _Connection(member=member)
        finally:
            with CancelScope(shield=True):
                if server is not None:
                    server.close()
                    await server.wait_closed()
                listener.close()
                await run_sync(remove_member, directory, record, claim_path, inode, socket_inode)

    async def register(self, record: Record, claim_path: Path) -> int:
        """Publish `record` under its handle's claim; the inode of the record file."""
        staged, inode = await run_sync(stage_record, self.directory, record)
        for attempt in range(2):
            if await run_sync(claim, staged, claim_path):
                await run_sync(publish, staged, self.directory / f'{record.id}.json')
                return inode
            holder = await probe_record(claim_path, self.directory, self.ping)
            if holder is not None or attempt:
                raise UserError(f'Peer handle {record.handle!r} is already in use.')
        raise AssertionError('unreachable')  # pragma: no cover
