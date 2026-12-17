"""Building blocks of a same-user Unix socket peer transport: frames, private paths and stale-record cleanup."""

from __future__ import annotations

import os
import stat
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from anyio.to_thread import run_sync
from pydantic import Field, TypeAdapter, ValidationError

from pydantic_ai.exceptions import UserError
from pydantic_ai_harness.peers._types import PeerDelivery, PeerInfo, PeerMessage

PROTOCOL: Literal[1] = 1

MAX_FRAME_BYTES = 65_536
"""Largest frame, newline included, in either direction."""

MAX_SOCKET_PATH_BYTES = 103
"""Longest socket path that fits `sun_path` on macOS and the BSDs; Linux allows 107."""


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
    error: Literal['unsupported', 'refused', 'too_large']
    message: str = ''


Frame = Annotated[Hello | HelloReply | Send | SendReply | Error, Field(discriminator='op')]
FRAME: TypeAdapter[Frame] = TypeAdapter(Frame)


def encode_frame(frame: Frame) -> bytes:
    """One newline-terminated JSON line; `UserError` when it exceeds `MAX_FRAME_BYTES`."""
    line = FRAME.dump_json(frame) + b'\n'
    if len(line) > MAX_FRAME_BYTES:
        raise UserError(f'A peer frame must be at most {MAX_FRAME_BYTES} bytes.')
    return line


def decode_frame(line: bytes) -> Frame | None:
    """The frame in one complete line, or `None` when it is oversized, unterminated or invalid."""
    if len(line) > MAX_FRAME_BYTES or not line.endswith(b'\n'):
        return None
    try:
        return FRAME.validate_json(line)
    except ValidationError:
        return None


def check_private_directory(path: Path) -> Path:
    """`path` as an absolute directory this user owns, with no group or world access."""
    if not path.is_absolute():
        raise UserError(f'Peer directory {path} must be an absolute path.')
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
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
    return stat.S_ISSOCK(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077


@dataclass(frozen=True, kw_only=True)
class Record:
    """A member's registration: who it is and which socket reaches it."""

    id: str
    handle: str
    workspace: str = ''
    title: str = ''
    pid: int
    instance: str
    """Random per join, so a reused PID is not mistaken for the member that registered."""


RECORD: TypeAdapter[Record] = TypeAdapter(Record)

Ping = Callable[[Path], Awaitable[str]]
"""Send `hello` to a socket and return the replying member's `instance`."""


def unlink_if_unchanged(path: Path, inode: int) -> None:
    try:
        if path.lstat().st_ino == inode:
            path.unlink()
    except FileNotFoundError:
        pass


def _read_registration(record_path: Path, socket_path: Path) -> tuple[Record, int, int] | None:
    """A private record, with its inode and its private socket's inode; a record with no socket is removed."""
    try:
        record_info = record_path.lstat()
        if not stat.S_ISREG(record_info.st_mode) or record_info.st_uid != os.getuid() or record_info.st_mode & 0o077:
            return None
        record = RECORD.validate_json(record_path.read_bytes())
    except (FileNotFoundError, ValidationError):
        return None
    if not owned_socket(socket_path):
        if not socket_path.exists() and not socket_path.is_symlink():
            unlink_if_unchanged(record_path, record_info.st_ino)
        return None
    return record, record_info.st_ino, socket_path.lstat().st_ino


async def probe_record(record_path: Path, socket_path: Path, ping: Ping) -> Record | None:
    """The live member a record registers, removing a stale record and its socket.

    A record is stale when its socket refuses connections or is gone. A record whose socket answers as another
    instance belongs to a reused PID: only the record is removed. A record or socket that is not private to this
    user is skipped and left in place.
    """
    registration = await run_sync(_read_registration, record_path, socket_path)
    if registration is None:
        return None
    record, record_inode, socket_inode = registration
    try:
        instance = await ping(socket_path)
    except (ConnectionRefusedError, FileNotFoundError):
        await run_sync(unlink_if_unchanged, socket_path, socket_inode)
        await run_sync(unlink_if_unchanged, record_path, record_inode)
        return None
    except (OSError, TimeoutError):
        return None
    if instance != record.instance:
        await run_sync(unlink_if_unchanged, record_path, record_inode)
        return None
    return record
