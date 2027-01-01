"""Storage backends for spilled tool outputs.

`WorkspaceOverflowStore` is the default: it writes each payload to a file inside the run's workspace
(`ctx.workspace`), or a workspace of its own, so with a remote sandbox the spilled files live in
the sandbox, next to the files the agent's other tools see. `OverflowStore` is the narrow
protocol for any other backend (a blob store, a durable engine's storage): persist a payload
under a key, read it back by handle. `LocalFileOverflowStore` implements it on the host filesystem.
"""

from __future__ import annotations

import os
import re
import tempfile
import threading
import time
import warnings
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from datetime import timedelta
from hashlib import sha256
from io import BufferedReader
from pathlib import Path
from typing import Protocol, runtime_checkable
from urllib.parse import quote

import anyio.lowlevel
import anyio.to_thread

from pydantic_ai.exceptions import UserError
from pydantic_ai.workspaces import Workspace, WorkspaceBackend
from pydantic_ai.workspaces.unavailable import NO_WORKSPACE
from pydantic_ai_harness._private_dir import check_private_dir
from pydantic_ai_harness._workspace import (
    METADATA_DIR,
    is_inside_dir,
    is_unattached,
    metadata_dir,
    restrict_metadata_dir,
    secondary_workspace,
)

SPILL_DIR = 'tool-output'
"""The directory under `.pydantic-ai-harness` in the working directory that `WorkspaceOverflowStore` writes to."""


@runtime_checkable
class OverflowStore(Protocol):
    """Persist and retrieve spilled tool-output payloads outside the run's workspace.

    `write` takes a caller-chosen `key` and returns a `handle`. The handle is the only
    thing a later `read` needs, so it must be self-contained (a backend can encode the
    run, the call, and the retry into it). Implementations may return the key unchanged.
    """

    async def write(self, key: str, data: bytes) -> str:
        """Persist `data` under `key` and return a handle that `read` accepts.

        Under durable execution, a write that succeeded just before a worker crash runs again on
        recovery with the same `key`, so treat a repeated `write` of a key as an overwrite.
        """
        ...  # pragma: no cover

    async def read(self, handle: str) -> bytes:
        """Return the payload previously stored for `handle`.

        Raise `FileNotFoundError` (or another `OSError`) when the handle is unknown.
        """
        ...  # pragma: no cover


_UNSAFE_SEGMENT = re.compile(r'[^A-Za-z0-9._-]+')
_MAX_NAME = 255
_MAX_ENCODED_PATH = 768
"""Leaves room for the store directory within 1024 bytes, the smallest path limit of the supported Unix systems."""


def _safe_segment(segment: str) -> str:
    """Make one path segment filesystem-safe, percent-encoding characters rather than merging them.

    Empty or dot-only segments are replaced so a handle can never escape the root via
    `.`/`..`; the resolve-within-root check in `read` and `write` is the second line of defense.
    """
    # `quote` keeps `~`, which Windows reads in another file's short name, such as `LONGFI~1`.
    cleaned = quote(segment, safe='', errors='surrogatepass').replace('~', '%7E')
    if cleaned in ('', '.', '..'):
        return '_'
    return cleaned


def _digest_name(text: str) -> str:
    # `%h` cannot occur in a percent-encoded name.
    return f'%h{sha256(text.encode(errors="surrogatepass")).hexdigest()}'


def _segments(key: str) -> list[str]:
    parts = [part for part in key.split('/') if part]
    segments: list[str] = []
    encoded = False
    for part in parts:
        name = _safe_segment(part)
        if _UNSAFE_SEGMENT.search(part):
            encoded = True
            # Encoding lengthens a name, which could push it over the file system's limit.
            if len(name) > _MAX_NAME:
                name = _digest_name(part)
        segments.append(name)
    # Many encoded directories can still outgrow the path limit, so such a key gets a single name.
    if encoded and len('/'.join(segments)) > _MAX_ENCODED_PATH:
        return [_digest_name('/'.join(parts))]
    return segments or ['_']


@dataclass
class WorkspaceOverflowStore:
    """The default store: each spilled payload is a file inside the run's workspace.

    The handle is the file's absolute workspace path. Files live under
    `.pydantic-ai-harness/tool-output` in the workspace's working directory, which holds a
    `.gitignore` so they stay out of version control. The model reads them with
    `read_tool_result`, or, as they are inside the working directory, with `FileSystem`'s
    `read_file`, which replaces `read_tool_result` when it is on the agent.

    With a `LocalWorkspaceBackend`, `.pydantic-ai-harness` is made owner-only (`0700`) and each file created `0600`
    (a file already at the key keeps its mode); a directory owned by another user is refused, with `PermissionError`
    or, when `tool-output` or `.gitignore` cannot be created in it, `WorkspaceError`. The store also refuses it when
    reading.

    Files are not pruned: they go away with the sandbox, or when the directory is deleted for a
    local workspace. Set `workspace` to keep them in a workspace other than the run's.
    """

    workspace: WorkspaceBackend | None = None
    """A workspace to keep spills in instead of the run's, such as `LocalWorkspaceBackend('/var/spills')`.

    A backend, not the `LocalWorkspace` capability. It is used in-process only in this release: a
    durable engine does not route it through its workflow machinery.
    """

    _workspace: Workspace | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._workspace = secondary_workspace(self.workspace, 'WorkspaceOverflowStore')

    def bind(self, workspace: Workspace) -> OverflowStore:
        """Bind a run workspace to the common store interface."""
        return _BoundWorkspaceStore(self, workspace)

    def _target(self, workspace: Workspace) -> Workspace:
        workspace = self._workspace or workspace
        # With no workspace attached nothing can be stored: `UserError` lets callers warn or guide
        # the model, where core's placeholder would raise `WorkspaceUnavailableError` and end the run.
        if is_unattached(workspace):
            raise UserError(NO_WORKSPACE.reason)
        return workspace

    async def write(self, workspace: Workspace, key: str, data: bytes) -> str:
        """Write `data` and return its absolute workspace path as the handle.

        `workspace` is the run's; the store's own `workspace`, when set, is used instead.
        """
        workspace = self._target(workspace)
        path = workspace.paths.join(await metadata_dir(workspace, SPILL_DIR), *_segments(key))
        target = await _confine(workspace, path, key)
        await restrict_metadata_dir(workspace, file=(SPILL_DIR, *_segments(key)))
        await workspace.write_bytes(target, data)
        return path

    async def read(self, workspace: Workspace, handle: str) -> bytes:
        """Read a payload back; a handle outside the store directory raises `PermissionError`."""
        workspace = self._target(workspace)
        paths = workspace.paths
        directory = await metadata_dir(workspace, SPILL_DIR)
        path = paths.normpath(paths.join(directory, handle))
        if not is_inside_dir(paths, path, directory):
            raise PermissionError(f'Handle {handle!r} is outside the store directory.')
        target = await _confine(workspace, path, handle)
        await restrict_metadata_dir(workspace)
        return await workspace.read_bytes(target)


@dataclass
class _BoundWorkspaceStore:
    store: WorkspaceOverflowStore
    workspace: Workspace

    async def write(self, key: str, data: bytes) -> str:
        return await self.store.write(self.workspace, key, data)

    async def read(self, handle: str) -> bytes:
        return await self.store.read(self.workspace, handle)


async def _confine(workspace: Workspace, path: str, name: str) -> str:
    """Return `path` with symlinks resolved, refusing one that leaves the store directory.

    The store directory is resolved from the working directory, so a symlink in place of the
    directory itself (or of `.pydantic-ai-harness`) is refused too, not only one inside it.
    """
    real_working_dir = await workspace.realpath(await workspace.working_dir())
    real_directory = workspace.paths.join(real_working_dir, METADATA_DIR, SPILL_DIR)
    real_path = await workspace.realpath(path)
    if not is_inside_dir(workspace.paths, real_path, real_directory):
        raise PermissionError(f'Handle {name!r} is outside the store directory.')
    return real_path


_CHUNK_SIZE = 1 << 16


def iter_payload(store: OverflowStore, handle: str) -> AsyncGenerator[bytes]:
    """Yield a stored payload in chunks.

    A `LocalFileOverflowStore` is streamed from disk unless a subclass overrides `read`, such as to decode what it
    wrote; any other store is read whole, then yielded in chunks of the same size.
    """
    if isinstance(store, LocalFileOverflowStore) and type(store).read is LocalFileOverflowStore.read:
        return store._chunks(handle)  # pyright: ignore[reportPrivateUsage]
    return _read_whole(store, handle)


async def _read_whole(store: OverflowStore, handle: str) -> AsyncGenerator[bytes]:
    data = await store.read(handle)
    for start in range(0, len(data), _CHUNK_SIZE):
        yield data[start : start + _CHUNK_SIZE]
        # The caller splits each chunk without awaiting, so return to the event loop between chunks.
        await anyio.lowlevel.checkpoint()


def _default_root() -> Path:
    """Per-user root under the system temp dir, so users on one host never share it."""
    geteuid = getattr(os, 'geteuid', None)
    name = 'pyai_harness_overflow' if geteuid is None else f'pyai_harness_overflow-{geteuid()}'
    return Path(tempfile.gettempdir()) / name


@dataclass
class LocalFileOverflowStore:
    """`OverflowStore` that writes each payload to a file on the host running the agent.

    Pass it as `store=` to keep spills on this machine, for instance for a run with no workspace;
    with a workspace, the default `WorkspaceOverflowStore` keeps spills where the agent's other tools can
    see them.

    The handle equals the key: a relative `run_id/tool_call_id.retry` path under
    `base_dir`, with a `run_step/` segment before the file name when a later response in the run
    reuses a `tool_call_id` an earlier response in the run already spilled. The file's name percent-encodes
    characters such as `:`, so it can differ from the handle. The root is stable on purpose -- a
    later agent or run by the same user can read a spill a previous run produced, so the store is
    not isolated per instance.

    Security comes from three mechanisms: the default root is per user
    (`pyai_harness_overflow-<euid>` under the system temp dir); the root itself cannot be a
    symlink, and on POSIX it must be owned by the current user and is tightened to `0700` if
    group or other bits are set; and `read` and `write` resolve the target (following symlinks)
    and reject anything that escapes the root via symlink, `..`, or an absolute path, before
    `write` creates any directory. Handle segments are also sanitized by `_safe_segment`. On
    Windows there is no uid, so the default root is `pyai_harness_overflow` and the ownership
    check is skipped.

    Files are kept after the run by default (a later `read_tool_result` may need them).
    Set `cleanup_after` to opt into age-based pruning; see that field.
    """

    base_dir: Path | None = None
    """Root directory for spilled files. Defaults to a per-user temp subdirectory.

    An explicit `base_dir` gets the same ownership check as the default root.
    """

    cleanup_after: timedelta | None = None
    """Opt-in TTL for spilled files. `None` (default) keeps files forever.

    When set, a `write` schedules a background prune (a daemon thread, off the hot path)
    that deletes files whose modification time is older than `cleanup_after`. Pruning is
    best-effort: any failure is caught and surfaced via `warnings.warn`, never propagated
    into the agent run. Modification time (`st_mtime`) is the age signal; last-read time
    (`st_atime`) is unreliable on `noatime`/`relatime` mounts and is not used.
    """

    _root: Path = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._root = self.base_dir if self.base_dir is not None else _default_root()

    def _path(self, key: str) -> Path:
        return self._root.joinpath(*_segments(key))

    def _ensure_root(self) -> None:
        """Create the root and make sure only the current user can reach it.

        A root that already exists may have been created by someone else (the default
        lives in the shared temp dir), so ownership is checked rather than assumed. A root
        this call creates gets `0700` at creation, so there is no window before the `chmod`
        in which another user could plant an entry in it.
        """
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._check_root()

    def _check_root(self) -> None:
        """Refuse a symlinked root, then enforce POSIX ownership and permissions."""
        check_private_dir(self._root, 'Overflow store root', 'write spilled tool output there')

    async def write(self, key: str, data: bytes) -> str:
        # Disk I/O runs in a worker thread so it never blocks the event loop.
        await anyio.to_thread.run_sync(self._write, key, data)
        self._schedule_cleanup()
        return key

    def _write(self, key: str, data: bytes) -> None:
        self._ensure_root()
        target = self._confined_path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    async def read(self, handle: str) -> bytes:
        return await anyio.to_thread.run_sync(self._read, handle)

    def _read(self, handle: str) -> bytes:
        with self._open(handle) as file:
            return file.read()

    async def _chunks(self, handle: str) -> AsyncGenerator[bytes]:
        file = await anyio.to_thread.run_sync(self._open, handle)
        try:
            while chunk := await anyio.to_thread.run_sync(file.read, _CHUNK_SIZE):
                yield chunk
        finally:
            file.close()

    def _open(self, handle: str) -> BufferedReader:
        self._check_root()
        try:
            return self._confined_path(handle).open('rb')
        except FileNotFoundError:
            # A handle whose own file is missing reads the file named with `_` in place of each run of unsafe
            # characters. That name can belong to another key, whose payload this then returns.
            # A durable run resumed across the upgrade still holds such handles.
            legacy = '/'.join(_UNSAFE_SEGMENT.sub('_', part) for part in handle.split('/'))
            return self._confined_path(legacy).open('rb')

    def _confined_path(self, handle: str) -> Path:
        """Return the file for `handle` with symlinks resolved, refusing one outside the root."""
        target = self._path(handle).resolve()
        if not target.is_relative_to(self._root.resolve()):
            raise PermissionError(f'Handle {handle!r} resolves outside the store root.')
        return target

    # --- opt-in TTL pruning (non-blocking, non-erroring) ---

    def _schedule_cleanup(self) -> threading.Thread | None:
        """Fire a background prune when `cleanup_after` is set. Never blocks `write`."""
        if self.cleanup_after is None:
            return None
        thread = threading.Thread(target=self._run_prune, name='overflow-prune', daemon=True)
        thread.start()
        return thread

    def _run_prune(self) -> None:
        try:
            self._prune_sync()
        except Exception as exc:  # never let cleanup fail a run or block the hot path
            warnings.warn(f'LocalFileOverflowStore cleanup failed: {exc}', stacklevel=2)

    def _prune_sync(self) -> None:
        """Delete files older than `cleanup_after` (by `st_mtime`)."""
        assert self.cleanup_after is not None
        self._check_root()
        cutoff = time.time() - self.cleanup_after.total_seconds()
        for path in self._root.rglob('*'):
            if not path.is_file():
                continue
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
            except OSError:  # pragma: no cover - file vanished mid-prune
                continue
