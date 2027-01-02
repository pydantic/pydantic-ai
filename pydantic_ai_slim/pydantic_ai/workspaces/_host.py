"""What `LocalWorkspaceBackend` and `WindowsWorkspaceBackend` share: subprocesses and files on this machine."""

from __future__ import annotations as _annotations

import asyncio
import errno
import ntpath
import os
import re
import shutil
import stat as stat_module
import tempfile
import threading
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, field
from importlib.metadata import version
from os import PathLike, fspath
from pathlib import Path
from typing import ClassVar, Generic, NoReturn, TypeVar, cast

import anyio
import anyio.abc

from pydantic_ai._utils import BaseExceptionGroup, abandon_threads_on_cancel, run_in_executor

from .protocol import (
    CommandResult,
    FileEntry,
    SupportsCommands,
    SupportsCopy,
    SupportsFilesystem,
    SupportsMove,
    SupportsReadRange,
    SupportsRealpath,
    WorkspaceBackend,
    WorkspaceCommand,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
    validate_timeout,
)

__all__ = ('HostWorkspaceBackend', 'host_realpath')

_MAX_CAPTURE_BYTES = 10 * 1024 * 1024
"""Ceiling on the combined stdout and stderr a single command may produce."""

_READ_CHUNK_BYTES = 1024 * 1024
_OUTPUT_DRAIN_GRACE = 2.0
"""How long to keep reading a command's pipes after the direct child has exited."""

# Before anyio 4.15, on asyncio, `Process.wait()` and `aclose()` also wait for the output pipes to close
# (https://github.com/agronholm/anyio/issues/1174), so a command that leaves a background child holding
# stdout open (`sleep 30 & echo done`) would hang `run()` until that child exits. On those versions
# `_wait_for_exit` polls `returncode` and `_close` closes our pipe ends first. Delete this workaround
# once `anyio>=4.15` is the minimum.
_ANYIO_WAITS_FOR_PIPES = tuple(int(part) for part in version('anyio').split('.')[:2]) < (4, 15)
_EXIT_POLL_INTERVAL = 0.005
_SPAWN_GRACE = 5.0
_REAP_GRACE = 2.0

_R = TypeVar('_R')


def _waits_for_pipes() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:  # pragma: no cover - only reached on Trio, which CI does not run
        return False
    return _ANYIO_WAITS_FOR_PIPES


async def _shielded(awaitable: Awaitable[None], deadline: float) -> None:
    """Finish or cancel bounded work even when the caller is cancelled."""
    timed_out = False

    async def child() -> None:
        nonlocal timed_out
        # A child owns the operation until completion: native Task.cancel() cannot interrupt its shield.
        with anyio.move_on_after(max(0, deadline - anyio.current_time()), shield=True) as scope:
            await awaitable
        timed_out = scope.cancel_called

    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(child)
    except BaseExceptionGroup as group:
        # The child's own error, as a single exception rather than a group.
        error = group.exceptions[0]
        error.__suppress_context__ = True
        raise error
    if timed_out:
        raise TimeoutError('local workspace subprocess operation exceeded its grace period')


def _check_command_form(command: WorkspaceCommand, *, shell: bool) -> None:
    if isinstance(command, str):
        if not shell:
            raise TypeError('a string command requires shell=True; pass an argv sequence otherwise')
    elif shell:
        raise TypeError('an argv sequence cannot be combined with shell=True; pass a single command string')


def _deadline_passed(absolute_deadline: float | None) -> bool:
    return absolute_deadline is not None and anyio.current_time() >= absolute_deadline


def _startup_timed_out(error: BaseException, absolute_deadline: float | None) -> bool:
    return isinstance(error, TimeoutError) and _deadline_passed(absolute_deadline)


def _raise_command_timeout(
    timeout: float,
    stdout_buffer: bytearray,
    stderr_buffer: bytearray,
    *,
    error: TimeoutError,
    denial: PermissionError | None,
    child_denial: PermissionError | None,
) -> NoReturn:
    stdout = stdout_buffer.decode('utf-8', errors='replace')
    stderr = stderr_buffer.decode('utf-8', errors='replace')
    if child_denial is not None:
        raise WorkspaceTimeoutError(
            f'command timed out after {timeout:g}s; killing its process group and the direct child '
            'was denied, so the command may still be running',
            stdout=stdout,
            stderr=stderr,
        ) from child_denial
    if denial is not None:
        raise WorkspaceTimeoutError(
            f'command timed out after {timeout:g}s; killing its process group was '
            'denied, so only the direct child was killed and grandchildren may survive',
            stdout=stdout,
            stderr=stderr,
        ) from denial
    raise WorkspaceTimeoutError(
        f'command timed out after {timeout:g}s and was killed',
        stdout=stdout,
        stderr=stderr,
    ) from error


_MAX_SYMLINKS = 40
"""Symlinks `_share_target` follows before failing, so a long chain can't stop short of its target."""
_LOCAL_DRIVE = re.compile(r'(\\\\[?.]\\)?([a-z]:|volume\{[0-9a-f-]+\})?', re.IGNORECASE)
"""A drive on this machine: a letter or volume, maybe with the extended-length prefix, or none (a relative path)."""


def host_realpath(path: str | PathLike[str]) -> str:
    """`os.path.realpath`, except that on Windows a symlink from a local drive to a network share stops at its target.

    Following such a link would make Windows connect to the share, which can send the user's credentials to its host.
    The result is then the share path joined with the rest of `path`, unresolved, so that part may still hold links.
    Raises `OSError` past 40 links on the way, where `os.path.realpath` would not. Elsewhere it is `os.path.realpath`.
    """
    raw = fspath(path)
    return (os.name == 'nt' and _share_target(raw)) or os.path.realpath(raw)


def _share_target(path: str) -> str | None:
    """Where the Windows `path` leads when a symlink on the way from a local drive points at a network share.

    `None` when none does, or when `path` is on a share already, which resolving it connects to anyway.
    """
    drive, rest = ntpath.splitdrive(os.path.abspath(path))
    if not _LOCAL_DRIVE.fullmatch(drive):
        return None
    # Components still to walk, last first, so each step pops in constant time.
    location, parts, links = drive + '\\', rest.split('\\')[:0:-1], 0
    while parts:
        location = ntpath.join(location, parts.pop())
        try:
            target = os.readlink(location)
        except FileNotFoundError:
            return None  # Nothing under a missing component is a link.
        except OSError:
            continue
        links += 1
        if links > _MAX_SYMLINKS:
            raise OSError(errno.ELOOP, 'too many symbolic links', path)
        if not _LOCAL_DRIVE.fullmatch(ntpath.splitdrive(target)[0]):
            return ntpath.normpath(ntpath.join(target, *reversed(parts)))
        drive, rest = ntpath.splitdrive(ntpath.normpath(ntpath.join(ntpath.dirname(location), target)))
        location = drive + '\\'
        parts += rest.split('\\')[:0:-1]
    return None


@dataclass
class _FileLock:
    lock: anyio.Lock = field(default_factory=anyio.Lock)
    users: int = 0
    unfinished: threading.Event | None = None
    """Set once the thread of an operation its caller stopped waiting for returns; the next holder waits for it."""


class _FileOperation(Generic[_R]):
    """A file operation for a worker thread, which can outlive the call that started it."""

    def __init__(self, func: Callable[[], _R]):
        self._func = func
        self._state = threading.Lock()
        self._started = False
        self._abandoned = False
        self.finished = threading.Event()

    def __call__(self) -> _R:
        with self._state:
            if self._abandoned:
                # The caller gave up before this thread got to it, so nothing waits for it and it must not run.
                raise RuntimeError('file operation abandoned before it started')
            self._started = True
        try:
            return self._func()
        finally:
            self.finished.set()

    def abandon(self) -> bool:
        """Stop it from starting if it hasn't yet; return whether its thread is still running."""
        with self._state:
            self._abandoned = True
            return self._started and not self.finished.is_set()


async def _wait_for(event: threading.Event) -> None:
    # Abandoning the waiting thread when cancelled is harmless: it only waits.
    with abandon_threads_on_cancel():
        await run_in_executor(event.wait)


class HostWorkspaceBackend(
    WorkspaceBackend,
    SupportsCommands,
    SupportsFilesystem,
    SupportsReadRange,
    SupportsRealpath,
    SupportsMove,
    SupportsCopy,
):
    """What `LocalWorkspaceBackend` and `WindowsWorkspaceBackend` share: subprocesses and files on this machine.

    Subclasses start a command and stop its process tree the platform's way.
    """

    _provider: ClassVar[str]
    """The `WorkspaceRef` provider."""
    _inherited_env: ClassVar[tuple[str, ...]]
    """Variables of this process every command gets, so it finds the host's tools and configuration."""

    def __init__(self, working_dir: str | Path, *, env: Mapping[str, str] | None = None):
        expanded = Path(working_dir).expanduser()
        # Absolute from here on, so a later change of the process's directory cannot move the workspace.
        # Symlinks are left for `working_dir()` to resolve on first use.
        absolute = expanded if expanded.is_absolute() else Path.cwd() / expanded
        self._working_dir = absolute
        # Resolved on first use, not here, because capabilities build backends inside the event loop.
        self._resolved_working_dir: Path | None = None
        # The ref has a stable lexical spelling, but the live directory retains the original
        # path: a symlink followed by `..` has different kernel and lexical meanings.
        self._ref = WorkspaceRef(provider=self._provider, id=os.path.normpath(absolute))
        self._env = {name: os.environ[name] for name in self._inherited_env if name in os.environ} | dict(env or {})
        self._file_locks: dict[str, _FileLock] = {}

    async def _spawn(self, command: WorkspaceCommand, working_dir: Path, env: Mapping[str, str]) -> anyio.abc.Process:
        """Start `command` with stdin at EOF and both output streams piped, so its process tree can be stopped."""
        raise NotImplementedError

    def _kill_tree(self, process: anyio.abc.Process) -> tuple[PermissionError | None, PermissionError | None]:
        """Kill the command's process tree, or else the direct child; return the tree and child kill denials."""
        raise NotImplementedError

    def _open_for_read(self, target: Path) -> int:
        """Open a file to read without blocking on a FIFO or device."""
        raise NotImplementedError

    @property
    def ref(self) -> WorkspaceRef:
        return self._ref

    def _ensure_alive(self) -> Path:
        root = self._resolved_working_dir or self._working_dir.resolve()
        if not root.is_dir():
            raise WorkspaceUnavailableError(f'local workspace directory {self._working_dir!s} does not exist')
        self._resolved_working_dir = root
        return root

    async def _get_working_dir(self) -> Path:
        return await run_in_executor(self._ensure_alive)

    async def working_dir(self) -> str:
        return str(await self._get_working_dir())

    @staticmethod
    def _path(path: str) -> Path:
        target = Path(path)
        if not target.is_absolute():
            raise ValueError(f'path must be absolute, got {path!r}')
        return target

    @asynccontextmanager
    async def _file_lock(self, *paths: str) -> AsyncGenerator[list[_FileLock]]:
        """Serialize this backend's reads and writes of the files at `paths`.

        A write truncates in place from a worker thread, so parallel tool calls on the same file
        would otherwise interleave into mixed content or read a partial file. Keyed by the real
        path so aliases share a lock; an entry lives while someone holds or waits on it, or while
        the thread of an abandoned operation on it may still run.
        Several files are locked in order of their keys, so two calls on the same files can't deadlock.
        """
        keys = sorted({await run_in_executor(host_realpath, path) for path in paths})
        entries = [self._file_locks.setdefault(key, _FileLock()) for key in keys]
        for entry in entries:
            entry.users += 1
        try:
            async with AsyncExitStack() as stack:
                for entry in entries:
                    await stack.enter_async_context(entry.lock)
                for entry in entries:
                    if entry.unfinished is not None:
                        await _wait_for(entry.unfinished)
                        entry.unfinished = None
                yield entries
        finally:
            for key, entry in zip(keys, entries):
                entry.users -= 1
                if not entry.users and (entry.unfinished is None or entry.unfinished.is_set()):
                    del self._file_locks[key]

    async def _run_locked(self, func: Callable[[], _R], *paths: str) -> _R:
        """Run the file operation `func` in a worker thread, keeping the files at `paths` locked until it returns.

        A tool or hook timeout, or a custom executor set by `Agent.using_thread_executor()`, stops waiting
        for the thread when the call is cancelled, but the thread runs on. The call still raises right away,
        and the next call on these files waits for the thread, so an abandoned write can't land after a later one.
        """
        operation = _FileOperation(func)
        async with self._file_lock(*paths) as entries:
            try:
                return await run_in_executor(operation)
            except BaseException:
                if operation.abandon():
                    for entry in entries:
                        entry.unfinished = operation.finished
                raise

    # File operations run in a thread: filesystem calls block, and must not stall the event loop.

    async def read_bytes(self, path: str) -> bytes:
        return await self._read(path)

    async def read_range(self, path: str, *, offset: int = 0, length: int) -> bytes:
        if type(self).read_bytes is not HostWorkspaceBackend.read_bytes:
            # A subclass's policy on reads, or its change to the bytes, applies here too.
            return (await self.read_bytes(path))[offset : offset + length]
        return await self._read(path, offset, length)

    async def _read(self, path: str, offset: int = 0, length: int | None = None) -> bytes:
        def read() -> bytes:
            self._ensure_alive()
            fd = self._open_for_read(self._path(path))
            # Check before wrapping: `os.fdopen` would reject a directory without closing the fd.
            try:
                status = os.fstat(fd)
                if stat_module.S_ISDIR(status.st_mode):
                    raise IsADirectoryError(path)
                if not stat_module.S_ISREG(status.st_mode):
                    raise OSError(f'not a regular file: {path!r}')
                with open(fd, 'rb', closefd=False) as file:
                    if length is None:
                        return file.read()
                    # A huge offset can't be sought. A file in `/proc` can report no size and have contents, though
                    # never this many.
                    if offset >= (status.st_size or 2**40):
                        return b''
                    file.seek(offset)
                    data = bytearray()
                    # `read(n)` reserves `n` bytes up front, so ask for no more than a chunk.
                    while chunk := file.read(min(_READ_CHUNK_BYTES, length - len(data))):
                        data += chunk
                    return bytes(data)
            finally:
                os.close(fd)

        return await self._run_locked(read, path)

    async def write_bytes(self, path: str, data: bytes) -> None:
        """Write bytes to a file, creating missing parents and writing through an existing symlink.

        The file is rewritten in place. Reads and writes of one file through this backend are
        serialized; other processes and commands can still interleave with them.
        """

        def write() -> None:
            target = self._path(path)
            self._ensure_alive()
            self._make_parents(target, path)
            with suppress(FileNotFoundError):
                # Opening a FIFO or device for writing would block or write somewhere unexpected.
                mode = target.stat().st_mode
                if not stat_module.S_ISREG(mode) and not stat_module.S_ISDIR(mode):
                    raise OSError(f'not a regular file: {path!r}')
            target.write_bytes(data)

        await self._run_locked(write, path)

    @staticmethod
    def _make_parents(target: Path, path: str) -> None:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except FileExistsError as error:
            # Only the parent itself existing as a file gets here; deeper ones raise `NotADirectoryError`.
            raise NotADirectoryError(path) from error

    async def stat(self, path: str) -> FileEntry:
        def stat() -> FileEntry:
            self._ensure_alive()
            target = self._path(path)
            info = target.stat()
            size = info.st_size
            is_dir = stat_module.S_ISDIR(info.st_mode)
            return FileEntry(name=target.name, path=path, is_dir=is_dir, size=None if is_dir else size)

        return await run_in_executor(stat)

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        def list_entries() -> list[FileEntry]:
            self._ensure_alive()
            entries: list[FileEntry] = []
            # `os.scandir`, not `Path.iterdir`: each `DirEntry` carries the type and stat data the
            # directory read already returned, so an ordinary entry costs one syscall instead of
            # the three that `iterdir` plus `is_dir` plus `stat` make.
            with os.scandir(self._path(path)) as scan:
                children = sorted(scan, key=lambda child: child.path)
            for child in children:
                try:
                    is_dir = child.is_dir()
                except OSError:
                    # A symlink loop has no resolvable target; keep the entry, not the failure.
                    is_dir = False
                try:
                    # stat, not lstat: a symlinked file reports its target's size, matching `stat()`.
                    size = None if is_dir else child.stat().st_size
                except OSError:
                    # A broken symlink in the directory must not fail the whole listing.
                    size = None
                entries.append(FileEntry(name=child.name, path=child.path, is_dir=is_dir, size=size))
            return entries

        return await run_in_executor(list_entries)

    async def make_dir(self, path: str) -> None:
        def make() -> None:
            target = self._path(path)
            self._ensure_alive()
            target.mkdir(parents=True, exist_ok=True)

        await run_in_executor(make)

    async def remove(self, path: str) -> None:
        def remove() -> None:
            target = self._path(path)
            root = self._ensure_alive()
            # Never allow a recursive delete to take the workspace itself or its parents. Compared by file identity:
            # on a case-insensitive filesystem `Path.resolve` keeps the spelling it is given, so `<base>/WS` names a
            # root at `<base>/ws` without resolving to it. A missing target falls through to `unlink`'s error.
            if not target.is_symlink():
                with suppress(FileNotFoundError):
                    target_stat = target.stat()
                    if any(os.path.samestat(target_stat, candidate.stat()) for candidate in (root, *root.parents)):
                        raise ValueError('cannot remove the workspace root or its ancestor')
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink()  # files and symlinks (even to directories) unlink

        await run_in_executor(remove)

    async def move(self, src: str, dst: str) -> None:
        """Move with `os.replace`, which is atomic within one filesystem, or else copy, keeping who can read it, and remove.

        A move across filesystems whose group can't be kept raises `PermissionError` and leaves `src` in place.
        """

        def move() -> None:
            source, destination = self._path(src), self._path(dst)
            self._ensure_alive()
            self._make_parents(destination, dst)
            try:
                os.replace(source, destination)
            except OSError as error:
                if error.errno != errno.EXDEV:
                    raise
                # Across filesystems, copy beside `dst` and replace it, as `copy` does, so a symlink at `dst` is
                # replaced rather than written through; only then is `src` removed.
                _replace_with_copy(source, destination, keep_access=True)
                if source.is_dir() and not source.is_symlink():
                    shutil.rmtree(source)
                else:
                    source.unlink()

        await self._run_locked(move, src, dst)

    async def copy(self, src: str, dst: str) -> None:
        """Copy beside `dst`, then `os.replace` the copy into place.

        `dst` changes at once and symlinks are copied as symlinks. Only data, mode and timestamps are copied: no
        extended attributes, and, as with `cp`, no setuid and setgid bits.
        """

        def copy() -> None:
            source, destination = self._path(src), self._path(dst)
            self._ensure_alive()
            self._make_parents(destination, dst)
            _replace_with_copy(source, destination)

        await self._run_locked(copy, src, dst)

    async def exists(self, path: str) -> bool:
        def check() -> bool:
            self._ensure_alive()
            return self._path(path).exists()

        return await run_in_executor(check)

    async def realpath(self, path: str) -> str:
        def resolve() -> str:
            self._ensure_alive()
            return host_realpath(str(self._path(path)))

        return await run_in_executor(resolve)

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        return await self._run(command, shell=shell, env=env, timeout=timeout, cwd=None)

    async def _run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool,
        env: Mapping[str, str] | None,
        timeout: float | None,
        cwd: str | None,
    ) -> CommandResult:
        validate_timeout(timeout)
        merged_env = {**self._env, **(env or {})}
        _check_command_form(command, shell=shell)

        working_dir = await self._start_dir(cwd)
        # Directory preparation is not command time; process startup still counts, so a
        # process spawned after the deadline is terminated by the existing cleanup path.
        absolute_deadline = None if timeout is None else anyio.current_time() + timeout
        process: anyio.abc.Process | None = None

        async def spawn() -> None:
            # Assigned here, not returned, so the cleanup below reaches a process that finished
            # starting after the caller was cancelled.
            nonlocal process
            process = await self._spawn(command, working_dir, merged_env)

        try:
            # Startup has its own finite bound, which the command deadline does not shorten: cancelling
            # asyncio's process creation part-way kills only the direct child and leaks its pipes.
            await _shielded(spawn(), anyio.current_time() + _SPAWN_GRACE)
            if _deadline_passed(absolute_deadline):
                raise TimeoutError
        except (FileNotFoundError, PermissionError) as error:
            if (result := await self._program_error_result(command, error)) is None:
                raise
            return result
        except BaseException as error:
            if process is not None:
                await self._terminate(process)
            if _startup_timed_out(error, absolute_deadline):
                raise WorkspaceTimeoutError(f'command timed out after {timeout:g}s during startup') from error
            raise
        running_process = process
        assert running_process is not None

        stdout_buffer = bytearray()
        stderr_buffer = bytearray()

        try:
            exit_code = await self._wait_and_collect_output(
                running_process, stdout_buffer, stderr_buffer, absolute_deadline
            )
            await _shielded(self._close(running_process), anyio.current_time() + _REAP_GRACE)
        except BaseException as error:
            denial, child_denial = await self._terminate(running_process)
            # Without a command timeout, a `TimeoutError` is only a stalled reap's grace period.
            if isinstance(error, TimeoutError) and timeout is not None:
                _raise_command_timeout(
                    timeout, stdout_buffer, stderr_buffer, error=error, denial=denial, child_denial=child_denial
                )
            raise
        # A process can still finish after its working directory is deleted; don't report
        # that as an ordinary exit from a live workspace.
        await self._get_working_dir()
        return CommandResult(
            exit_code=exit_code,
            stdout=stdout_buffer.decode('utf-8', errors='replace'),
            stderr=stderr_buffer.decode('utf-8', errors='replace'),
        )

    async def _start_dir(self, cwd: str | None) -> Path:
        """Where a command starts: `cwd`, else the working directory, which is checked to still exist either way."""
        working_dir = await self._get_working_dir()
        return working_dir if cwd is None else Path(cwd)

    async def _program_error_result(
        self, command: WorkspaceCommand, error: FileNotFoundError | PermissionError
    ) -> CommandResult | None:
        """The result for a program that is missing or not executable, or `None` when `error` isn't about the program."""
        if isinstance(error, FileNotFoundError):
            # A deleted workspace directory raises `WorkspaceUnavailableError` here.
            await self._get_working_dir()
        # Like `sh`, a program that is missing (127) or not executable (126) is a normal result.
        # Only the program itself: an unusable working directory raises the same error types and must still raise.
        if isinstance(command, str) or error.filename != command[0]:
            return None
        missing = isinstance(error, FileNotFoundError)
        return CommandResult(
            exit_code=127 if missing else 126,
            stdout='',
            stderr=f'{command[0]}: {"command not found" if missing else "Permission denied"}\n',
        )

    async def _wait_and_collect_output(
        self,
        process: anyio.abc.Process,
        stdout_buffer: bytearray,
        stderr_buffer: bytearray,
        absolute_deadline: float | None,
    ) -> int:
        """Wait for the command to exit while collecting both pipes; raise `TimeoutError` at the deadline."""
        stdout_pipe, stderr_pipe = process.stdout, process.stderr
        assert stdout_pipe is not None and stderr_pipe is not None
        remaining = None if absolute_deadline is None else absolute_deadline - anyio.current_time()
        exit_code: int | None = None
        overflowed = False

        async def collect(stream: anyio.abc.ByteReceiveStream, buffer: bytearray, other_buffer: bytearray) -> None:
            # Output is collected and returned whole in `CommandResult`; it is not streamed to the caller.
            nonlocal overflowed
            async for chunk in stream:
                buffer.extend(chunk)
                if len(buffer) + len(other_buffer) > _MAX_CAPTURE_BYTES:
                    # Stop the group rather than raise inside it, so the error below leaves this
                    # method as a plain `WorkspaceError` instead of an `ExceptionGroup`.
                    overflowed = True
                    tg.cancel_scope.cancel()
                    return

        with anyio.move_on_after(remaining):
            # Both pipes must be drained at once or a full unread pipe can block the command.
            async with anyio.create_task_group() as tg:
                tg.start_soon(collect, stdout_pipe, stdout_buffer, stderr_buffer)
                tg.start_soon(collect, stderr_pipe, stderr_buffer, stdout_buffer)
                exit_code = await self._wait_for_exit(process)
                # The command has exited; keep reading for a short grace period in case a background
                # child still holds a pipe open. The deadline above still bounds the grace period.
                tg.cancel_scope.deadline = anyio.current_time() + _OUTPUT_DRAIN_GRACE
        if overflowed:
            # Keep a small preview from each stream without retaining the entire oversized capture.
            raise WorkspaceOutputLimitError(
                "local workspace output exceeded 10 MiB safety limit; redirect the command's "
                'output to a file and read part of it instead',
                limit=_MAX_CAPTURE_BYTES,
                stdout=stdout_buffer[: 64 * 1024].decode('utf-8', errors='replace'),
                stderr=stderr_buffer[: 64 * 1024].decode('utf-8', errors='replace'),
            )
        if exit_code is None:
            raise TimeoutError
        return exit_code

    async def _wait_for_exit(self, process: anyio.abc.Process) -> int:
        """Return the exit code as soon as the command itself exits, whatever its children do with the pipes."""
        if not _waits_for_pipes():
            exit_code = await process.wait()
        else:
            while (exit_code := process.returncode) is None:
                await anyio.sleep(_EXIT_POLL_INTERVAL)
        # Subprocess APIs report -N, whereas shells report signal deaths as 128+N.
        return 128 - exit_code if exit_code < 0 else exit_code

    async def _close(self, process: anyio.abc.Process) -> None:
        """Release the process's pipes and reap it, without waiting for the pipes to close."""
        if _waits_for_pipes():
            # What anyio 4.15's `aclose()` does; the transport is only reachable through asyncio's
            # private `Process._transport`.
            transport = cast(
                asyncio.SubprocessTransport,
                process._process._transport,  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]
            )
            for fd in (1, 2):
                pipe = transport.get_pipe_transport(fd)
                assert pipe is not None  # `run` always spawns with `stdout=PIPE, stderr=PIPE`
                pipe.close()
        await process.aclose()

    async def _terminate(self, process: anyio.abc.Process) -> tuple[PermissionError | None, PermissionError | None]:
        """Kill the process tree, or else the direct child, and reap it; return the tree and child kill denials.

        When both kills are denied, return without reaping.
        """
        denial, child_denial = self._kill_tree(process)
        if child_denial is not None:
            # Skip the reap: nothing can force the exit it waits for, and once cancelled
            # `Process.aclose()` shields that wait, so `_REAP_GRACE` cannot bound it.
            return denial, child_denial
        # Teardown must not hold a cancelled caller indefinitely if a pipe or reap stalls.
        with suppress(TimeoutError):
            await _shielded(self._close(process), anyio.current_time() + _REAP_GRACE)
        return denial, None


def _refuse_non_regular_files(source: Path) -> None:
    """Refuse a device, FIFO or socket at or inside `source`, as `read_bytes` does: reading one may never end."""
    if source.is_symlink():
        return
    if source.is_dir():
        entries = [Path(root, name) for root, _, files in os.walk(source) for name in files]
    else:
        entries = [source]
    for entry in entries:
        mode = entry.lstat().st_mode
        if not (stat_module.S_ISREG(mode) or stat_module.S_ISLNK(mode)):
            raise OSError(f'not a regular file: {str(entry)!r}')


_ACCESS_ACL = 'system.posix_acl_access'
"""The extended attribute Linux keeps a file's POSIX access ACL in."""


def _copy_entry(source: Path, copy: Path) -> None:
    """Copy `source` to `copy` with only its data, mode and timestamps, and a symlink as a symlink.

    No extended attributes are copied, so neither Linux file capabilities nor ACLs, and, as with `cp` without
    `-p`, setuid and setgid are cleared, and a file's sticky bit: the copy belongs to this process, so a setuid
    program copied would run as it.
    """
    if source.is_symlink():
        # Windows makes a file symlink unless told otherwise, and the target may not exist from `copy`.
        copy.symlink_to(os.readlink(source), target_is_directory=source.is_dir())
        return
    status = source.stat()
    special = stat_module.S_ISUID | stat_module.S_ISGID
    if source.is_dir():
        copy.mkdir()
        for entry in source.iterdir():
            _copy_entry(entry, copy / entry.name)
    else:
        special |= stat_module.S_ISVTX
        shutil.copyfile(source, copy)
    # After the entries, so a read-only directory can still be filled and its times are the source's.
    os.chmod(copy, stat_module.S_IMODE(status.st_mode) & ~special)
    os.utime(copy, ns=(status.st_atime_ns, status.st_mtime_ns))


def _keep_access(source: Path, copy: Path) -> None:
    """Give each entry at or inside `copy` the group and POSIX access ACL of its counterpart in `source`.

    A moved file keeps who can read it. The copy gets this process's group, or a setgid directory's, so a `0640`
    file would be readable by that group, and, on Linux, an access ACL made from its directory's default ACL,
    which may let others read it. A group this process can't set raises `PermissionError`.
    """
    pairs = [(source, copy)]
    if copy.is_dir() and not copy.is_symlink():
        copied_entries = [Path(root, name) for root, dirs, files in os.walk(copy) for name in (*dirs, *files)]
        pairs += [(source / entry.relative_to(copy), entry) for entry in copied_entries]
    for original, copied in pairs:
        group = original.lstat().st_gid
        if copied.lstat().st_gid != group:
            os.chown(copied, -1, group, follow_symlinks=False)
        if hasattr(os, 'getxattr') and not copied.is_symlink():
            _keep_access_acl(original, copied)


def _keep_access_acl(source: Path, copy: Path) -> None:
    """Give `copy` the POSIX access ACL of `source`, or none when `source` has none."""
    try:
        acl = os.getxattr(source, _ACCESS_ACL)
    except OSError as error:
        if error.errno not in (errno.ENODATA, errno.ENOTSUP):
            raise
        try:
            os.removexattr(copy, _ACCESS_ACL)
        except OSError as removal_error:
            if removal_error.errno not in (errno.ENODATA, errno.ENOTSUP):
                raise
    else:
        os.setxattr(copy, _ACCESS_ACL, acl)


def _replace_with_copy(source: Path, destination: Path, *, keep_access: bool = False) -> None:
    """Copy `source` beside `destination`, then `os.replace` it into place, so `destination` changes at once.

    The copy is made in a fresh `0700` directory, so no one else can open it before its mode is copied from
    `source`, less setuid and setgid, and with `keep_access`, as for a move, its group and access ACL. A symlink is
    copied as a symlink, at the top and inside a tree, and a symlink at `destination` is replaced rather than
    written through.
    """
    _refuse_non_regular_files(source)
    staging = Path(tempfile.mkdtemp(prefix='.pydantic-ai-', suffix='.tmp', dir=destination.parent))
    try:
        # A fixed name, never `destination`'s: on Windows, joining a name such as `C:report.txt` leaves `staging`.
        temporary = staging / 'payload'
        _copy_entry(source, temporary)
        if keep_access:
            _keep_access(source, temporary)
        os.replace(temporary, destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
