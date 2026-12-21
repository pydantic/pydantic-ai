"""`Workspace`, what tools and hooks get as `ctx.workspace`: a backend plus path resolution and text helpers."""

from __future__ import annotations as _annotations

import base64
import functools
import inspect
import ntpath
import posixpath
import shlex
import uuid
import weakref
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, ClassVar, Concatenate, Literal, ParamSpec, Protocol, TypeVar, cast, overload

import anyio
from opentelemetry.trace import Span
from opentelemetry.util.types import AttributeValue
from typing_extensions import get_protocol_members

from pydantic_ai._media_types import media_type_for_file_name
from pydantic_ai._run_context import RunContext, get_current_run_context
from pydantic_ai._telemetry import core_span_records_content, open_core_span, traces_core_spans
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import Authority, BinaryContent, WorkspaceSource

from ._authority_paths import (
    AUTHORITY_RANK,
    AuthorityLayer,
    is_within,
    layer_authority,
    lowest_authority,
    merge_path_authority,
)
from .protocol import (
    CommandResult,
    FileEntry,
    SupportsCommands,
    SupportsCopy,
    SupportsFilesystem,
    SupportsMove,
    SupportsPlatform,
    SupportsRealpath,
    SupportsRunInDirectory,
    WorkspaceBackend,
    WorkspaceCommand,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspacePlatform,
    WorkspaceRef,
    validate_timeout,
)
from .unavailable import UnavailableWorkspace

# Set while a workspace call's span is open, so the calls it makes in turn, through wrapped layers or for its own
# checks (a `run`'s `stat` of its `cwd`, a `move`'s `realpath`s), add no spans of their own.
_IN_TRACED_CALL: ContextVar[bool] = ContextVar('_IN_TRACED_CALL', default=False)


@dataclass
class _CallPaths:
    """The paths a traced call's `operation` was sent to its backend with, from the base `Workspace` methods."""

    operation: str
    paths: set[str] = field(default_factory=set[str])


# Set while a traced call that records content runs. `file.path` is the path the backend was asked for, as each base
# method resolved it (a `resolve` override included), whichever layers the call went through, and with no backend
# call made only for telemetry.
_CALL_PATHS: ContextVar[_CallPaths | None] = ContextVar('_CALL_PATHS', default=None)

# The operations `_traced` made, so `Workspace.__init_subclass__` wraps only the overrides it hasn't.
_TRACED_METHODS: weakref.WeakSet[Callable[..., Any]] = weakref.WeakSet()


def _note_path(operation: str, path: str) -> None:
    """Note that the traced call sent `operation` to a backend with `path`.

    Other operations it makes on the way, such as `move` removing its source, don't count.
    """
    call = _CALL_PATHS.get()
    if call is not None and call.operation == operation:
        call.paths.add(path)


def _sending(workspace: Workspace, operation: str, path: str) -> str:
    """Return `path`, noting it if `workspace` sends it to its backend, not to a workspace it wraps.

    The workspace it wraps resolves the path again, and maybe differently, with its own `resolve`.
    """
    if not isinstance(workspace._backend, Workspace):  # pyright: ignore[reportPrivateUsage]
        _note_path(operation, path)
    return path


_TRACED_OPERATIONS = (
    'run',
    'read_bytes',
    'write_bytes',
    'stat',
    'list_dir',
    'make_dir',
    'remove',
    'move',
    'copy',
    'exists',
    'realpath',
)
"""The operations a call on a workspace is traced as, each as one `workspace {operation}` span."""

_W = TypeVar('_W', bound='Workspace')
_P = ParamSpec('_P')
_R = TypeVar('_R')


def _argument(args: tuple[Any, ...], kwargs: Mapping[str, Any], position: int, name: str) -> Any:
    """An argument of a call made through the `Workspace` signature, given by position or by name."""
    return args[position] if len(args) > position else kwargs.get(name)


def _command_content(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, AttributeValue]:
    """The command a `run` call gave, as it gave it.

    Read at the outermost layer, before any wrapper rewrites it: a sandbox wrapper can add `env` to the argv it
    passes on (`BubblewrapWorkspace` adds `--setenv NAME VALUE`), and `env` is never recorded.
    """
    command = _argument(args, kwargs, 0, 'command')
    # Semantic conventions: `process.command_line` is the command as one string, set only when it is one; an argv is
    # `process.command_args`, never joined into a line just for telemetry.
    if isinstance(command, str):
        return {'process.command_line': command}
    if isinstance(command, Sequence):
        return {'process.command_args': tuple(cast(Sequence[str], command))}
    # Anything else, such as an iterator, is the call's to read: reading it here would use it up.
    return {}


def _given_by_the_tool(workspace: Workspace, run: RunContext[Any]) -> bool:
    """Whether `workspace` is the run's own workspace, under layers that leave tracing to it.

    A call that opens its span lower down came through a layer that wasn't traced, such as a `staticmethod`
    override, which may have rewritten its command: `BubblewrapWorkspace` moves `env` into the argv it passes on.
    """
    layer = run.workspace
    while layer is not workspace:
        backend = layer._backend  # pyright: ignore[reportPrivateUsage]
        if layer._traces_own_calls or not isinstance(backend, Workspace):  # pyright: ignore[reportPrivateUsage]
            return False
        layer = backend
    return True


def _record_result(
    span: Span, result: object, operation: str, args: tuple[Any, ...], kwargs: Mapping[str, Any]
) -> None:
    """Record what a call that succeeded did: the size of the file it read or wrote, or the command's exit code."""
    if operation == 'write_bytes' and isinstance(data := _argument(args, kwargs, 1, 'data'), (bytes, bytearray)):
        span.set_attribute('file.size', len(data))
    elif isinstance(result, CommandResult):
        span.set_attribute('process.exit.code', result.exit_code)
    elif isinstance(result, bytes):
        span.set_attribute('file.size', len(result))


async def _call_in_span(
    workspace: Workspace,
    operation: str,
    run: RunContext[Any],
    call: Callable[[], Awaitable[_R]],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> _R:
    """Make `call`, a call to `operation` with `args` and `kwargs`, inside its `workspace {operation}` span."""
    content: dict[str, AttributeValue] = {}
    call_paths: _CallPaths | None = None
    if core_span_records_content(run):
        if operation == 'run':
            if _given_by_the_tool(workspace, run):
                # An argument it can't read, such as one an override's default fills in, records nothing:
                # telemetry never fails the call.
                with suppress(Exception):
                    content = _command_content(args, kwargs)
        else:
            call_paths = _CallPaths(operation)
    token = _IN_TRACED_CALL.set(True)
    try:
        with open_core_span(run, f'workspace {operation}', content=content) as span:
            paths_token = _CALL_PATHS.set(call_paths)
            try:
                result = await call()
                _record_result(span, result, operation, args, kwargs)
                return result
            except FileNotFoundError as error:
                # A missing file is an answer, often to a probe for a file that may not exist, not a failure: it
                # leaves the status unset, like a non-zero exit code. Raised once the span ends.
                span.set_attribute('error.type', 'FileNotFoundError')
                missing = error
            finally:
                _CALL_PATHS.reset(paths_token)
                # A call that sent several paths, such as a wrapper checking the same name in another workspace
                # first, records none: one span can't say which the call was about.
                if call_paths is not None and len(call_paths.paths) == 1:
                    span.set_attribute('file.path', next(iter(call_paths.paths)))
                # Read at the end: a sandbox backend creates its environment, and gets its ref, on its first call.
                # The outermost layer's, as on the run span.
                if span.is_recording() and (ref := workspace.ref) is not None:
                    span.set_attributes(
                        {'pydantic_ai.workspace.provider': ref.provider, 'pydantic_ai.workspace.id': ref.id}
                    )
    finally:
        _IN_TRACED_CALL.reset(token)
    raise missing


def _traced(
    operation: str,
) -> Callable[
    [Callable[Concatenate[_W, _P], Coroutine[Any, Any, _R]]], Callable[Concatenate[_W, _P], Coroutine[Any, Any, _R]]
]:
    """Trace each call to a `Workspace` operation as `workspace {operation}`, on the tracer of the run making it.

    Only the call a tool or hook makes opens one: the calls it makes in turn add none, whichever layer of wrappers
    they go through. The run is the current run context: the run whose hook or tool made the call, also when several
    runs share the workspace. A call outside a run, such as on `result.workspace` after it, records nothing.
    """

    def decorate(
        method: Callable[Concatenate[_W, _P], Coroutine[Any, Any, _R]],
    ) -> Callable[Concatenate[_W, _P], Coroutine[Any, Any, _R]]:
        @functools.wraps(method)
        async def traced(self: _W, /, *args: _P.args, **kwargs: _P.kwargs) -> _R:
            # Uninstrumented, the call is just the method's: nothing about `self` is read.
            run = get_current_run_context()
            if run is None or not traces_core_spans(run) or _IN_TRACED_CALL.get() or not self.attached:
                return await method(self, *args, **kwargs)
            return await _call_in_span(
                self, operation, run, functools.partial(method, self, *args, **kwargs), args, kwargs
            )

        _TRACED_METHODS.add(traced)
        return traced

    return decorate


__all__ = ('LoadedText', 'RefusedText', 'Workspace', 'WorkspacePaths', 'WrapperWorkspace', 'lowest_authority_under')


@dataclass(frozen=True, kw_only=True)
class LoadedText:
    """A file [`Workspace.load_text`][pydantic_ai.workspaces.Workspace.load_text] read, with its authority attached."""

    text: str
    """The file's text."""

    source: WorkspaceSource
    """Where the text came from and its authority: pass it as the source of a capability part holding the text."""


@dataclass(frozen=True, kw_only=True)
class RefusedText:
    """A file [`Workspace.load_text`][pydantic_ai.workspaces.Workspace.load_text] didn't read: its authority is below what the caller needs."""

    path: str
    """The path that was refused."""

    authority: Authority
    """The file's authority in the workspace."""

    reason: str
    """Why it was refused, for a warning or error the operator reads. It names `path`, not the `label` the model sees."""


class WorkspacePaths(Protocol):
    """The path functions for a workspace's paths: `posixpath`, or `ntpath` on a `'windows'` workspace."""

    @property
    def sep(self) -> str: ...

    def isabs(self, s: str, /) -> bool: ...

    def join(self, a: str, /, *paths: str) -> str: ...

    def normpath(self, path: str, /) -> str: ...

    def normcase(self, s: str, /) -> str: ...

    def relpath(self, path: str, start: str | None = None, /) -> str: ...

    def dirname(self, p: str, /) -> str: ...

    def basename(self, p: str, /) -> str: ...

    def splitdrive(self, p: str, /) -> tuple[str, str]: ...


_SHELL_READ_CHUNK_BYTES = 64 * 1024
_SHELL_READ_ATTEMPTS = 3
_SHELL_WRITE_CHUNK_CHARS = 64 * 1024
"""Maximum base64 characters embedded in one shell command.

Linux limits one `execve` argument to 128 KiB, independently of `ARG_MAX`. Leaving half of
that for quoting and the command template keeps fallback writes below the lower limit.
"""

_SHELL_MAX_SYMLINKS = 40
"""Symlinks `realpath` follows before giving up, as Linux does (`MAXSYMLINKS`), so a link loop ends."""

_SHELL_CLEANUP_TIMEOUT = 10
"""Maximum time spent removing an interrupted fallback write's temporary files."""

_LINE_BREAKS = ('\n', '\r', '\u2028', '\u2029')
"""Line breaks a listing parsed line by line, including with `str.splitlines`, could split one name at."""

# Exit codes the shell filesystem's own path checks use to report a path-level failure: 100 plus
# the matching Linux errno, outside the small codes `sh`, `base64` and `find` return themselves
# (dash exits 2 on a failed redirection), so a utility failure is never mistaken for a missing path.
_SHELL_EXIT_NOT_FOUND = 102
_SHELL_EXIT_EXISTS = 117
_SHELL_EXIT_NOT_DIRECTORY = 120
_SHELL_EXIT_IS_DIRECTORY = 121
_SHELL_EXIT_NOT_REGULAR = 122
_SHELL_EXIT_PERMISSION = 113

# Inspect each existing ancestor before `mkdir -p`; shell utilities' diagnostic wording is not portable.
_SHELL_CHECK_PARENTS = (
    'while [ "$parent" != / ]; do '
    f'if test -e "$parent" && ! test -d "$parent"; then exit {_SHELL_EXIT_NOT_DIRECTORY}; fi; '
    f'if test -d "$parent"; then test -w "$parent" || exit {_SHELL_EXIT_PERMISSION}; break; fi; '
    'parent=${parent%/*}; [ -n "$parent" ] || parent=/; done; '
)


class _DamagedOutputError(WorkspaceError):
    pass


def _damaged(path: str) -> WorkspaceError:
    return _DamagedOutputError(f'shell filesystem returned damaged or incomplete output for {path!r}')


def _size(text: str, path: str) -> int:
    if not text.strip().isdigit():
        raise _damaged(path)
    return int(text)


def _decode(encoded: str, size: int, path: str) -> bytes:
    """Decode base64 command output (text-safe for any bytes), refusing anything but exactly `size` bytes.

    A truncated or damaged stream can still decode, and a file can shrink mid-read; never return a partial result.
    """
    try:
        data = base64.b64decode(encoded)
    except ValueError:
        raise _damaged(path) from None
    if len(data) != size:
        raise _damaged(path)
    return data


def _decode_sized(output: str, path: str) -> bytes:
    """Decode a size line followed by base64."""
    size, _, encoded = output.partition('\n')
    return _decode(encoded, _size(size, path), path)


_SHELL_TOOLS = ('base64', 'cp', 'dd', 'find', 'mkdir', 'mv', 'readlink', 'rm', 'wc')
"""The utilities `_ShellFilesystem` runs, beyond `sh` builtins."""


class _ShellFilesystem(SupportsFilesystem):
    """Derive filesystem operations from a backend's command-execution primitive.

    This is the portability floor for command-capable workspaces. Backends should implement
    `SupportsFilesystem` when their provider has a native API: native calls avoid the shell's
    utility assumptions and the base64 transfer overhead used here to preserve arbitrary bytes.

    It needs a POSIX `sh` with `test` and `printf`, plus `base64`, `cp`, `dd`, `mv`, `rm`, `mkdir`,
    `find` and `wc`, and `readlink` for `realpath`. A path under a directory the command cannot search reads as missing:
    `test -e` cannot tell a permission error from a missing path.
    """

    def __init__(self, backend: SupportsCommands):
        self._backend = backend

    async def read_bytes(self, path: str) -> bytes:
        # The size bounds the read, so a file growing meanwhile can't make it run on.
        size: int | None = None
        for _ in range(_SHELL_READ_ATTEMPTS):
            entry = await self.stat(path)
            if entry.is_dir:
                raise IsADirectoryError(path)
            assert entry.size is not None
            # A file replaced after its size was read (a job publishing its status, say) is read again
            # at its new size; an unchanged size means the output itself was damaged.
            if entry.size == size:
                break
            size = entry.size
            try:
                return await self._read_chunks(shlex.quote(path), size, path, 'read')
            except _DamagedOutputError:
                pass
        raise await self._damaged_or_missing_tools(path)

    async def _damaged_or_missing_tools(self, path: str) -> WorkspaceError:
        # A missing `dd` or `base64` looks like damaged output: a pipe reports only its last command's status.
        tools = ' '.join(_SHELL_TOOLS)
        probe = await self._backend.run(
            f'for tool in {tools}; do command -v "$tool" >/dev/null 2>&1 || printf "%s " "$tool"; done', shell=True
        )
        missing = probe.stdout.split()
        if not missing:
            return _damaged(path)
        names = ', '.join(f'`{tool}`' for tool in missing)
        return WorkspaceError(
            f'The workspace has no {names}, which its file operations need: it has no native filesystem, so they '
            f'run as shell commands. Install them in the image (coreutils and findutils provide them).'
        )

    async def _read_chunks(self, source: str, size: int, path: str, what: str) -> bytes:
        data = bytearray()
        # One command per chunk keeps each command's output under the backend's output limit.
        for index in range((size + _SHELL_READ_CHUNK_BYTES - 1) // _SHELL_READ_CHUNK_BYTES):
            try:
                result = await self._backend.run(
                    f'dd if={source} bs={_SHELL_READ_CHUNK_BYTES} skip={index} count=1 2>/dev/null | base64',
                    shell=True,
                )
            except WorkspaceOutputLimitError as error:
                raise WorkspaceError(f'shell filesystem {what} exceeded command output limit for {path!r}') from error
            await self._raise_for_error(result, path)
            data.extend(_decode(result.stdout, min(_SHELL_READ_CHUNK_BYTES, size - len(data)), path))
        return bytes(data)

    async def write_bytes(self, path: str, data: bytes) -> None:
        # Stage beside the resolved target so a failed transfer leaves it intact.
        destination = await self.realpath(path)
        parent = posixpath.dirname(destination)
        temporary_path = posixpath.join(parent, f'.pydantic-ai-{uuid.uuid4().hex}.tmp')
        decoded_path = f'{temporary_path}.decoded'
        quoted_parent = shlex.quote(parent)
        quoted_temporary = shlex.quote(temporary_path)
        quoted_decoded = shlex.quote(decoded_path)
        encoded = base64.b64encode(data).decode()
        chunks = [
            encoded[start : start + _SHELL_WRITE_CHUNK_CHARS]
            for start in range(0, len(encoded), _SHELL_WRITE_CHUNK_CHARS)
        ]
        try:
            for index, chunk in enumerate(chunks or ['']):
                start = (
                    f'parent={quoted_parent}; {_SHELL_CHECK_PARENTS}'
                    f'test -w {quoted_parent} || ! test -e {quoted_parent} || exit {_SHELL_EXIT_PERMISSION}; '
                    f'mkdir -p {quoted_parent} && '
                    if index == 0
                    else ''
                )
                redirect = '>' if index == 0 else '>>'
                result = await self._backend.run(
                    f"{start}printf '%s' {shlex.quote(chunk)} {redirect} {quoted_temporary}", shell=True
                )
                await self._raise_for_error(result, path)

            quoted_destination = shlex.quote(destination)
            # Copy first to preserve mode bits, and stop if that fails (an unreadable file, say) rather
            # than replace the file with a default mode; commit only after decoding succeeds.
            result = await self._backend.run(
                f'if test -d {quoted_destination}; then status={_SHELL_EXIT_IS_DIRECTORY}; '
                # `mv` would replace a FIFO or device with a regular file; refuse as the local backend does.
                f'elif test -e {quoted_destination} && ! test -f {quoted_destination}; '
                f'then status={_SHELL_EXIT_NOT_REGULAR}; '
                f'elif test -e {quoted_destination} && ! test -w {quoted_destination}; '
                f'then status={_SHELL_EXIT_PERMISSION}; else '
                f'if test -f {quoted_destination}; then cp {quoted_destination} {quoted_decoded}; fi && '
                f'base64 -d < {quoted_temporary} > {quoted_decoded} '
                f'&& mv -f {quoted_decoded} {quoted_destination}; '
                f'status=$?; fi; rm -f {quoted_temporary} {quoted_decoded}; exit $status',
                shell=True,
            )
            await self._raise_for_error(result, path)
        except BaseException:
            # AnyIO cancellation is level-triggered, so a plain cleanup await would immediately
            # be cancelled again and replace the original exception. Shield only this bounded,
            # best-effort removal; the interrupted operation still propagates unchanged.
            with anyio.move_on_after(_SHELL_CLEANUP_TIMEOUT, shield=True):
                try:
                    await self._backend.run(f'rm -f {quoted_temporary} {quoted_decoded}', shell=True)
                except Exception:
                    pass
            raise

    async def stat(self, path: str) -> FileEntry:
        quoted_path = shlex.quote(path)
        # Follows a symlink to its target, like the other operations.
        result = await self._backend.run(
            f"if test -d {quoted_path}; then printf 'directory\\n'; "
            f'elif test -f {quoted_path}; then '
            f'test -r {quoted_path} || exit {_SHELL_EXIT_PERMISSION}; wc -c < {quoted_path}; '
            f'elif test -e {quoted_path}; then exit {_SHELL_EXIT_NOT_REGULAR}; '
            f'else exit {_SHELL_EXIT_NOT_FOUND}; fi',
            shell=True,
        )
        await self._raise_for_error(result, path, missing=True)
        output = result.stdout.strip()
        name = posixpath.basename(posixpath.normpath(path))
        if output == 'directory':
            return FileEntry(name=name, path=path, is_dir=True, size=None)
        return FileEntry(name=name, path=path, is_dir=False, size=_size(output, path))

    async def list_dir(self, path: str) -> tuple[FileEntry, ...]:
        listing = await self._list_paths(path)
        # POSIX filenames are bytes; preserve undecodable names for a round trip via os.fsencode.
        entries = listing.decode(errors='surrogateescape').split('\0')
        # Each entry is `<d|-><path>`: whether it is a directory, following a symlink to its target.
        return tuple(
            FileEntry(name=posixpath.basename(entry[1:]), path=entry[1:], is_dir=entry[0] == 'd', size=None)
            for entry in sorted((entry for entry in entries if entry), key=lambda entry: entry[1:])
        )

    async def _list_paths(self, path: str) -> bytes:
        quoted_path = shlex.quote(path)
        # Keep the scratch file in the environment's temp directory (which needn't be /tmp).
        temporary_path = f'"${{TMPDIR:-/tmp}}/.pydantic-ai-{uuid.uuid4().hex}.list"'
        # `test` and `printf` rather than `find -printf`, which BusyBox and macOS lack.
        mark = ' -exec sh -c \'for f do test -d "$f" && d=d || d=-; printf "%s%s\\000" "$d" "$f"; done\' sh {} +'
        # Do not pipe `find` into `base64`: a POSIX shell reports only `base64`'s exit status and
        # could turn a failed traversal into a successful partial listing. The temporary file keeps
        # `find`'s status authoritative, and the trap removes it on every shell exit path.
        paged = False
        completed = False
        try:
            result = await self._backend.run(
                f'file={temporary_path}; trap \'rm -f "$file"\' EXIT HUP INT TERM; '
                f'if ! test -d {quoted_path}; then '
                f'test -e {quoted_path} && exit {_SHELL_EXIT_NOT_DIRECTORY}; exit {_SHELL_EXIT_NOT_FOUND}; fi; '
                f'find -H {quoted_path} -mindepth 1 -maxdepth 1{mark} > "$file" '
                f'&& size=$(wc -c < "$file") && printf "%s\\n" "$size" && '
                f'if [ "$size" -le {_SHELL_READ_CHUNK_BYTES} ]; then base64 < "$file"; '
                'else printf "PAGED\\n"; trap - EXIT HUP INT TERM; fi',
                shell=True,
            )
            completed = True
            size, separator, encoded = result.stdout.partition('\n')
            await self._raise_for_error(result, path, missing=True)
            if not separator or encoded.strip() != 'PAGED':
                return _decode_sized(result.stdout, path)
            paged = True
            return await self._read_chunks(temporary_path, _size(size, path), path, 'listing')
        finally:
            # A cancelled command may be killed before its EXIT trap runs. Paged listings also
            # keep the file alive across commands; shield only the bounded cleanup.
            with anyio.move_on_after(_SHELL_CLEANUP_TIMEOUT, shield=True):
                try:
                    if paged or not completed:
                        await self._backend.run(f'rm -f {temporary_path}', shell=True)
                except Exception:
                    pass

    async def make_dir(self, path: str) -> None:
        quoted_path = shlex.quote(path)
        # `mkdir -p` fails generically over an existing file; classify it like a native `mkdir`.
        result = await self._backend.run(
            f'if test -e {quoted_path} && ! test -d {quoted_path}; then exit {_SHELL_EXIT_EXISTS}; fi; '
            f'parent={shlex.quote(posixpath.dirname(path))}; {_SHELL_CHECK_PARENTS}'
            f'mkdir -p {quoted_path}',
            shell=True,
        )
        await self._raise_for_error(result, path)

    async def remove(self, path: str) -> None:
        root = await cast(WorkspaceBackend, self._backend).working_dir()
        # Refuse an ancestor before invoking `rm -rf`; never let removal of `.` destroy the environment.
        target = posixpath.join(await self.realpath(posixpath.dirname(path)), posixpath.basename(path))
        if root == target or root.startswith(target.rstrip('/') + '/'):
            raise ValueError('cannot remove the workspace root or its ancestor')
        quoted_path = shlex.quote(path)
        result = await self._backend.run(
            f'(test -e {quoted_path} || test -L {quoted_path}) && rm -rf {quoted_path}', shell=True
        )
        await self._raise_for_error(result, path, missing=True)

    async def exists(self, path: str) -> bool:
        result = await self._backend.run(f'test -e {shlex.quote(path)}', shell=True)
        # `test` exits 1 for "no"; anything else (a missing shell, a dropped SSH link) is a failure, not absence.
        if result.exit_code in (0, 1):
            return result.exit_code == 0
        raise WorkspaceError(
            result.stderr.strip() or f'could not check whether {path!r} exists (exit code {result.exit_code})'
        )

    async def realpath(self, path: str) -> str:
        # One round trip, resolving the way `os.path.realpath(strict=False)` does: walk the components
        # left to right, follow each symlink one level with `readlink` and walk its target in place of
        # the link, and let `..` climb the path resolved so far. A missing component is kept as
        # written and can still be climbed out of, after which symlinks resolve again. Past the link
        # limit, as in a loop, the rest is kept as written, like Python's loop handling. A link
        # `readlink` cannot read fails the call instead: kept as written, it would pass a root check
        # for a path that leads outside. The result is base64-encoded because command substitution
        # would drop a trailing newline from a name.
        result = await self._backend.run(
            f'rest={shlex.quote(path.lstrip("/"))}; resolved=; links=0; '
            'while [ -n "$rest" ]; do '
            'case "$rest" in */*) part="${rest%%/*}"; rest="${rest#*/}";; *) part="$rest"; rest=;; esac; '
            'case "$part" in ""|.) ;; ..) resolved="${resolved%/*}";; *) '
            f'if [ "$links" -lt {_SHELL_MAX_SYMLINKS} ] && [ -L "$resolved/$part" ]; then '
            'links=$((links + 1)); '
            'target=$(readlink -n -- "$resolved/$part" && printf x) || exit 1; target="${target%x}"; '
            'case "$target" in /*) resolved=;; esac; rest="$target/$rest"; '
            'else resolved="$resolved/$part"; fi;; esac; done; '
            'value="${resolved:-/}"; printf %s "$value" | wc -c; printf %s "$value" | base64',
            shell=True,
        )
        await self._raise_for_error(result, path)
        # Keep undecodable POSIX name bytes, as `list_dir` does, so its paths resolve too.
        return _decode_sized(result.stdout, path).decode(errors='surrogateescape')

    async def _raise_for_error(self, result: CommandResult, path: str, *, missing: bool = False) -> None:
        if result.exit_code == 0:
            return
        if result.exit_code == _SHELL_EXIT_NOT_FOUND:
            raise FileNotFoundError(path)
        if result.exit_code == _SHELL_EXIT_NOT_DIRECTORY:
            raise NotADirectoryError(path)
        if result.exit_code == _SHELL_EXIT_IS_DIRECTORY:
            raise IsADirectoryError(path)
        if result.exit_code == _SHELL_EXIT_EXISTS:
            raise FileExistsError(path)
        if result.exit_code == _SHELL_EXIT_NOT_REGULAR:
            raise OSError(f'not a regular file: {path!r}')
        if result.exit_code == _SHELL_EXIT_PERMISSION:
            raise PermissionError(path)
        if missing and not await self.exists(path):
            raise FileNotFoundError(path)
        message = result.stderr.strip() or f'shell filesystem operation failed for {path!r}'
        raise WorkspaceError(message)


class Workspace(WorkspaceBackend):
    """The workspace API tools and hooks use as `ctx.workspace`: the backend's operations, relative paths, and text."""

    _traces_own_calls: ClassVar[bool] = True
    """Whether a subclass's own operations are traced; `DurableWorkspace` traces them in the activity instead."""

    def __init__(self, backend: WorkspaceBackend):
        self._backend = backend

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not cls._traces_own_calls:
            return
        # A subclass that overrides an operation, such as a wrapper that calls `self.wrapped` instead of `super()`,
        # still opens the call's one span, so what it calls in turn nests under it instead of showing as calls of
        # their own. Only a plain `async def` is wrapped, here or from a mixin: any other form (a `staticmethod`,
        # `classmethod`, callable object, or a sync function returning an awaitable) is left exactly as it is, and
        # the layers it calls trace the call.
        for operation in _TRACED_OPERATIONS:
            method = inspect.getattr_static(cls, operation, None)
            if inspect.isfunction(method) and inspect.iscoroutinefunction(method) and method not in _TRACED_METHODS:
                setattr(cls, operation, _traced(operation)(cast(Any, method)))

    @property
    def backend(self) -> WorkspaceBackend:
        """The provider backend underneath every wrapper, for access to provider-specific functionality."""
        backend = self._backend
        return backend.backend if isinstance(backend, Workspace) else backend

    @property
    def read_only(self) -> bool:
        """Whether this workspace refuses commands and file changes, so tools can leave those out."""
        return isinstance(self._backend, Workspace) and self._backend.read_only

    @property
    def authority(self) -> Authority:
        """The [authority][pydantic_ai.messages.Authority] of this workspace's files, so capabilities know how to send their text.

        `'operator'` unless an [`AuthorityWorkspace`][pydantic_ai.workspaces.AuthorityWorkspace] wrapper lowers it;
        with several, the lowest wins. Tools work the same either way. A wrapper's `authority` mapping can set
        other levels for some paths: ask [`authority_of`][pydantic_ai.workspaces.Workspace.authority_of] for a
        given file's.

        Set authority with `AuthorityWorkspace`. Overriding this property on another wrapper changes neither
        `authority_of` nor what the layers around that wrapper report, so its files would keep a higher level.
        """
        return lowest_authority(level for level, _ in self._authority_layers())

    def _authority_layers(self) -> list[AuthorityLayer]:
        """The authority each wrapper sets, innermost first."""
        backend = self._backend
        return backend._authority_layers() if isinstance(backend, Workspace) else []

    async def _resolve_path_authority(
        self, path_authority: Mapping[str, Authority], level: Authority, root: str
    ) -> dict[str, Authority]:
        """A wrapper's keys, each at the location it's written and at the real path it leads to.

        A key that's a link also covers its target, but no higher than the link's location would be without that key:
        a link inside a lower path mustn't raise whatever it points at. A link outside the workspace has no such cap.
        """
        written = merge_path_authority(
            [(await self.resolve(key, base=root), key_level) for key, key_level in path_authority.items()]
        )
        resolved = list(written.items())
        for key, key_level in written.items():
            real_key = await self.realpath(key)
            if real_key != key:
                others: dict[str, Authority] = {
                    other: other_level for other, other_level in written.items() if other != key
                }
                sep = self.paths.sep
                in_workspace = any(is_within(key, zone, sep=sep) for zone in (root, *others))
                cap = layer_authority(key, (level, others), sep=sep) if in_workspace else key_level
                resolved.append((real_key, lowest_authority((key_level, cap))))
        return merge_path_authority(resolved)

    async def authority_of(self, path: str, *, configured_roots: Sequence[str] = ()) -> Authority:
        """The [authority][pydantic_ai.messages.Authority] of the file at `path`, so a capability knows how to send its text.

        A file in the working directory has [`authority`][pydantic_ai.workspaces.Workspace.authority], unless a
        wrapper's `authority` mapping sets another level for a directory or file containing it: the most specific path
        wins, and with several wrappers, the lowest of their levels. A path outside the working directory that no
        wrapper's mapping contains is outside the workspace, so its level is `'none'`.

        `configured_roots` are directories the operator named in code, such as a skills library or a folder of agent
        definitions, which may be outside the working directory. A path in one counts as in the workspace: it gets the
        level of the `authority` mapping entry covering it, if any, and otherwise `authority`. A configured root never
        raises a level, so a lowered workspace lowers it too:

        ```python {test="skip - needs a workspace with these files" lint="skip"}
        await workspace.authority_of('/srv/skills/review/SKILL.md')  # 'none': outside the working directory
        await workspace.authority_of('/srv/skills/review/SKILL.md', configured_roots=['/srv/skills'])  # 'operator'
        ```

        The path is resolved like file methods resolve it, and the level is the lower of where it's written and
        where it leads: a symlink in the workspace takes the lower of its own level and its target's, so a link
        can't raise its target's level, nor launder a lower one. A link that only another link's target leads
        through, in a chain of links, isn't seen: `realpath` resolves a chain at once. On a backend whose
        [`realpath`][pydantic_ai.workspaces.Workspace.realpath] can't follow symlinks, only the path as written
        counts.

        The answer reflects the filesystem now: call it when reading the file, and keep the level with the text,
        rather than asking again when the text is sent.

        An override must accept `configured_roots` and pass it on: one that ignores it puts every configured root
        back at `'none'`.
        """
        if isinstance(configured_roots, str):
            raise UserError(
                f'`configured_roots` takes a sequence of directories, not one string: got {configured_roots!r}.'
            )
        if home_relative := [root for root in configured_roots if root.startswith('~')]:
            raise UserError(
                f'`configured_roots` are workspace paths, so `~` is not expanded: got {home_relative[0]!r}. '
                'Pass an absolute path.'
            )
        root = await self.working_dir()
        layers = await self._resolved_authority_layers(root)
        if configured_roots:
            layers.append(('operator', await self._configured_roots_layer(configured_roots, root, layers)))
        written = await self.resolve(path)
        target = await self.realpath(written)
        return await self._authority_at(written, target, root, layers)

    @overload
    async def load_text(
        self,
        path: str,
        *,
        require: Literal['none'] = 'none',
        configured_roots: Sequence[str] = (),
        label: str | None = None,
        encoding: str = 'utf-8',
    ) -> LoadedText: ...

    @overload
    async def load_text(
        self,
        path: str,
        *,
        require: Authority,
        configured_roots: Sequence[str] = (),
        label: str | None = None,
        encoding: str = 'utf-8',
    ) -> LoadedText | RefusedText: ...

    async def load_text(
        self,
        path: str,
        *,
        require: Authority = 'none',
        configured_roots: Sequence[str] = (),
        label: str | None = None,
        encoding: str = 'utf-8',
    ) -> LoadedText | RefusedText:
        """Read the text file at `path` with its [authority][pydantic_ai.workspaces.Workspace.authority_of] attached, or refuse it.

        Use it for anything a capability loads from a workspace, so the text never carries more authority than its
        file. Configuration that only works at the operator's authority, such as a definition that becomes
        instructions or code the agent imports, passes `require='operator'`: a file below that comes back as a
        [`RefusedText`][pydantic_ai.workspaces.RefusedText] with a `reason` to show, unread.

        Args:
            path: The file to read.
            require: The lowest authority the caller accepts. The default, `'none'`, never refuses.
            configured_roots: Directories the operator named in code, as for
                [`authority_of`][pydantic_ai.workspaces.Workspace.authority_of].
            label: The path to show the model instead of `path`, as for
                [`WorkspaceSource.from_workspace`][pydantic_ai.messages.WorkspaceSource.from_workspace].
            encoding: The text encoding; undecodable bytes raise `UnicodeDecodeError`.

        Raises:
            WorkspaceError: Resolving the file's authority failed, for example because the workspace is unavailable
                or timed out. This raises rather than refusing, so a run doesn't go on without its configuration.
            OSError: Resolving the authority or reading an accepted file failed. A refused file isn't read, so
                `FileNotFoundError` only comes from a file that was accepted.
        """
        source = await WorkspaceSource.from_workspace(self, path, label=label, configured_roots=configured_roots)
        if AUTHORITY_RANK[source.authority] < AUTHORITY_RANK[require]:
            return RefusedText(
                path=path,
                authority=source.authority,
                reason=f"{path!r} has '{source.authority}' authority in the workspace, below the '{require}' it needs.",
            )
        return LoadedText(text=await self.read_text(path, encoding=encoding), source=source)

    async def _resolved_authority_layers(self, root: str) -> list[AuthorityLayer]:
        layers: list[AuthorityLayer] = []
        for level, path_authority in self._authority_layers():
            layers.append((level, await self._resolve_path_authority(path_authority, level, root)))
        return layers

    async def _configured_roots_layer(
        self, configured_roots: Sequence[str], root: str, layers: Sequence[AuthorityLayer]
    ) -> dict[str, Authority]:
        """An outermost layer that puts each configured root in the workspace, where it's written and where it leads.

        Where it's written, a root is at `'operator'`, so `layers` alone set the level of each path in it. A root that
        leads elsewhere caps its target at the lowest level `layers` give where it's written, where it leads and at each
        link on the way: a root reached through a link in a lowered path doesn't lift its target to `'operator'`, also
        when the target is read by its own path.
        """
        zones = [root, *(key for _, path_authority in layers for key in path_authority)]
        entries: list[tuple[str, Authority]] = []
        for configured_root in configured_roots:
            written = await self.resolve(configured_root, base=root)
            entries.append((written, 'operator'))
            if (target := await self.realpath(written)) != written:
                locations = [written, target, *await self._links_on_the_way(written, zones)]
                level = lowest_authority(
                    layer_authority(location, layer, sep=self.paths.sep) for location in locations for layer in layers
                )
                entries.append((target, level))
        return merge_path_authority(entries)

    async def _authority_at(self, written: str, target: str, root: str, layers: list[AuthorityLayer]) -> Authority:
        """The level of a path resolved to `written`, which leads to `target`; see `authority_of`."""
        zones = [root, *(key for _, path_authority in layers for key in path_authority)]
        paths = self.paths
        if not any(is_within(target, zone, sep=paths.sep) for zone in zones):
            return 'none'
        locations = [target]
        if target != written:
            # A symlink is on the way: count where each link is, not only where it leads.
            locations.extend(await self._links_on_the_way(written, zones))
        return lowest_authority(
            layer_authority(location, layer, sep=paths.sep) for location in locations for layer in layers
        )

    async def _links_on_the_way(self, written: str, zones: Sequence[str]) -> list[str]:
        """Each symlink on the way to `written` that is in one of `zones`.

        A link outside them, such as a system directory above the workspace, isn't the workspace's.
        """
        paths = self.paths
        drive, rest = paths.splitdrive(written)
        parent = drive + paths.sep
        links: list[str] = []
        for part in rest.split(paths.sep)[1:]:
            location = paths.join(parent, part)
            parent = await self.realpath(location)
            if parent != location and any(is_within(location, zone, sep=paths.sep) for zone in zones):
                links.append(location)
        return links

    async def _lowest_authority_under(self, directory: str) -> Authority:
        """See [`lowest_authority_under`][pydantic_ai.workspaces.lowest_authority_under]."""
        paths = self.paths
        root = await self.working_dir()
        written = await self.resolve(directory)
        target = await self.realpath(written)
        lowers = any(
            level != 'operator' or lowest_authority(entries.values()) != 'operator'
            for level, entries in self._authority_layers()
        )
        if not lowers and all(is_within(location, root, sep=paths.sep) for location in (written, target)):
            # No wrapper lowers any path, and the directory is in the working directory where it's written and where it
            # leads, so it's at `'operator'`.
            return 'operator'
        resolved_layers = await self._resolved_authority_layers(root)
        locations = {written.casefold(), target.casefold()}
        levels: list[Authority] = [await self._authority_at(written, target, root, resolved_layers)]
        for _, resolved in resolved_layers:
            levels.extend(
                entry_level
                for entry, entry_level in resolved.items()
                if any(is_within(entry.casefold(), location, sep=paths.sep) for location in locations)
            )
        return lowest_authority(levels)

    def durable_policy(self) -> tuple[object, ...]:
        """Configuration a durable unit must rebuild with this wrapper.

        Empty unless the wrapper's own arguments change what the unit does. Two workspaces of the
        same class with different values are different policies: a run-level workspace that a unit
        would not rebuild is rejected, rather than replaced by the construction-time one.
        """
        return ()

    @property
    def attached(self) -> bool:
        """Whether this workspace reaches an environment.

        `False` for an [`UnavailableWorkspace`][pydantic_ai.workspaces.UnavailableWorkspace] and for a run
        with no workspace attached.
        """
        backend = self._backend
        if isinstance(backend, Workspace):
            return backend.attached
        return not isinstance(backend, UnavailableWorkspace)

    @property
    def ref(self) -> WorkspaceRef | None:
        """The environment's [`WorkspaceRef`][pydantic_ai.workspaces.WorkspaceRef], `None` until it exists."""
        return self._backend.ref

    @property
    def platform(self) -> WorkspacePlatform:
        """The backend's [shell and path syntax][pydantic_ai.workspaces.WorkspacePlatform]; `'posix'` unless it says otherwise."""
        backend = self._backend
        if isinstance(backend, Workspace):
            return backend.platform
        return backend.workspace_platform if isinstance(backend, SupportsPlatform) else 'posix'

    @property
    def paths(self) -> WorkspacePaths:
        """The path functions for this workspace's paths: `ntpath` on a `'windows'` workspace, else `posixpath`."""
        return ntpath if self.platform == 'windows' else posixpath

    @property
    def _filesystem(self) -> SupportsFilesystem:
        backend = self._backend
        if isinstance(backend, SupportsFilesystem):
            return backend
        if isinstance(backend, SupportsCommands):
            # The backend may provide native filesystem methods later.
            return _ShellFilesystem(backend)
        members = get_protocol_members(SupportsFilesystem)
        missing = sorted(name for name in members if not hasattr(backend, name))
        if len(missing) < len(members):
            # A backend that meant to implement it but missed a method would otherwise get no hint which.
            raise UserError(
                'This workspace does not support filesystem operations: its backend implements only part of '
                f'`SupportsFilesystem` and lacks {", ".join(f"`{name}`" for name in missing)}.'
            )
        raise UserError(
            'This workspace does not support filesystem operations. Attach a backend that implements '
            '`SupportsFilesystem` or `SupportsCommands`.'
        )

    @_traced('run')
    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        cwd: str | None = None,
    ) -> CommandResult:
        """Run a command and wait for it.

        It starts in `cwd`, resolved like file paths, or the working directory by default. A missing `cwd`
        raises `FileNotFoundError`, and a file `NotADirectoryError`.
        There is no default `timeout`. Raises `UserError` if the backend can't run commands.
        """
        validate_timeout(timeout)
        if not isinstance(command, str) and not command:
            # Checked here so every backend reports it the same way, not as its SDK's own error.
            raise ValueError('command must not be empty')
        backend = self._backend
        if not isinstance(backend, SupportsCommands):
            raise UserError('This workspace does not support command execution.')
        if cwd is None:
            return await backend.run(command, shell=shell, env=env, timeout=timeout)
        if isinstance(backend, Workspace):
            # Passed on, so wrappers (durable execution, sandboxes) see it.
            return await backend.run(command, shell=shell, env=env, timeout=timeout, cwd=cwd)
        if isinstance(backend, SupportsRunInDirectory):
            directory = await self._start_dir(cwd, command, shell=shell)
            return await backend.run_in_directory(command, cwd=directory, shell=shell, env=env, timeout=timeout)
        if self.platform == 'windows':
            raise UserError(
                "A `'windows'` workspace backend must implement `SupportsRunInDirectory` to run a command in a "
                'directory: there is no `sh` to change directory with.'
            )
        return await backend.run(
            await self._command_in(cwd, command, shell=shell), shell=shell, env=env, timeout=timeout
        )

    async def _start_dir(self, cwd: str, command: WorkspaceCommand, *, shell: bool) -> str:
        """`cwd` resolved, once it is known to be a directory."""
        if isinstance(command, str) != shell:
            # Checked before the directory, so a mismatch is a `TypeError`, as without `cwd`.
            raise TypeError('a string command requires `shell=True`, and an argv sequence `shell=False`')
        cwd = await self.resolve(cwd)
        if not (await self.stat(cwd)).is_dir:
            raise NotADirectoryError(cwd)
        return cwd

    async def _command_in(self, cwd: str, command: WorkspaceCommand, *, shell: bool) -> WorkspaceCommand:
        """`command` changed to start in `cwd`, through the shell, so it works on any backend."""
        cwd = await self._start_dir(cwd, command, shell=shell)
        if isinstance(command, str):
            return f'cd -- {shlex.quote(cwd)} || exit\n{command}'
        return ['/bin/sh', '-c', 'cd -- "$1" || exit; shift; exec "$@"', 'sh', cwd, *command]

    async def working_dir(self) -> str:
        """The default working directory, which relative paths resolve against."""
        return await self._backend.working_dir()

    async def resolve(self, path: str, *, base: str | None = None) -> str:
        """Join `path` onto `base` (default: the working directory) and normalize it as text.

        The only I/O is asking the backend for its working directory when `base` is omitted.

        Symlinks are not followed and `..` can escape `base`, so this confines nothing; use
        [`realpath`][pydantic_ai.workspaces.Workspace.realpath] to learn where a path actually leads.
        """
        paths = self.paths
        if base is not None and not self._is_absolute(base):
            raise ValueError(f'base must be an absolute path, got {base!r}')
        if self._is_absolute(path):
            return paths.normpath(path)
        return paths.normpath(paths.join(base or await self.working_dir(), path))

    def _is_absolute(self, path: str) -> bool:
        r"""Whether `path` names a location without the working directory: on Windows, with its drive.

        `\x` is relative to the working directory's drive there, which `ntpath.join` keeps.
        """
        paths = self.paths
        return paths.isabs(path) and (self.platform == 'posix' or paths.splitdrive(path)[0] != '')

    @_traced('read_bytes')
    async def read_bytes(self, path: str) -> bytes:
        """Read a file's contents as bytes."""
        return await self._filesystem.read_bytes(_sending(self, 'read_bytes', await self.resolve(path)))

    @_traced('write_bytes')
    async def write_bytes(self, path: str, data: bytes) -> None:
        """Write bytes to a file, creating missing parents and replacing existing contents."""
        await self._filesystem.write_bytes(_sending(self, 'write_bytes', await self.resolve(path)), data)

    @_traced('stat')
    async def stat(self, path: str) -> FileEntry:
        """Return metadata for a file or directory."""
        return await self._filesystem.stat(_sending(self, 'stat', await self.resolve(path)))

    @_traced('list_dir')
    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        """List the entries of a directory (non-recursive)."""
        return await self._filesystem.list_dir(_sending(self, 'list_dir', await self.resolve(path)))

    @_traced('make_dir')
    async def make_dir(self, path: str) -> None:
        """Create a directory, including missing parents."""
        await self._filesystem.make_dir(_sending(self, 'make_dir', await self.resolve(path)))

    @_traced('remove')
    async def remove(self, path: str) -> None:
        """Remove a file, or a directory and its contents."""
        await self._filesystem.remove(_sending(self, 'remove', await self.resolve(path)))

    @_traced('move')
    async def move(self, src: str, dst: str) -> None:
        """Move or rename a file or directory to `dst`, replacing a file there.

        `dst` is the new path, never a directory to move into: a directory there raises `IsADirectoryError`, and a
        file there when `src` is a directory raises `NotADirectoryError`. Missing parents of `dst` are created. A
        missing `src` raises `FileNotFoundError`. Moving the working directory or one of its ancestors, or moving a
        directory into itself, raises `ValueError`.

        Uses the backend's [`SupportsMove`][pydantic_ai.workspaces.SupportsMove]: `LocalWorkspaceBackend` renames
        with `os.replace`, which is atomic within one filesystem, and moves a symlink as itself. Without it, it
        copies with the backend's [`SupportsCopy`][pydantic_ai.workspaces.SupportsCopy], or else through the file
        methods as [`copy`][pydantic_ai.workspaces.Workspace.copy] does, and then removes `src`, which is not
        atomic; a new name that differs from `src` only in case goes through a temporary
        sibling, so the file survives on a filesystem that ignores case. It never runs a command.

        Under durable execution, a move that finished before its result was recorded runs again on retry, finds
        `src` gone and raises `FileNotFoundError`, though the move worked.
        """
        source, destination = await self.resolve(src), await self.resolve(dst)
        backend = self._backend
        if isinstance(backend, Workspace):
            if not self._transfers_through_file_methods():
                # The wrapped workspace checks the paths, and the policies of the wrappers inside it apply.
                return await backend.move(source, destination)
            self._refuse_bypassing_a_transfer_policy('move')
        # Here, not before: a call refused above, or passed on to the workspace this wraps, is noted where it's sent.
        _note_path('move', source)
        source_is_dir = await self._check_transfer(source, destination, 'move')
        native = None if isinstance(backend, Workspace) else backend
        if isinstance(native, SupportsMove):
            await native.move(source, destination)
        elif not source_is_dir and await self._differ_only_in_case(source, destination):
            await self._move_to_other_case(source, destination)
        elif isinstance(native, SupportsCopy):
            await native.copy(source, destination)
            await self.remove(source)
        else:
            await self._copy_through_file_methods(source, destination, is_dir=source_is_dir, mover=None)
            await self.remove(source)

    @_traced('copy')
    async def copy(self, src: str, dst: str) -> None:
        """Copy a file, or a directory tree, to `dst`, replacing a file there.

        `dst` and the errors are as for [`move`][pydantic_ai.workspaces.Workspace.move]: copying the working
        directory or one of its ancestors, or copying a directory into itself, raises `ValueError`.

        Uses the backend's [`SupportsCopy`][pydantic_ai.workspaces.SupportsCopy]: `LocalWorkspaceBackend` copies
        beside `dst` and renames the copy into place, so `dst` changes at once, and copies symlinks as symlinks.
        Without it, it reads each file and writes it to its new path, making directories with `make_dir`. If the
        backend has [`SupportsMove`][pydantic_ai.workspaces.SupportsMove], each file is written beside its new path
        and moved into place, so no file is seen half-written. It never runs a command.

        The file methods can't make a symlink, so without the backend's own copy a symlink is replaced by a copy
        of what it leads to, and a symlink to a directory inside a copied tree raises `OSError` before anything is
        written. A wrapper that overrides the file methods copies through them, and a symlink at `dst` then raises
        `FileExistsError` before anything changes, as removing the link and writing the file aren't one step it
        checks. A listed entry that isn't a direct child of its directory, such as a name with a line break that a
        backend's listing split in two, raises [`WorkspaceError`][pydantic_ai.workspaces.WorkspaceError] before
        anything is written. If a tree copy fails partway, the part of `dst` it wrote is removed.
        """
        source, destination = await self.resolve(src), await self.resolve(dst)
        backend = self._backend
        if isinstance(backend, Workspace):
            if not self._transfers_through_file_methods():
                # The wrapped workspace checks the paths, and the policies of the wrappers inside it apply.
                return await backend.copy(source, destination)
            self._refuse_bypassing_a_transfer_policy('copy')
        # Here, not before: a call refused above, or passed on to the workspace this wraps, is noted where it's sent.
        _note_path('copy', source)
        source_is_dir = await self._check_transfer(source, destination, 'copy')
        native = None if isinstance(backend, Workspace) else backend
        if isinstance(native, SupportsCopy):
            await native.copy(source, destination)
        else:
            mover = native if isinstance(native, SupportsMove) else None
            await self._copy_through_file_methods(source, destination, is_dir=source_is_dir, mover=mover)

    def _transfers_through_file_methods(self) -> bool:
        """Whether `move` and `copy` must use this workspace's own file methods rather than its backend's."""
        return False

    def _refuse_bypassing_a_transfer_policy(self, verb: Literal['move', 'copy']) -> None:
        """Refuse to build `verb` from file methods past a wrapped workspace whose policy is only its own `verb`."""
        layer = self._backend
        while isinstance(layer, Workspace):
            overrides = getattr(type(layer), verb) is not getattr(Workspace, verb)
            if overrides and not layer._transfers_through_file_methods():
                outer, inner = type(self).__name__, type(layer).__name__
                raise UserError(
                    f'Cannot {verb} through `{outer}`: the wrapped `{inner}` overrides `{verb}` but none of its file '
                    f'methods, so building `{verb}` from them would bypass its policy. Override `{verb}` in `{outer}` '
                    f"too, or apply `{inner}`'s policy in its file methods."
                )
            layer = layer._backend

    async def _differ_only_in_case(self, source: str, destination: str) -> bool:
        """Whether `source` and `destination`, with their parents' symlinks resolved, differ only in case."""
        paths = self.paths
        real_source = paths.join(await self.realpath(paths.dirname(source)), paths.basename(source))
        real_destination = paths.join(await self.realpath(paths.dirname(destination)), paths.basename(destination))
        return real_source != real_destination and real_source.casefold() == real_destination.casefold()

    async def _move_to_other_case(self, source: str, destination: str) -> None:
        """Move the file `source` to `destination`, a spelling of it that differs only in case.

        On a filesystem that ignores case both name one file, so writing it onto `destination` and then removing
        `source` would remove the only copy. The file goes through a temporary sibling instead, which works whether
        or not the filesystem folds case: on one that doesn't, `destination` is another file and is replaced.
        """
        paths = self.paths
        # Refuse a symlink at `destination` through a wrapper before anything changes; the result is not needed here.
        await self._replaces_symlink(destination)
        temporary = paths.join(paths.dirname(destination), f'.pydantic-ai-{uuid.uuid4().hex}.tmp')
        data = await self.read_bytes(source)
        try:
            await self.write_bytes(temporary, data)
            await self.remove(source)
        except BaseException:
            # `source` is still there, so the temporary is only a duplicate. Shield only this bounded removal.
            with anyio.move_on_after(_SHELL_CLEANUP_TIMEOUT, shield=True), suppress(Exception):
                await self.remove(temporary)
            raise
        try:
            await self._copy_file_through_file_methods(temporary, destination, mover=None)
        except BaseException:
            # Put the file back where it was. If the workspace refuses that too, the temporary holds the only copy
            # and stays.
            with anyio.move_on_after(_SHELL_CLEANUP_TIMEOUT, shield=True), suppress(Exception):
                await self.write_bytes(source, data)
                await self.remove(temporary)
            raise
        await self.remove(temporary)

    async def _replaces_symlink(self, destination: str) -> bool:
        """Whether `destination` is a symlink, refusing one when this workspace wraps another."""
        paths = self.paths
        # `write_bytes` writes through a symlink, so a link at `destination` is replaced rather than its target.
        real_parent = await self.realpath(paths.dirname(destination))
        if await self.realpath(destination) == paths.join(real_parent, paths.basename(destination)):
            return False
        if isinstance(self._backend, Workspace):
            # A wrapper can't remove the link and write a file as one step it authorizes, so a write it refuses
            # at `destination` after the removal would lose the link: refuse before touching anything.
            raise FileExistsError(
                f'cannot replace a symlink at {destination!r} through {type(self).__name__}; remove it first'
            )
        return True

    async def _check_transfer(self, source: str, destination: str, verb: Literal['move', 'copy']) -> bool:
        """Refuse a move or copy that `move` and `copy` document as an error; return whether `source` is a directory."""
        paths = self.paths
        # Resolve the parents, not the entries, as `remove` does: a symlink at `src` is checked where it is.
        real_source = paths.join(await self.realpath(paths.dirname(source)), paths.basename(source))
        real_destination = paths.join(await self.realpath(paths.dirname(destination)), paths.basename(destination))
        # `normcase` folds case on Windows, whose filesystems ignore it, so no other spelling of the root gets past.
        if is_within(paths.normcase(await self.working_dir()), paths.normcase(real_source), sep=paths.sep):
            raise ValueError(f'cannot {verb} the workspace root or its ancestor')
        if self._is_onto_or_into(real_destination, real_source):
            raise ValueError(f'cannot {verb} {source!r} onto or into itself')
        source_is_dir = (await self.stat(source)).is_dir
        try:
            destination_is_dir = (await self.stat(destination)).is_dir
        except FileNotFoundError:
            return source_is_dir
        if destination_is_dir:
            raise IsADirectoryError(destination)
        if source_is_dir:
            raise NotADirectoryError(destination)
        return source_is_dir

    def _is_onto_or_into(self, destination: str, source: str) -> bool:
        """Whether `destination` is `source` or inside it, inside it in any case."""
        paths = self.paths
        if is_within(destination, source, sep=paths.sep):
            return True
        # A filesystem that ignores case would put `SRC/inner` inside `src`, so a destination inside the source in any
        # case is refused; on a case-sensitive one this also refuses a distinct `SRC/inner`, an accepted cost. Only
        # one that differs in case alone is let through, as a case-only rename.
        folded_destination = paths.normcase(destination).casefold()
        folded_source = paths.normcase(source).casefold()
        return folded_destination != folded_source and is_within(folded_destination, folded_source, sep=paths.sep)

    async def _copy_through_file_methods(
        self, source: str, destination: str, *, is_dir: bool, mover: SupportsMove | None
    ) -> None:
        """Copy with this workspace's file methods, moving each file into place with `mover` when there is one."""
        if not is_dir:
            return await self._copy_file_through_file_methods(source, destination, mover=mover)
        plan = await self._plan_tree_copy(source, destination)
        # What this call created, in order, so a failed copy removes only that: a directory someone else makes in
        # the tree meanwhile, and what they put there, stays.
        created: list[str] = []
        created_dirs: set[str] = set()
        try:
            for directory in (destination, *(path for _, path, is_dir in plan if is_dir)):
                if not await self.exists(directory):
                    created.append(directory)
                    created_dirs.add(directory)
                await self.make_dir(directory)
            for entry_source, entry_destination, entry_is_dir in plan:
                if entry_is_dir:
                    continue
                # A file in a directory this call made is its own even before the write ends, so a partial one goes.
                ours = self.paths.dirname(entry_destination) in created_dirs
                if ours:
                    created.append(entry_destination)
                await self._copy_file_through_file_methods(entry_source, entry_destination, mover=mover)
                if not ours:
                    created.append(entry_destination)
        except BaseException:
            # Shield only this bounded removal of the partial copy, as the shell filesystem does.
            with anyio.move_on_after(_SHELL_CLEANUP_TIMEOUT, shield=True):
                await self._remove_created(created)
            raise

    async def _remove_created(self, created: list[str]) -> None:
        """Remove what a failed tree copy created, last first, keeping a directory someone else has put things in."""
        for path in reversed(created):
            with suppress(Exception):
                if (await self.stat(path)).is_dir and await self.list_dir(path):
                    continue
                await self.remove(path)

    async def _plan_tree_copy(self, source: str, destination: str) -> list[tuple[str, str, bool]]:
        """Every entry under `source`, parents first, with its new path and whether it is a directory.

        Walks the whole tree before anything is written, so a copy it refuses leaves nothing behind. It refuses
        `source` being a symlink to a directory that holds `destination`, as the copy would contain itself, and a
        symlink to a directory inside the tree: its target could be the tree itself, so following it might never
        end, and the file methods can't make a symlink.
        """
        paths = self.paths
        real_source = await self.realpath(source)
        real_destination = paths.join(await self.realpath(paths.dirname(destination)), paths.basename(destination))
        if self._is_onto_or_into(real_destination, real_source):
            raise ValueError(f'cannot copy {source!r} into itself')
        plan: list[tuple[str, str, bool]] = []
        pending = [(source, real_source, destination)]
        while pending:
            directory, real_directory, new_directory = pending.pop()
            for entry in await self.list_dir(directory):
                child = self._listed_child(directory, entry)
                new_path = paths.join(new_directory, entry.name)
                plan.append((child, new_path, entry.is_dir))
                if not entry.is_dir:
                    continue
                real_entry = paths.join(real_directory, entry.name)
                if await self.realpath(child) != real_entry:
                    raise OSError(
                        f'cannot copy {child!r}, a symlink to a directory, without a backend that copies itself'
                    )
                pending.append((child, real_entry, new_path))
        return plan

    def _listed_child(self, directory: str, entry: FileEntry) -> str:
        """The path of `entry` from `directory`'s listing, refusing one that isn't a direct child of it.

        A backend that parses its listing from text can split one odd name into entries that lead elsewhere, such as
        a relative path that resolves against the working directory, so a tree copy never plans from one.
        """
        paths = self.paths
        name = entry.name
        child = paths.normpath(paths.join(directory, name))
        odd_name = name in ('', '.', '..') or any(char in name for char in ('/', paths.sep, *_LINE_BREAKS))
        elsewhere = paths.dirname(child) != paths.normpath(directory) or paths.normpath(entry.path) != child
        if odd_name or elsewhere:
            raise WorkspaceError(
                f'cannot copy {directory!r}: its listing has an entry {name!r} at {entry.path!r}, '
                'which is not a direct child of it'
            )
        return child

    async def _copy_file_through_file_methods(
        self, source: str, destination: str, *, mover: SupportsMove | None
    ) -> None:
        paths = self.paths
        temporary = paths.join(paths.dirname(destination), f'.pydantic-ai-{uuid.uuid4().hex}.tmp')
        if mover is None:
            if not await self._replaces_symlink(destination):
                return await self.write_bytes(destination, await self.read_bytes(source))
            data = await self.read_bytes(source)
            # Stage the data beside the link first, so a write the backend refuses fails while the link is still
            # there.
            try:
                await self.write_bytes(temporary, data)
                await self.remove(destination)
                await self.write_bytes(destination, data)
            finally:
                # Shield only this bounded removal of the staged copy, as the shell filesystem does.
                with anyio.move_on_after(_SHELL_CLEANUP_TIMEOUT, shield=True), suppress(Exception):
                    await self.remove(temporary)
            return
        data = await self.read_bytes(source)
        try:
            await self.write_bytes(temporary, data)
            await mover.move(temporary, destination)
        except BaseException:
            # Shield only this bounded removal of the partial copy, as the shell filesystem does.
            with anyio.move_on_after(_SHELL_CLEANUP_TIMEOUT, shield=True), suppress(Exception):
                await self.remove(temporary)
            raise

    @_traced('exists')
    async def exists(self, path: str) -> bool:
        """Whether a file or directory exists at the path."""
        return await self._filesystem.exists(_sending(self, 'exists', await self.resolve(path)))

    @_traced('realpath')
    async def realpath(self, path: str) -> str:
        """Follow every symlink in `path` in the environment, like `os.path.realpath(path, strict=False)`.

        Uses the backend's [`SupportsRealpath`][pydantic_ai.workspaces.SupportsRealpath], else `readlink` in
        its shell, raising [`WorkspaceError`][pydantic_ai.workspaces.WorkspaceError] on a link it cannot
        read, including when the shell has no `readlink`. Without either, it only normalizes the path as
        text: symlinks are not followed, so a path check built on it can be escaped through a link.

        `..` climbs from a symlink's target, as it does for commands. File methods open
        [`resolve(path)`][pydantic_ai.workspaces.Workspace.resolve], which collapses `..` as text, so
        `realpath(await ws.resolve(path))` names the file they open.
        """
        paths = self.paths
        if not self._is_absolute(path):
            # Joined, not normalized: `link/..` must climb from the link's target, not cancel out.
            path = paths.join(await self.working_dir(), path)
        backend = self._backend
        if isinstance(backend, SupportsRealpath):
            return await backend.realpath(_sending(self, 'realpath', path))
        if isinstance(backend, SupportsCommands):
            return await _ShellFilesystem(backend).realpath(_sending(self, 'realpath', path))
        # Only normalized as text: no backend is asked.
        return paths.normpath(path)

    async def read_text(self, path: str, *, encoding: str = 'utf-8') -> str:
        """Read a file as text; undecodable bytes raise `UnicodeDecodeError`."""
        return (await self.read_bytes(path)).decode(encoding)

    async def read_file(self, path: str) -> BinaryContent:
        """Read a file as [`BinaryContent`][pydantic_ai.messages.BinaryContent], to hand to a user, an app or a model.

        The media type comes from the file name's extension, as in
        [`BinaryContent.from_path`][pydantic_ai.messages.BinaryContent.from_path], and is
        `application/octet-stream` when the extension is unknown. An image comes back as a
        [`BinaryImage`][pydantic_ai.messages.BinaryImage].

        The whole file is read into memory, with no size limit: check
        [`stat`][pydantic_ai.workspaces.Workspace.stat]`(path).size` first to refuse large files.
        """
        data = await self.read_bytes(path)
        media_type = media_type_for_file_name(self.paths.basename(path))
        return BinaryContent.narrow_type(BinaryContent(data=data, media_type=media_type))

    async def write_text(self, path: str, content: str, *, encoding: str = 'utf-8') -> None:
        """Write text to a file."""
        await self.write_bytes(path, content.encode(encoding))


class WrapperWorkspace(Workspace):
    """A workspace facade that composes another workspace.

    Override the operations to change, and the rest reach the wrapped workspace. A subclass that overrides
    `read_bytes`, `write_bytes`, `make_dir` or `remove` gets whichever of `move` and `copy` it doesn't override
    built from its own file methods, so its policy applies to them too, rather than from the wrapped workspace's
    own, which would bypass it. Override `move` and `copy` as well to keep the backend's own, atomic ones. So does
    one that overrides `resolve`, which every file method calls with each path a tree copy reaches.

    A wrapper whose policy is only its own `move` or `copy` can't be honored by an outer wrapper that builds them
    from file methods: that outer `move` or `copy` raises `UserError` before changing anything. Apply such a policy
    in the file methods too, or override `move` and `copy` in the outer wrapper.
    """

    _backend: Workspace

    def __init__(self, wrapped: Workspace):
        super().__init__(wrapped)

    @property
    def wrapped(self) -> Workspace:
        return self._backend

    def _transfers_through_file_methods(self) -> bool:
        cls = type(self)
        return (
            cls.read_bytes is not Workspace.read_bytes
            or cls.write_bytes is not Workspace.write_bytes
            or cls.make_dir is not Workspace.make_dir
            or cls.remove is not Workspace.remove
            or cls.resolve is not Workspace.resolve
        )


def workspace_layers(workspace: Workspace) -> list[type[object]]:
    """The policy wrappers around a workspace and its backend type, outermost first; plain `Workspace` layers are skipped."""
    layers: list[type[object]] = []
    layer: WorkspaceBackend = workspace
    while isinstance(layer, Workspace):
        if type(layer) is not Workspace:
            layers.append(type(layer))
        layer = layer._backend  # pyright: ignore[reportPrivateUsage]
    return [*layers, type(layer)]


async def lowest_authority_under(workspace: Workspace, directory: str) -> Authority:
    """The lowest [authority][pydantic_ai.messages.Authority] `workspace` gives any path at or under `directory`.

    For a capability that hands a directory to something that reads it with one level, such as a delegate rooted
    there or a check that decides whether to trust the files under it: every file it reads there gets no more than
    `workspace` gives it. It's [`authority_of(directory)`][pydantic_ai.workspaces.Workspace.authority_of], lowered by
    every wrapper's `authority` mapping entry at or under `directory`, both where the entry is written and where it
    leads, at the level `authority_of` caps a link's target at. Entries match ignoring case, as `authority_of` does,
    keeping the lower level.

    A directory outside the working directory that no mapping entry contains is outside the workspace, at
    `'none'`, as `authority_of` puts it. Symlinks under `directory` that no entry names aren't followed: the answer
    comes from the workspace's levels, not from listing the files.
    """
    return await workspace._lowest_authority_under(directory)  # pyright: ignore[reportPrivateUsage]
