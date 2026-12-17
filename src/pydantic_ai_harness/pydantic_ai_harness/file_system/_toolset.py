"""Filesystem toolset providing file operations inside the run's workspace."""

from __future__ import annotations

import errno
import fnmatch
import functools
import logging
import mimetypes
import os
import posixpath
import re
import shlex
import weakref
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Concatenate, Literal, ParamSpec, TypeVar

import anyio
import anyio.to_thread
from typing_extensions import TypedDict

from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import BinaryContent
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import FunctionToolset, ToolsetTool
from pydantic_ai.workspaces import (
    FileEntry,
    Workspace,
    WorkspaceBackend,
    WorkspaceError,
    WorkspacePaths,
    WorkspaceReadOnlyError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness._events import event_ctx
from pydantic_ai_harness._warn import SET_WORKING_DIR_ON_THE_WORKSPACE, warn_argument_ignored, warn_argument_renamed
from pydantic_ai_harness._workspace import raise_tool_failure, supports_commands, workspace_path
from pydantic_ai_harness.file_system._access import AccessPatterns
from pydantic_ai_harness.file_system._changes import Change, count_lines, skip_lines, split_lines
from pydantic_ai_harness.file_system._command_search import run_posix_search
from pydantic_ai_harness.file_system._content import (
    MAX_DECODE_PIXELS,
    MAX_MEDIA_BYTES,
    NOTICE_CHARS,
    PIL_FORMATS,
    Replacement,
    TooLargeToDecode,
    apply_replacements,
    bytes_hash,
    check_expected_hash,
    downscale_image,
    format_lines,
    hex_preview,
    is_binary,
    normalize_replacements,
    require_pillow,
    sniff_media_type,
)
from pydantic_ai_harness.file_system._events import (
    MAX_DIFF_SOURCE_CHARS,
    DirectoryCreatedEvent,
    DirectoryListedEvent,
    FileCopiedEvent,
    FileDeletedEvent,
    FileMovedEvent,
    FileReadEvent,
    FilesSearchedEvent,
    FileWrittenEvent,
    SearchKind,
)
from pydantic_ai_harness.file_system._long_lines import MAX_LINE_CHARS, cut_around_search, cut_match_line
from pydantic_ai_harness.file_system._matching import glob_match, glob_parts, linear_time_search, matching_lines
from pydantic_ai_harness.file_system._ripgrep import Record, RipgrepNotFoundError, Unreadable, run_ripgrep
from pydantic_ai_harness.file_system._tool_kinds import FILE_SYSTEM_TOOL_KINDS
from pydantic_ai_harness.file_system._workspace_search import SEARCH_TIMEOUT, realpath_snippet

_P = ParamSpec('_P')
_R = TypeVar('_R')

logger = logging.getLogger(__name__)

DEFAULT_TOOL_NAMES: tuple[str, ...] = (
    'read_file',
    'write_file',
    'edit_file',
    'list_directory',
    'search_files',
    'find_files',
    'create_directory',
    'file_info',
)
"""The tools `FileSystem` registers by default; none needs a command-capable workspace."""

RIPGREP_TOOL_NAMES: tuple[str, ...] = ('list_files', 'grep')
"""Opt-in tools backed by the `rg` executable, which respects `.gitignore` and skips hidden files."""

FILE_MANAGEMENT_TOOL_NAMES: tuple[str, ...] = ('delete_file', 'move_file', 'copy_file')
"""Opt-in tools that delete, move and copy files, through the same path checks as `write_file`."""

FILE_SYSTEM_TOOL_NAMES: tuple[str, ...] = (*DEFAULT_TOOL_NAMES, *RIPGREP_TOOL_NAMES)
"""Every tool `FileSystem` can register but `FILE_MANAGEMENT_TOOL_NAMES`, in registration order.

Those delete, move and copy files, so they are named on their own: selecting these never adds them.
"""

_TOOL_NAMES: tuple[str, ...] = (*FILE_SYSTEM_TOOL_NAMES, *FILE_MANAGEMENT_TOOL_NAMES)
"""Every tool `FileSystem` can register, in registration order."""

_MAX_SEARCH_FILE_BYTES = 10 << 20
"""Avoid remote full-file downloads for large files during Python-side content searches."""

_MAX_READ_FILE_BYTES = 64 << 20
"""Largest file `read_file` and `file_info` read whole.

Both read every byte for the line count and hash, so without a bound one call on a multi-gigabyte
log or dataset would load all of it into the host process, or transfer it from a remote workspace,
to show a few lines.
"""

_MAX_UNREADABLE_NAMED = 5
"""Unreadable files a search result names before it only counts the rest."""

_FILE_TYPE_NEEDS_RIPGREP = '`file_type` needs ripgrep, which this workspace cannot run; use `glob` instead.'

_MAX_MATCH_COLUMNS = 128 << 10
"""Bytes of a matching or context line `rg` prints before it cuts the line with a preview suffix.

`max_line_chars` cuts lines far shorter on the host; this bound keeps one line from taking much of the
`MAX_OUTPUT_BYTES` a search brings back, at the cost of not showing a match past it.
"""

_PREVIEW_SUFFIX = re.compile(r' \[\.\.\. (?:\d+ more match(?:es)?|omitted end of long line)\]\Z')
"""What `rg --max-columns-preview` appends to a line longer than `_MAX_MATCH_COLUMNS` bytes.

With `--column`, a match line ends in ` [... N more matches]` (or `match`); a context line ends in
` [... omitted end of long line]`.
"""

_RG_ONLY_GLOB = re.compile(r'\*\*|[{}\\]|\[\^|^[!/]')
"""Glob syntax `rg --glob` gives a meaning `fnmatch` lacks: `**`, `{a,b}`, escapes, `[^...]`, and a leading `!` or `/`."""

_WILDCARD = re.compile(r'[*?\[]')
"""Characters that make a glob path component match more than its own text."""

READ_ONLY_TOOL_NAMES: frozenset[str] = frozenset(
    {'read_file', 'list_directory', 'search_files', 'find_files', 'file_info', *RIPGREP_TOOL_NAMES}
)
"""Names of filesystem tools that do not modify the workspace."""

_READLINK_TIMEOUT = 10.0
"""Deadline for the `readlink` probe `file_info` runs to report a symlink target."""

_MAX_WALK_DIRECTORIES = 10_000
"""Directories one `search_files` or `find_files` walk lists before it stops.

The workspace filesystem API follows symlinked directories and cannot say an entry is a
symlink, so a link back to an ancestor is walked again under a longer path; two such links
grow the walk exponentially. The walk has no identity to detect a revisit with, so these
caps are the guard.
"""

_MAX_WALK_ENTRIES = 100_000
"""Entries one walk collects before it stops, for the same reason as `_MAX_WALK_DIRECTORIES`."""

_WALK_CUT_NOTICE = (
    f'[... walk cut short after {_MAX_WALK_DIRECTORIES} directories or {_MAX_WALK_ENTRIES} entries; narrow the path]'
)


# Errors that mean "the model asked for something the tool couldn't do" -- a
# missing file, a denied path, a stale edit. pyai only feeds `ModelRetry` back
# to the model; any other exception aborts the whole run. `_recoverable`
# converts these so the agent can correct itself and continue.
_RECOVERABLE_ERRORS = (PermissionError, FileNotFoundError, NotADirectoryError, IsADirectoryError, ValueError)

# The same idea one level down, for failures the workspace raises as a bare
# `OSError` with no dedicated subclass for `_RECOVERABLE_ERRORS` to name.
# Entries are explicit so other errors keep aborting the run; for example,
# retrying cannot fix `ENOSPC` or `EROFS`.
#
# Keyed by `OSError.errno`, which the stdlib types as `int | None`.
_RECOVERABLE_ERRNOS: dict[int | None, str] = {
    errno.ENAMETOOLONG: 'The path name is too long.',
    errno.ELOOP: 'The path resolves through a symlink loop.',
    errno.EILSEQ: 'The path name contains a byte sequence the filesystem cannot represent.',
}
_WINDOWS_ERROR_INVALID_NAME = 123

_NOT_A_REGULAR_FILE = 'not a regular file'
"""How core workspace backends begin the bare `OSError` they raise for a FIFO, socket, or device."""

_NOT_A_REGULAR_FILE_REASON = 'The path is not a regular file (a FIFO, socket, or device); use a regular file.'

_SPECIAL_FILE_READ_ERRNOS = frozenset({errno.ENXIO, errno.EOPNOTSUPP, errno.EINVAL})
"""How reading a special file fails before core checks its type.

Opening a socket gives `ENXIO` on Linux and `EOPNOTSUPP` on macOS; a kernel file such as
`/proc/self/clear_refs` gives `EINVAL`.

Only reads of the target catch these: elsewhere the same errno can mean an unsupported operation.
"""

_OUTSIDE_WORKSPACE = '<outside-workspace>'
"""Shown instead of an absolute path that is not inside the workspace root."""

_NOT_A_PATH = '<not-a-path>'
"""Shown when an error's `filename` is not a path value at all."""

_ABSENT_HASH = '<absent>'
"""The guard for a write announced against a path with nothing at it.

No file hashes to a bracketed marker, so one that appears while the create is
announced fails the check before the write even when it is empty -- which the
empty file's own hash would have matched.
"""


@dataclass(frozen=True)
class _Hit:
    """A line a content search shows, and what the count header counts it as."""

    line: str
    path: str
    match: bool
    """Whether the line matched, rather than being context around a match."""


def _count_header(hits: Sequence[_Hit], *, partial: bool, cap: int) -> str:
    """The line a search result starts with, counting its matching lines and the files they are in.

    A `partial` search stopped before it saw every match, so the counts are lower bounds, and one that
    stopped with `cap` lines says it shows only those.
    """
    matches = sum(hit.match for hit in hits)
    files = len({hit.path for hit in hits if hit.match})
    bound = 'at least ' if partial else ''
    shown = f', showing the first {len(hits)} lines' if partial and len(hits) >= cap else ''
    lines = f'{matches} matching line{"" if matches == 1 else "s"}'
    return f'[{bound}{lines} in {bound}{files} file{"" if files == 1 else "s"}{shown}]'


def _with_count_header(lines: list[str], hits: Sequence[_Hit], *, partial: bool, cap: int) -> list[str]:
    """`lines` led by `_count_header`, when any of `hits` matched; else as they are, which may be no lines at all."""
    if not any(hit.match for hit in hits):
        return lines
    return [_count_header(hits, partial=partial, cap=cap), *lines]


def _char_offset(text: str, byte_offset: int) -> int:
    """The character offset in `text` of a UTF-8 `byte_offset`, as `rg` reports a match column; past its end if beyond."""
    encoded = text.encode('utf-8', 'surrogatepass')
    if byte_offset > len(encoded):
        return len(text) + 1
    return len(encoded[:byte_offset].decode('utf-8', 'replace'))


def _split_number(text: str) -> tuple[str, str, str]:
    """The digits a search record starts with, the separator after them, and the rest."""
    digits = len(text) - len(text.lstrip('0123456789'))
    return text[:digits], text[digits : digits + 1], text[digits + 1 :]


def _cut_search_line(
    text: str, number: int, max_chars: int, *, match: bool, ripgrep: bool, column: int | None, regex: str | None
) -> str:
    """A search line longer than `max_chars`, cut around its first match, or from its start for context.

    `column` is the byte column `rg` reports for a match. It is used only on a line with no U+FFFD: the
    workspace decodes output with `errors='replace'`, which turns each invalid byte into three bytes, so on
    such a line the column lands before the match. Otherwise, and on a POSIX search, which reports no column,
    the match is found again with `regex`. `rg` adds its preview suffix to every line over `_MAX_MATCH_COLUMNS`
    bytes, but cuts only lines over that many characters, so only a line still that long has lost its end.
    """
    longer = False
    if (
        ripgrep
        and len(text.encode('utf-8', 'surrogatepass')) > _MAX_MATCH_COLUMNS
        and (suffix := _PREVIEW_SUFFIX.search(text))
    ):
        text = text[: suffix.start()]
        longer = len(text) >= _MAX_MATCH_COLUMNS
    if column is not None and '\ufffd' not in text:
        return cut_match_line(text, number, max_chars, _char_offset(text, column - 1), longer=longer)
    search = _focus_search(regex) if match and regex is not None else None
    if search is None:
        return cut_match_line(text, number, max_chars, None, longer=longer)
    return cut_around_search(text, number, max_chars, search, longer=longer)


@functools.lru_cache(maxsize=32)
def _focus_search(regex: str) -> Callable[[str], bool] | None:
    """A linear-time search for `regex` that finds where a POSIX `grep` match is, or `None` if it can't compile it."""
    try:
        return linear_time_search(regex)
    except ValueError:
        return None


class _EventLocation(TypedDict):
    """The `path` and `root_dir` fields shared by every filesystem event."""

    path: str
    root_dir: str


@dataclass
class _Bounds:
    """A workspace's containment boundary and working directory, resolved on its first file operation."""

    root: str
    """The boundary: the real (symlink-free) workspace path of `root_dir`."""
    cwd: str
    """The workspace's working directory, which relative paths resolve from; inside `root`."""
    checks_realpath: bool
    """Whether targets are resolved through symlinks before use.

    A boundary at `/` contains everything, so only access patterns need the real path there.
    """
    lacks_ripgrep: bool = False
    """Set once `rg` is found missing, so later searches skip the rg probe."""
    ripgrep_checked: bool = False
    """Whether a `'windows'` workspace was checked for `rg`, which it has no fallback for."""


@dataclass
class _PathLock:
    """The lock one file's writes and edits take turns on, and how many calls hold or await it."""

    lock: anyio.Lock = field(default_factory=anyio.Lock)
    users: int = 0


@dataclass
class _Scope:
    """The workspace a call acts on, with its `_Bounds`."""

    workspace: Workspace
    bounds: _Bounds
    given: WorkspaceBackend
    """The workspace as the call was given it, which may be a backend `workspace` wraps."""

    @property
    def paths(self) -> WorkspacePaths:
        return self.workspace.paths

    def relative(self, path: str, start: str) -> str:
        """`path` relative to `start`, with `/` between its components whatever the workspace's separator."""
        return _relative(self.paths, path, start)

    def contains(self, root: str, path: str) -> bool:
        return _contains(self.paths, root, path)

    def absolute(self, cwd: str, path: str) -> str:
        """The workspace path of a path a search printed relative to `cwd`."""
        return self.paths.normpath(self.paths.join(cwd, path))


def _relative(paths: WorkspacePaths, path: str, start: str) -> str:
    return paths.relpath(path, start).replace(paths.sep, '/')


def _is_filesystem_root(paths: WorkspacePaths, path: str) -> bool:
    """Whether `path` is `/`, or a drive's root on Windows, which contains every path on it."""
    return paths.dirname(path) == path


def _directories_holding(glob: str, prefix: str) -> list[str]:
    """Directories below `prefix` holding every path `glob` can match with `fnmatch`, or none when that is all of them.

    Every `fnmatch` match of `glob` starts with its leading directories that hold no wildcard, so
    `src/*.py` needs only `src`. A path is matched both as it is below `prefix` and with `prefix`
    joined in front, so each spelling gets its own directory.
    """
    literal: list[str] = []
    for part in glob.split('/')[:-1]:
        if part in ('', '.', '..') or _WILDCARD.search(part):
            break
        literal.append(part)
    if not literal:
        return []
    directories = ['/'.join(literal)]
    if prefix != '.':
        above = prefix.split('/')
        if literal[: len(above)] == above[: len(literal)]:
            if len(literal) <= len(above):
                return []  # With `prefix` in front, every path starts with the glob's directories.
            directories.append('/'.join(literal[len(above) :]))
    kept: list[str] = []
    for directory in sorted(directories, key=len):  # A directory inside another is searched with it.
        if not any(directory == k or directory.startswith(k + '/') for k in kept):
            kept.append(directory)
    return sorted(kept)


async def _searches_in_workspace(scope: _Scope) -> bool:
    """Whether searches run a command in the workspace: `rg`, or its POSIX fallback; otherwise files are walked.

    Windows has no POSIX fallback, so there `rg` is looked for once, before the first search.
    """
    if not supports_commands(scope.workspace):
        return False
    if scope.workspace.platform == 'posix':
        return True
    if not scope.bounds.ripgrep_checked:
        scope.bounds.ripgrep_checked = True
        if (await scope.workspace.run(['rg', '--version'], timeout=SEARCH_TIMEOUT)).exit_code != 0:
            _fall_back_from_ripgrep(scope)
    return not scope.bounds.lacks_ripgrep


def _fall_back_from_ripgrep(scope: _Scope) -> None:
    """Search this workspace without `rg` from now on, saying so once, since the results differ slightly."""
    if not scope.bounds.lacks_ripgrep:
        logger.debug(
            '`rg` is not on the PATH of the workspace at %s; its searches use the POSIX fallback, which also '
            'returns tracked files that .gitignore lists, skips nested .ignore files, and without git '
            'applies no ignore files.',
            scope.bounds.cwd,
        )
    scope.bounds.lacks_ripgrep = True


def _search_files_arguments(
    pattern: str,
    targets: list[str],
    *,
    include_glob: str | None,
    prefix: str,
    fnmatch_only: bool,
    hidden_flag: list[str],
) -> list[str]:
    """The `rg` arguments of a `search_files` call, filtered by `--glob` unless `fnmatch` matches its glob instead."""
    command_glob = include_glob.removeprefix(prefix + '/') if include_glob and prefix != '.' else include_glob
    return [
        '--line-number',
        '--with-filename',
        '--sort',
        'path',
        '--column',
        '--max-columns',
        str(_MAX_MATCH_COLUMNS),
        '--max-columns-preview',
        *(_ripgrep_glob(command_glob, hidden_flag) if command_glob and not fnmatch_only else hidden_flag),
        '--regexp',
        pattern,
        '--',
        *targets,
    ]


def _grep_regex(pattern: str, *, ignore_case: bool, literal: bool) -> str:
    """The Python regex `search_files` matches for a `grep` call where the workspace cannot run `rg`."""
    regex = re.escape(pattern) if literal else pattern
    return f'(?i){regex}' if ignore_case else regex


def _grep_arguments(
    pattern: str,
    target: str,
    *,
    glob: str | None,
    hidden_flag: list[str],
    file_type: str | None,
    ignore_case: bool,
    literal: bool,
    context: int,
) -> list[str]:
    """The `rg` arguments of a `grep` call."""
    arguments = [
        '--line-number',
        '--with-filename',
        '--sort',
        'path',
        '--column',
        '--max-columns',
        str(_MAX_MATCH_COLUMNS),
        '--max-columns-preview',
        '--context',
        str(context),
    ]
    if glob is not None:
        arguments.extend(_ripgrep_glob(glob, hidden_flag))
    if file_type is not None:
        arguments.extend(['--type', file_type])
    if ignore_case:
        arguments.append('--ignore-case')
    if literal:
        arguments.append('--fixed-strings')
    arguments.extend(['--regexp', pattern, '--', target])
    return arguments


def _glob_selects(include_glob: str | None, prefix: str, record: Record) -> bool:
    """Whether `include_glob` matches the path of `record`, alone or below `prefix`; no glob matches every path."""
    path = posixpath.normpath(record.path)
    return (
        not include_glob
        or fnmatch.fnmatch(path, include_glob)
        or fnmatch.fnmatch(posixpath.join(prefix, path), include_glob)
    )


def _batch_permits(scope: _Scope, cwd: str, allowed: set[str], record: Record) -> bool:
    """Whether `FileSystemToolset._authorize_batch` added the path of `record` to `allowed`."""
    return scope.absolute(cwd, record.path) in allowed


def _contains(paths: WorkspacePaths, root: str, path: str) -> bool:
    """Whether the normalized absolute `path` is `root` or below it, compared as text, without case on Windows."""
    root, path = paths.normcase(root), paths.normcase(path)
    return path == root or path.startswith(root.rstrip(paths.sep) + paths.sep)


def _is_hidden(relative: str) -> bool:
    """Whether a root-relative path has a dot-prefixed component."""
    return relative != '.' and any(part.startswith('.') for part in relative.split('/'))


_HIDDEN_ALTERNATIVE = re.compile(r'[{,]\.')
"""A brace alternative that starts with a dot, as `.github` does in `{.github,src}`."""


def _explicit_hidden(pattern: str) -> bool:
    """Whether the caller explicitly names a dot-prefixed glob component."""
    return any(part.startswith('.') for part in pattern.split('/'))


def _ripgrep_hidden(glob: str | None) -> list[str]:
    """`--hidden` when `glob` names a hidden file or directory, which `rg` would otherwise never enter.

    Unlike `_explicit_hidden`, a `.` or `..` component, as in `./src/*.py`, names nothing hidden.
    """
    # A leading `!` excludes what the glob names, so it selects nothing hidden either.
    named = (
        glob is not None
        and not glob.startswith('!')
        and any(
            (part.startswith('.') and part not in ('.', '..')) or _HIDDEN_ALTERNATIVE.search(part)
            for part in glob.split('/')
        )
    )
    return ['--hidden'] if named else []


def _ripgrep_glob(glob: str, hidden_flag: list[str]) -> list[str]:
    """The `rg` arguments that filter by `glob`, keeping hidden paths out unless `hidden_flag` lets them in.

    A `--glob` overrides `rg`'s own hidden-path skip: one that matches a hidden path, as `*` does, makes `rg`
    walk every hidden directory, only for the results to drop what it found there. A later `!.*` takes
    precedence and prunes those directories; paths passed to `rg` explicitly are still searched.
    """
    return ['--glob', glob, *(hidden_flag or ['--glob', '!.*'])]


def _sort_key(path: str) -> list[str]:
    """Order paths component by component, as sorting `Path` objects does."""
    return path.split('/')


def _model_safe_filename(filename: str | bytes, root: str, *, paths: WorkspacePaths = posixpath) -> str:
    """Return the path relative to the workspace root.

    Paths not inside the root become `_OUTSIDE_WORKSPACE`; values that are
    not paths at all become `_NOT_A_PATH`.
    """
    try:
        raw = os.fsdecode(filename)
    except TypeError:
        return _NOT_A_PATH
    if not paths.isabs(raw):
        return raw
    path = paths.normpath(raw)
    if _contains(paths, root, path):
        return _relative(paths, path, root)
    return _OUTSIDE_WORKSPACE


def _sanitize_recoverable_error(error: BaseException, root: str, *, paths: WorkspacePaths = posixpath) -> str:
    """Render a recoverable error without exposing absolute paths outside the root.

    Errors without an OS-supplied `filename` keep their original message.
    OS errors keep `errno` and `strerror`, with the path rewritten relative
    to `root` (see `_model_safe_filename` for the fallback placeholders).
    """
    if not isinstance(error, OSError) or error.filename is None:
        return str(error)

    filename = _model_safe_filename(error.filename, root, paths=paths)
    return f'[Errno {error.errno}] {error.strerror}: {filename!r}'


def _recoverable(
    func: Callable[Concatenate[FileSystemToolset, _Scope, _P], Awaitable[_R]],
) -> Callable[Concatenate[FileSystemToolset, _Scope, _P], Awaitable[_R]]:
    """Surface model-correctable tool errors as `ModelRetry`, and workspace refusals as `ToolFailed`."""

    @functools.wraps(func)
    async def wrapper(self: FileSystemToolset, scope: _Scope, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        try:
            return await func(self, scope, *args, **kwargs)
        # Before the recoverable tuple and `OSError`: `WorkspaceReadOnlyError` is a
        # `PermissionError` and `WorkspaceTimeoutError` a `TimeoutError`, and neither is
        # something the model fixes by changing its arguments.
        except WorkspaceError as exc:
            raise_tool_failure(exc)
        except _RECOVERABLE_ERRORS as exc:
            raise ModelRetry(_sanitize_recoverable_error(exc, scope.bounds.root, paths=scope.paths)) from exc
        except OSError as exc:
            reason = _recoverable_reason(exc)
            if reason is None:
                raise
            # The full error may embed an absolute path; the reason is path-free.
            raise ModelRetry(reason) from exc

    return wrapper


def _recoverable_reason(error: OSError) -> str | None:
    """The path-free reason `_recoverable` retries a bare `OSError` with, or `None` when it aborts the run."""
    if (reason := _RECOVERABLE_ERRNOS.get(error.errno)) is not None:
        return reason
    if getattr(error, 'winerror', None) == _WINDOWS_ERROR_INVALID_NAME:
        return 'The path name is invalid.'
    if error.errno is None and str(error).startswith(_NOT_A_REGULAR_FILE):
        # Core has no dedicated error type for this, so the message is the only signal.
        return _NOT_A_REGULAR_FILE_REASON
    return None


_DIFF_SOURCE_BYTES = 4 * MAX_DIFF_SOURCE_CHARS
"""Bytes that can hold `MAX_DIFF_SOURCE_CHARS` of UTF-8; a longer file is past the bound whatever it holds."""


def _hidden_found(scope: _Scope, walked: Sequence[FileEntry], resolved: str, parts: Sequence[str]) -> int:
    """The hidden entries of a walk below `resolved` that `parts` matches, or, with `**`, would descend into."""
    return sum(
        _is_hidden(relative := scope.relative(child.path, resolved))
        and (child.is_dir and '**' in parts or glob_match(parts, relative.split('/')))
        for child in walked
    )


def _with_walk_notice(lines: list[str], walk_cut: bool, hidden_count: int = 0) -> str:
    """A walker's result, ending with notices for entries omitted and caps hit."""
    if hidden_count:
        lines.append(f'[{hidden_count} hidden entries omitted; name a hidden path explicitly to include it]')
    if walk_cut:
        return '\n'.join([*(lines or ['No matches found.']), _WALK_CUT_NOTICE])
    return '\n'.join(lines) if lines else 'No matches found.'


MAX_PARENTS_TO_CREATE = 64
"""How many missing directories one write with `create_parents` may create, bounding the walk up to an existing one."""


async def missing_parents(
    scope: _Scope, resolved: str, *, limit: int = MAX_PARENTS_TO_CREATE
) -> tuple[FileEntry | None, list[str]]:
    """The nearest existing ancestor of `resolved`, and the missing directories below it, innermost first.

    The one walk deciding which directories `create_parents` makes, both for creating them and for what
    `Permissions` asks about, which it reaches through `parents_to_create` and
    `FileSystemToolset._parents_to_create`. It stops once `limit` directories are missing, with `None` for the
    ancestor, so a deeply nested path costs at most `limit` lookups.
    """
    missing: list[str] = []
    current = scope.paths.dirname(resolved)
    while True:
        try:
            return await scope.workspace.stat(current), missing
        except (FileNotFoundError, NotADirectoryError):
            missing.append(current)
            if len(missing) >= limit:
                return None, missing
            # A root is its own parent, and may be missing too, such as a Windows drive that went away.
            if (parent := scope.paths.dirname(current)) == current:
                raise FileNotFoundError(
                    'No parent directory of the path exists, up to the filesystem root; the workspace may be gone.'
                ) from None
            current = parent


def root_spelling(root_dir: Path | None) -> str | None:
    """The workspace spelling of `root_dir`, rejecting a relative one that cannot contain the working directory.

    A relative root other than `.` or a chain of `..` names a directory below the working
    directory, which fails every run, so it is refused up front. An absolute root is checked
    against the workspace on the first file operation.
    """
    if root_dir is None:
        return None
    spelling = workspace_path(root_dir)
    normalized = posixpath.normpath(spelling)
    # A Windows path such as `C:/repo` is absolute too; a POSIX workspace resolves it as relative and refuses it.
    absolute = posixpath.isabs(normalized) or bool(PureWindowsPath(spelling).drive)
    if not absolute and normalized != '.' and set(normalized.split('/')) != {'..'}:
        raise UserError(
            f'root_dir {spelling!r} is below the working directory, but root_dir must contain the working '
            'directory. To scope the tools to a subfolder, attach the workspace there, '
            "e.g. `LocalWorkspace('./src')`."
        )
    return spelling


class FileSystemToolset(FunctionToolset[AgentDepsT]):
    """Toolset providing filesystem operations inside the run's workspace, scoped to a root directory.

    Every file operation goes through `ctx.workspace`. Guardrails for the model's file tools:
    - Relative paths resolve from the workspace's working directory. Each target must be inside
      `root_dir` both as written and once the workspace has resolved its symlinks, checked
      before each operation; a symlink swapped in between the check and the use is not caught.
    - Glob-based allow/deny filtering
    - Read-only path patterns (e.g. `.git/`, `.env`), matched against both spellings
    - Binary file detection blocks text operations

    These are guardrails, not isolation: the workspace is the isolation boundary.
    """

    def __init__(
        self,
        *,
        root_dir: Path | None = None,
        allowed_patterns: Sequence[str],
        denied_patterns: Sequence[str],
        read_only_patterns: Sequence[str] | None = None,
        max_read_lines: int,
        max_read_chars: int | None = None,
        max_line_chars: int | None = MAX_LINE_CHARS,
        max_list_results: int,
        max_search_results: int,
        max_find_results: int,
        id: str | None = None,
        content_hashes: bool = True,
        tools: Sequence[str] = DEFAULT_TOOL_NAMES,
        protected_patterns: Sequence[str] | None = None,
        cwd: Path | None = None,
        max_retries: int | None = None,
        max_image_side: int | None = None,
        max_media_bytes: int = MAX_MEDIA_BYTES,
        create_parents: bool = False,
    ) -> None:
        super().__init__(id=id, max_retries=max_retries)
        if cwd is not None:
            warn_argument_ignored('FileSystemToolset', 'cwd', SET_WORKING_DIR_ON_THE_WORKSPACE, stacklevel=3)
        if protected_patterns is not None:
            if read_only_patterns is not None:
                raise TypeError('Pass `read_only_patterns` only: `protected_patterns` is its deprecated name.')
            warn_argument_renamed('FileSystemToolset', 'protected_patterns', 'read_only_patterns')
            read_only_patterns = protected_patterns
        # A workspace path, absolute or relative to the workspace's working directory, resolved
        # against the workspace a call acts on; `None` bounds calls by the working directory itself.
        self._root_spelling = root_spelling(root_dir)
        # The bounds each workspace's first call resolved, reused by later calls against it. Keyed by
        # the identity of the workspace as given (the run's `Workspace`, or the backend passed to a
        # direct call) and dropped when it is collected, so one toolset serves concurrent runs and
        # holds no finished one. A backend may be unhashable or equal to another, which rules out a
        # `WeakKeyDictionary` on it.
        self._bounds: dict[int, _Bounds] = {}
        # One lock per file a write or edit is in progress on, keyed by the identity of the workspace
        # the call was given and the resolved path. An entry lives only while a call holds or awaits
        # it, and that call keeps the workspace alive, so the identity cannot be reused meanwhile.
        self._path_locks: dict[tuple[int, str], _PathLock] = {}
        self._patterns = AccessPatterns(
            allowed=tuple(allowed_patterns), denied=tuple(denied_patterns), read_only=tuple(read_only_patterns or ())
        )
        self._max_read_lines = max_read_lines
        self._max_read_chars = max_read_chars
        self._max_line_chars = max_line_chars
        self._max_list_results = max_list_results
        self._max_search_results = max_search_results
        self._max_find_results = max_find_results
        self._content_hashes = content_hashes
        if max_image_side is not None:
            require_pillow()
        self._max_image_side = max_image_side
        self._max_media_bytes = max_media_bytes
        self._create_parents = create_parents
        self._tools = tuple(tools)
        if unknown := sorted(set(self._tools) - set(_TOOL_NAMES)):
            raise ValueError(f'Unknown filesystem tools: {", ".join(unknown)}. Available: {", ".join(_TOOL_NAMES)}.')

        registrations: dict[str, Callable[..., Awaitable[str | list[str | BinaryContent]]]] = {
            'read_file': self._read_file_tool,
            'write_file': self._write_file_tool if content_hashes else self._write_file_tool_unhashed,
            'edit_file': self._edit_file_tool if content_hashes else self._edit_file_tool_unhashed,
            'list_directory': self._list_directory_tool,
            'search_files': self._search_files_tool,
            'find_files': self._find_files_tool,
            'create_directory': self._create_directory_tool,
            'file_info': self._file_info_tool,
            'list_files': self._list_files_tool,
            'grep': self._grep_tool,
            'delete_file': self._delete_file_tool if content_hashes else self._delete_file_tool_unhashed,
            'move_file': self._move_file_tool if content_hashes else self._move_file_tool_unhashed,
            'copy_file': self._copy_file_tool,
        }
        for name in _TOOL_NAMES:
            if name in self._tools:
                changes = name in {'write_file', 'edit_file', 'create_directory', *FILE_MANAGEMENT_TOOL_NAMES}
                self.add_function(
                    registrations[name],
                    name=name,
                    # Approval must run in the workflow before the durable workspace write.
                    metadata={'temporal': False, 'azure_durable_task': False, 'render_workflows': False}
                    if changes
                    else None,
                    tool_kind=FILE_SYSTEM_TOOL_KINDS[name],
                    # A change can depend on an earlier call in the same response, like a write into a new directory.
                    sequential=changes,
                )

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        """Offer only the tools the run's workspace can serve.

        A read-only workspace keeps only `READ_ONLY_TOOL_NAMES`. Where the workspace cannot run
        `rg`, the ripgrep tools walk its files instead.
        """
        tools = await super().get_tools(ctx)
        if ctx.workspace.read_only:
            tools = {name: tool for name, tool in tools.items() if name in READ_ONLY_TOOL_NAMES}
        return tools

    async def _scope(self, workspace: WorkspaceBackend) -> _Scope:
        """Resolve the boundary and working directory inside `workspace`, once per workspace.

        Resolution waits for the first file operation, so a run that never touches a file does no
        workspace I/O. A default boundary is the working directory with its symlinks resolved, and
        relative paths then resolve from that same spelling, so targets and boundary compare alike
        even on a backend whose working directory is a symlinked path. Raises `UserError` when the
        working directory is outside `root_dir`.
        """
        facade = workspace if isinstance(workspace, Workspace) else Workspace(workspace)
        key = id(workspace)
        if (bounds := self._bounds.get(key)) is not None:
            return _Scope(facade, bounds, workspace)
        paths = facade.paths
        cwd = paths.normpath(await facade.working_dir())
        if self._root_spelling is None:
            root = cwd = cwd if _is_filesystem_root(paths, cwd) else await facade.realpath(cwd)
        else:
            root = await facade.resolve(self._root_spelling)
            if not _is_filesystem_root(paths, root):
                root = await facade.realpath(root)
                # Compare like with like: a working directory reached through a symlink is still inside.
                cwd = await facade.realpath(cwd)
            if not _contains(paths, root, cwd):
                raise UserError(
                    f'The working directory {cwd!r} is outside root_dir {root!r}. '
                    f'To work in {root!r}, attach the workspace there, such as `LocalWorkspace({root!r})` on this '
                    'machine; otherwise set `root_dir` to a directory that contains the working directory.'
                )
        bounds = _Bounds(
            root=root, cwd=cwd, checks_realpath=not _is_filesystem_root(paths, root) or bool(self._patterns)
        )
        try:
            # The entry goes when the workspace does, before its identity can be reused.
            weakref.finalize(workspace, self._bounds.pop, key, None)
        except TypeError:
            # No telling when a workspace without weak references is gone, so it resolves on every call.
            return _Scope(facade, bounds, workspace)
        self._bounds[key] = bounds
        return _Scope(facade, bounds, workspace)

    @asynccontextmanager
    async def _changing(self, scope: _Scope, *reals: str) -> AsyncGenerator[None]:
        """Let one change at a time read and replace the files at `reals` in this workspace.

        Workspace I/O suspends between a call's read and its write, so without this two concurrent
        edits both start from the same content and the later write drops the earlier change. Keyed
        by the real path, so a symlink and its target share a turn; where real paths go unchecked
        (`root_dir='/'` without patterns) it is the path as written. A move or copy takes both its
        files' turns, in path order, so two calls on the same files can't wait on each other.
        """
        keys = [(id(scope.given), real) for real in sorted(set(reals))]
        entries = [self._path_locks.setdefault(key, _PathLock()) for key in keys]
        for entry in entries:
            entry.users += 1
        try:
            async with AsyncExitStack() as stack:
                for entry in entries:
                    await stack.enter_async_context(entry.lock)
                yield
        finally:
            for key, entry in zip(keys, entries):
                entry.users -= 1
                if not entry.users:
                    del self._path_locks[key]

    async def _resolve_path(self, scope: _Scope, path: str) -> tuple[str, str]:
        """Resolve path from the working directory, rejecting any that leads outside the root.

        Returns the path as written (textually resolved) and the real path the workspace
        reaches through symlinks; both must be inside the root. The operation then uses the
        path as written, so a symlink swapped in after this check is not caught.
        """
        resolved = await scope.workspace.resolve(path, base=scope.bounds.cwd)
        if not scope.contains(scope.bounds.root, resolved):
            raise PermissionError(
                f'`{resolved}` is outside {self._root_name(scope)}; the file tools only work inside it. '
                f'Create or clone it inside {self._root_place(scope)}, or use a shell tool if you have one.'
            )
        if not scope.bounds.checks_realpath:
            return resolved, resolved
        real = await scope.workspace.realpath(resolved)
        if not scope.contains(scope.bounds.root, real):
            # The link's target is not named: absolute paths outside the root stay out of tool results.
            raise PermissionError(
                f'`{path}` leads outside {self._root_name(scope)} through a symlink; the file tools only work '
                f'inside it. Use a path inside {self._root_place(scope)}, or a shell tool if you have one.'
            )
        return resolved, real

    def _root_name(self, scope: _Scope) -> str:
        """The boundary as an error names it: the project itself unless `root_dir` was set."""
        return (
            f'the project root `{scope.bounds.root}`'
            if self._root_spelling is None
            else f'root_dir `{scope.bounds.root}`'
        )

    def _root_place(self, scope: _Scope) -> str:
        return 'the project' if self._root_spelling is None else f'`{scope.bounds.root}`'

    def _walk_entry(self, scope: _Scope, path: str, start: str, *, include_hidden: bool = False) -> str | None:
        """Authorize one entry of a directory walk: its root-relative path, or `None` to skip it.

        Hidden entries are skipped, matching `list_directory`, `search_files`,
        and `find_files`, and entries are matched against the patterns by their
        root-relative spelling.
        """
        if not scope.contains(scope.bounds.root, path):  # pragma: no cover -- walks and `rg` output stay below the root
            # Walks start inside the root and `rg` prints paths below its cwd; this guards a
            # backend or `rg` build that reports an entry elsewhere.
            return None
        relative = scope.relative(path, scope.bounds.root)
        # The caller explicitly named `start`; only hidden components below it are omitted.
        if (not include_hidden and _is_hidden(scope.relative(path, start))) or not self._patterns.readable(relative):
            return None
        return relative

    async def _readable_entry(self, scope: _Scope, path: str) -> bool:
        """Whether a walked file's real path is inside the root and passes the read-level patterns."""
        if not scope.bounds.checks_realpath:
            return True
        real = await scope.workspace.realpath(path)
        return scope.contains(scope.bounds.root, real) and self._patterns.readable(
            scope.relative(real, scope.bounds.root)
        )

    def _event_location(self, scope: _Scope, resolved: str) -> _EventLocation:
        """Path fields for an event about `resolved`.

        `path` is relative to the root and `root_dir` is that root, as a
        workspace path, so a subscriber rooted elsewhere can rebuild the
        location instead of assuming the event came from its own root.
        """
        return _EventLocation(
            path=_model_safe_filename(resolved, scope.bounds.root, paths=scope.paths), root_dir=scope.bounds.root
        )

    async def _safe_resolve(self, scope: _Scope, path: str, *, write: bool = False, check_allowed: bool = True) -> str:
        """Resolve and access-check a path in one step.

        Resolution happens first so the access check matches patterns against
        the canonical path relative to the root, collapsing `.`/`..`/`//`
        segments that would otherwise slip past a literal pattern (e.g.
        `config/./secret.txt` evading a `config/secret.txt` deny rule). The
        patterns are matched against the real path too, so a symlink to a
        protected file (`envlink -> .env`) is protected as well.
        """
        return (await self._safe_resolve_real(scope, path, write=write, check_allowed=check_allowed))[0]

    async def _safe_resolve_real(
        self, scope: _Scope, path: str, *, write: bool = False, check_allowed: bool = True
    ) -> tuple[str, str]:
        """`_safe_resolve`, also returning the real path (the same spelling when real paths go unchecked)."""
        resolved, real = await self._resolve_path(scope, path)
        for spelling in dict.fromkeys((resolved, real)):
            self._patterns.check(scope.relative(spelling, scope.bounds.root), write=write, check_allowed=check_allowed)
        return resolved, real

    def _too_large_to_read(self, path: str, size: int) -> str:
        """What `read_file` returns for a file over `_MAX_READ_FILE_BYTES` instead of its lines."""
        return (
            f'[{self._path_label(path)} | {size} bytes]\n'
            f'Too large to read: the limit is {_MAX_READ_FILE_BYTES} bytes. Find the lines you need with a '
            'search tool, or read a byte range with a shell tool if you have one.\n'
        )

    async def _read_target(self, scope: _Scope, resolved: str) -> bytes:
        """The bytes of the file a tool call names, refusing a socket or kernel file the way core refuses a FIFO."""
        try:
            return await scope.workspace.read_bytes(resolved)
        except OSError as exc:
            if exc.errno in _SPECIAL_FILE_READ_ERRNOS:
                raise ModelRetry(_NOT_A_REGULAR_FILE_REASON) from exc
            raise

    async def _stat(self, scope: _Scope, resolved: str) -> FileEntry | None:
        """The entry at `resolved`, or `None` when nothing is there (including below a file)."""
        try:
            return await scope.workspace.stat(resolved)
        except (FileNotFoundError, NotADirectoryError):
            return None

    async def _walk(
        self, scope: _Scope, directory: str, *, max_depth: int | None = None, include_hidden: bool = False
    ) -> tuple[list[FileEntry], bool]:
        """Entries below `directory`, walked iteratively with `list_dir`, and whether the walk was cut short.

        Hidden directories are not descended into, since everything under them
        is hidden, unless `include_hidden` (the caller named a hidden path), nor is a directory whose real path is outside the root, and a
        subdirectory that cannot be listed (removed mid-walk, unreadable, a symlink
        loop the backend reports) is skipped. `max_depth` bounds how many levels
        below `directory` are listed. The walk stops at `_MAX_WALK_DIRECTORIES`
        listings or `_MAX_WALK_ENTRIES` entries, which bounds a symlink loop inside
        the root.
        """
        entries: list[FileEntry] = []
        pending: list[tuple[str, int]] = [(directory, 1)]
        seen_dirs = {await scope.workspace.realpath(directory)}
        listed = 0
        while pending:
            if listed >= _MAX_WALK_DIRECTORIES or len(entries) >= _MAX_WALK_ENTRIES:
                return entries[:_MAX_WALK_ENTRIES], True
            listed += 1
            current, depth = pending.pop()
            children = await self._walked_children(scope, current, directory)
            if children is None:
                continue
            entries.extend(children)
            if max_depth is None or depth < max_depth:
                descended = await self._walked_subdirectories(scope, children, seen_dirs, include_hidden=include_hidden)
                pending.extend((child, depth + 1) for child in descended)
        return entries, False

    async def _walked_children(self, scope: _Scope, current: str, directory: str) -> Sequence[FileEntry] | None:
        """The entries `_walk` lists in `current`, or `None` to skip a subdirectory below `directory` it cannot list."""
        try:
            return await scope.workspace.list_dir(current)
        except WorkspaceError:
            raise
        except OSError:
            if current == directory:
                raise
            return None

    async def _walked_subdirectories(
        self, scope: _Scope, children: Sequence[FileEntry], seen_dirs: set[str], *, include_hidden: bool
    ) -> list[str]:
        """The directories among `children` that `_walk` descends into, with their real paths added to `seen_dirs`."""
        # Prefer a directory's own spelling over aliases, and do not revisit a real
        # directory through a loop or another symlink inside the same walk.
        directories = [
            child for child in children if child.is_dir and (include_hidden or not child.name.startswith('.'))
        ]
        resolved_dirs: list[tuple[FileEntry, str]] = []
        for child in directories:
            try:
                resolved_dirs.append((child, await scope.workspace.realpath(child.path)))
            except WorkspaceError:
                raise
            except OSError:
                continue  # like an unlistable directory, skip only this child
        descended: list[str] = []
        for child, real in sorted(resolved_dirs, key=lambda pair: pair[0].path != pair[1]):
            if (
                real not in seen_dirs
                and scope.contains(scope.bounds.root, real)
                and not self._patterns.denied_by(scope.relative(child.path, scope.bounds.root))
            ):
                seen_dirs.add(real)
                descended.append(child.path)
        return descended

    async def read_file(
        self, path: str, *, offset: int = 1, limit: int | None = None, workspace: WorkspaceBackend
    ) -> str | list[str | BinaryContent]:
        """Read a file in `workspace` directly, outside an agent run.

        An image, PDF or video, recognized by its leading bytes, comes back as its header
        followed by a `BinaryContent`; everything else is text.

        Args:
            path: File path relative to the working directory.
            offset: Line number to start reading from (1-indexed, matching the printed line
                numbers). An `offset` below 1 raises `ModelRetry`.
            limit: Maximum number of lines to return; defaults to, and is capped at, the configured read limit.
            workspace: The workspace backend to read from.
        """
        return await self._read_file(await self._scope(workspace), None, path, offset=offset, limit=limit)

    async def _read_file_tool(
        self, ctx: RunContext[AgentDepsT], path: str, *, offset: int = 1, limit: int | None = None
    ) -> str | list[str | BinaryContent]:
        """Read a text file with line numbers, or view an image, PDF or video.

        Args:
            ctx: The current agent run context.
            path: File path relative to the working directory.
            offset: Line number to start reading from (1-indexed).
            limit: Maximum number of lines to return; defaults to, and is capped at, the configured read limit.

        Returns:
            File content with line numbers, plus metadata header. An image, PDF or video
            is returned as the file itself; other binary files as their size, media type
            and leading bytes in hex.
        """
        return await self._read_file(
            await self._scope(ctx.workspace), event_ctx(ctx, 'FileSystem'), path, offset=offset, limit=limit
        )

    @_recoverable
    async def _read_file(
        self, scope: _Scope, ctx: RunContext[AgentDepsT] | None, path: str, *, offset: int = 1, limit: int | None = None
    ) -> str | list[str | BinaryContent]:
        if offset < 1:
            raise ValueError('offset counts lines from 1; use offset=1 for the first line.')
        if limit is not None and limit < 1:
            raise ValueError('limit must be at least 1.')
        limit = self._max_read_lines if limit is None else min(limit, self._max_read_lines)
        try:
            resolved = await self._safe_resolve(scope, path)
            entry = await self._stat(scope, resolved)
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
            return f'Path not found: {path}'
        if entry is None or entry.is_dir:
            return f'Path not found: {path}'
        if entry.size is not None and entry.size > _MAX_READ_FILE_BYTES:
            return self._too_large_to_read(path, entry.size)

        # The whole file: the header reports its line count and the hash write_file and
        # edit_file verify against, and both need every byte.
        try:
            raw = await self._read_target(scope, resolved)
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
            return f'Path not found: {path}'
        # A workspace that reports no size, or a file that grew after `stat`, is only measured once read.
        if len(raw) > _MAX_READ_FILE_BYTES:
            return self._too_large_to_read(path, len(raw))
        content_hash = bytes_hash(raw)
        media_type = sniff_media_type(raw)
        if media_type is not None or is_binary(raw):
            await self._emit_read(scope, ctx, resolved, content_hash)
            return await self._read_binary(path, raw, media_type, content_hash)

        total = count_lines(raw)
        header = self._read_header(path, total, content_hash)
        # Decode only the lines shown, from a view so the window is not copied first: a large
        # file is paged through one window at a time.
        start = skip_lines(raw, offset - 1)
        end = len(raw) if offset - 1 + limit >= total else skip_lines(raw, limit, start)
        window = split_lines(str(memoryview(raw)[start:end], 'utf-8', 'replace'))
        # Format before emitting: an out-of-range offset is a failed read, and
        # a failed read must not look like a successful one to subscribers.
        body = format_lines(
            window,
            offset,
            total,
            self._body_budget(header),
            max_line_chars=self._max_line_chars,
            line_hint=self._long_line_hint(),
        )
        await self._emit_read(scope, ctx, resolved, content_hash)
        return header + body

    async def _emit_read(
        self, scope: _Scope, ctx: RunContext[AgentDepsT] | None, resolved: str, content_hash: str
    ) -> None:
        if ctx is not None:
            await ctx.emit(FileReadEvent(**self._event_location(scope, resolved), content_hash=content_hash))

    async def _read_binary(
        self, path: str, raw: bytes, media_type: str | None, content_hash: str
    ) -> str | list[str | BinaryContent]:
        """A recognized file as file content when it fits `max_media_bytes`, anything else described in text.

        An image larger than `max_image_side` is downscaled first; the header still
        reports the size and hash of the file in the workspace.
        """
        hash_suffix = f' | hash:{content_hash}' if self._content_hashes else ''
        shown_type = media_type or mimetypes.guess_type(path)[0] or 'application/octet-stream'
        header = f'[{self._path_label(path)} | {shown_type} | {len(raw)} bytes{hash_suffix}]\n'
        if media_type is None:
            intro = 'Binary file; the first bytes in hex:\n'
            return header + intro + hex_preview(raw, self._body_budget(header + intro))
        if self._max_image_side is not None and media_type in PIL_FORMATS:
            downscaled = await anyio.to_thread.run_sync(
                downscale_image, raw, media_type, self._max_image_side, abandon_on_cancel=True
            )
            if isinstance(downscaled, TooLargeToDecode):
                if downscaled.size is None:
                    return f'{header}Too large to view: Pillow refused to decode it as a possible decompression bomb.\n'
                width, height = downscaled.size
                return (
                    f'{header}Too large to view: {width}x{height} pixels is over the {MAX_DECODE_PIXELS:,}-pixel '
                    'limit for downscaling.\n'
                )
            if downscaled is not None:
                (width, height), (shown_width, shown_height) = downscaled.original, downscaled.shown
                header += f'Shown downscaled from {width}x{height} to {shown_width}x{shown_height} pixels.\n'
                raw = downscaled.data
        if len(raw) <= self._max_media_bytes:
            return [header, BinaryContent(data=raw, media_type=media_type)]
        return f'{header}Too large to view: the limit is {self._max_media_bytes} bytes.\n'

    def _long_line_hint(self) -> str:
        """How the note on a cut `read_file` line says to see the rest of it: with a search this toolset offers."""
        search = next((name for name in ('grep', 'search_files') if name in self._tools), None)
        return '' if search is None else f'; {search} with a pattern shows the text around each match'

    def _path_label(self, path: str) -> str:
        if self._max_read_chars is not None and len(path) > self._max_read_chars // 4:
            # The label echoes what the model passed; keep a long one from eating the window.
            return '...' + path[-(self._max_read_chars // 4) :]
        return path

    def _read_header(self, path: str, total: int, content_hash: str) -> str:
        label = self._path_label(path)
        return f'[{label} | {total} lines{" | hash:" + content_hash if self._content_hashes else ""}]\n'

    def _body_budget(self, header: str) -> int | None:
        """Characters left for numbered lines once the header and the longest notice are counted."""
        if self._max_read_chars is None:
            return None
        return max(self._max_read_chars - len(header) - NOTICE_CHARS, 0)

    def _hash_suffix(self, content_hash: str) -> str:
        """The hash a write or edit result shows the model, or nothing when `content_hashes` is off."""
        return f' [hash:{content_hash}]' if self._content_hashes else ''

    async def write_file(
        self, path: str, content: str, *, expected_hash: str | None = None, workspace: WorkspaceBackend
    ) -> str:
        """Write a text file in `workspace` directly, outside an agent run."""
        return await self._write_file(await self._scope(workspace), None, path, content, expected_hash=expected_hash)

    async def _write_file_tool(
        self,
        ctx: RunContext[AgentDepsT],
        path: str,
        content: str,
        *,
        expected_hash: str | None = None,
    ) -> str:
        """Create or overwrite a file with conflict detection.

        Args:
            ctx: The current agent run context.
            path: File path relative to the working directory.
            content: The text content to write.
            expected_hash: If provided, the write is rejected when the file exists
                and its current hash doesn't match (optimistic concurrency).

        Returns:
            Confirmation message with new hash.
        """
        return await self._write_file(
            await self._scope(ctx.workspace),
            event_ctx(ctx, 'FileSystem', asks=True),
            path,
            content,
            expected_hash=expected_hash,
        )

    async def _write_file_tool_unhashed(self, ctx: RunContext[AgentDepsT], path: str, content: str) -> str:
        """Create a file or replace its whole content.

        Args:
            ctx: The current agent run context.
            path: File path relative to the working directory.
            content: The text content to write.
        """
        return await self._write_file(
            await self._scope(ctx.workspace), event_ctx(ctx, 'FileSystem', asks=True), path, content
        )

    async def _announced_state(
        self, scope: _Scope, resolved: str, path: str, *, exists: bool, expected_hash: str | None
    ) -> tuple[str | None, str | None]:
        """The text a listener is shown a write replacing, and the hash the write is then guarded with.

        A stale `expected_hash` for a file that exists is rejected here first, so
        a listener only sees a write that would go ahead; for a missing file the
        hash is ignored, as documented, and the write is announced as a create.
        A new file diffs from empty and is guarded as absent, so one that appears
        while the write is announced is a conflict whether or not it is empty. The
        text is `None` when it cannot be shown: a file the workspace refuses to
        read is announced as headers alone, marked as cut, and written unguarded,
        while an `expected_hash` it cannot check propagates the error; past
        `MAX_DIFF_SOURCE_CHARS` it would not be diffed.
        """
        if not exists:
            return '', _ABSENT_HASH
        try:
            raw = await scope.workspace.read_bytes(resolved)
        except WorkspaceReadOnlyError:
            raise
        except PermissionError:
            if expected_hash is not None:
                raise
            return None, None
        current_hash = bytes_hash(raw)
        if expected_hash is not None:
            check_expected_hash(path, current_hash, expected_hash)
        old = raw.decode('utf-8', errors='replace') if len(raw) <= _DIFF_SOURCE_BYTES else None
        return old, current_hash

    async def _check_guard(self, scope: _Scope, resolved: str, path: str, guard: str) -> None:
        """Refuse a write whose target no longer holds the content it was checked or announced against.

        A file that appeared where none was announced fails against `_ABSENT_HASH`;
        a file that vanished meanwhile is written as a create, as with no guard at all.
        """
        try:
            current = bytes_hash(await scope.workspace.read_bytes(resolved))
        except FileNotFoundError:
            return
        check_expected_hash(path, current, guard)

    @_recoverable
    async def _write_file(
        self,
        scope: _Scope,
        ctx: RunContext[AgentDepsT] | None,
        path: str,
        content: str,
        *,
        expected_hash: str | None = None,
    ) -> str:
        resolved, real = await self._safe_resolve_real(scope, path, write=True)
        async with self._changing(scope, real):
            entry = await self._stat(scope, resolved)
            if entry is not None and entry.is_dir:
                raise ModelRetry(f'Path {path!r} exists and is not a regular file.')
            if (refusal := await self._check_parent(scope, ctx, resolved, path)) is not None:
                return refusal

            # Outside a run nothing is announced: the diff is for listeners, and the
            # check of `expected_hash` just before the write is the whole contract.
            guard = expected_hash if entry is not None else None
            if ctx is not None:
                old, guard = await self._announced_state(
                    scope, resolved, path, exists=entry is not None, expected_hash=expected_hash
                )
                change = Change.propose(
                    **self._event_location(scope, resolved), operation='write', old=old, new=content
                )
                if (refusal := await self._request(scope, ctx, change, path=path, resolved=resolved)) is not None:
                    return refusal

            if guard is not None:
                await self._check_guard(scope, resolved, path, guard)
            raw = content.encode('utf-8')
            await scope.workspace.write_bytes(resolved, raw)

        new_hash = bytes_hash(raw)
        # Counted as `split_lines` splits: one per line feed, plus a final line without one.
        lines = content.count('\n') + (content[-1:] not in ('', '\n'))
        if ctx is not None:
            await ctx.emit(FileWrittenEvent(**self._event_location(scope, resolved), content_hash=new_hash))
        return f'Wrote {len(content)} chars ({lines} lines) to {path}.{self._hash_suffix(new_hash)}'

    async def _check_parent(
        self, scope: _Scope, ctx: RunContext[AgentDepsT] | None, resolved: str, path: str
    ) -> str | None:
        """Refuse a new file at `resolved` below a file, or below a missing directory unless `create_parents` is set.

        Checked before the announcement, like `create_directory` does, so a
        listener is only asked about a change the filesystem would accept. With
        `create_parents`, the missing directories are checked against the patterns
        as writes, all before any is created, then each is announced and created
        like a `create_directory`. Returns a listener's refusal, or `None`.
        """
        parent = scope.paths.dirname(resolved)
        entry, missing = await missing_parents(scope, resolved)
        if entry is not None and not entry.is_dir:
            raise ModelRetry(f'Path {path!r} has a parent that is not a directory.')
        if not missing:
            return None
        if not self._create_parents:
            parent_rel = scope.relative(parent, scope.bounds.root)
            raise FileNotFoundError(
                f"Parent directory '{parent_rel}' does not exist. Create the parent directory first."
            )
        if entry is None:
            raise ModelRetry(
                f'Path {path!r} would create more than {MAX_PARENTS_TO_CREATE} missing parent directories. '
                'Create fewer at once.'
            )
        for directory in missing:
            await self._safe_resolve(scope, directory, write=True)
        for directory in reversed(missing):
            if (refusal := await self._create_parent(scope, ctx, directory, path)) is not None:
                return refusal
        return None

    async def _parents_to_create(self, workspace: WorkspaceBackend, path: str) -> list[str]:
        """The missing parents a write to `path` would create, relative to the root, outermost first.

        Only asked of a toolset with `create_parents` (see `creates_parents`). None for a path the tools refuse,
        which is never probed beyond those checks, so nothing about a path outside the root or the patterns is
        learned from the answer.
        """
        scope = await self._scope(workspace)
        try:
            resolved = await self._safe_resolve(scope, path, write=True)
        except PermissionError:
            return []
        _, missing = await missing_parents(scope, resolved)
        return [scope.relative(directory, scope.bounds.root) for directory in reversed(missing)]

    async def _create_parent(
        self, scope: _Scope, ctx: RunContext[AgentDepsT] | None, directory: str, path: str
    ) -> str | None:
        """Announce and create one missing parent `directory` of `path`; return a listener's refusal, or `None`."""
        change = Change.propose(**self._event_location(scope, directory), operation='create_directory')
        if (refusal := await self._request(scope, ctx, change, path=directory, resolved=directory)) is not None:
            return refusal
        # As in `create_directory`, the path may have changed while the change was announced. A directory that
        # appeared meanwhile was not created here, so it is not reported.
        if (appeared := await self._stat(scope, directory)) is not None:
            if appeared.is_dir:
                return None
            raise ModelRetry(f'Path {path!r} has a parent that is not a directory.')
        try:
            await scope.workspace.make_dir(directory)
        except (FileExistsError, NotADirectoryError) as exc:
            raise ModelRetry(f'Path {path!r} has a parent that is not a directory.') from exc
        if ctx is not None:
            await ctx.emit(DirectoryCreatedEvent(**self._event_location(scope, directory)))
        return None

    async def _request(
        self, scope: _Scope, ctx: RunContext[AgentDepsT] | None, change: Change, *, path: str, resolved: str
    ) -> str | None:
        """Announce `change` and confirm that `path` still passes the access checks afterwards.

        A listener can hold the request for as long as a human takes, and the
        change is then applied by name, so the path is resolved and checked
        again before the write. Outside a run there is nobody to ask.
        """
        if ctx is None:
            return None
        if (refusal := await change.request(ctx)) is not None:
            return refusal
        if await self._safe_resolve(scope, path, write=True) != resolved:  # pragma: no cover
            # Resolution is textual, so the same path resolves the same way unless the
            # workspace's working directory moved while the change was held.
            raise ModelRetry(f'Path {path!r} was replaced while the change was announced. Retry.')
        return None

    async def edit_file(
        self,
        path: str,
        old_text: str,
        new_text: str,
        *,
        expected_hash: str | None = None,
        workspace: WorkspaceBackend,
    ) -> str:
        """Edit a text file in `workspace` directly, outside an agent run."""
        replacements = [Replacement(old_text=old_text, new_text=new_text)]
        return await self._edit_file(
            await self._scope(workspace), None, path, replacements, expected_hash=expected_hash
        )

    async def _edit_file_tool(
        self,
        ctx: RunContext[AgentDepsT],
        path: str,
        old_text: str | None = None,
        new_text: str | None = None,
        *,
        replacements: list[Replacement] | None = None,
        expected_hash: str | None = None,
    ) -> str:
        """Edit a file by exact string replacement with conflict detection.

        Pass one `old_text`/`new_text` pair, or several as `replacements`. Each
        old_text must appear exactly once in the file as edited by the previous
        replacements; include surrounding context lines to ensure uniqueness.
        The file is only written once every replacement has matched.

        Args:
            ctx: The current agent run context.
            path: File path relative to the working directory.
            old_text: The exact text to find (must appear exactly once).
            new_text: The replacement text.
            replacements: Replacements to apply in order, instead of a single pair.
            expected_hash: If provided, rejects the edit when the file's
                current hash doesn't match (optimistic concurrency).

        Returns:
            Summary with new hash for subsequent operations.
        """
        edits = normalize_replacements(old_text, new_text, replacements)
        return await self._edit_file(
            await self._scope(ctx.workspace),
            event_ctx(ctx, 'FileSystem', asks=True),
            path,
            edits,
            expected_hash=expected_hash,
        )

    async def _edit_file_tool_unhashed(
        self,
        ctx: RunContext[AgentDepsT],
        path: str,
        old_text: str | None = None,
        new_text: str | None = None,
        *,
        replacements: list[Replacement] | None = None,
    ) -> str:
        """Edit a file by exact string replacement.

        Pass one `old_text`/`new_text` pair, or several as `replacements`. Each
        old_text must appear exactly once in the file as edited by the previous
        replacements; include surrounding context lines to ensure uniqueness.
        The file is only written once every replacement has matched.

        Args:
            ctx: The current agent run context.
            path: File path relative to the working directory.
            old_text: The exact text to find (must appear exactly once).
            new_text: The replacement text.
            replacements: Replacements to apply in order, instead of a single pair.
        """
        edits = normalize_replacements(old_text, new_text, replacements)
        return await self._edit_file(
            await self._scope(ctx.workspace), event_ctx(ctx, 'FileSystem', asks=True), path, edits
        )

    @_recoverable
    async def _edit_file(
        self,
        scope: _Scope,
        ctx: RunContext[AgentDepsT] | None,
        path: str,
        replacements: Sequence[Replacement],
        *,
        expected_hash: str | None = None,
    ) -> str:
        resolved, real = await self._safe_resolve_real(scope, path, write=True)
        async with self._changing(scope, real):
            entry = await self._stat(scope, resolved)
            if entry is None or entry.is_dir:
                raise FileNotFoundError(f'File not found: {path}')
            raw = await scope.workspace.read_bytes(resolved)
            if is_binary(raw):
                raise ValueError(f'{path} is a binary file; edit_file only edits text files.')
            current_hash = bytes_hash(raw)

            if expected_hash is not None:
                check_expected_hash(path, current_hash, expected_hash)

            # An edit writes the whole file back, so bytes that are not valid UTF-8 are carried
            # through as they are rather than replaced. No newline translation, so CRLF and the
            # hash are preserved too.
            text = raw.decode('utf-8', errors='surrogateescape')
            shown = raw.decode('utf-8', errors='replace')
            for replacement in replacements:
                # Only the file's own undecodable bytes are written back raw, never the model's text.
                replacement.new_text.encode('utf-8')
            try:
                new_content = apply_replacements(text, replacements, path)
            except ValueError as exc:
                if text != shown and any('\ufffd' in replacement.old_text for replacement in replacements):
                    raise ValueError(
                        f'{exc} {path} is not valid UTF-8: read_file shows each undecodable byte as U+FFFD, '
                        'which does not match the byte, so match only the text around it.'
                    ) from exc
                raise
            new_raw = new_content.encode('utf-8', errors='surrogateescape')
            change = Change.propose(
                **self._event_location(scope, resolved),
                operation='edit',
                old=shown,
                new=new_raw.decode('utf-8', errors='replace'),
            )
            if (refusal := await self._request(scope, ctx, change, path=path, resolved=resolved)) is not None:
                return refusal
            if ctx is not None:
                # A listener may take a while (a human approving the diff, say). The
                # edit was computed from `text`, so the write checks that the file
                # still holds it, and reports a file deleted in the meantime as missing.
                try:
                    now = await scope.workspace.read_bytes(resolved)
                except FileNotFoundError as exc:
                    raise FileNotFoundError(f'File not found: {path}') from exc
                check_expected_hash(path, bytes_hash(now), current_hash)
            await scope.workspace.write_bytes(resolved, new_raw)
        new_hash = bytes_hash(new_raw)
        if ctx is not None:
            await ctx.emit(change.edited(content_hash=new_hash))
        return f'Edited {path}.{self._hash_suffix(new_hash)}'

    async def list_directory(self, path: str = '.', *, workspace: WorkspaceBackend) -> str:
        """List a directory in `workspace` directly, outside an agent run."""
        return await self._list_directory(await self._scope(workspace), None, path)

    async def _list_directory_tool(self, ctx: RunContext[AgentDepsT], path: str = '.') -> str:
        """List the contents of a directory.

        Args:
            ctx: The current agent run context.
            path: Directory path relative to the working directory.

        Returns:
            Paths relative to the working directory, with type indicators and sizes.
        """
        return await self._list_directory(await self._scope(ctx.workspace), event_ctx(ctx, 'FileSystem'), path)

    @_recoverable
    async def _list_directory(self, scope: _Scope, ctx: RunContext[AgentDepsT] | None, path: str = '.') -> str:
        # The listing root is gated by denied patterns but not by
        # allowed_patterns: a directory like '.' never matches a file pattern.
        # Entries are filtered per-entry against allowed_patterns below.
        resolved = await self._safe_resolve(scope, path, check_allowed=False)
        try:
            children = await scope.workspace.list_dir(resolved)
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise NotADirectoryError(f'Not a directory: {path}') from exc

        entries: list[str] = []
        entry_count = 0
        hidden_count = 0
        for entry in sorted(children, key=lambda child: child.name):
            if entry.name.startswith('.'):
                hidden_count += 1
            # Skip dotfiles and dot-directories, matching search_files and
            # find_files so the three walkers agree on what exists.
            if self._walk_entry(scope, entry.path, resolved) is None:
                continue
            line = await self._listing_line(scope, entry)
            if line is None:
                continue
            # Only a listing that actually dropped an entry is marked truncated,
            # so one that merely fills the cap reads as complete.
            if len(entries) >= self._max_list_results:
                entries.append(f'[... truncated at {self._max_list_results} entries]')
                break
            entries.append(line)
            entry_count += 1
        if ctx is not None:
            await ctx.emit(DirectoryListedEvent(**self._event_location(scope, resolved), entry_count=entry_count))
        if hidden_count:
            entries.append(f'[{hidden_count} hidden entries omitted; name a hidden path explicitly to include it]')
        return '\n'.join(entries) if entries else '(empty directory)'

    async def _listing_line(self, scope: _Scope, entry: FileEntry) -> str | None:
        """How `list_directory` shows `entry`, or `None` when nothing is there to show."""
        rel = scope.relative(entry.path, scope.bounds.cwd)
        if entry.is_dir:
            return f'{rel}/'
        size = entry.size
        if size is None:
            stat = await self._stat(scope, entry.path)
            if stat is None:
                # A dangling symlink or an entry deleted mid-walk: leave it out.
                return None
            size = stat.size
        return f'{rel}  (size unknown)' if size is None else f'{rel}  ({size} bytes)'

    async def search_files(
        self, pattern: str, *, path: str = '.', include_glob: str | None = None, workspace: WorkspaceBackend
    ) -> str:
        """Search file contents in `workspace` directly, outside an agent run."""
        return await self._search_files(
            await self._scope(workspace), None, pattern, path=path, include_glob=include_glob
        )

    async def _search_files_tool(
        self, ctx: RunContext[AgentDepsT], pattern: str, *, path: str = '.', include_glob: str | None = None
    ) -> str:
        """Search file contents using a regular expression.

        Args:
            ctx: The current agent run context.
            pattern: Regex pattern to search for.
            path: Directory to search in, relative to the working directory.
            include_glob: If provided, only search files whose path from the root matches this glob, where `*`
                also spans `/`: '*.py' for every Python file, 'src/*.py' for those anywhere under `src`.

        Returns:
            A count of matching lines and files, then the matching lines formatted as file:line_number:text,
            with paths relative to the working directory. A long line is cut to a window around its match.
        """
        return await self._search_files(
            await self._scope(ctx.workspace),
            event_ctx(ctx, 'FileSystem'),
            pattern,
            path=path,
            include_glob=include_glob,
        )

    @_recoverable
    async def _search_files(
        self,
        scope: _Scope,
        ctx: RunContext[AgentDepsT] | None,
        pattern: str,
        *,
        path: str = '.',
        include_glob: str | None = None,
    ) -> str:
        # See list_directory: the search root isn't gated by allowed_patterns;
        # matched files are filtered per-entry below.
        resolved = await self._safe_resolve(scope, path, check_allowed=False)
        try:
            re.compile(pattern)
        # A repeat count past the regex engine's limit, such as `a{99999999999}`, raises `OverflowError`.
        except (re.error, OverflowError) as exc:
            raise ValueError(f'Invalid regex pattern: {exc}') from exc

        entry = await self._stat(scope, resolved)
        # Probe rg on the first call too: walking remote files is only for backends
        # without commands, or when the command path itself fails.
        if entry is not None and await _searches_in_workspace(scope):
            return await self._command_search_files(scope, ctx, entry, resolved, pattern, include_glob)
        # Searched here, the pattern is matched on the event loop, so it must run in linear time.
        search = linear_time_search(pattern)
        include_hidden = bool(include_glob and _explicit_hidden(include_glob))
        files, walk_cut, hidden_count = await self._files_to_search(
            scope, entry, resolved, include_hidden=include_hidden
        )

        hits: list[_Hit] = []
        skipped: list[str] = []
        capped = False
        for file in sorted(files, key=lambda child: _sort_key(child.path)):
            text = await self._text_to_search(
                scope, file, resolved, include_glob=include_glob, include_hidden=include_hidden, skipped=skipped
            )
            if text is None:
                continue
            relative = scope.relative(file.path, scope.bounds.cwd)
            matches, capped = matching_lines(
                text, search, relative, self._max_search_results - len(hits), self._max_line_chars
            )
            hits.extend(_Hit(line, relative, match=True) for line in matches)
            if capped:
                break

        results = await self._finish_content_search(
            scope, ctx, resolved, pattern, hits, capped=capped, unit='matches', walk_cut=walk_cut
        )
        if skipped:
            results.append(
                f'[{len(skipped)} files skipped (too large or unreadable): {", ".join(skipped[:10])}'
                f'{", ..." if len(skipped) > 10 else ""}]'
            )
        return _with_walk_notice(results, walk_cut, hidden_count)

    async def _files_to_search(
        self, scope: _Scope, entry: FileEntry | None, resolved: str, *, include_hidden: bool
    ) -> tuple[list[FileEntry], bool, int]:
        """The files `search_files` reads, whether its walk was cut short, and how many hidden entries it left out."""
        if entry is None:
            return [], False, 0
        if not entry.is_dir:
            return [entry], False, 0
        walked, walk_cut = await self._walk(scope, resolved, include_hidden=include_hidden)
        # Hidden directories are pruned; count their directory entry, not unseen descendants.
        hidden_count = (
            0 if include_hidden else sum(_is_hidden(scope.relative(child.path, resolved)) for child in walked)
        )
        return [child for child in walked if not child.is_dir], walk_cut, hidden_count

    async def _text_to_search(
        self,
        scope: _Scope,
        file: FileEntry,
        resolved: str,
        *,
        include_glob: str | None,
        include_hidden: bool,
        skipped: list[str],
    ) -> str | None:
        """The text `search_files` matches in `file`, or `None`; a file too large or unreadable joins `skipped`."""
        rel_str = self._walk_entry(scope, file.path, resolved, include_hidden=include_hidden)
        if rel_str is None:
            return None
        if include_glob and not fnmatch.fnmatch(rel_str, include_glob):
            return None
        # Contents are read, so a file that links outside the root, or to a file the patterns hide, is skipped.
        # That includes a named file target, whose real path `_safe_resolve` checked only for denials.
        if not await self._readable_entry(scope, file.path):
            return None
        if file.size is not None and file.size > _MAX_SEARCH_FILE_BYTES:
            skipped.append(scope.relative(file.path, scope.bounds.cwd))
            return None
        try:
            raw = await scope.workspace.read_bytes(file.path)
        except WorkspaceUnavailableError:
            # The environment is gone, so the rest of the tree is unreadable too.
            raise
        except (WorkspaceError, OSError):
            # A single inaccessible file should not hide matches in the rest of the tree.
            skipped.append(scope.relative(file.path, scope.bounds.cwd))
            return None
        if is_binary(raw):
            return None
        return raw.decode('utf-8', errors='replace')

    async def _command_search_files(
        self,
        scope: _Scope,
        ctx: RunContext[AgentDepsT] | None,
        entry: FileEntry,
        resolved: str,
        pattern: str,
        include_glob: str | None,
    ) -> str:
        cwd = resolved if entry.is_dir else scope.paths.dirname(resolved)
        target = '.' if entry.is_dir else scope.paths.basename(resolved)
        prepare, permitted = self._batch_authorizer(scope, cwd)
        prefix = scope.relative(cwd, scope.bounds.root)
        include_hidden = bool(include_glob and _explicit_hidden(include_glob))
        # `rg --glob` anchors a glob with a `/` in it and its `*` stops at `/`, so `src/*.py` would
        # miss `src/pkg/m.py`. Such a glob is matched with `fnmatch` below instead, as without `rg`,
        # unless it uses syntax only `rg` understands.
        fnmatch_only = bool(include_glob and '/' in include_glob and not _RG_ONLY_GLOB.search(include_glob))
        targets = [target]
        hidden_flag = _ripgrep_hidden(include_glob)
        if (
            include_glob
            and fnmatch_only
            and entry.is_dir
            and (directories := _directories_holding(include_glob, prefix))
        ):
            # `rg` searches only the directories the glob's matches are in, so matches elsewhere cannot
            # fill its output cap. They are targets, not a `--glob`, which would override ignore files.
            targets = [d for d in directories if await self._stat(scope, scope.paths.join(cwd, d)) is not None]

        try:
            if scope.bounds.lacks_ripgrep:
                raise RipgrepNotFoundError
            if not targets:  # None of the glob's directories exists.
                hits, capped, unreadable = [], False, []
            else:
                hits, capped, unreadable = await run_ripgrep(
                    scope.workspace,
                    _search_files_arguments(
                        pattern,
                        targets,
                        include_glob=include_glob,
                        prefix=prefix,
                        fnmatch_only=fnmatch_only,
                        hidden_flag=hidden_flag,
                    ),
                    cwd=cwd,
                    limit=self._max_search_results,
                    accept=lambda record: (
                        self._match_line(
                            scope,
                            cwd,
                            record,
                            include_hidden=include_hidden or bool(hidden_flag),
                            columns=True,
                            regex=pattern,
                        )
                        if (not fnmatch_only or _glob_selects(include_glob, prefix, record)) and permitted(record)
                        else None
                    ),
                    prepare=prepare,
                )
        except RipgrepNotFoundError:
            _fall_back_from_ripgrep(scope)
            hits, capped, unreadable = await run_posix_search(
                scope.workspace,
                cwd=cwd,
                target=target,
                explicit_file=not entry.is_dir,
                pattern=pattern,
                include_hidden=include_hidden,
                limit=self._max_search_results,
                accept=functools.partial(
                    self._selected_match,
                    scope,
                    cwd,
                    include_glob=include_glob,
                    prefix=prefix,
                    include_hidden=include_hidden,
                    permitted=permitted,
                    regex=pattern,
                ),
                prepare=prepare,
            )
        results = await self._finish_content_search(
            scope, ctx, resolved, pattern, hits, capped=capped, unit='lines or search output byte limit'
        )
        return self._with_unreadable(scope, cwd, results or ['No matches found.'], unreadable)

    async def _selected_match(
        self,
        scope: _Scope,
        cwd: str,
        record: Record,
        *,
        include_glob: str | None,
        prefix: str,
        include_hidden: bool,
        permitted: Callable[[Record], bool],
        regex: str,
    ) -> _Hit | None:
        """The line `search_files` shows for a POSIX search match, or `None` when `include_glob` or a check drops it."""
        if not _glob_selects(include_glob, prefix, record):
            return None
        return await self._authorized_match(
            scope,
            cwd,
            record,
            include_hidden=include_hidden,
            permitted=permitted,
            regex=regex,
        )

    def _with_unreadable(self, scope: _Scope, cwd: str, lines: list[str], unreadable: list[Unreadable]) -> str:
        """A search result, ending with a note naming the paths it could not read, grouped by reason.

        Paths the patterns hide stay unnamed but are still counted, so the note never reveals them.
        """
        by_reason: dict[str, list[str | None]] = {}
        for entry in unreadable:
            path = scope.absolute(cwd, entry.path)
            by_reason.setdefault(entry.reason, []).append(self._walk_entry(scope, path, cwd, include_hidden=True))
        for reason, paths in by_reason.items():
            named = [path for path in paths if path is not None]
            shown = ', '.join(named[:_MAX_UNREADABLE_NAMED]) + (', ...' if len(named) > _MAX_UNREADABLE_NAMED else '')
            noun = 'path' if len(paths) == 1 else 'paths'
            lines.append(f'[{len(paths)} {noun} could not be read ({reason}){": " + shown if shown else ""}]')
        return '\n'.join(lines)

    def _searched(
        self, scope: _Scope, resolved: str, pattern: str, *, search: SearchKind, match_count: int, truncated: bool
    ) -> FilesSearchedEvent:
        return FilesSearchedEvent(
            **self._event_location(scope, resolved),
            pattern=pattern,
            search_kind=search,
            match_count=match_count,
            truncated=truncated,
        )

    async def _finish_content_search(
        self,
        scope: _Scope,
        ctx: RunContext[AgentDepsT] | None,
        resolved: str,
        pattern: str,
        hits: list[_Hit],
        *,
        capped: bool,
        unit: str,
        walk_cut: bool = False,
    ) -> list[str]:
        """Announce a content search, then return its lines, led by the count header and ended by any truncation notice."""
        lines = [hit.line for hit in hits]
        await self._finish_search(
            scope,
            ctx,
            resolved,
            pattern,
            lines,
            search='grep',
            capped=capped,
            cap=self._max_search_results,
            unit=unit,
            walk_cut=walk_cut,
        )
        return _with_count_header(lines, hits, partial=capped or walk_cut, cap=self._max_search_results)

    async def _finish_search(
        self,
        scope: _Scope,
        ctx: RunContext[AgentDepsT] | None,
        resolved: str,
        pattern: str,
        lines: list[str],
        *,
        search: SearchKind,
        capped: bool,
        cap: int,
        unit: str,
        walk_cut: bool = False,
    ) -> None:
        """Announce a search that found `lines`, then end them with a notice when it stopped at `cap` `unit`."""
        if ctx is not None:
            await ctx.emit(
                self._searched(
                    scope, resolved, pattern, search=search, match_count=len(lines), truncated=capped or walk_cut
                )
            )
        if capped:
            lines.append(f'[... truncated at {cap} {unit}]')

    async def find_files(self, pattern: str, *, path: str = '.', workspace: WorkspaceBackend) -> str:
        """Find files by glob pattern in `workspace` directly, outside an agent run."""
        return await self._find_files(await self._scope(workspace), None, pattern, path=path)

    async def _find_files_tool(self, ctx: RunContext[AgentDepsT], pattern: str, *, path: str = '.') -> str:
        """Find files by glob pattern (name matching, not content search).

        Args:
            ctx: The current agent run context.
            pattern: Glob pattern to match, relative to `path` (e.g. '*.py',
                '**/*.json'). Absolute patterns are rejected.
            path: Directory to search in, relative to the working directory.

        Returns:
            Newline-separated list of matching file paths relative to the working directory.
        """
        return await self._find_files(
            await self._scope(ctx.workspace), event_ctx(ctx, 'FileSystem'), pattern, path=path
        )

    @_recoverable
    async def _find_files(
        self,
        scope: _Scope,
        ctx: RunContext[AgentDepsT] | None,
        pattern: str,
        *,
        path: str = '.',
        files_only: bool = False,
    ) -> str:
        if scope.paths.isabs(pattern):
            raise ValueError(f'Pattern {pattern!r} must be relative to the search path, not absolute.')
        parts, directories_only = glob_parts(pattern)

        # See list_directory: the find root isn't gated by allowed_patterns;
        # matched entries are filtered per-entry below.
        resolved = await self._safe_resolve(scope, path, check_allowed=False)
        entry = await self._stat(scope, resolved)
        if entry is None or not entry.is_dir:
            raise NotADirectoryError(f'Not a directory: {path}')

        # Without `**`, nothing deeper than the pattern's own components can match.
        max_depth = None if '**' in parts else len(parts)
        include_hidden = _explicit_hidden(pattern)
        walked, walk_cut = await self._walk(scope, resolved, max_depth=max_depth, include_hidden=include_hidden)
        # Report only the entries observed: the walk prunes hidden subdirectories.
        hidden_count = 0 if include_hidden else _hidden_found(scope, walked, resolved, parts)
        found = [
            child
            for child in walked
            if (not child.is_dir if files_only else child.is_dir or not directories_only)
            and glob_match(parts, scope.relative(child.path, resolved).split('/'))
        ]

        matches: list[str] = []
        capped = False
        for match in sorted(found, key=lambda child: _sort_key(child.path)):
            if not await self._findable(scope, match, resolved, include_hidden=include_hidden):
                continue
            if len(matches) >= self._max_find_results:
                capped = True
                break
            rel = scope.relative(match.path, scope.bounds.cwd)
            suffix = '/' if match.is_dir else ''
            matches.append(f'{rel}{suffix}')

        await self._finish_search(
            scope,
            ctx,
            resolved,
            pattern,
            matches,
            search='find',
            capped=capped,
            cap=self._max_find_results,
            unit='matches',
            walk_cut=walk_cut,
        )
        return _with_walk_notice(matches, walk_cut, hidden_count)

    async def _findable(self, scope: _Scope, match: FileEntry, resolved: str, *, include_hidden: bool) -> bool:
        """Whether `find_files` reports a walked entry its pattern matched."""
        if self._walk_entry(scope, match.path, resolved, include_hidden=include_hidden) is None:
            return False
        # A dangling symlink is inside the root but names nothing.
        return match.is_dir or match.size is not None or await scope.workspace.exists(match.path)

    async def list_files(self, path: str = '.', *, glob: str | None = None, workspace: WorkspaceBackend) -> str:
        """List files with ripgrep in `workspace` directly, outside an agent run."""
        return await self._list_files(await self._scope(workspace), None, path, glob=glob)

    async def _list_files_tool(self, ctx: RunContext[AgentDepsT], path: str = '.', *, glob: str | None = None) -> str:
        """List files under a directory, recursively, sorted by path, respecting ignore files and skipping hidden files.

        Args:
            ctx: The current agent run context.
            path: Directory to list, relative to the working directory.
            glob: If provided, only list files matching this glob (e.g. '*.py' or 'src/**').

        Returns:
            One file path per line, relative to the working directory.
        """
        return await self._list_files(await self._scope(ctx.workspace), event_ctx(ctx, 'FileSystem'), path, glob=glob)

    @_recoverable
    async def _list_files(
        self, scope: _Scope, ctx: RunContext[AgentDepsT] | None, path: str = '.', *, glob: str | None
    ) -> str:
        if not await _searches_in_workspace(scope):
            # Read-only and filesystem-only workspaces refuse `rg`, and Windows ones may lack it; walk the files instead.
            pattern = '**' if glob is None else glob if '/' in glob else f'**/{glob}'
            return await self._find_files(scope, ctx, pattern, path=path, files_only=True)
        resolved = await self._safe_resolve(scope, path, check_allowed=False)
        entry = await self._stat(scope, resolved)
        if entry is None or not entry.is_dir:
            raise NotADirectoryError(f'Path {path!r} is not a directory.')
        prepare, permitted = self._batch_authorizer(scope, resolved)
        include_hidden = bool(glob and _explicit_hidden(glob))
        hidden_flag = _ripgrep_hidden(glob)
        arguments = [
            '--files',
            '--sort',
            'path',
            *(_ripgrep_glob(glob, hidden_flag) if glob is not None else []),
        ]
        try:
            if scope.bounds.lacks_ripgrep:
                raise RipgrepNotFoundError
            results, capped, unreadable = await run_ripgrep(
                scope.workspace,
                arguments,
                cwd=resolved,
                limit=self._max_find_results,
                listing=True,
                accept=lambda record: (
                    self._ripgrep_entry(scope, resolved, record, include_hidden=include_hidden or bool(hidden_flag))
                    if permitted(record)
                    else None
                ),
                prepare=prepare,
            )
        except RipgrepNotFoundError:
            _fall_back_from_ripgrep(scope)
            results, capped, unreadable = await run_posix_search(
                scope.workspace,
                cwd=resolved,
                include_hidden=include_hidden,
                limit=self._max_find_results,
                accept=functools.partial(
                    self._globbed_entry,
                    scope,
                    resolved,
                    glob=glob,
                    include_hidden=include_hidden,
                    permitted=permitted,
                ),
                prepare=prepare,
            )
        await self._finish_search(
            scope,
            ctx,
            resolved,
            glob or '',
            results,
            search='find',
            capped=capped,
            cap=self._max_find_results,
            unit='files',
        )
        return self._with_unreadable(scope, resolved, results or ['No files found.'], unreadable)

    async def grep(
        self,
        pattern: str,
        *,
        path: str = '.',
        glob: str | None = None,
        file_type: str | None = None,
        ignore_case: bool = False,
        literal: bool = False,
        context: int = 0,
        workspace: WorkspaceBackend,
    ) -> str:
        """Search file contents with ripgrep in `workspace` directly, outside an agent run."""
        return await self._grep(
            await self._scope(workspace),
            None,
            pattern,
            path=path,
            glob=glob,
            file_type=file_type,
            ignore_case=ignore_case,
            literal=literal,
            context=context,
        )

    async def _grep_tool(
        self,
        ctx: RunContext[AgentDepsT],
        pattern: str,
        *,
        path: str = '.',
        glob: str | None = None,
        file_type: str | None = None,
        ignore_case: bool = False,
        literal: bool = False,
        context: int = 0,
    ) -> str:
        """Search file contents with ripgrep, respecting ignore files and skipping hidden files.

        Args:
            ctx: The current agent run context.
            pattern: Regular expression (ripgrep syntax), or exact text when `literal` is set.
            path: Directory or file to search, relative to the working directory.
            glob: If provided, only search files matching this glob (e.g. '*.py').
            file_type: If provided, only search this ripgrep file type (e.g. 'py', 'rust').
            ignore_case: Match case-insensitively.
            literal: Treat `pattern` as exact text rather than a regular expression.
            context: Lines of context to show around each match (0 to 20).

        Returns:
            A count of matching lines and files, then matches as `file:line:text` and context lines as
            `file-line-text`. Paths are relative to the working directory. A long line is cut to a window
            around its match.
        """
        return await self._grep(
            await self._scope(ctx.workspace),
            event_ctx(ctx, 'FileSystem'),
            pattern,
            path=path,
            glob=glob,
            file_type=file_type,
            ignore_case=ignore_case,
            literal=literal,
            context=context,
        )

    @_recoverable
    async def _grep(
        self,
        scope: _Scope,
        ctx: RunContext[AgentDepsT] | None,
        pattern: str,
        *,
        path: str,
        glob: str | None,
        file_type: str | None,
        ignore_case: bool,
        literal: bool,
        context: int,
    ) -> str:
        if not 0 <= context <= 20:
            raise ValueError('context must be between 0 and 20.')
        if not await _searches_in_workspace(scope):
            # Read-only and filesystem-only workspaces refuse `rg`, and Windows ones may lack it; read the files instead.
            if file_type is not None:
                raise ValueError(_FILE_TYPE_NEEDS_RIPGREP)
            if context:
                raise ValueError(
                    '`context` needs a search command, which this workspace cannot run, so context lines are '
                    'unavailable; search with `context=0`, then call `read_file` with an `offset` near the match.'
                )
            return await self._search_files(
                scope, ctx, _grep_regex(pattern, ignore_case=ignore_case, literal=literal), path=path, include_glob=glob
            )
        resolved = await self._safe_resolve(scope, path, check_allowed=False)
        entry = await self._stat(scope, resolved)
        if entry is None:
            raise FileNotFoundError(f'Path {path!r} is not a file or directory.')
        if entry.is_dir:
            cwd, target = resolved, '.'
        else:
            cwd, target = scope.paths.dirname(resolved), posixpath.join('.', scope.paths.basename(resolved))
        prepare, permitted = self._batch_authorizer(scope, cwd)
        include_hidden = bool(glob and _explicit_hidden(glob))
        hidden_flag = _ripgrep_hidden(glob)
        regex = _grep_regex(pattern, ignore_case=ignore_case, literal=literal)
        arguments = _grep_arguments(
            pattern,
            target,
            glob=glob,
            hidden_flag=hidden_flag,
            file_type=file_type,
            ignore_case=ignore_case,
            literal=literal,
            context=context,
        )
        try:
            if scope.bounds.lacks_ripgrep:
                raise RipgrepNotFoundError
            hits, capped, unreadable = await run_ripgrep(
                scope.workspace,
                arguments,
                cwd=cwd,
                limit=self._max_search_results,
                accept=lambda record: (
                    self._match_line(
                        scope,
                        cwd,
                        record,
                        include_hidden=include_hidden or bool(hidden_flag),
                        columns=True,
                        regex=regex,
                    )
                    if permitted(record)
                    else None
                ),
                prepare=prepare,
            )
        except RipgrepNotFoundError:
            _fall_back_from_ripgrep(scope)
            if file_type is not None:
                raise ValueError(_FILE_TYPE_NEEDS_RIPGREP)
            hits, capped, unreadable = await run_posix_search(
                scope.workspace,
                cwd=cwd,
                target=target,
                explicit_file=not entry.is_dir,
                pattern=pattern,
                literal=literal,
                ignore_case=ignore_case,
                context=context,
                include_hidden=include_hidden,
                limit=self._max_search_results,
                accept=functools.partial(
                    self._globbed_match,
                    scope,
                    cwd,
                    glob=glob,
                    include_hidden=include_hidden,
                    permitted=permitted,
                    regex=regex,
                ),
                prepare=prepare,
            )
        results = await self._finish_content_search(scope, ctx, resolved, pattern, hits, capped=capped, unit='lines')
        return self._with_unreadable(scope, cwd, results or ['No matches found.'], unreadable)

    def _batch_authorizer(
        self, scope: _Scope, cwd: str
    ) -> tuple[Callable[[list[Record]], Awaitable[None]], Callable[[Record], bool]]:
        allowed: set[str] = set()
        prepare = functools.partial(self._authorize_batch, scope, cwd, allowed)
        return prepare, functools.partial(_batch_permits, scope, cwd, allowed)

    async def _authorize_batch(self, scope: _Scope, cwd: str, allowed: set[str], records: list[Record]) -> None:
        """Add to `allowed` the paths of `records` whose real path, where checked, is inside the root and readable."""
        paths = list(dict.fromkeys(scope.absolute(cwd, record.path) for record in records))
        if not scope.bounds.checks_realpath:
            allowed.update(paths)
            return
        if all(record.real_path is not None for record in records):
            allowed.update(
                scope.absolute(cwd, record.path)
                for record in records
                if record.real_path is not None
                and scope.contains(scope.bounds.root, record.real_path)
                and self._patterns.readable(scope.relative(record.real_path, scope.bounds.root))
            )
            return
        # Resolve all candidates in the workspace in one command; never trust a lexical
        # path alone, since an in-root symlink can expose an out-of-root target.
        for offset in range(0, len(paths), 500):
            chunk = paths[offset : offset + 500]
            realpaths = await self._real_paths(scope, chunk)
            allowed.update(
                path
                for path, real in zip(chunk, realpaths)
                if scope.contains(scope.bounds.root, real)
                and self._patterns.readable(scope.relative(real, scope.bounds.root))
            )

    async def _real_paths(self, scope: _Scope, paths: list[str]) -> list[str]:
        """The real path of each of `paths`, resolved in the workspace in one command."""
        if scope.workspace.platform == 'windows':
            # A `'windows'` workspace is this machine, where each resolves natively, with no shell script.
            return [await scope.workspace.realpath(path) for path in paths]
        result = await scope.workspace.run(
            "sh -c 'for file do "
            + realpath_snippet('exit 2')
            + 'printf "%s\\\\0" "$real"; done\' sh '
            + shlex.join(paths),
            shell=True,
            timeout=SEARCH_TIMEOUT,
        )
        if result.exit_code != 0:
            raise ModelRetry(f'Could not resolve search paths: {result.stderr.strip()}')
        realpaths = result.stdout.split('\0')
        if len(realpaths) != len(paths) + 1 or realpaths[-1]:
            raise ModelRetry('Could not resolve search paths.')
        return realpaths[:-1]

    async def _globbed_entry(
        self,
        scope: _Scope,
        cwd: str,
        record: Record,
        *,
        glob: str | None,
        include_hidden: bool,
        permitted: Callable[[Record], bool],
    ) -> str | None:
        """The path `list_files` shows for a POSIX search entry, or `None` when `glob` or a check drops it."""
        if glob is not None and not fnmatch.fnmatch(posixpath.normpath(record.path), glob):
            return None
        return await self._authorized_entry(scope, cwd, record, include_hidden=include_hidden, permitted=permitted)

    async def _globbed_match(
        self,
        scope: _Scope,
        cwd: str,
        record: Record,
        *,
        glob: str | None,
        include_hidden: bool,
        permitted: Callable[[Record], bool],
        regex: str,
    ) -> _Hit | None:
        """The line `grep` shows for a POSIX search match, or `None` when `glob` or a check drops it."""
        if glob is not None and not fnmatch.fnmatch(posixpath.normpath(record.path), glob):
            return None
        return await self._authorized_match(
            scope, cwd, record, include_hidden=include_hidden, permitted=permitted, regex=regex
        )

    async def _authorized_entry(
        self,
        scope: _Scope,
        cwd: str,
        record: Record,
        *,
        include_hidden: bool = False,
        permitted: Callable[[Record], bool] | None = None,
    ) -> str | None:
        path = scope.absolute(cwd, record.path)
        if not (permitted(record) if permitted is not None else await self._readable_entry(scope, path)):
            return None
        return self._ripgrep_entry(scope, cwd, record, include_hidden=include_hidden)

    async def _authorized_match(
        self,
        scope: _Scope,
        cwd: str,
        record: Record,
        *,
        include_hidden: bool = False,
        permitted: Callable[[Record], bool] | None = None,
        regex: str,
    ) -> _Hit | None:
        if await self._authorized_entry(scope, cwd, record, include_hidden=include_hidden, permitted=permitted) is None:
            return None
        return self._match_line(scope, cwd, record, include_hidden=include_hidden, regex=regex)

    def _ripgrep_entry(self, scope: _Scope, cwd: str, record: Record, *, include_hidden: bool = False) -> str | None:
        """Authorize a path `rg` printed and return it relative to the working directory, or `None` to drop it.

        Hidden entries are kept only when the caller explicitly names a dotfile.
        """
        target = scope.absolute(cwd, record.path)
        if self._walk_entry(scope, target, cwd, include_hidden=include_hidden) is None:
            return None
        return scope.relative(target, scope.bounds.cwd)

    def _match_line(
        self,
        scope: _Scope,
        cwd: str,
        record: Record,
        *,
        include_hidden: bool = False,
        columns: bool = False,
        regex: str | None = None,
    ) -> _Hit | None:
        """Rebuild ripgrep's `path:line:text` (match) or `path-line-text` (context) line for an authorized path.

        With `columns`, a match record carries `rg --column`'s byte column after its line number, which is
        dropped. A line longer than `max_line_chars` is cut around that column, or, for a POSIX search, around
        where `regex` matches it.
        """
        entry = self._ripgrep_entry(scope, cwd, record, include_hidden=include_hidden)
        if entry is None:
            return None
        number, separator, text = _split_number(record.text)
        match = separator == ':'
        column: int | None = None
        if match and columns:
            column_text, _, text = _split_number(text)
            column = int(column_text)
        max_chars = self._max_line_chars
        if max_chars is not None and len(text) > max_chars:
            text = _cut_search_line(
                text, int(number), max_chars, match=match, ripgrep=columns, column=column, regex=regex
            )
        return _Hit(f'{entry}{separator}{number}{separator}{text}', entry, match)

    async def create_directory(self, path: str, *, workspace: WorkspaceBackend) -> str:
        """Create a directory in `workspace` directly, outside an agent run."""
        return await self._create_directory(await self._scope(workspace), None, path)

    async def _create_directory_tool(self, ctx: RunContext[AgentDepsT], path: str) -> str:
        """Create a directory and any missing parents.

        Args:
            ctx: The current agent run context.
            path: Directory path relative to the working directory.

        Returns:
            Confirmation message.
        """
        return await self._create_directory(
            await self._scope(ctx.workspace), event_ctx(ctx, 'FileSystem', asks=True), path
        )

    async def _nearest_existing_is_dir(self, scope: _Scope, path: str) -> bool:
        """Whether the closest existing ancestor of `path` (or the filesystem root) is a directory."""
        current = scope.paths.dirname(path)
        while True:
            try:
                return (await scope.workspace.stat(current)).is_dir
            except FileNotFoundError:
                parent = scope.paths.dirname(current)
                if parent == current:  # pragma: no cover -- the workspace root always exists
                    return True
                current = parent
            except NotADirectoryError:
                return False

    @_recoverable
    async def _create_directory(self, scope: _Scope, ctx: RunContext[AgentDepsT] | None, path: str) -> str:
        resolved = await self._safe_resolve(scope, path, write=True)
        entry = await self._stat(scope, resolved)
        if entry is not None:
            if entry.is_dir:
                # Nothing changes, so there is nothing to announce or report.
                return f'Created directory: {path}'
            # The same collisions `make_dir` reports below, checked first so a
            # listener is only asked about a directory that can be created.
            raise ModelRetry(f'Path {path!r} exists and is not a directory.')
        if not await self._nearest_existing_is_dir(scope, resolved):
            raise ModelRetry(f'Path {path!r} has a parent that is not a directory.')
        change = Change.propose(**self._event_location(scope, resolved), operation='create_directory')
        if (refusal := await self._request(scope, ctx, change, path=path, resolved=resolved)) is not None:
            return refusal
        # The checks above already named these collisions; here they mean the
        # path changed while the change was announced. A directory that
        # appeared in the meantime was not created here, so it is not reported.
        if (appeared := await self._stat(scope, resolved)) is not None:
            if appeared.is_dir:
                return f'Created directory: {path}'
            raise ModelRetry(f'Path {path!r} exists and is not a directory.')
        try:
            await scope.workspace.make_dir(resolved)
        except FileExistsError as exc:
            raise ModelRetry(f'Path {path!r} exists and is not a directory.') from exc
        except NotADirectoryError as exc:
            raise ModelRetry(f'Path {path!r} has a parent that is not a directory.') from exc
        if ctx is not None:
            await ctx.emit(DirectoryCreatedEvent(**self._event_location(scope, resolved)))
        return f'Created directory: {path}'

    async def _require_file(self, scope: _Scope, resolved: str, path: str, *, tool: str) -> FileEntry:
        """The entry of a `delete_file`, `move_file` or `copy_file` source, refusing one that is missing or a directory."""
        entry = await self._stat(scope, resolved)
        if entry is None:
            raise FileNotFoundError(f'File not found: {path}')
        if entry.is_dir:
            raise ModelRetry(f'Path {path!r} is a directory; {tool} only works on files.')
        return entry

    async def _check_destination(
        self,
        scope: _Scope,
        ctx: RunContext[AgentDepsT] | None,
        source: tuple[str, str],
        real: str,
        resolved: str,
        path: str,
        *,
        moving: bool,
    ) -> str | None:
        """Refuse a move or copy onto its source or a directory, then check the parent as `write_file` does.

        `source` is the source's resolved and real path. A move whose destination is spelled like its source but for
        case, on a platform that folds case, is a case-only rename and goes ahead, as `Workspace.move` allows; one
        reached another way, such as through a symlinked directory, is still the file itself.
        """
        source_resolved, source_real = source
        paths = scope.paths
        renames_case = (
            moving and resolved != source_resolved and paths.normcase(resolved) == paths.normcase(source_resolved)
        )
        if real == source_real and not renames_case:
            raise ModelRetry(f'{path!r} is the file being moved or copied; choose another destination.')
        entry = await self._stat(scope, resolved)
        if entry is not None and entry.is_dir:
            raise ModelRetry(f'Path {path!r} exists and is not a regular file.')
        return await self._check_parent(scope, ctx, resolved, path)

    async def delete_file(self, path: str, *, expected_hash: str | None = None, workspace: WorkspaceBackend) -> str:
        """Delete a file in `workspace` directly, outside an agent run."""
        return await self._delete_file(await self._scope(workspace), None, path, expected_hash=expected_hash)

    async def _delete_file_tool(
        self, ctx: RunContext[AgentDepsT], path: str, *, expected_hash: str | None = None
    ) -> str:
        """Delete a file with conflict detection.

        Args:
            ctx: The current agent run context.
            path: File path relative to the working directory.
            expected_hash: If provided, the delete is rejected when the file's
                current hash doesn't match (optimistic concurrency).
        """
        return await self._delete_file(
            await self._scope(ctx.workspace), event_ctx(ctx, 'FileSystem', asks=True), path, expected_hash=expected_hash
        )

    async def _delete_file_tool_unhashed(self, ctx: RunContext[AgentDepsT], path: str) -> str:
        """Delete a file.

        Args:
            ctx: The current agent run context.
            path: File path relative to the working directory.
        """
        return await self._delete_file(await self._scope(ctx.workspace), event_ctx(ctx, 'FileSystem', asks=True), path)

    @_recoverable
    async def _delete_file(
        self, scope: _Scope, ctx: RunContext[AgentDepsT] | None, path: str, *, expected_hash: str | None = None
    ) -> str:
        resolved, real = await self._safe_resolve_real(scope, path, write=True)
        async with self._changing(scope, real):
            await self._require_file(scope, resolved, path, tool='delete_file')
            guard = expected_hash
            if ctx is not None:
                old, guard = await self._announced_state(
                    scope, resolved, path, exists=True, expected_hash=expected_hash
                )
                change = Change.propose(**self._event_location(scope, resolved), operation='delete', old=old)
                if (refusal := await self._request(scope, ctx, change, path=path, resolved=resolved)) is not None:
                    return refusal
                # The same bytes behind a parent symlink retargeted meanwhile would pass the hash check.
                await self._recheck_path(scope, path, (resolved, real))
                # Without a hash to guard it, only this keeps a directory swapped in meanwhile from being removed.
                await self._require_file(scope, resolved, path, tool='delete_file')
            if guard is not None:
                await self._check_guard(scope, resolved, path, guard)
            await scope.workspace.remove(resolved)
        if ctx is not None:
            await ctx.emit(FileDeletedEvent(**self._event_location(scope, resolved)))
        return f'Deleted {path}.'

    async def move_file(
        self, source: str, destination: str, *, expected_hash: str | None = None, workspace: WorkspaceBackend
    ) -> str:
        """Move or rename a file in `workspace` directly, outside an agent run."""
        return await self._move_file(
            await self._scope(workspace), None, source, destination, expected_hash=expected_hash
        )

    async def _move_file_tool(
        self, ctx: RunContext[AgentDepsT], source: str, destination: str, *, expected_hash: str | None = None
    ) -> str:
        """Move or rename a file, replacing a file at the destination, with conflict detection.

        Args:
            ctx: The current agent run context.
            source: Path of the file to move, relative to the working directory.
            destination: Its new path, relative to the working directory. A file
                already there is replaced unconditionally.
            expected_hash: If provided, the move is rejected when the source's
                current hash doesn't match (optimistic concurrency). It guards
                only the source, not a file the move replaces.
        """
        return await self._move_file(
            await self._scope(ctx.workspace),
            event_ctx(ctx, 'FileSystem', asks=True),
            source,
            destination,
            expected_hash=expected_hash,
        )

    async def _move_file_tool_unhashed(self, ctx: RunContext[AgentDepsT], source: str, destination: str) -> str:
        """Move or rename a file, replacing a file at the destination.

        Args:
            ctx: The current agent run context.
            source: Path of the file to move, relative to the working directory.
            destination: Its new path, relative to the working directory. A file
                already there is replaced unconditionally.
        """
        return await self._move_file(
            await self._scope(ctx.workspace), event_ctx(ctx, 'FileSystem', asks=True), source, destination
        )

    @_recoverable
    async def _move_file(
        self,
        scope: _Scope,
        ctx: RunContext[AgentDepsT] | None,
        source: str,
        destination: str,
        *,
        expected_hash: str | None = None,
    ) -> str:
        if (
            refusal := await self._transfer(scope, ctx, 'move', source, destination, expected_hash=expected_hash)
        ) is not None:
            return refusal
        return f'Moved {source} to {destination}.'

    async def copy_file(self, source: str, destination: str, *, workspace: WorkspaceBackend) -> str:
        """Copy a file in `workspace` directly, outside an agent run."""
        return await self._copy_file(await self._scope(workspace), None, source, destination)

    async def _copy_file_tool(self, ctx: RunContext[AgentDepsT], source: str, destination: str) -> str:
        """Copy a file, replacing a file at the destination.

        Args:
            ctx: The current agent run context.
            source: Path of the file to copy, relative to the working directory.
            destination: The copy's path, relative to the working directory. A file
                already there is replaced unconditionally.
        """
        return await self._copy_file(
            await self._scope(ctx.workspace), event_ctx(ctx, 'FileSystem', asks=True), source, destination
        )

    @_recoverable
    async def _copy_file(self, scope: _Scope, ctx: RunContext[AgentDepsT] | None, source: str, destination: str) -> str:
        if (refusal := await self._transfer(scope, ctx, 'copy', source, destination)) is not None:
            return refusal
        return f'Copied {source} to {destination}.'

    async def _transfer(
        self,
        scope: _Scope,
        ctx: RunContext[AgentDepsT] | None,
        operation: Literal['move', 'copy'],
        source: str,
        destination: str,
        *,
        expected_hash: str | None = None,
    ) -> str | None:
        """Check, announce and apply a move or copy; return a listener's refusal, or `None` once it is done."""
        moving = operation == 'move'
        tool = f'{operation}_file'
        content_hash: str | None = None
        # A move changes its source as much as a delete does, so it is checked as a write; a copy only reads it.
        source_resolved, source_real = await self._safe_resolve_real(scope, source, write=moving)
        resolved, real = await self._safe_resolve_real(scope, destination, write=True)
        async with self._changing(scope, source_real, real):
            source_entry = await self._require_file(scope, source_resolved, source, tool=tool)
            await self._refuse_symlink(scope, source_resolved, source, tool=tool)
            if expected_hash is not None:
                await self._check_guard(scope, source_resolved, source, expected_hash)
            if (
                refusal := await self._check_destination(
                    scope, ctx, (source_resolved, source_real), real, resolved, destination, moving=moving
                )
            ) is not None:
                return refusal
            if ctx is not None:
                # The parents' announcements may have waited on a listener: check both paths again before the
                # source is read for the diff, so a source retargeted meanwhile is never shown to one.
                await self._recheck_source(
                    scope, source, (source_resolved, source_real), moving=moving, guards=(expected_hash,)
                )
                await self._recheck_path(scope, destination, (resolved, real))
                refusal, content_hash = await self._request_transfer(
                    scope,
                    ctx,
                    operation,
                    source,
                    destination,
                    source_entry,
                    (source_resolved, source_real),
                    (resolved, real),
                    expected_hash=expected_hash,
                )
                if refusal is not None:
                    return refusal
            if moving:
                await scope.workspace.move(source_resolved, resolved)
            else:
                await scope.workspace.copy(source_resolved, resolved)
        if ctx is not None:
            event_type = FileMovedEvent if moving else FileCopiedEvent
            await ctx.emit(
                event_type(
                    **self._event_location(scope, resolved),
                    source=self._event_location(scope, source_resolved)['path'],
                    content_hash=content_hash,
                )
            )
        return None

    async def _request_transfer(
        self,
        scope: _Scope,
        ctx: RunContext[AgentDepsT],
        operation: Literal['move', 'copy'],
        source: str,
        destination: str,
        source_entry: FileEntry,
        source_resolution: tuple[str, str],
        resolution: tuple[str, str],
        *,
        expected_hash: str | None,
    ) -> tuple[str | None, str | None]:
        """Announce a move or copy, then recheck it once approved.

        Returns a listener's refusal, or `None`, and the hash of the source when it was read for the announcement.
        """
        source_resolved, resolved = source_resolution[0], resolution[0]
        change, source_guard, destination_guard = await self._transfer_change(
            scope, operation, source_entry, source_resolved, resolved
        )
        if (refusal := await self._request(scope, ctx, change, path=destination, resolved=resolved)) is not None:
            return refusal, None
        # A listener may take a while: the source must still be the file that was checked and announced, and the
        # destination must still hold what the diff was made from.
        await self._recheck_source(
            scope, source, source_resolution, moving=operation == 'move', guards=(expected_hash, source_guard)
        )
        # The real destination too: a parent symlink retargeted meanwhile would lead the write to another file.
        await self._recheck_path(scope, destination, resolution)
        if destination_guard is not None:
            await self._check_guard(scope, resolved, destination, destination_guard)
        # The workspace's move or copy creates a missing parent unannounced, even without `create_parents`, so one
        # removed meanwhile is checked again, as before the announcement.
        return await self._check_parent(scope, ctx, resolved, destination), source_guard

    async def _recheck_path(self, scope: _Scope, path: str, resolution: tuple[str, str]) -> None:
        """Refuse a change to `path` once it no longer resolves, through its symlinks, as it was checked."""
        if await self._safe_resolve_real(scope, path, write=True) != resolution:
            raise ModelRetry(f'Path {path!r} was replaced while the change was announced. Retry.')

    async def _recheck_source(
        self,
        scope: _Scope,
        source: str,
        source_resolution: tuple[str, str],
        *,
        moving: bool,
        guards: tuple[str | None, ...],
    ) -> None:
        """Refuse a move or copy whose source is no longer the file that was checked, after a listener was asked."""
        tool = 'move_file' if moving else 'copy_file'
        source_resolved = source_resolution[0]
        if await self._safe_resolve_real(scope, source, write=moving) != source_resolution:
            raise ModelRetry(f'Path {source!r} was replaced while the change was announced. Retry.')
        await self._require_file(scope, source_resolved, source, tool=tool)
        await self._refuse_symlink(scope, source_resolved, source, tool=tool)
        for guard in guards:
            if guard is not None:
                await self._check_guard(scope, source_resolved, source, guard)

    async def _transfer_change(
        self,
        scope: _Scope,
        operation: Literal['move', 'copy'],
        source_entry: FileEntry,
        source_resolved: str,
        resolved: str,
    ) -> tuple[Change, str | None, str | None]:
        """A move or copy announced as the write it makes, and the source's and destination's hashes that guard it.

        The diff runs from what the destination holds to the source. A source that is binary or past the diff
        bound, or that a move can't read, is announced as headers alone, like a large write, and only a source
        that was read is guarded. The destination is guarded as `write_file` guards its file: a missing one as
        absent, and an unreadable one not at all.
        """
        exists = await self._stat(scope, resolved) is not None
        current, destination_guard = await self._announced_state(
            scope, resolved, resolved, exists=exists, expected_hash=None
        )
        old: str | None = None
        new = ''
        source_guard: str | None = None
        if (raw := await self._diffed_source(scope, operation, source_entry, source_resolved)) is not None:
            source_guard = bytes_hash(raw)
            if not is_binary(raw):
                new = raw.decode('utf-8', errors='replace')
                old = current
        change = Change.propose(
            **self._event_location(scope, resolved),
            operation=operation,
            old=old,
            new=new,
            source=self._event_location(scope, source_resolved)['path'],
        )
        return change, source_guard, destination_guard

    async def _diffed_source(
        self, scope: _Scope, operation: Literal['move', 'copy'], source_entry: FileEntry, source_resolved: str
    ) -> bytes | None:
        """The source's content for the diff, or `None` past the diff bound or, for a move, when it can't be read."""
        if source_entry.size is None or source_entry.size > _DIFF_SOURCE_BYTES:
            return None
        try:
            return await scope.workspace.read_bytes(source_resolved)
        except PermissionError as error:
            # The workspace can move a file it can't read, and the diff is only for listeners; a copy reads it.
            if operation == 'copy' or isinstance(error, WorkspaceReadOnlyError):
                raise
            return None

    async def _refuse_symlink(self, scope: _Scope, resolved: str, path: str, *, tool: str) -> None:
        """Refuse a `move_file` or `copy_file` source that is itself a symlink.

        The workspace moves or copies the link, not its target, and a relative link can lead somewhere else from
        its new place, outside the root included, so the checks made on its target would not hold there.
        """
        paths = scope.paths
        parent = await scope.workspace.realpath(paths.dirname(resolved))
        # Compared case-folded where the platform folds case: Windows resolves the name to its case on disk, which
        # a model may not have used.
        unlinked = paths.normcase(paths.join(parent, paths.basename(resolved)))
        if unlinked != paths.normcase(await scope.workspace.realpath(resolved)):
            raise ModelRetry(f'Path {path!r} is a symlink; {tool} only works on regular files.')

    async def file_info(self, path: str, *, workspace: WorkspaceBackend) -> str:
        """Get metadata about a file or directory in `workspace` directly, outside an agent run."""
        return await self._file_info(await self._scope(workspace), path)

    async def _file_info_tool(self, ctx: RunContext[AgentDepsT], path: str) -> str:
        """Get metadata about a file or directory.

        Args:
            ctx: The current agent run context.
            path: File or directory path relative to the working directory.

        Returns:
            The path, its type and size, whether a file is binary, a text file's line count and
            content hash, and a symlink's target, where the workspace provides them.
        """
        return await self._file_info(await self._scope(ctx.workspace), path)

    @_recoverable
    async def _file_info(self, scope: _Scope, path: str) -> str:
        try:
            resolved = await self._safe_resolve(scope, path)
            entry = await self._stat(scope, resolved)
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
            return f'Path not found: {path}'
        if entry is None:
            return f'Path not found: {path}'

        kind = 'directory' if entry.is_dir else 'file'
        parts = [f'path: {path}', f'type: {kind}']
        if entry.size is not None:
            parts.append(f'size: {entry.size} bytes')

        if not entry.is_dir and entry.size is not None and entry.size > _MAX_READ_FILE_BYTES:
            parts.append(f'contents: not read (over {_MAX_READ_FILE_BYTES} bytes)')
        elif not entry.is_dir:
            try:
                raw = await self._read_target(scope, resolved)
            except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
                return f'Path not found: {path}'
            is_bin = is_binary(raw)
            parts.append(f'binary: {is_bin}')
            if not is_bin:
                parts.append(f'lines: {count_lines(raw)}')
                parts.append(f'hash: {bytes_hash(raw)}')

        if (target := await self._symlink_target(scope, resolved)) is not None:
            parts.append(f'symlink_target: {_model_safe_filename(target, scope.bounds.root, paths=scope.paths)}')

        return '\n'.join(parts)

    async def _symlink_target(self, scope: _Scope, resolved: str) -> str | None:
        """What `resolved` points to when it is a symlink, or `None`.

        The workspace filesystem API follows symlinks and has no way to report
        one, so this asks `readlink` inside the workspace; a workspace that
        cannot run commands, or has no `readlink` (Windows), reports no symlink.
        """
        if not supports_commands(scope.workspace) or scope.workspace.platform == 'windows':
            return None
        result = await scope.workspace.run(['readlink', resolved], timeout=_READLINK_TIMEOUT)
        if result.exit_code != 0:
            return None
        return result.stdout.removesuffix('\n')


def creates_parents(file_system: FileSystemToolset[AgentDepsT]) -> bool:
    """Whether `file_system` creates the missing parents of a file it writes, for `Permissions`.

    See `parents_to_create` for why this stays a private function rather than a toolset property.
    """
    return file_system._create_parents  # pyright: ignore[reportPrivateUsage]


async def parents_to_create(
    file_system: FileSystemToolset[AgentDepsT], workspace: WorkspaceBackend, path: str
) -> list[str]:
    """The missing parents a write to `path` through `file_system` would create, relative to its root, outermost first.

    For `Permissions`, which asks about them with the write; see `FileSystemToolset._parents_to_create`.
    """
    # The method stays private because `FileSystemToolset` is public API and only `Permissions` needs this answer;
    # this function in the private `_toolset` module is its one way in, without widening the toolset's API.
    return await file_system._parents_to_create(workspace, path)  # pyright: ignore[reportPrivateUsage]
