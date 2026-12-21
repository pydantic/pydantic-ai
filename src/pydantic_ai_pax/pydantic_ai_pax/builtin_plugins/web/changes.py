"""The Changes panel: what a session changed, as a file list with a unified diff per file.

`Last turn` and `This session` come from the session's own `write_file` and `edit_file` calls, so
they work outside Git too: each file's diff runs from its content before the first call in scope to
its content on disk now, so a file edited three times shows one diff. That earlier content is
replayed from the calls (see `_before`), with the file's last commit as the starting point the
calls cannot give. In Git, they also list, without a diff, the files changed otherwise since the
scope began, such as by a shell command (see `_other_changes`). `Uncommitted` and `Branch vs base`
run Git in the session's workspace; `Uncommitted` lists untracked files as added, as `git status`
does. The payloads are mirrored by `web-ui/src/protocol.ts`.
"""

import difflib
import ntpath
import posixpath
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePath, PureWindowsPath
from typing import Literal

from anyio import to_thread

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai_harness.file_system import EditFileCallPart, ReplacementArgs, WriteFileCallPart
from pydantic_ai_pax.builtin_plugins.web.protocol import Diff
from pydantic_ai_pax.runtime.git_command import GitError
from pydantic_ai_pax.runtime.git_diff import (
    GIT_TIMEOUT as GIT_TIMEOUT,
    MAX_DIFF_CHARS as MAX_DIFF_CHARS,
    MAX_FILES as MAX_FILES,
    FileStatus,
    GitDiffFile,
    base_branch,
    clip_diff_chars,
    diff_against,
    git,
    run_git,
    temp_index,
)
from pydantic_ai_pax.runtime.imported_history import is_typed_prompt
from pydantic_ai_pax.runtime.saved_metadata import saved_metadata
from pydantic_ai_pax.runtime.session import FORMER_STEERING, STEERING

ChangeScope = Literal['turn', 'session', 'uncommitted', 'branch']

MAX_FILE_BYTES = 2_000_000
"""Files larger than this are listed without a diff."""


@dataclass(kw_only=True)
class FileChange:
    """One changed file: its status, its added and removed line counts, and its unified diff."""

    path: str
    status: FileStatus
    added: int = 0
    removed: int = 0
    diff: Diff
    note: str | None = None
    """Why the diff is empty, such as a binary file."""


@dataclass(kw_only=True)
class Changes:
    """What a session changed in one scope."""

    scope: ChangeScope
    files: list[FileChange] = field(default_factory=list[FileChange])
    base: str | None = None
    """The branch `Branch vs base` compares with."""
    note: str | None = None
    """Why the scope cannot be shown, such as a workspace outside Git."""
    omitted: int = 0
    """Changed files left out past `MAX_FILES`."""


async def session_changes(
    messages: Sequence[ModelMessage], workspace: Path, *, scope: ChangeScope, diffs: bool = True
) -> Changes:
    """The changes in `scope` of the session whose history is `messages`, working in `workspace`.

    Without `diffs`, each file comes with an empty diff, as for a count of the files: no diff is built, so the
    session scopes leave the line counts at 0, while Git's scopes keep Git's counts.
    """
    if scope == 'uncommitted' or scope == 'branch':
        return await _git_changes(workspace, scope=scope, diffs=diffs)
    calls, starts = _file_calls(messages)
    committed = await _committed(workspace, list(dict.fromkeys(_shown_path(call.path, workspace) for call in calls)))
    last_turn = len(starts) if scope == 'turn' else None
    files = await to_thread.run_sync(lambda: _tool_changes(calls, workspace, committed, turn=last_turn, diffs=diffs))
    if starts:
        called = {_shown_path(call.path, workspace) for call in calls if last_turn is None or call.turn == last_turn}
        files += await _other_changes(workspace, starts[-1 if last_turn else 0], called)
    return _listed(Changes(scope='session' if last_turn is None else 'turn'), files)


# The session's own file tools.


@dataclass(kw_only=True)
class _FileCall:
    """A `write_file` or `edit_file` call that succeeded, in the turn that made it."""

    turn: int
    path: str
    content: str | None = None
    """What a `write_file` wrote; `None` for an edit."""
    replacements: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    """An edit's `(old_text, new_text)` pairs, in order."""


def _file_calls(messages: Sequence[ModelMessage]) -> tuple[list[_FileCall], list[datetime]]:
    """Each successful `write_file` and `edit_file` call in `messages`, in order, and when each turn started.

    A turn starts at each prompt the user typed, numbered from 1; steering a running turn starts none.
    """
    starts: list[datetime] = []
    pending: dict[str, _FileCall] = {}
    found: list[_FileCall] = []
    for message in messages:
        if isinstance(message, ModelRequest):
            prompt = next((part for part in message.parts if is_typed_prompt(part)), None)
            if prompt is not None and not saved_metadata(message.metadata, STEERING, FORMER_STEERING):
                starts.append(prompt.timestamp)
            found += _returned_calls(message, pending)
            continue
        pending.update(_requested_calls(message, len(starts)))
    return found, starts


def _returned_calls(request: ModelRequest, pending: dict[str, _FileCall]) -> list[_FileCall]:
    """The calls in `pending` that `request` returns a success for, in order, each taken out of `pending`."""
    found: list[_FileCall] = []
    for part in request.parts:
        if isinstance(part, ToolReturnPart) and part.outcome == 'success' and part.tool_call_id in pending:
            found.append(pending.pop(part.tool_call_id))
    return found


def _requested_calls(response: ModelResponse, turn: int) -> dict[str, _FileCall]:
    """The file system's writes and edits that `response` calls in `turn`, by tool call ID."""
    return {
        part.tool_call_id: call
        for part in response.parts
        if isinstance(part, ToolCallPart) and (call := _file_call(part, turn)) is not None
    }


def _file_call(part: ToolCallPart, turn: int) -> _FileCall | None:
    """The file system's write or edit that `part` makes, by its tool kind; `None` for any other call."""
    if isinstance(part, WriteFileCallPart) and (written := part.typed_args) is not None:
        return _FileCall(turn=turn, path=written['path'], content=written['content'])
    if not isinstance(part, EditFileCallPart) or (edited := part.typed_args) is None:
        return None
    pairs = edited.get('replacements')
    if not pairs:
        old, new = edited.get('old_text'), edited.get('new_text')
        if old is None or new is None:
            # `edit_file` refuses such a call, so none succeeds.
            return None
        pairs = [ReplacementArgs(old_text=old, new_text=new)]
    return _FileCall(
        turn=turn, path=edited['path'], replacements=[(pair['old_text'], pair['new_text']) for pair in pairs]
    )


class _Unknown:
    """A file's content the calls cannot tell."""


_UNKNOWN = _Unknown()
_Content = str | None | _Unknown
"""A file's text, `None` for a file that does not exist, or `_UNKNOWN`."""


def _tool_changes(
    calls: list[_FileCall], workspace: Path, committed: dict[str, str], *, turn: int | None, diffs: bool
) -> list[FileChange]:
    """The files `calls` changed, all of them, or only those of `turn`; `committed` has their last commit's content."""
    by_path: dict[str, list[_FileCall]] = {}
    for call in calls:
        by_path.setdefault(_shown_path(call.path, workspace), []).append(call)
    files: list[FileChange] = []
    for path, ops in by_path.items():
        first = next((index for index, op in enumerate(ops) if turn is None or op.turn == turn), None)
        if first is None:
            continue
        change = _tool_change(workspace, path, ops, first=first, base=committed.get(path), diffs=diffs)
        if change is not None:
            files.append(change)
    return files


def _tool_change(
    workspace: Path, path: str, ops: list[_FileCall], *, first: int, base: str | None, diffs: bool
) -> FileChange | None:
    """The change `ops` made to `path` from `ops[first]` on; `base` is its last commit's content."""
    try:
        now = _read(workspace / path)
    except _Undiffable as exc:
        created = first == 0 and ops[0].content is not None and (base is None or base in _states(base, ops))
        return _undiffed(path, 'A' if created else 'M', str(exc))
    before = _before(ops, first, now, base)
    if isinstance(before, _Unknown):
        note = 'Its content before these changes is not known, so it has no diff.'
        return _undiffed(path, 'D' if now is None else 'M', note)
    return _file_change(path, before, now, diffs=diffs)


async def _other_changes(workspace: Path, since: datetime, called: set[str]) -> list[FileChange]:
    """The files Git sees changed in `workspace`, other than those `called`, that were modified since `since`.

    Their earlier content is not known, so they have no diff; a file deleted this way is not seen.
    """
    try:
        untracked = await git(workspace, 'ls-files', '-z', '--others', '--exclude-standard', timeout=GIT_TIMEOUT)
    except (GitError, OSError):
        return []
    try:
        async with temp_index(workspace, clear_flags=True, timeout=GIT_TIMEOUT) as index:
            listing = await git(
                workspace,
                'diff',
                '--name-status',
                '-z',
                '--no-renames',
                '--relative',
                'HEAD',
                index=index,
                timeout=GIT_TIMEOUT,
            )
    except GitError:
        # No commits yet.
        listing = ''
    fields = listing.split('\0')
    statuses: dict[str, FileStatus] = {
        path: 'A' if letter == 'A' else 'M' for letter, path in zip(fields[::2], fields[1::2])
    }
    statuses.update(dict.fromkeys(filter(None, untracked.split('\0')), 'A'))
    cutoff = since.timestamp()

    def modified(path: str) -> bool:
        try:
            return (workspace / path).stat().st_mtime >= cutoff
        except OSError:
            return False

    note = 'Changed outside the file tools, as by a shell command, so it has no diff here; see Uncommitted.'
    paths = await to_thread.run_sync(lambda: [path for path in statuses if path not in called and modified(path)])
    return [_undiffed(path, statuses[path], note) for path in paths]


def _listed(changes: Changes, files: list[FileChange]) -> Changes:
    """`changes` with `files` by path, up to `MAX_FILES` of them."""
    changes.files = sorted(files, key=lambda change: change.path)[:MAX_FILES]
    changes.omitted = len(files) - len(changes.files)
    return changes


def _undiffed(path: str, status: FileStatus, note: str) -> FileChange:
    return FileChange(path=path, status=status, diff=Diff(path=path, diff=''), note=note)


def _shown_path(path: str, workspace: PurePath) -> str:
    """`path`, in the workspace's own syntax, as the workspace-relative POSIX path it names, or else as absolute."""
    syntax = ntpath if isinstance(workspace, PureWindowsPath) else posixpath
    full = type(workspace)(syntax.normpath(syntax.join(workspace, path)))
    return (full.relative_to(workspace) if full.is_relative_to(workspace) else full).as_posix()


class _Undiffable(Exception):
    """A file that is listed without a diff, for the reason the message gives."""


def _read(path: Path) -> str | None:
    """The file's text now, or `None` when it is gone."""
    try:
        with path.open('rb') as file:
            data = file.read(MAX_FILE_BYTES + 1)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _Undiffable(exc.strerror or str(exc)) from exc
    if len(data) > MAX_FILE_BYTES:
        raise _Undiffable('Too large to diff.')
    if b'\0' in data:
        raise _Undiffable('Binary file.')
    return data.decode('utf-8', errors='replace')


def _before(ops: list[_FileCall], first: int, now: str | None, base: str | None) -> _Content:
    """The file's content before `ops[first]`, replayed from the calls around it.

    Forward from the last whole write before it, else back from the disk through the edits since.
    When neither tells, forward from `base`, the file's content in the last commit, if that leads to
    what is on disk now. A file the session first wrote whole counts as created when it has no
    commit, or when its commit holds content the session made, as when the session committed it.
    """
    written = next((index for index in range(first - 1, -1, -1) if ops[index].content is not None), None)
    if written is not None:
        return _replay(ops[written].content, ops[written + 1 : first])
    if all(op.content is None for op in ops[first:]):
        undone = _undone(now, ops[first:])
        if not isinstance(undone, _Unknown):
            return undone
    if ops[0].content is not None and (base is None or base in _states(base, ops)):
        return None
    if base is None or _replay(base, ops) != now:
        return _UNKNOWN
    return _replay(base, ops[:first])


def _undone(text: _Content, ops: list[_FileCall]) -> _Content:
    """`text` with the edits of `ops` undone, the last first."""
    for op in reversed(ops):
        text = _apply(text, [(new, old) for old, new in reversed(op.replacements)])
    return text


def _replay(text: _Content, ops: list[_FileCall]) -> _Content:
    """`text` after `ops`, in order."""
    return _states(text, ops)[-1]


def _states(text: _Content, ops: list[_FileCall]) -> list[_Content]:
    """`text`, then the content after each of `ops`, in order."""
    states = [text]
    for op in ops:
        states.append(op.content if op.content is not None else _apply(states[-1], op.replacements))
    return states[1:] if ops else states


async def _committed(workspace: Path, paths: list[str]) -> dict[str, str]:
    """The content in the last commit of each of `paths` the workspace's Git repository tracks, in one Git call."""
    # Git reads one name a line, so a name with a line break in it is never asked for.
    relative = [path for path in paths if not posixpath.isabs(path) and '\n' not in path and '\r' not in path]
    if not relative:
        return {}
    try:
        # Outside a repository `cat-file` would quit before reading its input, breaking the pipe.
        await run_git(workspace, 'rev-parse', '--verify', '--quiet', 'HEAD', timeout=GIT_TIMEOUT)
        output = await run_git(
            workspace,
            'cat-file',
            '--batch',
            input=''.join(f'HEAD:./{path}\n' for path in relative).encode(),
            timeout=GIT_TIMEOUT,
        )
    except (GitError, OSError):
        return {}
    found: dict[str, str] = {}
    at = 0
    for path in relative:
        end = output.index(b'\n', at)
        header, at = output[at:end], end + 1
        if header.endswith((b' missing', b' ambiguous')):
            continue
        kind, size = header.rsplit(b' ', 2)[1:]
        if kind == b'blob' and int(size) <= MAX_FILE_BYTES:
            found[path] = output[at : at + int(size)].decode('utf-8', errors='replace')
        at += int(size) + 1
    return found


def _apply(text: _Content, replacements: list[tuple[str, str]]) -> _Content:
    """`text` with each `(old, new)` replaced in order, as `edit_file` does; `_UNKNOWN` unless each matches once."""
    for old, new in replacements:
        if not isinstance(text, str) or not old or text.count(old) != 1:
            return _UNKNOWN
        text = text.replace(old, new, 1)
    return text


def _file_change(path: str, old: str | None, new: str | None, *, diffs: bool = True) -> FileChange | None:
    """The change from `old` to `new`, each `None` for a file that does not exist; `None` when they are the same.

    Without `diffs`, only its status: no diff is built, and no lines counted.
    """
    if old == new:
        return None
    status: FileStatus = 'A' if old is None else 'D' if new is None else 'M'
    if not diffs:
        return FileChange(path=path, status=status, diff=Diff(path=path, diff=''))
    lines = difflib.unified_diff(
        _lines(old or ''),
        _lines(new or ''),
        fromfile='/dev/null' if old is None else f'a/{path}',
        tofile='/dev/null' if new is None else f'b/{path}',
        lineterm='',
    )
    diff = '\n'.join(line[:-1] + _NO_NEWLINE if line.endswith('\n') else line for line in lines)
    added, removed = _counts(diff)
    return FileChange(path=path, status=status, added=added, removed=removed, diff=_cut(path, diff))


_NO_NEWLINE = '\n\\ No newline at end of file'
"""The marker `git diff` prints after a final line that lacks a newline."""


def _lines(text: str) -> list[str]:
    """`text`'s lines, with a line break kept on the last one when the text does not end in one.

    No other line can hold a line break, so a change to the final newline alone still differs.
    """
    lines = text.splitlines()
    if lines and not text.endswith(('\n', '\r')):
        lines[-1] += '\n'
    return lines


def _counts(diff: str) -> tuple[int, int]:
    """A unified diff's added and removed lines; its `---`/`+++` headers come before the first hunk."""
    added = removed = 0
    in_hunk = False
    for line in diff.splitlines():
        if line.startswith('@@'):
            in_hunk = True
        elif in_hunk and line.startswith('+'):
            added += 1
        elif in_hunk and line.startswith('-'):
            removed += 1
    return added, removed


def _cut(path: str, diff: str) -> Diff:
    """`diff` as the page receives it: cut on a line boundary past `MAX_DIFF_CHARS`."""
    clipped, truncated = clip_diff_chars(diff, max_chars=MAX_DIFF_CHARS)
    return Diff(path=path, diff=clipped, truncated=truncated)


# Git.


async def _git_changes(workspace: Path, *, scope: Literal['uncommitted', 'branch'], diffs: bool) -> Changes:
    try:
        await git(workspace, 'rev-parse', '--show-toplevel', timeout=GIT_TIMEOUT)
    except OSError:
        return Changes(scope=scope, note='Git is not installed.')
    except GitError as exc:
        if 'not a git repository' in str(exc):
            return Changes(scope=scope, note='This workspace is not in a Git repository.')
        return Changes(scope=scope, note=f'Git could not compare: {exc}')
    try:
        await git(workspace, 'rev-parse', '--verify', '--quiet', 'HEAD', timeout=GIT_TIMEOUT)
    except GitError:
        return Changes(scope=scope, note='This repository has no commits yet.')
    base: str | None = None
    try:
        if scope == 'branch':
            resolved = await base_branch(workspace, timeout=GIT_TIMEOUT)
            if resolved is None:
                return Changes(scope=scope, note='No base branch found: neither origin/HEAD nor main or master.')
            base, base_commit = resolved
            against = (await git(workspace, 'merge-base', 'HEAD', base_commit, timeout=GIT_TIMEOUT)).strip()
            async with temp_index(workspace, clear_flags=True, timeout=GIT_TIMEOUT) as index:
                result = await diff_against(
                    workspace, against, index=index, diffs=diffs, max_files=MAX_FILES, timeout=GIT_TIMEOUT
                )
        else:
            async with temp_index(workspace, intent_to_add=True, clear_flags=True, timeout=GIT_TIMEOUT) as index:
                result = await diff_against(
                    workspace, 'HEAD', index=index, diffs=diffs, max_files=MAX_FILES, timeout=GIT_TIMEOUT
                )
    except GitError as exc:
        return Changes(scope=scope, base=base, note=f'Git could not compare: {exc}')
    return Changes(
        scope=scope, base=base, files=[_git_file_change(entry) for entry in result.files], omitted=result.omitted
    )


def _git_file_change(entry: GitDiffFile) -> FileChange:
    if entry.binary:
        return FileChange(
            path=entry.path, status=entry.status, diff=Diff(path=entry.path, diff=''), note='Binary file.'
        )
    clipped, char_truncated = clip_diff_chars(entry.diff, max_chars=MAX_DIFF_CHARS)
    note = 'Diff output exceeded size limit.' if entry.truncated and not clipped else None
    return FileChange(
        path=entry.path,
        status=entry.status,
        added=entry.added,
        removed=entry.removed,
        diff=Diff(path=entry.path, diff=clipped, truncated=entry.truncated or char_truncated),
        note=note,
    )
