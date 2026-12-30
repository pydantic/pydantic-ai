"""Shared Git diff, base-branch resolution, and temporary-index helpers.

Used by the web UI Changes panel (`builtin_plugins/web/changes.py`), the TUI
`/diffs` review browser (`runtime/diff_review.py`), and the approval card's
proposed diff (`runtime/permissions.py`). Also builds unified diff rows from
two texts (`unified_rows`).
"""

from __future__ import annotations

import difflib
import os
import re
import shutil
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from subprocess import DEVNULL
from typing import Literal

from anyio import create_task_group, fail_after, open_process, run_process, to_thread
from anyio.abc import ByteReceiveStream

from pydantic_ai_pax.runtime.git_command import GitError, git_command, git_environment, without_api_keys
from pydantic_ai_pax.runtime.processes import git_executable
from pydantic_ai_pax.runtime.temporary_directory import temporary_directory

FileStatus = Literal['A', 'M', 'D']

GIT_TIMEOUT = 30.0
"""Seconds one Git command may take before timing out."""
MAX_DIFF_CHARS = 100_000
"""Raw diff characters kept per file before clipping on a line boundary."""
MAX_FILES = 300
"""Files listed in one scope before remaining entries are counted as omitted."""
MAX_PATCH_BYTES = 8 * 1024 * 1024
"""Maximum patch stdout bytes buffered per `diff_against` call before terminating Git early."""
BASES: tuple[tuple[str, str], ...] = (
    ('main', 'refs/heads/main'),
    ('master', 'refs/heads/master'),
    ('origin/main', 'refs/remotes/origin/main'),
    ('origin/master', 'refs/remotes/origin/master'),
)
"""`(label, full_ref)` branches tried, in order, as the base when `origin/HEAD` names none."""
DIFF_OPTIONS = (
    '--no-color',
    '--no-ext-diff',
    '--no-textconv',
    '--no-renames',
    '--src-prefix=a/',
    '--dst-prefix=b/',
)
"""Git diff flags pinning plain unified output, disabling external/textconv helpers, and fixing `a/`/`b/` prefixes."""

_MAX_STDERR_BYTES = 65_536
_PATHSPEC_BATCH_CHARS = 8_000
_GIT_ESCAPE_RE = re.compile(rb'\\([0-7]{3}|.)')
_GIT_ESCAPES: dict[bytes, bytes] = {
    b'a': b'\a',
    b'b': b'\b',
    b't': b'\t',
    b'n': b'\n',
    b'v': b'\v',
    b'f': b'\f',
    b'r': b'\r',
    b'"': b'"',
    b'\\': b'\\',
}


@dataclass(frozen=True, kw_only=True)
class GitDiffFile:
    """One changed file from Git: status, line counts, binary flag, and raw unified diff."""

    path: str
    status: FileStatus
    added: int = 0
    removed: int = 0
    binary: bool = False
    old_mode: str = ''
    new_mode: str = ''
    diff: str = ''
    truncated: bool = False
    undecodable: bool = False
    """Whether `diff` shows bytes that are not UTF-8 as U+FFFD, so it may not tell them from a literal one."""


@dataclass(frozen=True, kw_only=True)
class DiffResult:
    """Result of `diff_against`: displayed files (capped), omitted count, and the full changed path set."""

    files: tuple[GitDiffFile, ...]
    omitted: int = 0
    all_paths: frozenset[str] = frozenset()


async def _git_command(args: Sequence[str]) -> list[str]:
    return git_command(
        await to_thread.run_sync(git_executable), '--no-optional-locks', '-c', 'core.quotepath=off', *args
    )


def _git_environment(index: Path | None = None, *, isolated: bool = False) -> dict[str, str]:
    # Force English messages so callers can recognize "not a git repository" reliably.
    if isolated:
        env = {**git_environment(), 'LC_ALL': 'C', 'GIT_NO_REPLACE_OBJECTS': '1'}
    else:
        env = {**without_api_keys(os.environ), 'LC_ALL': 'C'}
    if index is not None:
        env['GIT_INDEX_FILE'] = str(index)
    return env


async def run_git(
    workspace: Path,
    *args: str,
    input: bytes | None = None,
    index: Path | None = None,
    timeout: float | None = None,
    isolated: bool = False,
) -> bytes:
    """Return stdout from `git *args` in `workspace`, raising `GitError` on failure or timeout.

    `OSError` (such as a missing `git` binary) propagates so callers can report it directly.
    With `index`, Git uses that index file instead of the repository's own. API-key env vars are
    always filtered; with `isolated`, prompts are disabled and stdin is closed.
    """
    cmd_timeout = GIT_TIMEOUT if timeout is None else timeout
    command = await _git_command(args)
    stdin = DEVNULL if isolated and input is None else None
    try:
        with fail_after(cmd_timeout):
            result = await run_process(
                command,
                input=input,
                stdin=stdin,
                cwd=workspace,
                env=_git_environment(index, isolated=isolated),
                check=False,
            )
    except TimeoutError:
        raise GitError(f'git {args[0]} took longer than {cmd_timeout:g} seconds') from None
    if result.returncode != 0:
        raise GitError(result.stderr.decode(errors='replace').strip() or f'git {args[0]} failed')
    return result.stdout


async def _read_into(
    stream: ByteReceiveStream,
    limit: int,
    on_overflow: Callable[[], None] | None,
    out: list[tuple[bytes, bool]],
) -> None:
    chunks: list[bytes] = []
    total = 0
    truncated = False
    async for chunk in stream:
        if truncated:
            continue
        if total + len(chunk) > limit:
            chunks.append(chunk[: limit - total])
            truncated = True
            if on_overflow is not None:
                on_overflow()
                break
        else:
            chunks.append(chunk)
            total += len(chunk)
    out.append((b''.join(chunks), truncated))


async def run_git_bounded(
    workspace: Path,
    *args: str,
    max_bytes: int,
    index: Path | None = None,
    timeout: float | None = None,
    isolated: bool = False,
) -> tuple[bytes, bool]:
    """Stream stdout from `git *args`, stopping and terminating Git once `max_bytes` have been read.

    Stderr is drained to EOF without killing the subprocess, buffering up to `_MAX_STDERR_BYTES`.
    Returns `(stdout, truncated)`. When `truncated` is true, the subprocess was terminated early.
    """
    cmd_timeout = GIT_TIMEOUT if timeout is None else timeout
    command = await _git_command(args)
    stdout_result: list[tuple[bytes, bool]] = []
    stderr_result: list[tuple[bytes, bool]] = []
    try:
        with fail_after(cmd_timeout):
            async with await open_process(
                command,
                stdin=DEVNULL if isolated else None,
                cwd=workspace,
                env=_git_environment(index, isolated=isolated),
            ) as process:
                assert process.stdout is not None and process.stderr is not None

                def stop() -> None:
                    with suppress(ProcessLookupError, OSError):
                        process.kill()

                try:
                    async with create_task_group() as tg:
                        tg.start_soon(_read_into, process.stdout, max_bytes, stop, stdout_result)
                        tg.start_soon(_read_into, process.stderr, _MAX_STDERR_BYTES, None, stderr_result)
                    returncode = await process.wait()
                except BaseException:
                    stop()
                    raise
    except TimeoutError:
        raise GitError(f'git {args[0]} took longer than {cmd_timeout:g} seconds') from None
    stdout, truncated = stdout_result[0]
    if truncated:
        return stdout, True
    if returncode != 0:
        stderr = stderr_result[0][0].decode(errors='replace').strip()
        raise GitError(stderr or f'git {args[0]} failed')
    return stdout, False


async def git(
    workspace: Path,
    *args: str,
    input: bytes | None = None,
    index: Path | None = None,
    timeout: float | None = None,
    isolated: bool = False,
) -> str:
    """UTF-8 decoded stdout from `run_git`."""
    raw = await run_git(workspace, *args, input=input, index=index, timeout=timeout, isolated=isolated)
    return raw.decode(errors='replace')


async def try_git(
    workspace: Path,
    *args: str,
    timeout: float | None = None,
    isolated: bool = False,
) -> str | None:
    """Trimmed stdout from `git`, or `None` when Git fails, times out, or is unavailable."""
    try:
        return (await git(workspace, *args, timeout=timeout, isolated=isolated)).strip()
    except (GitError, OSError):
        return None


async def base_branch(
    workspace: Path, *, timeout: float | None = None, isolated: bool = False
) -> tuple[str, str] | None:
    """`(label, commit_oid)` of the base branch: `origin/HEAD`'s target, else the first of `BASES` that exists.

    Resolves only `refs/heads/...` and `refs/remotes/...` so a tag sharing a branch name (such as `main`)
    never becomes the base.
    """
    candidates: list[tuple[str, str]] = []
    if head_ref := await try_git(
        workspace, 'symbolic-ref', '--quiet', 'refs/remotes/origin/HEAD', timeout=timeout, isolated=isolated
    ):
        for prefix in ('refs/remotes/', 'refs/heads/'):
            if head_ref.startswith(prefix):
                candidates.append((head_ref.removeprefix(prefix), head_ref))
                break
    for label, ref in (*candidates, *BASES):
        if commit := await try_git(
            workspace, 'rev-parse', '--verify', '--quiet', f'{ref}^{{commit}}', timeout=timeout, isolated=isolated
        ):
            return label, commit
    return None


def _stat_times(path: Path) -> tuple[int, int]:
    st = path.stat()
    return st.st_atime_ns, st.st_mtime_ns


def _existing_paths(root: Path, paths: Sequence[bytes]) -> list[bytes]:
    """Return paths in `paths` that currently exist on disk (without following symlinks)."""
    present: list[bytes] = []
    for rel in paths:
        try:
            (root / os.fsdecode(rel)).lstat()
        except OSError:  # Missing, under a file or a symlink loop: nothing there to diff.
            continue
        present.append(rel)
    return present


def nul_split(raw: bytes) -> list[bytes]:
    """Split Git's `-z` output into its NUL-terminated fields."""
    return raw.rstrip(b'\0').split(b'\0') if raw else []


async def inspect_index(
    root: Path,
    index: Path,
    *,
    modes: dict[bytes, bytes] | None = None,
    timeout: float | None = None,
    isolated: bool = False,
) -> tuple[dict[bytes, str], list[bytes], list[bytes], list[bytes]]:
    """Read stage-0 blob OIDs plus `assume-unchanged`, `skip-worktree`, and dual-flagged paths from `index`."""
    entries = nul_split(
        await run_git(root, 'ls-files', '-v', '--stage', '-z', index=index, timeout=timeout, isolated=isolated)
    )
    blob_oids: dict[bytes, str] = {}
    assume_only: list[bytes] = []
    skip_only: list[bytes] = []
    both_flagged: list[bytes] = []
    for entry in entries:
        meta, _, path = entry.partition(b'\t')
        parts = meta.split(b' ')
        tag = parts[0]
        if len(parts) >= 4 and parts[3] == b'0':
            blob_oids[path] = parts[2].decode()
            if modes is not None:
                modes[path] = parts[1]
        if tag == b'S':
            skip_only.append(path)
        elif tag == b's':
            both_flagged.append(path)
        elif len(tag) == 1 and b'a' <= tag <= b'z':
            assume_only.append(path)
    return blob_oids, assume_only, skip_only, both_flagged


async def clear_index_flags(
    root: Path,
    index: Path,
    *,
    assume_only: Sequence[bytes],
    skip_only: Sequence[bytes],
    both_flagged: Sequence[bytes],
    timeout: float | None = None,
    isolated: bool = False,
) -> None:
    """Clear `assume-unchanged` and present `skip-worktree` bits on `index`, keeping absent sparse paths intact."""
    if not (assume_only or skip_only or both_flagged):
        return
    times = await to_thread.run_sync(_stat_times, index)
    present_skip = await to_thread.run_sync(_existing_paths, root, skip_only) if skip_only else []
    present_both = await to_thread.run_sync(_existing_paths, root, both_flagged) if both_flagged else []
    clear_assume = [*assume_only, *present_both]
    clear_skip = [*present_skip, *present_both]
    if clear_assume:
        await run_git(
            root,
            'update-index',
            '--no-assume-unchanged',
            '-z',
            '--stdin',
            input=b''.join(p + b'\0' for p in clear_assume),
            index=index,
            timeout=timeout,
            isolated=isolated,
        )
    if clear_skip:
        await run_git(
            root,
            'update-index',
            '--no-skip-worktree',
            '-z',
            '--stdin',
            input=b''.join(p + b'\0' for p in clear_skip),
            index=index,
            timeout=timeout,
            isolated=isolated,
        )
    if clear_assume or clear_skip:
        await to_thread.run_sync(partial(os.utime, index, ns=times))


def _copy_index(own: Path, target: Path) -> tuple[int, int] | None:
    if not own.exists():
        return None
    stat = own.stat()
    shutil.copy2(own, target)
    return stat.st_atime_ns, stat.st_mtime_ns


@asynccontextmanager
async def temp_index(
    workspace: Path,
    *,
    intent_to_add: bool = False,
    clear_flags: bool = False,
    timeout: float | None = None,
    isolated: bool = False,
) -> AsyncGenerator[Path]:
    """Yield a temporary copy of the repository's index, leaving the real index untouched.

    Preserves the original index's mtime so Git's racy-git check still catches same-second,
    same-size edits after copying, clearing flags, or running `git add --intent-to-add`.
    With `clear_flags=True`, clears `assume-unchanged` and present `skip-worktree` bits on the copy
    before any `intent_to_add` pass so index flags cannot hide working-tree edits.
    """
    own = (
        workspace
        / (await git(workspace, 'rev-parse', '--git-path', 'index', timeout=timeout, isolated=isolated)).strip()
    )
    async with temporary_directory() as folder:
        index = folder / 'index'
        times = await to_thread.run_sync(_copy_index, own, index)
        if clear_flags and times is not None:
            root = Path(
                (await git(workspace, 'rev-parse', '--show-toplevel', timeout=timeout, isolated=isolated)).strip()
            )
            _, assume_only, skip_only, both_flagged = await inspect_index(
                root, index, timeout=timeout, isolated=isolated
            )
            await clear_index_flags(
                root,
                index,
                assume_only=assume_only,
                skip_only=skip_only,
                both_flagged=both_flagged,
                timeout=timeout,
                isolated=isolated,
            )
        if intent_to_add:
            await git(workspace, 'add', '--intent-to-add', '--', ':/', index=index, timeout=timeout, isolated=isolated)
            if times is not None:
                await to_thread.run_sync(partial(os.utime, index, ns=times))
        yield index


async def diff_against(
    workspace: Path,
    target: str,
    *,
    right: str | None = None,
    index: Path | None = None,
    diffs: bool = True,
    max_files: int | None = None,
    max_patch_bytes: int | None = None,
    timeout: float | None = None,
    isolated: bool = False,
    options: Sequence[str] = (),
) -> DiffResult:
    """Changed files between `target` and `right` (or the working tree when `right` is `None`).

    Sorted by path and capped at `max_files`. Patch generation is restricted to the selected
    non-binary literal paths and streamed under a `max_patch_bytes` memory budget.
    `DiffResult.all_paths` always holds every changed path before applying `max_files`.
    `options` are extra `git diff` flags added after `DIFF_OPTIONS`.
    """
    if right is not None and target == right:
        return DiffResult(files=())
    file_limit = MAX_FILES if max_files is None else max_files
    byte_limit = MAX_PATCH_BYTES if max_patch_bytes is None else max_patch_bytes
    cmd_timeout = GIT_TIMEOUT if timeout is None else timeout
    targets = (target, right) if right is not None else (target,)
    # Paths keep their exact bytes (surrogate-escaped) for patch lookup and become readable only on output.
    raw_listing = await run_git(
        workspace,
        'diff',
        '--raw',
        '--numstat',
        '-z',
        *DIFF_OPTIONS,
        *options,
        *targets,
        index=index,
        timeout=cmd_timeout,
        isolated=isolated,
    )
    entries = sorted(parse_diff_listing(raw_listing.decode(errors='surrogateescape')), key=lambda entry: entry.path)
    all_paths = frozenset(_readable(entry.path) for entry in entries)
    selected = entries[:file_limit]
    omitted = len(entries) - len(selected)
    text_paths = [entry.path for entry in selected if not entry.binary]
    if not diffs or not text_paths:
        return DiffResult(
            files=tuple(replace(entry, path=_readable(entry.path)) for entry in selected),
            omitted=omitted,
            all_paths=all_paths,
        )
    bodies, truncated_paths = await _fetch_patches(
        workspace,
        targets,
        text_paths,
        index=index,
        max_patch_bytes=byte_limit,
        timeout=cmd_timeout,
        isolated=isolated,
        options=options,
    )
    files = tuple(
        GitDiffFile(
            path=_readable(entry.path),
            status=entry.status,
            added=entry.added,
            removed=entry.removed,
            binary=entry.binary,
            old_mode=entry.old_mode,
            new_mode=entry.new_mode,
            diff='' if entry.binary else _readable(bodies.get(entry.path, '')),
            truncated=entry.path in truncated_paths,
            undecodable=_SURROGATE.search(bodies.get(entry.path, '')) is not None,
        )
        for entry in selected
    )
    return DiffResult(files=files, omitted=omitted, all_paths=all_paths)


_SURROGATE = re.compile('[\udc80-\udcff]')
"""An undecodable byte, as `surrogateescape` decodes it."""


def _readable(text: str) -> str:
    """`text` decoded with `surrogateescape`, with its undecodable bytes shown as U+FFFD."""
    return text.encode(errors='surrogateescape').decode(errors='replace')


def batch_paths(paths: Sequence[str]) -> list[list[str]]:
    """Group repo-relative `paths` into argv-safe batches for `:(top,literal)` pathspecs."""
    batches: list[list[str]] = []
    current: list[str] = []
    size = 0
    for path in paths:
        spec_len = len(path) + len(':(top,literal)')
        if current and size + spec_len > _PATHSPEC_BATCH_CHARS:
            batches.append(current)
            current = []
            size = 0
        current.append(path)
        size += spec_len
    batches.append(current)
    return batches


async def _fetch_patches(
    workspace: Path,
    targets: tuple[str, ...],
    text_paths: Sequence[str],
    *,
    index: Path | None,
    max_patch_bytes: int,
    timeout: float,
    isolated: bool,
    options: Sequence[str],
) -> tuple[dict[str, str], set[str]]:
    bodies: dict[str, str] = {}
    truncated_paths: set[str] = set()
    remaining = max_patch_bytes
    batches = batch_paths(text_paths)
    for batch_idx, batch in enumerate(batches):
        raw, hit_limit = await run_git_bounded(
            workspace,
            'diff',
            *DIFF_OPTIONS,
            *options,
            *targets,
            '--',
            *(f':(top,literal){path}' for path in batch),
            max_bytes=remaining,
            index=index,
            timeout=timeout,
            isolated=isolated,
        )
        remaining = max(0, remaining - len(raw))
        text = raw.decode(errors='surrogateescape')
        if hit_limit and '\n' in text:
            text = text.rsplit('\n', 1)[0]
        batch_bodies = split_patches(text)
        bodies.update(batch_bodies)
        if hit_limit:
            _mark_truncated_tail(batch, batch_bodies, batches[batch_idx + 1 :], truncated_paths)
            break
    return bodies, truncated_paths


def _mark_truncated_tail(
    batch: Sequence[str],
    batch_bodies: dict[str, str],
    later_batches: Sequence[Sequence[str]],
    truncated_paths: set[str],
) -> None:
    if batch_bodies:
        last_parsed = next(reversed(batch_bodies))
        # Git may not emit patches in path order (`diff.orderFile`): any patch not received is incomplete too.
        truncated_paths.update(path for path in batch if path not in batch_bodies or path == last_parsed)
    else:
        truncated_paths.update(batch)
    for later in later_batches:
        truncated_paths.update(later)


def parse_diff_listing(listing: str) -> list[GitDiffFile]:
    """Parse `git diff --raw --numstat -z` output into per-file statuses, modes, and line counts."""
    fields = listing.split('\0')
    meta: dict[str, tuple[str, str, str]] = {}
    counts: list[tuple[str, str, str]] = []
    at = 0
    while at < len(fields) - 1:
        if fields[at].startswith(':'):
            tokens = fields[at][1:].split()
            meta[fields[at + 1]] = (tokens[0], tokens[1], tokens[-1])
            at += 2
        else:
            added, removed, path = fields[at].split('\t', 2)
            counts.append((added, removed, path))
            at += 1
    files: list[GitDiffFile] = []
    for added, removed, path in counts:
        old_mode, new_mode, letter = meta.get(path, ('', '', ''))
        status: FileStatus = 'A' if letter == 'A' else 'D' if letter == 'D' else 'M'
        if added == '-':
            files.append(GitDiffFile(path=path, status=status, binary=True, old_mode=old_mode, new_mode=new_mode))
        else:
            files.append(
                GitDiffFile(
                    path=path,
                    status=status,
                    added=int(added),
                    removed=int(removed),
                    old_mode=old_mode,
                    new_mode=new_mode,
                )
            )
    return files


def split_patches(patch: str) -> dict[str, str]:
    """Map each repo-relative path to its unified diff body from `--- ` onward."""
    found: dict[str, str] = {}
    for block in patch.split('\ndiff --git '):
        header, _, body = block.partition('\n--- ')
        if not body:
            continue
        old, _, rest = body.partition('\n+++ ')
        new = rest.partition('\n')[0]
        prefix, raw_name = ('a/', old) if new == '/dev/null' else ('b/', new)
        path = _unquote_git_path(raw_name).removeprefix(prefix)
        if path in found:
            # A type change, such as a file becoming a symlink, is a deletion and an addition of one path: keep both.
            modes = ''.join(f'\\ {line}\n' for line in header.split('\n') if line.startswith('new file mode'))
            hunks = body.partition('\n@@')[2]
            found[path] = found[path].removesuffix('\n') + f'\n{modes}' + (f'@@{hunks}' if hunks else '')
        else:
            found[path] = f'--- {body}'
    return found


def _decode_git_escape(match: re.Match[bytes]) -> bytes:
    token = match.group(1)
    if len(token) == 3:
        return bytes([int(token, 8) & 0xFF])
    return _GIT_ESCAPES.get(token, token)


def _unquote_git_path(raw: str) -> str:
    """Decode Git's patch header path: C-quoted, or plain with the tab Git appends to names containing spaces.

    A name holding a tab is always quoted, so a plain header's trailing tab is only the separator.
    """
    candidate = raw.removesuffix('\t')
    if len(candidate) >= 2 and candidate.startswith('"') and candidate.endswith('"'):
        unescaped = _GIT_ESCAPE_RE.sub(_decode_git_escape, candidate[1:-1].encode(errors='surrogateescape'))
        return unescaped.decode(errors='surrogateescape')
    return candidate


def unified_rows(old: str, new: str, *, context: int = 3) -> list[str]:
    """The hunk rows of the unified diff from `old` to `new`, to be joined with line feeds; none when they are the same.

    Lines end only at line feeds, as in `git diff`. The row of a last line that lacks one also holds Git's marker,
    after a line feed.
    """
    sides: list[list[str]] = []
    for text in (old, new):
        # A line break is left on an unterminated last line alone, so a change to the final one still differs.
        *lines, last = text.split('\n')
        sides.append([*lines, f'{last}\n'] if last else lines)
    # The first two rows are the file headers.
    before, after = sides
    rows = list(difflib.unified_diff(before, after, n=context, lineterm=''))[2:]
    return [f'{row}\\ No newline at end of file' if row.endswith('\n') else row for row in rows]


def clip_diff_chars(diff: str, *, max_chars: int = MAX_DIFF_CHARS) -> tuple[str, bool]:
    """Clip `diff` to at most `max_chars` characters on a line boundary when possible."""
    if len(diff) <= max_chars:
        return diff, False
    cut = diff.rfind('\n', 0, max_chars + 1)
    return diff[: cut if cut >= 0 else max_chars], True
