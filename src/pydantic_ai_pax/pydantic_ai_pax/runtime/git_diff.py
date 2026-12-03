"""Shared Git diff, base-branch resolution, and temporary-index helpers.

Used by both the web UI Changes panel (`builtin_plugins/web/changes.py`) and
the TUI `/diffs` review browser (`runtime/diff_review.py`).
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import partial
from pathlib import Path
from subprocess import DEVNULL
from typing import Literal

from anyio import fail_after, run_process, to_thread

from pydantic_ai_harness.shell import LLM_API_KEY_ENV_PATTERNS
from pydantic_ai_pax.runtime.temporary_directory import temporary_directory

FileStatus = Literal['A', 'M', 'D']

GIT_TIMEOUT = 30.0
"""Seconds one Git command may take before timing out."""
MAX_DIFF_CHARS = 100_000
"""Raw diff characters kept per file before clipping on a line boundary."""
MAX_FILES = 300
"""Files listed in one scope before remaining entries are counted as omitted."""
BASES = ('main', 'master', 'origin/main', 'origin/master')
"""Branches tried, in order, as the base when `origin/HEAD` names none."""
DIFF_OPTIONS = ('--no-color', '--no-ext-diff', '--no-renames', '--src-prefix=a/', '--dst-prefix=b/')
"""Git diff flags pinning plain unified output and `a/`/`b/` prefixes regardless of user config."""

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


class GitError(Exception):
    """A Git command failed or timed out; its message is what Git printed."""


@dataclass(frozen=True, kw_only=True)
class GitDiffFile:
    """One changed file from Git: status, line counts, binary flag, and raw unified diff."""

    path: str
    status: FileStatus
    added: int = 0
    removed: int = 0
    binary: bool = False
    diff: str = ''


def _git_environment(index: Path | None = None) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not any(fnmatchcase(key, pattern) for pattern in LLM_API_KEY_ENV_PATTERNS)
    }
    # Force English messages so callers can recognize "not a git repository" reliably.
    env.update({'LC_ALL': 'C', 'GIT_TERMINAL_PROMPT': '0', 'GIT_OPTIONAL_LOCKS': '0'})
    if index is not None:
        env['GIT_INDEX_FILE'] = str(index)
    return env


async def run_git(
    workspace: Path,
    *args: str,
    input: bytes | None = None,
    index: Path | None = None,
    timeout: float = GIT_TIMEOUT,
) -> bytes:
    """Return stdout from `git *args` in `workspace`, raising `GitError` on failure or timeout.

    `OSError` (such as a missing `git` binary) propagates so callers can report it directly.
    With `index`, Git uses that index file instead of the repository's own.
    """
    command = ['git', '--no-optional-locks', '-c', 'core.quotepath=off', '-c', 'core.fsmonitor=false', *args]
    try:
        with fail_after(timeout):
            result = await run_process(
                command,
                input=input,
                stdin=DEVNULL if input is None else None,
                cwd=workspace,
                env=_git_environment(index),
                check=False,
            )
    except TimeoutError:
        raise GitError(f'git {args[0]} took longer than {timeout:g} seconds') from None
    if result.returncode != 0:
        raise GitError(result.stderr.decode(errors='replace').strip() or f'git {args[0]} failed')
    return result.stdout


async def git(
    workspace: Path,
    *args: str,
    input: bytes | None = None,
    index: Path | None = None,
    timeout: float = GIT_TIMEOUT,
) -> str:
    """UTF-8 decoded stdout from `run_git`."""
    return (await run_git(workspace, *args, input=input, index=index, timeout=timeout)).decode(errors='replace')


async def try_git(workspace: Path, *args: str, timeout: float = GIT_TIMEOUT) -> str | None:
    """Trimmed stdout from `git`, or `None` when Git fails, times out, or is unavailable."""
    try:
        return (await git(workspace, *args, timeout=timeout)).strip()
    except (GitError, OSError):
        return None


async def base_branch(workspace: Path, *, timeout: float = GIT_TIMEOUT) -> str | None:
    """The branch this one is compared with: `origin/HEAD`'s target, else the first of `BASES` that exists."""
    names: list[str] = []
    if head_ref := await try_git(
        workspace, 'symbolic-ref', '--quiet', '--short', 'refs/remotes/origin/HEAD', timeout=timeout
    ):
        names.append(head_ref)
    for name in (*names, *BASES):
        if (
            await try_git(workspace, 'rev-parse', '--verify', '--quiet', f'{name}^{{commit}}', timeout=timeout)
            is not None
        ):
            return name
    return None


def _copy_index(own: Path, target: Path) -> tuple[int, int] | None:
    if not own.exists():
        return None
    stat = own.stat()
    shutil.copy2(own, target)
    return stat.st_atime_ns, stat.st_mtime_ns


@asynccontextmanager
async def temp_index(
    workspace: Path, *, intent_to_add: bool = False, timeout: float = GIT_TIMEOUT
) -> AsyncGenerator[Path]:
    """Yield a temporary copy of the repository's index, leaving the real index untouched.

    Preserves the original index's mtime so Git's racy-git check still catches same-tick,
    same-size edits after copying or running `git add --intent-to-add`.
    """
    own = workspace / (await git(workspace, 'rev-parse', '--git-path', 'index', timeout=timeout)).strip()
    async with temporary_directory() as folder:
        index = folder / 'index'
        times = await to_thread.run_sync(_copy_index, own, index)
        if intent_to_add:
            await git(workspace, 'add', '--intent-to-add', '--', ':/', index=index, timeout=timeout)
            if times is not None:
                await to_thread.run_sync(partial(os.utime, index, ns=times))
        yield index


async def diff_against(
    workspace: Path,
    target: str,
    *,
    index: Path | None = None,
    diffs: bool = True,
    max_files: int = MAX_FILES,
    timeout: float = GIT_TIMEOUT,
) -> tuple[list[GitDiffFile], int]:
    """Changed files between `target` and the working tree, sorted by path and capped at `max_files`.

    Returns `(files, omitted)`. When `diffs` is false, statuses and Git line counts stay populated
    while each file's raw `diff` remains empty.
    """
    listing = await git(
        workspace, 'diff', '--raw', '--numstat', '-z', *DIFF_OPTIONS, target, index=index, timeout=timeout
    )
    entries = sorted(parse_diff_listing(listing), key=lambda entry: entry.path)
    selected = entries[:max_files]
    omitted = len(entries) - len(selected)
    if not selected or not diffs:
        return selected, omitted
    patch = await git(workspace, 'diff', *DIFF_OPTIONS, target, index=index, timeout=timeout)
    bodies = split_patches(patch, {entry.path for entry in selected})
    return [
        GitDiffFile(
            path=entry.path,
            status=entry.status,
            added=entry.added,
            removed=entry.removed,
            binary=entry.binary,
            diff='' if entry.binary else bodies.get(entry.path, ''),
        )
        for entry in selected
    ], omitted


def parse_diff_listing(listing: str) -> list[GitDiffFile]:
    """Parse `git diff --raw --numstat -z` output into per-file statuses and line counts."""
    fields = listing.split('\0')
    statuses: dict[str, str] = {}
    counts: list[tuple[str, str, str]] = []
    at = 0
    while at < len(fields) - 1:
        if fields[at].startswith(':'):
            statuses[fields[at + 1]] = fields[at].split()[-1]
            at += 2
        else:
            added, removed, path = fields[at].split('\t', 2)
            counts.append((added, removed, path))
            at += 1
    files: list[GitDiffFile] = []
    for added, removed, path in counts:
        letter = statuses.get(path)
        status: FileStatus = 'A' if letter == 'A' else 'D' if letter == 'D' else 'M'
        if added == '-':
            files.append(GitDiffFile(path=path, status=status, binary=True))
        else:
            files.append(GitDiffFile(path=path, status=status, added=int(added), removed=int(removed)))
    return files


def split_patches(patch: str, known_paths: set[str]) -> dict[str, str]:
    """Map each repo-relative path to its unified diff body from `--- ` onward."""
    found: dict[str, str] = {}
    for block in patch.split('\ndiff --git '):
        body = block.partition('\n--- ')[2]
        if not body:
            continue
        old, _, rest = body.partition('\n+++ ')
        new = rest.partition('\n')[0]
        prefix, raw_name = ('a/', old) if new == '/dev/null' else ('b/', new)
        path = _normalize_patch_path(raw_name, prefix, known_paths)
        found[path] = f'--- {body}'
    return found


def _decode_git_escape(match: re.Match[bytes]) -> bytes:
    token = match.group(1)
    if len(token) == 3:
        return bytes([int(token, 8) & 0xFF])
    return _GIT_ESCAPES.get(token, token)


def _unquote_git_path(raw: str) -> str:
    """Decode Git's C-quoted patch header path (including optional trailing tab after closing quote)."""
    candidate = raw[:-1] if raw.endswith('"\t') else raw
    if len(candidate) >= 2 and candidate.startswith('"') and candidate.endswith('"'):
        unescaped = _GIT_ESCAPE_RE.sub(_decode_git_escape, candidate[1:-1].encode('utf-8'))
        return unescaped.decode('utf-8', errors='replace')
    return raw


def _normalize_patch_path(raw_name: str, prefix: str, known_paths: set[str]) -> str:
    unquoted = _unquote_git_path(raw_name)
    candidate = unquoted.removeprefix(prefix)
    if candidate in known_paths:
        return candidate
    stripped = candidate.removesuffix('\t')
    return stripped if stripped in known_paths else candidate


def clip_diff_chars(diff: str, *, max_chars: int = MAX_DIFF_CHARS) -> tuple[str, bool]:
    """Clip `diff` to at most `max_chars` characters on a line boundary when possible."""
    if len(diff) <= max_chars:
        return diff, False
    cut = diff.rfind('\n', 0, max_chars + 1)
    return diff[: cut if cut >= 0 else max_chars], True
