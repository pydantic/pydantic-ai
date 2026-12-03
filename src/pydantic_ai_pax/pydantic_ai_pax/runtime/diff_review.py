"""Git diff loading, persistent review checkpoints, and note formatting for `/diffs`.

Review checkpoints are stored as Git tree objects under `refs/pax/reviews/<id>` for saved
conversations (never polluting `git log --all` or the repository index), and kept in memory for
unsaved sessions. Untracked non-ignored files are included through a temporary index copy so the
user's staging area stays untouched.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from subprocess import DEVNULL
from typing import Literal

from anyio import fail_after, run_process, to_thread

from pydantic_ai_harness.shell import LLM_API_KEY_ENV_PATTERNS
from pydantic_ai_pax.runtime.temporary_directory import temporary_directory

DiffScope = Literal['all', 'uncommitted', 'since_review']
FileStatus = Literal['A', 'M', 'D']
DiffLineKind = Literal['hunk', 'add', 'remove', 'context', 'meta']
NoteSide = Literal['file', 'new', 'old', 'hunk']

GIT_TIMEOUT = 30.0
"""Seconds one Git command may take before `/diffs` gives up on it."""
MAX_FILES = 300
"""Files listed in one view; the rest are counted in `DiffSnapshot.omitted`."""
MAX_DIFF_LINES = 2_000
"""Parsed diff entries kept per file before clipping."""
MAX_DIFF_CHARS = 100_000
"""Raw diff characters kept per file before clipping."""
REF_PREFIX = 'refs/pax/reviews/'
"""Private Git ref namespace for saved conversation review checkpoints."""
_BASES = ('main', 'master', 'origin/main', 'origin/master')
"""Branches tried, in order, as the base when `origin/HEAD` names none."""
_HUNK_RE = re.compile(r'^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@')
_SAFE_REF_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$')
_BACKTICK_RUN_RE = re.compile(r'`+')

_GOTO_EDITORS = frozenset({'code', 'code-insiders', 'cursor', 'windsurf', 'codium'})
_COLON_LINE_EDITORS = frozenset({'hx', 'helix', 'zed', 'subl', 'sublime_text'})
_PLUS_LINE_EDITORS = frozenset({'vi', 'vim', 'nvim', 'gvim', 'nano', 'emacs', 'emacsclient', 'micro', 'less'})


@dataclass(frozen=True, kw_only=True)
class DiffEntry:
    """One parsed line of a file's unified diff with old/new 1-based line numbers."""

    kind: DiffLineKind
    text: str
    raw: str
    old_line: int | None = None
    new_line: int | None = None


@dataclass(frozen=True, kw_only=True)
class ReviewedFile:
    """One changed file in a review view: metadata, line counts, and parsed unified diff."""

    path: str
    status: FileStatus
    added: int = 0
    removed: int = 0
    lines: tuple[DiffEntry, ...] = ()
    truncated: bool = False
    note: str | None = None
    uncommitted: bool = False


@dataclass(frozen=True, kw_only=True)
class DiffSnapshot:
    """One review view (`all`, `uncommitted`, or `since_review`) of a repository."""

    scope: DiffScope
    files: tuple[ReviewedFile, ...] = ()
    base: str | None = None
    note: str | None = None
    omitted: int = 0
    has_checkpoint: bool = False


@dataclass(frozen=True, kw_only=True)
class ReviewBundle:
    """All three views of one repository snapshot, loaded from a single temporary index."""

    repo_root: Path
    all: DiffSnapshot
    uncommitted: DiffSnapshot
    since_review: DiffSnapshot
    checkpoint_oid: str | None = None

    def view(self, scope: DiffScope) -> DiffSnapshot:
        """Return the snapshot for `scope`."""
        if scope == 'all':
            return self.all
        if scope == 'uncommitted':
            return self.uncommitted
        return self.since_review


@dataclass(frozen=True, kw_only=True)
class NoteAnchor:
    """Where a review note is attached: a file heading (`side='file'`) or a diff line."""

    path: str
    side: NoteSide
    line: int = 0
    """1-based line number, or `0` for a file-level note."""

    @property
    def label(self) -> str:
        """Compact location shown in UI prompts and formatted notes (`path` or `path:line`)."""
        if self.side == 'file' or self.line <= 0:
            return self.path
        return f'{self.path}:{self.line}'


@dataclass(frozen=True, kw_only=True)
class ReviewNote:
    """A line- or file-anchored note ready to be inserted into the prompt draft."""

    anchor: NoteAnchor
    text: str
    context: tuple[str, ...] = ()


class ReviewError(RuntimeError):
    """A Git operation needed for `/diffs` could not complete."""


def checkpoint_ref(conversation_id: str) -> str:
    """Stable, valid Git ref name for `conversation_id`'s review checkpoint."""
    if _SAFE_REF_RE.fullmatch(conversation_id):
        return f'{REF_PREFIX}{conversation_id}'
    digest = hashlib.sha256(conversation_id.encode('utf-8')).hexdigest()[:32]
    return f'{REF_PREFIX}id-{digest}'


def initial_scope(bundle: ReviewBundle, *, requested: DiffScope | None = None) -> DiffScope:
    """Choose which view `/diffs` opens on.

    An explicit `requested` scope wins. Otherwise open on `since_review` when a checkpoint
    exists and there are new changes since it; else `all`, or `uncommitted` if `all` is empty.
    """
    if requested is not None:
        return requested
    if bundle.since_review.has_checkpoint and bundle.since_review.files:
        return 'since_review'
    if bundle.all.files or not bundle.uncommitted.files:
        return 'all'
    return 'uncommitted'


def parse_unified_diff(diff: str, *, max_lines: int = MAX_DIFF_LINES) -> tuple[tuple[DiffEntry, ...], bool]:
    """Parse one file's unified diff into numbered `DiffEntry` rows, clipping at `max_lines`."""
    entries: list[DiffEntry] = []
    old_line = 0
    new_line = 0
    in_hunk = False
    truncated = False
    for raw in diff.splitlines():
        if not in_hunk and not raw.startswith('@@'):
            continue
        if raw.startswith('@@'):
            match = _HUNK_RE.match(raw)
            if match is None:
                continue
            in_hunk = True
            old_line = int(match.group(1))
            new_line = int(match.group(2))
            entry = DiffEntry(kind='hunk', text=raw, raw=raw, old_line=old_line, new_line=new_line)
        else:
            entry, old_line, new_line = _parse_hunk_line(raw, old_line, new_line)
        if len(entries) >= max_lines:
            truncated = True
            break
        entries.append(entry)
    return tuple(entries), truncated


def _parse_hunk_line(raw: str, old_line: int, new_line: int) -> tuple[DiffEntry, int, int]:
    """Classify one body line inside a unified diff hunk and advance line counters."""
    if raw.startswith('+'):
        return DiffEntry(kind='add', text=raw[1:], raw=raw, new_line=new_line), old_line, new_line + 1
    if raw.startswith('-'):
        return DiffEntry(kind='remove', text=raw[1:], raw=raw, old_line=old_line), old_line + 1, new_line
    if raw.startswith('\\'):
        return DiffEntry(kind='meta', text=raw, raw=raw), old_line, new_line
    text = raw[1:] if raw.startswith(' ') else raw
    return (
        DiffEntry(kind='context', text=text, raw=f' {text}', old_line=old_line, new_line=new_line),
        old_line + 1,
        new_line + 1,
    )


def anchor_for_entry(path: str, entries: Sequence[DiffEntry], entry_index: int) -> NoteAnchor:
    """Resolve the `NoteAnchor` for `entries[entry_index]` in `path`."""
    entry = entries[entry_index]
    if entry.kind == 'hunk':
        return NoteAnchor(path=path, side='hunk', line=entry.new_line or entry.old_line or 0)
    if entry.kind == 'remove' and entry.old_line is not None:
        return NoteAnchor(path=path, side='old', line=entry.old_line)
    if entry.new_line is not None:
        return NoteAnchor(path=path, side='new', line=entry.new_line)
    for back in range(entry_index - 1, -1, -1):
        prev = entries[back]
        if prev.kind == 'hunk':
            break
        if prev.new_line is not None:
            return NoteAnchor(path=path, side='new', line=prev.new_line)
        if prev.old_line is not None:
            return NoteAnchor(path=path, side='old', line=prev.old_line)
    return NoteAnchor(path=path, side='file')


def diff_context_lines(entries: Sequence[DiffEntry], entry_index: int, *, radius: int = 2) -> tuple[str, ...]:
    """Return up to `radius` lines before and after `entry_index`, staying within its hunk."""
    if not (0 <= entry_index < len(entries)):
        return ()
    hunk_start = entry_index
    while hunk_start > 0 and entries[hunk_start].kind != 'hunk':
        hunk_start -= 1
    hunk_end = entry_index + 1
    while hunk_end < len(entries) and entries[hunk_end].kind != 'hunk':
        hunk_end += 1
    if entries[entry_index].kind == 'hunk':
        end = min(hunk_end, entry_index + radius + 2)
        return tuple(e.raw for e in entries[entry_index:end])
    body_start = hunk_start + 1 if entries[hunk_start].kind == 'hunk' else hunk_start
    start = max(body_start, entry_index - radius)
    end = min(hunk_end, entry_index + radius + 1)
    return tuple(e.raw for e in entries[start:end])


def format_notes_for_prompt(notes: Sequence[ReviewNote]) -> str:
    """Format review notes as Markdown blocks with `path:line`, diff context, and comment text."""
    ordered = sorted(
        notes,
        key=lambda note: (
            note.anchor.path,
            0 if note.anchor.side == 'file' else 1,
            note.anchor.line,
            note.anchor.side,
        ),
    )
    blocks = [_format_note_block(note) for note in ordered if note.text.strip()]
    return '\n\n'.join(blocks)


def _format_note_block(note: ReviewNote) -> str:
    anchor = note.anchor
    suffix = ' (removed)' if anchor.side == 'old' else ''
    heading = f'`{anchor.label}`{suffix}:'
    body = note.text.strip()
    if not note.context:
        return f'{heading}\n{body}'
    snippet = '\n'.join(note.context)
    longest = max((len(match.group(0)) for match in _BACKTICK_RUN_RE.finditer(snippet)), default=0)
    fence = '`' * max(3, longest + 1)
    return f'{heading}\n{fence}diff\n{snippet}\n{fence}\n{body}'


def editor_args(command: Sequence[str], path: Path, *, line: int | None = None) -> list[str]:
    """Build the command arguments to open `path` in `command`, jumping to `line` when supported."""
    name = Path(command[0]).name.lower()
    for ext in ('.exe', '.cmd', '.bat'):
        name = name.removesuffix(ext)
    target = str(path)
    if line is None or line <= 0:
        return [*command, target]
    if name in _GOTO_EDITORS:
        return [*command, '--goto', f'{target}:{line}']
    if name in _COLON_LINE_EDITORS:
        return [*command, f'{target}:{line}']
    if name in _PLUS_LINE_EDITORS:
        if target.startswith('-'):
            return [*command, f'+{line}', '--', target]
        return [*command, f'+{line}', target]
    return [*command, target]


async def load_review_bundle(
    workspace: Path,
    *,
    conversation_id: str,
    persistent: bool,
    memory_checkpoint: str | None = None,
) -> ReviewBundle:
    """Load `all`, `uncommitted`, and `since_review` diffs for `workspace` in one Git index pass."""
    root = await _repo_root(workspace)
    head = await _try_git(root, 'rev-parse', '--verify', '--quiet', 'HEAD')
    uncommitted_target = head or await _empty_tree(root)
    base, all_target = await _resolve_all_target(root, head=head, fallback=uncommitted_target)
    checkpoint_oid = await _read_checkpoint(
        root, conversation_id=conversation_id, persistent=persistent, memory_checkpoint=memory_checkpoint
    )
    return await _load_views(
        root,
        base=base,
        all_target=all_target,
        uncommitted_target=uncommitted_target,
        checkpoint_oid=checkpoint_oid,
    )


async def save_checkpoint(workspace: Path, *, conversation_id: str, persistent: bool) -> str:
    """Snapshot the working tree (including untracked non-ignored files) as a Git tree OID.

    When `persistent` is true, stores the tree OID under `refs/pax/reviews/<id>`.
    Leaves the repository's real index untouched.
    """
    root = await _repo_root(workspace)
    own_index = root / (await _git(root, 'rev-parse', '--git-path', 'index')).strip()
    async with temporary_directory() as folder:
        index = folder / 'index'
        if await to_thread.run_sync(own_index.exists):
            await to_thread.run_sync(shutil.copyfile, own_index, index)
        await _git(root, 'add', '-A', '--', ':/', index=index)
        tree_oid = (await _git(root, 'write-tree', index=index)).strip()
    if persistent:
        await _git(root, 'update-ref', checkpoint_ref(conversation_id), tree_oid)
    return tree_oid


async def delete_checkpoint(workspace: Path, conversation_id: str) -> None:
    """Delete `conversation_id`'s saved review checkpoint ref, ignoring missing repos or refs."""
    if not await to_thread.run_sync(workspace.is_dir):
        return
    root_text = await _try_git(workspace, 'rev-parse', '--show-toplevel')
    if not root_text:
        return
    await _try_git(Path(root_text), 'update-ref', '-d', checkpoint_ref(conversation_id))


async def _load_views(
    root: Path,
    *,
    base: str | None,
    all_target: str,
    uncommitted_target: str,
    checkpoint_oid: str | None,
) -> ReviewBundle:
    own_index = root / (await _git(root, 'rev-parse', '--git-path', 'index')).strip()
    async with temporary_directory() as folder:
        index = folder / 'index'
        if await to_thread.run_sync(own_index.exists):
            await to_thread.run_sync(shutil.copyfile, own_index, index)
        await _git(root, 'add', '--intent-to-add', '--', ':/', index=index)
        uncommitted_files, uncommitted_omitted = await _diff_against(root, uncommitted_target, index=index)
        uncommitted_paths = frozenset(file.path for file in uncommitted_files)
        uncommitted_marked = tuple(_mark_uncommitted(uncommitted_files, uncommitted_paths))
        if all_target == uncommitted_target:
            all_files, all_omitted = uncommitted_marked, uncommitted_omitted
        else:
            raw_all, all_omitted = await _diff_against(root, all_target, index=index)
            all_files = tuple(_mark_uncommitted(raw_all, uncommitted_paths))
        since_snapshot = await _since_review_snapshot(
            root, checkpoint_oid=checkpoint_oid, index=index, uncommitted_paths=uncommitted_paths
        )
    return ReviewBundle(
        repo_root=root,
        all=DiffSnapshot(scope='all', files=all_files, base=base, omitted=all_omitted),
        uncommitted=DiffSnapshot(
            scope='uncommitted', files=uncommitted_marked, base='HEAD', omitted=uncommitted_omitted
        ),
        since_review=since_snapshot,
        checkpoint_oid=checkpoint_oid,
    )


async def _since_review_snapshot(
    root: Path, *, checkpoint_oid: str | None, index: Path, uncommitted_paths: frozenset[str]
) -> DiffSnapshot:
    if checkpoint_oid is None:
        return DiffSnapshot(
            scope='since_review',
            note='No review checkpoint yet. Press Ctrl+A to mark the current state as reviewed.',
            has_checkpoint=False,
        )
    raw_since, since_omitted = await _diff_against(root, checkpoint_oid, index=index)
    return DiffSnapshot(
        scope='since_review',
        files=tuple(_mark_uncommitted(raw_since, uncommitted_paths)),
        omitted=since_omitted,
        has_checkpoint=True,
    )


def _mark_uncommitted(files: Sequence[ReviewedFile], uncommitted_paths: frozenset[str]) -> list[ReviewedFile]:
    return [
        ReviewedFile(
            path=file.path,
            status=file.status,
            added=file.added,
            removed=file.removed,
            lines=file.lines,
            truncated=file.truncated,
            note=file.note,
            uncommitted=file.path in uncommitted_paths,
        )
        for file in files
    ]


async def _resolve_all_target(root: Path, *, head: str | None, fallback: str) -> tuple[str | None, str]:
    """Return `(base_label, target_oid)` for the `All` view."""
    if head is None:
        return None, fallback
    base = await _base_branch(root)
    if base is None:
        return 'HEAD', head
    merge_base = await _try_git(root, 'merge-base', 'HEAD', base)
    if not merge_base:
        return 'HEAD', head
    return (base if merge_base != head else 'HEAD'), merge_base


async def _base_branch(root: Path) -> str | None:
    """Find the repository's default base branch: `origin/HEAD`, else main/master."""
    names: list[str] = []
    if head_ref := await _try_git(root, 'symbolic-ref', '--quiet', '--short', 'refs/remotes/origin/HEAD'):
        names.append(head_ref)
    for name in (*names, *_BASES):
        if await _try_git(root, 'rev-parse', '--verify', '--quiet', f'{name}^{{commit}}') is not None:
            return name
    return None


async def _read_checkpoint(
    root: Path, *, conversation_id: str, persistent: bool, memory_checkpoint: str | None
) -> str | None:
    if persistent:
        return await _try_git(root, 'rev-parse', '--verify', '--quiet', f'{checkpoint_ref(conversation_id)}^{{tree}}')
    if memory_checkpoint is None:
        return None
    return await _try_git(root, 'rev-parse', '--verify', '--quiet', f'{memory_checkpoint}^{{tree}}')


async def _empty_tree(root: Path) -> str:
    """Git's canonical empty tree OID for this repository's hash algorithm."""
    return (await _git(root, 'hash-object', '-t', 'tree', '--stdin', input=b'')).strip()


async def _repo_root(workspace: Path) -> Path:
    if not await to_thread.run_sync(workspace.is_dir):
        raise ReviewError(f'{workspace} no longer exists.')
    try:
        top = (await _git(workspace, 'rev-parse', '--show-toplevel')).strip()
    except ReviewError as exc:
        if 'not a git repository' in str(exc).lower():
            raise ReviewError('This workspace is not in a Git repository.') from None
        raise
    return Path(top)


async def _diff_against(root: Path, target: str, *, index: Path) -> tuple[list[ReviewedFile], int]:
    options = ('--no-color', '--no-ext-diff', '--no-renames')
    listing = await _git(root, 'diff', '--raw', '--numstat', '-z', *options, target, index=index)
    statuses, counts = _parse_listing(listing)
    sorted_counts = sorted(counts, key=lambda item: item[2])
    omitted = max(0, len(sorted_counts) - MAX_FILES)
    selected = sorted_counts[:MAX_FILES]
    if not selected:
        return [], omitted
    patch = await _git(root, 'diff', *options, target, index=index)
    known_paths = {path for _, _, path in selected}
    bodies = _split_patches(patch, known_paths)
    files = [
        _build_reviewed_file(path, statuses.get(path), added, removed, bodies.get(path, ''))
        for added, removed, path in selected
    ]
    return files, omitted


def _parse_listing(listing: str) -> tuple[dict[str, str], list[tuple[str, str, str]]]:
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
    return statuses, counts


def _split_patches(patch: str, known_paths: set[str]) -> dict[str, str]:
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


def _normalize_patch_path(raw_name: str, prefix: str, known_paths: set[str]) -> str:
    candidate = raw_name.removeprefix(prefix)
    if candidate in known_paths:
        return candidate
    stripped = candidate.removesuffix('\t')
    return stripped if stripped in known_paths else candidate


def _build_reviewed_file(path: str, letter: str | None, added: str, removed: str, raw_diff: str) -> ReviewedFile:
    status: FileStatus = 'A' if letter == 'A' else 'D' if letter == 'D' else 'M'
    if added == '-':
        return ReviewedFile(path=path, status=status, note='Binary file.')
    added_count, removed_count = int(added), int(removed)
    if not raw_diff:
        note = 'Empty file.' if status in ('A', 'D') else 'Mode changed.'
        return ReviewedFile(path=path, status=status, added=added_count, removed=removed_count, note=note)
    clipped, char_truncated = _clip_chars(raw_diff)
    entries, line_truncated = parse_unified_diff(clipped)
    return ReviewedFile(
        path=path,
        status=status,
        added=added_count,
        removed=removed_count,
        lines=entries,
        truncated=char_truncated or line_truncated,
    )


def _clip_chars(diff: str) -> tuple[str, bool]:
    if len(diff) <= MAX_DIFF_CHARS:
        return diff, False
    cut = diff.rfind('\n', 0, MAX_DIFF_CHARS + 1)
    return diff[: cut if cut >= 0 else MAX_DIFF_CHARS], True


def _git_environment(index: Path | None = None) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not any(fnmatchcase(key, pattern) for pattern in LLM_API_KEY_ENV_PATTERNS)
    }
    env.update({'LC_ALL': 'C', 'GIT_TERMINAL_PROMPT': '0', 'GIT_OPTIONAL_LOCKS': '0'})
    if index is not None:
        env['GIT_INDEX_FILE'] = str(index)
    return env


async def _run_git(
    cwd: Path, *args: str, input: bytes | None = None, index: Path | None = None
) -> tuple[int, bytes, bytes]:
    command = ['git', '--no-optional-locks', '-c', 'core.quotepath=off', '-c', 'core.fsmonitor=false', *args]
    try:
        with fail_after(GIT_TIMEOUT):
            result = await run_process(
                command,
                input=input,
                stdin=DEVNULL if input is None else None,
                cwd=cwd,
                env=_git_environment(index),
                check=False,
            )
    except TimeoutError:
        raise ReviewError(f'git {args[0]} took longer than {GIT_TIMEOUT:g} seconds.') from None
    except FileNotFoundError:
        raise ReviewError('Git is not installed.') from None
    except OSError as exc:
        raise ReviewError(f'git {args[0]} failed: {exc}') from None
    return result.returncode, result.stdout, result.stderr


async def _git(cwd: Path, *args: str, input: bytes | None = None, index: Path | None = None) -> str:
    code, stdout, stderr = await _run_git(cwd, *args, input=input, index=index)
    if code != 0:
        raise ReviewError(stderr.decode(errors='replace').strip() or f'git {args[0]} failed.')
    return stdout.decode(errors='replace')


async def _try_git(cwd: Path, *args: str) -> str | None:
    try:
        code, stdout, _ = await _run_git(cwd, *args)
    except ReviewError:
        return None
    return stdout.decode(errors='replace').strip() if code == 0 else None
