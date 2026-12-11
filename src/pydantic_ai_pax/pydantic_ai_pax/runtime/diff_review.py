"""Git diff review views, persistent review checkpoints, and note formatting for `/diffs`.

Loading `/diffs` snapshots the working tree (including untracked non-ignored files) once into an
immutable Git tree via a temporary index, then diffs all three views against that tree so concurrent
edits never drift between views or sneak into a `Ctrl+A` checkpoint. For saved conversations,
`Ctrl+A` anchors that reviewed tree under `refs/pax/reviews/<id>` (never polluting `git log --all`
or the repository index); unsaved conversations keep the tree OID in memory until saved or cleared.
Shared Git diffing and temporary-index mechanics live in `runtime/git_diff.py`.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import AsyncGenerator, Iterable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Literal

from anyio import to_thread

from pydantic_ai_pax.runtime import git_diff
from pydantic_ai_pax.runtime.git_command import GitError
from pydantic_ai_pax.runtime.git_diff import FileStatus, GitDiffFile
from pydantic_ai_pax.runtime.temporary_directory import temporary_directory

DiffScope = Literal['all', 'uncommitted', 'since_review']
DiffLineKind = Literal['hunk', 'add', 'remove', 'context', 'meta']
NoteSide = Literal['file', 'new', 'old', 'hunk']

MAX_DIFF_LINES = 2_000
"""Parsed diff entries kept per file before clipping."""
MAX_UNTRACKED_BYTES = 2_000_000
"""Untracked files larger than this are listed as too large without hashing them into `.git/objects`."""
REF_PREFIX = 'refs/pax/reviews/'
"""Private Git ref namespace for saved conversation review checkpoints."""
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
    hides_content: bool = False
    """True when the changed content is not shown at all: binary, filtered, or too large to diff."""
    uncommitted: bool = False


@dataclass(frozen=True, kw_only=True)
class DiffSnapshot:
    """One review view (`all`, `uncommitted`, or `since_review`) of a repository."""

    scope: DiffScope
    files: tuple[ReviewedFile, ...] = ()
    base: str | None = None
    baseline: str = ''
    """Left-hand commit or tree OID this view was diffed against, used to disambiguate old-side notes."""
    note: str | None = None
    omitted: int = 0
    paths: frozenset[str] = frozenset()
    """Changed paths omitted past `MAX_FILES` as well as listed ones; see `changed_paths`."""
    has_checkpoint: bool = False

    @property
    def changed_paths(self) -> frozenset[str]:
        """Every changed path, including those omitted past `MAX_FILES`."""
        return self.paths | {file.path for file in self.files}


@dataclass(frozen=True, kw_only=True)
class ReviewBundle:
    """All three views of one immutable working-tree snapshot (`snapshot_oid`)."""

    repo_root: Path
    all: DiffSnapshot
    uncommitted: DiffSnapshot
    since_review: DiffSnapshot
    checkpoint_oid: str | None = None
    snapshot_oid: str = ''
    """Immutable Git tree OID snapshotted when this bundle was loaded and stored on `Ctrl+A`."""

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
    baseline: str = ''
    """Diff baseline identifying which left-hand tree an `old` or `hunk` note belongs to."""
    outdated: bool = False
    """True when the diff around this note changed on reload so it no longer attaches to a live line."""
    outdated_id: int = 0
    """Non-zero sequence number distinguishing multiple outdated notes that originated at the same location."""

    @property
    def label(self) -> str:
        """Compact location shown in UI prompts and formatted notes (`path` or `path:line`)."""
        if self.side == 'file' or self.outdated or self.line <= 0:
            return self.path
        return f'{self.path}:{self.line}'


@dataclass(frozen=True, kw_only=True)
class ReviewNote:
    """A line- or file-anchored note ready to be inserted into the prompt draft."""

    anchor: NoteAnchor
    text: str
    context: tuple[str, ...] = ()
    line: str = ''
    """The noted diff line's raw text; with `context`, it tells apart lines sharing a context on reload."""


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


def parse_unified_diff(diff: str, *, max_lines: int | None = None) -> tuple[tuple[DiffEntry, ...], bool]:
    """Parse one file's unified diff into numbered `DiffEntry` rows, clipping at `max_lines`."""
    limit = MAX_DIFF_LINES if max_lines is None else max_lines
    entries: list[DiffEntry] = []
    old_line = 0
    new_line = 0
    in_hunk = False
    truncated = False
    # Split strictly on LF so form feeds, vertical tabs, and Unicode line separators stay inside their source lines.
    for raw in diff.removesuffix('\n').split('\n'):
        raw = raw.removesuffix('\r')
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
        if len(entries) >= limit:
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


def anchor_for_entry(path: str, entries: Sequence[DiffEntry], entry_index: int, *, baseline: str = '') -> NoteAnchor:
    """Resolve the `NoteAnchor` for `entries[entry_index]` in `path`, disambiguating old/hunk anchors by `baseline`."""
    entry = entries[entry_index]
    if entry.kind == 'hunk':
        return NoteAnchor(path=path, side='hunk', line=entry.new_line or entry.old_line or 0, baseline=baseline)
    if entry.kind == 'remove' and entry.old_line is not None:
        return NoteAnchor(path=path, side='old', line=entry.old_line, baseline=baseline)
    if entry.new_line is not None:
        return NoteAnchor(path=path, side='new', line=entry.new_line)
    for back in range(entry_index - 1, -1, -1):
        prev = entries[back]
        if prev.kind == 'hunk':
            break
        if prev.new_line is not None:
            return NoteAnchor(path=path, side='new', line=prev.new_line)
        if prev.old_line is not None:
            return NoteAnchor(path=path, side='old', line=prev.old_line, baseline=baseline)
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


def sort_notes(notes: Iterable[ReviewNote]) -> tuple[ReviewNote, ...]:
    """Return review notes in deterministic path, file/outdated-before-line, line, side, and baseline order."""
    return tuple(
        sorted(
            notes,
            key=lambda note: (
                note.anchor.path,
                0 if note.anchor.side == 'file' else 1 if note.anchor.outdated else 2,
                note.anchor.line,
                note.anchor.side,
                note.anchor.baseline,
                note.anchor.outdated_id,
            ),
        )
    )


def format_notes_for_prompt(notes: Sequence[ReviewNote]) -> str:
    """Format review notes as Markdown blocks with `path:line`, diff context, and comment text."""
    blocks = [_format_note_block(note) for note in sort_notes(notes) if note.text.strip()]
    return '\n\n'.join(blocks)


def _format_note_block(note: ReviewNote) -> str:
    anchor = note.anchor
    suffix = ' (outdated)' if anchor.outdated else ' (removed)' if anchor.side == 'old' else ''
    # A file name can hold backticks and line breaks: keep it one code span it can't close.
    label = anchor.label.replace('\r', '\\r').replace('\n', '\\n')
    tick = '`' * (_longest_backtick_run(label) + 1)
    heading = f'{tick} {label} {tick}{suffix}:' if '`' in label else f'`{label}`{suffix}:'
    body = note.text.strip()
    if not note.context:
        return f'{heading}\n{body}'
    snippet = '\n'.join(note.context)
    fence = '`' * max(3, _longest_backtick_run(snippet) + 1)
    return f'{heading}\n{fence}diff\n{snippet}\n{fence}\n{body}'


def _longest_backtick_run(text: str) -> int:
    return max((len(match.group(0)) for match in _BACKTICK_RUN_RE.finditer(text)), default=0)


def editor_args(command: Sequence[str], path: Path, *, line: int | None = None) -> list[str] | None:
    """Build the command arguments to open `path` in `command`, jumping to `line` when supported.

    `None` when the editor would read a `:` in the file name as a line number and open another file.
    """
    name = Path(command[0]).name.lower()
    for ext in ('.exe', '.cmd', '.bat'):
        name = name.removesuffix(ext)
    target = str(path)
    if ':' in path.name and name in _COLON_LINE_EDITORS:
        return None
    if ':' in path.name and name in _GOTO_EDITORS:
        return [*command, target]
    if line is None or line <= 0:
        return [*command, target]
    if name in _GOTO_EDITORS:
        return [*command, '--goto', f'{target}:{line}']
    if name in _COLON_LINE_EDITORS:
        return [*command, f'{target}:{line}']
    if name in _PLUS_LINE_EDITORS:
        return [*command, f'+{line}', target]
    return [*command, target]


async def load_review_bundle(
    workspace: Path,
    *,
    conversation_id: str,
    persistent: bool,
    memory_checkpoint: str | None = None,
) -> ReviewBundle:
    """Snapshot the working tree once and load `all`, `uncommitted`, and `since_review` diffs from it."""
    async with _review_errors():
        root = await _repo_root(workspace)
        head = await git_diff.try_git(root, 'rev-parse', '--verify', '--quiet', 'HEAD', isolated=True)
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


async def save_checkpoint(
    workspace: Path,
    *,
    conversation_id: str,
    persistent: bool,
    tree_oid: str,
) -> str:
    """Save `tree_oid` as a review checkpoint, returning it.

    When `persistent` is true, stores the tree OID under `refs/pax/reviews/<id>`.
    Leaves the repository's real index untouched.
    """
    async with _review_errors():
        root = await _repo_root(workspace)
        if persistent:
            await git_diff.git(
                root, 'update-ref', '--no-deref', checkpoint_ref(conversation_id), tree_oid, isolated=True
            )
        return tree_oid


def _oversized_untracked(root: Path, paths: Sequence[bytes], *, max_bytes: int) -> frozenset[bytes]:
    """Return untracked regular files larger than `max_bytes` without following symlinks; skip vanished paths."""
    oversized: set[bytes] = set()
    for rel in paths:
        try:
            st = (root / os.fsdecode(rel)).lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(st.st_mode) and st.st_size > max_bytes:
            oversized.add(rel)
    return frozenset(oversized)


async def _configured_filters(root: Path) -> tuple[tuple[str, ...], frozenset[str]]:
    """Return `(-c flags disabling configured filter drivers, driver names with clean/process commands)`."""
    raw = await git_diff.try_git(
        root, 'config', '-z', '--get-regexp', r'^filter\..*\.(clean|process|smudge|required)$', isolated=True
    )
    if not raw:
        return (), frozenset()
    keys: set[str] = set()
    clean_drivers: set[str] = set()
    for entry in raw.split('\0'):
        if not entry:
            continue
        key, _, value = entry.partition('\n')
        keys.add(key)
        if value and key.endswith(('.clean', '.process')):
            clean_drivers.add(key.removeprefix('filter.').rsplit('.', 1)[0])
    args: list[str] = []
    for key in sorted(keys):
        args.extend(('-c', f'{key}={"false" if key.endswith(".required") else ""}'))
    return tuple(args), frozenset(clean_drivers)


def _nul_split(raw: bytes) -> list[bytes]:
    return raw.rstrip(b'\0').split(b'\0') if raw else []


async def _dirty_tracked_statuses(root: Path, filter_args: Sequence[str]) -> dict[bytes, FileStatus]:
    """Return tracked paths whose working-tree state differs from the index, without running filters."""
    parts = _nul_split(
        await git_diff.run_git(
            root,
            *filter_args,
            'diff-files',
            '--name-status',
            '--no-renames',
            '--ignore-submodules=dirty',
            '-z',
            isolated=True,
        )
    )
    return {parts[idx + 1]: ('D' if parts[idx] == b'D' else 'M') for idx in range(0, len(parts) - 1, 2)}


async def _filtered_paths(root: Path, candidates: Sequence[bytes], clean_drivers: frozenset[str]) -> frozenset[bytes]:
    """Return paths in `candidates` whose `filter` attribute names a configured clean/process driver."""
    parts = _nul_split(
        await git_diff.run_git(
            root, 'check-attr', '-z', '--stdin', 'filter', input=b''.join(c + b'\0' for c in candidates), isolated=True
        )
    )
    drivers = {name.encode() for name in clean_drivers}
    return frozenset(parts[idx] for idx in range(0, len(parts) - 2, 3) if parts[idx + 2] in drivers)


async def _snapshot_working_tree(root: Path) -> tuple[str, tuple[ReviewedFile, ...]]:
    """Write the working tree as a tree object, staging only the byte-exact paths that passed the filter and size checks."""
    untracked = _nul_split(
        await git_diff.run_git(root, 'ls-files', '-z', '--others', '--exclude-standard', isolated=True)
    )
    filter_args, clean_drivers = await _configured_filters(root)
    candidates: dict[bytes, FileStatus] = {
        **(await _dirty_tracked_statuses(root, filter_args)),
        **dict.fromkeys(untracked, 'A'),
    }
    filtered: frozenset[bytes] = (
        await _filtered_paths(root, tuple(candidates), clean_drivers) if clean_drivers and candidates else frozenset()
    )
    oversized = await to_thread.run_sync(
        partial(_oversized_untracked, root, [p for p in untracked if p not in filtered], max_bytes=MAX_UNTRACKED_BYTES)
    )
    skipped = tuple(
        sorted(
            (
                ReviewedFile(
                    path=path.decode(errors='replace'),
                    status=candidates[path],
                    note='Filtered file, not diffed.' if path in filtered else 'Too large to diff.',
                    hides_content=True,
                    uncommitted=True,
                )
                for path in filtered | oversized
            ),
            key=lambda item: item.path,
        )
    )
    unstaged = filtered | oversized
    placeholders = await to_thread.run_sync(_placeholders, root, unstaged)
    # A skipped path is never staged from the working tree, even if it reappears; one that vanished is removed.
    staged = [path for path in candidates if path not in unstaged]
    vanished = [path for path in unstaged if path not in placeholders]
    async with git_diff.temp_index(root, intent_to_add=False, isolated=True) as index:
        if staged:
            # `update-index` takes exact paths and skips ones that vanished, so nothing unchecked is staged.
            await git_diff.run_git(
                root,
                *filter_args,
                'update-index',
                '--add',
                '--remove',
                '-z',
                '--stdin',
                input=b''.join(path + b'\0' for path in staged),
                index=index,
                isolated=True,
            )
        if vanished:
            await git_diff.run_git(
                root,
                'update-index',
                '--force-remove',
                '-z',
                '--stdin',
                input=b''.join(path + b'\0' for path in vanished),
                index=index,
                isolated=True,
            )
        if placeholders:
            await git_diff.run_git(
                root,
                'update-index',
                '-z',
                '--index-info',
                input=await _placeholder_index_info(root, placeholders),
                index=index,
                isolated=True,
            )
        tree_oid = (await git_diff.git(root, *filter_args, 'write-tree', index=index, isolated=True)).strip()
    return tree_oid, skipped


def _placeholders(root: Path, paths: Iterable[bytes]) -> dict[bytes, bytes]:
    """Stand-in content (size and mtime) for each skipped path still present, so checkpoints notice when it changes."""
    placeholders: dict[bytes, bytes] = {}
    for rel in paths:
        try:
            st = (root / os.fsdecode(rel)).lstat()
        except FileNotFoundError:
            continue
        placeholders[rel] = f'Not diffed by Pax: {st.st_size} bytes, mtime {st.st_mtime_ns}\n'.encode()
    return placeholders


async def _placeholder_index_info(root: Path, placeholders: dict[bytes, bytes]) -> bytes:
    """Write each placeholder as a blob and return `update-index -z --index-info` input staging them."""
    async with temporary_directory(prefix='pax-review-') as folder:
        files = [folder / str(idx) for idx in range(len(placeholders))]
        await to_thread.run_sync(lambda: [f.write_bytes(c) for f, c in zip(files, placeholders.values())])
        oids = (
            await git_diff.git(
                root,
                'hash-object',
                '-w',
                '--no-filters',
                '--stdin-paths',
                input=''.join(f'{f}\n' for f in files).encode(),
                isolated=True,
            )
        ).split()
    return b''.join(b'100644 %s\t%s\0' % (oid.encode(), path) for oid, path in zip(oids, placeholders))


async def write_checkpoint_ref(workspace: Path, *, conversation_id: str, tree_oid: str) -> None:
    """Persist an existing tree OID under `refs/pax/reviews/<id>`, ignoring missing repos or trees."""
    root = await _try_repo_root(workspace)
    if root is None:
        return
    if await git_diff.try_git(root, 'rev-parse', '--verify', '--quiet', f'{tree_oid}^{{tree}}', isolated=True) is None:
        return
    await git_diff.try_git(root, 'update-ref', '--no-deref', checkpoint_ref(conversation_id), tree_oid, isolated=True)


async def delete_checkpoint(workspace: Path, conversation_id: str) -> None:
    """Delete `conversation_id`'s saved review checkpoint ref, skipping Git when no ref exists."""
    ref_name = checkpoint_ref(conversation_id)
    if not await to_thread.run_sync(_may_have_checkpoint_ref, workspace, ref_name):
        return
    root = await _try_repo_root(workspace)
    if root is None:
        return
    await git_diff.try_git(root, 'update-ref', '--no-deref', '-d', ref_name, isolated=True)


def _may_have_checkpoint_ref(workspace: Path, ref_name: str) -> bool:
    """Fast filesystem pre-check so deleting conversations without `/diffs` checkpoints spawns no Git process."""
    if not workspace.is_dir():
        return False
    for folder in (workspace, *workspace.parents):
        dot_git = folder / '.git'
        if dot_git.is_dir():
            if (dot_git / ref_name).exists() or (dot_git / 'reftable').is_dir():
                return True
            packed = dot_git / 'packed-refs'
            return packed.is_file() and ref_name.encode('utf-8') in packed.read_bytes()
        if dot_git.is_file():
            return True
    return False


async def _try_repo_root(workspace: Path) -> Path | None:
    if not await to_thread.run_sync(workspace.is_dir):
        return None
    try:
        return await _toplevel(workspace)
    except (GitError, OSError):
        return None


async def _toplevel(workspace: Path) -> Path:
    # Only Git's newline goes: a checkout's name may end in a space.
    return Path((await git_diff.git(workspace, 'rev-parse', '--show-toplevel', isolated=True)).removesuffix('\n'))


def _merge_skipped(files: Sequence[ReviewedFile], skipped: Sequence[ReviewedFile]) -> tuple[ReviewedFile, ...]:
    """Show each skipped path's row in place of its placeholder diff."""
    by_path = {item.path: item for item in skipped}
    return tuple(replace(by_path[f.path], status=f.status) if f.path in by_path else f for f in files)


async def _load_views(
    root: Path,
    *,
    base: str | None,
    all_target: str,
    uncommitted_target: str,
    checkpoint_oid: str | None,
) -> ReviewBundle:
    snapshot_oid, skipped = await _snapshot_working_tree(root)
    uncommitted_files, uncommitted_omitted, uncommitted_paths = await _diff_view(
        root, uncommitted_target, right=snapshot_oid
    )
    uncommitted_marked = _merge_skipped(_mark_uncommitted(uncommitted_files, uncommitted_paths), skipped)
    if all_target == uncommitted_target:
        all_files, all_omitted, all_paths = uncommitted_marked, uncommitted_omitted, uncommitted_paths
    else:
        raw_all, all_omitted, all_paths = await _diff_view(root, all_target, right=snapshot_oid)
        all_files = _merge_skipped(_mark_uncommitted(raw_all, uncommitted_paths), skipped)
    since_snapshot = await _since_review_snapshot(
        root,
        checkpoint_oid=checkpoint_oid,
        snapshot_oid=snapshot_oid,
        uncommitted_paths=uncommitted_paths,
        skipped=skipped,
    )
    return ReviewBundle(
        repo_root=root,
        all=DiffSnapshot(
            scope='all',
            files=all_files,
            base=base,
            baseline=all_target,
            omitted=all_omitted,
            paths=all_paths,
        ),
        uncommitted=DiffSnapshot(
            scope='uncommitted',
            files=uncommitted_marked,
            base='HEAD',
            baseline=uncommitted_target,
            omitted=uncommitted_omitted,
            paths=uncommitted_paths,
        ),
        since_review=since_snapshot,
        checkpoint_oid=checkpoint_oid,
        snapshot_oid=snapshot_oid,
    )


async def _since_review_snapshot(
    root: Path,
    *,
    checkpoint_oid: str | None,
    snapshot_oid: str,
    uncommitted_paths: frozenset[str],
    skipped: Sequence[ReviewedFile],
) -> DiffSnapshot:
    if checkpoint_oid is None:
        return DiffSnapshot(
            scope='since_review',
            note='No review checkpoint yet. Press Ctrl+A to mark the current state as reviewed.',
            has_checkpoint=False,
        )
    raw_since, since_omitted, since_paths = await _diff_view(root, checkpoint_oid, right=snapshot_oid)
    since_files = _merge_skipped(_mark_uncommitted(raw_since, uncommitted_paths), skipped)
    return DiffSnapshot(
        scope='since_review',
        files=since_files,
        baseline=checkpoint_oid,
        omitted=since_omitted,
        paths=since_paths,
        has_checkpoint=True,
    )


def _mark_uncommitted(files: Sequence[ReviewedFile], uncommitted_paths: frozenset[str]) -> list[ReviewedFile]:
    return [replace(file, uncommitted=file.path in uncommitted_paths) for file in files]


async def _resolve_all_target(root: Path, *, head: str | None, fallback: str) -> tuple[str | None, str]:
    """Return `(base_label, target_oid)` for the `All` view."""
    if head is None:
        return None, fallback
    base = await git_diff.base_branch(root, isolated=True)
    if base is None:
        return 'HEAD', head
    merge_base = await git_diff.try_git(root, 'merge-base', 'HEAD', base, isolated=True)
    if not merge_base:
        return 'HEAD', head
    return (base if merge_base != head else 'HEAD'), merge_base


async def _read_checkpoint(
    root: Path, *, conversation_id: str, persistent: bool, memory_checkpoint: str | None
) -> str | None:
    if persistent:
        return await git_diff.try_git(
            root, 'rev-parse', '--verify', '--quiet', f'{checkpoint_ref(conversation_id)}^{{tree}}', isolated=True
        )
    if memory_checkpoint is None:
        return None
    return await git_diff.try_git(
        root, 'rev-parse', '--verify', '--quiet', f'{memory_checkpoint}^{{tree}}', isolated=True
    )


async def _empty_tree(root: Path) -> str:
    """Git's canonical empty tree OID for this repository's hash algorithm."""
    return (await git_diff.git(root, 'hash-object', '-t', 'tree', '--stdin', input=b'', isolated=True)).strip()


async def _repo_root(workspace: Path) -> Path:
    if not await to_thread.run_sync(workspace.is_dir):
        raise ReviewError(f'{workspace} no longer exists.')
    return await _toplevel(workspace)


async def _diff_view(root: Path, target: str, *, right: str) -> tuple[list[ReviewedFile], int, frozenset[str]]:
    # Reports submodule commits even when `.gitmodules` ignores them.
    result = await git_diff.diff_against(
        # `--submodule=short`: `diff.submodule=diff` would run a child `git diff` without `--no-ext-diff`.
        root,
        target,
        right=right,
        isolated=True,
        options=('--ignore-submodules=dirty', '--submodule=short'),
    )
    return [_build_reviewed_file(entry) for entry in result.files], result.omitted, result.all_paths


def _build_reviewed_file(entry: GitDiffFile) -> ReviewedFile:
    if entry.binary:
        return ReviewedFile(path=entry.path, status=entry.status, note='Binary file.', hides_content=True)
    if not entry.diff:
        if entry.truncated:
            return ReviewedFile(
                path=entry.path,
                status=entry.status,
                added=entry.added,
                removed=entry.removed,
                truncated=True,
                note='Diff output exceeded size limit.',
            )
        note = 'Empty file.' if entry.status in ('A', 'D') else 'Mode changed.'
        return ReviewedFile(path=entry.path, status=entry.status, added=entry.added, removed=entry.removed, note=note)
    clipped, char_truncated = git_diff.clip_diff_chars(entry.diff, max_chars=git_diff.MAX_DIFF_CHARS)
    entries, line_truncated = parse_unified_diff(clipped)
    return ReviewedFile(
        path=entry.path,
        status=entry.status,
        added=entry.added,
        removed=entry.removed,
        lines=entries,
        truncated=entry.truncated or char_truncated or line_truncated,
        note='Bytes that are not UTF-8 are shown as �.' if entry.undecodable else None,
        hides_content=entry.undecodable,
    )


@asynccontextmanager
async def _review_errors() -> AsyncGenerator[None]:
    try:
        yield
    except FileNotFoundError:
        raise ReviewError('Git is not installed.') from None
    except GitError as exc:
        if 'not a git repository' in str(exc).lower():
            raise ReviewError('This workspace is not in a Git repository.') from None
        raise ReviewError(str(exc)) from None
    except OSError as exc:
        raise ReviewError(str(exc)) from None
