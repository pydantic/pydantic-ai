"""Git diff loading, persistent review checkpoints, diff parsing, and note formatting for `/diffs`."""

from __future__ import annotations

import os
import stat
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from inline_snapshot import snapshot

from pydantic_ai_pax.builtin_plugins.web.changes import session_changes
from pydantic_ai_pax.runtime import diff_review as module, git_diff
from pydantic_ai_pax.runtime.diff_review import (
    DiffEntry,
    NoteAnchor,
    ReviewError,
    ReviewNote,
    anchor_for_entry,
    checkpoint_ref,
    delete_checkpoint,
    diff_context_lines,
    editor_args,
    format_notes_for_prompt,
    initial_scope,
    load_review_bundle,
    parse_unified_diff,
    save_checkpoint,
    write_checkpoint_ref,
)
from pydantic_ai_pax.runtime.git_diff import split_patches


def git(repo: Path, *args: str) -> str:
    command = ['git', '-C', str(repo), '-c', 'user.name=Test', '-c', 'user.email=test@example.com', *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Iterator[Path]:
    """A Git repository on `main` with one commit of `a.py`, `b/old.py`, and `keep.py`."""
    root = tmp_path / 'repo'
    root.mkdir()
    git(root, 'init', '-q', '-b', 'main')
    (root / 'a.py').write_text('def a():\n    return 1\n')
    (root / 'b').mkdir()
    (root / 'b' / 'old.py').write_text('legacy = True\n')
    (root / 'keep.py').write_text('stay = 1\n')
    git(root, 'add', '.')
    git(root, 'commit', '-q', '-m', 'init')
    yield root


async def test_branch_uncommitted_and_since_review_views(repo: Path) -> None:
    """Feature branch shows committed + uncommitted + untracked in `all`, uncommitted in `uncommitted`, and checkpoint deltas in `since_review`."""
    git(repo, 'switch', '-q', '-c', 'feature')
    (repo / 'committed.py').write_text('x = 1\n')
    git(repo, 'add', 'committed.py')
    git(repo, 'commit', '-q', '-m', 'add committed')
    (repo / 'a.py').write_text('def a():\n    return 2\n')
    (repo / 'untracked.py').write_text('u = 1\n')
    index_before = (repo / '.git' / 'index').read_bytes()

    bundle = await load_review_bundle(repo, conversation_id='conv-1', persistent=True)
    assert bundle.repo_root == repo.resolve()
    assert bundle.all.base == 'main'
    assert [(f.path, f.status, f.added, f.removed, f.uncommitted) for f in bundle.all.files] == [
        ('a.py', 'M', 1, 1, True),
        ('committed.py', 'A', 1, 0, False),
        ('untracked.py', 'A', 1, 0, True),
    ]
    assert [(f.path, f.status, f.uncommitted) for f in bundle.uncommitted.files] == [
        ('a.py', 'M', True),
        ('untracked.py', 'A', True),
    ]
    assert not bundle.since_review.has_checkpoint
    assert bundle.since_review.note is not None and 'Ctrl+A' in bundle.since_review.note
    assert initial_scope(bundle) == 'all'
    assert (repo / '.git' / 'index').read_bytes() == index_before, 'real index stays untouched'

    # Mark reviewed: stores a tree ref under refs/pax/reviews/conv-1 without entering `git log --all`.
    oid = await save_checkpoint(repo, conversation_id='conv-1', persistent=True)
    assert git(repo, 'rev-parse', '--verify', checkpoint_ref('conv-1')).strip() == oid
    assert git(repo, 'cat-file', '-t', oid).strip() == 'tree'
    assert oid not in git(repo, 'log', '--all', '--format=%H')
    assert (repo / '.git' / 'index').read_bytes() == index_before

    reviewed = await load_review_bundle(repo, conversation_id='conv-1', persistent=True)
    assert reviewed.since_review.has_checkpoint
    assert reviewed.since_review.files == ()
    assert initial_scope(reviewed) == 'all'

    # Committing reviewed work without modifying files does not count as new.
    git(repo, 'add', 'a.py', 'untracked.py')
    git(repo, 'commit', '-q', '-m', 'commit reviewed')
    after_commit = await load_review_bundle(repo, conversation_id='conv-1', persistent=True)
    assert after_commit.since_review.has_checkpoint
    assert after_commit.since_review.files == ()
    assert after_commit.uncommitted.files == ()

    # Subsequent edits and untracked changes appear in `since_review` and become the initial view.
    (repo / 'a.py').write_text('def a():\n    return 3\n')
    (repo / 'fresh.py').write_text('f = 42\n')
    after_edit = await load_review_bundle(repo, conversation_id='conv-1', persistent=True)
    assert [(f.path, f.status, f.added, f.removed) for f in after_edit.since_review.files] == [
        ('a.py', 'M', 1, 1),
        ('fresh.py', 'A', 1, 0),
    ]
    assert initial_scope(after_edit) == 'since_review'
    assert initial_scope(after_edit, requested='uncommitted') == 'uncommitted'

    # Deleting the checkpoint removes the ref cleanly.
    await delete_checkpoint(repo, 'conv-1')
    after_delete = await load_review_bundle(repo, conversation_id='conv-1', persistent=True)
    assert not after_delete.since_review.has_checkpoint


async def test_unsaved_memory_checkpoint_leaves_no_git_ref(repo: Path) -> None:
    """Unsaved (`--no-save`) sessions keep checkpoint OIDs in memory without creating `refs/pax/reviews/...`."""
    (repo / 'a.py').write_text('def a():\n    return 10\n')
    oid = await save_checkpoint(repo, conversation_id='mem-1', persistent=False)
    assert git(repo, 'for-each-ref', 'refs/pax/') == ''

    clean = await load_review_bundle(repo, conversation_id='mem-1', persistent=False, memory_checkpoint=oid)
    assert clean.since_review.has_checkpoint and clean.since_review.files == ()

    (repo / 'a.py').write_text('def a():\n    return 11\n')
    changed = await load_review_bundle(repo, conversation_id='mem-1', persistent=False, memory_checkpoint=oid)
    assert [f.path for f in changed.since_review.files] == ['a.py']
    assert initial_scope(changed) == 'since_review'

    # Unknown OID falls back to no checkpoint instead of failing.
    missing = await load_review_bundle(repo, conversation_id='mem-1', persistent=False, memory_checkpoint='0' * 40)
    assert not missing.since_review.has_checkpoint

    # Unsaved session with no memory checkpoint yet.
    none_yet = await load_review_bundle(repo, conversation_id='mem-2', persistent=False, memory_checkpoint=None)
    assert not none_yet.since_review.has_checkpoint


async def test_special_paths_binary_empty_and_subdirectory(repo: Path) -> None:
    """Spaces in filenames, deleted files under `b/`, binary, and empty changes all map to their exact paths."""
    (repo / 'sub').mkdir()
    (repo / 'my file.py').write_text('spaced = True\n')
    (repo / 'b' / 'old.py').unlink()
    (repo / 'logo.bin').write_bytes(b'\x00PNG')
    (repo / 'empty.txt').write_text('')
    (repo / '.gitignore').write_text('*.ignored\n')
    git(repo, 'add', '.gitignore')
    git(repo, 'commit', '-q', '-m', 'ignore')
    (repo / 'skip.ignored').write_text('hidden\n')

    # Loading from a subdirectory resolves `repo_root` and reports repo-relative paths.
    bundle = await load_review_bundle(repo / 'sub', conversation_id='sub-1', persistent=True)
    assert bundle.repo_root == repo.resolve()
    by_path = {f.path: f for f in bundle.uncommitted.files}
    assert 'skip.ignored' not in by_path
    assert by_path['my file.py'].status == 'A' and len(by_path['my file.py'].lines) == 2
    assert by_path['b/old.py'].status == 'D' and by_path['b/old.py'].removed == 1
    assert by_path['logo.bin'].note == 'Binary file.'
    assert by_path['empty.txt'].note == 'Empty file.'


@pytest.mark.skipif(os.name == 'nt', reason='POSIX executable bit')
async def test_mode_only_change_reports_note(repo: Path) -> None:
    mode = (repo / 'keep.py').stat().st_mode
    (repo / 'keep.py').chmod(mode | stat.S_IXUSR)
    bundle = await load_review_bundle(repo, conversation_id='mode-1', persistent=True)
    by_path = {f.path: f for f in bundle.uncommitted.files}
    assert by_path['keep.py'].note == 'Mode changed.'


@pytest.mark.skipif(os.name == 'nt', reason='POSIX filename characters')
async def test_git_quoted_filenames_keep_their_diffs(repo: Path) -> None:
    """Filenames containing quotes, backslashes, or tabs are C-quoted by Git and still map to their diffs."""
    names = ('quote"name.py', 'back\\slash.py', 'tab\tname.py', 'space "quote".py')
    for name in names:
        (repo / name).write_text('value = 1\n')
    bundle = await load_review_bundle(repo, conversation_id='quoted-1', persistent=True)
    by_path = {f.path: f for f in bundle.uncommitted.files}
    for name in names:
        assert by_path[name].note is None
        assert any(entry.kind == 'add' and entry.text == 'value = 1' for entry in by_path[name].lines)


def test_split_patches_decodes_git_quoted_paths() -> None:
    """`split_patches` decodes Git C-quoted headers (escapes, octal UTF-8, trailing tab) on every platform."""
    patch = (
        'diff --git "a/quote\\"name.py" "b/quote\\"name.py"\n'
        '--- /dev/null\n'
        '+++ "b/quote\\"name.py"\n'
        '@@ -0,0 +1 @@\n'
        '+a = 1\n'
        'diff --git "a/space \\"q\\".py" "b/space \\"q\\".py"\n'
        '--- /dev/null\n'
        '+++ "b/space \\"q\\".py"\t\n'
        '@@ -0,0 +1 @@\n'
        '+b = 2\n'
        'diff --git "a/item_\\303\\251\\t\\\\x.py" "b/item_\\303\\251\\t\\\\x.py"\n'
        '--- "a/item_\\303\\251\\t\\\\x.py"\n'
        '+++ /dev/null\n'
        '@@ -1 +0,0 @@\n'
        '-c = 3\n'
        'diff --git a/unmatched.py b/unmatched.py\n'
        '--- /dev/null\n'
        '+++ b/unmatched.py\n'
        '@@ -0,0 +1 @@\n'
        '+d = 4\n'
    )
    known = {'quote"name.py', 'space "q".py', 'item_é\t\\x.py'}
    bodies = split_patches(patch, known)
    assert '+a = 1' in bodies['quote"name.py']
    assert '+b = 2' in bodies['space "q".py']
    assert '-c = 3' in bodies['item_é\t\\x.py']
    assert '+d = 4' in bodies['unmatched.py']


async def test_mnemonic_and_custom_diff_prefixes_keep_diffs_intact(repo: Path) -> None:
    """User `diff.mnemonicPrefix` / `diff.srcPrefix` config does not break `/diffs` or web Changes."""
    git(repo, 'config', 'diff.mnemonicPrefix', 'true')
    git(repo, 'config', 'diff.srcPrefix', 'old/')
    git(repo, 'config', 'diff.dstPrefix', 'new/')
    (repo / 'a.py').write_text('def a():\n    return 99\n')

    bundle = await load_review_bundle(repo, conversation_id='prefix-1', persistent=True)
    [changed] = bundle.uncommitted.files
    assert changed.path == 'a.py' and changed.note is None
    assert any(entry.kind == 'add' and '99' in entry.text for entry in changed.lines)

    web = await session_changes([], repo, scope='uncommitted')
    assert len(web.files) == 1 and '+    return 99' in web.files[0].diff.diff


async def test_write_checkpoint_ref_handles_missing_and_invalid_targets(repo: Path, tmp_path: Path) -> None:
    """`write_checkpoint_ref` persists valid tree OIDs and ignores missing folders, non-repos, or invalid OIDs."""
    oid = await save_checkpoint(repo, conversation_id='promo-1', persistent=False)
    assert git(repo, 'for-each-ref', 'refs/pax/') == ''

    await write_checkpoint_ref(tmp_path / 'missing', conversation_id='promo-1', tree_oid=oid)
    plain = tmp_path / 'non-git'
    plain.mkdir()
    await write_checkpoint_ref(plain, conversation_id='promo-1', tree_oid=oid)
    await write_checkpoint_ref(repo, conversation_id='promo-1', tree_oid='0' * 40)
    assert git(repo, 'for-each-ref', 'refs/pax/') == ''

    await write_checkpoint_ref(repo, conversation_id='promo-1', tree_oid=oid)
    assert git(repo, 'rev-parse', '--verify', checkpoint_ref('promo-1')).strip() == oid


async def test_no_commits_repo_and_origin_head_base(tmp_path: Path) -> None:
    """Fresh repos without commits diff against Git's empty tree, and `origin/HEAD` overrides local `main`."""
    fresh = tmp_path / 'fresh'
    fresh.mkdir()
    git(fresh, 'init', '-q', '-b', 'trunk')
    (fresh / 'hello.py').write_text('print("hi")\n')

    bundle = await load_review_bundle(fresh, conversation_id='fresh-1', persistent=True)
    assert bundle.all.base is None
    assert [(f.path, f.status, f.added) for f in bundle.all.files] == [('hello.py', 'A', 1)]
    oid = await save_checkpoint(fresh, conversation_id='fresh-1', persistent=True)
    assert oid
    reviewed = await load_review_bundle(fresh, conversation_id='fresh-1', persistent=True)
    assert reviewed.since_review.has_checkpoint and reviewed.since_review.files == ()

    # Now commit on trunk (no `main`/`master`/`origin/HEAD`), so `all` compares against HEAD.
    git(fresh, 'add', '.')
    git(fresh, 'commit', '-q', '-m', 'first')
    (fresh / 'hello.py').write_text('print("v2")\n')
    no_base = await load_review_bundle(fresh, conversation_id='fresh-1', persistent=True)
    assert no_base.all.base == 'HEAD'

    # Set up `origin/HEAD` -> `origin/trunk` and a feature branch.
    git(fresh, 'update-ref', 'refs/remotes/origin/trunk', 'HEAD')
    git(fresh, 'symbolic-ref', 'refs/remotes/origin/HEAD', 'refs/remotes/origin/trunk')
    git(fresh, 'switch', '-q', '-c', 'feat')
    (fresh / 'feat.py').write_text('ok = True\n')
    git(fresh, 'add', 'feat.py')
    git(fresh, 'commit', '-q', '-m', 'feat')
    with_origin = await load_review_bundle(fresh, conversation_id='fresh-1', persistent=True)
    assert with_origin.all.base == 'origin/trunk'
    assert {f.path for f in with_origin.all.files} == {'feat.py', 'hello.py'}

    # Unrelated base history falls back cleanly to HEAD.
    empty_tree = git(fresh, 'hash-object', '-t', 'tree', '/dev/null').strip()
    unrelated = git(fresh, 'commit-tree', empty_tree, '-m', 'unrelated').strip()
    git(fresh, 'update-ref', 'refs/remotes/origin/trunk', unrelated)
    fallback = await load_review_bundle(fresh, conversation_id='fresh-1', persistent=True)
    assert fallback.all.base == 'HEAD'


async def test_merge_conflict_diffs_and_checkpoints_cleanly(repo: Path) -> None:
    """Unmerged index entries do not break diff loading or checkpointing."""
    git(repo, 'switch', '-q', '-c', 'side')
    (repo / 'a.py').write_text('side\n')
    git(repo, 'commit', '-q', '-am', 'side')
    git(repo, 'switch', '-q', 'main')
    (repo / 'a.py').write_text('main\n')
    git(repo, 'commit', '-q', '-am', 'main')
    conflict = subprocess.run(
        ['git', '-C', str(repo), '-c', 'user.name=Test', '-c', 'user.email=test@example.com', 'merge', 'side'],
        capture_output=True,
        check=False,
    )
    assert conflict.returncode != 0

    bundle = await load_review_bundle(repo, conversation_id='conflict', persistent=True)
    assert [f.path for f in bundle.uncommitted.files] == ['a.py']
    oid = await save_checkpoint(repo, conversation_id='conflict', persistent=True)
    assert oid


async def test_limits_and_error_conditions(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`MAX_FILES`, `MAX_DIFF_CHARS`, `MAX_DIFF_LINES`, non-git dirs, missing dirs, missing git, and timeouts."""
    for idx in range(4):
        (repo / f'f{idx}.py').write_text('\n'.join(f'line_{n} = {n}' for n in range(15)) + '\n')

    monkeypatch.setattr(module, 'MAX_FILES', 2)
    monkeypatch.setattr(module, 'MAX_DIFF_CHARS', 120)
    bundle = await load_review_bundle(repo, conversation_id='cap', persistent=True)
    assert len(bundle.uncommitted.files) == 2
    assert bundle.uncommitted.omitted == 2
    assert bundle.uncommitted.files[0].truncated

    # Per-file line cap (`MAX_DIFF_LINES`) is also read at call time through `load_review_bundle`.
    monkeypatch.setattr(module, 'MAX_DIFF_CHARS', 100_000)
    monkeypatch.setattr(module, 'MAX_DIFF_LINES', 4)
    line_capped = await load_review_bundle(repo, conversation_id='cap', persistent=True)
    assert line_capped.uncommitted.files[0].truncated
    assert len(line_capped.uncommitted.files[0].lines) == 4
    monkeypatch.setattr(module, 'MAX_DIFF_LINES', 2_000)

    # Non-git directory and deleted directory.
    non_git = tmp_path / 'plain'
    non_git.mkdir()
    with pytest.raises(ReviewError, match='not in a Git repository'):
        await load_review_bundle(non_git, conversation_id='x', persistent=True)
    await delete_checkpoint(non_git, 'x')  # no-op outside git
    await delete_checkpoint(tmp_path / 'missing', 'x')  # no-op for missing folder
    with pytest.raises(ReviewError, match='no longer exists'):
        await load_review_bundle(tmp_path / 'missing', conversation_id='x', persistent=True)

    # Timeout.
    monkeypatch.setattr(module, 'GIT_TIMEOUT', 0.0)
    with pytest.raises(ReviewError, match='took longer than 0 seconds'):
        await load_review_bundle(repo, conversation_id='x', persistent=True)

    # Missing git binary (also covers `_try_git` catching `ReviewError` in `delete_checkpoint`).
    monkeypatch.setattr(module, 'GIT_TIMEOUT', 30.0)
    monkeypatch.setenv('PATH', '')
    with pytest.raises(ReviewError, match='Git is not installed'):
        await load_review_bundle(repo, conversation_id='x', persistent=True)
    await delete_checkpoint(repo, 'x')

    # Unexpected OSError from spawning git raises `ReviewError`.
    async def broken_process(*args: object, **kwargs: object) -> object:
        raise PermissionError('denied')

    monkeypatch.setattr(git_diff, 'run_process', broken_process)
    with pytest.raises(ReviewError, match='denied'):
        await load_review_bundle(repo, conversation_id='x', persistent=True)


def test_checkpoint_ref_sanitizes_unusual_conversation_ids() -> None:
    assert checkpoint_ref('abc-123_XYZ') == 'refs/pax/reviews/abc-123_XYZ'
    hashed = checkpoint_ref('../evil/../../HEAD')
    assert hashed.startswith('refs/pax/reviews/id-')
    assert '..' not in hashed and hashed.count('/') == 3


def test_parse_unified_diff_anchors_context_and_prompt_formatting() -> None:
    raw = (
        '--- a/app.py\n'
        '+++ b/app.py\n'
        '@@ bad header\n'
        '@@ -10,4 +10,5 @@ def run():\n'
        ' x = 1\n'
        '-old = 2\n'
        '+new = 2\n'
        '+extra = ```code```\n'
        '\\ No newline at end of file\n'
    )
    entries, truncated = parse_unified_diff(raw)
    assert not truncated
    assert [(e.kind, e.old_line, e.new_line, e.text) for e in entries] == [
        ('hunk', 10, 10, '@@ -10,4 +10,5 @@ def run():'),
        ('context', 10, 10, 'x = 1'),
        ('remove', 11, None, 'old = 2'),
        ('add', None, 11, 'new = 2'),
        ('add', None, 12, 'extra = ```code```'),
        ('meta', None, None, '\\ No newline at end of file'),
    ]

    # Line clipping.
    clipped, was_clipped = parse_unified_diff(raw, max_lines=3)
    assert was_clipped and len(clipped) == 3

    # Form feeds, vertical tabs, and Unicode line separators stay inside their source lines; CRLF strips cleanly.
    special_raw = '--- a/s.py\n+++ b/s.py\n@@ -1,2 +1,2 @@\n keep\x0cpage\x0btab\r\n-old\u2028sep\r\n+new\u2029sep\r\n'
    special_entries, special_truncated = parse_unified_diff(special_raw)
    assert not special_truncated
    assert [(e.kind, e.old_line, e.new_line, e.text) for e in special_entries] == [
        ('hunk', 1, 1, '@@ -1,2 +1,2 @@'),
        ('context', 1, 1, 'keep\x0cpage\x0btab'),
        ('remove', 2, None, 'old\u2028sep'),
        ('add', None, 2, 'new\u2029sep'),
    ]

    # Anchors and hunk-bounded context.
    assert anchor_for_entry('app.py', entries, 0) == NoteAnchor(path='app.py', side='hunk', line=10)
    assert anchor_for_entry('app.py', entries, 2) == NoteAnchor(path='app.py', side='old', line=11)
    assert anchor_for_entry('app.py', entries, 4) == NoteAnchor(path='app.py', side='new', line=12)
    assert anchor_for_entry('app.py', entries, 5) == NoteAnchor(path='app.py', side='new', line=12)
    meta_only = (DiffEntry(kind='meta', text='\\ No newline', raw='\\ No newline'),)
    assert anchor_for_entry('app.py', meta_only, 0) == NoteAnchor(path='app.py', side='file')
    removed_then_meta = (
        DiffEntry(kind='remove', text='gone', raw='-gone', old_line=5),
        DiffEntry(kind='meta', text='\\ No newline', raw='\\ No newline'),
        DiffEntry(kind='meta', text='\\ extra', raw='\\ extra'),
    )
    assert anchor_for_entry('app.py', removed_then_meta, 2) == NoteAnchor(path='app.py', side='old', line=5)
    hunk_then_meta = (
        DiffEntry(kind='hunk', text='@@ -1 +1 @@', raw='@@ -1 +1 @@', old_line=1, new_line=1),
        DiffEntry(kind='meta', text='\\ No newline', raw='\\ No newline'),
    )
    assert anchor_for_entry('app.py', hunk_then_meta, 1) == NoteAnchor(path='app.py', side='file')

    # `initial_scope` falls back to `uncommitted` when `all` is empty and `uncommitted` has files.
    only_uncommitted = module.ReviewBundle(
        repo_root=Path('.'),
        all=module.DiffSnapshot(scope='all'),
        uncommitted=module.DiffSnapshot(scope='uncommitted', files=(module.ReviewedFile(path='a.py', status='M'),)),
        since_review=module.DiffSnapshot(scope='since_review'),
    )
    assert initial_scope(only_uncommitted) == 'uncommitted'

    assert diff_context_lines(entries, 0, radius=1) == ('@@ -10,4 +10,5 @@ def run():', ' x = 1', '-old = 2')
    assert diff_context_lines(entries, 4, radius=1) == (
        '+new = 2',
        '+extra = ```code```',
        '\\ No newline at end of file',
    )
    assert diff_context_lines(entries, 99) == ()

    # Prompt formatting orders file notes before line notes and escapes inner triple backticks.
    notes = [
        ReviewNote(
            anchor=anchor_for_entry('app.py', entries, 4),
            text='Use single quotes here.',
            context=diff_context_lines(entries, 4, radius=1),
        ),
        ReviewNote(
            anchor=anchor_for_entry('app.py', entries, 2),
            text='Keep backwards compatibility.',
            context=diff_context_lines(entries, 2, radius=1),
        ),
        ReviewNote(anchor=NoteAnchor(path='app.py', side='file'), text='Add module docstring.'),
        ReviewNote(anchor=NoteAnchor(path='z.py', side='file'), text='   '),
    ]
    assert format_notes_for_prompt(notes) == snapshot("""\
`app.py`:
Add module docstring.

`app.py:11` (removed):
```diff
 x = 1
-old = 2
+new = 2
```
Keep backwards compatibility.

`app.py:12`:
````diff
+new = 2
+extra = ```code```
\\ No newline at end of file
````
Use single quotes here.""")


def test_editor_args_formats_line_numbers_by_editor() -> None:
    target = Path('/tmp/example.py')
    assert editor_args(['code', '--wait'], target, line=42) == ['code', '--wait', '--goto', '/tmp/example.py:42']
    assert editor_args(['hx'], target, line=42) == ['hx', '/tmp/example.py:42']
    assert editor_args(['nvim'], target, line=42) == ['nvim', '+42', '/tmp/example.py']
    assert editor_args(['vim'], Path('-dash.py'), line=7) == ['vim', '+7', '--', '-dash.py']
    assert editor_args(['custom-ed'], target, line=42) == ['custom-ed', '/tmp/example.py']
    assert editor_args(['nvim'], target, line=None) == ['nvim', '/tmp/example.py']
