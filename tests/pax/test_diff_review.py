"""Git diff loading, persistent review checkpoints, diff parsing, and note formatting for `/diffs`."""

from __future__ import annotations

import hashlib
import io
import os
import stat
import subprocess
import sys
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import pytest
from anyio import to_thread
from inline_snapshot import snapshot
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary, GitCheckout, SqliteSessionStore
from pydantic_ai_harness.work_log import FileWorkLogStore
from pydantic_ai_pax.builtin_plugins.work_logs import WORK_LOGS
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import HostEvent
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
from pydantic_ai_pax.runtime.git_command import GitError
from pydantic_ai_pax.runtime.git_diff import run_git_bounded, split_patches
from pydantic_ai_pax.runtime.session_runtime import create_shell
from tests.pax.test_web_changes import git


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
    oid = await save_checkpoint(repo, conversation_id='conv-1', persistent=True, tree_oid=bundle.snapshot_oid)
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
    initial = await load_review_bundle(repo, conversation_id='mem-1', persistent=False)
    oid = await save_checkpoint(repo, conversation_id='mem-1', persistent=False, tree_oid=initial.snapshot_oid)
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
async def test_mode_only_change_reports_meta_rows(repo: Path) -> None:
    mode = (repo / 'keep.py').stat().st_mode
    (repo / 'keep.py').chmod(mode | stat.S_IXUSR)
    bundle = await load_review_bundle(repo, conversation_id='mode-1', persistent=True)
    by_path = {f.path: f for f in bundle.uncommitted.files}
    assert by_path['keep.py'].note is None
    assert [(e.kind, e.text) for e in by_path['keep.py'].lines] == [
        ('meta', 'old mode 100644'),
        ('meta', 'new mode 100755'),
    ]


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
    bodies = split_patches(patch)
    assert '+a = 1' in bodies['quote"name.py']
    assert '+b = 2' in bodies['space "q".py']
    assert '-c = 3' in bodies['item_é\t\\x.py']
    assert '+d = 4' in bodies['unmatched.py']

    # Git's tab after a plain name with a space is a separator; a name ending in a tab is quoted.
    spaced = split_patches(
        'diff --git a/access policy.py b/access policy.py\n--- /dev/null\n+++ b/access policy.py\t\n@@ -0,0 +1 @@\n+e = 5\n'
        'diff --git "a/access policy.py\\t" "b/access policy.py\\t"\n--- /dev/null\n+++ "b/access policy.py\\t"\n'
        '@@ -0,0 +1 @@\n+f = 6\n'
    )
    assert {path: body.splitlines()[-1] for path, body in spaced.items()} == {
        'access policy.py': '+e = 5',
        'access policy.py\t': '+f = 6',
    }


async def test_mnemonic_and_custom_diff_prefixes_keep_diffs_intact(repo: Path) -> None:
    """User `diff.mnemonicPrefix` / `diff.srcPrefix` config does not break `/diffs`."""
    git(repo, 'config', 'diff.mnemonicPrefix', 'true')
    git(repo, 'config', 'diff.srcPrefix', 'old/')
    git(repo, 'config', 'diff.dstPrefix', 'new/')
    (repo / 'a.py').write_text('def a():\n    return 99\n')

    bundle = await load_review_bundle(repo, conversation_id='prefix-1', persistent=True)
    [changed] = bundle.uncommitted.files
    assert changed.path == 'a.py' and changed.note is None
    assert any(entry.kind == 'add' and '99' in entry.text for entry in changed.lines)


async def test_textconv_disabled_racy_git_and_isolated_git_env(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--no-textconv` skips configured textconv helpers, `temp_index` catches same-second edits, and both env scopes filter API keys."""
    monkeypatch.delenv('GIT_TERMINAL_PROMPT', raising=False)
    monkeypatch.delenv('GIT_OPTIONAL_LOCKS', raising=False)
    # Configured textconv command fails if executed; `/diffs` must skip it.
    (repo / '.gitattributes').write_text('*.py diff=failconv\n')
    git(repo, 'config', 'diff.failconv.textconv', 'false')
    (repo / 'a.py').write_text('def a():\n    return 5\n')
    bundle = await load_review_bundle(repo, conversation_id='tc-1', persistent=True)
    a_review = next(f for f in bundle.uncommitted.files if f.path == 'a.py')
    assert any(entry.kind == 'add' and 'return 5' in entry.text for entry in a_review.lines)

    # Same-size edit with the exact mtime recorded in `.git/index` (racy git) is still detected.
    git(repo, 'add', '.gitattributes', 'a.py')
    git(repo, 'commit', '-q', '-m', 'pin a')
    own_index = repo / '.git' / 'index'
    st = own_index.stat()
    (repo / 'a.py').write_text('def a():\n    return 6\n')
    os.utime(repo / 'a.py', ns=(st.st_atime_ns, st.st_mtime_ns))
    racy_bundle = await load_review_bundle(repo, conversation_id='racy-1', persistent=True)
    assert [f.path for f in racy_bundle.uncommitted.files] == ['a.py']

    # Both scopes strip API keys; `isolated=True` adds prompt, lock, replace-ref, and stdin guards.
    captured: list[tuple[list[str], dict[str, str], object]] = []

    class _FakeCompleted:
        returncode = 0
        stdout = b'ok\n'
        stderr = b''

    async def capture_process(
        command: Sequence[str], *, env: dict[str, str], stdin: object = None, **kwargs: object
    ) -> _FakeCompleted:
        captured.append((list(command), dict(env), stdin))
        return _FakeCompleted()

    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test-secret')
    monkeypatch.setattr(git_diff, 'run_process', capture_process)
    await git_diff.run_git(repo, 'status', isolated=False)
    await git_diff.run_git(repo, 'status', isolated=True)
    plain_cmd, plain_env, plain_stdin = captured[0]
    iso_cmd, iso_env, iso_stdin = captured[1]
    assert 'core.fsmonitor=false' in plain_cmd and 'log.showSignature=false' in plain_cmd
    assert f'core.hooksPath={os.devnull}' in plain_cmd and plain_stdin is None
    assert 'OPENAI_API_KEY' not in plain_env
    assert 'GIT_TERMINAL_PROMPT' not in plain_env and 'GIT_OPTIONAL_LOCKS' not in plain_env
    assert 'GIT_NO_REPLACE_OBJECTS' not in plain_env
    assert 'core.fsmonitor=false' in iso_cmd and iso_stdin == subprocess.DEVNULL
    assert f'core.hooksPath={os.devnull}' in iso_cmd
    assert 'safe.bareRepository=explicit' in plain_cmd and 'safe.bareRepository=explicit' in iso_cmd
    assert 'OPENAI_API_KEY' not in iso_env
    assert iso_env['GIT_NO_REPLACE_OBJECTS'] == '1'
    assert iso_env['GIT_TERMINAL_PROMPT'] == '0' and iso_env['GIT_OPTIONAL_LOCKS'] == '0'


@pytest.mark.skipif(os.name == 'nt', reason='POSIX executable hook script')
async def test_isolated_review_operations_do_not_execute_git_hooks_or_filters(repo: Path, tmp_path: Path) -> None:
    """`/diffs` disables Git hooks and skips filtered files without running clean filters or hashing raw bytes."""
    hooks = tmp_path / 'evil_hooks'
    hooks.mkdir()
    marker = tmp_path / 'hook_executed'
    for name in ('reference-transaction', 'post-index-change'):
        script = hooks / name
        script.write_text(f'#!/bin/sh\ntouch "{marker}"\n')
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
    (repo / '.gitattributes').write_text('*.enc filter=crypt\n')
    git(repo, 'config', 'filter.crypt.clean', f'sh -c "touch {marker}; tr a-z A-Z"')
    git(repo, 'config', 'filter.crypt.required', 'true')
    (repo / 'clean.enc').write_text('unchanged secret\n')
    (repo / 'dirty.enc').write_text('initial secret\n')
    (repo / 'gone.enc').write_text('removed secret\n')
    git(repo, 'add', '.gitattributes', 'clean.enc', 'dirty.enc', 'gone.enc')
    git(repo, 'commit', '-q', '-m', 'add filtered fixtures')
    # Backdate tracked fixtures past `.git/index` mtime so `clean.enc` is genuinely stat-clean, then enable hooks.
    old_mtime = (repo / '.git' / 'index').stat().st_mtime - 10
    for path in (repo / 'clean.enc', repo / 'dirty.enc', repo / 'gone.enc'):
        os.utime(path, (old_mtime, old_mtime))
    git(repo, 'update-index', '-q', '--refresh')
    marker.unlink()
    git(repo, 'config', 'core.hooksPath', str(hooks))

    # Clean filtered files are neither run through their filter nor shown as uncommitted.
    clean_bundle = await load_review_bundle(repo, conversation_id='hook-1', persistent=True)
    assert clean_bundle.uncommitted.files == ()
    assert not marker.exists()

    # Dirty/deleted/untracked filtered files are skipped from `.git/objects` and listed as filtered placeholders,
    # while ordinary modified/untracked files still diff normally.
    dirty_plain = 'secret_modified_plaintext\n'
    new_plain = 'untracked_secret_plaintext\n'
    (repo / 'dirty.enc').write_text(dirty_plain)
    (repo / 'gone.enc').unlink()
    (repo / 'new.enc').write_text(new_plain)
    (repo / 'a.py').write_text('def a():\n    return 77\n')
    (repo / 'plain.py').write_text('ok = 1\n')
    dirty_oid = git(repo, 'hash-object', '--no-filters', 'dirty.enc').strip()
    new_oid = git(repo, 'hash-object', '--no-filters', 'new.enc').strip()

    bundle = await load_review_bundle(repo, conversation_id='hook-1', persistent=True)
    await save_checkpoint(repo, conversation_id='hook-1', persistent=True, tree_oid=bundle.snapshot_oid)
    after_cp = await load_review_bundle(repo, conversation_id='hook-1', persistent=True)
    await delete_checkpoint(repo, 'hook-1')
    assert not marker.exists()

    assert after_cp.since_review.files == ()
    for view in (bundle.uncommitted, bundle.all):
        by_path = {f.path: f for f in view.files}
        assert 'clean.enc' not in by_path
        assert (by_path['dirty.enc'].status, by_path['dirty.enc'].note) == ('M', 'Filtered file, not diffed.')
        assert (by_path['gone.enc'].status, by_path['gone.enc'].note) == ('D', 'Filtered file, not diffed.')
        assert (by_path['new.enc'].status, by_path['new.enc'].note) == ('A', 'Filtered file, not diffed.')
    uncommitted_by_path = {f.path: f for f in bundle.uncommitted.files}
    assert any(entry.kind == 'add' and 'return 77' in entry.text for entry in uncommitted_by_path['a.py'].lines)
    assert any(entry.kind == 'add' and 'ok = 1' in entry.text for entry in uncommitted_by_path['plain.py'].lines)
    for raw_oid in (dirty_oid, new_oid):
        check = subprocess.run(['git', '-C', str(repo), 'cat-file', '-e', raw_oid], capture_output=True, check=False)
        assert check.returncode != 0


async def test_oversized_untracked_files_appear_in_all_views_without_hashing_into_git(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Untracked files above `MAX_UNTRACKED_BYTES` are shown in every view as too large and never hashed into `.git/objects`."""
    git(repo, 'switch', '-q', '-c', 'feat-big')
    (repo / 'a.py').write_text('def a():\n    return 2\n')
    git(repo, 'add', 'a.py')
    git(repo, 'commit', '-q', '-m', 'branch commit')
    before_big = await load_review_bundle(repo, conversation_id='big-1', persistent=True)
    await save_checkpoint(repo, conversation_id='big-1', persistent=True, tree_oid=before_big.snapshot_oid)
    (repo / 'small.py').write_text('x = 1\n')
    huge_payload = 'BIG_UNTRACKED_BLOB_' * 12 + '\n'
    (repo / 'huge.dat').write_text(huge_payload)
    huge_oid = git(repo, 'hash-object', 'huge.dat').strip()
    monkeypatch.setattr(module, 'MAX_UNTRACKED_BYTES', 64)

    bundle = await load_review_bundle(repo, conversation_id='big-1', persistent=True)
    for view in (bundle.uncommitted, bundle.all, bundle.since_review):
        by_path = {f.path: f for f in view.files}
        assert by_path['small.py'].status == 'A' and by_path['small.py'].lines
        assert by_path['huge.dat'].status == 'A' and by_path['huge.dat'].note == 'Too large to diff.'
        assert by_path['huge.dat'].uncommitted is True
    assert initial_scope(bundle) == 'since_review'

    # A checkpoint remembers the skipped file until it changes again.
    await save_checkpoint(repo, conversation_id='big-1', persistent=True, tree_oid=bundle.snapshot_oid)
    reviewed = await load_review_bundle(repo, conversation_id='big-1', persistent=True)
    assert reviewed.since_review.files == ()
    assert initial_scope(reviewed) == 'all'
    with (repo / 'huge.dat').open('a') as handle:
        handle.write('more\n')
    changed = await load_review_bundle(repo, conversation_id='big-1', persistent=True)
    assert [(f.path, f.status, f.note) for f in changed.since_review.files] == [('huge.dat', 'M', 'Too large to diff.')]
    # Confirm `huge.dat`'s blob was never written into `.git/objects`.
    check = subprocess.run(['git', '-C', str(repo), 'cat-file', '-e', huge_oid], capture_output=True, check=False)
    assert check.returncode != 0


async def test_vanished_untracked_file_between_listing_and_snapshot_does_not_fail(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient untracked file deleted between `git ls-files` and snapshotting is skipped cleanly."""
    transient = repo / 'ephemeral.tmp'
    transient.write_text('temp\n')
    (repo / 'keep_new.py').write_text('ok = 1\n')
    real_run_git = git_diff.run_git

    async def git_with_vanishing_file(
        workspace: Path,
        *args: str,
        input: bytes | None = None,
        index: Path | None = None,
        timeout: float | None = None,
        isolated: bool = False,
    ) -> bytes:
        result = await real_run_git(workspace, *args, input=input, index=index, timeout=timeout, isolated=isolated)
        if args and args[0] == 'ls-files' and '--others' in args:
            await to_thread.run_sync(transient.unlink)
        return result

    monkeypatch.setattr(git_diff, 'run_git', git_with_vanishing_file)
    bundle = await load_review_bundle(repo, conversation_id='race-1', persistent=True)
    assert [f.path for f in bundle.uncommitted.files] == ['keep_new.py']


async def test_filtered_file_recreated_during_snapshot_is_never_staged(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A filtered file that vanishes before its placeholder and reappears is recorded as deleted, never hashed raw."""
    (repo / '.gitattributes').write_text('*.enc filter=crypt\n')
    git(repo, 'config', 'filter.crypt.clean', 'tr a-z A-Z')
    (repo / 'flip.enc').write_text('old secret\n')
    git(repo, 'add', '.gitattributes', 'flip.enc')
    git(repo, 'commit', '-q', '-m', 'filter')
    (repo / 'flip.enc').write_text('new secret\n')
    raw_oid = git(repo, 'hash-object', '--no-filters', 'flip.enc').strip()
    real_placeholders = module._placeholders  # pyright: ignore[reportPrivateUsage]

    def recreated(root: Path, paths: Iterable[bytes]) -> dict[bytes, bytes]:
        content = (repo / 'flip.enc').read_bytes()
        (repo / 'flip.enc').unlink()
        result = real_placeholders(root, paths)
        (repo / 'flip.enc').write_bytes(content)
        return result

    monkeypatch.setattr(module, '_placeholders', recreated)
    bundle = await load_review_bundle(repo, conversation_id='flip-1', persistent=True)
    assert git(repo, 'ls-tree', bundle.snapshot_oid, 'flip.enc') == ''
    check = subprocess.run(['git', '-C', str(repo), 'cat-file', '-e', raw_oid], capture_output=True, check=False)
    assert check.returncode != 0


@pytest.mark.skipif(sys.platform in ('win32', 'darwin'), reason='needs non-UTF-8 file names')
async def test_snapshot_stages_only_checked_byte_exact_paths(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Filtered files with non-UTF-8 names, or created after the filter check, are never hashed raw."""
    (repo / '.gitattributes').write_text('*.enc filter=crypt\n')
    git(repo, 'config', 'filter.crypt.clean', 'tr a-z A-Z')
    git(repo, 'add', '.gitattributes')
    git(repo, 'commit', '-q', '-m', 'filter')
    odd = repo / os.fsdecode(b'caf\xe9.enc')
    odd.write_text('odd secret\n')
    late = repo / 'late.enc'
    real_run_git = git_diff.run_git

    async def git_creating_late_file(
        workspace: Path,
        *args: str,
        input: bytes | None = None,
        index: Path | None = None,
        timeout: float | None = None,
        isolated: bool = False,
    ) -> bytes:
        result = await real_run_git(workspace, *args, input=input, index=index, timeout=timeout, isolated=isolated)
        if args and args[0] == 'check-attr':
            await to_thread.run_sync(late.write_text, 'late secret\n')
        return result

    monkeypatch.setattr(git_diff, 'run_git', git_creating_late_file)
    bundle = await load_review_bundle(repo, conversation_id='bytes-1', persistent=True)
    assert [(f.path, f.note) for f in bundle.uncommitted.files] == [('caf\ufffd.enc', 'Filtered file, not diffed.')]
    for path in (odd, late):
        raw_oid = git(repo, 'hash-object', '--no-filters', os.fsdecode(path)).strip()
        check = subprocess.run(['git', '-C', str(repo), 'cat-file', '-e', raw_oid], capture_output=True, check=False)
        assert check.returncode != 0


@pytest.mark.skipif(sys.platform in ('win32', 'darwin'), reason='needs non-UTF-8 file names')
async def test_undecodable_and_replacement_char_names_keep_their_own_patches(repo: Path) -> None:
    (repo / os.fsdecode(b'caf\xe9.py')).write_text('first = 1\n')
    (repo / 'caf\ufffd.py').write_text('second = 2\n')
    bundle = await load_review_bundle(repo, conversation_id='names-1', persistent=True)
    texts = sorted(''.join(entry.text for entry in f.lines if entry.kind == 'add') for f in bundle.uncommitted.files)
    assert [f.path for f in bundle.uncommitted.files] == ['caf\ufffd.py', 'caf\ufffd.py']
    assert texts == ['first = 1', 'second = 2']


async def test_undecodable_content_asks_before_marking_reviewed(repo: Path) -> None:
    """An invalid UTF-8 byte reads as U+FFFD, like a literal one, so the file counts as not fully shown."""
    (repo / 'deny.sh').write_bytes('[ "$u" = "\ufffd" ]\n'.encode())
    git(repo, 'add', 'deny.sh')
    git(repo, 'commit', '-q', '-m', 'deny')
    (repo / 'deny.sh').write_bytes(b'[ "$u" = "\xff" ]\n')
    (repo / 'plain.py').write_text('x = "\ufffd"\n')
    bundle = await load_review_bundle(repo, conversation_id='bytes-ffd', persistent=True)
    by_path = {f.path: f for f in bundle.uncommitted.files}
    assert (
        by_path['deny.sh'].hides_content and by_path['deny.sh'].note == 'Bytes that are not UTF-8 are shown as \ufffd.'
    )
    assert not by_path['plain.py'].hides_content


async def test_checkout_name_ending_in_a_space_is_kept(tmp_path: Path) -> None:
    root = tmp_path / 'project '
    root.mkdir()
    git(root, 'init', '-q', '-b', 'main')
    (root / 'a.py').write_text('a = 1\n')
    bundle = await load_review_bundle(root, conversation_id='space-1', persistent=True)
    assert bundle.repo_root == root.resolve()
    assert [f.path for f in bundle.uncommitted.files] == ['a.py']


@pytest.mark.skipif(os.name == 'nt', reason='POSIX symlink fixture')
async def test_type_changes_and_ignored_submodule_commits_are_shown(repo: Path) -> None:
    sub = repo / 'sub'
    sub.mkdir()
    git(sub, 'init', '-q', '-b', 'main')
    git(sub, 'commit', '-q', '--allow-empty', '-m', 'one')
    (repo / '.gitmodules').write_text('[submodule "sub"]\n\tpath = sub\n\turl = ./sub\n\tignore = all\n')
    git(repo, 'add', '.gitmodules', 'sub')
    git(repo, 'commit', '-q', '-m', 'submodule')
    git(sub, 'commit', '-q', '--allow-empty', '-m', 'two')
    (repo / 'keep.py').unlink()
    (repo / 'keep.py').symlink_to('a.py')
    # `diff.submodule=diff` would run a child `git diff` in the submodule, where an external diff helper applies.
    marker = repo.parent / 'ext_diff_ran'
    git(repo, 'config', 'diff.submodule', 'diff')
    git(sub, 'config', 'diff.external', f'sh -c "touch {marker}"')
    (sub / 'f.txt').write_text('x\n')
    git(sub, 'add', 'f.txt')
    git(sub, 'commit', '-q', '-m', 'three')

    bundle = await load_review_bundle(repo, conversation_id='types-1', persistent=True)
    assert not marker.exists()
    by_path = {f.path: f for f in bundle.uncommitted.files}
    assert set(by_path) == {'keep.py', 'sub'}
    assert [(e.kind, e.raw) for e in by_path['keep.py'].lines if e.kind != 'hunk'] == [
        ('meta', 'old mode 100644'),
        ('meta', 'new mode 120000'),
        ('remove', '-stay = 1'),
        ('add', '+a.py'),
        ('meta', '\\ No newline at end of file'),
    ]


async def test_uncommitted_badge_survives_display_cap_and_snapshot_excludes_concurrent_edits(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dirty badges use the uncapped uncommitted set, and checkpointing `bundle.snapshot_oid` never swallows later edits."""
    git(repo, 'switch', '-q', '-c', 'feat')
    (repo / 'a1.py').write_text('one = 1\n')
    (repo / 'a2.py').write_text('two = 2\n')
    git(repo, 'add', 'a1.py', 'a2.py')
    git(repo, 'commit', '-q', '-m', 'add a1 a2')
    # Delete a1/a2 in working tree so they are uncommitted (differ from HEAD) but absent from `all` (match main),
    # while `z_dirty.py` is past `MAX_FILES=2` in `uncommitted` yet first in `all`.
    (repo / 'a1.py').unlink()
    (repo / 'a2.py').unlink()
    (repo / 'z_dirty.py').write_text('dirty = True\n')
    monkeypatch.setattr(git_diff, 'MAX_FILES', 2)

    bundle = await load_review_bundle(repo, conversation_id='cap-badge', persistent=True)
    assert bundle.uncommitted.omitted == 1
    assert [f.path for f in bundle.all.files] == ['z_dirty.py']
    assert bundle.all.files[0].uncommitted is True

    # Editing a file after loading and then checkpointing `bundle.snapshot_oid` keeps the unseen edit in `since_review`.
    (repo / 'z_dirty.py').write_text('dirty = "mutated"\n')
    saved_oid = await save_checkpoint(repo, conversation_id='cap-badge', persistent=True, tree_oid=bundle.snapshot_oid)
    assert saved_oid == bundle.snapshot_oid
    assert git(repo, 'rev-parse', '--verify', checkpoint_ref('cap-badge')).strip() == bundle.snapshot_oid

    reloaded = await load_review_bundle(repo, conversation_id='cap-badge', persistent=True)
    assert [f.path for f in reloaded.since_review.files] == ['z_dirty.py']
    assert any(entry.kind == 'add' and '"mutated"' in entry.text for entry in reloaded.since_review.files[0].lines)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX symlinks')
async def test_symlinks_to_devices_do_not_hang_and_retargeting_is_detected(repo: Path) -> None:
    """Symlinks are snapshotted by target path, so `/dev/zero` never stalls and retargeting appears in `since_review`."""
    (repo / 'target_a.txt').write_text('same\n')
    (repo / 'target_b.txt').write_text('same\n')
    (repo / 'hang').symlink_to('/dev/zero')
    (repo / 'ptr').symlink_to('target_a.txt')

    initial = await load_review_bundle(repo, conversation_id='sym-1', persistent=True)
    await save_checkpoint(repo, conversation_id='sym-1', persistent=True, tree_oid=initial.snapshot_oid)

    (repo / 'ptr').unlink()
    (repo / 'ptr').symlink_to('target_b.txt')
    retargeted = await load_review_bundle(repo, conversation_id='sym-1', persistent=True)
    assert [f.path for f in retargeted.since_review.files] == ['ptr']


async def test_delete_checkpoint_skips_git_when_absent_and_handles_packed_reftable_and_worktree(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`delete_checkpoint` skips spawning Git when no checkpoint ref exists, while still deleting packed/worktree refs."""
    # Packed refs (`git pack-refs --all`) are detected and deleted cleanly.
    packed_bundle = await load_review_bundle(repo, conversation_id='packed-conv', persistent=True)
    await save_checkpoint(repo, conversation_id='packed-conv', persistent=True, tree_oid=packed_bundle.snapshot_oid)
    git(repo, 'pack-refs', '--all')
    assert not (repo / '.git' / checkpoint_ref('packed-conv')).exists()
    await delete_checkpoint(repo, 'packed-conv')
    assert git(repo, 'for-each-ref', checkpoint_ref('packed-conv')) == ''

    # Linked worktree (`.git` file) falls through to Git and deletes its shared checkpoint ref.
    wt = tmp_path / 'wt'
    git(repo, 'worktree', 'add', '-q', '-b', 'wt-branch', str(wt))
    wt_bundle = await load_review_bundle(wt, conversation_id='wt-conv', persistent=True)
    await save_checkpoint(wt, conversation_id='wt-conv', persistent=True, tree_oid=wt_bundle.snapshot_oid)
    await delete_checkpoint(wt, 'wt-conv')
    assert git(repo, 'for-each-ref', checkpoint_ref('wt-conv')) == ''

    # When a repo has no checkpoint ref for a conversation, `delete_checkpoint` spawns no Git process at all.
    async def fail_if_called(*args: object, **kwargs: object) -> object:
        raise AssertionError('git should not run when no checkpoint ref exists')  # pragma: no cover

    monkeypatch.setattr(git_diff, 'run_process', fail_if_called)
    await delete_checkpoint(repo, 'never-reviewed')
    monkeypatch.undo()

    # A bare repository's own folder, as a removed worktree's saved `repository` can be.
    bare = tmp_path / 'bare.git'
    git(repo, 'clone', '-q', '--bare', str(repo), str(bare))
    git(bare, 'update-ref', checkpoint_ref('bare-conv'), git(bare, 'rev-parse', 'HEAD^{tree}').strip())
    await delete_checkpoint(bare, 'bare-conv', is_git_dir=True)
    assert git(bare, 'for-each-ref', checkpoint_ref('bare-conv')) == ''

    # Reftable repos (`.git/reftable`) fall through cleanly.
    (repo / '.git' / 'reftable').mkdir()
    await delete_checkpoint(repo, 'reftable-conv')
    (repo / '.git' / 'reftable').rmdir()


async def test_a_bare_repository_is_used_only_when_named(repo: Path, tmp_path: Path) -> None:
    """A bare repository is used only through `--git-dir`."""
    bare = tmp_path / 'bare.git'
    git(repo, 'clone', '-q', '--bare', str(repo), str(bare))

    with pytest.raises(GitError, match='cannot use bare repository'):
        await git_diff.run_git(bare, 'rev-parse', '--is-bare-repository')
    named = await git_diff.run_git(bare, '--git-dir', str(bare), 'rev-parse', '--is-bare-repository')
    assert named.strip() == b'true'


async def test_bounded_patch_streaming_and_literal_pathspec_omission(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only selected literal paths are diffed, and `MAX_PATCH_BYTES` stops buffering early with truncation notices."""
    (repo / 'a_small.py').write_text('a = 1\n')
    (repo / 'b_mid.py').write_text('\n'.join(f'row_{i} = {i}' for i in range(40)) + '\n')
    (repo / 'c_next.py').write_text('c = 3\n')
    (repo / 'z_omitted_huge.py').write_text('x' * 50_000 + '\n')

    # Omitted huge file is never requested when `MAX_FILES=1`, so `a_small.py` loads untruncated under a tight byte cap.
    monkeypatch.setattr(git_diff, 'MAX_FILES', 1)
    monkeypatch.setattr(git_diff, 'MAX_PATCH_BYTES', 2_000)
    omitted_ok = await load_review_bundle(repo, conversation_id='omit-1', persistent=True)
    assert [f.path for f in omitted_ok.uncommitted.files] == ['a_small.py']
    assert not omitted_ok.uncommitted.files[0].truncated

    # Multi-batch byte budget truncation marks the cut file and subsequent batches as truncated.
    monkeypatch.setattr(git_diff, 'MAX_FILES', 10)
    monkeypatch.setattr(git_diff, '_PATHSPEC_BATCH_CHARS', 25)
    monkeypatch.setattr(git_diff, 'MAX_PATCH_BYTES', 300)
    capped = await load_review_bundle(repo, conversation_id='bytes-1', persistent=True)
    by_path = {f.path: f for f in capped.uncommitted.files}
    assert by_path['b_mid.py'].truncated and by_path['b_mid.py'].lines
    assert by_path['c_next.py'].truncated and by_path['c_next.py'].note == 'Diff output exceeded size limit.'

    # With `diff.orderFile`, patches arrive out of path order: a patch never received is truncated, not a mode change.
    (repo / 'order.txt').write_text('c_next.py\nb_mid.py\na_small.py\n')
    git(repo, 'config', 'diff.orderFile', str(repo / 'order.txt'))
    monkeypatch.setattr(git_diff, '_PATHSPEC_BATCH_CHARS', 10_000)
    ordered = await load_review_bundle(repo, conversation_id='order-1', persistent=True)
    assert {f.path: f for f in ordered.uncommitted.files}['a_small.py'].truncated
    git(repo, 'config', '--unset', 'diff.orderFile')
    (repo / 'order.txt').unlink()

    # Tiny byte cap (before the first newline) marks all selected text files truncated without crashing.
    monkeypatch.setattr(git_diff, 'MAX_PATCH_BYTES', 8)
    tiny = await load_review_bundle(repo, conversation_id='bytes-2', persistent=True)
    assert all(f.truncated and f.note == 'Diff output exceeded size limit.' for f in tiny.uncommitted.files)

    # Excessive stderr (e.g. CRLF warnings or trace output) is drained across chunks without killing a succeeding command.
    monkeypatch.setattr(git_diff, '_MAX_STDERR_BYTES', 16)
    monkeypatch.setenv('GIT_TRACE', '1')
    noisy_out, noisy_truncated = await run_git_bounded(
        repo, 'rev-parse', '--is-inside-work-tree', max_bytes=1024, isolated=True
    )
    assert noisy_out.strip() == b'true' and not noisy_truncated
    monkeypatch.delenv('GIT_TRACE')

    class _ChunkStream:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = iter(chunks)

        def __aiter__(self) -> _ChunkStream:
            return self

        async def __anext__(self) -> bytes:
            try:
                return next(self._chunks)
            except StopIteration:
                raise StopAsyncIteration from None

    class _NoisyProcess:
        def __init__(self) -> None:
            self.stdout = _ChunkStream([b'ok\n'])
            self.stderr = _ChunkStream([b'warning chunk 1 exceeds cap\n', b'warning chunk 2 drained\n'])

        async def __aenter__(self) -> _NoisyProcess:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def wait(self) -> int:
            return 0

    async def fake_open_process(*args: object, **kwargs: object) -> _NoisyProcess:
        return _NoisyProcess()

    with monkeypatch.context() as mp:
        mp.setattr(git_diff, 'open_process', fake_open_process)
        drained_out, drained_truncated = await run_git_bounded(repo, 'status', max_bytes=1024, isolated=True)
    assert drained_out == b'ok\n' and not drained_truncated

    # `run_git_bounded` surfaces non-zero exit status and timeouts as `GitError`.
    with pytest.raises(GitError):
        await run_git_bounded(repo, 'diff', 'no-such-ref-xyz', max_bytes=1024, isolated=True)
    with pytest.raises(GitError, match='took longer than 0 seconds'):
        await run_git_bounded(repo, 'diff', 'HEAD', max_bytes=1024, timeout=0.0, isolated=True)


async def test_write_checkpoint_ref_handles_missing_and_invalid_targets(repo: Path, tmp_path: Path) -> None:
    """`write_checkpoint_ref` persists valid tree OIDs and ignores missing folders, non-repos, or invalid OIDs."""
    promo_bundle = await load_review_bundle(repo, conversation_id='promo-1', persistent=False)
    oid = await save_checkpoint(repo, conversation_id='promo-1', persistent=False, tree_oid=promo_bundle.snapshot_oid)
    assert git(repo, 'for-each-ref', 'refs/pax/') == ''

    await write_checkpoint_ref(tmp_path / 'missing', conversation_id='promo-1', tree_oid=oid)
    plain = tmp_path / 'non-git'
    plain.mkdir()
    await write_checkpoint_ref(plain, conversation_id='promo-1', tree_oid=oid)
    await write_checkpoint_ref(repo, conversation_id='promo-1', tree_oid='0' * 40)
    assert git(repo, 'for-each-ref', 'refs/pax/') == ''

    await write_checkpoint_ref(repo, conversation_id='promo-1', tree_oid=oid)
    assert git(repo, 'rev-parse', '--verify', checkpoint_ref('promo-1')).strip() == oid

    # A pre-existing symbolic review ref pointing at a branch must never mutate or delete that target branch.
    main_oid = git(repo, 'rev-parse', 'refs/heads/main').strip()
    sym_id = 'sym-branch-guard'
    sym_ref = checkpoint_ref(sym_id)
    git(repo, 'symbolic-ref', sym_ref, 'refs/heads/main')
    await delete_checkpoint(repo, sym_id)
    assert git(repo, 'rev-parse', 'refs/heads/main').strip() == main_oid
    assert git(repo, 'for-each-ref', sym_ref) == ''

    git(repo, 'symbolic-ref', sym_ref, 'refs/heads/main')
    await save_checkpoint(repo, conversation_id=sym_id, persistent=True, tree_oid=oid)
    assert git(repo, 'rev-parse', 'refs/heads/main').strip() == main_oid
    assert git(repo, 'rev-parse', sym_ref).strip() == oid

    git(repo, 'symbolic-ref', sym_ref, 'refs/heads/main')
    await write_checkpoint_ref(repo, conversation_id=sym_id, tree_oid=oid)
    assert git(repo, 'rev-parse', 'refs/heads/main').strip() == main_oid
    assert git(repo, 'rev-parse', sym_ref).strip() == oid


async def test_no_commits_repo_and_origin_head_base(tmp_path: Path) -> None:
    """Fresh repos without commits diff against Git's empty tree, and `origin/HEAD` overrides local `main`."""
    fresh = tmp_path / 'fresh'
    fresh.mkdir()
    git(fresh, 'init', '-q', '-b', 'trunk')
    (fresh / 'hello.py').write_text('print("hi")\n')

    bundle = await load_review_bundle(fresh, conversation_id='fresh-1', persistent=True)
    assert bundle.all.base is None
    assert [(f.path, f.status, f.added) for f in bundle.all.files] == [('hello.py', 'A', 1)]
    oid = await save_checkpoint(fresh, conversation_id='fresh-1', persistent=True, tree_oid=bundle.snapshot_oid)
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
    oid = await save_checkpoint(repo, conversation_id='conflict', persistent=True, tree_oid=bundle.snapshot_oid)
    assert oid


async def test_limits_and_error_conditions(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`MAX_FILES`, `MAX_DIFF_CHARS`, `MAX_DIFF_LINES`, non-git dirs, missing dirs, missing git, and timeouts."""
    for idx in range(4):
        (repo / f'f{idx}.py').write_text('\n'.join(f'line_{n} = {n}' for n in range(15)) + '\n')

    monkeypatch.setattr(git_diff, 'MAX_FILES', 2)
    monkeypatch.setattr(git_diff, 'MAX_DIFF_CHARS', 120)
    bundle = await load_review_bundle(repo, conversation_id='cap', persistent=True)
    assert len(bundle.uncommitted.files) == 2
    assert bundle.uncommitted.omitted == 2
    assert bundle.uncommitted.files[0].truncated

    # Per-file line cap (`MAX_DIFF_LINES`) is also read at call time through `load_review_bundle`.
    monkeypatch.setattr(git_diff, 'MAX_DIFF_CHARS', 100_000)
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
    monkeypatch.setattr(git_diff, 'GIT_TIMEOUT', 0.0)
    with pytest.raises(ReviewError, match='took longer than 0 seconds'):
        await load_review_bundle(repo, conversation_id='x', persistent=True)

    # Missing git binary (also covers `try_git` catching `OSError` in `delete_checkpoint` when a ref exists).
    monkeypatch.setattr(git_diff, 'GIT_TIMEOUT', 30.0)
    await save_checkpoint(repo, conversation_id='x', persistent=True, tree_oid=bundle.snapshot_oid)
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
        ReviewNote(
            anchor=NoteAnchor(path='app.py', side='new', line=99, outdated=True),
            text='Re-check after refactor.',
            context=('-old_line = 0', '+new_line = 0'),
        ),
        ReviewNote(anchor=NoteAnchor(path='z.py', side='file'), text='   '),
    ]
    assert format_notes_for_prompt(notes) == snapshot("""\
`app.py`:
Add module docstring.

`app.py` (outdated):
```diff
-old_line = 0
+new_line = 0
```
Re-check after refactor.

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

    # A file name with backticks and a line break stays one code span on one line.
    forged = ReviewNote(anchor=NoteAnchor(path='a`.py\n`b.py`:', side='file'), text='x')
    tick = '`' * 2
    assert format_notes_for_prompt([forged]) == f'{tick} a`.py\\n`b.py`: {tick}:\nx'


def test_initial_scope_falls_back_to_uncommitted_when_all_is_empty() -> None:
    only_uncommitted = module.ReviewBundle(
        repo_root=Path('.'),
        all=module.DiffSnapshot(scope='all'),
        uncommitted=module.DiffSnapshot(scope='uncommitted', files=(module.ReviewedFile(path='a.py', status='M'),)),
        since_review=module.DiffSnapshot(scope='since_review'),
    )
    assert initial_scope(only_uncommitted) == 'uncommitted'


def test_editor_args_formats_line_numbers_by_editor() -> None:
    target = Path('/tmp/example.py')
    assert editor_args(['code', '--wait'], target, line=42) == ['code', '--wait', '--goto', '/tmp/example.py:42']
    assert editor_args(['hx'], target, line=42) == ['hx', '/tmp/example.py:42']
    assert editor_args(['nvim'], target, line=42) == ['nvim', '+42', '/tmp/example.py']
    assert editor_args(['custom-ed'], target, line=42) == ['custom-ed', '/tmp/example.py']
    assert editor_args(['nvim'], target, line=None) == ['nvim', '/tmp/example.py']
    colon = Path('/tmp/app.py:2')
    assert editor_args(['code'], colon, line=7) == ['code', '/tmp/app.py:2']
    assert editor_args(['hx'], colon, line=7) is None
    assert editor_args(['nvim'], colon, line=7) == ['nvim', '+7', '/tmp/app.py:2']


@pytest.mark.skipif(os.name == 'nt', reason='POSIX modes and symlinks')
async def test_content_and_mode_changes_and_symlink_modes(repo: Path) -> None:
    # Content + mode change.
    (repo / 'a.py').write_text('def a():\n    return 2\n')
    (repo / 'a.py').chmod((repo / 'a.py').stat().st_mode | stat.S_IXUSR)
    # New symlink.
    (repo / 'link.py').symlink_to('a.py')

    bundle = await load_review_bundle(repo, conversation_id='mode-meta-1', persistent=True)
    by_path = {f.path: f for f in bundle.uncommitted.files}

    assert [(e.kind, e.text) for e in by_path['a.py'].lines[:2]] == [
        ('meta', 'old mode 100644'),
        ('meta', 'new mode 100755'),
    ]
    assert any(e.kind == 'add' and 'return 2' in e.text for e in by_path['a.py'].lines)

    assert (by_path['link.py'].lines[0].kind, by_path['link.py'].lines[0].text) == ('meta', 'new file mode 120000')
    assert any(e.kind == 'add' and e.text == 'a.py' for e in by_path['link.py'].lines)

    # Deleted symlink shows `deleted file mode 120000`.
    git(repo, 'add', 'link.py')
    git(repo, 'commit', '-q', '-m', 'add symlink')
    (repo / 'link.py').unlink()
    del_bundle = await load_review_bundle(repo, conversation_id='mode-meta-2', persistent=True)
    del_link = {f.path: f for f in del_bundle.uncommitted.files}['link.py']
    assert (del_link.lines[0].kind, del_link.lines[0].text) == ('meta', 'deleted file mode 120000')


def test_parse_unified_diff_shows_cr_only_differences() -> None:
    """CR-only pairs set `trailing_cr=True` without polluting `entry.text` or context lines; mixed-EOL edits stay clean."""
    cr_added = '--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-hello\n+hello\r\n'
    entries, _ = parse_unified_diff(cr_added)
    assert [(e.kind, e.text, e.trailing_cr) for e in entries if e.kind != 'hunk'] == [
        ('remove', 'hello', False),
        ('add', 'hello', True),
    ]
    assert '\u240d' not in '\n'.join(diff_context_lines(entries, 2))

    cr_removed = '--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-hello\r\n+hello\n'
    entries_rm, _ = parse_unified_diff(cr_removed)
    assert [(e.kind, e.text, e.trailing_cr) for e in entries_rm if e.kind != 'hunk'] == [
        ('remove', 'hello', True),
        ('add', 'hello', False),
    ]

    # Mixed-EOL file with an ordinary edit marks neither context nor changed lines with different text.
    mixed_edit = '--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,2 @@\n same\r\n-old\r\n+new\n'
    entries_mixed, _ = parse_unified_diff(mixed_edit)
    assert [(e.kind, e.text, e.trailing_cr) for e in entries_mixed if e.kind != 'hunk'] == [
        ('context', 'same', False),
        ('remove', 'old', False),
        ('add', 'new', False),
    ]

    uniform_crlf = '--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,2 @@\n same\r\n-old\r\n+new\r\n'
    entries_crlf, _ = parse_unified_diff(uniform_crlf)
    assert [(e.kind, e.text, e.trailing_cr) for e in entries_crlf if e.kind != 'hunk'] == [
        ('context', 'same', False),
        ('remove', 'old', False),
        ('add', 'new', False),
    ]

    # Clipping exactly before a second hunk stops cleanly and reports truncation.
    two_hunks = '--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-a\n+b\n@@ -10 +10 @@\n-c\n+d\n'
    clipped, was_clipped = parse_unified_diff(two_hunks, max_lines=3)
    assert was_clipped and len(clipped) == 3


async def test_builtin_git_conversions_flag_hidden_working_tree_edits(repo: Path) -> None:
    """Working-tree edits hidden by `ident` or `eol` conversion are still flagged as unreviewed."""
    (repo / '.gitattributes').write_text('*.id ident\n*.eol text eol=lf\n')
    (repo / 'tag.id').write_text('$Id$\n')
    (repo / 'line.eol').write_bytes(b'hello\n')
    git(repo, 'add', '.gitattributes', 'tag.id', 'line.eol')
    git(repo, 'commit', '-q', '-m', 'add converted files')

    # Edit inside $Id$ expansion and change LF -> CRLF: update-index normalizes both back to HEAD.
    tag = repo / 'tag.id'
    tag.unlink()
    git(repo, 'checkout', '--', 'tag.id')
    expanded = tag.read_bytes()
    assert expanded.startswith(b'$Id: ')
    tag.write_bytes(expanded[:5] + b'x' + expanded[6:])
    os.utime(tag, (1, 1))
    (repo / 'line.eol').write_bytes(b'hello\r\n')

    bundle = await load_review_bundle(repo, conversation_id='conv-hide-1', persistent=True)
    by_path = {f.path: f for f in bundle.uncommitted.files}
    assert 'tag.id' in by_path and by_path['tag.id'].hides_content
    assert 'line.eol' in by_path and by_path['line.eol'].hides_content

    # Checkpointing remembers raw bytes and detects a subsequent hidden edit.
    await save_checkpoint(repo, conversation_id='conv-hide-1', persistent=True, tree_oid=bundle.snapshot_oid)
    clean = await load_review_bundle(repo, conversation_id='conv-hide-1', persistent=True)
    assert clean.since_review.files == ()
    (repo / 'tag.id').write_text('$Id: second payload $\n')
    again = await load_review_bundle(repo, conversation_id='conv-hide-1', persistent=True)
    assert [f.path for f in again.since_review.files] == ['tag.id']

    # A visible edit to an `ident` file produces a normal diff (staged OID changed) rather than a placeholder.
    (repo / 'tag.id').write_text('$Id: third payload $\nextra = 1\n')
    visible = await load_review_bundle(repo, conversation_id='conv-hide-1', persistent=True)
    tag_file = {f.path: f for f in visible.uncommitted.files}['tag.id']
    assert not tag_file.hides_content
    assert any(line.kind == 'add' and line.text == 'extra = 1' for line in tag_file.lines)

    # Deleting every tracked file in a repo handles an empty temporary index cleanly.
    solo = repo.parent / 'solo'
    solo.mkdir()
    git(solo, 'init', '-q', '-b', 'main')
    (solo / 'only.txt').write_text('one\n')
    git(solo, 'add', 'only.txt')
    git(solo, 'commit', '-q', '-m', 'init')
    (solo / 'only.txt').unlink()
    solo_bundle = await load_review_bundle(solo, conversation_id='solo-1', persistent=True)
    assert [(f.path, f.status) for f in solo_bundle.uncommitted.files] == [('only.txt', 'D')]

    # Stat-dirty unchanged `eol=crlf` checkout produces no phantom hidden-conversion row; an LF-only disk edit does.
    crlf_repo = repo.parent / 'crlf_repo'
    crlf_repo.mkdir()
    git(crlf_repo, 'init', '-q', '-b', 'main')
    (crlf_repo / '.gitattributes').write_text('*.crlf text eol=crlf\n')
    (crlf_repo / 'win.crlf').write_bytes(b'hello\r\n')
    git(crlf_repo, 'add', '.gitattributes', 'win.crlf')
    git(crlf_repo, 'commit', '-q', '-m', 'add crlf')
    # Re-save unchanged CRLF bytes with a newer mtime so `diff-files` sees it as stat-dirty.
    st = (crlf_repo / 'win.crlf').stat()
    (crlf_repo / 'win.crlf').write_bytes(b'hello\r\n')
    os.utime(crlf_repo / 'win.crlf', (st.st_atime + 5, st.st_mtime + 5))
    unchanged_crlf = await load_review_bundle(crlf_repo, conversation_id='crlf-1', persistent=True)
    assert unchanged_crlf.uncommitted.files == ()
    # Editing to LF differs from checkout's CRLF bytes and is flagged.
    (crlf_repo / 'win.crlf').write_bytes(b'hello\n')
    changed_crlf = await load_review_bundle(crlf_repo, conversation_id='crlf-1', persistent=True)
    assert [(f.path, f.hides_content) for f in changed_crlf.uncommitted.files] == [('win.crlf', True)]


async def test_base_branch_ignores_tag_named_main(tmp_path: Path) -> None:
    """A tag named `main` never shadows `refs/remotes/origin/main` or `refs/heads/main`."""
    root = tmp_path / 'tag_repo'
    root.mkdir()
    git(root, 'init', '-q', '-b', 'trunk')
    (root / 'f.py').write_text('v = 1\n')
    git(root, 'add', '.')
    git(root, 'commit', '-q', '-m', 'c1')
    git(root, 'tag', 'main')
    (root / 'f.py').write_text('v = 2\n')
    git(root, 'commit', '-q', '-am', 'c2')
    git(root, 'update-ref', 'refs/remotes/origin/main', 'HEAD')
    git(root, 'switch', '-q', '-c', 'feature')
    (root / 'feat.py').write_text('ok = True\n')
    git(root, 'add', 'feat.py')
    git(root, 'commit', '-q', '-m', 'feat')

    bundle = await load_review_bundle(root, conversation_id='tag-1', persistent=True)
    assert bundle.all.base == 'origin/main'
    assert [f.path for f in bundle.all.files] == ['feat.py']

    # Even when local `refs/heads/main` exists alongside tag `refs/tags/main`, merge-base uses the branch commit.
    git(root, 'branch', 'main', 'refs/remotes/origin/main')
    bundle2 = await load_review_bundle(root, conversation_id='tag-2', persistent=True)
    assert bundle2.all.base == 'main'
    assert [f.path for f in bundle2.all.files] == ['feat.py']

    # `origin/HEAD` pointing outside `refs/remotes/` and `refs/heads/` (e.g. a tag) is ignored, while `refs/heads/...` works.
    git(root, 'symbolic-ref', 'refs/remotes/origin/HEAD', 'refs/tags/main')
    assert (await git_diff.base_branch(root, isolated=True)) is not None
    tag_ignored = await git_diff.base_branch(root, isolated=True)
    assert tag_ignored is not None and tag_ignored[0] == 'main'
    git(root, 'symbolic-ref', 'refs/remotes/origin/HEAD', 'refs/heads/trunk')
    heads_ref = await git_diff.base_branch(root, isolated=True)
    assert heads_ref is not None and heads_ref[0] == 'trunk'


async def test_staged_content_differing_from_head_and_worktree_is_flagged(repo: Path) -> None:
    """Paths whose index entry differs from both HEAD and the working tree are surfaced and flagged."""
    # Case 1: Staged edit reverted on disk (index != HEAD and index != worktree, while worktree == HEAD).
    (repo / 'keep.py').write_text('stay = 99\n')
    git(repo, 'add', 'keep.py')
    (repo / 'keep.py').write_text('stay = 1\n')

    # Case 2: Partially staged file (HEAD != index != worktree).
    (repo / 'a.py').write_text('def a():\n    return 2\n')
    git(repo, 'add', 'a.py')
    (repo / 'a.py').write_text('def a():\n    return 3\n')

    # Case 3: Fully staged file matching worktree (index == worktree): NOT flagged as hidden.
    (repo / 'staged_ok.py').write_text('ok = 1\n')
    git(repo, 'add', 'staged_ok.py')

    bundle = await load_review_bundle(repo, conversation_id='staged-1', persistent=True)
    by_path = {f.path: f for f in bundle.uncommitted.files}
    assert 'keep.py' in by_path and by_path['keep.py'].hides_content
    assert by_path['keep.py'].note is not None and 'Staged' in by_path['keep.py'].note
    assert 'a.py' in by_path and by_path['a.py'].hides_content
    assert by_path['a.py'].note is not None and 'Staged' in by_path['a.py'].note
    assert any(e.kind == 'add' and 'return 3' in e.text for e in by_path['a.py'].lines)
    assert 'staged_ok.py' in by_path and not by_path['staged_ok.py'].hides_content

    # With a checkpoint, `since_review` flags modified staged-divergent files without adding untouched reverted ones.
    await save_checkpoint(repo, conversation_id='staged-1', persistent=True, tree_oid=bundle.snapshot_oid)
    (repo / 'a.py').write_text('def a():\n    return 4\n')
    after_cp = await load_review_bundle(repo, conversation_id='staged-1', persistent=True)
    assert [f.path for f in after_cp.since_review.files] == ['a.py']
    assert after_cp.since_review.files[0].hides_content

    # Partially staged only (no hidden reverted file): `extra` is empty while `a.py` stays flagged.
    git(repo, 'reset', '-q', 'HEAD', '--', 'keep.py')
    partial_only = await load_review_bundle(repo, conversation_id='staged-1', persistent=True)
    partial_by_path = {f.path: f for f in partial_only.uncommitted.files}
    assert 'keep.py' not in partial_by_path and partial_by_path['a.py'].hides_content


async def test_index_flags_rescan_present_files_and_keep_sparse_absent(repo: Path) -> None:
    """Edits to `assume-unchanged` and present `skip-worktree` files are shown; absent sparse files are not deletions."""
    (repo / 'assume_clean.py').write_text('c = 1\n')
    (repo / 'skip_present.py').write_text('sp = 1\n')
    (repo / 'skip_absent.py').write_text('sa = 1\n')
    git(repo, 'add', 'assume_clean.py', 'skip_present.py', 'skip_absent.py')
    git(repo, 'commit', '-q', '-m', 'add flagged fixtures')

    git(repo, 'update-index', '--assume-unchanged', 'a.py', 'assume_clean.py')
    git(repo, 'update-index', '--skip-worktree', 'skip_present.py', 'skip_absent.py')
    (repo / 'a.py').write_text('def a():\n    return 42\n')
    (repo / 'skip_present.py').write_text('sp = 2\n')
    (repo / 'skip_absent.py').unlink()
    index_before = (repo / '.git' / 'index').read_bytes()

    bundle = await load_review_bundle(repo, conversation_id='flags-1', persistent=True)
    by_path = {f.path: f for f in bundle.uncommitted.files}
    assert set(by_path) == {'a.py', 'skip_present.py'}
    assert any(e.kind == 'add' and 'return 42' in e.text for e in by_path['a.py'].lines)
    assert any(e.kind == 'add' and 'sp = 2' in e.text for e in by_path['skip_present.py'].lines)
    assert (repo / '.git' / 'index').read_bytes() == index_before

    # Dual-flagged (`assume-unchanged` + `skip-worktree`) present file is rescanned; absent-only `skip-worktree` does no-op.
    git(repo, 'update-index', '--no-assume-unchanged', 'a.py', 'assume_clean.py')
    git(repo, 'update-index', '--no-skip-worktree', 'skip_present.py')
    git(repo, 'checkout', '-q', '--', 'a.py', 'skip_present.py')
    # Only absent `skip_absent.py` remains flagged: clean working tree and no deletion.
    absent_only = await load_review_bundle(repo, conversation_id='flags-2', persistent=True)
    assert absent_only.uncommitted.files == ()
    # Dual-flagged (`s`) present file is detected when edited.
    git(repo, 'update-index', '--assume-unchanged', 'skip_present.py')
    git(repo, 'update-index', '--skip-worktree', 'skip_present.py')
    (repo / 'skip_present.py').write_text('sp = 3\n')
    dual_bundle = await load_review_bundle(repo, conversation_id='flags-3', persistent=True)
    assert [f.path for f in dual_bundle.uncommitted.files] == ['skip_present.py']
    # Assume-unchanged only (no skip-worktree) and skip-worktree only (no assume-unchanged).
    git(repo, 'update-index', '--no-skip-worktree', 'skip_present.py', 'skip_absent.py')
    (repo / 'skip_absent.py').write_text('sa = 1\n')
    assume_only_bundle = await load_review_bundle(repo, conversation_id='flags-4', persistent=True)
    assert [f.path for f in assume_only_bundle.uncommitted.files] == ['skip_present.py']
    git(repo, 'update-index', '--no-assume-unchanged', 'skip_present.py')
    git(repo, 'update-index', '--skip-worktree', 'skip_present.py')
    skip_only_bundle = await load_review_bundle(repo, conversation_id='flags-5', persistent=True)
    assert [f.path for f in skip_only_bundle.uncommitted.files] == ['skip_present.py']


async def test_snapshot_size_budget_caps_tracked_files_and_total_bytes(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Modified tracked files past the per-file cap and files past the total snapshot budget become placeholders."""
    # Per-file cap on a modified tracked file.
    big_tracked = 'TRACKED_BIG_' * 20 + '\n'
    (repo / 'a.py').write_text(big_tracked)
    tracked_oid = git(repo, 'hash-object', 'a.py').strip()

    # Multiple small untracked files under per-file cap that exceed the total byte budget.
    (repo / 'u1.txt').write_text('1' * 40 + '\n')
    (repo / 'u2.txt').write_text('2' * 40 + '\n')
    (repo / 'u3.txt').write_text('3' * 40 + '\n')
    u3_oid = git(repo, 'hash-object', 'u3.txt').strip()

    monkeypatch.setattr(module, 'MAX_UNTRACKED_BYTES', 64)
    monkeypatch.setattr(module, 'MAX_SNAPSHOT_BYTES', 90)
    bundle = await load_review_bundle(repo, conversation_id='budget-1', persistent=True)
    by_path = {f.path: f for f in bundle.uncommitted.files}

    assert by_path['a.py'].note == 'Too large to diff.' and by_path['a.py'].hides_content
    assert by_path['u1.txt'].lines and not by_path['u1.txt'].hides_content
    assert by_path['u2.txt'].lines and not by_path['u2.txt'].hides_content
    assert by_path['u3.txt'].note == 'Too large to diff.' and by_path['u3.txt'].hides_content

    for raw_oid in (tracked_oid, u3_oid):
        check = subprocess.run(['git', '-C', str(repo), 'cat-file', '-e', raw_oid], capture_output=True, check=False)
        assert check.returncode != 0


async def test_stat_dirty_unchanged_oversized_tracked_file_is_not_flagged(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Touching a tracked file past the byte cap without changing content does not produce a `Too large` row."""
    big = repo / 'big.bin'
    big.write_bytes(b'X' * 200)
    git(repo, 'add', 'big.bin')
    git(repo, 'commit', '-q', '-m', 'add big tracked file')

    st = big.stat()
    os.utime(big, (st.st_atime + 5, st.st_mtime + 5))

    monkeypatch.setattr(module, 'MAX_UNTRACKED_BYTES', 64)
    bundle = await load_review_bundle(repo, conversation_id='stat-big-1', persistent=True)
    assert bundle.uncommitted.files == ()
    assert bundle.all.files == ()

    # Checkpointing and touching mtime again keeps `since_review` clean too.
    await save_checkpoint(repo, conversation_id='stat-big-1', persistent=True, tree_oid=bundle.snapshot_oid)
    os.utime(big, (st.st_atime + 10, st.st_mtime + 10))
    after_touch = await load_review_bundle(repo, conversation_id='stat-big-1', persistent=True)
    assert after_touch.uncommitted.files == ()
    assert after_touch.since_review.files == ()

    # A real edit to the oversized tracked file is still capped as `Too large to diff.`.
    big.write_bytes(b'Y' * 200)
    edited = await load_review_bundle(repo, conversation_id='stat-big-1', persistent=True)
    assert [(f.path, f.note, f.hides_content) for f in edited.uncommitted.files] == [
        ('big.bin', 'Too large to diff.', True)
    ]

    # Stat-dirty unchanged tracked files do not consume `MAX_SNAPSHOT_BYTES` ahead of a real edit.
    big.write_bytes(b'X' * 200)
    pad = repo / 'a_pad.bin'
    pad.write_bytes(b'P' * 35)
    git(repo, 'add', 'a_pad.bin')
    git(repo, 'commit', '-q', '-m', 'add pad')
    pad_st = pad.stat()
    os.utime(pad, (pad_st.st_atime + 5, pad_st.st_mtime + 5))
    (repo / 'z_real.txt').write_text('small edit\n')
    monkeypatch.setattr(module, 'MAX_SNAPSHOT_BYTES', 40)
    budgeted = await load_review_bundle(repo, conversation_id='stat-big-2', persistent=True)
    assert [(f.path, f.hides_content) for f in budgeted.uncommitted.files] == [('z_real.txt', False)]


async def test_isolated_diffs_ignore_replacement_refs(repo: Path) -> None:
    """`refs/replace/` blob substitutions do not alter isolated `/diffs` output."""
    (repo / 'a.py').write_text('def a():\n    return 2\n')
    fake = (
        subprocess.run(
            ['git', '-C', str(repo), 'hash-object', '-w', '--stdin'],
            input=b'def a():\n    return 999\n',
            capture_output=True,
            check=True,
        )
        .stdout.decode()
        .strip()
    )
    head_blob = git(repo, 'rev-parse', 'HEAD:a.py').strip()
    git(repo, 'replace', head_blob, fake)

    bundle = await load_review_bundle(repo, conversation_id='replace-1', persistent=True)
    [changed] = bundle.uncommitted.files
    assert any(e.kind == 'remove' and 'return 1' in e.text for e in changed.lines)
    assert not any('return 999' in e.text for e in changed.lines)


async def test_head_gitattributes_keeps_filter_protection_when_worktree_lifts_it(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Removing a filter in working-tree `.gitattributes` does not expose `HEAD`-filtered plaintext into `.git/objects`."""
    (repo / '.gitattributes').write_text('*.enc filter=crypt\n')
    git(repo, 'config', 'filter.crypt.clean', 'tr a-z A-Z')
    (repo / 'secret.enc').write_text('initial\n')
    git(repo, 'add', '.gitattributes', 'secret.enc')
    git(repo, 'commit', '-q', '-m', 'add filter')

    # Attacker lifts filter in working tree and edits secret.enc.
    (repo / '.gitattributes').write_text('*.enc -filter\n')
    (repo / 'secret.enc').write_text('top_secret_plaintext\n')
    raw_oid = git(repo, 'hash-object', '--no-filters', 'secret.enc').strip()

    bundle = await load_review_bundle(repo, conversation_id='lift-1', persistent=True)
    by_path = {f.path: f for f in bundle.uncommitted.files}
    assert by_path['secret.enc'].note == 'Filtered file, not diffed.'
    assert by_path['secret.enc'].hides_content
    check = subprocess.run(['git', '-C', str(repo), 'cat-file', '-e', raw_oid], capture_output=True, check=False)
    assert check.returncode != 0

    # On Git < 2.40 where `check-attr --source=HEAD` is unsupported, fail closed and keep raw bytes out of `.git/objects`.
    real_run_git = git_diff.run_git

    async def old_git_no_source(
        workspace: Path,
        *args: str,
        input: bytes | None = None,
        index: Path | None = None,
        timeout: float | None = None,
        isolated: bool = False,
    ) -> bytes:
        if args and args[0] == 'check-attr' and '--source=HEAD' in args:
            raise GitError("error: unknown option `source'")
        return await real_run_git(workspace, *args, input=input, index=index, timeout=timeout, isolated=isolated)

    with monkeypatch.context() as mp:
        mp.setattr(git_diff, 'run_git', old_git_no_source)
        old_bundle = await load_review_bundle(repo, conversation_id='lift-old-git', persistent=True)
        git(repo, 'checkout', '--', '.gitattributes')
        (repo / '.gitignore').write_text('vendor/\n')
        vendor = repo / 'vendor' / 'x'
        vendor.mkdir(parents=True)
        (vendor / '.gitattributes').write_text('*.enc -filter\n')
        (repo / 'ordinary.txt').write_text('plain text')
        ordinary = await load_review_bundle(repo, conversation_id='ordinary', persistent=True)
        files = {f.path: f for f in ordinary.uncommitted.files}
        assert not files['ordinary.txt'].hides_content
        assert files['secret.enc'].hides_content
    old_by_path = {f.path: f for f in old_bundle.uncommitted.files}
    assert old_by_path['secret.enc'].note == 'Filtered file, not diffed.'
    assert old_by_path['secret.enc'].hides_content
    check_old = subprocess.run(['git', '-C', str(repo), 'cat-file', '-e', raw_oid], capture_output=True, check=False)
    assert check_old.returncode != 0

    # Working-tree `check-attr` failures (not `--source=HEAD`) still surface as `ReviewError`.
    async def broken_worktree_check_attr(
        workspace: Path,
        *args: str,
        input: bytes | None = None,
        index: Path | None = None,
        timeout: float | None = None,
        isolated: bool = False,
    ) -> bytes:
        if args and args[0] == 'check-attr' and '--source=HEAD' not in args:
            raise GitError('check-attr failed')
        return await real_run_git(workspace, *args, input=input, index=index, timeout=timeout, isolated=isolated)

    with monkeypatch.context() as mp:
        mp.setattr(git_diff, 'run_git', broken_worktree_check_attr)
        with pytest.raises(ReviewError, match='check-attr failed'):
            await load_review_bundle(repo, conversation_id='lift-err', persistent=True)


async def test_untracked_nested_repositories_shown_as_skipped_rows(repo: Path) -> None:
    """Non-ignored nested Git repos (with or without commits) appear as skipped rows with `hides_content=True`."""
    with_commit = repo / 'vendor' / 'with_commit'
    with_commit.mkdir(parents=True)
    git(with_commit, 'init', '-q', '-b', 'main')
    (with_commit / 'lib.py').write_text('x = 1\n')
    git(with_commit, 'add', 'lib.py')
    git(with_commit, 'commit', '-q', '-m', 'nested')

    without_commit = repo / 'vendor' / 'empty_clone'
    without_commit.mkdir(parents=True)
    git(without_commit, 'init', '-q', '-b', 'main')
    (without_commit / 'draft.py').write_text('y = 1\n')

    bundle = await load_review_bundle(repo, conversation_id='nested-1', persistent=True)
    for view in (bundle.uncommitted, bundle.all):
        by_path = {f.path: f for f in view.files}
        for name in ('vendor/with_commit', 'vendor/empty_clone'):
            assert name in by_path
            assert by_path[name].note == 'Nested repository, not diffed.'
            assert by_path[name].hides_content
            assert by_path[name].status == 'A'


async def test_a_failed_read_stops_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def broken(*args: object) -> None:
        raise OSError('read failed')

    monkeypatch.setattr(git_diff, '_read_into', broken)
    with pytest.raises(ExceptionGroup) as raised:
        await run_git_bounded(tmp_path, 'status', max_bytes=10)
    assert raised.group_contains(OSError, match='read failed')


async def test_a_repository_without_filter_config_snapshots(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No user or system config, so no filter drivers (such as Git LFS's) to disable."""
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', os.devnull)
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    (repo / 'a.py').write_text('def a():\n    return 2\n')
    bundle = await load_review_bundle(repo, conversation_id='plain-1', persistent=True)
    assert [f.path for f in bundle.uncommitted.files] == ['a.py']


async def test_ignored_attributes_do_not_lift_head_filter(repo: Path) -> None:
    (repo / '.gitattributes').write_text('*.enc filter=crypt\n')
    (repo / '.gitignore').write_text('sub/.gitattributes\n')
    git(repo, 'config', 'filter.crypt.clean', 'cat')
    git(repo, 'add', '.gitattributes', '.gitignore')
    git(repo, 'commit', '-q', '-m', 'configure filter')
    sub = repo / 'sub'
    sub.mkdir()
    (sub / '.gitattributes').write_text('*.enc -filter\n')
    (sub / 'sample.enc').write_text('test fixture')
    bundle = await load_review_bundle(repo, conversation_id='ignored-attrs', persistent=True)
    assert [(f.path, f.note) for f in bundle.uncommitted.files] == [('sub/sample.enc', 'Filtered file, not diffed.')]


async def test_dirty_file_removed_after_listing(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = repo / 'a.py'
    target.write_text('edited')
    original = git_diff.run_git

    async def remove_after_listing(
        workspace: Path,
        *args: str,
        input: bytes | None = None,
        index: Path | None = None,
        timeout: float | None = None,
        isolated: bool = False,
    ) -> bytes:
        result = await original(workspace, *args, input=input, index=index, timeout=timeout, isolated=isolated)
        if 'diff-files' in args:
            await to_thread.run_sync(target.unlink)
        return result

    monkeypatch.setattr(git_diff, 'run_git', remove_after_listing)
    bundle = await load_review_bundle(repo, conversation_id='vanished', persistent=True)
    assert [(f.path, f.status) for f in bundle.uncommitted.files] == [('a.py', 'D')]


async def test_conversion_check_skips_missing_and_nonregular_files(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = repo / 'a.py'
    other = repo / 'keep.py'
    for path in (target, other):
        os.utime(path, (1, 1))
    original = git_diff.run_git

    async def change_after_staging(
        workspace: Path,
        *args: str,
        input: bytes | None = None,
        index: Path | None = None,
        timeout: float | None = None,
        isolated: bool = False,
    ) -> bytes:
        result = await original(workspace, *args, input=input, index=index, timeout=timeout, isolated=isolated)
        if 'update-index' in args and '--add' in args:
            await to_thread.run_sync(target.unlink)
            await to_thread.run_sync(other.unlink)
            await to_thread.run_sync(other.mkdir)
        return result

    monkeypatch.setattr(git_diff, 'run_git', change_after_staging)
    bundle = await load_review_bundle(repo, conversation_id='changed-after-staging', persistent=True)
    assert not target.exists() and other.is_dir()
    assert bundle.uncommitted.files == ()


def test_cr_only_edit_without_final_newline() -> None:
    patch = '--- a/f\n+++ b/f\n@@ -1 +1 @@\n-old\n\\ No newline at end of file\n+old\r\n\\ No newline at end of file\n'
    rows, _ = parse_unified_diff(patch)
    assert [row.kind for row in rows if row.trailing_cr] == ['add']


async def test_oversized_replacement_is_not_read(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = repo / 'a.py'
    target.write_bytes(b'x' * 256)
    monkeypatch.setattr(module, 'MAX_COMPARISON_BYTES', 128)
    monkeypatch.setattr(module, 'MAX_UNTRACKED_BYTES', 64)
    original = Path.open

    def guard(path: Path, mode: str = 'r') -> object:
        assert path != target
        return original(path, mode)

    monkeypatch.setattr(Path, 'open', guard)
    bundle = await load_review_bundle(repo, conversation_id='large-replacement', persistent=True)
    assert bundle.uncommitted.files[0].note == 'Comparison limit reached; content change unknown.'


async def test_deleting_a_conversation_drops_its_ref_and_work_logs_without_diffs_or_compaction(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Core deletion drops the review ref and work logs, even in a removed worktree with those plugins unloaded."""
    worktree = tmp_path / 'wt'
    git(repo, 'worktree', 'add', '-q', '-b', 'wt', str(worktree))
    git(worktree, 'update-ref', checkpoint_ref('gone'), git(worktree, 'write-tree').strip())
    settings_database = tmp_path / 'config' / 'config.db'
    work_logs = settings_database.with_name(WORK_LOGS)
    log = Path(FileWorkLogStore(work_logs).locate('gone'))
    tasks = work_logs / hashlib.sha256(b'gone').hexdigest()
    tasks.mkdir(parents=True)
    log.touch()
    checkout = GitCheckout(repository=str(repo / '.git'), name='repo', root=str(worktree))
    await SqliteSessionStore(database=settings_database.with_name('sessions.db')).save(
        summary=ConversationSummary(id='gone', workspace=str(worktree), checkout=checkout),
        messages=[ModelRequest.user_text_prompt('hi'), ModelResponse(parts=[TextPart('hello')])],
    )
    git(repo, 'worktree', 'remove', str(worktree))
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None, session_namer=False),
        store=SettingsStore(settings_database),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        headless=True,
    )
    await shell.loader.load_all()
    fire = shell.loader.fire
    heard: list[bool] = []

    async def record(event: HostEvent) -> None:
        heard.append(await to_thread.run_sync(lambda: log.exists() and tasks.exists()))
        await fire(event)

    monkeypatch.setattr(shell.loader, 'fire', record)
    try:
        await shell.sessions.delete('gone')
    finally:
        await shell.close('exit')
    assert git(repo, 'for-each-ref', checkpoint_ref('gone')) == ''
    assert heard == [True]
    assert not log.exists() and not tasks.exists()
