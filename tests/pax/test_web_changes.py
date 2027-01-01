"""The Changes panel's data: a session's changed files from its own file tools, and from Git."""

import json
import os
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal

import anyio
import pytest
from anyio.from_thread import BlockingPortal

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.file_system import WRITE_FILE_KIND, EditFileCallPart, WriteFileCallPart
from pydantic_ai_pax.builtin_plugins.web import changes as changes_module
from pydantic_ai_pax.builtin_plugins.web.changes import Changes, ChangeScope, session_changes
from pydantic_ai_pax.runtime import git_diff as git_diff_module
from pydantic_ai_pax.runtime.session import STEERING

from .test_web_sessions import MakeFleet, make_fleet as make_fleet

Call = tuple[type[ToolCallPart[object]], str, dict[str, object]]
"""The part a call is made of, the tool's name, and its arguments."""


class History:
    """A session's history, built a turn at a time, each call given its own ID."""

    def __init__(self) -> None:
        self.messages: list[ModelMessage] = []
        self._ids = count()

    def turn(
        self,
        prompt: str,
        *calls: Call,
        steering: bool | str = False,
        outcome: Literal['success', 'failed', 'denied', 'interrupted', 'retried'] = 'success',
        at: datetime | None = None,
    ) -> None:
        metadata = {steering if isinstance(steering, str) else STEERING: True} if steering else None
        prompt_part = UserPromptPart(prompt, timestamp=at or datetime.now(UTC))
        self.messages.append(ModelRequest(parts=[prompt_part], metadata=metadata))
        for part, name, args in calls:
            call_id = f'call{next(self._ids)}'
            self.messages.append(ModelResponse(parts=[part(name, args, call_id)]))
            self.messages.append(ModelRequest(parts=[ToolReturnPart(name, 'done', call_id, outcome=outcome)]))


def write(path: str, content: str) -> Call:
    return WriteFileCallPart, 'write_file', {'path': path, 'content': content}


def edit(path: str, old: str, new: str) -> Call:
    return EditFileCallPart, 'edit_file', {'path': path, 'old_text': old, 'new_text': new}


def listed(found: Changes) -> list[tuple[str, str, int, int]]:
    return [(change.path, change.status, change.added, change.removed) for change in found.files]


def git(repo: Path, *args: str) -> str:
    command = ['git', '-C', str(repo), '-c', 'user.name=Test', '-c', 'user.email=test@example.com', *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Iterator[Path]:
    """A Git repository on `main` with one commit of `a.py` and `b.py`."""
    root = tmp_path / 'repo'
    root.mkdir()
    git(root, 'init', '-q', '-b', 'main')
    (root / 'a.py').write_text('def a():\n    return 1\n')
    (root / 'b.py').write_text('def b():\n    return 2\n')
    git(root, 'add', '.')
    git(root, 'commit', '-q', '-m', 'start')
    yield root


A1 = 'def hello():\n    return "a"\n'
A2 = 'def hello():\n    """Say hello."""\n    return "a"\n'
B1 = 'def hello():\n    return "b"\n'
C1 = 'def hello():\n    return "c"\n'


async def test_last_turn_and_session_from_the_file_tools(tmp_path: Path) -> None:
    """The issue's repro: two turns, with `a.py` written then edited; each file shows one net diff."""
    history = History()
    history.turn('create a.py and b.py', write('a.py', A1), write('b.py', B1))
    history.turn(
        'docstring a.py, and create c.py', edit('a.py', '():\n', '():\n    """Say hello."""\n'), write('c.py', C1)
    )
    for name, text in (('a.py', A2), ('b.py', B1), ('c.py', C1)):
        (tmp_path / name).write_text(text)

    session = await session_changes(history.messages, tmp_path, scope='session')
    assert listed(session) == [('a.py', 'A', 3, 0), ('b.py', 'A', 2, 0), ('c.py', 'A', 2, 0)]
    assert session.files[0].diff.diff == '@@ -0,0 +1,3 @@\n+def hello():\n+    """Say hello."""\n+    return "a"'

    turn = await session_changes(history.messages, tmp_path, scope='turn')
    assert listed(turn) == [('a.py', 'M', 1, 0), ('c.py', 'A', 2, 0)]
    assert turn.files[0].diff.diff == '@@ -1,2 +1,3 @@\n def hello():\n+    """Say hello."""\n     return "a"'


async def test_a_change_to_the_final_newline_alone_shows(tmp_path: Path) -> None:
    (tmp_path / 'a.py').write_text('x = 1')
    history = History()
    history.turn('one', edit('a.py', 'x = 1\n', 'x = 1'))
    [change] = (await session_changes(history.messages, tmp_path, scope='session')).files
    assert (change.status, change.added, change.removed) == ('M', 1, 1)
    assert change.diff.diff.startswith('@@ ')
    assert change.diff.diff.endswith('-x = 1\n+x = 1\n\\ No newline at end of file')


@pytest.mark.parametrize(
    ('old', 'new', 'rows'),
    [
        pytest.param('x = 1\x0cy = 2\n', 'x = 1\x0cy = 3\n', ['-x = 1\x0cy = 2', '+x = 1\x0cy = 3'], id='changed'),
        pytest.param('a\x0cb\n', 'a\nb\n', ['-a\x0cb', '+a', '+b'], id='split'),
        pytest.param('a\x0c-b\n', 'a\x0c-c\n', ['-a\x0c-b', '+a\x0c-c'], id='signs'),
    ],
)
async def test_a_file_diff_splits_at_line_feeds(tmp_path: Path, old: str, new: str, rows: list[str]) -> None:
    (tmp_path / 'a.py').write_text(new)
    history = History()
    history.turn('one', edit('a.py', old, new))
    [change] = (await session_changes(history.messages, tmp_path, scope='session')).files
    hunk, *body = change.diff.diff.split('\n')
    assert hunk.startswith('@@ ')
    assert body == rows
    assert (change.added, change.removed) == (len(rows) - 1, 1)


async def test_edits_of_a_file_the_session_did_not_create_are_undone_from_the_disk(tmp_path: Path) -> None:
    (tmp_path / 'main.py').write_text('x = 3\ny = 4\n')
    history = History()
    history.turn('one', edit('main.py', 'x = 1', 'x = 2'))
    history.turn('steer', edit('main.py', 'x = 2', 'x = 3'), steering=True)
    history.turn('two', edit('main.py', 'y = 1', 'y = 4'))
    history.turn('failed', edit('main.py', 'y = 4', 'y = 5'), outcome='retried')

    session = await session_changes(history.messages, tmp_path, scope='session')
    assert listed(session) == [('main.py', 'M', 2, 2)]
    assert session.files[0].diff.diff.startswith('@@ ')
    assert '-x = 1\n-y = 1\n+x = 3\n+y = 4' in session.files[0].diff.diff

    # The last turn holds the failed edit alone, which changed nothing.
    assert listed(await session_changes(history.messages, tmp_path, scope='turn')) == []


@pytest.mark.parametrize('steering', [True, 'clai2_steering'], ids=['pax', 'saved-before-pax'])
async def test_replacements_and_steering_stay_in_their_turn(tmp_path: Path, steering: bool | str) -> None:
    (tmp_path / 'main.py').write_text('x = 3\ny = 4\n')
    history = History()
    history.turn('one', edit('main.py', 'x = 1', 'x = 2'))
    replacements = [{'old_text': 'x = 2', 'new_text': 'x = 3'}, {'old_text': 'y = 1', 'new_text': 'y = 4'}]
    history.turn('two', (EditFileCallPart, 'edit_file', {'path': 'main.py', 'replacements': replacements}))
    history.turn('more', steering=steering)

    assert listed(await session_changes(history.messages, tmp_path, scope='turn')) == [('main.py', 'M', 2, 2)]


async def test_a_file_whose_earlier_content_is_unknown_is_listed_without_a_diff(tmp_path: Path) -> None:
    (tmp_path / 'edited.py').write_text('changed elsewhere\n')
    (tmp_path / 'rewritten.py').write_text('whole\n')
    history = History()
    history.turn(
        'one',
        edit('edited.py', 'a = 1', 'a = 2'),
        edit('rewritten.py', 'a', 'b'),
        write('rewritten.py', 'whole\n'),
        edit('removed.py', 'a = 1', 'a = 2'),
    )

    found = await session_changes(history.messages, tmp_path, scope='session')
    assert listed(found) == [('edited.py', 'M', 0, 0), ('removed.py', 'D', 0, 0), ('rewritten.py', 'M', 0, 0)]
    assert {change.note for change in found.files} == {
        'Its content before these changes is not known, so it has no diff.'
    }


async def test_the_last_commit_is_the_start_the_calls_cannot_give(repo: Path) -> None:
    """A tracked file the session rewrote whole, or edited by deleting text, diffs against its last commit."""
    (repo / 'a.py').write_text('def a():\n    return 100\n')
    (repo / 'b.py').write_text('def b():\n')
    (repo / 'c.py').write_text('changed outside the session\n')
    git(repo, 'add', 'c.py')
    git(repo, 'commit', '-q', '-m', 'c')
    (repo / 'c.py').write_text('changed again\n')
    history = History()
    history.turn(
        'one',
        write('a.py', 'def a():\n    return 100\n'),
        edit('b.py', '    return 2\n', ''),
        edit('c.py', 'changed outside', 'changed inside'),
    )

    found = await session_changes(history.messages, repo, scope='session')
    assert listed(found) == [('a.py', 'M', 1, 1), ('b.py', 'M', 0, 1), ('c.py', 'M', 0, 0)]
    assert found.files[2].note == 'Its content before these changes is not known, so it has no diff.'


async def test_files_the_session_created_stay_created_once_committed(repo: Path) -> None:
    (repo / 'docs').mkdir()
    (repo / 'docs' / 'index.md').write_text('# Docs\n')
    (repo / 'new.py').write_text('new = 1\n')
    (repo / 'with space.py').write_text('space = 1\n')
    (repo / 'b.py').write_bytes(b'\0binary now')
    git(repo, 'add', 'docs', 'new.py')
    git(repo, 'commit', '-q', '-m', 'the session committed new.py')
    history = History()
    history.turn(
        'one',
        write('new.py', 'new = 1\n'),
        write('with space.py', 'space = 1\n'),
        write('docs', ''),
        write('b.py', 'b'),
        write('image.bin', '\0'),
    )
    (repo / 'image.bin').write_bytes(b'\0')
    git(repo, 'add', 'image.bin')
    git(repo, 'commit', '-q', '-m', 'the session committed image.bin')
    history.turn('two', write('line\nbreak.py', 'x = 1\n'))
    (repo / 'line\nbreak.py').write_text('x = 1\n')

    found = await session_changes(history.messages, repo, scope='session')
    assert listed(found) == [
        ('b.py', 'M', 0, 0),
        ('docs', 'A', 0, 0),
        ('image.bin', 'A', 0, 0),
        ('line\nbreak.py', 'A', 1, 0),
        ('new.py', 'A', 1, 0),
        ('with space.py', 'A', 1, 0),
    ]


async def test_deleted_large_binary_and_outside_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / 'work'
    workspace.mkdir()
    (workspace / 'big.txt').write_text('x' * 2000)
    (workspace / 'image.bin').write_bytes(b'\0\1')
    (workspace / 'folder').mkdir()
    (tmp_path / 'outside.py').write_text('out = 2\n')
    (workspace / 'long.py').write_text('\n'.join(f'line {n}' for n in range(30)))
    history = History()
    history.turn(
        'one',
        write('gone.py', 'a = 1\n'),
        write('temporary.py', 'a = 1\n'),
        write('big.txt', 'x'),
        write('image.bin', ''),
        write('folder', ''),
        write('../outside.py', 'out = 1\n'),
        write('long.py', ''),
        (WriteFileCallPart, 'write_file', {'path': 1, 'content': ''}),
        (EditFileCallPart, 'edit_file', {'path': 'x.py', 'replacements': ['no']}),
        (EditFileCallPart, 'edit_file', {'path': 'x.py', 'new_text': 'missing old_text'}),
        # Another tool that happens to be called `write_file`, such as a sandbox's, is not the file system's.
        (ToolCallPart, 'write_file', {'path': 'x.py', 'content': ''}),
    )
    history.turn('two', edit('gone.py', 'a = 1', 'a = 2'), edit('../outside.py', 'out = 1', 'out = 2'))
    monkeypatch.setattr(changes_module, 'MAX_FILE_BYTES', 1000)
    monkeypatch.setattr(changes_module, 'MAX_DIFF_CHARS', 100)

    session = await session_changes(history.messages, workspace, scope='session')
    by_path = {change.path: change for change in session.files}
    assert sorted(by_path) == sorted([str(tmp_path / 'outside.py'), 'big.txt', 'folder', 'image.bin', 'long.py'])
    assert (by_path['big.txt'].status, by_path['big.txt'].note) == ('A', 'Too large to diff.')
    assert by_path['image.bin'].note == 'Binary file.'
    assert by_path['folder'].note == 'Is a directory'
    assert by_path['long.py'].diff.truncated
    assert by_path['long.py'].added == 30
    assert len(by_path['long.py'].diff.diff) <= 100

    turn = await session_changes(history.messages, workspace, scope='turn')
    assert listed(turn) == [(str(tmp_path / 'outside.py'), 'M', 1, 1), ('gone.py', 'D', 0, 1)]


async def test_files_changed_outside_the_file_tools_are_listed_in_their_scope(repo: Path) -> None:
    """Files a shell command changed show, without a diff, in the turns since they changed; older ones stay out."""
    now = datetime.now(UTC)
    history = History()
    shell: Call = ToolCallPart, 'shell', {'command': 'echo x > new.txt; echo y >> a.py'}
    history.turn('one', shell, at=now - timedelta(hours=2))
    history.turn('two', shell, write('c.py', C1), at=now - timedelta(minutes=30))
    (repo / 'before.txt').write_text('untracked before the session\n')
    (repo / 'early.txt').write_text('x\n')
    for name, age in (('before.txt', timedelta(hours=3)), ('early.txt', timedelta(hours=1))):
        stamp = (now - age).timestamp()
        os.utime(repo / name, (stamp, stamp))
    (repo / 'new.txt').write_text('x\n')
    (repo / 'a.py').write_text('def a():\n    return 1\ny\n')
    (repo / 'c.py').write_text(C1)
    # A file the shell deleted is not seen here; it shows only in Uncommitted.
    (repo / 'b.py').unlink()

    turn = await session_changes(history.messages, repo, scope='turn')
    assert listed(turn) == [('a.py', 'M', 0, 0), ('c.py', 'A', 2, 0), ('new.txt', 'A', 0, 0)]
    note = 'Changed outside the file tools, as by a shell command, so it has no diff here; see Uncommitted.'
    assert turn.files[0].note == turn.files[2].note == note
    session = await session_changes(history.messages, repo, scope='session', diffs=False)
    assert [change.path for change in session.files] == ['a.py', 'c.py', 'early.txt', 'new.txt']
    assert (await session_changes([], repo, scope='session')).files == [], 'no turn, no scope to have changed in'

    fresh = repo.parent / 'fresh'
    fresh.mkdir()
    git(fresh, 'init', '-q')
    (fresh / 'new.txt').write_text('x\n')
    assert listed(await session_changes(history.messages, fresh, scope='turn')) == [('new.txt', 'A', 0, 0)]


async def test_uncommitted_matches_git_diff_head(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (repo / 'a.py').write_text('def a():\n    return 10\n')
    (repo / 'b.py').unlink()
    (repo / 'c.py').write_text('c = 1\n')
    (repo / 'logo.png').write_bytes(b'\0PNG')
    git(repo, 'add', 'c.py', 'logo.png')

    found = await session_changes([], repo, scope='uncommitted')
    numstat = [line.split('\t') for line in git(repo, 'diff', 'HEAD', '--numstat').splitlines()]
    assert [(path, str(added), str(removed)) for path, _, added, removed in listed(found)] == [
        (path, '0' if added == '-' else added, '0' if removed == '-' else removed) for added, removed, path in numstat
    ]
    assert listed(found) == [('a.py', 'M', 1, 1), ('b.py', 'D', 0, 2), ('c.py', 'A', 1, 0), ('logo.png', 'A', 0, 0)]
    assert found.files[0].diff.diff.startswith('--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,2 @@')
    assert found.files[1].diff.diff.startswith('--- a/b.py\n+++ /dev/null\n@@ -1,2 +0,0 @@')
    assert found.files[2].diff.diff.startswith('--- /dev/null\n+++ b/c.py\n')
    assert found.files[3].note == 'Binary file.'

    counted = await session_changes([], repo, scope='uncommitted', diffs=False)
    assert (listed(counted), {change.diff.diff for change in counted.files}) == (listed(found), {''})

    monkeypatch.setattr(changes_module, 'MAX_FILES', 3)
    capped = await session_changes([], repo, scope='uncommitted')
    assert ([change.path for change in capped.files], capped.omitted) == (['a.py', 'b.py', 'c.py'], 1)

    git(repo, 'config', 'diff.mnemonicPrefix', 'true')
    monkeypatch.setattr(changes_module, 'MAX_FILES', 300)
    mnemonic = await session_changes([], repo, scope='uncommitted')
    assert mnemonic.files[0].diff.diff.startswith('--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,2 @@')

    monkeypatch.setattr(git_diff_module, 'MAX_PATCH_BYTES', 8)
    byte_capped = await session_changes([], repo, scope='uncommitted')
    assert byte_capped.files[0].diff.truncated and byte_capped.files[0].note == 'Diff output exceeded size limit.'


async def test_uncommitted_lists_untracked_files_as_git_status_does(repo: Path) -> None:
    """New files Git does not track yet are added, as the git chip counts them; ignored ones stay out."""
    (repo / 'a.py').write_text('def a():\n    return 10\n')
    (repo / 'src').mkdir()
    (repo / 'src' / 'notes.txt').write_text('hello\n')
    (repo / 'src' / 'logo.png').write_bytes(b'\0PNG')
    (repo / '.gitignore').write_text('*.log\n')
    git(repo, 'add', '.gitignore')
    git(repo, 'commit', '-q', '-m', 'ignore logs')
    (repo / 'debug.log').write_text('ignored\n')
    index = (repo / '.git' / 'index').read_bytes()

    # From a folder inside the repository, as a session's workspace can be.
    found = await session_changes([], repo / 'src', scope='uncommitted')
    assert listed(found) == [('a.py', 'M', 1, 1), ('src/logo.png', 'A', 0, 0), ('src/notes.txt', 'A', 1, 0)]
    assert found.files[2].diff.diff == '--- /dev/null\n+++ b/src/notes.txt\n@@ -0,0 +1 @@\n+hello\n'
    assert found.files[1].note == 'Binary file.'
    status = git(repo, 'status', '--porcelain', '--untracked-files=all').splitlines()
    assert len(found.files) == len(status)

    counted = await session_changes([], repo, scope='uncommitted', diffs=False)
    assert listed(counted) == listed(found)
    assert git(repo, 'status', '--porcelain', '--untracked-files=all').splitlines() == status
    assert (repo / '.git' / 'index').read_bytes() == index, 'the real index is left alone'

    # With no index at all, every file on disk is compared with the last commit.
    (repo / '.git' / 'index').unlink()
    unindexed = await session_changes([], repo, scope='uncommitted', diffs=False)
    assert listed(unindexed) == listed(found)


async def test_branch_against_its_base(repo: Path) -> None:
    git(repo, 'switch', '-q', '-c', 'feature')
    (repo / 'feature.py').write_text('feature = 1\n')
    git(repo, 'add', '.')
    git(repo, 'commit', '-q', '-m', 'feature')
    (repo / 'a.py').write_text('def a():\n    return 10\n')

    found = await session_changes([], repo, scope='branch')
    assert (found.base, listed(found)) == ('main', [('a.py', 'M', 1, 1), ('feature.py', 'A', 1, 0)])

    # A clone's `origin/HEAD` names the base instead.
    git(repo, 'symbolic-ref', 'refs/remotes/origin/HEAD', 'refs/remotes/origin/trunk')
    assert (await session_changes([], repo, scope='branch')).base == 'main', 'origin/HEAD names no branch yet'
    git(repo, 'update-ref', 'refs/remotes/origin/trunk', 'main')
    assert (await session_changes([], repo, scope='branch')).base == 'origin/trunk'

    # A base with no history in common, as after a shallow clone, says why it cannot compare.
    empty_tree = git(repo, 'hash-object', '-t', 'tree', '/dev/null').strip()
    unrelated_commit = git(repo, 'commit-tree', empty_tree, '-m', 'unrelated').strip()
    git(repo, 'update-ref', 'refs/remotes/origin/trunk', unrelated_commit)
    unrelated = await session_changes([], repo, scope='branch')
    assert (unrelated.base, unrelated.note) == ('origin/trunk', 'Git could not compare: git merge-base failed')


async def test_git_scopes_pin_prefixes_disable_textconv_and_detect_racy_edits(repo: Path) -> None:
    """Web Changes pins `a/`/`b/` diff prefixes, skips configured textconv helpers, and catches same-second edits."""
    git(repo, 'config', 'diff.mnemonicPrefix', 'true')
    git(repo, 'config', 'diff.srcPrefix', 'old/')
    git(repo, 'config', 'diff.dstPrefix', 'new/')
    (repo / '.gitattributes').write_text('*.py diff=failconv\n')
    git(repo, 'config', 'diff.failconv.textconv', 'false')
    (repo / 'a.py').write_text('def a():\n    return 5\n')

    found = await session_changes([], repo, scope='uncommitted')
    a_web = next(file for file in found.files if file.path == 'a.py')
    assert '+    return 5' in a_web.diff.diff

    # Same-size edit with the exact mtime recorded in `.git/index` (racy git) is still detected.
    git(repo, 'add', '.gitattributes', 'a.py')
    git(repo, 'commit', '-q', '-m', 'pin a')
    st = (repo / '.git' / 'index').stat()
    (repo / 'a.py').write_text('def a():\n    return 6\n')
    os.utime(repo / 'a.py', ns=(st.st_atime_ns, st.st_mtime_ns))
    racy = await session_changes([], repo, scope='uncommitted')
    assert [file.path for file in racy.files] == ['a.py']


@pytest.mark.parametrize('scope', ['uncommitted', 'branch'])
async def test_git_scopes_say_why_they_show_nothing(tmp_path: Path, scope: ChangeScope) -> None:
    assert (await session_changes([], tmp_path, scope=scope)).note == 'This workspace is not in a Git repository.'
    git(tmp_path, 'init', '-q', '-b', 'trunk')
    assert (await session_changes([], tmp_path, scope=scope)).note == 'This repository has no commits yet.'


async def test_branch_without_a_base(repo: Path) -> None:
    git(repo, 'branch', '-q', '-m', 'trunk')
    found = await session_changes([], repo, scope='branch')
    assert found.note == 'No base branch found: neither origin/HEAD nor main or master.'


@pytest.mark.parametrize('scope', ['uncommitted', 'branch'])
async def test_git_scopes_without_git(repo: Path, monkeypatch: pytest.MonkeyPatch, scope: ChangeScope) -> None:
    monkeypatch.setenv('PATH', '')
    assert (await session_changes([], repo, scope=scope)).note == 'Git is not installed.'


async def test_a_written_file_counts_as_created_without_git(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With no Git to ask for the last commit, a file the session wrote whole counts as created."""
    monkeypatch.setenv('PATH', '')
    history = History()
    history.turn('one', write('a.py', 'def a():\n    return 1\n'))
    assert listed(await session_changes(history.messages, repo, scope='session')) == [('a.py', 'A', 2, 0)]


async def test_git_scopes_say_when_git_takes_too_long(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(changes_module, 'GIT_TIMEOUT', 0)
    note = (await session_changes([], repo, scope='uncommitted')).note
    assert note == 'Git could not compare: git rev-parse took longer than 0 seconds'


async def test_a_written_file_counts_as_created_when_git_takes_too_long(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last commit Git did not give in time is not used, as without Git."""
    monkeypatch.setattr(changes_module, 'GIT_TIMEOUT', 0)
    (repo / 'a.py').write_text('def a():\n    return 10\n')
    history = History()
    history.turn('one', write('a.py', 'def a():\n    return 10\n'))
    assert listed(await session_changes(history.messages, repo, scope='session')) == [('a.py', 'A', 2, 0)]


def test_changes_route(make_fleet: MakeFleet) -> None:
    """`GET /api/sessions/ID/changes` answers for a live session, and for the default one unprefixed."""
    fleet = make_fleet()
    conversation = fleet.new('work')
    workspace = fleet.folder('work')
    history = History()
    history.turn('create a.py', write('a.py', A1))
    fleet.portal.call(fleet.runtimes['work'].session.commit_messages, history.messages)
    (workspace / 'a.py').write_text(A1)

    response = fleet.get(f'/api/sessions/{conversation}/changes?scope=turn')
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body['scope'], [(file['path'], file['status']) for file in body['files']]) == ('turn', [('a.py', 'A')])
    assert fleet.get(f'/api/sessions/{conversation}/changes').json()['scope'] == 'session'
    [counted] = fleet.get(f'/api/sessions/{conversation}/changes?diffs=false').json()['files']
    assert (counted['path'], counted['status'], counted['added'], counted['diff']['diff']) == ('a.py', 'A', 0, '')
    assert fleet.get('/api/changes?scope=uncommitted').json()['note'] == 'This workspace is not in a Git repository.'
    assert fleet.get('/api/sessions/nope/changes').status_code == 404
    assert fleet.get(f'/api/sessions/{conversation}/changes?scope=everything').status_code == 422


def test_changes_route_counts_a_running_turns_writes(make_fleet: MakeFleet, tmp_path: Path) -> None:
    """While a turn runs, the session's scopes include the files its finished tool calls wrote."""
    events: list[anyio.Event] = []

    async def turn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if isinstance(messages[-1].parts[-1], UserPromptPart):
            arguments = json.dumps({'path': 'a.py', 'content': A1})
            yield {0: DeltaToolCall(name='write_file', json_args=arguments, tool_call_id='write')}
        else:
            asked, release = events
            asked.set()
            await release.wait()
            yield 'Done'

    def agents(portal: BlockingPortal) -> dict[str, Agent[None, str]]:
        events.extend(portal.call(anyio.Event) for _ in range(2))
        agent = Agent(FunctionModel(stream_function=turn))

        @agent.tool_plain(tool_kind=WRITE_FILE_KIND)
        def write_file(path: str, content: str) -> str:
            (tmp_path / 'work' / path).write_text(content)
            return f'Wrote {path}.'

        return {'work': agent}

    fleet = make_fleet(agents)
    conversation = fleet.new('work')
    asked, release = events
    assert fleet.post(f'/api/sessions/{conversation}/input', {'text': 'write a.py'}).status_code == 200
    fleet.portal.call(asked.wait)
    try:
        for scope in ('session', 'turn'):
            files = fleet.get(f'/api/sessions/{conversation}/changes?scope={scope}').json()['files']
            assert [(file['path'], file['status']) for file in files] == [('a.py', 'A')]
    finally:
        fleet.portal.call(release.set)


@pytest.mark.skipif(sys.platform == 'win32', reason='probe helpers and hooks are POSIX shell scripts')
@pytest.mark.parametrize('via_config', [False, True], ids=['default_hooks_dir', 'core_hooks_path'])
async def test_git_scopes_ignore_config_helpers_and_hooks(
    repo: Path, tmp_path: Path, isolated_git_config: None, via_config: bool
) -> None:
    """Changes panel Git calls do not run `core.fsmonitor`, `diff.*.textconv`, or `post-index-change` hooks."""
    marker = tmp_path / 'ran.log'
    probe = tmp_path / 'probe.sh'
    probe.write_text(f'#!/bin/sh\necho "$*" >> "{marker}"\nexit 0\n')
    probe.chmod(0o755)

    (repo / '.gitattributes').write_text('*.py diff=evil\n')
    (repo / 'a.py').write_text('def a():\n    return 2\n')
    (repo / 'new.py').write_text('x = 1\n')
    git(repo, 'config', 'core.fsmonitor', str(probe))
    git(repo, 'config', 'diff.evil.textconv', str(probe))
    if via_config:
        hooks_dir = tmp_path / 'hooks'
        hooks_dir.mkdir()
        git(repo, 'config', 'core.hooksPath', str(hooks_dir))
    else:
        hooks_dir = repo / '.git' / 'hooks'
    hook = hooks_dir / 'post-index-change'
    hook.write_text(f'#!/bin/sh\necho "post-index-change" >> "{marker}"\nexit 0\n')
    hook.chmod(0o755)

    messages = [ModelRequest(parts=[UserPromptPart('hi', timestamp=datetime(2020, 1, 1, tzinfo=UTC))])]
    for scope in ('uncommitted', 'branch', 'session'):
        await session_changes(messages, repo, scope=scope)
        assert not marker.exists(), f'session_changes({scope!r}) ran a helper or hook: {marker.read_text()}'


async def test_git_is_asked_only_for_what_a_session_scope_can_show(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without file tool calls there is no commit to read: only a turn's search for other changes runs Git.

    Not a VCR test: it counts local Git calls, with no provider request.
    """
    asked: list[str] = []
    git, run_git = changes_module.git, changes_module.run_git

    async def spy_git(
        workspace: Path,
        *args: str,
        input: bytes | None = None,
        index: Path | None = None,
        timeout: float | None = None,
    ) -> str:
        asked.append(args[0])
        return await git(workspace, *args, input=input, index=index, timeout=timeout)

    async def spy_run_git(
        workspace: Path, *args: str, input: bytes | None = None, timeout: float | None = None
    ) -> bytes:
        asked.append(args[0])
        return await run_git(workspace, *args, input=input, timeout=timeout)

    monkeypatch.setattr(changes_module, 'git', spy_git)
    monkeypatch.setattr(changes_module, 'run_git', spy_run_git)
    history = History()
    assert (await session_changes(history.messages, repo, scope='session')).files == []
    assert asked == []
    history.turn('just talk')
    assert (await session_changes(history.messages, repo, scope='session')).files == []
    assert asked == ['ls-files', 'diff']
    asked.clear()
    history.turn('write', write('a.py', 'def a():\n    return 1\n'))
    await session_changes(history.messages, repo, scope='session')
    assert asked == ['rev-parse', 'cat-file', 'ls-files', 'diff']


def test_windows_paths_are_shown_relative_to_their_workspace() -> None:
    """Not a VCR test: path handling is local, with no provider request, and a Windows workspace cannot be reached
    through `session_changes` on a POSIX test host.
    """
    shown = changes_module._shown_path  # pyright: ignore[reportPrivateUsage]
    workspace = PureWindowsPath('C:/Users/me/repo')
    assert shown(r'src\a.py', workspace) == 'src/a.py'
    assert shown(r'C:\Users\me\repo\src\..\b.py', workspace) == 'b.py'
    assert shown('c:/users/ME/repo/c.py', workspace) == 'c.py'
    assert shown(r'D:\elsewhere\d.py', workspace) == 'D:/elsewhere/d.py'
    assert shown('src/../../out.py', PurePosixPath('/repo')) == '/out.py'


@pytest.mark.parametrize(
    'flags',
    [('--assume-unchanged',), ('--skip-worktree',), ('--assume-unchanged', '--skip-worktree')],
    ids=['assume-unchanged', 'skip-worktree', 'both'],
)
async def test_git_update_index_flags_do_not_hide_edits_from_any_scope(repo: Path, flags: tuple[str, ...]) -> None:
    """Absent sparse paths keep `skip-worktree`, even under a file or a symlink loop; the real index is untouched."""
    for folder in ('sub', 'gone', 'loop'):
        (repo / folder).mkdir()
        (repo / folder / 'nested.py').write_text('x = 1\n')
    git(repo, 'add', 'sub/nested.py', 'gone/nested.py', 'loop/nested.py')
    git(repo, 'commit', '-q', '-m', 'add nested')
    git(repo, 'switch', '-q', '-c', 'feature')
    git(repo, 'update-index', '--skip-worktree', 'b.py', 'gone/nested.py', 'loop/nested.py')
    (repo / 'b.py').unlink()
    shutil.rmtree(repo / 'gone')
    (repo / 'gone').write_text('not a folder\n')
    shutil.rmtree(repo / 'loop')
    (repo / 'loop').symlink_to('loop')
    (repo / '.git' / 'info' / 'exclude').write_text('gone\nloop\n')

    history = History()
    history.turn('edit via shell', at=datetime.now(UTC) - timedelta(seconds=5))
    for flag in flags:
        git(repo, 'update-index', flag, 'a.py')
    (repo / 'a.py').write_text('def a():\n    return 999\n')
    index_before = (repo / '.git' / 'index').read_bytes()

    for scope in ('turn', 'session', 'uncommitted', 'branch'):
        found = await session_changes(history.messages, repo, scope=scope)
        assert found.note is None
        assert [change.path for change in found.files] == ['a.py'], f'{scope} missed flagged edit'

    sub_uncommitted = await session_changes(history.messages, repo / 'sub', scope='uncommitted')
    assert sub_uncommitted.note is None
    assert [change.path for change in sub_uncommitted.files] == ['a.py']
    assert (repo / '.git' / 'index').read_bytes() == index_before
