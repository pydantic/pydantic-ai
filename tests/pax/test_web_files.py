"""The composer's `@` picker: a session folder's files, matched as the user types after `@`."""

import subprocess
import sys
from pathlib import Path
from threading import Event
from unittest.mock import AsyncMock, Mock

import anyio
import pytest
from anyio.from_thread import start_blocking_portal

from pydantic_ai_pax.builtin_plugins.web import files
from pydantic_ai_pax.builtin_plugins.web.files import WorkspaceFiles, best, list_paths
from pydantic_ai_pax.builtin_plugins.web.protocol import CompletionInfo
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.conftest import NativeCli

from .test_web_sessions import Fleet


def write(folder: Path, *names: str) -> None:
    for name in names:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)


def test_a_session_route_finds_files_in_its_git_folder(tmp_path: Path) -> None:
    with start_blocking_portal() as portal:
        fleet = Fleet(root=tmp_path, portal=portal, agents={})
        try:
            check_routes(fleet)
        finally:
            fleet.exit()


def check_routes(fleet: Fleet) -> None:
    repo = fleet.folder('repo')
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    write(repo, 'README.md', 'src/package/module.py', 'src/other.py', 'build.log', '.gitignore')
    (repo / '.gitignore').write_text('*.log\n')
    conversation = fleet.new('repo')

    found = fleet.get(f'/api/sessions/{conversation}/files?q=READ').json()
    assert found[0] == {'text': '@README.md', 'start': 5, 'display': 'README.md', 'meta': None}
    nested = [CompletionInfo(**entry) for entry in fleet.get(f'/api/sessions/{conversation}/files?q=src/pa').json()]
    assert [entry.text for entry in nested] == ['@src/package/', '@src/package/module.py']
    assert (nested[0].display, nested[0].meta, nested[1].display, nested[1].meta) == (
        'package/',
        'src',
        'module.py',
        'src/package',
    )
    assert fleet.get(f'/api/sessions/{conversation}/files?q=build').json() == [], '.gitignore applies'
    assert fleet.get(f'/api/sessions/{conversation}/files?q=nope').json() == []
    assert fleet.get('/api/sessions/nope/files?q=READ').status_code == 404


def test_best_ranks_names_then_paths_then_scattered_letters() -> None:
    paths = (
        'docs/readme-extra.md',
        'README.md',
        'notes/old_readme.txt',
        'readers/a.py',
        'src/reader.py',
        'r/e/a/d.py',
        'unrelated.py',
        'readers/',
        'docs/',
    )
    assert best(paths, 'READ') == [
        'readers/',
        'README.md',
        'readers/a.py',
        'src/reader.py',
        'docs/readme-extra.md',
        'notes/old_readme.txt',
        'unrelated.py',
        'r/e/a/d.py',
    ]
    assert best(paths, 'readers/') == ['readers/a.py'], 'a folder typed in full offers what it holds'
    assert best(paths, 'readme.md')[:2] == ['README.md', 'docs/readme-extra.md'], 'a file typed in full comes first'
    assert best(('readme.mdown', 'docs/readme.md', 'readme.md'), 'readme.md')[0] == 'readme.md', (
        'before longer or deeper'
    )
    assert best(paths, '')[:4] == ['docs/', 'readers/', 'README.md', 'unrelated.py'], 'the top level first'
    assert best(tuple(f'file{n}.py' for n in range(100)), 'file') == [f'file{n}.py' for n in range(50)]


async def test_a_folder_outside_git_is_walked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(tmp_path.parent))  # Even inside a checkout.
    write(tmp_path, 'README.md', '.env', 'src/app.py', '.git/config', '.venv/lib.py', 'web/node_modules/x.js')
    assert await list_paths(tmp_path) == ('.env', 'README.md', 'src/app.py', 'src/')
    monkeypatch.setenv('PATH', '')  # No Git at all.
    assert await list_paths(tmp_path) == ('.env', 'README.md', 'src/app.py', 'src/')
    monkeypatch.setattr(files, 'FILE_LIMIT', 2)
    assert await list_paths(tmp_path) == ('.env', 'README.md')


async def test_a_git_listing_is_sorted_and_capped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    write(tmp_path, 'a.py', 'b.py', 'c.py', 'big/d.py')
    assert await list_paths(tmp_path) == ('a.py', 'b.py', 'big/d.py', 'c.py', 'big/')
    monkeypatch.setattr(files, 'FILE_LIMIT', 2)
    assert await list_paths(tmp_path) == ('a.py', 'b.py')


@pytest.mark.skipif(sys.platform == 'win32', reason='the endless `git` is a shell script')
async def test_git_is_stopped_at_the_file_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A `git` that would list files forever is stopped once `FILE_LIMIT` are read, not read to the end."""
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    git = bin_dir / 'git'
    git.write_text('#!/bin/sh\ni=0\nwhile :; do printf \'f%d\\000\' "$i"; i=$((i+1)); done\n')
    git.chmod(0o755)
    monkeypatch.setenv('PATH', str(bin_dir))
    monkeypatch.setattr(files, 'FILE_LIMIT', 3)
    with anyio.fail_after(10):
        assert await list_paths(tmp_path) == ('f0', 'f1', 'f2')


async def test_a_listing_is_reused_until_it_goes_stale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    finder = WorkspaceFiles()
    write(tmp_path, 'first.py')
    assert [entry.text for entry in await finder.find(tmp_path, 'py')] == ['@first.py']
    write(tmp_path, 'second.py')
    assert [entry.text for entry in await finder.find(tmp_path, 'py')] == ['@first.py']
    monkeypatch.setattr(files, 'FRESH_FOR', -1)
    assert [entry.text for entry in await finder.find(tmp_path, 'py')] == ['@first.py', '@second.py']


async def test_git_listing_uses_resolved_executable(
    native_cli: Path, threaded_cli: NativeCli, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = native_cli.parent / 'workspace'
    write(workspace, 'README.md')
    monkeypatch.setattr(files, 'native_executable', threaded_cli)
    run = AsyncMock(side_effect=FileNotFoundError)
    monkeypatch.setattr(files.anyio, 'open_process', run)
    assert await list_paths(workspace) == ('README.md',)
    assert run.call_args.args[0] == [
        str(native_cli / 'git.exe'),
        '-C',
        str(workspace),
        'ls-files',
        '--cached',
        '--others',
        '--exclude-standard',
        '-z',
    ]


async def test_listing_without_resolved_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write(tmp_path, 'README.md')
    monkeypatch.setattr(files, 'native_executable', Mock(side_effect=FileNotFoundError))
    run = AsyncMock(side_effect=AssertionError('Process must not start.'))
    monkeypatch.setattr(files.anyio, 'open_process', run)
    assert await list_paths(tmp_path) == ('README.md',)
    run.assert_not_called()


async def test_listing_cancellation_abandons_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started = anyio.Event()
    release = Event()
    worker_finished = Event()
    action_finished = anyio.Event()
    scopes: list[anyio.CancelScope] = []

    def resolve(program: str) -> str:
        anyio.from_thread.run_sync(started.set)
        try:
            release.wait(READINESS_WAIT_TIMEOUT)
            return program
        finally:
            worker_finished.set()

    async def read() -> None:
        with anyio.CancelScope() as scope:
            scopes.append(scope)
            await list_paths(tmp_path)
        action_finished.set()

    monkeypatch.setattr(files, 'native_executable', resolve)
    run = AsyncMock(side_effect=AssertionError('Process must not start.'))
    monkeypatch.setattr(files.anyio, 'open_process', run)
    try:
        async with anyio.create_task_group() as group:
            try:
                group.start_soon(read)
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await started.wait()
                scopes[0].cancel()
                await anyio.wait_all_tasks_blocked()
                assert action_finished.is_set()
                assert not worker_finished.is_set()
                run.assert_not_awaited()
            finally:
                release.set()
    finally:
        release.set()
        with anyio.CancelScope(shield=True):
            assert await anyio.to_thread.run_sync(worker_finished.wait, READINESS_WAIT_TIMEOUT)
