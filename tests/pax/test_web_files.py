"""The composer's `@` picker: a session folder's files, matched as the user types after `@`."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest
from anyio.from_thread import start_blocking_portal

from pydantic_ai_pax.builtin_plugins.web import files
from pydantic_ai_pax.builtin_plugins.web.files import WorkspaceFiles, best, list_paths
from pydantic_ai_pax.builtin_plugins.web.protocol import CompletionInfo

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


@pytest.mark.skipif(sys.platform == 'win32', reason='the fsmonitor probe is a POSIX shell script')
async def test_list_paths_ignores_core_fsmonitor(tmp_path: Path, isolated_git_config: None) -> None:
    repo = tmp_path / 'repo'
    repo.mkdir()
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    write(repo, 'README.md')
    marker = tmp_path / 'ran.log'
    probe = tmp_path / 'probe.sh'
    probe.write_text(f'#!/bin/sh\necho "$*" >> "{marker}"\nexit 0\n')
    probe.chmod(0o755)
    subprocess.run(['git', '-C', str(repo), 'config', 'core.fsmonitor', str(probe)], check=True)

    assert await list_paths(repo) == ('README.md',)
    assert not marker.exists(), f'list_paths triggered core.fsmonitor: {marker.read_text()}'


def test_best_ranks_a_path_holding_the_query_across_a_folder() -> None:
    assert best(('src/reader.py', 'unrelated.py'), 'c/rea') == ['src/reader.py']


async def test_stale_listings_and_idle_locks_are_let_go(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale folder's listing goes once another is read; fresh ones stay.

    Not a VCR test: what the picker keeps is local state, which no suggestion shows, with no provider request.
    """
    now = [0.0]
    monkeypatch.setattr(files, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    finder = WorkspaceFiles()
    first, second = tmp_path / 'first', tmp_path / 'second'
    write(first, 'a.py')
    write(second, 'b.py')
    third = tmp_path / 'third'
    write(third, 'c.py')
    await finder.find(first, 'py')
    now[0] = files.FRESH_FOR - 1
    await finder.find(second, 'py')
    assert list(finder._listings) == [first, second]  # pyright: ignore[reportPrivateUsage]
    now[0] = files.FRESH_FOR + 1
    await finder.find(third, 'py')
    assert list(finder._listings) == [second, third]  # pyright: ignore[reportPrivateUsage]
    assert not finder._reading  # pyright: ignore[reportPrivateUsage]
