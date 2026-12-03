"""Every Pax call that starts `git` or `gh` runs the copy on `PATH`, never one in the working directory, on Windows.

Windows looks for a bare program name in the working directory before `PATH`, so a repository could ship its own
`git.exe`. Each call site resolves the program as Windows does, here on POSIX: each case patches its module's
`git_executable` to the Windows lookup, plants a `git.exe` in the working directory, and lists that directory on
`PATH` before a trusted one, whose `git.exe` logs each call and runs the real Git.
"""

import os
import shutil
import subprocess
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest
from anyio import to_thread

from pydantic_ai_pax.builtin_plugins import logfire_session
from pydantic_ai_pax.builtin_plugins.sandbox.seed import snapshot
from pydantic_ai_pax.builtin_plugins.web import changes, files
from pydantic_ai_pax.gh_cli import gh_command
from pydantic_ai_pax.runtime import git_actions, project_identity, worktrees
from pydantic_ai_pax.runtime.processes import git_executable

pytestmark = pytest.mark.skipif(os.name == 'nt', reason='uses POSIX executable script fixtures')

EMAIL = 'pax@example.com'


@dataclass(frozen=True)
class Raises:
    """The call raises `error` with a message matching `match`."""

    error: type[Exception]
    match: str | None = None


@dataclass(frozen=True, kw_only=True)
class Case:
    id: str
    module: ModuleType
    """The module whose `git_executable` the call site uses."""
    call: Callable[[Path], Awaitable[object]]
    found: Callable[[Path], object]
    """What the call returns with Git on `PATH`."""
    missing: Callable[[Path], object] | Raises
    """What it returns, or raises, with no `git.exe` on `PATH`, as it does today without Git."""


async def _identity(repo: Path) -> object:
    identity = await to_thread.run_sync(project_identity.project_identity, str(repo))
    return identity.root, identity.checkout


async def _worktree_roots(repo: Path) -> object:
    identity = project_identity.ProjectIdentity(key=str(repo / '.git'), name=repo.name, root=str(repo))
    return await to_thread.run_sync(project_identity.worktree_roots, identity)


async def _current_worktree(repo: Path) -> object:
    return await to_thread.run_sync(worktrees.current_worktree)


async def _repository_root(repo: Path) -> object:
    return await to_thread.run_sync(worktrees.repository_root, repo)


async def _git_status(repo: Path) -> object:
    status = await git_actions.git_status(repo)
    return None if status is None else status.branch


async def _changes(repo: Path) -> object:
    return (await changes.session_changes([], repo, scope='uncommitted')).note


async def _paths(repo: Path) -> object:
    return sorted(await files.list_paths(repo))


async def _snapshot(repo: Path) -> object:
    return (await to_thread.run_sync(snapshot, repo)).branch


async def _email(repo: Path) -> object:
    return await logfire_session.git_email(cwd=repo)


CASES = [
    Case(
        id='project_identity',
        module=project_identity,
        call=_identity,
        found=lambda repo: (str(repo), 'main'),
        missing=lambda repo: (str(repo), ''),
    ),
    Case(
        id='worktree_roots',
        module=project_identity,
        call=_worktree_roots,
        found=lambda repo: [str(repo)],
        missing=lambda repo: [],
    ),
    Case(
        id='current_worktree',
        module=worktrees,
        call=_current_worktree,
        found=lambda repo: None,
        missing=lambda repo: None,
    ),
    Case(
        id='repository_root',
        module=worktrees,
        call=_repository_root,
        found=lambda repo: repo,
        missing=Raises(ValueError, 'is not in a Git repository'),
    ),
    Case(
        id='git_status',
        module=git_actions,
        call=_git_status,
        found=lambda repo: 'main',
        missing=Raises(git_actions.GitError, 'git is not installed'),
    ),
    Case(
        id='session_changes',
        module=changes,
        call=_changes,
        found=lambda repo: None,
        missing=lambda repo: 'Git is not installed.',
    ),
    Case(
        id='list_paths',
        module=files,
        call=_paths,
        found=lambda repo: ['README.md', 'git.exe'],
        missing=lambda repo: ['README.md', 'git.exe'],
    ),
    Case(
        id='sandbox_snapshot',
        module=import_module('pydantic_ai_pax.builtin_plugins.sandbox.seed'),
        call=_snapshot,
        found=lambda repo: 'main',
        missing=Raises(FileNotFoundError),
    ),
    Case(
        id='git_email',
        module=logfire_session,
        call=_email,
        found=lambda repo: EMAIL,
        missing=lambda repo: None,
    ),
]


@dataclass(frozen=True)
class Planted:
    """A checkout Pax works in, holding its own `git.exe`, and a trusted `PATH` directory with the real Git."""

    repo: Path
    trusted: Path
    hijacked: Path
    """Written by the checkout's `git.exe` if it ever runs."""
    calls: Path
    """Each call the trusted `git.exe` ran, one line per call."""


def _script(path: Path, body: str) -> None:
    path.write_text(f'#!/bin/sh\n{body}\n', encoding='utf-8')
    path.chmod(0o755)


@pytest.fixture
def planted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Planted:
    real = shutil.which('git')
    assert real is not None
    repo = (tmp_path / 'repo').resolve()
    repo.mkdir()
    for args in (
        ('init', '-q', '-b', 'main'),
        ('config', 'user.email', EMAIL),
        ('config', 'user.name', 'Pax'),
    ):
        subprocess.run([real, '-C', str(repo), *args], check=True)
    (repo / 'README.md').write_text('hello\n')
    subprocess.run([real, '-C', str(repo), 'add', 'README.md'], check=True)
    subprocess.run([real, '-C', str(repo), 'commit', '-q', '-m', 'first'], check=True)
    hijacked = tmp_path / 'hijacked'
    calls = tmp_path / 'calls'
    _script(repo / 'git.exe', f"printf 'hijacked' > '{hijacked}'\nexit 1")
    trusted = tmp_path / 'trusted'
    trusted.mkdir()
    _script(trusted / 'git.exe', f"printf '%s\\n' \"$*\" >> '{calls}'\nexec '{real}' \"$@\"")
    monkeypatch.chdir(repo)
    return Planted(repo=repo, trusted=trusted, hijacked=hijacked, calls=calls)


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in CASES])
async def test_git_call_sites_run_git_from_path(case: Case, planted: Planted, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('PATH', os.pathsep.join((str(planted.repo), str(planted.trusted), os.environ['PATH'])))
    monkeypatch.setattr(case.module, 'git_executable', partial(git_executable, windows=True))
    assert await case.call(planted.repo) == case.found(planted.repo)
    assert planted.calls.read_text()
    assert not planted.hijacked.exists()


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in CASES])
async def test_git_call_sites_without_git_on_path(
    case: Case, planted: Planted, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With only the checkout's `git.exe` and a POSIX `git` on `PATH`, each call site acts as it does without Git."""
    monkeypatch.setenv('PATH', os.pathsep.join((str(planted.repo), os.environ['PATH'])))
    monkeypatch.setattr(case.module, 'git_executable', partial(git_executable, windows=True))
    if isinstance(case.missing, Raises):
        with pytest.raises(case.missing.error, match=case.missing.match):
            await case.call(planted.repo)
    else:
        assert await case.call(planted.repo) == case.missing(planted.repo)
    assert not planted.hijacked.exists()


def test_gh_command_finds_only_gh_exe_outside_the_working_directory_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / 'workspace'
    batch = tmp_path / 'batch'
    trusted = tmp_path / 'trusted'
    for directory in (workspace, batch, trusted):
        directory.mkdir()
    _script(workspace / 'gh.exe', 'exit 0')
    _script(batch / 'gh.cmd', 'exit 0')
    _script(batch / 'gh.bat', 'exit 0')
    _script(trusted / 'gh.exe', 'exit 0')
    monkeypatch.chdir(workspace)
    monkeypatch.setenv('PATH', os.pathsep.join(('', '.', str(workspace), str(batch), str(trusted))))
    assert gh_command(windows=True) == [str(trusted.resolve() / 'gh.exe')]
    monkeypatch.setenv('PATH', os.pathsep.join(('', '.', str(workspace), str(batch))))
    assert gh_command(windows=True) is None
