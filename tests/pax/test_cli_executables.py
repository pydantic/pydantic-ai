"""Executable selection with inert paths and mocked process boundaries; no CLI is launched."""

import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Literal
from unittest.mock import AsyncMock, Mock

import pytest
from anyio import to_thread

from pydantic_ai_pax import gh_cli
from pydantic_ai_pax.builtin_plugins import logfire_session

# Inspect internal process boundaries without launching a CLI.
from pydantic_ai_pax.builtin_plugins.sandbox.seed import _git, _present  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_pax.builtin_plugins.web import changes, files
from pydantic_ai_pax.builtin_plugins.web.changes import _git_changes, _run_git  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_pax.builtin_plugins.web.files import _git_files  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_pax.gh_cli import gh_command
from pydantic_ai_pax.plugins import git
from pydantic_ai_pax.runtime import git_actions, processes, project_identity, worktrees
from pydantic_ai_pax.runtime.git_actions import _git as git_action, _try_git  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_pax.runtime.worktrees import _git as worktree_git  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize('program', ['git', 'gh'])
def test_windows_native_executable_uses_absolute_path_directories(
    program: Literal['git', 'gh'], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    trusted = tmp_path / 'installed tools'
    trusted.mkdir()
    later = tmp_path / 'later'
    later.mkdir()
    empty = tmp_path / 'empty'
    empty.mkdir()
    not_directory = tmp_path / 'file'
    not_directory.touch()
    monkeypatch.chdir(workspace)
    monkeypatch.setenv(
        'PATH',
        os.pathsep.join(
            ('', '.', str(workspace), 'relative', str(not_directory), str(empty), str(trusted), str(later))
        ),
    )
    # These are path-selection fixtures only, never executable files.
    candidates = {workspace / f'{program}.exe', trusted / f'{program}.exe', later / f'{program}.exe'}

    def is_candidate(path: Path) -> bool:
        return path in candidates

    monkeypatch.setattr(Path, 'is_file', is_candidate)
    assert processes.native_executable(program, windows=True) == str(trusted / f'{program}.exe')


@pytest.mark.parametrize('program', ['git', 'gh'])
def test_windows_native_executable_requires_an_allowed_path(
    program: Literal['git', 'gh'], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PATH', os.pathsep.join(('', '.', str(tmp_path), 'relative')))
    with pytest.raises(FileNotFoundError, match=f'{program}.exe was not found'):
        processes.native_executable(program, windows=True)


@pytest.mark.skipif(os.name == 'nt', reason='directory symlinks require privileges on Windows')
def test_windows_native_executable_excludes_directory_aliases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    alias = tmp_path / 'alias'
    alias.symlink_to(workspace, target_is_directory=True)
    monkeypatch.chdir(workspace)
    monkeypatch.setenv('PATH', str(alias))
    # Model a native executable without creating or running one.
    is_file = Mock(return_value=True)
    monkeypatch.setattr(Path, 'is_file', is_file)
    with pytest.raises(FileNotFoundError):
        processes.native_executable('git', windows=True)
    is_file.assert_not_called()


@pytest.mark.parametrize('program', ['git', 'gh'])
def test_posix_native_executable_preserves_path_lookup(program: Literal['git', 'gh']) -> None:
    assert processes.native_executable(program, windows=False) == program


@pytest.mark.parametrize('installed', [False, True])
def test_windows_gh_command_uses_native_resolution(installed: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    resolver = Mock(return_value='C:\\installed tools\\gh.exe', side_effect=None if installed else FileNotFoundError())
    monkeypatch.setattr(gh_cli, 'native_executable', resolver)
    assert gh_command(windows=True) == (['C:\\installed tools\\gh.exe'] if installed else None)
    resolver.assert_called_once_with('gh', windows=True)


@pytest.mark.parametrize('found', [None, '/installed tools/gh'])
def test_posix_gh_command_preserves_which(found: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    which = Mock(return_value=found)
    monkeypatch.setattr(gh_cli.shutil, 'which', which)
    assert gh_command(windows=False) == (None if found is None else [found])
    which.assert_called_once_with('gh')


def test_plugin_git_uses_shared_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    resolver = Mock(return_value='C:\\installed tools\\git.exe')
    monkeypatch.setattr(git, 'native_executable', resolver)
    assert git.git_executable(windows=True) == 'C:\\installed tools\\git.exe'
    resolver.assert_called_once_with('git', windows=True)


@pytest.mark.parametrize('operation', ['identity', 'worktree-list', 'worktree-command', 'seed-command', 'seed-objects'])
def test_sync_git_calls_use_resolved_executable(
    operation: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = str(tmp_path / 'installed tools' / 'git.exe')
    resolver = Mock(return_value=executable)
    monkeypatch.setattr(project_identity, 'native_executable', resolver)
    monkeypatch.setattr(worktrees, 'native_executable', resolver)
    monkeypatch.setattr(sys.modules['pydantic_ai_pax.builtin_plugins.sandbox.seed'], 'native_executable', resolver)
    run = Mock(return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout=str(tmp_path), stderr=''))
    monkeypatch.setattr(subprocess, 'run', run)
    if operation == 'identity':
        project_identity.project_identity(str(tmp_path))
        subcommand = 'symbolic-ref'
    elif operation == 'worktree-list':
        project_identity.worktree_roots(
            project_identity.ProjectIdentity(key='repository', name='repo', root=str(tmp_path))
        )
        subcommand = 'worktree'
    elif operation == 'worktree-command':
        worktree_git('-C', str(tmp_path), 'status')
        subcommand = 'status'
    elif operation == 'seed-command':
        _git(tmp_path, 'status')
        subcommand = 'status'
    else:
        _present(tmp_path, ['abc'])
        subcommand = 'cat-file'
    assert run.call_args_list
    for call in run.call_args_list:
        command = call.args[0]
        assert command[0] == executable
        assert command[command.index('-C') + 1] == str(tmp_path)
    assert subcommand in run.call_args.args[0]


@pytest.mark.parametrize('operation', ['git', 'try_git', 'changes', 'files', 'email'])
async def test_async_git_calls_use_resolved_executable(
    operation: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = str(tmp_path / 'installed tools' / 'git.exe')
    caller_thread = threading.get_ident()

    def resolve(program: str) -> str:
        assert program == 'git'
        assert threading.get_ident() != caller_thread
        return executable

    run = AsyncMock(return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout=b'', stderr=b''))
    if operation in ('git', 'try_git'):
        monkeypatch.setattr(git_actions, 'native_executable', resolve)
        monkeypatch.setattr(git_actions.anyio, 'run_process', run)
        if operation == 'git':
            await git_action(tmp_path, 'status')
            expected = [executable, '--literal-pathspecs', 'status']
        else:
            await _try_git(tmp_path, 'status')
            expected = [executable, 'status']
    elif operation == 'changes':
        monkeypatch.setattr(changes, 'native_executable', resolve)
        monkeypatch.setattr(changes, 'run_process', run)
        await _run_git(tmp_path, 'status')
        expected = [executable, '--no-optional-locks', '-c', 'core.quotepath=off', 'status']
    elif operation == 'email':
        monkeypatch.setattr(logfire_session, 'native_executable', resolve)
        monkeypatch.setattr(logfire_session, 'run_process', run)
        await logfire_session.git_email(cwd=tmp_path)
        expected = [executable, 'config', '--get', 'user.email']
    else:
        monkeypatch.setattr(files, 'native_executable', resolve)
        # Stop at the process boundary; listing and streaming are covered by test_web_files.
        run.side_effect = FileNotFoundError
        monkeypatch.setattr(files.anyio, 'open_process', run)
        assert await _git_files(tmp_path) is None
        expected = [executable, '-C', str(tmp_path), 'ls-files', '--cached', '--others', '--exclude-standard', '-z']
    assert run.call_args.args[0] == expected


async def test_resolution_failure_preserves_optional_git_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = Mock(side_effect=FileNotFoundError)
    monkeypatch.setattr(project_identity, 'native_executable', missing)
    assert (await to_thread.run_sync(project_identity.project_identity, str(tmp_path))).root == str(tmp_path)
    assert (
        project_identity.worktree_roots(
            project_identity.ProjectIdentity(key='repository', name='repo', root=str(tmp_path))
        )
        == []
    )
    monkeypatch.setattr(files, 'native_executable', missing)
    assert await _git_files(tmp_path) is None
    monkeypatch.setattr(logfire_session, 'native_executable', missing)
    assert await logfire_session.git_email(cwd=tmp_path) is None
    monkeypatch.setattr(git_actions, 'native_executable', missing)
    with pytest.raises(git_actions.GitError, match='git is not installed'):
        await git_action(tmp_path, 'status')
    monkeypatch.setattr(changes, 'native_executable', missing)
    assert (await _git_changes(tmp_path, scope='uncommitted', diffs=False)).note == 'Git is not installed.'
