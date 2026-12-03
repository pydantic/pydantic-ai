"""Portable public Git actions with inert executable paths and mocked process boundaries."""

import subprocess
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Literal
from unittest.mock import AsyncMock, Mock, call

import anyio
import pytest

from pydantic_ai_pax.runtime import git_actions
from pydantic_ai_pax.runtime.git_actions import ChangedFile, GitError
from tests.pax.conftest import NativeCli

Probe = Literal['rev-parse', 'status']


def completed(output: bytes = b'', *, code: int = 0) -> subprocess.CompletedProcess[bytes]:
    return subprocess.CompletedProcess(args=[], returncode=code, stdout=output, stderr=b'')


def before_probe(workspace: Path, probe: Probe) -> list[subprocess.CompletedProcess[bytes]]:
    return [completed(str(workspace).encode())] if probe == 'status' else []


def repository_results(workspace: Path, *, remote: bytes = b'/origin') -> list[subprocess.CompletedProcess[bytes]]:
    return [
        completed(str(workspace).encode()),
        completed(b'# branch.head work\0# branch.upstream origin/work\0# branch.ab +0 -0\0? notes.txt\0'),
        completed(remote),
        completed(b'origin/main\n'),
    ]


@pytest.fixture
def github_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[subprocess.CompletedProcess[bytes]]:
    monkeypatch.setattr(git_actions, 'native_executable', Mock(return_value='git'))
    monkeypatch.setattr(git_actions.gh_cli, 'gh_command', Mock(return_value=['gh']))
    monkeypatch.setattr(git_actions.gh_cli, 'gh_token', Mock(return_value='test-token'))
    monkeypatch.setattr(git_actions.gh_cli, 'gh_environment', Mock(return_value={}))
    return repository_results(tmp_path, remote=b'https://github.com/org/repo.git')


async def test_git_actions_use_resolved_executable(
    native_cli: Path, threaded_cli: NativeCli, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = native_cli.parent / 'workspace'
    monkeypatch.setattr(git_actions, 'native_executable', threaded_cli)
    run = AsyncMock(side_effect=repository_results(workspace))
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    status = await git_actions.git_status(workspace)
    assert status is not None and status.branch == 'work'
    assert status.files == [ChangedFile(path='notes.txt', status='?')]
    executable = str(native_cli / 'git.exe')
    assert [entry.args[0] for entry in run.call_args_list] == [
        [executable, 'rev-parse', '--show-toplevel'],
        [executable, '--literal-pathspecs', 'status', '--porcelain=v2', '--branch', '-z', '--untracked-files=all'],
        [executable, 'remote', 'get-url', 'origin'],
        [executable, 'symbolic-ref', '--quiet', '--short', 'refs/remotes/origin/HEAD'],
    ]


@pytest.mark.parametrize('probe', ['rev-parse', 'status'])
@pytest.mark.parametrize('workspace_exists', [False, True])
async def test_git_resolution_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: Probe, workspace_exists: bool
) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    resolutions = 0

    def resolve(program: str) -> str:
        nonlocal resolutions
        resolutions += 1
        if probe == 'status' and resolutions == 1:
            return 'git'
        if not workspace_exists:
            workspace.rmdir()
        raise FileNotFoundError

    monkeypatch.setattr(git_actions, 'native_executable', resolve)
    run = AsyncMock(side_effect=[*before_probe(workspace, probe), AssertionError('Process must not start.')])
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    error = GitError if workspace_exists else LookupError
    message = 'git is not installed' if workspace_exists else 'no longer exists'
    with pytest.raises(error, match=message):
        await git_actions.git_status(workspace)
    assert run.call_count == (probe == 'status')


@pytest.mark.parametrize('probe', ['rev-parse', 'status'])
@pytest.mark.parametrize('stage', ['lookup', 'process'])
async def test_git_failures_preserve_os_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: Probe, stage: str
) -> None:
    error = PermissionError('denied')
    resolver = Mock(return_value='git')
    if stage == 'lookup':
        resolver.side_effect = ['git', error] if probe == 'status' else error
    monkeypatch.setattr(git_actions, 'native_executable', resolver)
    failure = error if stage == 'process' else AssertionError('Process must not start.')
    run = AsyncMock(side_effect=[*before_probe(tmp_path, probe), failure])
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    with pytest.raises(PermissionError, match='denied') as raised:
        await git_actions.git_status(tmp_path)
    assert raised.value is error
    assert run.call_count == (probe == 'status') + (stage == 'process')


@pytest.mark.parametrize('replaced_by_file', [False, True])
async def test_workspace_gone_during_process_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replaced_by_file: bool
) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    monkeypatch.setattr(git_actions, 'native_executable', Mock(return_value='git'))

    async def start(*args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        await anyio.to_thread.run_sync(workspace.rmdir)
        if replaced_by_file:
            await anyio.to_thread.run_sync(workspace.touch)
        raise FileNotFoundError

    run = AsyncMock(side_effect=start)
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    with pytest.raises(LookupError, match='no longer exists'):
        await git_actions.git_status(workspace)
    assert run.call_count == 1
    assert run.call_args.args[0] == ['git', 'rev-parse', '--show-toplevel']


@pytest.mark.parametrize('probe', ['rev-parse', 'status'])
async def test_git_missing_at_process_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: Probe) -> None:
    monkeypatch.setattr(git_actions, 'native_executable', Mock(return_value='git'))
    run = AsyncMock(side_effect=[*before_probe(tmp_path, probe), FileNotFoundError()])
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    with pytest.raises(GitError, match='git is not installed'):
        await git_actions.git_status(tmp_path)
    assert run.call_count == 1 + (probe == 'status')


@pytest.mark.parametrize('probe', ['rev-parse', 'status'])
async def test_git_resolution_timeout_is_a_git_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: Probe
) -> None:
    resolver = Mock(side_effect=['git', TimeoutError()] if probe == 'status' else TimeoutError())
    monkeypatch.setattr(git_actions, 'native_executable', resolver)
    run = AsyncMock(side_effect=[*before_probe(tmp_path, probe), AssertionError('Process must not start.')])
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    with pytest.raises(GitError, match=f'git {probe} did not finish within'):
        await git_actions.git_status(tmp_path)
    assert run.call_count == (probe == 'status')


@pytest.mark.parametrize('probe', ['rev-parse', 'status'])
async def test_git_resolution_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: Probe) -> None:
    fail_after = anyio.fail_after
    run_sync = anyio.to_thread.run_sync
    deadlines = 0

    def expire_lookup(delay: float) -> AbstractContextManager[anyio.CancelScope]:
        nonlocal deadlines
        deadlines += 1
        return fail_after(0 if deadlines == (2 if probe == 'status' else 1) else float('inf'))

    async def stalled_lookup(function: Callable[..., object], *args: object, abandon_on_cancel: bool = False) -> object:
        if function is git_actions.native_executable:
            assert abandon_on_cancel
            if probe == 'status' and deadlines == 1:
                return 'git'
            await anyio.lowlevel.checkpoint()
            pytest.fail('Expected cancellation at the checkpoint.')  # pragma: no cover
        return await run_sync(function, *args, abandon_on_cancel=abandon_on_cancel)

    monkeypatch.setattr(git_actions.anyio, 'fail_after', expire_lookup)
    monkeypatch.setattr(git_actions.to_thread, 'run_sync', stalled_lookup)
    run = AsyncMock(side_effect=[*before_probe(tmp_path, probe), AssertionError('Process must not start.')])
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    with pytest.raises(GitError, match=f'git {probe} did not finish within'):
        await git_actions.git_status(tmp_path)
    assert run.call_count == (probe == 'status')


async def test_git_lookup_and_process_share_a_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    deadlines: list[float] = []
    deadline = Mock(wraps=anyio.fail_after)
    run_sync = anyio.to_thread.run_sync
    monkeypatch.setattr(git_actions.anyio, 'fail_after', deadline)

    async def lookup(function: Callable[..., object], *args: object, abandon_on_cancel: bool = False) -> object:
        if function is git_actions.native_executable:
            deadlines.append(anyio.current_effective_deadline())
            return 'git'
        return await run_sync(function, *args, abandon_on_cancel=abandon_on_cancel)

    results = iter(repository_results(tmp_path))

    async def run_process(*args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        deadlines.append(anyio.current_effective_deadline())
        return next(results)

    monkeypatch.setattr(git_actions.to_thread, 'run_sync', lookup)
    monkeypatch.setattr(git_actions.anyio, 'run_process', run_process)
    status = await git_actions.git_status(tmp_path)
    assert status is not None and status.branch == 'work'
    assert len(deadlines) == 8
    assert all(lookup == process < float('inf') for lookup, process in zip(deadlines[::2], deadlines[1::2]))
    assert deadline.call_count == 4


@pytest.mark.parametrize('probe', ['rev-parse', 'status'])
async def test_git_process_timeout_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: Probe) -> None:
    monkeypatch.setattr(git_actions, 'native_executable', Mock(return_value='git'))
    run = AsyncMock(side_effect=[*before_probe(tmp_path, probe), TimeoutError()])
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    with pytest.raises(GitError, match=f'git {probe} did not finish within {git_actions.GIT_TIMEOUT:g} seconds'):
        await git_actions.git_status(tmp_path)
    assert run.call_count == 1 + (probe == 'status')


async def test_pull_request_keeps_its_gh_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, github_repository: list[subprocess.CompletedProcess[bytes]]
) -> None:
    deadline = Mock(wraps=anyio.fail_after)
    monkeypatch.setattr(git_actions.anyio, 'fail_after', deadline)
    run = AsyncMock(side_effect=[*github_repository, TimeoutError()])
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    with pytest.raises(GitError, match=f'gh pr did not finish within {git_actions.LONG_TIMEOUT:g} seconds'):
        await git_actions.open_pull_request(tmp_path, title='Title', body='Body')
    assert run.call_args.args[0] == ['gh', 'pr', 'create', '--head=work', '--title=Title', '--body-file=-']
    assert deadline.call_args_list == [call(git_actions.GIT_TIMEOUT)] * 4 + [call(git_actions.LONG_TIMEOUT)]


@pytest.mark.parametrize('prefix', [['/installed tools/gh'], ['/inert/launcher', '/inert/entry']])
async def test_pull_request_preserves_the_selected_gh_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    github_repository: list[subprocess.CompletedProcess[bytes]],
    prefix: list[str],
) -> None:
    monkeypatch.setattr(git_actions.gh_cli, 'gh_command', Mock(return_value=prefix))
    run = AsyncMock(side_effect=[*github_repository, completed(b'https://example.invalid/pull/1\n')])
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    assert await git_actions.open_pull_request(tmp_path, title='Title', body='Body') == 'https://example.invalid/pull/1'
    assert run.call_args.args[0] == [*prefix, 'pr', 'create', '--head=work', '--title=Title', '--body-file=-']


async def test_pull_request_reports_gh_missing_after_its_precheck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, github_repository: list[subprocess.CompletedProcess[bytes]]
) -> None:
    monkeypatch.setattr(git_actions.gh_cli, 'gh_command', Mock(side_effect=[['gh'], None]))
    run = AsyncMock(side_effect=[*github_repository, AssertionError('GH must not start.')])
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    with pytest.raises(GitError, match='gh is not installed'):
        await git_actions.open_pull_request(tmp_path, title='Title', body='Body')
    assert run.call_count == 4


@pytest.mark.parametrize('probe', ['rev-parse', 'status'])
@pytest.mark.parametrize('stage', ['lookup', 'process'])
async def test_git_error_classification_shares_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: Probe, stage: str
) -> None:
    fail_after = anyio.fail_after
    run_sync = anyio.to_thread.run_sync
    scopes: list[anyio.CancelScope] = []
    resolutions = 0

    @contextmanager
    def track_deadline(delay: float) -> Generator[anyio.CancelScope]:
        with fail_after(float('inf')) as scope:
            scopes.append(scope)
            yield scope

    async def resolve_or_check(
        function: Callable[..., object], *args: object, abandon_on_cancel: bool = False
    ) -> object:
        nonlocal resolutions
        if function is git_actions.native_executable:
            resolutions += 1
            assert abandon_on_cancel
            if probe == 'status' and resolutions == 1:
                return 'git'
            if stage == 'lookup':
                raise OSError('lookup failed')
            return 'git'
        if getattr(function, '__name__', None) == 'is_dir':
            assert getattr(function, '__self__', None) == tmp_path
            assert abandon_on_cancel
            scopes[-1].deadline = 0
            await anyio.lowlevel.checkpoint()
            pytest.fail('Expected cancellation at the checkpoint.')  # pragma: no cover
        return await run_sync(function, *args, abandon_on_cancel=abandon_on_cancel)

    run = AsyncMock(side_effect=[*before_probe(tmp_path, probe), OSError('process failed')])
    monkeypatch.setattr(git_actions.anyio, 'fail_after', track_deadline)
    monkeypatch.setattr(git_actions.to_thread, 'run_sync', resolve_or_check)
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    with pytest.raises(GitError, match=f'git {probe} did not finish within'):
        await git_actions.git_status(tmp_path)
    assert run.call_count == (probe == 'status') + (stage == 'process')


@pytest.mark.parametrize('program', ['git', 'gh'])
async def test_process_error_classification_is_cancellable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    program: str,
    github_repository: list[subprocess.CompletedProcess[bytes]],
) -> None:
    run_sync = anyio.to_thread.run_sync

    async def directory_check(
        function: Callable[..., object], *args: object, abandon_on_cancel: bool = False
    ) -> object:
        if getattr(function, '__name__', None) == 'is_dir':
            assert getattr(function, '__self__', None) == tmp_path
            assert abandon_on_cancel
            scope.deadline = 0
            await anyio.lowlevel.checkpoint()
            pytest.fail('Expected cancellation at the checkpoint.')  # pragma: no cover
        return await run_sync(function, *args, abandon_on_cancel=abandon_on_cancel)

    prefix: list[subprocess.CompletedProcess[bytes]] = github_repository if program == 'gh' else []
    run = AsyncMock(side_effect=[*prefix, OSError('process failed')])
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    monkeypatch.setattr(git_actions.to_thread, 'run_sync', directory_check)
    with pytest.raises(TimeoutError):
        with anyio.fail_after(float('inf')) as scope:
            if program == 'gh':
                await git_actions.open_pull_request(tmp_path, title='Title', body='Body')
            else:
                await git_actions.git_status(tmp_path)
    assert run.call_count == len(prefix) + 1


async def test_git_status_resolves_its_command_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolver = Mock(return_value='git')
    monkeypatch.setattr(git_actions, 'native_executable', resolver)
    run = AsyncMock(return_value=completed(code=1))
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    assert await git_actions.git_status(tmp_path) is None
    assert run.call_args.args[0] == ['git', 'rev-parse', '--show-toplevel']
    resolver.assert_called_once_with('git')
