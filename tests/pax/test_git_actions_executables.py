"""Portable public Git actions with inert executable paths and mocked process boundaries."""

import asyncio
import subprocess
from collections.abc import Sequence
from pathlib import Path
from threading import Event
from typing import Literal
from unittest.mock import AsyncMock, Mock

import anyio
import pytest

from pydantic_ai_pax.runtime import git_actions
from pydantic_ai_pax.runtime.git_actions import ChangedFile, GitError
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.clock_utils import Clock
from tests.pax.conftest import HeldWorker, NativeCli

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
@pytest.mark.parametrize('stage', ['lookup', 'process'])
@pytest.mark.parametrize(
    ('error_type', 'workspace_exists', 'expected_error', 'message'),
    [
        (FileNotFoundError, True, GitError, 'git is not installed'),
        (FileNotFoundError, False, LookupError, 'no longer exists'),
        (PermissionError, True, PermissionError, 'denied'),
    ],
)
async def test_git_action_reports_lookup_and_process_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe: Probe,
    stage: str,
    error_type: type[OSError],
    workspace_exists: bool,
    expected_error: type[Exception],
    message: str,
) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    error = error_type('denied')
    resolutions = 0

    def resolve(program: str) -> str:
        nonlocal resolutions
        resolutions += 1
        if probe == 'status' and resolutions == 1:
            return program
        if not workspace_exists:
            workspace.rmdir()
        if stage == 'lookup':
            raise error
        return program

    monkeypatch.setattr(git_actions, 'native_executable', resolve)
    run = AsyncMock(side_effect=[*before_probe(workspace, probe), error])
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    with pytest.raises(expected_error, match=message) as raised:
        await git_actions.git_status(workspace)
    if isinstance(error, PermissionError):
        assert raised.value is error
    assert any(probe in entry.args[0] for entry in run.call_args_list) is (stage == 'process')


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


@pytest.mark.parametrize('stage', ['lookup', 'classification'])
async def test_git_lookup_obeys_its_configured_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held_worker: HeldWorker, stage: str
) -> None:
    lookup_failed = Event()
    action_finished = anyio.Event()

    def resolve(program: str) -> str:
        if stage == 'lookup':
            return held_worker.resolve(program)
        lookup_failed.set()
        raise OSError('lookup failed')

    is_dir = Path.is_dir

    def check_directory(path: Path) -> bool:
        if path == tmp_path and lookup_failed.is_set():
            held_worker.wait()
        return is_dir(path)

    monkeypatch.setattr(git_actions, 'native_executable', resolve)
    monkeypatch.setattr(Path, 'is_dir', check_directory)
    run = AsyncMock(side_effect=AssertionError('Process must not start.'))
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    clock = Clock()
    clock.install(monkeypatch)

    async def read_status() -> None:
        with pytest.raises(GitError, match=f'git rev-parse did not finish within {git_actions.GIT_TIMEOUT:g} seconds'):
            await git_actions.git_status(tmp_path)
        action_finished.set()

    async with held_worker.task_group() as group:
        group.start_soon(read_status)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await held_worker.started.wait()
        clock.advance(seconds=git_actions.GIT_TIMEOUT + 1)
        await anyio.sleep(0)
        await anyio.wait_all_tasks_blocked()
        assert action_finished.is_set()
        assert not held_worker.finished.is_set()
        run.assert_not_awaited()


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
    started = anyio.Event()
    action_finished = anyio.Event()
    gh: asyncio.Future[subprocess.CompletedProcess[bytes]] = asyncio.get_running_loop().create_future()
    git = iter(github_repository)

    async def run_process(command: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if command[0] == 'git':
            return next(git)
        assert command[0] == 'gh'
        started.set()
        return await gh

    run = AsyncMock(side_effect=run_process)
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    clock = Clock()
    clock.install(monkeypatch)

    async def advance_deadlines() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await started.wait()
        clock.advance(seconds=git_actions.GIT_TIMEOUT + 1)
        await anyio.sleep(0)
        await anyio.wait_all_tasks_blocked()
        assert not action_finished.is_set()
        assert not gh.done()
        clock.advance(seconds=git_actions.LONG_TIMEOUT - git_actions.GIT_TIMEOUT)
        await anyio.sleep(0)
        await anyio.wait_all_tasks_blocked()
        assert action_finished.is_set()
        assert gh.cancelled()

    try:
        async with anyio.create_task_group() as group:
            group.start_soon(advance_deadlines)
            with pytest.raises(GitError, match=f'gh pr did not finish within {git_actions.LONG_TIMEOUT:g} seconds'):
                try:
                    await git_actions.open_pull_request(tmp_path, title='Title', body='Body')
                finally:
                    action_finished.set()
            assert run.call_args.args[0] == ['gh', 'pr', 'create', '--head=work', '--title=Title', '--body-file=-']
    finally:
        gh.cancel()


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


async def test_pull_request_precheck_cancellation_abandons_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    github_repository: list[subprocess.CompletedProcess[bytes]],
    held_worker: HeldWorker,
) -> None:
    action_finished = anyio.Event()
    scopes: list[anyio.CancelScope] = []

    def command() -> list[str]:
        held_worker.wait()
        return ['gh']

    async def create_pull_request() -> None:
        with anyio.CancelScope() as scope:
            scopes.append(scope)
            await git_actions.open_pull_request(tmp_path, title='Title', body='Body')
        action_finished.set()

    monkeypatch.setattr(git_actions.gh_cli, 'gh_command', command)
    run = AsyncMock(side_effect=[*github_repository, AssertionError('GH must not start.')])
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    async with held_worker.task_group() as group:
        group.start_soon(create_pull_request)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await held_worker.started.wait()
        scopes[0].cancel()
        await anyio.wait_all_tasks_blocked()
        assert action_finished.is_set()
        assert not held_worker.finished.is_set()
        assert all(entry.args[0][0] == 'git' for entry in run.call_args_list)
