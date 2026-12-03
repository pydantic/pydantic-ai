"""Portable Git-action process boundaries, independent of POSIX-only integration fixtures."""

import subprocess
from collections.abc import Awaitable, Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import anyio
import pytest

from pydantic_ai_pax.runtime import git_actions
from pydantic_ai_pax.runtime.git_actions import GitError
from tests.pax.conftest import NativeCli

GitRunner = Callable[[Path, str], Awaitable[str | None]]


@pytest.mark.parametrize(
    'run_git,prefix',
    [
        (git_actions._git, ['--literal-pathspecs']),  # pyright: ignore[reportPrivateUsage]
        (git_actions._try_git, []),  # pyright: ignore[reportPrivateUsage]
    ],
)
async def test_git_actions_use_resolved_executable(
    native_cli: Path, threaded_cli: NativeCli, monkeypatch: pytest.MonkeyPatch, run_git: GitRunner, prefix: list[str]
) -> None:
    workspace = native_cli.parent / 'workspace'
    monkeypatch.setattr(git_actions, 'native_executable', threaded_cli)
    run = AsyncMock(return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout=b'', stderr=b''))
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    assert await run_git(workspace, 'status') == ''
    assert run.call_args.args[0] == [str(native_cli / 'git.exe'), *prefix, 'status']


@pytest.mark.parametrize('run_git', [git_actions._git, git_actions._try_git])  # pyright: ignore[reportPrivateUsage]
@pytest.mark.parametrize('workspace_exists', [False, True])
async def test_git_resolution_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_git: GitRunner, workspace_exists: bool
) -> None:
    workspace = tmp_path if workspace_exists else tmp_path / 'missing'
    monkeypatch.setattr(git_actions, 'native_executable', Mock(side_effect=FileNotFoundError))
    monkeypatch.setattr(
        git_actions.anyio, 'run_process', AsyncMock(side_effect=AssertionError('Process must not start.'))
    )
    error = GitError if workspace_exists else LookupError
    message = 'git is not installed' if workspace_exists else 'no longer exists'
    with pytest.raises(error, match=message):
        await run_git(workspace, 'status')


@pytest.mark.parametrize('run_git', [git_actions._git, git_actions._try_git])  # pyright: ignore[reportPrivateUsage]
async def test_git_resolution_preserves_os_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_git: GitRunner
) -> None:
    error = PermissionError('denied')
    monkeypatch.setattr(git_actions, 'native_executable', Mock(side_effect=error))
    monkeypatch.setattr(
        git_actions.anyio, 'run_process', AsyncMock(side_effect=AssertionError('Process must not start.'))
    )
    with pytest.raises(PermissionError, match='denied') as raised:
        await run_git(tmp_path, 'status')
    assert raised.value is error


@pytest.mark.parametrize('run_git', [git_actions._git, git_actions._try_git])  # pyright: ignore[reportPrivateUsage]
async def test_git_resolution_timeout_is_a_git_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_git: GitRunner
) -> None:
    monkeypatch.setattr(git_actions, 'native_executable', Mock(side_effect=TimeoutError))
    run = AsyncMock(side_effect=AssertionError('Process must not start.'))
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    with pytest.raises(GitError, match='git executable lookup timed out'):
        await run_git(tmp_path, 'status')
    run.assert_not_called()


@pytest.mark.parametrize('run_git', [git_actions._git, git_actions._try_git])  # pyright: ignore[reportPrivateUsage]
async def test_git_resolution_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_git: GitRunner) -> None:
    fail_after = anyio.fail_after

    def expire_lookup(delay: float) -> AbstractContextManager[anyio.CancelScope]:
        return fail_after(0)

    async def stalled_lookup(function: object, *args: object, abandon_on_cancel: bool = False) -> None:
        assert abandon_on_cancel
        await anyio.lowlevel.checkpoint()
        pytest.fail('Expected cancellation at the checkpoint.')  # pragma: no cover

    monkeypatch.setattr(git_actions.anyio, 'fail_after', expire_lookup)
    monkeypatch.setattr(git_actions.to_thread, 'run_sync', stalled_lookup)
    run = AsyncMock(side_effect=AssertionError('Process must not start.'))
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    with pytest.raises(GitError, match='git status did not finish within'):
        await run_git(tmp_path, 'status')
    run.assert_not_called()


@pytest.mark.parametrize('run_git', [git_actions._git, git_actions._try_git])  # pyright: ignore[reportPrivateUsage]
async def test_git_lookup_and_process_share_a_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_git: GitRunner
) -> None:
    deadlines: list[float] = []
    deadline = Mock(wraps=anyio.fail_after)
    monkeypatch.setattr(git_actions.anyio, 'fail_after', deadline)

    async def lookup(function: object, *args: object, abandon_on_cancel: bool = False) -> str:
        deadlines.append(anyio.current_effective_deadline())
        return 'git'

    async def run_process(*args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        deadlines.append(anyio.current_effective_deadline())
        return subprocess.CompletedProcess(args=[], returncode=0, stdout=b'', stderr=b'')

    monkeypatch.setattr(git_actions.to_thread, 'run_sync', lookup)
    monkeypatch.setattr(git_actions.anyio, 'run_process', run_process)
    assert await run_git(tmp_path, 'status') == ''
    assert len(deadlines) == 2
    assert deadlines[0] == deadlines[1] < float('inf')
    assert deadline.call_count == 1


@pytest.mark.parametrize('run_git', [git_actions._git, git_actions._try_git])  # pyright: ignore[reportPrivateUsage]
async def test_git_process_timeout_uses_its_callers_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_git: GitRunner
) -> None:
    monkeypatch.setattr(git_actions, 'native_executable', Mock(return_value='git'))
    monkeypatch.setattr(git_actions.anyio, 'run_process', AsyncMock(side_effect=TimeoutError))
    with pytest.raises(GitError, match='git status did not finish within'):
        await run_git(tmp_path, 'status')


async def test_generic_runner_keeps_its_gh_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    deadline = Mock(wraps=anyio.fail_after)
    monkeypatch.setattr(git_actions.anyio, 'fail_after', deadline)
    monkeypatch.setattr(git_actions.anyio, 'run_process', AsyncMock(side_effect=TimeoutError))
    with pytest.raises(GitError, match='gh status did not finish within 5 seconds'):
        await git_actions._run(tmp_path, 'gh', 'status', timeout=5)  # pyright: ignore[reportPrivateUsage]
    deadline.assert_called_once_with(5)


@pytest.mark.parametrize('run_git', [git_actions._git, git_actions._try_git])  # pyright: ignore[reportPrivateUsage]
@pytest.mark.parametrize('stage', ['lookup', 'process'])
async def test_git_error_classification_shares_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_git: GitRunner, stage: str
) -> None:
    fail_after = anyio.fail_after
    scopes: list[anyio.CancelScope] = []

    @contextmanager
    def track_deadline(delay: float) -> Generator[anyio.CancelScope]:
        with fail_after(float('inf')) as scope:
            scopes.append(scope)
            yield scope

    async def resolve_or_check(function: object, *args: object, abandon_on_cancel: bool = False) -> str | None:
        assert abandon_on_cancel
        if function is git_actions.native_executable:
            if stage == 'lookup':
                raise OSError('lookup failed')
            return 'git'
        assert function == tmp_path.is_dir
        scopes[0].deadline = 0
        await anyio.lowlevel.checkpoint()
        pytest.fail('Expected cancellation at the checkpoint.')  # pragma: no cover

    run = AsyncMock(side_effect=OSError('process failed'))
    monkeypatch.setattr(git_actions.anyio, 'fail_after', track_deadline)
    monkeypatch.setattr(git_actions.to_thread, 'run_sync', resolve_or_check)
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    with pytest.raises(GitError, match='git status did not finish within'):
        await run_git(tmp_path, 'status')
    assert run.call_count == (stage == 'process')


@pytest.mark.parametrize('program', ['git', 'gh'])
async def test_generic_error_classification_is_cancellable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, program: str
) -> None:
    async def directory_check(function: object, *, abandon_on_cancel: bool = False) -> None:
        assert function == tmp_path.is_dir
        assert abandon_on_cancel
        scope.deadline = 0
        await anyio.lowlevel.checkpoint()
        pytest.fail('Expected cancellation at the checkpoint.')  # pragma: no cover

    monkeypatch.setattr(git_actions.anyio, 'run_process', AsyncMock(side_effect=OSError('process failed')))
    monkeypatch.setattr(git_actions.to_thread, 'run_sync', directory_check)
    with pytest.raises(TimeoutError):
        with anyio.fail_after(float('inf')) as scope:
            await git_actions._run(tmp_path, program, 'status')  # pyright: ignore[reportPrivateUsage]


async def test_generic_runner_preserves_its_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolver = Mock(side_effect=AssertionError('The generic runner must not resolve a program.'))
    monkeypatch.setattr(git_actions, 'native_executable', resolver)
    run = AsyncMock(return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout=b'output', stderr=b''))
    monkeypatch.setattr(git_actions.anyio, 'run_process', run)
    result = await git_actions._run(tmp_path, 'git', 'status')  # pyright: ignore[reportPrivateUsage]
    assert result.output == 'output'
    assert run.call_args.args[0] == ['git', 'status']
    resolver.assert_not_called()
