"""The `shell` tool inside a Temporal activity: a wait that fits the activity's timeout, and a job that outlives an attempt.

Run in `ActivityEnvironment`, which gives the call the activity context a worker would, without a Temporal server:
these are about what the activity body does with its timeout and its cancellation, not about the workflow.
"""

from __future__ import annotations

import asyncio
import os
import signal
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import anyio
import pytest

from pydantic_ai.workspaces import (
    CommandResult,
    FileEntry,
    LocalWorkspaceBackend,
    Workspace,
    WorkspaceCommand,
    WorkspaceTimeoutError,
)
from pydantic_ai_harness.shell import Shell, ShellToolset
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.conftest import try_import

from .._tool_calls import call_tool
from ._context import bounded_until

with try_import() as imports_successful:
    from temporalio.activity import ActivityCancellationDetails
    from temporalio.common import RetryPolicy
    from temporalio.testing import ActivityEnvironment

    from pydantic_ai_harness.temporal import TemporalRunContext

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='temporalio not installed'),
    pytest.mark.skipif(os.name == 'nt', reason='POSIX shell commands and process groups'),
]


_HELD = f'echo launch >> launches.txt; {bounded_until("[ -e release ]", sleep="0.05")}; echo finished'


class LaunchWatch(LocalWorkspaceBackend):
    """Lets a test wait until a job has written its `handle`, so it knows the call is waiting on its command."""

    def __init__(self, working_dir: Path) -> None:
        super().__init__(working_dir)
        self.root = working_dir

    async def job_started(self) -> None:
        # real-wait: a real subprocess writes the handle, which sets no event
        while not list(self.root.glob('.pydantic-ai-harness/shell/*/handle')):
            await anyio.sleep(0.01)


_PUBLISH_HANDLE = 'mv "$dir/handle.tmp" "$dir/handle" || { echo unpublished; exit 125; }\n'


class HeldAfterRelease(LaunchWatch):
    """Holds each launcher right after it lets the wrapper start the command, until the test creates `release`."""

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        if not isinstance(command, str) and 'cmd=$1' in command[2]:  # the launch, not a signal or a read
            assert _PUBLISH_HANDLE in command[2]
            held = command[2].replace(_PUBLISH_HANDLE, f'{_PUBLISH_HANDLE}{bounded_until("[ -e release ]")}\n')
            command = [*command[:2], held, *command[3:]]
        return await super().run(command, shell=shell, env=env, timeout=timeout)


class SlowReads(LocalWorkspaceBackend):
    """Records each call, and answers each command `delay` seconds late, as a remote workspace does."""

    def __init__(self, working_dir: Path, delay: float) -> None:
        super().__init__(working_dir)
        self.delay = delay
        self.calls: list[str] = []

    async def stat(self, path: str) -> FileEntry:
        self.calls.append(f'stat {Path(path).name}')
        return await super().stat(path)

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        self.calls.append('run')
        result = await super().run(command, shell=shell, env=env, timeout=timeout)
        await anyio.sleep(self.delay)
        return result


class RecordedTimeouts(LocalWorkspaceBackend):
    """Records the `timeout` of each command and answers it without running it: timed out, or `done`."""

    def __init__(self, working_dir: Path, *, time_out: bool) -> None:
        super().__init__(working_dir)
        self.time_out = time_out
        self.timeouts: list[float | None] = []

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        self.timeouts.append(timeout)
        if self.time_out:
            raise WorkspaceTimeoutError('timed out')
        return CommandResult(exit_code=0, stdout='done\n', stderr='')


def _toolset() -> ShellToolset[None]:
    return ShellToolset(
        allowed_commands=[],
        denied_commands=[],
        denied_operators=[],
        default_timeout=10,
        max_output_chars=50_000,
        persist_cwd=False,
        allow_interactive=True,
        tools=['shell'],
    )


def _run_command_toolset() -> ShellToolset[None]:
    """`_toolset`'s options with only `run_command` enabled."""
    return ShellToolset(
        allowed_commands=[],
        denied_commands=[],
        denied_operators=[],
        default_timeout=10,
        max_output_chars=50_000,
        persist_cwd=False,
        allow_interactive=True,
        tools=['run_command'],
    )


def _ctx(backend: LocalWorkspaceBackend) -> TemporalRunContext[None]:
    """A tool call's context as an activity rebuilds it: the same run and tool call ID on every attempt."""
    return TemporalRunContext[None](
        None, workspace=Workspace(backend), run_id='durable-run', tool_call_id='call-1', tool_name='shell'
    )


def _activity(
    timeout: timedelta | None,
    *,
    schedule_to_close: timedelta | None = None,
    scheduled_ago: timedelta = timedelta(0),
    started_ago: timedelta = timedelta(0),
    attempt: int = 1,
    retry_policy: RetryPolicy | None = None,
) -> ActivityEnvironment:
    """An activity attempt that started `started_ago` and times out `timeout` after that, if given.

    The activity was first scheduled `scheduled_ago`, and times out `schedule_to_close` after that, if given.
    """
    env = ActivityEnvironment()
    now = datetime.now(UTC)
    env.info = replace(
        env.info,
        started_time=now - started_ago,
        start_to_close_timeout=timeout,
        scheduled_time=now - scheduled_ago,
        schedule_to_close_timeout=schedule_to_close,
        attempt=attempt,
        retry_policy=retry_policy,
    )
    return env


def _pid(output: str) -> int:
    return int(output.split('PID: ')[1].split()[0])


@pytest.mark.parametrize('schedule_to_close', [False, True], ids=['start_to_close', 'schedule_to_close'])
async def test_foreground_wait_ends_before_the_activity_times_out(tmp_path: Path, schedule_to_close: bool) -> None:
    # The wait used to be counted in sleeps, so a 20 s `timeout` ran past a short activity timeout; Temporal then
    # retried the activity, and each attempt killed and launched the command again.
    toolset = _toolset()
    short = timedelta(seconds=0.5)
    env = _activity(timedelta(minutes=5), schedule_to_close=short) if schedule_to_close else _activity(short)
    started = anyio.current_time()
    returned = await env.run(toolset.shell, _ctx(LocalWorkspaceBackend(tmp_path)), 'sleep 60', timeout=20)
    elapsed = anyio.current_time() - started
    assert isinstance(returned.return_value, str)
    os.killpg(_pid(returned.return_value), signal.SIGKILL)
    # Well under the 20 s counted wait, with room for a loaded runner.
    assert elapsed < 10
    assert '"exit_code": null' in returned.return_value


@pytest.mark.parametrize('schedule_to_close', [False, True], ids=['start_to_close', 'schedule_to_close'])
async def test_run_command_ends_before_the_activity_times_out(tmp_path: Path, schedule_to_close: bool) -> None:
    # A `run_command` timeout past the activity's used to outlive it, and Temporal retried the activity, which ran the
    # command again (#19641).
    toolset = _run_command_toolset()
    short = timedelta(seconds=6)
    env = _activity(timedelta(minutes=5), schedule_to_close=short) if schedule_to_close else _activity(short)
    backend = RecordedTimeouts(tmp_path, time_out=True)
    returned = await env.run(toolset.run_command, _ctx(backend), 'sleep 60', timeout=600)
    # About a second, leaving the 5 s reserve before the 6 s activity timeout, not the 600 s asked for.
    (timeout,) = backend.timeouts
    assert timeout is not None and 0.5 <= timeout <= 1
    assert str(returned).endswith(f'[Command timed out after {timeout}s]')


async def test_run_command_waits_at_least_a_moment_when_the_activity_is_nearly_out(tmp_path: Path) -> None:
    # Less time left than the reserve: the command still gets the 0.1 s floor rather than a zero or negative timeout.
    toolset = _run_command_toolset()
    backend = RecordedTimeouts(tmp_path, time_out=True)
    returned = await _activity(timedelta(seconds=4)).run(toolset.run_command, _ctx(backend), 'sleep 60', timeout=600)
    assert backend.timeouts == [0.1]
    assert str(returned).endswith('[Command timed out after 0.1s]')


async def test_run_command_keeps_its_timeout_in_a_long_activity(tmp_path: Path) -> None:
    toolset = _run_command_toolset()
    backend = RecordedTimeouts(tmp_path, time_out=False)
    returned = await _activity(timedelta(minutes=5)).run(toolset.run_command, _ctx(backend), 'echo done', timeout=20)
    assert backend.timeouts == [20]
    assert 'done' in str(returned)


async def test_run_command_keeps_a_timeout_below_the_floor_in_an_activity(tmp_path: Path) -> None:
    # The 0.1 s floor bounds the activity's share only: it never lengthens a shorter timeout the caller asked for.
    toolset = _run_command_toolset()
    backend = RecordedTimeouts(tmp_path, time_out=True)
    returned = await _activity(timedelta(minutes=5)).run(toolset.run_command, _ctx(backend), 'sleep 60', timeout=0.05)
    assert backend.timeouts == [0.05]
    assert str(returned).endswith('[Command timed out after 0.05s]')


class PollWatch(LaunchWatch):
    """Lets a test wait until a retry reads a job's status, and can hide it as not yet published."""

    def __init__(self, working_dir: Path, *, hide_status: bool = False) -> None:
        super().__init__(working_dir)
        self.hide_status = hide_status
        self.polled = anyio.Event()

    async def read_bytes(self, path: str) -> bytes:
        if Path(path).name == 'status.json':
            self.polled.set()
            if self.hide_status:
                raise FileNotFoundError(path)
        return await super().read_bytes(path)


@pytest.mark.parametrize('timeout', [timedelta(minutes=5), None], ids=['long', 'none'])
async def test_foreground_wait_keeps_the_callers_timeout_in_a_long_activity(
    tmp_path: Path, timeout: timedelta | None
) -> None:
    # The command outlives the first polls, so a wait the activity cut short would return it still running.
    toolset = _toolset()
    env = _activity(timeout)
    returned = await env.run(toolset.shell, _ctx(LocalWorkspaceBackend(tmp_path)), 'sleep 0.5; echo done', timeout=20)
    assert isinstance(returned.return_value, str)
    assert 'done' in returned.return_value and '"exit_code": 0' in returned.return_value


async def _cancel_while_waiting(
    backend: LaunchWatch,
    toolset: ShellToolset[None],
    command: str,
    details: dict[str, bool],
    env: ActivityEnvironment | None = None,
) -> None:
    """Start `command` in an activity attempt and cancel the attempt with `details` once the call waits on it."""
    env = env or _activity(timedelta(minutes=5))
    attempt = asyncio.ensure_future(env.run(toolset.shell, _ctx(backend), command, timeout=200))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await backend.job_started()
    env.cancel(ActivityCancellationDetails(**details))
    with pytest.raises(asyncio.CancelledError):
        await attempt


@pytest.mark.parametrize(
    'details, started_ago',
    [
        pytest.param({'timed_out': True}, None, id='timed_out'),
        pytest.param({'not_found': True, 'timed_out': True}, None, id='not_found_timed_out'),
        # The server timed the attempt out before the worker's own timer did.
        pytest.param({'not_found': True}, timedelta(minutes=6), id='not_found_past_start_to_close'),
        pytest.param({'worker_shutdown': True}, None, id='worker_shutdown'),
    ],
)
async def test_an_abandoned_attempt_leaves_the_command_for_the_retry(
    tmp_path: Path, details: dict[str, bool], started_ago: timedelta | None
) -> None:
    # Temporal runs a timed-out or shut-down attempt again. The retry names the same job, so it attaches to the
    # command instead of finding it killed under it, or launching it a second time.
    toolset = _toolset()
    backend = LaunchWatch(tmp_path)
    env = None if started_ago is None else _activity(timedelta(minutes=5), started_ago=started_ago)
    command = _HELD
    await _cancel_while_waiting(backend, toolset, command, details, env)
    jobs = list((tmp_path / '.pydantic-ai-harness' / 'shell').iterdir())
    assert len(jobs) == 1
    pid = int((jobs[0] / 'handle').read_text().split()[0])
    os.kill(pid, 0)

    (tmp_path / 'release').touch()
    returned = await _activity(timedelta(minutes=5)).run(toolset.shell, _ctx(backend), command, timeout=200)
    assert isinstance(returned.return_value, str)
    assert _pid(returned.return_value) == pid
    # The retry did not launch the job, so no launcher saw its exit: the output is read, the exit code is not.
    assert 'finished' in returned.return_value and returned.return_value.endswith('"exit_code": null}')
    assert (tmp_path / 'launches.txt').read_text() == 'launch\n'


async def test_an_attempt_cancelled_as_its_command_starts_leaves_a_handle_for_the_retry(tmp_path: Path) -> None:
    # The launcher once let the wrapper start the command before it wrote the handle, so an attempt cancelled in
    # between left the command running with an empty handle: the retry could not attach and failed every time.
    toolset = _toolset()
    backend = HeldAfterRelease(tmp_path)
    await _cancel_while_waiting(backend, toolset, _HELD, {'timed_out': True})
    (job,) = (tmp_path / '.pydantic-ai-harness' / 'shell').iterdir()
    pid = int((job / 'handle').read_text().split()[0])
    os.kill(pid, 0)

    (tmp_path / 'release').touch()
    returned = await _activity(timedelta(minutes=5)).run(toolset.shell, _ctx(backend), _HELD, timeout=200)
    assert isinstance(returned.return_value, str)
    assert _pid(returned.return_value) == pid
    assert 'finished' in returned.return_value
    assert (tmp_path / 'launches.txt').read_text() == 'launch\n'


@pytest.mark.parametrize(
    'details, attempt',
    [
        pytest.param({'cancel_requested': True}, 'any', id='cancel_requested'),
        pytest.param({'paused': True}, 'any', id='paused'),
        # Before the start-to-close timeout, `not_found` alone means the workflow closed, as cancelling the run can.
        pytest.param({'not_found': True}, 'any', id='not_found_before_start_to_close'),
        pytest.param({'timed_out': True}, 'last', id='last_attempt'),
        pytest.param({'timed_out': True}, 'past_schedule_to_close', id='schedule_to_close'),
    ],
)
async def test_a_cancellation_with_no_retry_to_attach_still_stops_the_command(
    tmp_path: Path, details: dict[str, bool], attempt: str
) -> None:
    toolset = _toolset()
    backend = LaunchWatch(tmp_path)
    env = None
    if attempt == 'last':
        env = _activity(timedelta(minutes=5), attempt=2, retry_policy=RetryPolicy(maximum_attempts=2))
    elif attempt == 'past_schedule_to_close':
        env = _activity(
            timedelta(minutes=5), schedule_to_close=timedelta(minutes=5), scheduled_ago=timedelta(minutes=6)
        )
    await _cancel_while_waiting(backend, toolset, 'sleep 60', details, env)
    assert not any((tmp_path / '.pydantic-ai-harness' / 'shell').iterdir())


async def test_a_plain_run_in_a_users_own_activity_still_stops_the_command(tmp_path: Path) -> None:
    # Each attempt of the user's activity starts a new run, with a new job ID, so no retry would attach to the job.
    backend = LaunchWatch(tmp_path)
    capability = Shell[None](denied_commands=[], allow_interactive=True, tools=['shell'])
    env = _activity(timedelta(minutes=5))
    attempt = asyncio.ensure_future(
        env.run(call_tool, [capability], 'shell', {'command': 'sleep 60', 'timeout': 200}, workspace=backend)
    )
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await backend.job_started()
    env.cancel(ActivityCancellationDetails(timed_out=True))
    with pytest.raises(asyncio.CancelledError):
        await attempt
    assert not any((tmp_path / '.pydantic-ai-harness' / 'shell').iterdir())


async def test_outside_an_activity_a_cancellation_still_stops_the_command(tmp_path: Path) -> None:
    # With `temporalio` loaded but no activity running, as in a DBOS step or a plain run, nothing changes.
    toolset = _toolset()
    backend = LaunchWatch(tmp_path)
    call = asyncio.ensure_future(toolset.shell(_ctx(backend), 'sleep 60', timeout=200))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await backend.job_started()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert not any((tmp_path / '.pydantic-ai-harness' / 'shell').iterdir())


async def test_foreground_wait_makes_the_same_calls_however_slow_the_workspace(tmp_path: Path) -> None:
    # A durable engine returns a run's recorded workspace calls by position, so a recovered run, on a workspace
    # slower or faster than the first time, must make the same calls to be given their results. Outside an
    # activity the call emits no events, so nothing polls the output beside the launch.
    toolset = _toolset()
    calls: list[list[str]] = []
    for delay in (0, 0.2):
        work = tmp_path / str(delay)
        work.mkdir()
        workspace = SlowReads(work, delay)
        returned = await toolset.shell(_ctx(workspace), 'sleep 30', timeout=0.3)
        assert isinstance(returned.return_value, str)
        os.killpg(_pid(returned.return_value), signal.SIGKILL)
        assert returned.metadata == {'exit_code': None}
        calls.append(workspace.calls)
    assert calls[0] == calls[1]


async def test_a_retry_in_an_activity_with_no_timeout_counts_its_wait(tmp_path: Path) -> None:
    # With no activity timeout the retry counts its wait in sleeps, and ends it at the caller's `timeout`: the job
    # stays unpublished (hidden), so it runs on.
    toolset = _toolset()
    backend = PollWatch(tmp_path, hide_status=True)
    await _cancel_while_waiting(backend, toolset, _HELD, {'timed_out': True})
    returned = await _activity(None).run(toolset.shell, _ctx(backend), _HELD, timeout=0.3)
    (tmp_path / 'release').touch()
    assert isinstance(returned.return_value, str)
    assert returned.metadata == {'exit_code': None}
    assert returned.return_value.endswith('"exit_code": null}')


async def test_an_abandoned_retry_leaves_the_command_for_the_next_attempt(tmp_path: Path) -> None:
    toolset = _toolset()
    backend = PollWatch(tmp_path)
    await _cancel_while_waiting(backend, toolset, _HELD, {'timed_out': True})
    backend.polled = anyio.Event()
    env = _activity(timedelta(minutes=5))
    retry = asyncio.ensure_future(env.run(toolset.shell, _ctx(backend), _HELD, timeout=200))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await backend.polled.wait()
    env.cancel(ActivityCancellationDetails(timed_out=True))
    with pytest.raises(asyncio.CancelledError):
        await retry
    [job] = (tmp_path / '.pydantic-ai-harness' / 'shell').iterdir()
    os.kill(int((job / 'handle').read_text().split()[0]), 0)
    (tmp_path / 'release').touch()
