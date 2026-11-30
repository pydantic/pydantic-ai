"""The `shell` tool inside a Temporal activity: a wait that fits the activity's timeout, and a job that outlives an attempt.

Run in `ActivityEnvironment`, which gives the call the activity context a worker would, without a Temporal server:
these are about what the activity body does with its timeout and its cancellation, not about the workflow.
"""

from __future__ import annotations

import asyncio
import os
import signal
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import anyio
import pytest

from pydantic_ai.workspaces import LocalWorkspaceBackend, Workspace
from pydantic_ai_harness.shell import Shell, ShellToolset
from tests._timeouts import READINESS_WAIT_TIMEOUT

from .._tool_calls import call_tool

pytest.importorskip('temporalio')

from temporalio.activity import ActivityCancellationDetails
from temporalio.common import RetryPolicy
from temporalio.testing import ActivityEnvironment

from pydantic_ai_harness.temporal import TemporalRunContext

pytestmark = [pytest.mark.skipif(os.name == 'nt', reason='POSIX shell commands and process groups')]


class StatusPolls(LocalWorkspaceBackend):
    """Signals the first read of a job's `status.json`, so a test knows the call is waiting on its command.

    With `hang`, that read never returns, as on a workspace that stopped answering, so the call is still in it when
    its attempt is cancelled, however little time the attempt had.
    """

    def __init__(self, working_dir: Path, *, hang: bool = False) -> None:
        super().__init__(working_dir)
        self.polled = anyio.Event()
        self.hang = hang

    async def read_bytes(self, path: str) -> bytes:
        if Path(path).name == 'status.json' and not self.polled.is_set():
            self.polled.set()
            if self.hang:
                await anyio.sleep_forever()
        return await super().read_bytes(path)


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
    attempt: int = 1,
    retry_policy: RetryPolicy | None = None,
) -> ActivityEnvironment:
    """An activity attempt that started now and times out after `timeout`, if given.

    The activity was first scheduled `scheduled_ago`, and times out `schedule_to_close` after that, if given.
    """
    env = ActivityEnvironment()
    now = datetime.now(UTC)
    env.info = replace(
        env.info,
        started_time=now,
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
async def test_foreground_wait_ends_before_the_activity_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schedule_to_close: bool
) -> None:
    # The wait used to be counted in sleeps, so a 20 s `timeout` ran past a short activity timeout; Temporal then
    # retried the activity, and each attempt killed and launched the command again.
    monkeypatch.setattr('pydantic_ai_harness.shell._persistent._UNIT_RESERVE_MIN', 0.05)
    toolset = _toolset()
    short = timedelta(seconds=0.5)
    env = _activity(timedelta(minutes=5), schedule_to_close=short) if schedule_to_close else _activity(short)
    started = anyio.current_time()
    output = await env.run(toolset.shell, _ctx(LocalWorkspaceBackend(tmp_path)), 'sleep 60', timeout=20)
    elapsed = anyio.current_time() - started
    os.killpg(_pid(output), signal.SIGKILL)
    assert elapsed < 0.5
    assert '"exit_code": null' in output


@pytest.mark.parametrize('timeout', [timedelta(minutes=5), None], ids=['long', 'none'])
async def test_foreground_wait_keeps_the_callers_timeout_in_a_long_activity(
    tmp_path: Path, timeout: timedelta | None
) -> None:
    toolset = _toolset()
    env = _activity(timeout)
    output = await env.run(toolset.shell, _ctx(LocalWorkspaceBackend(tmp_path)), 'echo done', timeout=20)
    assert 'done' in output and '"exit_code": 0' in output


async def _cancel_while_waiting(
    backend: StatusPolls,
    toolset: ShellToolset[None],
    command: str,
    details: ActivityCancellationDetails,
    env: ActivityEnvironment | None = None,
) -> None:
    """Start `command` in an activity attempt and cancel the attempt with `details` once the call waits on it."""
    env = env or _activity(timedelta(minutes=5))
    attempt = asyncio.ensure_future(env.run(toolset.shell, _ctx(backend), command, timeout=200))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await backend.polled.wait()
    env.cancel(details)
    with pytest.raises(asyncio.CancelledError):
        await attempt


@pytest.mark.parametrize(
    'details',
    [
        pytest.param(ActivityCancellationDetails(timed_out=True), id='timed_out'),
        pytest.param(ActivityCancellationDetails(not_found=True, timed_out=True), id='not_found'),
        pytest.param(ActivityCancellationDetails(worker_shutdown=True), id='worker_shutdown'),
    ],
)
async def test_an_abandoned_attempt_leaves_the_command_for_the_retry(
    tmp_path: Path, details: ActivityCancellationDetails
) -> None:
    # Temporal runs a timed-out or shut-down attempt again. The retry names the same job, so it attaches to the
    # command instead of finding it killed under it, or launching it a second time.
    toolset = _toolset()
    backend = StatusPolls(tmp_path)
    command = 'echo launch >> launches.txt; while [ ! -e release ]; do sleep 0.05; done; echo finished'
    await _cancel_while_waiting(backend, toolset, command, details)
    jobs = list((tmp_path / '.pydantic-ai-harness' / 'shell').iterdir())
    assert len(jobs) == 1
    pid = int((jobs[0] / 'handle').read_text().split()[0])
    os.kill(pid, 0)

    (tmp_path / 'release').touch()
    output = await _activity(timedelta(minutes=5)).run(toolset.shell, _ctx(backend), command, timeout=200)
    assert _pid(output) == pid
    assert 'finished' in output and '"exit_code": 0' in output
    assert (tmp_path / 'launches.txt').read_text() == 'launch\n'


@pytest.mark.parametrize(
    'details, attempt',
    [
        pytest.param(ActivityCancellationDetails(cancel_requested=True), 'any', id='cancel_requested'),
        pytest.param(ActivityCancellationDetails(paused=True), 'any', id='paused'),
        pytest.param(ActivityCancellationDetails(timed_out=True), 'last', id='last_attempt'),
        pytest.param(ActivityCancellationDetails(timed_out=True), 'past_schedule_to_close', id='schedule_to_close'),
    ],
)
async def test_a_cancellation_with_no_retry_to_attach_still_stops_the_command(
    tmp_path: Path, details: ActivityCancellationDetails, attempt: str
) -> None:
    toolset = _toolset()
    backend = StatusPolls(tmp_path, hang=attempt == 'past_schedule_to_close')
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
    backend = StatusPolls(tmp_path)
    capability = Shell[None](denied_commands=[], allow_interactive=True, tools=['shell'])
    env = _activity(timedelta(minutes=5))
    attempt = asyncio.ensure_future(
        env.run(call_tool, [capability], 'shell', {'command': 'sleep 60', 'timeout': 200}, workspace=backend)
    )
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await backend.polled.wait()
    env.cancel(ActivityCancellationDetails(timed_out=True))
    with pytest.raises(asyncio.CancelledError):
        await attempt
    assert not any((tmp_path / '.pydantic-ai-harness' / 'shell').iterdir())


async def test_outside_an_activity_a_cancellation_still_stops_the_command(tmp_path: Path) -> None:
    # With `temporalio` loaded but no activity running, as in a DBOS step or a plain run, nothing changes.
    toolset = _toolset()
    backend = StatusPolls(tmp_path)
    call = asyncio.ensure_future(toolset.shell(_ctx(backend), 'sleep 60', timeout=200))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await backend.polled.wait()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert not any((tmp_path / '.pydantic-ai-harness' / 'shell').iterdir())


class HandleRecordedLate(LocalWorkspaceBackend):
    """Counts reads of a job's `handle`, and records `handle` before the second, as a launch in flight does later."""

    def __init__(self, working_dir: Path, handle: str | None) -> None:
        super().__init__(working_dir)
        self.handle = handle
        self.handle_reads = 0

    async def read_bytes(self, path: str) -> bytes:
        if Path(path).name == 'handle':
            self.handle_reads += 1
            if self.handle_reads == 2 and self.handle is not None:
                await super().write_bytes(path, self.handle.encode())
        return await super().read_bytes(path)


@pytest.mark.parametrize('recorded', [True, False], ids=['recorded', 'never-recorded'])
async def test_a_claim_without_a_handle_is_not_handed_to_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: bool
) -> None:
    # A claimed job directory without a handle used to ask the model to retry with the same tool call ID, which no
    # model can do: its new call launched the command a second time.
    monkeypatch.setattr('pydantic_ai_harness.shell._jobs._CLAIM_READS', 3)
    toolset = _toolset()
    first = HandleRecordedLate(tmp_path, None)
    output = await _activity(timedelta(minutes=5)).run(toolset.shell, _ctx(first), 'echo launch >> launches.txt')
    job = next((tmp_path / '.pydantic-ai-harness' / 'shell').iterdir())
    handle = (job / 'handle').read_text()
    (job / 'handle').unlink()

    retry = HandleRecordedLate(tmp_path, handle if recorded else None)
    env = _activity(timedelta(minutes=5))
    if recorded:
        assert _pid(await env.run(toolset.shell, _ctx(retry), 'echo launch >> launches.txt')) == _pid(output)
    else:
        with pytest.raises(RuntimeError, match='is claimed by an earlier launch of this tool call that recorded no'):
            await env.run(toolset.shell, _ctx(retry), 'echo launch >> launches.txt')
        assert retry.handle_reads == 3
    assert (tmp_path / 'launches.txt').read_text() == 'launch\n'
