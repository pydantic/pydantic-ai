"""Tests for waking an idle Pax session when a background shell job finishes."""

from __future__ import annotations

import os
import shlex
import sys
from collections.abc import Iterator
from io import StringIO
from pathlib import Path

import anyio
import pytest
from prompt_toolkit.history import InMemoryHistory
from rich.console import Console

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.capabilities import AbstractCapability, CombinedCapability, Hooks, LocalWorkspace, ValidatedToolArgs
from pydantic_ai.messages import ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.workspaces import LocalWorkspaceBackend, WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.guardrails import GuardrailResult, ToolGuardrail, ToolResultInfo
from pydantic_ai_harness.shell import (
    Shell,
    ShellJobWatcher,
)
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.capability_guard import PluginGuard
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptBuffer
from pydantic_ai_pax.ui.prompt.terminal import Terminal
from tests.harness.shell._context import (
    bounded_until,
    fake_job as _fake_job,
    job_notices as _job_notices,
    kill_jobs,
    open_gate as _open_gate,
    release_fifo as _release_fifo,
    streamed,
)
from tests.pax.test_live_prompt import editor

from .._timeouts import READINESS_WAIT_TIMEOUT

_requires_posix = pytest.mark.skipif(sys.platform == 'win32', reason='FIFO test gate requires POSIX')


@pytest.fixture(autouse=True)
def _end_shell_jobs(tmp_path: Path) -> Iterator[None]:
    """Kill any job a test leaves running: it is detached from pytest."""
    yield
    kill_jobs(tmp_path)


def marker_tool(agent: Agent[None, str]) -> None:
    """Register the no-op `marker` tool these wake tests call to keep a run going without spawning processes."""

    @agent.tool_plain
    def marker(tool_call_id: str) -> str:
        """Echo the marker back."""
        return tool_call_id


_MARKER = ToolCallPart('marker', {'tool_call_id': 'marker'})


async def _wait_until_idle(shell: SessionRuntime[None, str]) -> None:
    idle = anyio.Event()

    def _check() -> None:
        if not shell.turning and not shell.handling:
            idle.set()

    unsubscribe = shell.process.live.subscribe(_check)
    try:
        _check()
        await idle.wait()
    finally:
        unsubscribe()


async def _wait_until_conversation_is(shell: SessionRuntime[None, str], target_conv_id: str) -> None:
    matched = anyio.Event()

    def _check() -> None:
        if shell.session.summary.id == target_conv_id and not shell.turning and not shell.handling:
            matched.set()

    unsubscribe = shell.process.live.subscribe(_check)
    try:
        _check()
        await matched.wait()
    finally:
        unsubscribe()


async def _wait_until_conversation_changes(shell: SessionRuntime[None, str], old_conv_id: str) -> None:
    changed = anyio.Event()

    def _check() -> None:
        if shell.session.summary.id != old_conv_id and not shell.turning and not shell.handling:
            changed.set()

    unsubscribe = shell.process.live.subscribe(_check)
    try:
        _check()
        await changed.wait()
    finally:
        unsubscribe()


def _make_shell(
    tmp_path: Path,
    agent: Agent[None, str],
) -> SessionRuntime[None, str]:
    store = SettingsStore(tmp_path / 'settings.db')
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model=None, permissions='full', code_mode=False),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    shell.shown_in(None)
    return shell


def _extract_command_id(messages: list[ModelMessage]) -> str:
    return next(
        part.content.split('ID: ', 1)[1].strip()
        for msg in reversed(messages)
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and isinstance(part.content, str) and 'ID: ' in part.content
    )


def _extract_status_path(messages: list[ModelMessage]) -> str:
    return next(
        line.split('Status: ', 1)[1].strip()
        for msg in reversed(messages)
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and isinstance(part.content, str)
        for line in part.content.splitlines()
        if line.startswith('Status: ')
    )


def _extract_stop_command(messages: list[ModelMessage], tool_call_id: str) -> str:
    """The command that `shell` call's result told the model to run to stop its job."""
    return next(
        part.content.split('supervisor; use `', 1)[1].split('`', 1)[0]
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and part.tool_call_id == tool_call_id and isinstance(part.content, str)
    )


def _extract_pid(messages: list[ModelMessage]) -> int:
    return next(
        int(line.split('PID: ', 1)[1].split(' ', 1)[0])
        for msg in reversed(messages)
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and isinstance(part.content, str)
        for line in part.content.splitlines()
        if line.startswith('PID: ')
    )


def _user_prompts(messages: list[ModelMessage]) -> list[UserPromptPart]:
    return [
        part
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, UserPromptPart)
    ]


def _tool_returns(messages: list[ModelMessage], tool_name: str) -> list[ToolReturnPart]:
    return [
        part
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == tool_name
    ]


@_requires_posix
async def test_turn_ending_with_job_still_running_keeps_watch_until_finish(tmp_path: Path) -> None:
    """A run that only checks a still-running job's log keeps its watch; the finish still wakes the session.

    Not a VCR test: a scripted model drives the turns, and what is pinned is Pax waking and delivering around
    real background jobs, not a provider exchange.
    """
    output_path = tmp_path / 'build.log'
    output_path.write_text('build-done\n')
    finished = anyio.Event()
    turn_step = 0
    first_turn_done = anyio.Event()
    woken_done = anyio.Event()

    async def status_fn() -> tuple[bool, int | None]:
        if not finished.is_set():
            return True, None
        return False, 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            # Register before the tail runs, so the watched job's output is what this run's `shell` result shows.
            shell.shell_jobs.on_job_started(
                _fake_job(
                    job_id='1' * 32,
                    conversation_id=shell.session.summary.id,
                    tool_call_id='bg_check',
                    output_path=str(output_path),
                    status=status_fn,
                )
            )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'shell',
                        {'command': f'tail -n 20 {shlex.quote(str(output_path))}', 'mode': 'foreground'},
                        tool_call_id='check_progress',
                    )
                ]
            )
        if turn_step == 2:
            first_turn_done.set()
            return ModelResponse(parts=[TextPart('Build still running.')])
        woken_done.set()
        return ModelResponse(parts=[TextPart('Build finished.')])

    agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[], tools=['shell'])])
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('run build and check progress')
            await first_turn_done.wait()
            await _wait_until_idle(shell)
            # The turn ended while the job was still running; no notice yet and the watch survives: finishing it wakes below.
            assert _job_notices(shell.session.messages) == []
            finished.set()
            await woken_done.wait()
            await _wait_until_idle(shell)
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 3
    notices = _job_notices(shell.session.messages)
    assert len(notices) == 1
    assert notices[0].tool_call_id == 'bg_check'
    assert notices[0].exit_code == 0


@_requires_posix
async def test_turn_ending_after_tailing_finished_job_log_still_delivers_completion(tmp_path: Path) -> None:
    """Tailing the log just after a job exits does not settle it: the model never saw the exit code, so the pending completion still wakes the turn.

    Not a VCR test: a scripted model drives the turns, and what is pinned is Pax waking and delivering around
    real background jobs, not a provider exchange.
    """
    output_path = tmp_path / 'build.log'
    output_path.write_text('build-done\n')
    turn_step = 0
    first_turn_done = anyio.Event()
    woken_done = anyio.Event()

    async def status_done() -> tuple[bool, int | None]:
        return False, 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            cid = shell.session.summary.id
            # Register from the model step: this is still before any run receiver exists, so the completion pends.
            shell.shell_jobs.on_job_started(
                _fake_job(
                    job_id='2' * 32,
                    conversation_id=cid,
                    tool_call_id='bg_tail',
                    output_path=str(output_path),
                    status=status_done,
                )
            )
            while not shell.shell_jobs.waiting(cid):
                await anyio.lowlevel.checkpoint()
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'shell',
                        {'command': f'tail -n 20 {shlex.quote(str(output_path))}', 'mode': 'foreground'},
                        tool_call_id='tail_after_exit',
                    )
                ]
            )
        if turn_step == 2:
            first_turn_done.set()
            return ModelResponse(parts=[TextPart('Build looks done.')])
        woken_done.set()
        return ModelResponse(parts=[TextPart('Build finished.')])

    agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[], tools=['shell'])])
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            # The job finishes before the tail step; the tail shows the log but not the exit code.
            shell.send_input('run build, tail it after it exits, end turn')
            await first_turn_done.wait()
            await _wait_until_idle(shell)
            # Run end drained the pending completion as one notice (not settled), so the wake turn follows.
            notices = _job_notices(shell.session.messages)
            assert len(notices) == 1 and notices[0].exit_code == 0
            await woken_done.wait()
            await _wait_until_idle(shell)
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 3
    notices = _job_notices(shell.session.messages)
    assert len(notices) == 1
    assert notices[0].tool_call_id == 'bg_tail'
    assert notices[0].exit_code == 0


@_requires_posix
async def test_idle_session_wakes_on_persistent_shell_background_job_finish(tmp_path: Path) -> None:
    """When a background `shell` job finishes while Pax is idle, one automated turn notifies the model to read its log.

    Not a VCR test: a scripted model drives the turns, and what is pinned is Pax waking and delivering around
    real background jobs, not a provider exchange.
    """
    output_path = tmp_path / 'build.log'
    output_path.write_text('build-ok\n')
    finished = anyio.Event()
    turn_step = 0
    first_turn_done = anyio.Event()
    woken_done = anyio.Event()
    shell_description = ''
    turn_instructions = ''

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step, shell_description, turn_instructions
        turn_step += 1
        if turn_step == 1:
            shell_def = next(tool for tool in info.function_tools if tool.name == 'shell')
            shell_description = shell_def.description or ''
            turn_instructions = info.instructions or ''
            # Register from the model step: still this conversation's run, so the watch pends if finished.
            cid = shell.session.summary.id

            async def status_fn() -> tuple[bool, int | None]:
                if not finished.is_set():
                    return True, None
                return False, 0

            shell.shell_jobs.on_job_started(
                _fake_job(
                    job_id='3' * 32,
                    conversation_id=cid,
                    tool_call_id='call_bg_1',
                    output_path=str(output_path),
                    status=status_fn,
                )
            )
            first_turn_done.set()
            return ModelResponse(parts=[TextPart('Running in background.')])
        if turn_step == 2:
            last_request = messages[-1]
            assert isinstance(last_request, ModelRequest)
            # Core renders `ShellJobFinishedPart` into a `UserPromptPart` before `Model.request_stream`.
            notice_text = '\n'.join(
                part.content
                for part in last_request.parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            )
            path = notice_text.split('its output log is `', 1)[1].split('`', 1)[0]
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'shell',
                        {'command': f'cat {shlex.quote(path)}', 'mode': 'foreground'},
                        tool_call_id='call_read_log',
                    )
                ]
            )
        woken_done.set()
        return ModelResponse(parts=[TextPart('Background job finished.')])

    agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[], tools=['shell'])])
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            # The fake is registered by `respond` step 1 above; finishing it below wakes the idle session.
            shell.send_input('run build in background')
            await first_turn_done.wait()
            await _wait_until_idle(shell)
            finished.set()
            await woken_done.wait()
            await _wait_until_idle(shell)
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 3

    user_prompts = _user_prompts(shell.session.messages)
    assert len(user_prompts) == 1
    assert user_prompts[0].content == 'run build in background'

    notices = _job_notices(shell.session.messages)
    assert len(notices) == 1
    assert notices[0].launch_tool == 'shell'
    assert notices[0].tool_call_id == 'call_bg_1'
    assert notices[0].exit_code == 0
    assert notices[0].output_path == str(output_path)
    assert str(output_path) in notices[0].content
    assert 'exit code 0' in notices[0].content
    assert 'build-ok' not in notices[0].content
    # While the watcher is active, `ShellJobReports.prepare_tools` rewrites `shell`'s description sentence.
    assert 'No notification arrives when a background job finishes.' not in shell_description
    assert 'Background jobs started this session notify automatically; see instructions.' in shell_description
    assert 'notify you automatically when they finish' not in shell_description
    assert (
        'Background shell jobs you start in this session notify you automatically when they finish' in turn_instructions
    )
    assert 'Jobs started before a restart' in turn_instructions

    # The wake turn's `shell` call read the fake job's log back (the notice itself carries no output).
    shell_returns = _tool_returns(shell.session.messages, 'shell')
    assert len(shell_returns) == 1
    assert isinstance(shell_returns[0].content, str)
    assert 'build-ok' in shell_returns[0].content


@_requires_posix
async def test_idle_session_wakes_on_start_command_finish_and_collects_via_check_command(tmp_path: Path) -> None:
    """`start_command` jobs wake an idle session with a `check_command` hint so output flows through real tools.

    Not a VCR test: a scripted model drives the turns, and what is pinned is Pax waking and delivering around
    real background jobs, not a provider exchange.
    """
    gate = tmp_path / 'gate'
    os.mkfifo(gate)
    command = f'cat {shlex.quote(str(gate))}; printf "token=$API_TOKEN\\n"; printf "boom\\n" >&2; exit 7'
    turn_step = 0
    first_turn_done = anyio.Event()
    woken_done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(
                parts=[ToolCallPart('start_command', {'command': command}, tool_call_id='call_start_1')]
            )
        if turn_step == 2:
            first_turn_done.set()
            return ModelResponse(parts=[TextPart('Started job.')])
        if turn_step == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'check_command', {'command_id': _extract_command_id(messages)}, tool_call_id='call_check_1'
                    )
                ]
            )
        woken_done.set()
        return ModelResponse(parts=[TextPart('Saw failure.')])

    agent = Agent(
        streamed(respond),
        capabilities=[Shell(denied_commands=[], secret_env={'API_TOKEN': 'secret-xyz-999'})],
    )
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('start check')
            await first_turn_done.wait()
            await _wait_until_idle(shell)
            await _open_gate(gate)
            await woken_done.wait()
            await _wait_until_idle(shell)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            shell.send_input('/exit')

    reason = None
    try:
        reason = None
        async with anyio.create_task_group() as tg:
            tg.start_soon(drive)
            reason = await shell.loop()
    finally:
        _release_fifo(gate)

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 4
    assert len(_user_prompts(shell.session.messages)) == 1

    notices = _job_notices(shell.session.messages)
    assert len(notices) == 1
    assert notices[0].launch_tool == 'start_command'
    assert notices[0].tool_call_id == 'call_start_1'
    assert notices[0].exit_code == 7
    assert 'check_command' in notices[0].content
    assert 'secret-xyz-999' not in notices[0].content
    assert 'boom' not in notices[0].content

    checks = _tool_returns(shell.session.messages, 'check_command')
    assert len(checks) == 1
    assert isinstance(checks[0].content, str)
    assert '[REDACTED:API_TOKEN]' in checks[0].content
    assert 'secret-xyz-999' not in checks[0].content
    assert '[stderr]\nboom' in checks[0].content
    assert '[exit code: 7]' in checks[0].content


@_requires_posix
async def test_foreground_shell_timeout_wakes_while_fast_foreground_does_not(tmp_path: Path) -> None:
    """A fast foreground `shell` call never wakes; a foreground call that outlives its timeout keeps running as a
    background job and wakes once it finishes.

    Not a VCR test: a scripted model drives the turns, and what is pinned is Pax waking and delivering around
    real background jobs, not a provider exchange.
    """
    gate = tmp_path / 'gate'
    os.mkfifo(gate)
    slow_command = f'cat {shlex.quote(str(gate))}; printf "late-done\\n"'
    turn_step = 0
    first_done = anyio.Event()
    second_done = anyio.Event()
    woken_done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(
                parts=[ToolCallPart('shell', {'command': 'true', 'mode': 'foreground'}, tool_call_id='c1')]
            )
        if turn_step == 2:
            first_done.set()
            return ModelResponse(parts=[TextPart('Quick finished.')])
        if turn_step == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'shell',
                        {'command': slow_command, 'mode': 'foreground', 'timeout': 0.05},
                        tool_call_id='c2',
                    )
                ]
            )
        if turn_step == 4:
            second_done.set()
            return ModelResponse(parts=[TextPart('Still running.')])
        woken_done.set()
        return ModelResponse(parts=[TextPart('Late command done.')])

    agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[], tools=['shell'])])
    marker_tool(agent)
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            # A fast foreground `shell` emits no background event, so no watch and no wake turn merge.
            shell.send_input('run fast')
            await first_done.wait()
            await _wait_until_idle(shell)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert turn_step == 2

            shell.send_input('run slow')
            await second_done.wait()
            await _wait_until_idle(shell)
            assert turn_step == 4

            await _open_gate(gate)
            await woken_done.wait()
            await _wait_until_idle(shell)
            shell.send_input('/exit')

    try:
        reason = None
        async with anyio.create_task_group() as tg:
            tg.start_soon(drive)
            reason = await shell.loop()
    finally:
        _release_fifo(gate)

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 5
    notices = _job_notices(shell.session.messages)
    assert len(notices) == 1
    assert notices[0].tool_call_id == 'c2'
    assert notices[0].exit_code == 0


@_requires_posix
async def test_stop_command_suppresses_wake(tmp_path: Path) -> None:
    """Stopping a `start_command` job cancels a live watch or drops an already-polled notice without waking.

    Not a VCR test: a scripted model drives the turns, and what is pinned is Pax waking and delivering around
    real background jobs, not a provider exchange.
    """
    turn_step = 0
    turn1_done = anyio.Event()
    job2_started = anyio.Event()
    proceed_stop2 = anyio.Event()
    turn2_done = anyio.Event()
    cid = ''

    gate1 = tmp_path / 'gate1-stop'
    os.mkfifo(gate1)
    gate2 = tmp_path / 'gate2-stop'
    os.mkfifo(gate2)
    cmd1 = f'cat {shlex.quote(str(gate1))}'
    cmd2 = f'cat {shlex.quote(str(gate2))}'

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step, cid
        turn_step += 1
        if turn_step == 1:
            cid = shell.session.summary.id
            return ModelResponse(parts=[ToolCallPart('start_command', {'command': cmd1}, tool_call_id='s1')])
        if turn_step == 2:
            return ModelResponse(parts=[_MARKER])
        if turn_step == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart('stop_command', {'command_id': _extract_command_id(messages)}, tool_call_id='stop1')
                ]
            )
        if turn_step == 4:
            turn1_done.set()
            return ModelResponse(parts=[TextPart('Stopped running job.')])
        if turn_step == 5:
            return ModelResponse(parts=[ToolCallPart('start_command', {'command': cmd2}, tool_call_id='s2')])
        if turn_step == 6:
            job2_started.set()
            await proceed_stop2.wait()
            return ModelResponse(
                parts=[
                    ToolCallPart('stop_command', {'command_id': _extract_command_id(messages)}, tool_call_id='stop2')
                ]
            )
        if turn_step == 7:
            turn2_done.set()
            return ModelResponse(parts=[TextPart('Stopped finished job.')])
        return ModelResponse(parts=[TextPart('unexpected')])  # pragma: no cover

    agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[], secret_env={})])
    marker_tool(agent)
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            # Case 1: collection cancels a live watch before the job finishes.
            shell.send_input('start and stop running')
            await turn1_done.wait()
            await _wait_until_idle(shell)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert not shell.shell_jobs.waiting(shell.session.summary.id)
            assert turn_step == 4

            # Case 2: job finishes and the watcher polls it BEFORE collection and BEFORE run end.
            shell.send_input('start finish then stop')
            await job2_started.wait()
            await _open_gate(gate2)
            # The watcher has recorded the finish (a pending notice) before `stop_command` collects the job.
            while not shell.shell_jobs.waiting(shell.session.summary.id):
                await anyio.lowlevel.checkpoint()
            proceed_stop2.set()
            await turn2_done.wait()
            await _wait_until_idle(shell)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert not shell.shell_jobs.waiting(shell.session.summary.id)
            assert turn_step == 7
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 7
    assert _job_notices(shell.session.messages) == []


@_requires_posix
async def test_job_finishing_mid_turn_delivers_when_idle_without_extra_turn(tmp_path: Path) -> None:
    """A background job finishing before the launching turn ends delivers its notice `when_idle` in that same turn.

    Not a VCR test: a scripted model drives the turns, and what is pinned is Pax waking and delivering around
    real background jobs, not a provider exchange.
    """
    output_path = tmp_path / 'mid.log'
    output_path.write_text('mid-turn-ok\n')
    finished = anyio.Event()
    turn_step = 0
    mid_turn_ready = anyio.Event()
    turn_finished = anyio.Event()
    proceed_second_step = anyio.Event()
    cid = ''

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step, cid
        turn_step += 1
        if turn_step == 1:
            cid = shell.session.summary.id

            async def status_fn() -> tuple[bool, int | None]:
                if not finished.is_set():
                    return True, None
                return False, 0

            shell.shell_jobs.on_job_started(
                _fake_job(
                    job_id='7' * 32,
                    conversation_id=cid,
                    launch_tool='start_command',
                    tool_call_id='mid_1',
                    output_path=str(output_path),
                    status=status_fn,
                )
            )
            return ModelResponse(parts=[_MARKER])
        if turn_step == 2:
            mid_turn_ready.set()
            # The watcher has polled the finished job and delivered it `when_idle` by now.
            while not shell.shell_jobs.waiting(cid):
                await anyio.lowlevel.checkpoint()
            await proceed_second_step.wait()
            return ModelResponse(parts=[TextPart('Initial answer before idle delivery.')])
        if turn_step == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'shell',
                        {'command': f'cat {shlex.quote(str(output_path))}', 'mode': 'foreground'},
                        tool_call_id='mid_read',
                    )
                ]
            )
        turn_finished.set()
        return ModelResponse(parts=[TextPart('Collected mid-turn result.')])

    agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[], tools=['shell'])])
    marker_tool(agent)
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('launch and finish mid-turn')
            await mid_turn_ready.wait()
            finished.set()
            proceed_second_step.set()
            await turn_finished.wait()
            await _wait_until_idle(shell)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 4
    notices = _job_notices(shell.session.messages)
    assert len(notices) == 1
    assert 'check_command' in notices[0].content
    reads = _tool_returns(shell.session.messages, 'shell')
    assert len(reads) == 1
    assert isinstance(reads[0].content, str) and 'mid-turn-ok' in reads[0].content
    # Delivered in the same run (same `run_id` as the initial user request), not a separate automated turn.
    request_run_ids = {
        msg.run_id for msg in shell.session.messages if isinstance(msg, ModelRequest) and msg.run_id is not None
    }
    assert len(request_run_ids) == 1


async def test_multiple_idle_jobs_coalesce_into_one_automated_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two jobs finishing while idle coalesce into one automated turn delivering both completion hints.

    Each job has its own watcher task, so the first one to see its job finish wakes the session on its own.
    The woken turn would race the second job's poll: if it starts first, the second notice arrives
    `'when_idle'` into that turn and costs it an extra model request. The wake is held until both jobs
    have reported, so both notices are pending when the woken turn starts.

    Not a VCR test: a scripted model drives the turns, and what is pinned is Pax waking and delivering around
    real background jobs, not a provider exchange.
    """
    finished = anyio.Event()
    first_done = anyio.Event()
    woken_done = anyio.Event()
    turn_step = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            cid = shell.session.summary.id

            async def status_done() -> tuple[bool, int | None]:
                if not finished.is_set():
                    return True, None
                return False, 0

            async def status_nonzero() -> tuple[bool, int | None]:
                if not finished.is_set():
                    return True, None
                return False, 2

            # Both finished-pending notices must coalesce into one automated wake turn.
            shell.shell_jobs.on_job_started(
                _fake_job(
                    job_id='1' * 32,
                    conversation_id=cid,
                    launch_tool='start_command',
                    tool_call_id='c1',
                    status=status_done,
                )
            )
            shell.shell_jobs.on_job_started(
                _fake_job(
                    job_id='2' * 32,
                    conversation_id=cid,
                    launch_tool='start_command',
                    tool_call_id='c2',
                    status=status_nonzero,
                )
            )
            first_done.set()
            return ModelResponse(parts=[TextPart('Ready.')])
        woken_done.set()
        return ModelResponse(parts=[TextPart('Handled both jobs.')])

    agent = Agent(streamed(respond))
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    # The watcher calls `wake()` once per job it records finished while idle: hold the first call until
    # the second, so the woken turn starts with both notices pending whichever job's poll comes first.
    wake = shell.wake
    wake_calls = 0

    def wake_once_both_finished() -> bool:
        nonlocal wake_calls
        wake_calls += 1
        return wake() if wake_calls == 2 else True

    monkeypatch.setattr(shell, 'wake', wake_once_both_finished)

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            # The fakes are registered by `respond` step 1 above; finishing them wakes the session once.
            shell.send_input('seed history')
            await first_done.wait()
            await _wait_until_idle(shell)
            finished.set()
            await woken_done.wait()
            await _wait_until_idle(shell)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    assert wake_calls == 2
    assert turn_step == 2
    notices = _job_notices(shell.session.messages)
    assert {part.tool_call_id for part in notices} == {'c1', 'c2'}
    assert all('check_command' in part.content for part in notices)
    by_call = {part.tool_call_id: part for part in notices}
    assert 'exit code 0' in by_call['c1'].content
    assert 'exit code 2' in by_call['c2'].content


@_requires_posix
async def test_conversation_switch_resume_wakes_and_line_mode_does_not_wake(tmp_path: Path) -> None:
    """`/new` keeps watches silent on the new conversation; `/resume` back wakes with the pending notice.

    Not a VCR test: a scripted model drives the turns, and what is pinned is Pax waking and delivering around
    real background jobs, not a provider exchange.
    """
    finished = anyio.Event()
    turn_step = 0
    first_done = anyio.Event()
    resumed_wake_done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            cid = shell.session.summary.id

            async def status_fn() -> tuple[bool, int | None]:
                if not finished.is_set():
                    return True, None
                return False, 0

            shell.shell_jobs.on_job_started(
                _fake_job(
                    job_id='8' * 32,
                    conversation_id=cid,
                    launch_tool='start_command',
                    tool_call_id='old_bg',
                    status=status_fn,
                )
            )
            return ModelResponse(parts=[_MARKER])
        if turn_step == 2:
            first_done.set()
            return ModelResponse(parts=[TextPart('Started in old conv.')])
        if turn_step == 3:
            return ModelResponse(parts=[_MARKER])
        resumed_wake_done.set()
        return ModelResponse(parts=[TextPart('Collected after resume.')])

    agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[], tools=['shell'])])
    marker_tool(agent)
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('start old job')
            await first_done.wait()
            await _wait_until_idle(shell)
            old_conv_id = shell.session.summary.id

            # Switch away with `/new`: job finishes while on the new conversation and must NOT wake it.
            shell.send_input('/new')
            await _wait_until_conversation_changes(shell, old_conv_id)
            new_conv_id = shell.session.summary.id
            finished.set()
            # Mid-run the watcher pends the completion; with nobody on `old_conv_id` no wake follows.
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert not shell.shell_jobs.waiting(new_conv_id)
            assert turn_step == 2

            # Resume the original conversation in the same process: pending notice wakes it immediately.
            shell.send_input(f'/resume {old_conv_id}')
            await _wait_until_conversation_is(shell, old_conv_id)
            await resumed_wake_done.wait()
            await _wait_until_idle(shell)
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 4
    notices = _job_notices(shell.session.messages)
    assert len(notices) == 1
    assert notices[0].tool_call_id == 'old_bg'

    # Line-mode terminal (`can_wake is False`) ignores started jobs and adds no notification instruction.
    line_instructions = ''

    async def line_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal line_instructions
        line_instructions = info.instructions or ''
        return ModelResponse(parts=[TextPart('ok')])

    line_shell = create_shell(
        Agent(streamed(line_respond), capabilities=[Shell(denied_commands=[], tools=['shell'])]),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model=None, permissions='full', code_mode=False),
        store=SettingsStore(tmp_path / 'line.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    terminal: Terminal[None, str] = Terminal(
        console=Console(file=StringIO()),
        transcript=TranscriptBuffer(),
        history=InMemoryHistory(),
    )
    line_shell.shown_in(terminal)
    assert line_shell.can_wake is False
    async with line_shell.shell_jobs.opened():
        assert line_shell.shell_jobs.active is False
        line_shell.session.shell_jobs = line_shell.shell_jobs
        await line_shell.session.prompt('check instructions')
        assert 'notify you automatically' not in line_instructions

        async def status_ok() -> tuple[bool, int | None]:  # pragma: no cover
            return False, 0

        line_shell.shell_jobs.on_job_started(_fake_job(conversation_id=line_shell.session.summary.id, status=status_ok))
        assert not line_shell.shell_jobs.waiting(line_shell.session.summary.id)
    await line_shell.close('exit')


@_requires_posix
async def test_woken_check_command_runs_all_after_tool_execute_hooks(tmp_path: Path) -> None:
    """Collecting woken output via `check_command` runs every `after_tool_execute` hook without double-running.

    Not a VCR test: a scripted model drives the turns, and what is pinned is Pax waking and delivering around
    real background jobs, not a provider exchange.
    """
    gate1 = tmp_path / 'gate1'
    gate2 = tmp_path / 'gate2'
    os.mkfifo(gate1)
    os.mkfifo(gate2)
    cmd1 = f'cat {shlex.quote(str(gate1))}; printf "first=SUPER_SECRET_1\n"'
    cmd2 = f'cat {shlex.quote(str(gate2))}; printf "second=SUPER_SECRET_2\n"'

    hook_calls: list[str] = []

    def guardrail_redact(info: ToolResultInfo) -> GuardrailResult:
        hook_calls.append(f'guardrail:{info.name}')
        return GuardrailResult.replace(str(info.result).replace('SUPER_SECRET_', '[GUARD_REDACTED_]'))

    hooks: Hooks[None] = Hooks()

    @hooks.on.after_tool_execute
    async def user_hook(
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        if call.tool_name == 'check_command':
            hook_calls.append('user_hook:check_command')
            return f'{result}\n[user-hook-checked]'
        return result

    class _CustomAfterToolCap(AbstractCapability[object]):
        async def after_tool_execute(
            self,
            ctx: RunContext[object],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: ValidatedToolArgs,
            result: object,
        ) -> object:
            if call.tool_name == 'check_command':
                hook_calls.append('custom_cap:check_command')
                return f'{result}\n[custom-cap-checked]'
            return result

    turn_step = 0
    started_first = anyio.Event()
    proceed_check = anyio.Event()
    turn1_done = anyio.Event()
    turn2_done = anyio.Event()
    woken_done = anyio.Event()
    started_id = ''

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step, started_id
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(parts=[ToolCallPart('start_command', {'command': cmd1}, tool_call_id='st_1')])
        if turn_step == 2:
            started_id = _extract_command_id(messages)
            started_first.set()
            # Let the watcher poll the finished job before `check_command` collects it.
            while not shell.shell_jobs.waiting(shell.session.summary.id):
                await anyio.lowlevel.checkpoint()
            await proceed_check.wait()
            return ModelResponse(
                parts=[ToolCallPart('check_command', {'command_id': started_id}, tool_call_id='chk_1')]
            )
        if turn_step == 3:
            turn1_done.set()
            return ModelResponse(parts=[TextPart('Checked first job.')])
        if turn_step == 4:
            return ModelResponse(parts=[ToolCallPart('start_command', {'command': cmd2}, tool_call_id='st_2')])
        if turn_step == 5:
            turn2_done.set()
            return ModelResponse(parts=[TextPart('Started second job.')])
        if turn_step == 6:
            return ModelResponse(
                parts=[
                    ToolCallPart('check_command', {'command_id': _extract_command_id(messages)}, tool_call_id='chk_2')
                ]
            )
        woken_done.set()
        return ModelResponse(parts=[TextPart('Handled second job.')])

    agent = Agent(
        streamed(respond),
        deps_type=type(None),
        capabilities=[
            Shell(denied_commands=[]),
            PluginGuard(
                CombinedCapability([ToolGuardrail(result_guard=guardrail_redact, tools=['check_command'])]),
                plugin='test-guards',
            ),
            hooks,
            _CustomAfterToolCap(),
        ],
    )
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            # Job 1 finishes and watcher polls it BEFORE `check_command`: `CommandCollectedEvent` suppresses the notice.
            shell.send_input('run and check first')
            await started_first.wait()
            await _open_gate(gate1)
            proceed_check.set()
            await turn1_done.wait()
            await _wait_until_idle(shell)
            assert set(hook_calls) == {
                'guardrail:check_command',
                'user_hook:check_command',
                'custom_cap:check_command',
            }
            assert len(hook_calls) == 3
            assert _job_notices(shell.session.messages) == []

            # Job 2 finishes while idle: Pax wakes with a hint and `check_command` runs every real hook.
            shell.send_input('run second while idle')
            await turn2_done.wait()
            await _wait_until_idle(shell)
            await _open_gate(gate2)
            await woken_done.wait()
            await _wait_until_idle(shell)
            shell.send_input('/exit')

    reason = None
    try:
        reason = None
        async with anyio.create_task_group() as tg:
            tg.start_soon(drive)
            reason = await shell.loop()
    finally:
        _release_fifo(gate1)
        _release_fifo(gate2)

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 7
    assert len(hook_calls) == 6
    notices = _job_notices(shell.session.messages)
    assert len(notices) == 1
    assert 'SUPER_SECRET_2' not in notices[0].content
    checks = _tool_returns(shell.session.messages, 'check_command')
    assert len(checks) == 2
    assert isinstance(checks[1].content, str)
    assert '[GUARD_REDACTED_]2' in checks[1].content
    assert 'SUPER_SECRET_2' not in checks[1].content
    assert '[user-hook-checked]' in checks[1].content
    assert '[custom-cap-checked]' in checks[1].content


@_requires_posix
async def test_persistent_shell_kill_in_same_turn_delivers_completion_once(tmp_path: Path) -> None:
    """Killing a `shell` job mid-turn delivers its completion exactly once; `kill -0` does not settle a running job.

    Not a VCR test: a scripted model drives the turns, and what is pinned is Pax waking and delivering around
    real background jobs, not a provider exchange.
    """
    gate = tmp_path / 'gate'
    os.mkfifo(gate)
    command = f'cat {shlex.quote(str(gate))}; printf "never-reported\n"'
    turn_step = 0
    turn_done = anyio.Event()
    woken_done = anyio.Event()
    status_path = ''

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step, status_path
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(
                parts=[ToolCallPart('shell', {'command': command, 'mode': 'background'}, tool_call_id='bg_1')]
            )
        if turn_step == 2:
            pid = _extract_pid(messages)
            status_path = _extract_status_path(messages)
            return ModelResponse(
                parts=[ToolCallPart('shell', {'command': f'kill -0 {pid}', 'mode': 'foreground'}, tool_call_id='probe')]
            )
        if turn_step == 3:
            running = f'grep -q \'"exit_code": null\' {shlex.quote(status_path)} 2>/dev/null'
            stop = _extract_stop_command(messages, 'bg_1')
            wait_stop = f'{stop}; {bounded_until(f"! {running}")}'
            return ModelResponse(
                parts=[ToolCallPart('shell', {'command': wait_stop, 'mode': 'foreground'}, tool_call_id='stop_it')]
            )
        if turn_step == 4:
            turn_done.set()
            return ModelResponse(parts=[TextPart('Killed the job.')])
        woken_done.set()
        return ModelResponse(parts=[TextPart('Job killed.')])

    agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[], tools=['shell'])])
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('start and kill')
            await turn_done.wait()
            await _wait_until_idle(shell)
            # The kill wait-loop showed only its own call's status, so the target's completion drains as one notice.
            await woken_done.wait()
            await _wait_until_idle(shell)
            assert not shell.shell_jobs.waiting(shell.session.summary.id)
            shell.send_input('/exit')

    reason = None
    try:
        reason = None
        async with anyio.create_task_group() as tg:
            tg.start_soon(drive)
            reason = await shell.loop()
    finally:
        _release_fifo(gate)

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 5
    notices = _job_notices(shell.session.messages)
    assert len(notices) == 1
    assert notices[0].tool_call_id == 'bg_1'


@_requires_posix
async def test_persistent_shell_status_observation_still_delivers_notice_after_finished_read(tmp_path: Path) -> None:
    """Reading `status.json` while running keeps the watch; even after the run saw it finished, one notice is delivered.

    Not a VCR test: a scripted model drives the turns, and what is pinned is Pax waking and delivering around
    real background jobs, not a provider exchange.
    """
    output_path = tmp_path / 'obs.log'
    output_path.write_text('done\n')
    status_path = tmp_path / 'status.json'
    status_path.write_text('{"pid": 1234, "exit_code": null}\n')
    finished = anyio.Event()
    turn_step = 0
    polled_running = anyio.Event()
    proceed_second_read = anyio.Event()
    turn_done = anyio.Event()
    cid = ''

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step, cid
        turn_step += 1
        if turn_step == 1:
            cid = shell.session.summary.id

            async def status_fn() -> tuple[bool, int | None]:
                await finished.wait()
                return False, 0

            shell.shell_jobs.on_job_started(
                _fake_job(
                    job_id='9' * 32,
                    conversation_id=cid,
                    tool_call_id='bg_obs',
                    output_path=str(output_path),
                    status_path=str(status_path),
                    status=status_fn,
                )
            )
            return ModelResponse(
                parts=[ToolCallPart('read_file', {'path': str(status_path)}, tool_call_id='read_running')]
            )
        if turn_step == 2:
            # The first read showed the job still running while the watcher was parked on the gate.
            polled_running.set()
            await proceed_second_read.wait()
            # `finished` is set before `proceed`, so the watcher has polled the finished job by now.
            await anyio.to_thread.run_sync(status_path.write_text, '{"pid": 1234, "exit_code": 0}\n')
            return ModelResponse(
                parts=[ToolCallPart('read_file', {'path': str(status_path)}, tool_call_id='read_finished')]
            )
        turn_done.set()
        return ModelResponse(parts=[TextPart('Observed completion.')])

    agent = Agent(
        streamed(respond),
        capabilities=[FileSystem(), Shell(denied_commands=[], tools=['shell'])],
    )
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('start and poll status')
            await polled_running.wait()
            finished.set()
            proceed_second_read.set()
            await turn_done.wait()
            await _wait_until_idle(shell)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert not shell.shell_jobs.waiting(shell.session.summary.id)
            notices = _job_notices(shell.session.messages)
            assert len(notices) == 1
            assert notices[0].tool_call_id == 'bg_obs'
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    # The `'when_idle'` notice extends the run by one request, even though the model read the finished status.
    assert turn_step == 4


@_requires_posix
async def test_persistent_shell_guarded_kill_does_not_settle_running_job(tmp_path: Path) -> None:
    """A guarded `&& kill` that never stops a running `shell` job keeps the watch and still delivers its completion.

    Not a VCR test: a scripted model drives the turns, and what is pinned is Pax waking and delivering around
    real background jobs, not a provider exchange.
    """
    finished = anyio.Event()
    polled_running = anyio.Event()
    turn_step = 0
    turn1_done = anyio.Event()
    woken_done = anyio.Event()
    cid = ''

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step, cid
        turn_step += 1
        if turn_step == 1:
            cid = shell.session.summary.id

            async def status_fn() -> tuple[bool, int | None]:
                polled_running.set()
                if not finished.is_set():
                    return True, None
                return False, 0

            shell.shell_jobs.on_job_started(
                _fake_job(job_id='a' * 32, conversation_id=cid, tool_call_id='bg_1', status=status_fn)
            )
            return ModelResponse(parts=[_MARKER])
        if turn_step == 2:
            # A guarded-kill foreground call that names the job's pid but finishes with no exit_code line must not settle it.
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'shell',
                        {'command': 'false && kill -- -1234', 'mode': 'foreground'},
                        tool_call_id='guarded_kill',
                    )
                ]
            )
        if turn_step == 3:
            # The watcher has polled the still-running job by now (status() set `polled_running`).
            await polled_running.wait()
            turn1_done.set()
            return ModelResponse(parts=[TextPart('Guarded kill did not run.')])
        woken_done.set()
        return ModelResponse(parts=[TextPart('Job finished after guarded kill.')])

    agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[], tools=['shell'])])
    marker_tool(agent)
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('start then guarded kill')
            await turn1_done.wait()
            await _wait_until_idle(shell)
            # The turn ended while the job was still running: nothing pending, and the watch survives to wake below.
            assert not shell.shell_jobs.waiting(shell.session.summary.id)

            finished.set()
            await woken_done.wait()
            await _wait_until_idle(shell)
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 4
    notices = _job_notices(shell.session.messages)
    assert len(notices) == 1
    assert notices[0].exit_code == 0


@_requires_posix
async def test_sigkilled_shell_job_without_published_status_drops_watch(tmp_path: Path) -> None:
    """A process group killed with `SIGKILL` without publishing a status drops its watch instead of polling forever.

    Not a VCR test: a scripted model drives the turns, and what is pinned is Pax waking and delivering around
    real background jobs, not a provider exchange.
    """
    gate = anyio.Event()
    turn_step = 0
    started = anyio.Event()
    polled_alive = anyio.Event()
    dropped = anyio.Event()
    cid = ''

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step, cid
        turn_step += 1
        if turn_step == 1:
            cid = shell.session.summary.id

            async def status_running() -> tuple[bool, int | None]:
                # Report running until the liveness check drops the watch; returning done here would skip `is_alive`.
                polled_alive.set()
                return True, None

            async def is_alive() -> bool:
                alive = not gate.is_set()
                if not alive:  # pragma: no branch
                    dropped.set()
                return alive

            shell.shell_jobs.on_job_started(
                _fake_job(
                    job_id='b' * 32,
                    conversation_id=cid,
                    tool_call_id='bg_stubborn',
                    status=status_running,
                    is_alive=is_alive,
                )
            )
            return ModelResponse(parts=[_MARKER])
        started.set()
        return ModelResponse(parts=[TextPart('Running stubborn job.')])

    agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[], tools=['shell'])])
    marker_tool(agent)
    shell = _make_shell(tmp_path, agent)

    def wake() -> None:
        shell.wake()  # pragma: no cover

    shell.shell_jobs = ShellJobWatcher(
        conversation_id=lambda: shell.session.summary.id,
        can_wake=lambda: shell.can_wake,
        wake=wake,
        liveness_check_interval=0.05,
    )
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('run stubborn')
            await started.wait()
            await _wait_until_idle(shell)
            # The watcher polled the still-running fake (its `status` ran) before the turn ended.
            await polled_alive.wait()
            assert not shell.shell_jobs.waiting(shell.session.summary.id)

            gate.set()
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await dropped.wait()
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert not shell.shell_jobs.waiting(shell.session.summary.id)
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 2
    assert _job_notices(shell.session.messages) == []


async def test_session_preserves_sole_combined_capability_plugin_with_shell_jobs(tmp_path: Path) -> None:
    """When `shell_jobs` is enabled, a sole non-deferred `CombinedCapability` plugin keeps its workspace override.

    Not a VCR test: it checks which capabilities Pax composes, not a provider exchange.
    """
    sandbox = tmp_path / 'sandbox'
    sandbox.mkdir()
    host_dir = tmp_path / 'host'
    host_dir.mkdir()
    working_dirs: list[str] = []

    class Probe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            working_dirs.append(await ctx.workspace.working_dir())

    class SandboxGroup(CombinedCapability[None]):
        def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
            return LocalWorkspaceBackend(sandbox)

    def record_wake() -> None:
        raise AssertionError('no job, so no wake')  # pragma: no cover

    model = TestModel(custom_output_text='ok')
    agent = Agent(
        model,
        deps_type=type(None),
        capabilities=[LocalWorkspace(host_dir), Shell(denied_commands=[], tools=['shell'])],
    )
    session = Session(
        agent,
        deps=None,
        workspace=tmp_path,
        plugins=[SandboxGroup([Probe()])],
    )
    watcher = ShellJobWatcher(
        conversation_id=lambda: session.summary.id,
        can_wake=lambda: True,
        wake=record_wake,
    )
    async with watcher.opened():
        session.shell_jobs = watcher
        result = await session.prompt('check workspace')

    assert result.output == 'ok'
    assert working_dirs == [str(sandbox.resolve())]
    assert model.last_model_request_parameters is not None
    assert all(
        'notify you automatically' not in part.content
        for part in (model.last_model_request_parameters.instruction_parts or ())
    )


async def _pending_notice(shell: SessionRuntime[None, str]) -> str:
    """Queue one finished-job notice for the shell's conversation; its ID."""

    async def status_done() -> tuple[bool, int | None]:
        return False, 0

    conversation_id = shell.session.summary.id
    shell.shell_jobs.on_job_started(_fake_job(job_id='8' * 32, conversation_id=conversation_id, status=status_done))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        while not shell.shell_jobs.waiting(conversation_id):
            await anyio.lowlevel.checkpoint()
    return conversation_id


async def test_deleting_a_conversation_drops_its_pending_job_notice(tmp_path: Path) -> None:
    """A deleted conversation's finished-job notice is dropped, so it never wakes or reaches a later run.

    Not a VCR test: no model request is made; it checks session and watcher state.
    """
    shell = _make_shell(tmp_path, Agent(TestModel(), deps_type=type(None)))
    async with shell.shell_jobs.opened():
        conversation_id = await _pending_notice(shell)
        await shell.session.deleted(conversation_id)
        assert not shell.shell_jobs.waiting(conversation_id)
    await shell.close('exit')


async def test_attaching_an_editor_wakes_for_a_pending_job_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An editor attached while a finished-job notice waits wakes at once, so the automated turn runs.

    Not a VCR test: no model request is made; it checks session and watcher state.
    """
    shell = _make_shell(tmp_path, Agent(TestModel(), deps_type=type(None)))
    # Its wake does nothing: only the attach-time check can wake the editor.
    shell.shell_jobs = ShellJobWatcher(
        conversation_id=lambda: shell.session.summary.id, can_wake=lambda: True, wake=lambda: None
    )
    async with shell.shell_jobs.opened():
        await _pending_notice(shell)
        async with editor() as (live, _, _):
            woken: list[bool] = []
            monkeypatch.setattr(live, 'wake', lambda: woken.append(True))
            shell.bind(live)
            assert woken == [True]
            shell.bind(None)
    await shell.close('exit')


async def test_a_session_watching_a_job_is_not_idle(tmp_path: Path) -> None:
    """A session with a watched job or an undelivered notice is busy, so a hidden one is not closed as idle.

    Not a VCR test: no model request is made; it checks session and watcher state.
    """
    shell = _make_shell(tmp_path, Agent(TestModel(), deps_type=type(None)))
    finished = anyio.Event()

    async def status() -> tuple[bool, int | None]:
        return (False, 0) if finished.is_set() else (True, None)

    async with shell.shell_jobs.opened():
        assert shell.idle
        conversation_id = shell.session.summary.id
        shell.shell_jobs.on_job_started(_fake_job(job_id='9' * 32, conversation_id=conversation_id, status=status))
        assert not shell.idle
        finished.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while not shell.shell_jobs.waiting(conversation_id):
                await anyio.lowlevel.checkpoint()
        assert not shell.idle
        shell.shell_jobs.clear(conversation_id=conversation_id)
        assert shell.idle
    await shell.close('exit')


async def test_background_shell_job_waits_after_interrupt_and_empty_enter_continues(tmp_path: Path) -> None:
    """Interrupting lists running shell jobs, holds their completion notice, and empty Enter delivers it.

    Not a VCR test: drives a fake background shell job and local scripted model through the shell and editor.
    """
    finished = anyio.Event()
    streaming = anyio.Event()
    woken_done = anyio.Event()
    calls = 0

    async def status_fn() -> tuple[bool, int | None]:
        return (False, 0) if finished.is_set() else (True, None)

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            cid = shell.session.summary.id
            shell.shell_jobs.on_job_started(
                _fake_job(job_id='8' * 32, conversation_id=cid, tool_call_id='call_bg_int', status=status_fn)
            )
            streaming.set()
            await anyio.sleep_forever()
        woken_done.set()
        return ModelResponse(parts=[TextPart('Saw background shell job finish.')])

    output = StringIO()
    shell = create_shell(
        Agent(streamed(respond), deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, force_terminal=True, width=200),
        settings=Settings(model=None, permissions='full', code_mode=False),
        store=SettingsStore(tmp_path / 'settings.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    await shell.loader.load_all()

    async with editor(key_wait_limit=READINESS_WAIT_TIMEOUT) as (live, _, _):
        live.interrupts = shell.interrupts
        live.images = shell.images
        live.commands = shell.commands
        shell.bind(live)
        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(shell.loop)
                live.buffer.replace('start build')
                live.feed('enter')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await streaming.wait()
                live.feed('escape')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await _wait_until_idle(shell)
                assert (
                    'Still running in background: 1 shell job (echo hi). Ctrl+X stops all of it.' in output.getvalue()
                )
                # Job finishes while paused: notice waits instead of auto-restarting the agent.
                finished.set()
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    while not shell.shell_jobs.waiting(shell.session.summary.id):
                        await anyio.lowlevel.checkpoint()
                for _ in range(100):
                    await anyio.lowlevel.checkpoint()
                assert calls == 1
                assert 'background shell output' in live.notice
                # Empty Enter resumes and delivers the held shell-job notice.
                live.feed('enter')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await woken_done.wait()
                await _wait_until_idle(shell)
                live.submit(EOFError())
        finally:
            shell.bind(None)
    await shell.close('eof')

    assert calls == 2
    assert len(_job_notices(shell.session.messages)) == 1
