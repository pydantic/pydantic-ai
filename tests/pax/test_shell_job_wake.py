"""Tests for waking an idle Pax session when a background shell job finishes."""

from __future__ import annotations

import asyncio
import os
import shlex
import signal
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Literal

import anyio
import pytest
from prompt_toolkit.history import InMemoryHistory
from rich.console import Console

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.capabilities import AbstractCapability, CombinedCapability, Hooks, LocalWorkspace, ValidatedToolArgs
from pydantic_ai.messages import ToolReturn, ToolReturnPart, UserPromptPart
from pydantic_ai.models import ModelRequestParameters, StreamedResponse
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.output import PendingModelResponse
from pydantic_ai.run import AgentRunResult
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import DeferredToolRequests, RunContext, ToolDefinition
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import LocalWorkspaceBackend, WorkspaceBackend, WorkspaceError, WorkspaceRef
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.guardrails import GuardrailResult, ToolGuardrail, ToolResultInfo
from pydantic_ai_harness.shell import BackgroundShellJob, Shell, ShellLaunchTool, _toolset as shell_toolset
from pydantic_ai_harness.shell._background import current_shell_job_observer
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.capability_guard import PluginGuard
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.shell_jobs import ShellJobFinishedPart, ShellJobReports, ShellJobWatcher
from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptBuffer
from pydantic_ai_pax.ui.prompt.terminal import Terminal
from tests.pax.function_models import streamed

from .._timeouts import READINESS_WAIT_TIMEOUT

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='FIFO test gate requires POSIX')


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


async def _wait_until_waiting(watcher: ShellJobWatcher, conversation_id: str) -> None:
    # real-wait: waiting for the OS background shell process to exit and the watcher to poll its status file
    while not watcher.waiting(conversation_id):
        await anyio.sleep(0.01)


def _release_fifo(path: Path) -> None:
    with suppress(OSError):
        os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))


async def _open_gate(path: Path) -> None:
    def _write() -> None:
        with path.open('wb'):
            pass

    await anyio.to_thread.run_sync(_write)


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
        settings=Settings(model=None, permissions='full'),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    shell.shown_in(None)
    return shell


def _watcher_tasks() -> list[asyncio.Task[object]]:
    return [task for task in asyncio.all_tasks() if task.get_name().startswith('pax-shell-job-') and not task.done()]


def _extract_command_id(messages: list[ModelMessage]) -> str:
    return next(
        part.content.split('ID: ', 1)[1].strip()
        for msg in reversed(messages)
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and isinstance(part.content, str) and 'ID: ' in part.content
    )


def _extract_output_path(messages: list[ModelMessage]) -> str:
    return next(
        line.split('Output: ', 1)[1].strip()
        for msg in reversed(messages)
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and isinstance(part.content, str)
        for line in part.content.splitlines()
        if line.startswith('Output: ')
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


def _tool_returns(messages: list[ModelMessage], tool_name: str) -> list[ToolReturnPart]:
    return [
        part
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == tool_name
    ]


def _job_notices(messages: list[ModelMessage]) -> list[ShellJobFinishedPart]:
    return [
        part
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ShellJobFinishedPart)
    ]


def _user_prompts(messages: list[ModelMessage]) -> list[UserPromptPart]:
    return [
        part
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, UserPromptPart)
    ]


@dataclass(frozen=True, kw_only=True)
class _FakeJob:
    job_id: str = 'a' * 32
    command: str = 'echo hi'
    pid: int = 1234
    tool_name: ShellLaunchTool = 'shell'
    tool_call_id: str | None = 'call_1'
    conversation_id: str | None = 'conv-1'
    output_path: str = '/tmp/output.log'
    status_path: str = '/tmp/status.json'
    status_fn: Callable[[], Awaitable[tuple[bool, int | None]]]

    async def status(self) -> tuple[bool, int | None]:
        return await self.status_fn()


def _fake_job(
    *,
    job_id: str = 'a' * 32,
    pid: int = 1234,
    conversation_id: str | None = 'conv-1',
    tool_name: ShellLaunchTool = 'shell',
    tool_call_id: str | None = 'call_1',
    output_path: str = '/tmp/output.log',
    status: Callable[[], Awaitable[tuple[bool, int | None]]],
) -> BackgroundShellJob:
    return _FakeJob(
        job_id=job_id,
        pid=pid,
        tool_name=tool_name,
        tool_call_id=tool_call_id,
        conversation_id=conversation_id,
        output_path=output_path,
        status_fn=status,
    )


async def test_idle_session_wakes_on_persistent_shell_background_job_finish(tmp_path: Path) -> None:
    """When a background `shell` job finishes while Pax is idle, one automated turn notifies the model to read its log."""
    gate = tmp_path / 'gate'
    os.mkfifo(gate)
    command = f'cat {shlex.quote(str(gate))}; printf "build-ok\\n"'
    turn_step = 0
    first_turn_done = anyio.Event()
    woken_done = anyio.Event()
    shell_description = ''
    launched_output_path = ''

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step, shell_description, launched_output_path
        turn_step += 1
        if turn_step == 1:
            shell_def = next(tool for tool in info.function_tools if tool.name == 'shell')
            shell_description = shell_def.description or ''
            return ModelResponse(
                parts=[ToolCallPart('shell', {'command': command, 'mode': 'background'}, tool_call_id='call_bg_1')]
            )
        if turn_step == 2:
            launched_output_path = _extract_output_path(messages)
            first_turn_done.set()
            return ModelResponse(parts=[TextPart('Running in background.')])
        if turn_step == 3:
            last_request = messages[-1]
            assert isinstance(last_request, ModelRequest)
            # Core renders `ShellJobFinishedPart` into a `UserPromptPart` before `Model.request_stream`.
            notice_text = '\n'.join(
                part.content
                for part in last_request.parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            )
            output_path = notice_text.split('its output log is `', 1)[1].split('`', 1)[0]
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'shell',
                        {'command': f'cat {shlex.quote(output_path)}', 'mode': 'foreground'},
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
            shell.send_input('run build in background')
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
        async with anyio.create_task_group() as tg:
            tg.start_soon(drive)
            reason = await shell.loop()
    finally:
        _release_fifo(gate)

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 4
    assert not _watcher_tasks()

    user_prompts = _user_prompts(shell.session.messages)
    assert len(user_prompts) == 1
    assert user_prompts[0].content == 'run build in background'

    notices = _job_notices(shell.session.messages)
    assert len(notices) == 1
    assert notices[0].tool_name == 'shell'
    assert notices[0].tool_call_id == 'call_bg_1'
    assert notices[0].exit_code == 0
    assert notices[0].output_path == launched_output_path
    assert launched_output_path in notices[0].content
    assert 'exit code 0' in notices[0].content
    assert 'build-ok' not in notices[0].content
    assert 'No notification arrives when a background job finishes.' not in shell_description
    assert 'notified automatically when a background job finishes' in shell_description

    shell_returns = _tool_returns(shell.session.messages, 'shell')
    assert len(shell_returns) == 2
    assert isinstance(shell_returns[1].content, str)
    assert 'build-ok' in shell_returns[1].content


async def test_idle_session_wakes_on_start_command_finish_and_collects_via_check_command(tmp_path: Path) -> None:
    """`start_command` jobs wake an idle session with a `check_command` hint so output flows through real tools."""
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
    assert notices[0].tool_name == 'start_command'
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


async def test_foreground_shell_timeout_wakes_while_fast_foreground_does_not(tmp_path: Path) -> None:
    """Fast foreground `shell` calls never wake; a timed-out foreground `shell` call wakes once it finishes."""
    gate = tmp_path / 'gate'
    os.mkfifo(gate)
    slow_cmd = f'cat {shlex.quote(str(gate))}; printf "late-done\\n"'
    turn_step = 0
    first_done = anyio.Event()
    second_done = anyio.Event()
    woken_done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(
                parts=[ToolCallPart('shell', {'command': 'printf "quick\\n"', 'mode': 'foreground'}, tool_call_id='c1')]
            )
        if turn_step == 2:
            first_done.set()
            return ModelResponse(parts=[TextPart('Quick finished.')])
        if turn_step == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'shell',
                        {'command': slow_cmd, 'mode': 'foreground', 'timeout': 0.05},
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
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('run fast')
            await first_done.wait()
            await _wait_until_idle(shell)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert turn_step == 2

            shell.send_input('run slow')
            await second_done.wait()
            await _wait_until_idle(shell)
            await _open_gate(gate)
            await woken_done.wait()
            await _wait_until_idle(shell)
            shell.send_input('/exit')

    reason = None
    try:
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


async def test_stop_command_suppresses_wake(tmp_path: Path) -> None:
    """Stopping a `start_command` job cancels a live watch or drops an already-polled notice without waking."""
    gate1 = tmp_path / 'gate1'
    gate2 = tmp_path / 'gate2'
    os.mkfifo(gate1)
    os.mkfifo(gate2)
    cmd1 = f'cat {shlex.quote(str(gate1))}; printf "stopped-running\\n"'
    cmd2 = f'cat {shlex.quote(str(gate2))}; printf "stopped-finished\\n"'
    turn_step = 0
    turn1_done = anyio.Event()
    job2_started = anyio.Event()
    proceed_stop2 = anyio.Event()
    turn2_done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(parts=[ToolCallPart('start_command', {'command': cmd1}, tool_call_id='s1')])
        if turn_step == 2:
            assert len(_watcher_tasks()) == 1
            return ModelResponse(
                parts=[
                    ToolCallPart('stop_command', {'command_id': _extract_command_id(messages)}, tool_call_id='stop1')
                ]
            )
        if turn_step == 3:
            turn1_done.set()
            return ModelResponse(parts=[TextPart('Stopped running job.')])
        if turn_step == 4:
            return ModelResponse(parts=[ToolCallPart('start_command', {'command': cmd2}, tool_call_id='s2')])
        if turn_step == 5:
            job2_started.set()
            await proceed_stop2.wait()
            return ModelResponse(
                parts=[
                    ToolCallPart('stop_command', {'command_id': _extract_command_id(messages)}, tool_call_id='stop2')
                ]
            )
        turn2_done.set()
        return ModelResponse(parts=[TextPart('Stopped finished job.')])

    agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[])])
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            # Case 1: `stop_command` cancels a live watch before the job finishes.
            shell.send_input('start and stop running')
            await turn1_done.wait()
            await _wait_until_idle(shell)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert _watcher_tasks() == []
            assert not shell.shell_jobs.waiting(shell.session.summary.id)
            assert turn_step == 3

            # Case 2: job finishes and the watcher polls it BEFORE `stop_command` and BEFORE `close()`.
            shell.send_input('start finish then stop')
            await job2_started.wait()
            await _open_gate(gate2)
            await _wait_until_waiting(shell.shell_jobs, shell.session.summary.id)
            proceed_stop2.set()
            await turn2_done.wait()
            await _wait_until_idle(shell)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert _watcher_tasks() == []
            assert not shell.shell_jobs.waiting(shell.session.summary.id)
            assert turn_step == 6
            shell.send_input('/exit')

    reason = None
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(drive)
            reason = await shell.loop()
    finally:
        _release_fifo(gate1)
        _release_fifo(gate2)

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 6
    assert _job_notices(shell.session.messages) == []


async def test_job_finishing_mid_turn_delivers_when_idle_without_extra_turn(tmp_path: Path) -> None:
    """A background job finishing before the launching turn ends delivers its notice `when_idle` in that same turn."""
    gate = tmp_path / 'gate'
    os.mkfifo(gate)
    command = f'cat {shlex.quote(str(gate))}; printf "mid-turn-ok\\n"'
    turn_step = 0
    mid_turn_ready = anyio.Event()
    turn_finished = anyio.Event()
    proceed_second_step = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(parts=[ToolCallPart('start_command', {'command': command}, tool_call_id='mid_1')])
        if turn_step == 2:
            mid_turn_ready.set()
            await proceed_second_step.wait()
            return ModelResponse(parts=[TextPart('Initial answer before idle delivery.')])
        if turn_step == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'check_command', {'command_id': _extract_command_id(messages)}, tool_call_id='mid_check'
                    )
                ]
            )
        turn_finished.set()
        return ModelResponse(parts=[TextPart('Collected mid-turn result.')])

    agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[])])
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('launch and finish mid-turn')
            await mid_turn_ready.wait()
            await _open_gate(gate)
            await _wait_until_waiting(shell.shell_jobs, shell.session.summary.id)
            proceed_second_step.set()
            await turn_finished.wait()
            await _wait_until_idle(shell)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            shell.send_input('/exit')

    reason = None
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(drive)
            reason = await shell.loop()
    finally:
        _release_fifo(gate)

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 4
    notices = _job_notices(shell.session.messages)
    assert len(notices) == 1
    assert 'check_command' in notices[0].content
    checks = _tool_returns(shell.session.messages, 'check_command')
    assert len(checks) == 1
    assert isinstance(checks[0].content, str) and 'mid-turn-ok' in checks[0].content
    # Delivered in the same run (same `run_id` as the initial user request), not a separate automated turn.
    request_run_ids = {
        msg.run_id for msg in shell.session.messages if isinstance(msg, ModelRequest) and msg.run_id is not None
    }
    assert len(request_run_ids) == 1


async def test_deferred_tool_requests_pause_skips_when_idle_drain_and_delivers_on_resume() -> None:
    """A run pausing on `DeferredToolRequests` leaves pending notices undrained until the approval resumes."""
    cid = 'conv-deferred'
    watcher = ShellJobWatcher(
        conversation_id=lambda: cid,
        can_wake=lambda: True,
        wake=lambda: True,
    )
    step = 0

    async def status_done() -> tuple[bool, int | None]:
        return False, 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            watcher.on_job_started(
                _fake_job(
                    job_id='a' * 32,
                    conversation_id=cid,
                    tool_name='start_command',
                    tool_call_id='bg_deferred',
                    status=status_done,
                )
            )
            while not watcher.waiting(cid):
                await anyio.lowlevel.checkpoint()
            return ModelResponse(parts=[ToolCallPart('gated_tool', {}, tool_call_id='gate_1')])
        return ModelResponse(parts=[TextPart('Done after approval.')])

    agent: Agent[None, str | DeferredToolRequests] = Agent(
        streamed(respond),
        output_type=[str, DeferredToolRequests],
    )

    @agent.tool_plain(requires_approval=True)
    def gated_tool() -> str:
        return 'approved-ok'

    async with watcher.opened():
        paused = await agent.run(
            'run gated tool',
            conversation_id=cid,
            capabilities=[ShellJobReports(watcher, conversation_id=cid)],
        )
        assert isinstance(paused.output, DeferredToolRequests)
        assert watcher.waiting(cid)
        assert _job_notices(paused.all_messages()) == []

        resumed = await agent.run(
            message_history=paused.all_messages(),
            deferred_tool_results=paused.output.build_results(approve_all=True),
            conversation_id=cid,
            capabilities=[ShellJobReports(watcher, conversation_id=cid)],
        )
        assert resumed.output == 'Done after approval.'
        assert not watcher.waiting(cid)
        notices = _job_notices(resumed.all_messages())
        assert len(notices) == 1
        assert notices[0].job_id == 'a' * 32
        assert 'check_command' in notices[0].content


async def test_pending_model_response_pause_skips_when_idle_drain_and_delivers_on_resume() -> None:
    """A run pausing on `PendingModelResponse` skips `when_idle` draining and delivers once resumed."""
    cid = 'conv-suspended'
    watcher = ShellJobWatcher(
        conversation_id=lambda: cid,
        can_wake=lambda: True,
        wake=lambda: True,
    )
    step = 0

    async def status_done() -> tuple[bool, int | None]:
        return False, 0

    class _SuspendingFunctionModel(FunctionModel):
        def continuation_delay(self, response: ModelResponse) -> float | None:
            return 1.0 if response.state == 'suspended' else None

        @asynccontextmanager
        async def request_stream(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
            run_context: RunContext[object] | None = None,
        ) -> AsyncGenerator[StreamedResponse]:
            async with super().request_stream(
                messages, model_settings, model_request_parameters, run_context
            ) as stream:
                if step == 1:
                    stream.state = 'suspended'
                    stream.provider_response_id = 'job-1'
                yield stream

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            watcher.on_job_started(
                _fake_job(
                    job_id='b' * 32,
                    conversation_id=cid,
                    tool_name='start_command',
                    tool_call_id='bg_suspended',
                    status=status_done,
                )
            )
            while not watcher.waiting(cid):
                await anyio.lowlevel.checkpoint()
            return ModelResponse(parts=[TextPart('working')])
        if step == 2:
            return ModelResponse(parts=[TextPart('Resumed.')])
        return ModelResponse(parts=[TextPart('Saw job notice.')])

    async def stream_respond(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        response = await respond(messages, info)
        part = response.parts[0]
        assert isinstance(part, TextPart)
        yield part.content

    agent: Agent[None, str | PendingModelResponse] = Agent(
        _SuspendingFunctionModel(respond, stream_function=stream_respond),
        output_type=[str, PendingModelResponse],
    )

    async with watcher.opened():
        async with agent.iter(
            'run suspended',
            conversation_id=cid,
            capabilities=[ShellJobReports(watcher, conversation_id=cid)],
        ) as run:
            async for _ in run:
                pass
            assert run.result is not None
            assert isinstance(run.result.output, PendingModelResponse)
            assert list(run.pending_messages) == []
            assert watcher.waiting(cid)
            assert _job_notices(run.result.all_messages()) == []

        resumed = await agent.run(
            message_history=run.result.all_messages(),
            conversation_id=cid,
            capabilities=[ShellJobReports(watcher, conversation_id=cid)],
        )
        assert resumed.output == 'Saw job notice.'
        assert not watcher.waiting(cid)
        notices = _job_notices(resumed.all_messages())
        assert len(notices) == 1
        assert notices[0].job_id == 'b' * 32
        assert 'check_command' in notices[0].content


async def test_multiple_idle_jobs_coalesce_into_one_automated_turn(tmp_path: Path) -> None:
    """Two jobs finishing while idle coalesce into one automated turn delivering both completion hints."""
    finished = anyio.Event()
    first_done = anyio.Event()
    woken_done = anyio.Event()
    turn_step = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            first_done.set()
            return ModelResponse(parts=[TextPart('Ready.')])
        woken_done.set()
        return ModelResponse(parts=[TextPart('Handled both jobs.')])

    agent = Agent(streamed(respond))
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('seed history')
            await first_done.wait()
            await _wait_until_idle(shell)
            cid = shell.session.summary.id

            async def status_done() -> tuple[bool, int | None]:
                await finished.wait()
                return False, 0

            async def status_nonzero() -> tuple[bool, int | None]:
                await finished.wait()
                return False, 2

            shell.shell_jobs.on_job_started(
                _fake_job(
                    job_id='1' * 32,
                    conversation_id=cid,
                    tool_name='start_command',
                    tool_call_id='c1',
                    status=status_done,
                )
            )
            shell.shell_jobs.on_job_started(
                _fake_job(
                    job_id='2' * 32,
                    conversation_id=cid,
                    tool_name='start_command',
                    tool_call_id='c2',
                    status=status_nonzero,
                )
            )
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
    assert turn_step == 2
    notices = _job_notices(shell.session.messages)
    assert {part.tool_call_id for part in notices} == {'c1', 'c2'}
    assert all('check_command' in part.content for part in notices)
    by_call = {part.tool_call_id: part for part in notices}
    assert 'exit code 0' in by_call['c1'].content
    assert 'exit code 2' in by_call['c2'].content


async def test_conversation_switch_resume_wakes_and_line_mode_does_not_wake(tmp_path: Path) -> None:
    """`/new` keeps watches silent on the new conversation; `/resume` back wakes with the pending notice."""
    gate = tmp_path / 'gate'
    os.mkfifo(gate)
    command = f'cat {shlex.quote(str(gate))}; printf "old-conv\\n"'
    turn_step = 0
    first_done = anyio.Event()
    resumed_wake_done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(parts=[ToolCallPart('start_command', {'command': command}, tool_call_id='old_bg')])
        if turn_step == 2:
            first_done.set()
            return ModelResponse(parts=[TextPart('Started in old conv.')])
        if turn_step == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'check_command', {'command_id': _extract_command_id(messages)}, tool_call_id='resumed_chk'
                    )
                ]
            )
        resumed_wake_done.set()
        return ModelResponse(parts=[TextPart('Collected after resume.')])

    agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[])])
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('start old job')
            await first_done.wait()
            await _wait_until_idle(shell)
            old_conv_id = shell.session.summary.id
            assert len(_watcher_tasks()) == 1

            # Switch away with `/new`: job finishes while on the new conversation and must NOT wake it.
            shell.send_input('/new')
            await _wait_until_conversation_changes(shell, old_conv_id)
            new_conv_id = shell.session.summary.id
            assert len(_watcher_tasks()) == 1
            await _open_gate(gate)
            await _wait_until_waiting(shell.shell_jobs, old_conv_id)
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
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(drive)
            reason = await shell.loop()
    finally:
        _release_fifo(gate)

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 4
    notices = _job_notices(shell.session.messages)
    assert len(notices) == 1
    assert notices[0].tool_call_id == 'old_bg'
    checks = _tool_returns(shell.session.messages, 'check_command')
    assert len(checks) == 1
    assert isinstance(checks[0].content, str) and 'old-conv' in checks[0].content

    # Line-mode terminal (`can_wake is False`) ignores started jobs and keeps static `shell` description.
    line_shell_description = ''

    async def line_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal line_shell_description
        shell_def = next(tool for tool in info.function_tools if tool.name == 'shell')
        line_shell_description = shell_def.description or ''
        return ModelResponse(parts=[TextPart('ok')])

    line_shell = create_shell(
        Agent(streamed(line_respond), capabilities=[Shell(denied_commands=[], tools=['shell'])]),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model=None, permissions='full'),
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
        await line_shell.session.prompt('check description')
        assert 'No notification arrives when a background job finishes.' in line_shell_description

        async def status_ok() -> tuple[bool, int | None]:  # pragma: no cover
            return False, 0

        line_shell.shell_jobs.on_job_started(_fake_job(conversation_id=line_shell.session.summary.id, status=status_ok))
        assert not line_shell.shell_jobs.waiting(line_shell.session.summary.id)
    await line_shell.close('exit')


async def test_woken_check_command_runs_all_after_tool_execute_hooks(tmp_path: Path) -> None:
    """Collecting woken output via `check_command` runs every `after_tool_execute` hook without double-running."""
    gate1 = tmp_path / 'gate1'
    gate2 = tmp_path / 'gate2'
    os.mkfifo(gate1)
    os.mkfifo(gate2)
    cmd1 = f'cat {shlex.quote(str(gate1))}; printf "first=SUPER_SECRET_1\\n"'
    cmd2 = f'cat {shlex.quote(str(gate2))}; printf "second=SUPER_SECRET_2\\n"'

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
            # Job 1 finishes and watcher polls it BEFORE `check_command`: `on_job_collected` suppresses the notice.
            shell.send_input('run and check first')
            await started_first.wait()
            await _open_gate(gate1)
            await _wait_until_waiting(shell.shell_jobs, shell.session.summary.id)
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


async def test_shell_job_watcher_edge_cases() -> None:
    """Not a VCR test: pins `ShellJobWatcher` error handling, conversation filtering, and queue edge cases."""
    active_conv = 'conv-a'
    can_wake = True
    wakes = 0
    sleep_calls = 0

    def wake() -> bool:
        nonlocal wakes
        wakes += 1
        return True

    async def fast_sleep(delay: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        await anyio.lowlevel.checkpoint()

    watcher = ShellJobWatcher(
        conversation_id=lambda: active_conv,
        can_wake=lambda: can_wake,
        wake=wake,
        sleep=fast_sleep,
    )

    async def status_done() -> tuple[bool, int | None]:
        return False, 0

    # Ignored when not opened.
    watcher.on_job_started(_fake_job(conversation_id='conv-a', status=status_done))
    assert not watcher.waiting('conv-a')
    watcher.wake_if_waiting()
    assert wakes == 0

    async with watcher.opened():
        assert watcher.is_open
        with pytest.raises(RuntimeError, match='already opened'):
            async with watcher.opened():
                pass  # pragma: no cover

        # Different conversation (such as a delegated sub-agent) is ignored.
        watcher.on_job_started(_fake_job(job_id='b' * 32, conversation_id='sub-task', status=status_done))
        for _ in range(3):
            await anyio.lowlevel.checkpoint()
        assert wakes == 0

        # Workspace error in `status()` stops cleanly without waking.
        async def fail_status() -> tuple[bool, int | None]:
            raise WorkspaceError('closed')

        watcher.on_job_started(_fake_job(job_id='c' * 32, conversation_id='conv-a', status=fail_status))

        # Job settled concurrently before recording completion does not queue.
        async def status_that_settles() -> tuple[bool, int | None]:
            watcher.on_job_collected('d' * 32, conversation_id='conv-a')
            return False, 0

        watcher.on_job_started(_fake_job(job_id='d' * 32, conversation_id='conv-a', status=status_that_settles))

        # Job that polls once then finishes, and duplicate `job_id` is ignored.
        gate = anyio.Event()
        polls = 0

        async def poll_then_finish() -> tuple[bool, int | None]:
            nonlocal polls
            polls += 1
            if polls == 1:
                return True, None
            await gate.wait()
            return False, 0

        job = _fake_job(job_id='e' * 32, conversation_id='conv-a', status=poll_then_finish)
        watcher.on_job_started(job)
        watcher.on_job_started(job)  # duplicate ignored
        for _ in range(5):
            await anyio.lowlevel.checkpoint()
        assert sleep_calls >= 1

        # Enqueue into an active run whose queue is already closed re-pends and wakes.
        def deliver_closed(completion: object, priority: Literal['asap', 'when_idle']) -> str | None:
            return None

        with watcher.receiving(
            conversation_id='conv-a',
            deliver=deliver_closed,
            dequeue=lambda eid: False,
        ):
            gate.set()
            while not watcher.waiting('conv-a'):
                await anyio.lowlevel.checkpoint()
            watcher.drain_when_idle('conv-a')
        assert wakes == 1

        # `drain_when_idle` with no receiver is a no-op.
        watcher.drain_when_idle('conv-a')

        # Draining pending items when the queue is closed preserves all items without looping.
        watcher.on_job_started(_fake_job(job_id='a' * 32, conversation_id='conv-a', status=status_done))
        for _ in range(5):
            await anyio.lowlevel.checkpoint()
        with watcher.receiving(
            conversation_id='conv-a',
            deliver=deliver_closed,
            dequeue=lambda eid: False,
        ):
            pass
        assert watcher.waiting('conv-a')

        # `on_job_collected` for an unrelated job leaves other pending notices intact, then drops matching ones.
        watcher.on_job_collected('missing', conversation_id='conv-a')
        assert watcher.waiting('conv-a')
        watcher.on_job_collected('e' * 32, conversation_id=None)
        watcher.on_job_collected('a' * 32, conversation_id='conv-a')
        assert not watcher.waiting('conv-a')
        watcher.on_job_collected('missing', conversation_id='conv-a')
        watcher.acknowledge('unrelated-enqueue-id')
        watcher.clear()


async def test_shell_job_watcher_wake_if_waiting_and_closed_queue() -> None:
    """Not a VCR test: pins `wake_if_waiting()` on switch-back and `ShellJobReports` handling a closed queue."""
    active_conv = 'conv-a'
    wakes = 0

    def wake() -> bool:
        nonlocal wakes
        wakes += 1
        return True

    async def status_done() -> tuple[bool, int | None]:
        return False, 0

    watcher = ShellJobWatcher(
        conversation_id=lambda: active_conv,
        can_wake=lambda: True,
        wake=wake,
    )
    async with watcher.opened():
        # `ShellJobReports.wrap_run` treats a closed/unavailable queue (`UserError`) as undelivered and keeps the notice.
        watcher.on_job_started(_fake_job(job_id='9' * 32, conversation_id='conv-a', status=status_done))
        while not watcher.waiting('conv-a'):
            await anyio.lowlevel.checkpoint()
        reports = ShellJobReports(watcher, conversation_id='conv-a')
        bare_ctx: RunContext[object] = RunContext(deps=None, model=TestModel(), usage=RunUsage())

        async def fake_handler() -> AgentRunResult[object]:
            return AgentRunResult(output='ok')

        assert (await reports.wrap_run(bare_ctx, handler=fake_handler)).output == 'ok'
        assert watcher.waiting('conv-a')
        watcher.on_job_collected('9' * 32, conversation_id='conv-a')

        # `wake_if_waiting` wakes when switching back to a conversation with pending notices.
        watcher.on_job_started(_fake_job(job_id='1' * 32, conversation_id='conv-a', status=status_done))
        active_conv = 'conv-other'
        wakes_before_switch = wakes
        while not watcher.waiting('conv-a'):
            await anyio.lowlevel.checkpoint()
        assert wakes == wakes_before_switch
        active_conv = 'conv-a'
        watcher.wake_if_waiting()
        assert wakes == wakes_before_switch + 1
        watcher.clear()


async def test_shell_job_watcher_in_flight_edge_cases() -> None:
    """Not a VCR test: pins in-flight drop/re-pend on collection, error, cancel, and `clear(conversation_id=...)`."""
    wakes = 0

    def wake() -> bool:
        nonlocal wakes
        wakes += 1
        return True

    async def status_done() -> tuple[bool, int | None]:
        return False, 0

    watcher = ShellJobWatcher(
        conversation_id=lambda: 'conv-a',
        can_wake=lambda: True,
        wake=wake,
        poll_min=0.01,
    )

    async with watcher.opened():
        # In-flight drop via `on_job_collected` calls `dequeue`, and unacknowledged normal exit re-pends and wakes.
        watcher.on_job_started(_fake_job(job_id='f' * 32, conversation_id='conv-a', status=status_done))
        watcher.on_job_started(_fake_job(job_id='0' * 32, conversation_id='conv-a', status=status_done))
        while not watcher.waiting('conv-a'):
            await anyio.lowlevel.checkpoint()
        for _ in range(5):
            await anyio.lowlevel.checkpoint()
        wakes_before = wakes
        dequeued: list[str] = []
        seq = 0

        def deliver_ok(completion: object, priority: Literal['asap', 'when_idle']) -> str:
            nonlocal seq
            seq += 1
            return f'eq-{seq}'

        with watcher.receiving(
            conversation_id='conv-a',
            deliver=deliver_ok,
            dequeue=lambda eid: dequeued.append(eid) is None,
        ):
            watcher.on_job_collected('f' * 32, conversation_id='conv-a')
        assert dequeued == ['eq-1']
        assert watcher.waiting('conv-a')
        assert wakes == wakes_before + 1

        # Failure or cancellation during `receiving` re-pends without waking (no retry loop).
        wakes_before_fail = wakes
        with pytest.raises(RuntimeError, match='boom'):
            with watcher.receiving(
                conversation_id='conv-a',
                deliver=deliver_ok,
                dequeue=lambda eid: True,
            ):
                raise RuntimeError('boom')
        assert watcher.waiting('conv-a')
        assert wakes == wakes_before_fail

        with anyio.CancelScope() as scope:
            with watcher.receiving(
                conversation_id='conv-a',
                deliver=deliver_ok,
                dequeue=lambda eid: True,
            ):
                scope.cancel()
                await anyio.lowlevel.checkpoint()
        assert watcher.waiting('conv-a')
        assert wakes == wakes_before_fail

        # `clear(conversation_id=...)` ignores unrelated conversations, then cancels matching watches and in-flight notices.
        gate = anyio.Event()

        async def blocked_status() -> tuple[bool, int | None]:
            await gate.wait()
            return False, 0  # pragma: no cover

        watcher.on_job_started(_fake_job(job_id='5' * 32, conversation_id='conv-a', status=blocked_status))
        await anyio.lowlevel.checkpoint()
        watcher.clear(conversation_id='conv-other')
        assert watcher.waiting('conv-a')

        # Nested receivers and `clear()` dropping an in-flight notice (`mark_settled=False`).
        cleared_dequeued: list[str] = []
        with watcher.receiving(
            conversation_id='conv-a',
            deliver=deliver_ok,
            dequeue=lambda eid: cleared_dequeued.append(eid) is None,
        ):
            with watcher.receiving(
                conversation_id='conv-a',
                deliver=deliver_ok,
                dequeue=lambda eid: True,
            ):
                pass
            watcher.clear(conversation_id='conv-a')
        assert cleared_dequeued
        assert not watcher.waiting('conv-a')
        gate.set()
        for _ in range(5):
            await anyio.lowlevel.checkpoint()
        assert not watcher.waiting('conv-a')

        # Duplicate start after `on_job_collected` is skipped while settled.
        late_job = _fake_job(job_id='6' * 32, conversation_id='conv-a', status=status_done)
        watcher.on_job_collected('6' * 32, conversation_id='conv-a')
        watcher.on_job_started(late_job)
        for _ in range(5):
            await anyio.lowlevel.checkpoint()
        assert not watcher.waiting('conv-a')
        watcher.clear()


async def test_opened_unwraps_single_body_exception() -> None:
    """Not a VCR test: pins exception unwrapping in `ShellJobWatcher.opened()` with no model request."""
    watcher = ShellJobWatcher(
        conversation_id=lambda: 'conv-a',
        can_wake=lambda: True,
        wake=lambda: True,
    )
    with pytest.raises(RuntimeError, match='plain body error'):
        async with watcher.opened():
            raise RuntimeError('plain body error')


async def test_persistent_shell_kill_in_same_turn_settles_without_spurious_notice(tmp_path: Path) -> None:
    """Killing a persistent `shell` job in a later `shell` call settles it; `kill -0` probes do not."""
    gate = tmp_path / 'gate'
    os.mkfifo(gate)
    command = f'cat {shlex.quote(str(gate))}; printf "never-reported\\n"'
    turn_step = 0
    turn_done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(
                parts=[ToolCallPart('shell', {'command': command, 'mode': 'background'}, tool_call_id='bg_1')]
            )
        if turn_step == 2:
            pid = _extract_pid(messages)
            return ModelResponse(
                parts=[ToolCallPart('shell', {'command': f'kill -0 {pid}', 'mode': 'foreground'}, tool_call_id='probe')]
            )
        if turn_step == 3:
            assert len(_watcher_tasks()) == 1
            pid = _extract_pid(messages[:-2])
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'shell',
                        {'command': f'kill -- -{pid}', 'mode': 'foreground'},
                        tool_call_id='stop_it',
                    )
                ]
            )
        turn_done.set()
        return ModelResponse(parts=[TextPart('Killed the job.')])

    agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[], tools=['shell'])])
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('start and kill')
            await turn_done.wait()
            await _wait_until_idle(shell)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert _watcher_tasks() == []
            assert not shell.shell_jobs.waiting(shell.session.summary.id)
            shell.send_input('/exit')

    reason = None
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(drive)
            reason = await shell.loop()
    finally:
        _release_fifo(gate)

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 4
    assert _job_notices(shell.session.messages) == []


async def test_persistent_shell_status_observation_settles_only_once_finished(tmp_path: Path) -> None:
    """Reading `status.json` while running keeps the watch; reading it once finished settles without a notice."""
    gate = tmp_path / 'gate'
    os.mkfifo(gate)
    command = f'cat {shlex.quote(str(gate))}; printf "done\\n"'
    turn_step = 0
    polled_running = anyio.Event()
    proceed_second_read = anyio.Event()
    turn_done = anyio.Event()
    status_path = ''

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step, status_path
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(
                parts=[ToolCallPart('shell', {'command': command, 'mode': 'background'}, tool_call_id='bg_obs')]
            )
        if turn_step == 2:
            status_path = _extract_status_path(messages)
            return ModelResponse(parts=[ToolCallPart('read_file', {'path': status_path}, tool_call_id='read_running')])
        if turn_step == 3:
            assert len(_watcher_tasks()) == 1
            polled_running.set()
            await proceed_second_read.wait()
            return ModelResponse(parts=[ToolCallPart('read_file', {'path': status_path}, tool_call_id='read_finished')])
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
            await _open_gate(gate)
            await _wait_until_waiting(shell.shell_jobs, shell.session.summary.id)
            proceed_second_read.set()
            await turn_done.wait()
            await _wait_until_idle(shell)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert _watcher_tasks() == []
            assert not shell.shell_jobs.waiting(shell.session.summary.id)
            shell.send_input('/exit')

    reason = None
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(drive)
            reason = await shell.loop()
    finally:
        _release_fifo(gate)

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 4
    assert _job_notices(shell.session.messages) == []


async def test_persistent_shell_guarded_kill_does_not_settle_running_job(tmp_path: Path) -> None:
    """A guarded `&& kill` that never stops a running `shell` job keeps the watch and still delivers its completion."""
    gate = tmp_path / 'gate'
    os.mkfifo(gate)
    command = f'cat {shlex.quote(str(gate))}; printf "still-reported\\n"'
    turn_step = 0
    turn1_done = anyio.Event()
    woken_done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(
                parts=[ToolCallPart('shell', {'command': command, 'mode': 'background'}, tool_call_id='bg_1')]
            )
        if turn_step == 2:
            pid = _extract_pid(messages)
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'shell',
                        {'command': f'false && kill -- -{pid}', 'mode': 'foreground'},
                        tool_call_id='guarded_kill',
                    )
                ]
            )
        if turn_step == 3:
            assert len(_watcher_tasks()) == 1
            turn1_done.set()
            return ModelResponse(parts=[TextPart('Guarded kill did not run.')])
        woken_done.set()
        return ModelResponse(parts=[TextPart('Job finished after guarded kill.')])

    agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[], tools=['shell'])])
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('start then guarded kill')
            await turn1_done.wait()
            await _wait_until_idle(shell)
            assert len(_watcher_tasks()) == 1

            await _open_gate(gate)
            await woken_done.wait()
            await _wait_until_idle(shell)
            shell.send_input('/exit')

    reason = None
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(drive)
            reason = await shell.loop()
    finally:
        _release_fifo(gate)

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 4
    notices = _job_notices(shell.session.messages)
    assert len(notices) == 1
    assert notices[0].exit_code == 0


async def test_sigkilled_shell_job_without_published_status_drops_watch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process group killed with `SIGKILL` without publishing a status drops its watch instead of polling forever."""
    monkeypatch.setattr(shell_toolset, 'LIVENESS_CHECK_INTERVAL', 0.05)
    gate = tmp_path / 'gate'
    os.mkfifo(gate)
    command = f"trap '' TERM; cat {shlex.quote(str(gate))}"
    turn_step = 0
    started = anyio.Event()
    job_pid = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step, job_pid
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(
                parts=[ToolCallPart('shell', {'command': command, 'mode': 'background'}, tool_call_id='bg_stubborn')]
            )
        job_pid = _extract_pid(messages)
        started.set()
        return ModelResponse(parts=[TextPart('Running stubborn job.')])

    agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[], tools=['shell'])])
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('run stubborn')
            await started.wait()
            await _wait_until_idle(shell)
            assert len(_watcher_tasks()) == 1

            os.killpg(job_pid, signal.SIGKILL)
            # real-wait: waiting for the watcher task to detect the dead supervisor and exit
            while _watcher_tasks():
                await anyio.sleep(0.01)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert not shell.shell_jobs.waiting(shell.session.summary.id)
            shell.send_input('/exit')

    reason = None
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(drive)
            reason = await shell.loop()
    finally:
        _release_fifo(gate)

    assert reason == 'exit'
    await shell.close(reason)
    assert turn_step == 2
    assert _job_notices(shell.session.messages) == []


async def test_shell_job_settle_and_stop_condition_edge_cases() -> None:
    """Not a VCR test: pins `settle_from_tool_call`, `_killed_pids`, and `(False, None)` watch drop edge cases."""
    wakes = 0

    def wake() -> bool:
        nonlocal wakes
        wakes += 1
        return True

    watcher = ShellJobWatcher(
        conversation_id=lambda: 'conv-a',
        can_wake=lambda: True,
        wake=wake,
        poll_min=0.01,
    )

    async with watcher.opened():
        # `(False, None)` drops the watch without queuing or waking.
        async def status_vanished() -> tuple[bool, int | None]:
            return False, None

        watcher.on_job_started(_fake_job(job_id='0' * 32, conversation_id='conv-a', status=status_vanished))
        for _ in range(5):
            await anyio.lowlevel.checkpoint()
        assert not watcher.waiting('conv-a')
        assert wakes == 0

        # Watch a running `shell` job and exercise kill-parsing and status-observation branches.
        gate = anyio.Event()
        running_flag = True
        raise_status = False

        async def wait_on_gate() -> tuple[bool, int | None]:
            await gate.wait()
            return False, 0  # pragma: no cover

        async def poll_running_status() -> tuple[bool, int | None]:
            if raise_status:
                raise WorkspaceError('gone')
            return (True, None) if running_flag else (False, 0)

        job_id = 'a' * 32
        watcher.on_job_started(
            _fake_job(
                job_id=job_id,
                pid=4242,
                conversation_id='conv-a',
                tool_name='shell',
                tool_call_id='launch_call',
                status=poll_running_status,
            )
        )
        # Other conversation and `start_command` jobs are ignored by `settle_from_tool_call`.
        watcher.on_job_started(
            _fake_job(
                job_id='b' * 32,
                pid=9999,
                conversation_id='conv-a',
                tool_name='start_command',
                tool_call_id='start_call',
                status=wait_on_gate,
            )
        )
        await anyio.lowlevel.checkpoint()

        # Self-call (same `tool_call_id`) never settles its own job.
        await watcher.settle_from_tool_call(
            conversation_id='conv-a',
            tool_name='shell',
            tool_call_id='launch_call',
            args={'command': 'kill 4242'},
            result='ok',
        )
        # Non-kill, malformed quotes, quoted/commented `kill`, signal-0 probes, non-matching PIDs, and non-str result.
        for cmd in (
            'echo "unterminated',
            'echo 4242',
            "printf '%s' 'example;kill 4242;end'",
            'echo "a; kill 4242"',
            'echo ";" kill 4242',
            'echo hi # ; kill 4242',
            'kill -0 4242',
            'kill -s 0 -- -4242',
            'kill -s TERM -- -9999',
            'kill -9 1111',
            'kill -TERM -notapid',
        ):
            await watcher.settle_from_tool_call(
                conversation_id='conv-a',
                tool_name='shell',
                tool_call_id='other_call',
                args={'command': cmd, 'timeout': 5},
                result={'non_str': True},
            )
        # Reading `status.json` while job is still running (or status check raises) does not settle.
        await watcher.settle_from_tool_call(
            conversation_id='conv-a',
            tool_name='read_file',
            tool_call_id='read_1',
            args={'path': f'/ws/{job_id}/status.json'},
            result='{"pid": 4242, "exit_code": null}',
        )
        await watcher.settle_from_tool_call(
            conversation_id='conv-a',
            tool_name='read_file',
            tool_call_id='read_2',
            args={'path': f'/ws/{job_id}/status.json'},
            result='{"pid": 4242, "exit_code": 0}',
        )
        raise_status = True
        await watcher.settle_from_tool_call(
            conversation_id='conv-a',
            tool_name='read_file',
            tool_call_id='read_3',
            args={'path': f'/ws/{job_id}/status.json'},
            result='{"pid": 4242, "exit_code": 0}',
        )
        raise_status = False

        # Merely listing `status.json` without finished-status JSON in the result must not settle even once finished.
        running_flag = False
        await watcher.settle_from_tool_call(
            conversation_id='conv-a',
            tool_name='shell',
            tool_call_id='ls_status',
            args={'command': f'ls /ws/{job_id}/status.json'},
            result=ToolReturn(f'/ws/{job_id}/status.json\n', metadata={'exit_code': 0}),
        )
        assert any(t.get_name() == f'pax-shell-job-{job_id[:8]}' for t in _watcher_tasks()) or watcher.waiting('conv-a')

        # Reading finished status JSON via `shell` (`ToolReturn[str]`) settles the job.
        await watcher.settle_from_tool_call(
            conversation_id='conv-a',
            tool_name='shell',
            tool_call_id='read_4',
            args={'command': f'cat /ws/{job_id}/status.json'},
            result=ToolReturn('{"pid": 4242, "exit_code": 0}\n', metadata={'exit_code': 0}),
        )
        for _ in range(3):
            await anyio.lowlevel.checkpoint()
        assert not watcher.waiting('conv-a')

        # Guarded/failed kill and `stop.ps1` must NOT settle while the job still reports running or status raises.
        chain_id = 'e' * 32
        running_flag = True
        watcher.on_job_started(
            _fake_job(
                job_id=chain_id,
                pid=7373,
                conversation_id='conv-a',
                tool_name='shell',
                tool_call_id='chain_launch',
                status=poll_running_status,
            )
        )
        await anyio.lowlevel.checkpoint()
        await watcher.settle_from_tool_call(
            conversation_id='conv-a',
            tool_name='shell',
            tool_call_id='guarded_stop',
            args={'command': 'false && kill -- -7373'},
            result=ToolReturn('', metadata={'exit_code': 1}),
        )
        assert any(t.get_name() == f'pax-shell-job-{chain_id[:8]}' for t in _watcher_tasks())

        raise_status = True
        await watcher.settle_from_tool_call(
            conversation_id='conv-a',
            tool_name='shell',
            tool_call_id='error_stop',
            args={'command': 'kill -- -7373'},
            result=ToolReturn('', metadata={'exit_code': 0}),
        )
        raise_status = False
        assert any(t.get_name() == f'pax-shell-job-{chain_id[:8]}' for t in _watcher_tasks())

        # Once the job actually stops (including on a brief re-check after async SIGTERM), chained `kill` settles it.
        stop_checks = 0

        async def status_stops_on_retry() -> tuple[bool, int | None]:
            nonlocal stop_checks
            stop_checks += 1
            return (True, None) if stop_checks == 1 else (False, 143)

        retry_id = 'f' * 32
        watcher.on_job_started(
            _fake_job(
                job_id=retry_id,
                pid=7474,
                conversation_id='conv-a',
                tool_name='shell',
                tool_call_id='retry_launch',
                status=status_stops_on_retry,
            )
        )
        await watcher.settle_from_tool_call(
            conversation_id='conv-a',
            tool_name='shell',
            tool_call_id='retry_stop',
            args={'command': 'kill -- -7474'},
            result=ToolReturn('', metadata={'exit_code': 0}),
        )
        for _ in range(3):
            await anyio.lowlevel.checkpoint()
        assert not any(t.get_name() == f'pax-shell-job-{retry_id[:8]}' for t in _watcher_tasks())

        running_flag = False
        await watcher.settle_from_tool_call(
            conversation_id='conv-a',
            tool_name='shell',
            tool_call_id='chain_stop',
            args={'command': 'echo stopping; kill -- -7373 && echo done'},
            result=ToolReturn('stopping\ndone\n', metadata={'exit_code': 0}),
        )
        for _ in range(3):
            await anyio.lowlevel.checkpoint()
        assert not any(t.get_name() == f'pax-shell-job-{chain_id[:8]}' for t in _watcher_tasks())
        assert not watcher.waiting('conv-a')

        # Windows `stop.ps1` settles a watched job only once `status()` confirms it stopped.
        win_id = 'c' * 32
        running_flag = True
        watcher.on_job_started(
            _fake_job(
                job_id=win_id,
                pid=5151,
                conversation_id='conv-a',
                tool_name='shell',
                tool_call_id='win_launch',
                status=poll_running_status,
            )
        )
        await anyio.lowlevel.checkpoint()
        await watcher.settle_from_tool_call(
            conversation_id='conv-a',
            tool_name='shell',
            tool_call_id='win_stop_failed',
            args={'command': f"& 'C:\\ws\\{win_id}\\stop.ps1'"},
            result='',
        )
        assert any(t.get_name() == f'pax-shell-job-{win_id[:8]}' for t in _watcher_tasks())
        running_flag = False
        await watcher.settle_from_tool_call(
            conversation_id='conv-a',
            tool_name='shell',
            tool_call_id='win_stop',
            args={'command': f"& 'C:\\ws\\{win_id}\\stop.ps1'"},
            result='',
        )
        for _ in range(3):
            await anyio.lowlevel.checkpoint()
        assert not any(t.get_name() == f'pax-shell-job-{win_id[:8]}' for t in _watcher_tasks())

        # Pending and in-flight `shell` jobs settle when observed or killed.
        done_id = 'd' * 32

        async def status_done() -> tuple[bool, int | None]:
            return False, 0

        watcher.on_job_started(
            _fake_job(
                job_id=done_id,
                pid=6161,
                conversation_id='conv-a',
                tool_name='shell',
                tool_call_id='done_launch',
                status=status_done,
            )
        )
        while not watcher.waiting('conv-a'):
            await anyio.lowlevel.checkpoint()
        dequeued: list[str] = []
        with watcher.receiving(
            conversation_id='conv-a',
            deliver=lambda completion, priority: 'eq-in-flight',
            dequeue=lambda eid: dequeued.append(eid) is None,
        ):
            await watcher.settle_from_tool_call(
                conversation_id='conv-a',
                tool_name='shell',
                tool_call_id='kill_in_flight',
                args={'command': 'kill -9 -6161'},
                result='',
            )
        assert dequeued == ['eq-in-flight']
        assert not watcher.waiting('conv-a')

        # `settle_from_tool_call` is a no-op when no `shell` jobs exist for the conversation.
        await watcher.settle_from_tool_call(
            conversation_id='conv-other',
            tool_name='shell',
            tool_call_id='noop',
            args={'command': 'echo hi'},
            result='hi',
        )

        gate.set()
        watcher.clear()


async def test_session_preserves_sole_combined_capability_plugin_with_shell_jobs(tmp_path: Path) -> None:
    """When `shell_jobs` is enabled, a sole non-deferred `CombinedCapability` plugin keeps its workspace override."""
    sandbox = tmp_path / 'sandbox'
    sandbox.mkdir()
    host_dir = tmp_path / 'host'
    host_dir.mkdir()
    working_dirs: list[str] = []
    observers_seen: list[object] = []

    class Probe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            working_dirs.append(await ctx.workspace.working_dir())
            observers_seen.append(current_shell_job_observer())

    class SandboxGroup(CombinedCapability[None]):
        def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
            return LocalWorkspaceBackend(sandbox)

    agent = Agent(TestModel(custom_output_text='ok'), deps_type=type(None), capabilities=[LocalWorkspace(host_dir)])
    session = Session(
        agent,
        deps=None,
        workspace=tmp_path,
        plugins=[SandboxGroup([Probe()])],
    )
    watcher = ShellJobWatcher(
        conversation_id=lambda: session.summary.id,
        can_wake=lambda: True,
        wake=lambda: True,
    )
    async with watcher.opened():
        session.shell_jobs = watcher
        result = await session.prompt('check workspace')

    assert result.output == 'ok'
    assert working_dirs == [str(sandbox.resolve())]
    assert observers_seen == [None]
