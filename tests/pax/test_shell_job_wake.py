"""Tests for waking an idle Pax session when a background shell job finishes."""

from __future__ import annotations

import asyncio
import os
import shlex
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from io import StringIO
from pathlib import Path
from typing import Literal

import anyio
import pytest
from prompt_toolkit.history import InMemoryHistory
from rich.console import Console

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.capabilities import CombinedCapability
from pydantic_ai.messages import ToolResultSource, ToolReturn, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import WorkspaceError
from pydantic_ai_harness.guardrails import GuardrailResult, ToolBlocked, ToolGuardrail, ToolResultInfo
from pydantic_ai_harness.shell import BackgroundShellJob, Shell, ShellJobResultPart
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.capability_guard import PluginGuard
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.shell_jobs import ShellJobWatcher
from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptBuffer
from pydantic_ai_pax.ui.prompt.terminal import Terminal

from .._timeouts import READINESS_WAIT_TIMEOUT

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='FIFO test gate requires POSIX')


def _streaming_model(
    respond: Callable[[list[ModelMessage], AgentInfo], Awaitable[ModelResponse]],
) -> FunctionModel:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        response = await respond(messages, info)
        for index, part in enumerate(response.parts):
            if isinstance(part, ToolCallPart):
                yield {
                    index: DeltaToolCall(
                        name=part.tool_name,
                        json_args=part.args_as_json_str(),
                        tool_call_id=part.tool_call_id,
                    )
                }
            else:
                assert isinstance(part, TextPart)
                yield part.content

    return FunctionModel(respond, stream_function=stream)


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


def _job_results(messages: list[ModelMessage]) -> list[ShellJobResultPart]:
    return [
        part
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ShellJobResultPart)
    ]


def _user_prompts(messages: list[ModelMessage]) -> list[UserPromptPart]:
    return [
        part
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, UserPromptPart)
    ]


def _fake_job(
    *,
    job_id: str = 'a' * 32,
    conversation_id: str | None = 'conv-1',
    tool_name: str = 'shell',
    tool_call_id: str | None = 'call_1',
    status: Callable[[], Awaitable[tuple[bool, int | None]]],
    read_result: Callable[[], Awaitable[tuple[int | None, str]]],
) -> BackgroundShellJob:
    return BackgroundShellJob(
        job_id=job_id,
        command='echo hi',
        pid=1234,
        tool_name='start_command' if tool_name == 'start_command' else 'shell',
        tool_call_id=tool_call_id,
        conversation_id=conversation_id,
        output_path='/tmp/output.log',
        status_path='/tmp/status.json',
        _status=status,
        _read_result=read_result,
    )


async def test_idle_session_wakes_on_persistent_shell_background_job_finish(tmp_path: Path) -> None:
    """When a background `shell` job finishes while Pax is idle, exactly one automated turn runs with tool data."""
    gate = tmp_path / 'gate'
    os.mkfifo(gate)
    command = f'cat {shlex.quote(str(gate))}; printf "build-ok\\n"'
    turn_step = 0
    first_turn_done = anyio.Event()
    woken_done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(
                parts=[ToolCallPart('shell', {'command': command, 'mode': 'background'}, tool_call_id='call_bg_1')]
            )
        if turn_step == 2:
            first_turn_done.set()
            return ModelResponse(parts=[TextPart('Running in background.')])
        woken_done.set()
        return ModelResponse(parts=[TextPart('Background job finished.')])

    agent = Agent(_streaming_model(respond), capabilities=[Shell(denied_commands=[], tools=['shell'])])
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
    assert turn_step == 3
    assert not _watcher_tasks()

    user_prompts = _user_prompts(shell.session.messages)
    assert len(user_prompts) == 1
    assert user_prompts[0].content == 'run build in background'

    results = _job_results(shell.session.messages)
    assert len(results) == 1
    assert results[0].source == ToolResultSource(tool_name='shell', tool_call_id='call_bg_1')
    assert results[0].tool_name == 'shell'
    assert results[0].tool_call_id == 'call_bg_1'
    assert results[0].outcome is None
    assert 'build-ok' in results[0].content
    assert 'PID:' in results[0].content
    assert '[exit code: 0]' in results[0].content


async def test_idle_session_wakes_on_start_command_finish_with_secret_masking(tmp_path: Path) -> None:
    """`start_command` jobs wake an idle session on finish, masking `secret_env` like `check_command`."""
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
        woken_done.set()
        return ModelResponse(parts=[TextPart('Saw failure.')])

    agent = Agent(
        _streaming_model(respond),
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
    assert turn_step == 3
    assert len(_user_prompts(shell.session.messages)) == 1

    results = _job_results(shell.session.messages)
    assert len(results) == 1
    assert results[0].source == ToolResultSource(tool_name='start_command', tool_call_id='call_start_1')
    assert results[0].outcome == 'failed'
    assert '[REDACTED:API_TOKEN]' in results[0].content
    assert 'secret-xyz-999' not in results[0].content
    assert '[stderr]\nboom' in results[0].content
    assert '[exit code: 7]' in results[0].content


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

    agent = Agent(_streaming_model(respond), capabilities=[Shell(denied_commands=[], tools=['shell'])])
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
    results = _job_results(shell.session.messages)
    assert len(results) == 1
    assert results[0].tool_call_id == 'c2'
    assert 'late-done' in results[0].content


async def test_stop_command_suppresses_wake(tmp_path: Path) -> None:
    """Stopping a `start_command` job cancels a live watch or drops an already-polled completion without waking."""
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

    agent = Agent(_streaming_model(respond), capabilities=[Shell(denied_commands=[])])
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
    assert _job_results(shell.session.messages) == []


async def test_job_finishing_mid_turn_delivers_when_idle_without_extra_turn(tmp_path: Path) -> None:
    """A background job that finishes before the launching turn ends is delivered `when_idle` in that same turn."""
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
            return ModelResponse(
                parts=[ToolCallPart('shell', {'command': command, 'mode': 'background'}, tool_call_id='mid_1')]
            )
        if turn_step == 2:
            mid_turn_ready.set()
            await proceed_second_step.wait()
            return ModelResponse(parts=[TextPart('Initial answer before idle delivery.')])
        turn_finished.set()
        return ModelResponse(parts=[TextPart('Received mid-turn result.')])

    agent = Agent(_streaming_model(respond), capabilities=[Shell(denied_commands=[], tools=['shell'])])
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
    assert turn_step == 3
    results = _job_results(shell.session.messages)
    assert len(results) == 1
    assert 'mid-turn-ok' in results[0].content
    # Delivered in the same run (same `run_id` as the initial user request), not a separate automated turn.
    request_run_ids = {
        msg.run_id for msg in shell.session.messages if isinstance(msg, ModelRequest) and msg.run_id is not None
    }
    assert len(request_run_ids) == 1


async def test_multiple_idle_jobs_coalesce_into_one_automated_turn(tmp_path: Path) -> None:
    """Two jobs finishing while idle coalesce into one automated turn delivering both results."""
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

    agent = Agent(_streaming_model(respond))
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

            async def read_one() -> tuple[int | None, str]:
                return 0, 'first\n[exit code: 0]'

            async def read_two() -> tuple[int | None, str]:
                return 0, 'second\n[exit code: 0]'

            shell.shell_jobs.on_job_started(
                _fake_job(
                    job_id='1' * 32,
                    conversation_id=cid,
                    tool_call_id='c1',
                    status=status_done,
                    read_result=read_one,
                )
            )
            shell.shell_jobs.on_job_started(
                _fake_job(
                    job_id='2' * 32,
                    conversation_id=cid,
                    tool_call_id='c2',
                    status=status_done,
                    read_result=read_two,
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
    results = _job_results(shell.session.messages)
    assert {part.tool_call_id for part in results} == {'c1', 'c2'}


async def test_conversation_switch_and_line_mode_do_not_wake(tmp_path: Path) -> None:
    """Switching conversations with `/new` cancels watches for the old conversation; line mode never wakes."""
    gate = tmp_path / 'gate'
    os.mkfifo(gate)
    command = f'cat {shlex.quote(str(gate))}; printf "old-conv\\n"'
    turn_step = 0
    first_done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(
                parts=[ToolCallPart('shell', {'command': command, 'mode': 'background'}, tool_call_id='old_bg')]
            )
        first_done.set()
        return ModelResponse(parts=[TextPart('Started in old conv.')])

    agent = Agent(_streaming_model(respond), capabilities=[Shell(denied_commands=[], tools=['shell'])])
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('start old job')
            await first_done.wait()
            await _wait_until_idle(shell)
            old_conv_id = shell.session.summary.id
            assert len(_watcher_tasks()) == 1
            shell.send_input('/new')
            await _wait_until_conversation_changes(shell, old_conv_id)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert _watcher_tasks() == []
            assert not shell.shell_jobs.waiting(old_conv_id)
            await _open_gate(gate)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert not shell.shell_jobs.waiting(old_conv_id)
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
    assert _job_results(shell.session.messages) == []

    # Line-mode terminal (`can_wake is False`) ignores started jobs.
    line_shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model=None),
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

        async def status_ok() -> tuple[bool, int | None]:  # pragma: no cover
            return False, 0

        async def read_ok() -> tuple[int | None, str]:  # pragma: no cover
            return 0, 'ok'

        line_shell.shell_jobs.on_job_started(
            _fake_job(conversation_id=line_shell.session.summary.id, status=status_ok, read_result=read_ok)
        )
        assert not line_shell.shell_jobs.waiting(line_shell.session.summary.id)
    await line_shell.close('exit')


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

    # Ignored when not opened.
    async def status_done() -> tuple[bool, int | None]:
        return False, 0

    async def read_done() -> tuple[int | None, str]:
        return 0, 'ok'

    watcher.on_job_started(_fake_job(conversation_id='conv-a', status=status_done, read_result=read_done))
    assert not watcher.waiting('conv-a')

    async with watcher.opened():
        assert watcher.is_open
        with pytest.raises(RuntimeError, match='already opened'):
            async with watcher.opened():
                pass  # pragma: no cover

        # Different conversation (such as a delegated sub-agent) is ignored.
        watcher.on_job_started(
            _fake_job(job_id='b' * 32, conversation_id='sub-task', status=status_done, read_result=read_done)
        )
        for _ in range(3):
            await anyio.lowlevel.checkpoint()
        assert wakes == 0

        # Workspace error in `status()` stops cleanly without waking.
        async def fail_status() -> tuple[bool, int | None]:
            raise WorkspaceError('closed')

        watcher.on_job_started(
            _fake_job(job_id='c' * 32, conversation_id='conv-a', status=fail_status, read_result=read_done)
        )

        # OSError in `read_result()` stops cleanly without waking.
        async def fail_read() -> tuple[int | None, str]:
            raise OSError('gone')

        watcher.on_job_started(
            _fake_job(job_id='d' * 32, conversation_id='conv-a', status=status_done, read_result=fail_read)
        )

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

        job = _fake_job(job_id='e' * 32, conversation_id='conv-a', status=poll_then_finish, read_result=read_done)
        watcher.on_job_started(job)
        watcher.on_job_started(job)  # duplicate ignored
        for _ in range(5):
            await anyio.lowlevel.checkpoint()
        assert sleep_calls >= 1

        # Enqueue into an active run whose queue is already closed re-pends and wakes.
        async def deliver_closed(completion: object, priority: Literal['asap', 'when_idle']) -> str | None:
            return None

        async with watcher.receiving(
            conversation_id='conv-a',
            deliver=deliver_closed,
            dequeue=lambda eid: False,
        ):
            gate.set()
            while not watcher.waiting('conv-a'):
                await anyio.lowlevel.checkpoint()
        assert wakes == 1

        # Draining pending items when the queue is closed preserves all items without looping.
        watcher.on_job_started(
            _fake_job(job_id='a' * 32, conversation_id='conv-a', status=status_done, read_result=read_done)
        )
        for _ in range(5):
            await anyio.lowlevel.checkpoint()
        async with watcher.receiving(
            conversation_id='conv-a',
            deliver=deliver_closed,
            dequeue=lambda eid: False,
        ):
            pass
        assert watcher.waiting('conv-a')

        # `on_job_stopped` drops a queued pending result.
        watcher.on_job_stopped('e' * 32, conversation_id='conv-a')
        watcher.on_job_stopped('a' * 32, conversation_id='conv-a')
        assert not watcher.waiting('conv-a')
        watcher.on_job_stopped('missing', conversation_id='conv-a')
        watcher.clear()


async def test_shell_job_watcher_in_flight_and_guardrail_abort_edge_cases() -> None:
    """Not a VCR test: pins in-flight drop/re-pend on error/cancel and `ToolBlocked` drain propagation."""
    wakes = 0

    def wake() -> bool:
        nonlocal wakes
        wakes += 1
        return True

    async def status_done() -> tuple[bool, int | None]:
        return False, 0

    async def read_done() -> tuple[int | None, str]:
        return 0, 'ok'

    watcher = ShellJobWatcher(
        conversation_id=lambda: 'conv-a',
        can_wake=lambda: True,
        wake=wake,
    )

    async with watcher.opened():
        # In-flight drop via `on_job_stopped` calls `dequeue`, and unacknowledged normal exit re-pends and wakes.
        watcher.on_job_started(
            _fake_job(job_id='f' * 32, conversation_id='conv-a', status=status_done, read_result=read_done)
        )
        watcher.on_job_started(
            _fake_job(job_id='0' * 32, conversation_id='conv-a', status=status_done, read_result=read_done)
        )
        while not watcher.waiting('conv-a'):
            await anyio.lowlevel.checkpoint()
        for _ in range(5):
            await anyio.lowlevel.checkpoint()
        wakes_before = wakes
        dequeued: list[str] = []
        seq = 0

        async def deliver_ok(completion: object, priority: Literal['asap', 'when_idle']) -> str:
            nonlocal seq
            seq += 1
            return f'eq-{seq}'

        async with watcher.receiving(
            conversation_id='conv-a',
            deliver=deliver_ok,
            dequeue=lambda eid: dequeued.append(eid) is None,
        ):
            watcher.on_job_stopped('f' * 32, conversation_id='conv-a')
        assert dequeued == ['eq-1']
        assert watcher.waiting('conv-a')
        assert wakes == wakes_before + 1

        # Failure or cancellation during `receiving` re-pends without waking (no retry loop).
        wakes_before_fail = wakes
        with pytest.raises(RuntimeError, match='boom'):
            async with watcher.receiving(
                conversation_id='conv-a',
                deliver=deliver_ok,
                dequeue=lambda eid: True,
            ):
                raise RuntimeError('boom')
        assert watcher.waiting('conv-a')
        assert wakes == wakes_before_fail

        with anyio.CancelScope() as scope:
            async with watcher.receiving(
                conversation_id='conv-a',
                deliver=deliver_ok,
                dequeue=lambda eid: True,
            ):
                scope.cancel()
                await anyio.lowlevel.checkpoint()
        assert watcher.waiting('conv-a')
        assert wakes == wakes_before_fail

        # `clear(conversation_id=...)` drops pending results for that conversation.
        watcher.clear(conversation_id='conv-a')
        assert not watcher.waiting('conv-a')

        # Mid-turn `drain_when_idle` with `ToolBlocked` propagates and preserves later pending completions.
        async def deliver_blocked(completion: object, priority: Literal['asap', 'when_idle']) -> str | None:
            raise ToolBlocked('blocked live')

        async with watcher.receiving(
            conversation_id='conv-a',
            deliver=deliver_blocked,
            dequeue=lambda eid: False,
        ):
            watcher.on_job_started(
                _fake_job(job_id='9' * 32, conversation_id='conv-a', status=status_done, read_result=read_done)
            )
            watcher.on_job_started(
                _fake_job(job_id='6' * 32, conversation_id='conv-a', status=status_done, read_result=read_done)
            )
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            with pytest.raises(ToolBlocked, match='blocked live'):
                await watcher.drain_when_idle('conv-a')
        assert watcher.waiting('conv-a')
        watcher.clear()

        # Pending drain with `ToolBlocked` propagates and preserves later pending completions.
        watcher.on_job_started(
            _fake_job(job_id='7' * 32, conversation_id='conv-a', status=status_done, read_result=read_done)
        )
        watcher.on_job_started(
            _fake_job(job_id='8' * 32, conversation_id='conv-a', status=status_done, read_result=read_done)
        )
        for _ in range(5):
            await anyio.lowlevel.checkpoint()
        with pytest.raises(ToolBlocked, match='blocked live'):
            async with watcher.receiving(
                conversation_id='conv-a',
                deliver=deliver_blocked,
                dequeue=lambda eid: False,
            ):
                pass  # pragma: no cover
        # The second queued completion remains pending after the first was blocked.
        assert watcher.waiting('conv-a')

        # Stopping a job while its watch is reading prevents queuing and skips any later duplicate start.
        read_gate = anyio.Event()

        async def gated_read() -> tuple[int | None, str]:
            await read_gate.wait()
            return 0, 'late'  # pragma: no cover

        watcher.clear()
        late_job = _fake_job(job_id='5' * 32, conversation_id='conv-a', status=status_done, read_result=gated_read)
        watcher.on_job_started(late_job)
        await anyio.lowlevel.checkpoint()
        watcher.on_job_stopped('5' * 32, conversation_id='conv-a')
        read_gate.set()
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


async def test_cancel_during_deliver_restores_current_and_remaining_completions() -> None:
    """Not a VCR test: pins cancellation during `deliver` restoring the full remaining batch without waking."""
    wakes = 0

    def wake() -> bool:
        nonlocal wakes
        wakes += 1
        return True

    async def status_done() -> tuple[bool, int | None]:
        return False, 0

    async def read_done() -> tuple[int | None, str]:
        return 0, 'ok'

    watcher = ShellJobWatcher(
        conversation_id=lambda: 'conv-a',
        can_wake=lambda: True,
        wake=wake,
    )
    async with watcher.opened():
        watcher.on_job_started(
            _fake_job(
                job_id='1' * 32, conversation_id='conv-a', tool_call_id='c1', status=status_done, read_result=read_done
            )
        )
        watcher.on_job_started(
            _fake_job(
                job_id='2' * 32, conversation_id='conv-a', tool_call_id='c2', status=status_done, read_result=read_done
            )
        )
        for _ in range(5):
            await anyio.lowlevel.checkpoint()
        assert watcher.waiting('conv-a')
        wakes_before = wakes

        with anyio.CancelScope() as scope:

            async def cancel_mid_deliver(completion: object, priority: Literal['asap', 'when_idle']) -> str | None:
                scope.cancel()
                await anyio.lowlevel.checkpoint()
                return 'never'  # pragma: no cover

            async with watcher.receiving(
                conversation_id='conv-a',
                deliver=cancel_mid_deliver,
                dequeue=lambda eid: True,
            ):
                pass  # pragma: no cover

        # Failed/cancelled run does not wake, and neither the cancelled completion nor later ones are dropped.
        assert wakes == wakes_before
        assert watcher.waiting('conv-a')

        delivered_ids: list[str] = []

        async def record_deliver(completion: object, priority: Literal['asap', 'when_idle']) -> str:
            delivered_ids.append(getattr(completion, 'job_id'))
            return f'eq-{len(delivered_ids)}'

        async with watcher.receiving(
            conversation_id='conv-a',
            deliver=record_deliver,
            dequeue=lambda eid: True,
        ):
            watcher.acknowledge('eq-1')
            watcher.acknowledge('eq-2')
        assert delivered_ids == ['1' * 32, '2' * 32]
        assert not watcher.waiting('conv-a')


async def test_idle_wake_runs_tool_guardrail_result_guards(tmp_path: Path) -> None:
    """Async shell completions pass through active `ToolGuardrail.result_guard` hooks before enqueueing."""
    gate = tmp_path / 'gate'
    os.mkfifo(gate)
    command = f'cat {shlex.quote(str(gate))}; printf "leak=SUPER_SECRET\\n"'
    turn_step = 0
    first_done = anyio.Event()
    woken_done = anyio.Event()
    guard_order: list[str] = []

    def outer_guard(info: ToolResultInfo) -> GuardrailResult:
        guard_order.append(f'outer:{info.name}')
        text = str(info.result)
        return GuardrailResult.replace(f'{text}\n[outer-checked]')

    def middle_guard(info: ToolResultInfo) -> GuardrailResult:
        guard_order.append(f'middle:{info.name}')
        text = str(info.result)
        return GuardrailResult.replace(ToolReturn(return_value=f'{text}\n[middle-checked]'))

    def inner_guard(info: ToolResultInfo) -> GuardrailResult:
        guard_order.append(f'inner:{info.name}')
        text = str(info.result)
        if 'SUPER_SECRET' in text:
            return GuardrailResult.replace(text.replace('SUPER_SECRET', '[GUARD_REDACTED]'))
        return GuardrailResult.allow()

    def unrelated_guard(info: ToolResultInfo) -> GuardrailResult:  # pragma: no cover
        guard_order.append(f'unrelated:{info.name}')
        return GuardrailResult.block('should not run')

    def deferred_guard(info: ToolResultInfo) -> GuardrailResult:  # pragma: no cover
        guard_order.append(f'deferred:{info.name}')
        return GuardrailResult.block('inactive guard should not run')

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(
                parts=[ToolCallPart('shell', {'command': command, 'mode': 'background'}, tool_call_id='guarded_1')]
            )
        if turn_step == 2:
            first_done.set()
            return ModelResponse(parts=[TextPart('Started guarded job.')])
        woken_done.set()
        return ModelResponse(parts=[TextPart('Got screened result.')])

    # Include `PluginGuard(CombinedCapability)`, single-leaf `PluginGuard(ToolGuardrail)`,
    # deferred (inactive), and plain guardrails to verify `apply` traversal, filtering, and order.
    agent = Agent(
        _streaming_model(respond),
        capabilities=[
            Shell(denied_commands=[], tools=['shell']),
            PluginGuard(
                CombinedCapability(
                    [
                        ToolGuardrail(result_guard=outer_guard, tools=['shell']),
                        ToolGuardrail(result_guard=unrelated_guard, tools=['read_file']),
                        ToolGuardrail(
                            result_guard=deferred_guard,
                            tools=['shell'],
                            id='deferred_shell_guard',
                            defer_loading=True,
                        ),
                    ]
                ),
                plugin='test-guards',
            ),
            PluginGuard(ToolGuardrail(result_guard=middle_guard, tools=['shell']), plugin='test-single'),
            ToolGuardrail(result_guard=inner_guard, tools=['shell']),
        ],
    )
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('run guarded job')
            await first_done.wait()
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
    results = _job_results(shell.session.messages)
    assert len(results) == 1
    assert '[GUARD_REDACTED]' in results[0].content
    assert 'SUPER_SECRET' not in results[0].content
    assert '[middle-checked]' in results[0].content
    assert '[outer-checked]' in results[0].content
    # Async completion runs the exact same active guards in the exact same order as core's real tool return.
    assert len(guard_order) == 6
    assert guard_order[3:] == guard_order[:3]
    assert set(guard_order[3:]) == {'inner:shell', 'middle:shell', 'outer:shell'}
    assert all(not entry.startswith(('unrelated:', 'deferred:')) for entry in guard_order)


async def test_check_command_result_guard_screens_start_command_completion_and_handles_block_and_retry(
    tmp_path: Path,
) -> None:
    """A `ToolGuardrail(tools=['check_command'])` screens `start_command` wake completions, including `block`/`retry`."""
    gate1 = tmp_path / 'gate1'
    gate2 = tmp_path / 'gate2'
    os.mkfifo(gate1)
    os.mkfifo(gate2)
    cmd1 = f'cat {shlex.quote(str(gate1))}; printf "BLOCK_ME\\n"'
    cmd2 = f'cat {shlex.quote(str(gate2))}; printf "RETRY_ME\\n"'
    seen_names: list[str] = []

    def screen(info: ToolResultInfo) -> GuardrailResult:
        seen_names.append(info.name)
        text = str(info.result)
        if 'BLOCK_ME' in text:
            return GuardrailResult.block('blocked by result guard')
        assert 'RETRY_ME' in text
        return GuardrailResult.retry('retry feedback from guard')

    turn_step = 0
    first_done = anyio.Event()
    second_done = anyio.Event()
    woken1 = anyio.Event()
    woken2 = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(parts=[ToolCallPart('start_command', {'command': cmd1}, tool_call_id='st_block')])
        if turn_step == 2:
            first_done.set()
            return ModelResponse(parts=[TextPart('Started 1.')])
        if turn_step == 3:
            woken1.set()
            return ModelResponse(parts=[TextPart('Handled block.')])
        if turn_step == 4:
            return ModelResponse(parts=[ToolCallPart('start_command', {'command': cmd2}, tool_call_id='st_retry')])
        if turn_step == 5:
            second_done.set()
            return ModelResponse(parts=[TextPart('Started 2.')])
        woken2.set()
        return ModelResponse(parts=[TextPart('Handled retry.')])

    agent = Agent(
        _streaming_model(respond),
        capabilities=[
            Shell(denied_commands=[]),
            ToolGuardrail(result_guard=screen, tools=['check_command']),
        ],
    )
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('first')
            await first_done.wait()
            await _wait_until_idle(shell)
            await _open_gate(gate1)
            await woken1.wait()
            await _wait_until_idle(shell)

            shell.send_input('second')
            await second_done.wait()
            await _wait_until_idle(shell)
            await _open_gate(gate2)
            await woken2.wait()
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
    assert seen_names == ['check_command', 'check_command']
    results = _job_results(shell.session.messages)
    assert len(results) == 2
    assert results[0].content == 'blocked by result guard'
    assert 'BLOCK_ME' not in results[0].content
    assert results[1].content == 'retry feedback from guard'
    assert results[1].outcome == 'failed'
    assert 'RETRY_ME' not in results[1].content


async def test_check_command_collected_completion_is_not_guarded_twice(tmp_path: Path) -> None:
    """A `check_command`-collected job is guarded once by core (not re-guarded), while an idle wake is guarded once."""
    gate1 = tmp_path / 'gate1'
    gate2 = tmp_path / 'gate2'
    os.mkfifo(gate1)
    os.mkfifo(gate2)
    cmd1 = f'cat {shlex.quote(str(gate1))}; printf "first=SECRET_1\\n"'
    cmd2 = f'cat {shlex.quote(str(gate2))}; printf "second=SECRET_2\\n"'

    guard_calls: list[str] = []

    def counting_guard(info: ToolResultInfo) -> GuardrailResult:
        guard_calls.append(info.name)
        text = str(info.result)
        return GuardrailResult.replace(text.replace('SECRET_', '[REDACTED_]'))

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
            for msg in reversed(messages):
                if isinstance(msg, ModelRequest):
                    for part in msg.parts:
                        content = getattr(part, 'content', '')
                        if isinstance(content, str) and 'ID: ' in content:
                            started_id = content.split('ID: ', 1)[1].strip()
                            break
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
        woken_done.set()
        return ModelResponse(parts=[TextPart('Handled second job.')])

    agent = Agent(
        _streaming_model(respond),
        capabilities=[
            Shell(denied_commands=[]),
            ToolGuardrail(result_guard=counting_guard, tools=['check_command']),
        ],
    )
    shell = _make_shell(tmp_path, agent)
    await shell.loader.load_all()

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('run and check first')
            await started_first.wait()
            # Finish job 1 AND let the watcher observe it BEFORE `check_command` runs, proving no double-guard race.
            await _open_gate(gate1)
            await _wait_until_waiting(shell.shell_jobs, shell.session.summary.id)
            proceed_check.set()
            await turn1_done.wait()
            await _wait_until_idle(shell)
            assert guard_calls == ['check_command']
            assert _job_results(shell.session.messages) == []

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
    assert turn_step == 6
    # Job 1 guarded once via core's `check_command` tool return; job 2 guarded once via idle async delivery.
    assert guard_calls == ['check_command', 'check_command']
    results = _job_results(shell.session.messages)
    assert len(results) == 1
    assert results[0].tool_call_id == 'st_2'
    assert '[REDACTED_]2' in results[0].content
    assert 'SECRET_2' not in results[0].content
