"""Tests for `Shell` background job events, `ShellJobWatcher`, and `ShellJobReports`."""

from __future__ import annotations

import os
import shlex
import signal
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from inspect import isawaitable
from pathlib import Path
from typing import Literal

import anyio
import pytest
from pydantic import TypeAdapter

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.capabilities import AbstractCapability, on_event
from pydantic_ai.messages import CapabilityEvent
from pydantic_ai.models import ModelRequestParameters, StreamedResponse
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionDef, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.output import PendingModelResponse
from pydantic_ai.run import AgentRunResult
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import DeferredToolRequests, RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import (
    CommandResult,
    FileEntry,
    LocalWorkspaceBackend,
    Workspace,
    WorkspaceCommand,
    WorkspaceError,
    WorkspaceRef,
)
from pydantic_ai_harness.shell import (
    LIVENESS_CHECK_INTERVAL,
    BackgroundShellJob,
    CommandBackgroundedEvent,
    CommandCollectedEvent,
    Shell,
    ShellJobFinishedPart,
    ShellJobReports,
    ShellJobWatcher,
    ShellLaunchTool,
)

from ..._timeouts import READINESS_WAIT_TIMEOUT

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='FIFO test gate requires POSIX')


def _streamed(respond: FunctionDef) -> FunctionModel:
    """Wrap `respond` with a `stream_function` so `@on_event` listeners receive streamed capability events."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        result = respond(messages, info)
        response = await result if isawaitable(result) else result
        for index, part in enumerate(response.parts):
            if isinstance(part, TextPart):
                yield part.content
            else:
                assert isinstance(part, ToolCallPart)
                yield {
                    index: DeltaToolCall(
                        name=part.tool_name,
                        json_args=part.args_as_json_str(),
                        tool_call_id=part.tool_call_id,
                    )
                }

    return FunctionModel(respond, stream_function=stream)


class _RecordingEvents(AbstractCapability[object]):
    """Record `CommandBackgroundedEvent` and `CommandCollectedEvent` from a run."""

    def __init__(self) -> None:
        self.backgrounded: list[CommandBackgroundedEvent] = []
        self.collected: list[CommandCollectedEvent] = []

    @on_event(CommandBackgroundedEvent)
    async def on_backgrounded(self, ctx: RunContext[object], event: CommandBackgroundedEvent) -> None:
        self.backgrounded.append(event)

    @on_event(CommandCollectedEvent)
    async def on_collected(self, ctx: RunContext[object], event: CommandCollectedEvent) -> None:
        self.collected.append(event)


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
    alive_fn: Callable[[], Awaitable[bool]] | None = None

    async def status(self) -> tuple[bool, int | None]:
        return await self.status_fn()

    async def is_alive(self) -> bool:
        return True if self.alive_fn is None else await self.alive_fn()


def _fake_job(
    *,
    job_id: str = 'a' * 32,
    pid: int = 1234,
    conversation_id: str | None = 'conv-1',
    tool_name: ShellLaunchTool = 'shell',
    tool_call_id: str | None = 'call_1',
    output_path: str = '/tmp/output.log',
    status: Callable[[], Awaitable[tuple[bool, int | None]]],
    is_alive: Callable[[], Awaitable[bool]] | None = None,
) -> BackgroundShellJob:
    return _FakeJob(
        job_id=job_id,
        pid=pid,
        tool_name=tool_name,
        tool_call_id=tool_call_id,
        conversation_id=conversation_id,
        output_path=output_path,
        status_fn=status,
        alive_fn=is_alive,
    )


def _job_notices(messages: Sequence[ModelMessage]) -> list[ShellJobFinishedPart]:
    return [
        part
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ShellJobFinishedPart)
    ]


class _WindowsWorkspaceBackend:
    """Minimal `'windows'` workspace backend for exercising background job status and liveness checks."""

    ref = WorkspaceRef(provider='windows', id='C:\\project')
    workspace_platform: Literal['posix', 'windows'] = 'windows'

    def __init__(self) -> None:
        self.alive = True
        self.commands: list[WorkspaceCommand] = []

    async def working_dir(self) -> str:
        return 'C:\\project'

    async def realpath(self, path: str) -> str:
        return path

    async def make_dir(self, path: str) -> None:
        return None

    async def exists(self, path: str) -> bool:
        return path.endswith('.gitignore')

    async def read_bytes(self, path: str) -> bytes:
        if path.endswith('status.json'):
            return b'{"pid": 42, "exit_code": null}'
        raise FileNotFoundError(path)

    async def write_bytes(self, path: str, data: bytes) -> None:
        raise NotImplementedError

    async def stat(self, path: str) -> FileEntry:
        raise FileNotFoundError(path)

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        raise NotImplementedError

    async def remove(self, path: str) -> None:
        raise NotImplementedError

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        shell: bool = False,
    ) -> CommandResult:
        self.commands.append(command)
        if isinstance(command, str) and command.startswith('if (Get-Process -Id '):
            return CommandResult(stdout='', stderr='', exit_code=0 if self.alive else 1)
        return CommandResult(stdout='42 -\n', stderr='', exit_code=0)


def _release_fifo(path: Path) -> None:
    with suppress(OSError):
        os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))


async def _open_gate(path: Path) -> None:
    def _write() -> None:
        with path.open('wb'):
            pass

    await anyio.to_thread.run_sync(_write)


async def _wait_finished(job: BackgroundShellJob) -> int | None:
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        # real-wait: detached shell supervisor is a real OS process that sets no in-process event
        while True:
            running, exit_code = await job.status()
            if not running:
                return exit_code
            await anyio.sleep(0.02)


class TestShellBackgroundEvents:
    """`Shell` emits `CommandBackgroundedEvent` and `CommandCollectedEvent` on the capability event stream."""

    async def test_persistent_shell_background_and_foreground(self, tmp_path: Path) -> None:
        gate = tmp_path / 'gate'
        os.mkfifo(gate)
        bg_cmd = f'cat {shlex.quote(str(gate))}; printf "hello\\n"'
        step = 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('shell', {'command': 'printf "fast\\n"', 'mode': 'foreground'}, tool_call_id='fg'),
                        ToolCallPart('shell', {'command': bg_cmd, 'mode': 'background'}, tool_call_id='bg'),
                    ]
                )
            return ModelResponse(parts=[TextPart('ok')])

        recorder = _RecordingEvents()
        agent = Agent(
            _streamed(respond),
            capabilities=[Shell(working_dir=tmp_path, denied_commands=[], tools=['shell']), recorder],
        )
        try:
            await agent.run('run both', conversation_id='conv-1')

            assert len(recorder.backgrounded) == 1
            event = recorder.backgrounded[0]
            assert event.launch_tool == 'shell'
            assert event.tool_call_id == 'bg'
            assert event.command == bg_cmd
            assert event.pid > 0
            assert event.output_path.endswith('output.log')
            assert event.status_path.endswith('status.json')
            assert event.job is not None
            job = event.job
            assert job.tool_name == 'shell'
            assert job.tool_call_id == 'bg'
            assert job.conversation_id == 'conv-1'
            assert job.command == bg_cmd
            assert job.pid == event.pid
            assert job.output_path == event.output_path
            assert job.status_path == event.status_path
            assert (await job.status()) == (True, None)
            assert await job.is_alive() is True

            # Serialization drops the live `job` handle while preserving the event's metadata.
            adapter = TypeAdapter(CapabilityEvent)
            round_tripped = adapter.validate_json(adapter.dump_json(event))
            assert isinstance(round_tripped, CommandBackgroundedEvent)
            assert round_tripped.job_id == event.job_id
            assert round_tripped.launch_tool == 'shell'
            assert round_tripped.job is None

            await _open_gate(gate)
            assert await _wait_finished(job) == 0
        finally:
            _release_fifo(gate)

    async def test_persistent_shell_foreground_timeout_emits_backgrounded_event(self, tmp_path: Path) -> None:
        gate = tmp_path / 'gate'
        os.mkfifo(gate)
        cmd = f'cat {shlex.quote(str(gate))}'
        step = 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            'shell',
                            {'command': cmd, 'mode': 'foreground', 'timeout': 0.05},
                            tool_call_id='fg_timeout',
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart('timed out')])

        recorder = _RecordingEvents()
        agent = Agent(
            _streamed(respond),
            capabilities=[Shell(working_dir=tmp_path, denied_commands=[], tools=['shell']), recorder],
        )
        try:
            await agent.run('slow fg', conversation_id='conv-fg')

            assert len(recorder.backgrounded) == 1
            event = recorder.backgrounded[0]
            assert event.launch_tool == 'shell'
            assert event.tool_call_id == 'fg_timeout'
            assert event.job is not None

            await _open_gate(gate)
            assert await _wait_finished(event.job) == 0
        finally:
            _release_fifo(gate)

    async def test_start_check_stop_command_events(self, tmp_path: Path) -> None:
        gate1 = tmp_path / 'gate1'
        gate2 = tmp_path / 'gate2'
        os.mkfifo(gate1)
        os.mkfifo(gate2)
        cmd1 = f'cat {shlex.quote(str(gate1))}; printf "out\\n"; printf "err\\n" >&2; exit 3'
        cmd2 = f'cat {shlex.quote(str(gate2))}'
        step = 0
        started_by_call: dict[str, BackgroundShellJob] = {}

        class _CapturingEvents(AbstractCapability[object]):
            def __init__(self) -> None:
                self.backgrounded: list[CommandBackgroundedEvent] = []
                self.collected: list[CommandCollectedEvent] = []

            @on_event(CommandBackgroundedEvent)
            async def on_backgrounded(self, ctx: RunContext[object], event: CommandBackgroundedEvent) -> None:
                self.backgrounded.append(event)
                assert event.tool_call_id is not None and event.job is not None
                started_by_call[event.tool_call_id] = event.job

            @on_event(CommandCollectedEvent)
            async def on_collected(self, ctx: RunContext[object], event: CommandCollectedEvent) -> None:
                self.collected.append(event)

        recorder = _CapturingEvents()

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('start_command', {'command': cmd1}, tool_call_id='start_1'),
                        ToolCallPart('start_command', {'command': cmd2}, tool_call_id='start_2'),
                    ]
                )
            if step == 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            'check_command',
                            {'command_id': started_by_call['start_1'].job_id},
                            tool_call_id='check_running',
                        ),
                        ToolCallPart(
                            'stop_command',
                            {'command_id': started_by_call['start_2'].job_id},
                            tool_call_id='stop_2',
                        ),
                    ]
                )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            _streamed(respond),
            capabilities=[Shell(working_dir=tmp_path, denied_commands=[]), recorder],
        )
        try:
            await agent.run('manage jobs', conversation_id='conv-2')

            assert set(started_by_call) == {'start_1', 'start_2'}
            assert {event.launch_tool for event in recorder.backgrounded} == {'start_command'}
            job1 = started_by_call['start_1']
            job2 = started_by_call['start_2']
            # `check_command` while running did not collect job 1; `stop_command` collected job 2.
            assert [event.job_id for event in recorder.collected] == [job2.job_id]

            await _open_gate(gate1)
            assert await _wait_finished(job1) == 3

            # A subsequent `check_command` on the finished job emits `CommandCollectedEvent`.
            check_step = 0

            def check_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                nonlocal check_step
                check_step += 1
                if check_step == 1:
                    return ModelResponse(parts=[ToolCallPart('check_command', {'command_id': job1.job_id})])
                return ModelResponse(parts=[TextPart('checked')])

            check_agent = Agent(
                _streamed(check_respond),
                capabilities=[Shell(working_dir=tmp_path, denied_commands=[]), recorder],
            )
            await check_agent.run('check finished', conversation_id='conv-2')
            assert recorder.collected[-1].job_id == job1.job_id
        finally:
            _release_fifo(gate1)
            _release_fifo(gate2)

    async def test_sigkilled_job_liveness_check_reports_dead(self, tmp_path: Path) -> None:
        """A job killed with `SIGKILL` without publishing `status.json` reports `is_alive() is False`."""
        gate = tmp_path / 'gate'
        os.mkfifo(gate)
        cmd = f"trap '' TERM; cat {shlex.quote(str(gate))}"
        step = 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[ToolCallPart('shell', {'command': cmd, 'mode': 'background'}, tool_call_id='bg_kill')]
                )
            return ModelResponse(parts=[TextPart('started')])

        recorder = _RecordingEvents()
        agent = Agent(
            _streamed(respond),
            capabilities=[Shell(working_dir=tmp_path, denied_commands=[], tools=['shell']), recorder],
        )
        try:
            await agent.run('start stubborn job', conversation_id='conv-sigkill')

            assert len(recorder.backgrounded) == 1
            job = recorder.backgrounded[0].job
            assert job is not None
            assert await job.status() == (True, None)
            assert await job.is_alive() is True

            os.killpg(job.pid, signal.SIGKILL)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                # real-wait: waiting for the OS to terminate the SIGKILLed supervisor
                while await job.is_alive():
                    await anyio.sleep(0.02)
            assert await job.status() == (True, None)
        finally:
            _release_fifo(gate)

    async def test_windows_job_watcher_throttles_liveness_checks(self) -> None:
        """`ShellJobWatcher` throttles `'windows'` `Get-Process` liveness checks using its injected `clock`."""
        now = 100.0
        poll_tick = anyio.Event()
        sleep_ready = anyio.Event()

        async def stepped_sleep(delay: float) -> None:
            nonlocal poll_tick
            sleep_ready.set()
            await poll_tick.wait()
            poll_tick = anyio.Event()

        step = 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('shell', {'command': 'Start-Sleep 60', 'mode': 'background'}, tool_call_id='bg')
                    ]
                )
            return ModelResponse(parts=[TextPart('started')])

        backend = _WindowsWorkspaceBackend()
        watcher = ShellJobWatcher(
            conversation_id=lambda: 'conv-win',
            can_wake=lambda: True,
            wake=lambda: True,
            liveness_check_interval=LIVENESS_CHECK_INTERVAL,
            sleep=stepped_sleep,
            clock=lambda: now,
        )
        agent = Agent(
            _streamed(respond),
            capabilities=[
                Shell(denied_commands=[], tools=['shell']),
                ShellJobReports(watcher=watcher, conversation_id='conv-win'),
            ],
        )

        def _liveness_calls() -> int:
            return sum(1 for cmd in backend.commands if isinstance(cmd, str) and 'Get-Process -Id 42' in cmd)

        async def _step_poll() -> None:
            nonlocal sleep_ready
            await sleep_ready.wait()
            sleep_ready = anyio.Event()
            poll_tick.set()
            await sleep_ready.wait()

        async with watcher.opened():
            await agent.run('start windows job', workspace=backend, conversation_id='conv-win')
            await sleep_ready.wait()
            assert _liveness_calls() == 0

            # Polls before `LIVENESS_CHECK_INTERVAL` elapses read only `status.json` (no process spawns).
            for offset in (1.0, 10.0, LIVENESS_CHECK_INTERVAL - 0.1):
                now = 100.0 + offset
                await _step_poll()
            assert _liveness_calls() == 0

            # Once the interval elapses, one liveness check runs and resets the window.
            now = 100.0 + LIVENESS_CHECK_INTERVAL
            await _step_poll()
            assert _liveness_calls() == 1

            # Polls within the next window again skip `is_alive()`.
            now += LIVENESS_CHECK_INTERVAL - 0.5
            await _step_poll()
            assert _liveness_calls() == 1

            # Once the supervisor is gone and the next window elapses, the watch drops cleanly.
            backend.alive = False
            now += 0.5
            sleep_ready = anyio.Event()
            poll_tick.set()
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert _liveness_calls() == 2
            assert not watcher.waiting('conv-win')

    async def test_shell_job_reports_instructions_keep_tool_description_static(self, tmp_path: Path) -> None:
        """`ShellJobReports` states notification guidance via append-only instructions without mutating `shell`'s tool def."""
        descriptions: list[str] = []
        instructions: list[str] = []
        can_wake = True

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            shell_def = next(tool for tool in info.function_tools if tool.name == 'shell')
            assert shell_def.description is not None
            descriptions.append(shell_def.description)
            instructions.append(info.instructions or '')
            return ModelResponse(parts=[TextPart('ok')])

        watcher = ShellJobWatcher(
            conversation_id=lambda: 'conv-1',
            can_wake=lambda: can_wake,
            wake=lambda: True,
        )
        agent = Agent(
            _streamed(respond),
            capabilities=[
                Shell(working_dir=tmp_path, denied_commands=[], tools=['shell']),
                ShellJobReports(watcher=watcher, conversation_id='conv-1'),
            ],
        )
        async with watcher.opened():
            first = await agent.run('active', conversation_id='conv-1')
            can_wake = False
            await agent.run('inactive', message_history=first.all_messages(), conversation_id='conv-1')

        assert len(descriptions) == 2
        assert descriptions[0] == descriptions[1]
        assert 'No notification arrives when a background job finishes.' in descriptions[0]
        assert 'notified automatically when a background shell job finishes' in instructions[0]

        # Without `Shell` on the run, `ShellJobReports` adds no shell notification instruction.
        no_shell_instructions: list[str] = []

        def no_shell_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            no_shell_instructions.append(info.instructions or '')
            return ModelResponse(parts=[TextPart('ok')])

        can_wake = True
        async with watcher.opened():
            await Agent(
                _streamed(no_shell_respond),
                capabilities=[ShellJobReports(watcher=watcher, conversation_id='conv-1')],
            ).run('plain', conversation_id='conv-1')
        assert no_shell_instructions == ['']

    async def test_failed_stop_or_check_does_not_emit_collected_event(self, tmp_path: Path) -> None:
        """If `stop_command`'s kill or `check_command`'s read fails, `CommandCollectedEvent` is not emitted."""
        gate = tmp_path / 'gate'
        os.mkfifo(gate)
        cmd = f'cat {shlex.quote(str(gate))}; printf "ok\\n"'
        fail_run = False

        class _FlakyBackend(LocalWorkspaceBackend):
            async def run(
                self,
                command: WorkspaceCommand,
                *,
                env: Mapping[str, str] | None = None,
                timeout: float | None = None,
                shell: bool = False,
            ) -> CommandResult:
                if fail_run:
                    raise WorkspaceError('workspace command refused')
                return await super().run(command, env=env, timeout=timeout, shell=shell)

        workspace = Workspace(_FlakyBackend(tmp_path))

        class _WorkspaceCap(AbstractCapability[object]):
            def get_workspace(self, ctx: RunContext[object], *, ref: WorkspaceRef | None = None) -> Workspace:
                return workspace

        shell = Shell(denied_commands=[])
        recorder = _RecordingEvents()
        started_id = ''

        def start_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('start_command', {'command': cmd}, tool_call_id='s1')])
            return ModelResponse(parts=[TextPart('started')])

        try:
            await Agent(_streamed(start_respond), capabilities=[_WorkspaceCap(), shell, recorder]).run(
                'start', conversation_id='c-fail'
            )
            assert len(recorder.backgrounded) == 1
            started_job = recorder.backgrounded[0].job
            assert started_job is not None
            started_id = started_job.job_id

            # Make `job.kill()` fail during `stop_command`: must NOT emit `CommandCollectedEvent`.
            fail_run = True
            stop_step = 0

            def stop_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                nonlocal stop_step
                stop_step += 1
                if stop_step == 1:
                    return ModelResponse(parts=[ToolCallPart('stop_command', {'command_id': started_id})])
                return ModelResponse(parts=[TextPart('stop failed')])

            await Agent(_streamed(stop_respond), capabilities=[_WorkspaceCap(), shell, recorder]).run(
                'stop', conversation_id='c-fail'
            )
            assert recorder.collected == []

            # Let the job finish, then fail the log read during `check_command`: must NOT emit `CommandCollectedEvent`.
            fail_run = False
            await _open_gate(gate)
            assert await _wait_finished(started_job) == 0

            fail_run = True
            check_step = 0

            def check_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                nonlocal check_step
                check_step += 1
                if check_step == 1:
                    return ModelResponse(parts=[ToolCallPart('check_command', {'command_id': started_id})])
                return ModelResponse(parts=[TextPart('check failed')])

            await Agent(_streamed(check_respond), capabilities=[_WorkspaceCap(), shell, recorder]).run(
                'check', conversation_id='c-fail'
            )
            assert recorder.collected == []
        finally:
            fail_run = False
            _release_fifo(gate)

    async def test_custom_background_shell_job_protocol_conformance(self) -> None:
        """Not a VCR test: pins `BackgroundShellJob` as a plain protocol with no private constructor kwargs."""

        @dataclass(frozen=True)
        class _CustomJob:
            job_id: str = 'job1'
            command: str = 'echo hi'
            pid: int = 42
            tool_name: ShellLaunchTool = 'start_command'
            tool_call_id: str | None = 'call_1'
            conversation_id: str | None = 'conv_1'
            output_path: str = '/tmp/out'
            status_path: str = '/tmp/status.json'

            async def status(self) -> tuple[bool, int | None]:
                return False, 0

            async def is_alive(self) -> bool:
                return False

        job: BackgroundShellJob = _CustomJob()
        assert await job.status() == (False, 0)
        assert await job.is_alive() is False


class TestShellJobWatcherAndReports:
    """`ShellJobWatcher` and `ShellJobReports` edge cases, pause semantics, and structured settlement."""

    async def test_deferred_tool_requests_pause_skips_when_idle_drain_and_delivers_on_resume(self) -> None:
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
            _streamed(respond),
            output_type=[str, DeferredToolRequests],
        )

        @agent.tool_plain(requires_approval=True)
        def gated_tool() -> str:
            return 'approved-ok'

        async with watcher.opened():
            paused = await agent.run(
                'run gated tool',
                conversation_id=cid,
                capabilities=[ShellJobReports(watcher=watcher, conversation_id=cid)],
            )
            assert isinstance(paused.output, DeferredToolRequests)
            assert watcher.waiting(cid)
            assert _job_notices(paused.all_messages()) == []

            resumed = await agent.run(
                message_history=paused.all_messages(),
                deferred_tool_results=paused.output.build_results(approve_all=True),
                conversation_id=cid,
                capabilities=[ShellJobReports(watcher=watcher, conversation_id=cid)],
            )
            assert resumed.output == 'Done after approval.'
            assert not watcher.waiting(cid)
            notices = _job_notices(resumed.all_messages())
            assert len(notices) == 1
            assert notices[0].job_id == 'a' * 32
            assert 'check_command' in notices[0].content

    async def test_pending_model_response_pause_skips_when_idle_drain_and_delivers_on_resume(self) -> None:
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
                capabilities=[ShellJobReports(watcher=watcher, conversation_id=cid)],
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
                capabilities=[ShellJobReports(watcher=watcher, conversation_id=cid)],
            )
            assert resumed.output == 'Saw job notice.'
            assert not watcher.waiting(cid)
            notices = _job_notices(resumed.all_messages())
            assert len(notices) == 1
            assert notices[0].job_id == 'b' * 32
            assert 'check_command' in notices[0].content

    async def test_watcher_edge_cases_and_liveness_errors(self) -> None:
        """Not a VCR test: pins `ShellJobWatcher` error handling, liveness re-reads, filtering, and queue edge cases."""
        active_conv = 'conv-a'
        can_wake = True
        wakes = 0
        sleep_calls = 0
        now = 0.0

        def wake() -> bool:
            nonlocal wakes
            wakes += 1
            return True

        async def fast_sleep(delay: float) -> None:
            nonlocal sleep_calls, now
            sleep_calls += 1
            now += delay
            await anyio.lowlevel.checkpoint()

        watcher = ShellJobWatcher(
            conversation_id=lambda: active_conv,
            can_wake=lambda: can_wake,
            wake=wake,
            liveness_check_interval=0.05,
            sleep=fast_sleep,
            clock=lambda: now,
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

            # Workspace error in `is_alive()` stops cleanly without waking.
            async def status_running() -> tuple[bool, int | None]:
                return True, None

            async def fail_alive() -> bool:
                raise WorkspaceError('liveness failed')

            watcher.on_job_started(
                _fake_job(job_id='7' * 32, conversation_id='conv-a', status=status_running, is_alive=fail_alive)
            )

            # Supervisor exited and published status right before `is_alive()` returned `False`: re-read recovers exit_code.
            reread_calls = 0

            async def status_reread() -> tuple[bool, int | None]:
                nonlocal reread_calls
                reread_calls += 1
                return (True, None) if reread_calls <= 2 else (False, 5)

            async def not_alive() -> bool:
                return False

            watcher.on_job_started(
                _fake_job(job_id='8' * 32, conversation_id='conv-a', status=status_reread, is_alive=not_alive)
            )
            while not watcher.waiting('conv-a'):
                await anyio.lowlevel.checkpoint()
            watcher.on_job_collected('8' * 32, conversation_id='conv-a')
            assert not watcher.waiting('conv-a')

            # `(False, None)` from `status()` drops the watch without queuing.
            async def status_vanished() -> tuple[bool, int | None]:
                return False, None

            watcher.on_job_started(_fake_job(job_id='0' * 32, conversation_id='conv-a', status=status_vanished))

            # Job settled concurrently before recording completion does not queue.
            async def status_that_settles() -> tuple[bool, int | None]:
                watcher.on_job_collected('d' * 32, conversation_id='conv-a')
                return False, 0

            settle_calls = 0

            async def counting_status_that_settles() -> tuple[bool, int | None]:
                nonlocal settle_calls
                settle_calls += 1
                watcher.on_job_collected('d' * 32, conversation_id='conv-a')
                return False, 0

            watcher.on_job_started(
                _fake_job(job_id='d' * 32, conversation_id='conv-a', status=counting_status_that_settles)
            )
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert not watcher.waiting('conv-a')
            assert settle_calls >= 1
            watcher.clear()

    async def test_watcher_polling_and_closed_queue_edges(self) -> None:
        """Not a VCR test: pins polling backoff, duplicate starts, closed-queue drain, and `on_job_collected` filtering."""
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

        async def status_done() -> tuple[bool, int | None]:
            return False, 0

        watcher = ShellJobWatcher(
            conversation_id=lambda: 'conv-a',
            can_wake=lambda: True,
            wake=wake,
            sleep=fast_sleep,
        )
        async with watcher.opened():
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
            watcher.on_job_started(job)
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert sleep_calls >= 1

            # Enqueue into an active run whose queue is already closed re-pends and wakes.
            def deliver_closed(completion: object, priority: Literal['asap', 'when_idle']) -> str | None:
                return None

            wakes_before = wakes
            with watcher.receiving(
                conversation_id='conv-a',
                deliver=deliver_closed,
                dequeue=lambda eid: False,
            ):
                gate.set()
                while not watcher.waiting('conv-a'):
                    await anyio.lowlevel.checkpoint()
                watcher.drain_when_idle('conv-a')
            assert wakes == wakes_before + 1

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

    async def test_wake_if_waiting_closed_queue_and_empty_event_handle(self) -> None:
        """Not a VCR test: pins `wake_if_waiting()`, closed-queue handling, and `CommandBackgroundedEvent(job=None)`."""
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
            reports = ShellJobReports(watcher=watcher, conversation_id='conv-a')
            bare_ctx: RunContext[object] = RunContext(deps=None, model=TestModel(), usage=RunUsage())

            # Deserialized/replayed event with `job=None` is safely ignored.
            await reports.job_backgrounded(
                bare_ctx,
                CommandBackgroundedEvent(
                    job_id='x' * 32,
                    command='echo hi',
                    pid=1,
                    launch_tool='shell',
                    output_path='/o',
                    status_path='/s',
                    job=None,
                ),
            )
            assert not watcher.waiting('conv-a')

            # `ShellJobReports.wrap_run` treats a closed/unavailable queue (`UserError`) as undelivered.
            watcher.on_job_started(_fake_job(job_id='9' * 32, conversation_id='conv-a', status=status_done))
            while not watcher.waiting('conv-a'):
                await anyio.lowlevel.checkpoint()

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

    async def test_in_flight_edge_cases_and_structured_settlement(self) -> None:
        """Not a VCR test: pins in-flight drop/re-pend, `opened()` unwrapping, and `settle_finished_shell_jobs()`."""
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
        with pytest.raises(RuntimeError, match='plain body error'):
            async with watcher.opened():
                raise RuntimeError('plain body error')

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

            # Failure or cancellation during `receiving` re-pends without waking.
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
            watcher.on_job_collected('6' * 32, conversation_id='conv-a')
            watcher.on_job_started(_fake_job(job_id='6' * 32, conversation_id='conv-a', status=status_done))
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert not watcher.waiting('conv-a')

            # `settle_finished_shell_jobs`: ignores self-call, `start_command` jobs, running jobs, and status errors;
            # settles only a job the call referenced (by status path, or by its PID+exit JSON in the result).
            running_flag = True
            raise_status = False

            async def poll_status() -> tuple[bool, int | None]:
                if raise_status:
                    raise WorkspaceError('gone')
                return (True, None) if running_flag else (False, 0)

            job_id = 'a' * 32
            job_a = _fake_job(
                job_id=job_id,
                conversation_id='conv-a',
                tool_name='shell',
                tool_call_id='launch_call',
                status=poll_status,
            )
            watcher.on_job_started(job_a)
            watcher.on_job_started(
                _fake_job(
                    job_id='b' * 32,
                    conversation_id='conv-a',
                    tool_name='start_command',
                    tool_call_id='start_call',
                    status=status_done,
                )
            )
            await anyio.lowlevel.checkpoint()
            # Self-call never settles its own job; running job and errored status do not settle.
            await watcher.settle_finished_shell_jobs(
                conversation_id='conv-a', exclude_call_id='launch_call', referenced=lambda job: job is job_a
            )
            await watcher.settle_finished_shell_jobs(
                conversation_id='conv-a', exclude_call_id='other_call', referenced=lambda job: job is job_a
            )
            raise_status = True
            await watcher.settle_finished_shell_jobs(
                conversation_id='conv-a', exclude_call_id='other_call', referenced=lambda job: job is job_a
            )
            raise_status = False

            # Once `status()` reports finished, a later tool call settles the `shell` job only if it referenced it.
            running_flag = False
            await watcher.settle_finished_shell_jobs(
                conversation_id='conv-a', exclude_call_id='other_call', referenced=lambda job: False
            )
            assert watcher.waiting('conv-a')
            await watcher.settle_finished_shell_jobs(
                conversation_id='conv-a',
                exclude_call_id='other_call',
                referenced=lambda job: (
                    getattr(job, 'status_path', None) in (job_a.status_path,) and job.job_id == job_id
                ),
            )
            for _ in range(3):
                await anyio.lowlevel.checkpoint()
            # `start_command` job (`b...`) was NOT settled by `settle_finished_shell_jobs`.
            assert watcher.waiting('conv-a')
            watcher.on_job_collected('b' * 32, conversation_id='conv-a')
            assert not watcher.waiting('conv-a')

            # Pending and in-flight `shell` jobs settle too.
            watcher.on_job_started(
                _fake_job(
                    job_id='d' * 32,
                    conversation_id='conv-a',
                    tool_name='shell',
                    tool_call_id='done_launch',
                    status=status_done,
                )
            )
            while not watcher.waiting('conv-a'):
                await anyio.lowlevel.checkpoint()
            in_flight_dequeued: list[str] = []
            job_d = _fake_job(
                job_id='d' * 32,
                conversation_id='conv-a',
                tool_name='shell',
                tool_call_id='done_launch',
                status=status_done,
            )
            with watcher.receiving(
                conversation_id='conv-a',
                deliver=lambda completion, priority: 'eq-in-flight',
                dequeue=lambda eid: in_flight_dequeued.append(eid) is None,
            ):
                await watcher.settle_finished_shell_jobs(
                    conversation_id='conv-a',
                    exclude_call_id='later_call',
                    referenced=lambda job: job.job_id == job_d.job_id,
                )
            assert in_flight_dequeued == ['eq-in-flight']
            assert not watcher.waiting('conv-a')

            # No-op for conversation with no `shell` jobs.
            await watcher.settle_finished_shell_jobs(
                conversation_id='conv-other', exclude_call_id='noop', referenced=lambda job: True
            )
            watcher.clear()
