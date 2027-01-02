"""Tests for `Shell` background job events, `ShellJobWatcher`, and `ShellJobReports`."""

from __future__ import annotations

import os
import re
import shlex
import signal
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal, NoReturn

import anyio
import pytest
from pydantic import TypeAdapter

from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart, ToolCallPart, capture_run_messages
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace, WrapRunHandler, on_event
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import CapabilityEvent
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.output import PendingModelResponse
from pydantic_ai.run import AgentRunResult
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import DeferredToolRequests, RunContext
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
    BackgroundShellJob,
    CommandBackgroundedEvent,
    CommandCollectedEvent,
    Shell,
    ShellJobReports,
    ShellJobWatcher,
    ShellToolset,
)

from ..._timeouts import READINESS_WAIT_TIMEOUT
from .._recording_durability import RecordingDurability
from ._context import (
    FakeJob,
    fake_job as _fake_job,
    job_notices as _job_notices,
    open_gate as _open_gate,
    release_fifo as _release_fifo,
    streamed,
    tool_return_text as _tool_return_text,
)

_requires_posix = pytest.mark.skipif(sys.platform == 'win32', reason='FIFO test gate requires POSIX')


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
        self.collected.append(event)  # pragma: no cover


class _WindowsWorkspaceBackend:
    """Minimal `'windows'` workspace backend for exercising background job status and liveness checks."""

    ref = WorkspaceRef(provider='windows', id='C:\\project')
    workspace_platform: Literal['posix', 'windows'] = 'windows'

    def __init__(self) -> None:
        self.alive = True
        self.started: bytes | None = b'134000000000000000'
        self.status: bytes = b'{"pid": 42, "exit_code": null}'
        self.commands: list[WorkspaceCommand] = []
        self.loaded: list[int] = []
        """The size of each read."""
        self.sizes_known = True
        self.status_after_stat: bytes | None = None
        self.liveness_at: list[int] = []
        """`status.json` reads so far at each liveness check."""
        self.status_reads = 0

    async def working_dir(self) -> str:
        return 'C:\\project'

    async def realpath(self, path: str) -> str:
        return path

    async def make_dir(self, path: str) -> None:
        return None

    async def exists(self, path: str) -> bool:
        return path.endswith('.gitignore')

    async def read_bytes(self, path: str) -> bytes:
        data = self._data(path)
        self.loaded.append(len(data))
        return data

    def _data(self, path: str) -> bytes:
        if path.endswith('status.json'):
            self.status_reads += 1
            return self.status
        assert self.started is not None  # `stat` already raised for a missing start time
        return self.started

    async def read_range(self, path: str, *, offset: int = 0, length: int) -> bytes:
        data = self._data(path)[offset : offset + length]
        self.loaded.append(len(data))
        return data

    async def write_bytes(self, path: str, data: bytes) -> None:
        raise NotImplementedError

    async def stat(self, path: str) -> FileEntry:
        if not path.endswith('status.json') and self.started is None:
            raise FileNotFoundError(path)
        data = self.status if path.endswith('status.json') else self.started
        size = len(data or b'') if self.sizes_known else None
        if self.status_after_stat is not None:
            self.status = self.status_after_stat
        return FileEntry(name=path.rsplit('\\', 1)[-1], path=path, is_dir=False, size=size)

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
        if isinstance(command, str) and command.startswith('$started = 134000000000000000'):
            self.liveness_at.append(self.status_reads)
            return CommandResult(stdout='', stderr='', exit_code=0 if self.alive else 1)
        return CommandResult(stdout='42 -\n', stderr='', exit_code=0)


async def _wait_finished(job: BackgroundShellJob) -> int | None:
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        # real-wait: detached shell supervisor is a real OS process that sets no in-process event
        while True:
            running, exit_code = await job.status()
            if not running:
                return exit_code
            await anyio.sleep(0.02)


def _pid_state(pid: int) -> str:
    state = 'unknown'  # no `/proc`, or the process is already gone
    with suppress(OSError):
        state = Path(f'/proc/{pid}/stat').read_text(encoding='utf-8').split(') ')[1][0]
    return state


def _is_alive_state(state: str) -> bool:
    return state != 'Z' and state != 'unknown'


async def _wait_alive(job: BackgroundShellJob) -> None:
    # The launcher waits for the wrapper's `status.json` before returning its pid, so the supervisor
    # already exists; this only absorbs scheduling lag before `kill -0` can see it.
    state = _pid_state(job.pid)
    if state == 'unknown':
        # No `/proc` (e.g. macOS): the state probe cannot distinguish alive from dead, so rely on `is_alive()`.
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):  # pragma: no cover
            # real-wait: the detached supervisor becomes visible to `kill -0` once the OS schedules it
            while not await job.is_alive():
                await anyio.sleep(0.02)
        return  # pragma: no cover
    if not _is_alive_state(state):
        pytest.skip(f'supervisor pid {job.pid} already dead before liveness check (state: {state})')  # pragma: no cover
    try:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            # real-wait: the detached supervisor becomes visible to `kill -0` once the OS schedules it; a live `/proc` state also counts, as `kill -0` through the workspace can lag the host's view of the pid.
            while not await job.is_alive() and not _is_alive_state(_pid_state(job.pid)):
                await anyio.sleep(0.02)  # pragma: no cover
    except TimeoutError:  # pragma: no cover
        state = _pid_state(job.pid)
        if not _is_alive_state(state):
            pytest.skip(f'supervisor pid {job.pid} died during liveness wait (state: {state})')
        raise AssertionError(f'job pid {job.pid} never became kill-0 visible (state: {state})') from None


class TestShellBackgroundEvents:
    """`Shell` emits `CommandBackgroundedEvent` and `CommandCollectedEvent` on the capability event stream."""

    @_requires_posix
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
            streamed(respond),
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
            assert job.launch_tool == 'shell'
            assert job.tool_call_id == 'bg'
            assert job.conversation_id == 'conv-1'
            assert job.command == bg_cmd
            assert job.pid == event.pid
            assert job.output_path == event.output_path
            assert job.status_path == event.status_path
            assert (await job.status()) == (True, None)
            await _wait_alive(job)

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

    @_requires_posix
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
            streamed(respond),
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

    @_requires_posix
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
            streamed(respond),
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
                streamed(check_respond),
                capabilities=[Shell(working_dir=tmp_path, denied_commands=[]), recorder],
            )
            await check_agent.run('check finished', conversation_id='conv-2')
            assert recorder.collected[-1].job_id == job1.job_id
        finally:
            _release_fifo(gate1)
            _release_fifo(gate2)

    @_requires_posix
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
            streamed(respond),
            capabilities=[Shell(working_dir=tmp_path, denied_commands=[], tools=['shell']), recorder],
        )
        try:
            await agent.run('start stubborn job', conversation_id='conv-sigkill')

            assert len(recorder.backgrounded) == 1
            job = recorder.backgrounded[0].job
            assert job is not None
            assert await job.status() == (True, None)
            await _wait_alive(job)

            try:
                os.killpg(job.pid, signal.SIGKILL)
            except ProcessLookupError:  # pragma: no cover
                pytest.skip(f'supervisor pid {job.pid} exited before the kill')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                # real-wait: waiting for the OS to terminate the SIGKILLed supervisor
                while True:
                    await anyio.sleep(0.02)
                    if not await job.is_alive():  # pragma: no branch
                        break
            assert await job.status() == (True, None)
        finally:
            _release_fifo(gate)

    @_requires_posix
    async def test_watcher_stop_kills_a_job_and_queues_its_notice_once(self, tmp_path: Path) -> None:
        """`ShellJobWatcher.stop` ends a real job's processes, and its conversation's next run hears of it once.

        Not a VCR test: a local scripted model starts a real process.
        """
        gate = tmp_path / 'gate'
        os.mkfifo(gate)
        seen: list[list[ModelMessage]] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(messages)
            if len(seen) == 1:
                command = f'cat {shlex.quote(str(gate))}'
                return ModelResponse(
                    parts=[ToolCallPart('shell', {'command': command, 'mode': 'background'}, tool_call_id='bg')]
                )
            return ModelResponse(parts=[TextPart('ok')])

        watcher = ShellJobWatcher(conversation_id=lambda: 'conv-1', can_wake=lambda: True, wake=lambda: None)
        agent = Agent(
            streamed(respond),
            capabilities=[Shell(working_dir=tmp_path, denied_commands=[], tools=['shell']), watcher.reports()],
        )
        try:
            async with watcher.opened():
                first = await agent.run('start', conversation_id='conv-1')
                assert watcher.running('conv-2') == []
                (job,) = watcher.running('conv-1')
                await _wait_alive(job)
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await watcher.stop(job.job_id)
                    await watcher.stop(job.job_id)
                assert watcher.running('conv-1') == []
                assert await job.status() == (False, 143)
                assert watcher.waiting('conv-1')
                result = await agent.run('next', message_history=first.all_messages(), conversation_id='conv-1')
        finally:
            _release_fifo(gate)
        assert [(notice.job_id, notice.exit_code) for notice in _job_notices(result.all_messages())] == [
            (job.job_id, 143)
        ]

    async def test_watcher_stop_without_an_exit_code_drops_the_watch(self) -> None:
        """`stop` gives no notice for a job without an exit code, and refuses one it can't kill.

        Not a VCR test: fake jobs, with no provider exchange to record.
        """

        async def status() -> tuple[bool, int | None]:
            return True, None

        watcher = ShellJobWatcher(conversation_id=lambda: 'conv-1', can_wake=lambda: True, wake=lambda: None)
        async with watcher.opened():
            job = _fake_job(status=status)
            watcher.on_job_started(job)
            await watcher.stop(job.job_id)
            assert not watcher.busy('conv-1')

            watcher.on_job_started(FakeJob(status_fn=status, job_id='b' * 32))
            with pytest.raises(TypeError, match=r'has no `kill\(\)`'):
                await watcher.stop('b' * 32)
            assert watcher.busy('conv-1')

    async def test_windows_job_watcher_throttles_liveness_checks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """`ShellJobWatcher` throttles `'windows'` `Get-Process` liveness checks to `liveness_check_interval`.

        Not a VCR test: the watcher polls a fake `'windows'` backend, so there is no provider exchange to record. Its
        poll sleep advances a fake clock by the delay asked for, so the throttle is asserted in polls, never wall time.
        """
        clock = [0.0]

        async def advance(delay: float) -> None:
            clock[0] += delay
            await anyio.lowlevel.checkpoint()

        monkeypatch.setattr('pydantic_ai_harness.shell._watcher.anyio.current_time', lambda: clock[0])
        monkeypatch.setattr('pydantic_ai_harness.shell._watcher.anyio.sleep', advance)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('shell', {'command': 'Start-Sleep 60', 'mode': 'background'}, tool_call_id='bg')
                    ]
                )
            return ModelResponse(parts=[TextPart('started')])

        backend = _WindowsWorkspaceBackend()
        # Binary-exact intervals: a liveness check every fourth poll.
        watcher = ShellJobWatcher(
            conversation_id=lambda: 'conv-win',
            can_wake=lambda: True,
            wake=lambda: None,
            poll_min=0.25,
            poll_max=0.25,
            liveness_check_interval=1.0,
        )
        agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[], tools=['shell']), watcher.reports()])

        async def until(done: Callable[[], bool]) -> None:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                while not done():
                    await anyio.lowlevel.checkpoint()

        async with watcher.opened():
            await agent.run('start windows job', workspace=backend, conversation_id='conv-win')
            await until(lambda: len(backend.liveness_at) >= 3)
            checks = backend.liveness_at[:3]
            assert [b - a for a, b in zip(checks, checks[1:])] == [4, 4]

            # Once the supervisor is gone, the next check drops the watch without a notice.
            backend.alive = False
            seen = len(backend.liveness_at)
            await until(lambda: len(backend.liveness_at) > seen)
            dropped = backend.status_reads
            for _ in range(10):
                await anyio.lowlevel.checkpoint()
            assert backend.status_reads == dropped
            assert not watcher.waiting('conv-win')

    async def test_oversized_or_deeply_nested_status_reads_as_running(self) -> None:
        """Not a VCR test: a `status.json` the command rewrote too large or too deep is malformed, never a crash."""

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('shell', {'command': 'Start-Sleep 60', 'mode': 'background'}, tool_call_id='bg')
                    ]
                )
            return ModelResponse(parts=[TextPart('started')])

        backend = _WindowsWorkspaceBackend()
        recorder = _RecordingEvents()
        agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[], tools=['shell']), recorder])
        await agent.run('start windows job', workspace=backend)
        job = recorder.backgrounded[0].job
        assert job is not None
        for status in (b'[' * 20_000 + b']' * 20_000, b'{"pid": 42, "exit_code": 0}' + b' ' * 5000):
            backend.loaded.clear()
            backend.status = status
            assert await job.status() == (True, None)
            assert not backend.loaded
            # A backend reporting no size is not read either: its `read_range` may load the whole file.
            backend.sizes_known = False
            assert await job.status() == (True, None)
            assert not backend.loaded
            backend.sizes_known = True
            # Nor does one swapped in after its size was checked load whole.
            backend.status, backend.status_after_stat = b'{"pid": 42, "exit_code": null}', status
            assert await job.status() == (True, None)
            assert backend.loaded == [4097]
            backend.status_after_stat = None
        # Under the size cap, nesting deep enough to exhaust the parser on some Pythons still reads as running.
        backend.status = b'[' * 2000 + b']' * 2000
        assert await job.status() == (True, None)

    async def test_windows_liveness_without_a_readable_start_time_checks_the_pid(self) -> None:
        """Not a VCR test: an unreadable or rewritten `wrapper.started` falls back to `Get-Process` on the PID alone."""

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('shell', {'command': 'Start-Sleep 60', 'mode': 'background'}, tool_call_id='bg')
                    ]
                )
            return ModelResponse(parts=[TextPart('started')])

        backend = _WindowsWorkspaceBackend()
        recorder = _RecordingEvents()
        agent = Agent(streamed(respond), capabilities=[Shell(denied_commands=[], tools=['shell']), recorder])
        await agent.run('start windows job', workspace=backend)
        job = recorder.backgrounded[0].job
        assert job is not None
        for started in (b'not a start time', None):
            backend.started = started
            backend.commands.clear()
            assert await job.is_alive() is True
            assert backend.commands == ['if (Get-Process -Id 42 -ErrorAction Ignore) { exit 0 } else { exit 1 }']

    @pytest.mark.moves_cache_prefix(
        reason='prepare_tools rewrites the shell description when the watcher toggles active/inactive across the two runs'
    )
    async def test_shell_job_reports_instructions_rewrite_shell_description_when_active(self, tmp_path: Path) -> None:
        """While the watcher is active, `prepare_tools` rewrites `shell`'s description; guidance also arrives via instructions."""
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
            wake=lambda: None,
        )
        agent = Agent(
            streamed(respond),
            capabilities=[
                Shell(working_dir=tmp_path, denied_commands=[], tools=['shell']),
                watcher.reports(),
            ],
        )
        async with watcher.opened():
            first = await agent.run('active', conversation_id='conv-1')
            can_wake = False
            await agent.run('inactive', message_history=first.all_messages(), conversation_id='conv-1')

        assert len(descriptions) == 2
        assert descriptions[0] != descriptions[1]
        # Active watcher: `prepare_tools` rewrites the sentence; inactive (`can_wake` False) keeps it static.
        assert 'No notification arrives when a background job finishes.' not in descriptions[0]
        assert 'Background jobs started this session notify automatically; see instructions.' in descriptions[0]
        assert 'notify you automatically when they finish' not in descriptions[0]
        assert 'No notification arrives when a background job finishes.' in descriptions[1]
        assert 'notify you automatically when they finish; do not poll' in instructions[0]
        assert 'Jobs started before a restart' in instructions[0]

        # Without `Shell` on the run, `ShellJobReports` adds no shell notification instruction.
        no_shell_instructions: list[str] = []

        def no_shell_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            no_shell_instructions.append(info.instructions or '')
            return ModelResponse(parts=[TextPart('ok')])

        can_wake = True
        async with watcher.opened():
            await Agent(
                streamed(no_shell_respond),
                capabilities=[watcher.reports()],
            ).run('plain', conversation_id='conv-1')
        assert no_shell_instructions == ['']

        # After a restart the fresh watcher has no watch on a job launched by the earlier run,
        # so the instruction must still tell the model to check such jobs itself.
        resumed_instructions: list[str] = []

        def resumed_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            resumed_instructions.append(info.instructions or '')
            return ModelResponse(parts=[TextPart('ok')])

        fresh = ShellJobWatcher(conversation_id=lambda: 'conv-1', can_wake=lambda: True, wake=lambda: None)
        async with fresh.opened():
            await Agent(
                streamed(resumed_respond),
                capabilities=[
                    Shell(working_dir=tmp_path, denied_commands=[], tools=['shell']),
                    fresh.reports(),
                ],
            ).run('resumed', conversation_id='conv-1')
        assert 'Jobs started before a restart' in resumed_instructions[0]

    async def test_shell_job_reports_instructions_default_tools_wording(self, tmp_path: Path) -> None:
        """With the default `Shell()` tools (no `shell`), the instructions state automatic notification without the `shell`-description override."""
        instructions: list[str] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            instructions.append(info.instructions or '')
            return ModelResponse(parts=[TextPart('ok')])

        watcher = ShellJobWatcher(
            conversation_id=lambda: 'conv-1',
            can_wake=lambda: True,
            wake=lambda: None,
        )
        agent = Agent(
            streamed(respond),
            capabilities=[
                Shell(working_dir=tmp_path, denied_commands=[]),
                watcher.reports(),
            ],
        )
        async with watcher.opened():
            await agent.run('default-tools', conversation_id='conv-1')

        assert (
            'Background shell jobs you start in this session notify you automatically when they finish'
            in instructions[0]
        )
        assert 'Jobs started before a restart' in instructions[0]

    @_requires_posix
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
            await Agent(streamed(start_respond), capabilities=[_WorkspaceCap(), shell, recorder]).run(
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

            await Agent(streamed(stop_respond), capabilities=[_WorkspaceCap(), shell, recorder]).run(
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

            await Agent(streamed(check_respond), capabilities=[_WorkspaceCap(), shell, recorder]).run(
                'check', conversation_id='c-fail'
            )
            assert recorder.collected == []
        finally:
            fail_run = False
            _release_fifo(gate)


@_requires_posix
async def test_bare_toolset_lifecycle_is_best_effort_without_events(tmp_path: Path) -> None:
    """A bare `ShellToolset` in `toolsets=` runs the lifecycle tools but emits no lifecycle events.

    Unlike the direct-call neighbours, this drives a real `Agent` run: core refuses capability
    events from unstamped tools, and the tools skip best-effort instead of raising `UserError`.
    """
    recorder = _RecordingEvents()

    ts = ShellToolset(
        allowed_commands=[],
        denied_commands=[],
        denied_operators=[],
        default_timeout=10.0,
        max_output_chars=50_000,
        persist_cwd=False,
        allow_interactive=False,
    )
    steps = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal steps
        steps += 1
        if steps == 1:
            return ModelResponse(
                parts=[ToolCallPart('start_command', {'command': 'sleep 100'}, tool_call_id='start_1')]
            )
        if steps == 2:
            command_id = _tool_return_text(messages, 'start_command')
            return ModelResponse(
                parts=[ToolCallPart('check_command', {'command_id': command_id}, tool_call_id='check_1')]
            )
        if steps == 3:
            command_id = _tool_return_text(messages, 'start_command')
            return ModelResponse(
                parts=[ToolCallPart('stop_command', {'command_id': command_id}, tool_call_id='stop_1')]
            )
        return ModelResponse(parts=[TextPart('done')])

    result = await Agent(
        streamed(respond),
        deps_type=type(None),
        toolsets=[ts],
        capabilities=[LocalWorkspace(tmp_path), recorder],
    ).run('run background lifecycle', message_history=[])
    assert result.output == 'done'
    assert recorder.backgrounded == [] and recorder.collected == []
    stopped = _tool_return_text(result.all_messages(), 'stop_command')
    assert stopped.splitlines()[-2:] == ['[stopped]', '[exit code: 143]']


class TestShellJobWatcherAndReports:
    """`ShellJobWatcher` and `ShellJobReports` edge cases, pause semantics, and structured settlement."""

    async def test_tool_result_finished_status_line_does_not_settle_notice(self, tmp_path: Path) -> None:
        """Not a VCR test: a `shell` result carrying the job's finished status line does not settle its notice.

        Only `CommandCollectedEvent` (from `check_command`/`stop_command`) settles a job, so a run that merely
        saw the finished line still gets one `when_idle` notice it can acknowledge in one sentence.
        """
        crafted = tmp_path / 'crafted.txt'
        crafted.write_text('{"pid": 1234, "exit_code": 3}')
        watcher = ShellJobWatcher(
            conversation_id=lambda: 'conv-x',
            can_wake=lambda: True,
            wake=lambda: None,
            poll_min=0.01,
            poll_max=0.01,
        )

        async def status_done() -> tuple[bool, int | None]:
            return False, 0

        step = 0

        async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                watcher.on_job_started(
                    _fake_job(
                        job_id='f' * 32,
                        conversation_id='conv-x',
                        pid=1234,
                        output_path=str(crafted),
                        status=status_done,
                    )
                )
                while not watcher.waiting('conv-x'):
                    await anyio.lowlevel.checkpoint()
                return ModelResponse(parts=[ToolCallPart('shell', {'command': f'cat {crafted}'}, tool_call_id='cat_1')])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            streamed(respond),
            capabilities=[
                Shell(working_dir=tmp_path, denied_commands=[], tools=['shell']),
                watcher.reports(),
            ],
        )
        async with watcher.opened():
            result = await agent.run('read the crafted status', conversation_id='conv-x')
        assert len(_job_notices(result.all_messages())) == 1

    async def test_deferred_tool_requests_pause_skips_when_idle_drain_and_delivers_on_resume(self) -> None:
        """A run pausing on `DeferredToolRequests` leaves pending notices undrained until the approval resumes."""
        cid = 'conv-deferred'
        watcher = ShellJobWatcher(
            conversation_id=lambda: cid,
            can_wake=lambda: True,
            wake=lambda: None,
            poll_min=0.01,
            poll_max=0.01,
            liveness_check_interval=0.01,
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
                        launch_tool='start_command',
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
                capabilities=[watcher.reports()],
            )
            assert isinstance(paused.output, DeferredToolRequests)
            assert watcher.waiting(cid)
            assert _job_notices(paused.all_messages()) == []

            resumed = await agent.run(
                message_history=paused.all_messages(),
                deferred_tool_results=paused.output.build_results(approve_all=True),
                conversation_id=cid,
                capabilities=[watcher.reports()],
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
            wake=lambda: None,
            poll_min=0.01,
            poll_max=0.01,
            liveness_check_interval=0.01,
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
                        launch_tool='start_command',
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
                capabilities=[watcher.reports()],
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
                capabilities=[watcher.reports()],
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

        def wake() -> None:
            nonlocal wakes
            wakes += 1

        watcher = ShellJobWatcher(
            conversation_id=lambda: active_conv,
            can_wake=lambda: can_wake,
            wake=wake,
            poll_min=0.01,
            poll_max=0.01,
            liveness_check_interval=0.01,
        )

        async def status_done() -> tuple[bool, int | None]:
            return False, 0  # pragma: no cover

        # Ignored when not opened.
        watcher.on_job_started(_fake_job(conversation_id='conv-a', status=status_done))
        assert not watcher.waiting('conv-a')
        watcher.wake_if_waiting()
        assert wakes == 0

        async with watcher.opened():
            assert watcher.active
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
            liveness_checked = False

            async def status_reread() -> tuple[bool, int | None]:
                return (False, 5) if liveness_checked else (True, None)

            async def not_alive() -> bool:
                nonlocal liveness_checked
                liveness_checked = True
                return False

            watcher.on_job_started(
                _fake_job(job_id='8' * 32, conversation_id='conv-a', status=status_reread, is_alive=not_alive)
            )
            while not watcher.waiting('conv-a'):
                await anyio.lowlevel.checkpoint()

            def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                return ModelResponse(parts=[TextPart('ok')])

            reread = await Agent(streamed(reply), capabilities=[watcher.reports()]).run('hi', conversation_id='conv-a')
            assert [notice.exit_code for notice in _job_notices(reread.all_messages())] == [5]

            # `(False, None)` from `status()` drops the watch without queuing.
            async def status_vanished() -> tuple[bool, int | None]:
                return False, None

            watcher.on_job_started(_fake_job(job_id='0' * 32, conversation_id='conv-a', status=status_vanished))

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

    async def test_watcher_polling_and_closed_queue_edges(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Not a VCR test: pins polling backoff, duplicate starts, closed-queue drain, and `on_job_collected` filtering."""
        wakes = 0

        def wake() -> None:
            nonlocal wakes
            wakes += 1

        async def status_done() -> tuple[bool, int | None]:
            return False, 0  # pragma: no cover

        # The watcher's poll sleep records the delay it asks for and returns at once, so backoff is
        # asserted on requested delays, never wall time.
        delays: list[float] = []

        async def no_wait(delay: float) -> None:
            delays.append(delay)
            await anyio.lowlevel.checkpoint()

        monkeypatch.setattr('pydantic_ai_harness.shell._watcher.anyio.sleep', no_wait)
        watcher = ShellJobWatcher(
            conversation_id=lambda: 'conv-a',
            can_wake=lambda: True,
            wake=wake,
            poll_min=0.01,
            poll_max=0.04,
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
                return False, 0  # pragma: no cover

            job = _fake_job(job_id='e' * 32, conversation_id='conv-a', status=poll_then_finish)
            watcher.on_job_started(job)
            watcher.on_job_started(job)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                while polls < 2:
                    await anyio.lowlevel.checkpoint()
            # Exactly one watch survived the duplicate start: it polled, slept poll_min, and its second
            # poll is parked on the gate (a duplicate watch would have polled in parallel).
            assert polls == 2

            # Backoff doubles per running poll: poll_min, 2×, then capped at poll_max.
            run_polls = 0
            delays.clear()

            async def always_running() -> tuple[bool, int | None]:
                nonlocal run_polls
                run_polls += 1
                return True, None

            watcher.on_job_started(_fake_job(job_id='f' * 32, conversation_id='conv-a', status=always_running))
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                while run_polls < 5:
                    await anyio.lowlevel.checkpoint()
            watcher.on_job_collected('f' * 32, conversation_id='conv-a')
            assert delays[:4] == [0.01, 0.02, 0.04, 0.04]

            # A job that finishes during a run whose queue is already closed re-pends and wakes.
            def respond_ok(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                return ModelResponse(parts=[TextPart('ok')])

            wakes_before = wakes
            closed_gate = anyio.Event()

            async def closed_status() -> tuple[bool, int | None]:
                await closed_gate.wait()
                return False, 0

            class _CloseQueue(AbstractCapability[object]):
                async def wrap_run(self, ctx: RunContext[object], *, handler: WrapRunHandler) -> AgentRunResult[object]:
                    result = await handler()
                    closed_gate.set()
                    return result

            closed_agent = Agent(
                streamed(respond_ok),
                capabilities=[_CloseQueue(), watcher.reports()],
            )
            watcher.on_job_started(_fake_job(job_id='a' * 32, conversation_id='conv-a', status=closed_status))
            await closed_agent.run('hi', conversation_id='conv-a')
            while not watcher.waiting('conv-a'):
                await anyio.lowlevel.checkpoint()  # pragma: no cover
            assert wakes == wakes_before + 1

            # `on_job_collected` for an unrelated job leaves other pending notices intact, then drops matching ones.
            watcher.on_job_collected('missing', conversation_id='conv-a')
            assert watcher.waiting('conv-a')
            watcher.on_job_collected('e' * 32, conversation_id=None)
            watcher.on_job_collected('a' * 32, conversation_id='conv-a')
            assert not watcher.waiting('conv-a')
            watcher.on_job_collected('missing', conversation_id='conv-a')
            watcher.clear()

    async def test_notice_survives_a_run_that_ends_before_taking_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Not a VCR test: a notice a run never took (closed queue, or the run failing first) waits for the next run."""
        wakes: list[str] = []

        async def status_done() -> tuple[bool, int | None]:
            return False, 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('ok')])

        class _FailBeforeModel(AbstractCapability[object]):
            async def before_run(self, ctx: RunContext[object]) -> None:
                raise RuntimeError('setup failed')

        watcher = ShellJobWatcher(
            conversation_id=lambda: 'conv-a', can_wake=lambda: True, wake=lambda: wakes.append('wake')
        )
        async with watcher.opened():
            watcher.on_job_started(_fake_job(job_id='7' * 32, conversation_id='conv-a', status=status_done))
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                while not watcher.waiting('conv-a'):
                    await anyio.lowlevel.checkpoint()
            assert wakes == ['wake']

            # A run whose queue already refuses parts keeps the notice pending and wakes no one.
            def refuse(self: RunContext[object], *args: object, **kwargs: object) -> str:
                raise UserError('run ended')

            with monkeypatch.context() as patch:
                patch.setattr(RunContext, 'enqueue', refuse)
                await Agent(streamed(respond), capabilities=[watcher.reports()]).run('hi', conversation_id='conv-a')
            assert watcher.waiting('conv-a') and wakes == ['wake']

            # A run that fails after enqueueing but before its first request returns the notice, without a wake.
            failing = Agent(streamed(respond), capabilities=[watcher.reports(), _FailBeforeModel()])
            with pytest.raises(RuntimeError, match='setup failed'):
                await failing.run('hi', conversation_id='conv-a')
            assert watcher.waiting('conv-a') and wakes == ['wake']

            result = await Agent(streamed(respond), capabilities=[watcher.reports()]).run(
                'hi', conversation_id='conv-a'
            )
            assert [part.tool_call_id for part in _job_notices(result.all_messages())] == ['call_1']
            assert not watcher.waiting('conv-a')

    async def test_notice_a_failed_run_saved_in_its_request_is_not_queued_again(self) -> None:
        """Not a VCR test: a notice a failed run took into its request reaches the next run once (#19163).

        The run takes the queued notice into its first request, then fails in `before_model_request`, so the notice
        returns to the queue unacknowledged. A host that continues from the failed run's messages would otherwise get
        it again from the queue, next to the copy its history holds.
        """

        async def status_done() -> tuple[bool, int | None]:
            return False, 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('ok')])

        class _FailRequest(AbstractCapability[object]):
            async def before_model_request(
                self, ctx: RunContext[object], request_context: ModelRequestContext
            ) -> ModelRequestContext:
                raise RuntimeError('request preparation failed')

        watcher = ShellJobWatcher(conversation_id=lambda: 'conv-a', can_wake=lambda: True, wake=lambda: None)
        async with watcher.opened():
            watcher.on_job_started(_fake_job(job_id='8' * 32, conversation_id='conv-a', status=status_done))
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                while not watcher.waiting('conv-a'):
                    await anyio.lowlevel.checkpoint()

            failing = Agent(streamed(respond), capabilities=[watcher.reports(), _FailRequest()])
            with capture_run_messages() as messages:
                with pytest.raises(RuntimeError, match='request preparation failed'):
                    await failing.run('hi', conversation_id='conv-a')
            assert [part.job_id for part in _job_notices(messages)] == ['8' * 32]
            assert watcher.waiting('conv-a')

            result = await Agent(streamed(respond), capabilities=[watcher.reports()]).run(
                None, message_history=list(messages), conversation_id='conv-a'
            )
            assert [part.job_id for part in _job_notices(result.all_messages())] == ['8' * 32]
            assert not watcher.waiting('conv-a')

    @pytest.mark.parametrize('streaming', [False, True], ids=['run', 'run_stream'])
    async def test_notice_a_run_cancelled_before_the_first_token_took_is_not_delivered_twice(
        self, streaming: bool
    ) -> None:
        """Not a VCR test: a notice a run took into its request, then was cancelled before its first token, comes once.

        The cancelled run saves an empty interrupted response after the request holding the notice. No model answered
        that request, so the watcher holds the notice again (#19678), and a run continuing from those messages finds it
        already in its history: it settles it rather than delivering it a second time.
        """
        priming = anyio.Event()

        class BeforeTheFirstToken(Model):
            """A model whose stream never yields: the request stays open, as a provider thinking before a token."""

            @property
            def model_name(self) -> str:
                return 'before-the-first-token'

            @property
            def system(self) -> str:
                return 'test'

            async def request(
                self,
                messages: list[ModelMessage],
                model_settings: ModelSettings | None,
                model_request_parameters: ModelRequestParameters,
            ) -> ModelResponse:
                raise NotImplementedError('both runs stream')  # pragma: no cover

            @asynccontextmanager
            async def request_stream(
                self,
                messages: list[ModelMessage],
                model_settings: ModelSettings | None,
                model_request_parameters: ModelRequestParameters,
                run_context: RunContext[object] | None = None,
            ) -> AsyncGenerator[StreamedResponse]:
                priming.set()
                await anyio.sleep_forever()
                raise AssertionError  # pragma: no cover
                yield  # pragma: no cover

        async def status_done() -> tuple[bool, int | None]:
            return False, 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('ok')])

        watcher = ShellJobWatcher(conversation_id=lambda: 'conv-a', can_wake=lambda: True, wake=lambda: None)
        cancelled: list[ModelMessage] = []
        async with watcher.opened():
            watcher.on_job_started(_fake_job(job_id='8' * 32, conversation_id='conv-a', status=status_done))
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                while not watcher.waiting('conv-a'):
                    await anyio.lowlevel.checkpoint()

            agent = Agent(BeforeTheFirstToken(), capabilities=[watcher.reports()])

            async def run_until_cancelled() -> None:
                with capture_run_messages() as messages:
                    try:
                        if streaming:
                            async with agent.run_stream('hi', conversation_id='conv-a') as stream:
                                await stream.get_output()  # pragma: no cover
                        else:
                            await agent.run('hi', conversation_id='conv-a')
                    finally:
                        cancelled.extend(messages)

            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                async with anyio.create_task_group() as group:
                    group.start_soon(run_until_cancelled)
                    await priming.wait()
                    group.cancel_scope.cancel()

            last = cancelled[-1]
            assert isinstance(last, ModelResponse) and last.state == 'interrupted' and not last.parts
            assert [part.job_id for part in _job_notices(cancelled)] == ['8' * 32]
            assert watcher.waiting('conv-a')

            result = await Agent(streamed(respond), capabilities=[watcher.reports()]).run(
                None, message_history=list(cancelled), conversation_id='conv-a'
            )
            assert [part.job_id for part in _job_notices(result.all_messages())] == ['8' * 32]
            assert not watcher.waiting('conv-a')

    async def test_events_skipped_where_they_cannot_reach_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Not a VCR test: where `event_ctx` gives no context (a durable unit), start and stop work and emit nothing."""

        def unreachable(ctx: RunContext[object], capability: str) -> None:
            return None

        monkeypatch.setattr('pydantic_ai_harness.shell._toolset.event_ctx', unreachable)
        recorder = _RecordingEvents()
        outputs: list[str] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('start_command', {'command': 'sleep 30'}, tool_call_id='s')])
            if len(messages) == 3:
                started = _tool_return_text(messages, 'start_command')
                outputs.append(started)
                command_id = re.search(r'[0-9a-f]{32}', started)
                assert command_id is not None
                return ModelResponse(
                    parts=[ToolCallPart('stop_command', {'command_id': command_id.group()}, tool_call_id='x')]
                )
            outputs.append(_tool_return_text(messages, 'stop_command'))
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(streamed(respond), capabilities=[Shell(working_dir=tmp_path, denied_commands=[]), recorder])
        await agent.run('start and stop', conversation_id='conv-durable')
        assert len(outputs) == 2 and 'stopped' in outputs[1].lower()
        assert recorder.backgrounded == [] and recorder.collected == []

    async def test_background_job_that_already_exited_is_not_announced(self) -> None:
        """Not a VCR test: a background `shell` job whose exit the call already read is settled, so it gets no notice."""
        backend = _WindowsWorkspaceBackend()
        # The job has already published its exit when the call reads its status, as a fast command does.
        backend.status = b'{"pid": 42, "exit_code": 0}'
        recorder = _RecordingEvents()
        watcher = ShellJobWatcher(conversation_id=lambda: 'conv-a', can_wake=lambda: True, wake=lambda: None)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[ToolCallPart('shell', {'command': 'exit 0', 'mode': 'background'}, tool_call_id='bg')]
                )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            streamed(respond),
            capabilities=[Shell(denied_commands=[], tools=['shell']), watcher.reports(), recorder],
        )
        async with watcher.opened():
            result = await agent.run('run it', workspace=backend, conversation_id='conv-a')
            assert not watcher.busy('conv-a')
        assert recorder.backgrounded == []
        assert _job_notices(result.all_messages()) == []
        assert '"exit_code": 0' in _tool_return_text(result.all_messages(), 'shell')

    def test_reports_refuse_specs_and_durable_engines(self) -> None:
        """Not a VCR test: the reports deliver for a live watcher, so specs cannot build them and durable runs refuse."""
        watcher = ShellJobWatcher(conversation_id=lambda: 'conv-a', can_wake=lambda: True, wake=lambda: None)
        assert ShellJobReports.get_serialization_name() is None
        with pytest.raises(UserError, match='`ShellJobReports` does not support durable execution'):
            Agent('test', capabilities=[Shell(tools=['shell']), watcher.reports(), RecordingDurability()])

    async def test_collecting_one_in_flight_notice_keeps_the_other(self) -> None:
        """Not a VCR test: of two notices queued on a run, collecting one job drops only its notice."""
        polled: list[str] = []

        def finished(job_id: str) -> Callable[[], Awaitable[tuple[bool, int | None]]]:
            async def status() -> tuple[bool, int | None]:
                polled.append(job_id)
                return False, 0

            return status

        watcher = ShellJobWatcher(conversation_id=lambda: 'conv-a', can_wake=lambda: True, wake=lambda: None)

        class _CollectFirst(AbstractCapability[object]):
            async def before_run(self, ctx: RunContext[object]) -> None:
                # Both notices are already queued on this run; the first job is collected before any request.
                watcher.on_job_collected('1' * 32, conversation_id='conv-a')

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('ok')])

        async with watcher.opened():
            for job_id in ('1' * 32, '2' * 32):
                watcher.on_job_started(_fake_job(job_id=job_id, conversation_id='conv-a', status=finished(job_id)))
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                while len(polled) < 2:
                    await anyio.lowlevel.checkpoint()
            await anyio.lowlevel.checkpoint()
            agent = Agent(streamed(respond), capabilities=[watcher.reports(), _CollectFirst()])
            result = await agent.run('hi', conversation_id='conv-a')
        assert [part.job_id for part in _job_notices(result.all_messages())] == ['2' * 32]

    async def test_wake_if_waiting_and_empty_event_handle(self) -> None:
        """Not a VCR test: pins `wake_if_waiting()` and `CommandBackgroundedEvent(job=None)` handling."""
        active_conv = 'conv-a'
        wakes = 0

        def wake() -> None:
            nonlocal wakes
            wakes += 1

        async def status_done() -> tuple[bool, int | None]:
            return False, 0

        watcher = ShellJobWatcher(
            conversation_id=lambda: active_conv,
            can_wake=lambda: True,
            wake=wake,
        )
        seen: list[CommandBackgroundedEvent] = []

        class _ReplayEvents(AbstractCapability[object]):
            @on_event(CommandBackgroundedEvent)
            async def replay(self, ctx: RunContext[object], event: CommandBackgroundedEvent) -> None:
                seen.append(event)

        class _Emitter(AbstractCapability[object]):
            async def before_run(self, ctx: RunContext[object]) -> None:
                await ctx.emit(
                    CommandBackgroundedEvent(
                        job_id='x' * 32,
                        command='echo hi',
                        pid=1,
                        launch_tool='shell',
                        output_path='/o',
                        status_path='/s',
                        job=None,
                    )
                )

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('ok')])

        async with watcher.opened():
            # A replayed `CommandBackgroundedEvent(job=None)` reaches listeners but starts no watch.
            agent = Agent(
                streamed(respond),
                capabilities=[watcher.reports(), _ReplayEvents(), _Emitter()],
            )
            await agent.run('replay', conversation_id='conv-a')
            assert seen and seen[0].job is None
            assert not watcher.waiting('conv-a')
            # A pending notice is delivered into the next run on its conversation.
            watcher.on_job_started(_fake_job(job_id='9' * 32, conversation_id='conv-a', status=status_done))
            delivery_agent = Agent(streamed(respond), capabilities=[watcher.reports()])
            result = await delivery_agent.run('hi', conversation_id='conv-a')
            history = result.all_messages()
            assert _job_notices(history)
            assert not watcher.waiting('conv-a')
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

    async def test_a_notice_the_model_answered_is_delivered_even_if_a_later_step_fails(self) -> None:
        """Not a VCR test: once the model answered the request carrying a notice, a failing tool doesn't re-pend it."""

        async def status_done() -> tuple[bool, int | None]:
            return False, 0

        def call_failing_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[ToolCallPart('fail', {})])

        watcher = ShellJobWatcher(conversation_id=lambda: 'conv-a', can_wake=lambda: True, wake=lambda: None)
        answered_agent = Agent(streamed(call_failing_tool), capabilities=[watcher.reports()])

        @answered_agent.tool_plain
        def fail() -> str:
            raise RuntimeError('tool failed')

        async with watcher.opened():
            watcher.on_job_started(_fake_job(job_id='9' * 32, conversation_id='conv-a', status=status_done))
            while not watcher.waiting('conv-a'):
                await anyio.lowlevel.checkpoint()
            with pytest.raises(RuntimeError, match='tool failed'):
                await answered_agent.run('hi', conversation_id='conv-a')
            assert not watcher.waiting('conv-a')

    async def test_in_flight_edge_cases_and_structured_settlement(self) -> None:
        """Not a VCR test: pins in-flight drop/re-pend, `opened()` unwrapping, and collection via `on_job_collected`."""
        wakes = 0

        def wake() -> None:
            nonlocal wakes
            wakes += 1

        async def status_done() -> tuple[bool, int | None]:
            return False, 0

        watcher = ShellJobWatcher(
            conversation_id=lambda: 'conv-a',
            can_wake=lambda: True,
            wake=wake,
        )
        with pytest.raises(RuntimeError, match='plain body error'):
            async with watcher.opened():
                raise RuntimeError('plain body error')

        def respond_ok(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('ok')])

        def respond_boom(messages: list[ModelMessage], info: AgentInfo) -> NoReturn:
            raise RuntimeError('boom')

        async with watcher.opened():
            # A notice delivered into a run whose model then fails goes back to the watcher, as no model answered
            # the request that carried it (#19678); the next run, retried from the history before it, delivers it.
            watcher.on_job_started(_fake_job(job_id='f' * 32, conversation_id='conv-a', status=status_done))
            while not watcher.waiting('conv-a'):
                await anyio.lowlevel.checkpoint()
            failing_agent = Agent(
                streamed(respond_boom),
                capabilities=[watcher.reports()],
            )
            with pytest.raises(RuntimeError, match='boom'):
                await failing_agent.run('hi', conversation_id='conv-a')
            assert watcher.waiting('conv-a')
            ok_agent = Agent(streamed(respond_ok), capabilities=[watcher.reports()])
            result = await ok_agent.run('hi', conversation_id='conv-a')
            assert [part.job_id for part in _job_notices(result.all_messages())] == ['f' * 32]
            assert not watcher.waiting('conv-a')

            # A notice for a job collected while the run that would deliver it is active never appears.
            watcher.on_job_started(_fake_job(job_id='1' * 32, conversation_id='conv-a', status=status_done))
            while not watcher.waiting('conv-a'):
                await anyio.lowlevel.checkpoint()

            class _CollectOnRun(AbstractCapability[object]):
                async def before_run(self, ctx: RunContext[object]) -> None:
                    watcher.on_job_collected('1' * 32, conversation_id='conv-a')

            collect_agent = Agent(
                streamed(respond_ok),
                capabilities=[_CollectOnRun(), watcher.reports()],
            )
            result = await collect_agent.run('hi', conversation_id='conv-a')
            assert not _job_notices(result.all_messages())
            assert not watcher.waiting('conv-a')

            # `clear(conversation_id=...)` ignores unrelated conversations, then cancels matching watches and notices.
            gate = anyio.Event()

            async def blocked_status() -> tuple[bool, int | None]:
                await gate.wait()
                return False, 0  # pragma: no cover

            watcher.on_job_started(_fake_job(job_id='5' * 32, conversation_id='conv-a', status=blocked_status))
            watcher.on_job_started(_fake_job(job_id='2' * 32, conversation_id='conv-a', status=status_done))
            while not watcher.waiting('conv-a'):
                await anyio.lowlevel.checkpoint()
            watcher.clear(conversation_id='conv-other')
            assert watcher.waiting('conv-a')
            watcher.clear(conversation_id='conv-a')
            assert not watcher.waiting('conv-a')
            gate.set()
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert not watcher.waiting('conv-a')

            # A collected (settled) id is never watched again.
            watcher.on_job_collected('6' * 32, conversation_id='conv-a')
            watcher.on_job_started(_fake_job(job_id='6' * 32, conversation_id='conv-a', status=status_done))
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert not watcher.waiting('conv-a')
            watcher.on_job_collected('6' * 32, conversation_id='conv-a')
            assert not watcher.waiting('conv-a')

            # Collection is explicit: `on_job_collected` drops the watch immediately, and
            # `start_command` jobs are collected the same way (no text-based settling).
            watcher.on_job_started(_fake_job(job_id='a' * 32, conversation_id='conv-a', status=status_done))
            watcher.on_job_started(
                _fake_job(
                    job_id='b' * 32,
                    conversation_id='conv-a',
                    launch_tool='start_command',
                    tool_call_id='start_call',
                    status=status_done,
                )
            )
            await anyio.lowlevel.checkpoint()
            watcher.on_job_collected('a' * 32, conversation_id='conv-a')
            assert watcher.waiting('conv-a')
            watcher.on_job_collected('b' * 32, conversation_id='conv-a')
            assert not watcher.waiting('conv-a')

            # A pending notice drops when its job is collected.
            watcher.on_job_started(_fake_job(job_id='d' * 32, conversation_id='conv-a', status=status_done))
            while not watcher.waiting('conv-a'):
                await anyio.lowlevel.checkpoint()
            watcher.on_job_collected('d' * 32, conversation_id='conv-a')
            assert not watcher.waiting('conv-a')

            # No-op for conversation with no `shell` jobs.
            watcher.on_job_collected('z' * 32, conversation_id='conv-other')
            watcher.clear()

            # `clear(conversation_id=...)` drops that conversation's pending notices/registry, leaving other
            # conversations untouched: the same job id settles again only once re-collected through the public path
            # (already proven above), so no private bookkeeping is pinned here.
            watcher.clear(conversation_id='conv-a')
            watcher.on_job_started(_fake_job(job_id='3' * 32, conversation_id='conv-a', status=status_done))
            while not watcher.waiting('conv-a'):
                await anyio.lowlevel.checkpoint()
