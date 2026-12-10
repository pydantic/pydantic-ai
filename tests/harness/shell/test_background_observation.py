"""Tests for the `Shell` background job observation seam."""

from __future__ import annotations

import os
import shlex
import sys
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

import anyio
import pytest

from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import RunContext
from pydantic_ai.workspaces import (
    CommandResult,
    LocalWorkspaceBackend,
    Workspace,
    WorkspaceCommand,
    WorkspaceError,
    WorkspaceRef,
)
from pydantic_ai_harness.shell import (
    BackgroundShellJob,
    Shell,
    ShellJobObserver,
    ShellLaunchTool,
    observe_shell_jobs,
)

from ..._timeouts import READINESS_WAIT_TIMEOUT

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='FIFO test gate requires POSIX')


@dataclass
class _RecordingObserver:
    started: list[BackgroundShellJob] = field(default_factory=list[BackgroundShellJob])
    collected: list[tuple[str, str | None]] = field(default_factory=list[tuple[str, str | None]])

    def on_job_started(self, job: BackgroundShellJob) -> None:
        self.started.append(job)

    def on_job_collected(self, job_id: str, *, conversation_id: str | None) -> None:
        self.collected.append((job_id, conversation_id))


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


class TestShellBackgroundObservation:
    """`observe_shell_jobs` reports background jobs from `shell` and `start_command` and masks results."""

    async def test_persistent_shell_background_and_foreground(self, tmp_path: Path) -> None:
        gate = tmp_path / 'gate'
        os.mkfifo(gate)
        bg_cmd = f'cat {shlex.quote(str(gate))}; printf "hello $API_SECRET\\n"'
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

        observer: ShellJobObserver = _RecordingObserver()
        assert isinstance(observer, _RecordingObserver)
        agent = Agent(
            FunctionModel(respond),
            capabilities=[
                Shell(
                    working_dir=tmp_path,
                    denied_commands=[],
                    tools=['shell'],
                    secret_env={'API_SECRET': 's3cr3t-value'},
                    max_output_chars=200,
                ),
            ],
        )
        try:
            with observe_shell_jobs(observer):
                await agent.run('run both', conversation_id='conv-1')

            assert len(observer.started) == 1
            job = observer.started[0]
            assert job.tool_name == 'shell'
            assert job.tool_call_id == 'bg'
            assert job.conversation_id == 'conv-1'
            assert job.command == bg_cmd
            assert job.pid > 0
            assert (await job.status()) == (True, None)
            running_exit, running_result = await job.read_result()
            assert running_exit is None
            assert '[exit code:' not in running_result

            await _open_gate(gate)
            assert await _wait_finished(job) == 0
            exit_code, result = await job.read_result()
            assert exit_code == 0
            assert '[REDACTED:API_SECRET]' in result
            assert 's3cr3t-value' not in result
            assert f'PID: {job.pid}' in result
            assert '[status: finished]' in result
            assert '[exit code: 0]' in result
        finally:
            _release_fifo(gate)

    async def test_persistent_shell_foreground_timeout_reports_background_job(self, tmp_path: Path) -> None:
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

        observer = _RecordingObserver()
        agent = Agent(
            FunctionModel(respond),
            capabilities=[Shell(working_dir=tmp_path, denied_commands=[], tools=['shell'])],
        )
        try:
            with observe_shell_jobs(observer):
                await agent.run('slow fg', conversation_id='conv-fg')

            assert len(observer.started) == 1
            job = observer.started[0]
            assert job.tool_name == 'shell'
            assert job.tool_call_id == 'fg_timeout'

            await _open_gate(gate)
            assert await _wait_finished(job) == 0
            exit_code, result = await job.read_result()
            assert exit_code == 0
            assert '(no output)' in result
            assert '[exit code: 0]' in result
        finally:
            _release_fifo(gate)

    async def test_start_check_stop_command_observation_and_masking(self, tmp_path: Path) -> None:
        gate1 = tmp_path / 'gate1'
        gate2 = tmp_path / 'gate2'
        os.mkfifo(gate1)
        os.mkfifo(gate2)
        cmd1 = f'cat {shlex.quote(str(gate1))}; printf "out $SECRET\\n"; printf "err $SECRET\\n" >&2; exit 3'
        cmd2 = f'cat {shlex.quote(str(gate2))}'
        step = 0
        started_by_call: dict[str, BackgroundShellJob] = {}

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
            FunctionModel(respond),
            capabilities=[
                Shell(
                    working_dir=tmp_path,
                    denied_commands=[],
                    secret_env={'SECRET': 'top-secret-42'},
                    max_output_chars=250,
                ),
            ],
        )

        class _CapturingObserver(_RecordingObserver):
            def on_job_started(self, job: BackgroundShellJob) -> None:
                super().on_job_started(job)
                assert job.tool_call_id is not None
                started_by_call[job.tool_call_id] = job

        observer = _CapturingObserver()
        try:
            with observe_shell_jobs(observer):
                await agent.run('manage jobs', conversation_id='conv-2')

            assert set(started_by_call) == {'start_1', 'start_2'}
            assert {job.tool_name for job in observer.started} == {'start_command'}
            job1 = started_by_call['start_1']
            job2 = started_by_call['start_2']
            # `check_command` while running did not settle job 1; `stop_command` collected job 2.
            assert observer.collected == [(job2.job_id, 'conv-2')]

            await _open_gate(gate1)
            assert await _wait_finished(job1) == 3
            exit_code, result = await job1.read_result()
            assert exit_code == 3
            assert '[stdout]\nout [REDACTED:SECRET]' in result
            assert '[stderr]\nerr [REDACTED:SECRET]' in result
            assert 'top-secret-42' not in result
            assert f'ID: {job1.job_id}' in result
            assert '[status: finished]' in result
            assert '[exit code: 3]' in result

            # A subsequent `check_command` on the finished job notifies `on_job_collected`.
            check_step = 0

            def check_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                nonlocal check_step
                check_step += 1
                if check_step == 1:
                    return ModelResponse(parts=[ToolCallPart('check_command', {'command_id': job1.job_id})])
                return ModelResponse(parts=[TextPart('checked')])

            check_agent = Agent(
                FunctionModel(check_respond),
                capabilities=[Shell(working_dir=tmp_path, denied_commands=[])],
            )
            with observe_shell_jobs(observer):
                await check_agent.run('check finished', conversation_id='conv-2')
            assert observer.collected[-1] == (job1.job_id, 'conv-2')
        finally:
            _release_fifo(gate1)
            _release_fifo(gate2)

    async def test_failed_stop_or_check_does_not_call_on_job_collected(self, tmp_path: Path) -> None:
        """If `stop_command`'s kill or `check_command`'s read fails, `on_job_collected` is not called."""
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
        observer = _RecordingObserver()
        started_id = ''

        def start_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('start_command', {'command': cmd}, tool_call_id='s1')])
            return ModelResponse(parts=[TextPart('started')])

        try:
            with observe_shell_jobs(observer):
                await Agent(FunctionModel(start_respond), capabilities=[_WorkspaceCap(), shell]).run(
                    'start', conversation_id='c-fail'
                )
            assert len(observer.started) == 1
            started_job = observer.started[0]
            started_id = started_job.job_id

            # Make `job.kill()` fail during `stop_command`: observer must NOT receive `on_job_collected`.
            fail_run = True
            stop_step = 0

            def stop_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                nonlocal stop_step
                stop_step += 1
                if stop_step == 1:
                    return ModelResponse(parts=[ToolCallPart('stop_command', {'command_id': started_id})])
                return ModelResponse(parts=[TextPart('stop failed')])

            with observe_shell_jobs(observer):
                await Agent(FunctionModel(stop_respond), capabilities=[_WorkspaceCap(), shell]).run(
                    'stop', conversation_id='c-fail'
                )
            assert observer.collected == []

            # Let the job finish, then fail the log read during `check_command`: `on_job_collected` must not fire.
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

            with observe_shell_jobs(observer):
                await Agent(FunctionModel(check_respond), capabilities=[_WorkspaceCap(), shell]).run(
                    'check', conversation_id='c-fail'
                )
            assert observer.collected == []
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

            async def read_result(self) -> tuple[int | None, str]:
                return 0, 'hi'

        job: BackgroundShellJob = _CustomJob()
        assert await job.status() == (False, 0)
        assert await job.read_result() == (0, 'hi')
