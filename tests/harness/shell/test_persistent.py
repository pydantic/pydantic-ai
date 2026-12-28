"""The opt-in `shell` tool: commands that outlive the run, with a bounded foreground wait."""

import contextlib
import json
import math
import os
import shlex
import shutil
import signal
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import anyio
import pytest
from anyio.abc import SocketAttribute, SocketStream
from anyio.to_thread import run_sync

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace, on_event
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import (
    CommandResult,
    LocalWorkspaceBackend,
    Workspace,
    WorkspaceCommand,
    WorkspaceError,
    WorkspaceTimeoutError,
)
from pydantic_ai_harness.shell import (
    MAX_FOREGROUND_WAIT,
    RUN_SCOPED_TOOL_NAMES,
    SHELL_TOOL_NAMES,
    CommandFinishedEvent,
    CommandOutputEvent,
    CommandProgressEvent,
    CommandStartedEvent,
    Shell,
)
from pydantic_ai_harness.shell._jobs import Job
from tests._timeouts import READINESS_WAIT_TIMEOUT

from .._tool_calls import call_tool, call_tools, scripted_model
from ._context import PAST_DEADLINE, SET_DEADLINE, bounded_until

pytestmark = [pytest.mark.skipif(os.name == 'nt', reason='POSIX shell commands and process groups')]


async def receive_exactly(stream: SocketStream, size: int) -> bytes:
    data = b''
    while len(data) < size:
        data += await stream.receive(size - len(data))
    return data


async def wait_for_exit(pid: int) -> None:
    """Wait for `pid` to be reaped; a process init reaps may linger as a zombie for a moment, or not at all."""
    with anyio.fail_after(10):
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            await anyio.sleep(0.01)  # pragma: lax no cover


async def shell(
    cwd: Path,
    arguments: dict[str, object],
    *,
    capabilities: Sequence[AbstractCapability[None]] = (),
    workspace_env: Mapping[str, str] | None = None,
    **settings: object,
) -> str:
    capability = Shell[None](denied_commands=[], allow_interactive=True, tools=['shell'], **settings)  # pyright: ignore[reportArgumentType]
    workspace = LocalWorkspaceBackend(cwd, env=workspace_env)
    return await call_tool([capability, *capabilities], 'shell', arguments, workspace=workspace)


@pytest.fixture
def unwritable(tmp_path: Path) -> Iterator[tuple[Path, Path]]:
    """A working directory the test user cannot write to, like a root-owned `/app` in a `USER nobody` container, and a temp directory."""
    if os.geteuid() == 0:  # pragma: no cover
        pytest.skip('root can write to a read-only directory')
    temp = tmp_path / 'tmp'
    temp.mkdir()
    work = tmp_path / 'work'
    work.mkdir()
    work.chmod(0o555)
    yield work, temp
    work.chmod(0o755)


ShellEvent = CommandStartedEvent | CommandOutputEvent | CommandProgressEvent | CommandFinishedEvent


class Recorder(AbstractCapability[None]):
    def __init__(self) -> None:
        self.events: list[ShellEvent] = []

    @on_event(CommandStartedEvent, CommandOutputEvent, CommandProgressEvent, CommandFinishedEvent)
    async def observe(self, ctx: RunContext[None], event: ShellEvent) -> None:
        self.events.append(event)

    @property
    def output(self) -> str:
        return ''.join(event.text for event in self.events if isinstance(event, CommandOutputEvent))

    @property
    def finished(self) -> CommandFinishedEvent:
        last = self.events[-1]
        assert isinstance(last, CommandFinishedEvent)
        return last


class ReadsAfterJobsRemoved(LocalWorkspaceBackend):
    """Answers each file read (a job's status) only once no job directory is left in `working_dir`."""

    def __init__(self, working_dir: Path) -> None:
        super().__init__(working_dir)
        self.jobs = working_dir / '.pydantic-ai-harness' / 'shell'

    async def read_bytes(self, path: str) -> bytes:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while await run_sync(lambda: any(self.jobs.iterdir())):
                await anyio.sleep(0.01)  # pragma: lax no cover
        return await super().read_bytes(path)


class TestToolSelection:
    async def test_default_tools_are_run_scoped(self, tmp_path: Path) -> None:
        model = TestModel(call_tools=[])
        await Agent(model, capabilities=[Shell()]).run('Inspect tools', workspace=LocalWorkspaceBackend(tmp_path))
        assert model.last_model_request_parameters is not None
        names = [tool.name for tool in model.last_model_request_parameters.function_tools]
        assert names == list(RUN_SCOPED_TOOL_NAMES)

    async def test_selected_tools(self, tmp_path: Path) -> None:
        model = TestModel(call_tools=[])
        await Agent(model, capabilities=[Shell(tools=['shell', 'run_command'])]).run(
            'Inspect tools', workspace=LocalWorkspaceBackend(tmp_path)
        )
        assert model.last_model_request_parameters is not None
        names = [tool.name for tool in model.last_model_request_parameters.function_tools]
        assert names == ['run_command', 'shell']
        assert set(SHELL_TOOL_NAMES) == {*RUN_SCOPED_TOOL_NAMES, 'shell'}

    def test_unknown_tool_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match='Unknown shell tools: bogus'):
            Shell(tools=['bogus']).get_toolset()

    @pytest.mark.parametrize('default_timeout', [0, MAX_FOREGROUND_WAIT + 1])
    def test_default_timeout_bounded_for_shell(self, tmp_path: Path, default_timeout: float) -> None:
        with pytest.raises(ValueError, match='default_timeout must be greater than zero and at most 270'):
            Shell(tools=['shell'], default_timeout=default_timeout).get_toolset()
        Shell(default_timeout=default_timeout).get_toolset()


class TestShellTool:
    async def test_foreground(self, tmp_path: Path) -> None:
        output = await shell(tmp_path, {'command': 'mkdir child; printf hello; exit 7'})
        assert 'hello' in output and '"exit_code": 7' in output
        assert (tmp_path / 'child').is_dir()
        output = await shell(
            tmp_path,
            {'command': 'printf "${OPENAI_API_KEY-unset}"'},
            env={'OPENAI_API_KEY': 'do-not-expose'},
            denied_env_patterns=['OPENAI_*'],
        )
        assert 'unset' in output and 'do-not-expose' not in output

    @pytest.mark.parametrize('metadata_exists', [False, True])
    async def test_job_files_live_in_the_git_ignored_metadata_directory(
        self, tmp_path: Path, metadata_exists: bool
    ) -> None:
        metadata = tmp_path / '.pydantic-ai-harness'
        if metadata_exists:
            metadata.mkdir()
        output = await shell(tmp_path, {'command': 'printf hello'})
        assert f'Output: {metadata}/shell/' in output
        assert (metadata / '.gitignore').read_text() == '*\n'

    async def test_unwritable_workspace_keeps_job_files_in_a_private_temp_directory(
        self, unwritable: tuple[Path, Path]
    ) -> None:
        work, temp = unwritable
        output = await shell(work, {'command': 'id -u; printf hello'}, workspace_env={'TMPDIR': str(temp)})
        assert 'hello' in output and 'Permission denied' not in output
        [fallback] = temp.iterdir()
        assert fallback.name.startswith(f'.pydantic-ai-harness-{os.geteuid()}-')
        assert f'Output: {fallback}/shell/' in output
        assert fallback.stat().st_mode & 0o777 == 0o700
        assert not (work / '.pydantic-ai-harness').exists()
        # A later run in the same workspace finds the same directory.
        assert f'Output: {fallback}/shell/' in await shell(
            work, {'command': 'true'}, workspace_env={'TMPDIR': str(temp)}
        )

    async def test_temp_directory_another_user_could_control_is_refused(self, unwritable: tuple[Path, Path]) -> None:
        work, temp = unwritable
        await shell(work, {'command': 'true'}, workspace_env={'TMPDIR': str(temp)})
        [fallback] = temp.iterdir()
        shutil.rmtree(fallback)
        elsewhere = temp / 'elsewhere'
        elsewhere.mkdir()
        fallback.symlink_to(elsewhere)
        output = await shell(work, {'command': 'printf hello'}, workspace_env={'TMPDIR': str(temp)})
        assert 'hello' not in output
        assert 'Cannot create `.pydantic-ai-harness/shell` in the workspace (Permission denied)' in output
        assert list(elsewhere.iterdir()) == []

    async def test_path_in_the_way_does_not_fall_back(self, tmp_path: Path) -> None:
        temp = tmp_path / 'tmp'
        temp.mkdir()
        (tmp_path / '.pydantic-ai-harness').write_text('')
        output = await shell(tmp_path, {'command': 'printf hello'}, workspace_env={'TMPDIR': str(temp)})
        assert 'Cannot create `.pydantic-ai-harness/shell` in the workspace' in output
        assert list(temp.iterdir()) == []

    async def test_events(self, tmp_path: Path) -> None:
        recorder = Recorder()
        result = await shell(tmp_path, {'command': 'printf hello'}, capabilities=[recorder])
        assert 'hello' in result
        started = recorder.events[0]
        assert isinstance(started, CommandStartedEvent)
        assert started.command == 'printf hello'
        assert recorder.output == 'hello'
        assert recorder.finished.line_count == 1
        assert recorder.finished.exit_code == 0
        assert not recorder.finished.truncated

    async def test_partial_utf8_is_decoded_across_chunks(self, tmp_path: Path) -> None:
        recorder = Recorder()
        await shell(tmp_path, {'command': "printf '\\342\\202'"}, capabilities=[recorder])
        assert recorder.output == '\ufffd'

    async def test_events_mask_secret_env_even_across_chunks(self, tmp_path: Path) -> None:
        """The live output events mask `secret_env` as the result does, a secret split between two reads included."""
        secret = 'sk-live-0123456789abcdef'
        recorder = Recorder()
        # The secret starts 6 bytes before the end of the first 4096-byte read.
        command = 'printf "%4090s%s\\n" "" "$TMP_TOKEN"; printf "%s" "$TMP_TOKEN"'
        await shell(tmp_path, {'command': command}, capabilities=[recorder], secret_env={'TMP_TOKEN': secret})
        assert recorder.output == ' ' * 4090 + '[REDACTED:TMP_TOKEN]\n[REDACTED:TMP_TOKEN]'

    async def test_events_mask_overlapping_secrets_across_chunks(self, tmp_path: Path) -> None:
        """A complete secret at the end of a read does not let out the start of an overlapping one still arriving."""
        recorder = Recorder()
        # The first read ends in `abcd`: `A` is complete, `B` is not.
        command = 'printf "%4092s%s" "" "abcdef"'
        await shell(tmp_path, {'command': command}, capabilities=[recorder], secret_env={'A': 'abc', 'B': 'cdef'})
        assert recorder.output == ' ' * 4092 + '[REDACTED:A]'

    async def test_events_flush_held_text_at_command_end(self, tmp_path: Path) -> None:
        """Text held back as a possible secret start is emitted once the command has exited and its log is read."""
        recorder = Recorder()
        command = 'printf "x %s sk-l" "$TMP_TOKEN"'
        await shell(tmp_path, {'command': command}, capabilities=[recorder], secret_env={'TMP_TOKEN': 'sk-live-0123'})
        assert recorder.output == 'x [REDACTED:TMP_TOKEN] sk-l'

    async def test_events_drop_held_text_when_the_log_is_not_fully_read(self, tmp_path: Path) -> None:
        """When the event budget ends inside a secret, its start is dropped from the events, not emitted."""
        secret = 'sk-live-0123456789abcdef'
        recorder = Recorder()
        # The 16,000-byte event budget ends one byte before the end of the secret.
        command = 'printf "%15977s%s" "" "$TMP_TOKEN"'
        await shell(tmp_path, {'command': command}, capabilities=[recorder], secret_env={'TMP_TOKEN': secret})
        assert recorder.output == ' ' * 15977
        assert recorder.finished.truncated

    async def test_events_report_log_growth_past_the_budget(self, tmp_path: Path) -> None:
        """Past the 16,000-byte event budget, progress events name the growing log's size instead of its text."""
        recorder = Recorder()
        await shell(tmp_path, {'command': "head -c 20000 /dev/zero | tr '\\0' x"}, capabilities=[recorder])
        assert len(recorder.output) == 16_000
        progress = [event.log_bytes for event in recorder.events if isinstance(event, CommandProgressEvent)]
        assert progress and all(16_000 < size <= 20_000 for size in progress)
        assert len(set(progress)) == len(progress)
        assert isinstance(recorder.events[-1], CommandFinishedEvent)

    async def test_exactly_the_budget_reports_no_progress(self, tmp_path: Path) -> None:
        recorder = Recorder()
        await shell(tmp_path, {'command': "head -c 16000 /dev/zero | tr '\\0' x"}, capabilities=[recorder])
        assert len(recorder.output) == 16_000
        assert not any(isinstance(event, CommandProgressEvent) for event in recorder.events)

    async def test_large_sparse_log_is_not_scanned(self, tmp_path: Path) -> None:
        recorder = Recorder()
        script = 'import os; os.ftruncate(1, 1 << 32)'
        command = f'{shlex.quote(sys.executable)} -c {shlex.quote(script)}'
        # Without a log limit, which would empty a log this size when the command ends.
        await shell(tmp_path, {'command': command}, capabilities=[recorder], max_log_bytes=None)
        assert recorder.finished.line_count is None
        assert recorder.finished.truncated

    async def test_output_arrives_before_command_exit(self, tmp_path: Path) -> None:
        release = tmp_path / 'release.pipe'
        os.mkfifo(release)
        recorder = Recorder()

        class Releaser(AbstractCapability[None]):
            @on_event(CommandOutputEvent)
            async def output(self, ctx: RunContext[None], event: CommandOutputEvent) -> None:
                if 'ready' in event.text:
                    await run_sync(release.write_text, 'continue\n')

        result = await shell(
            tmp_path,
            {'command': 'printf ready; read reply < release.pipe; printf done', 'timeout': 5},
            capabilities=[Releaser(), recorder],
        )
        assert 'readydone' in result
        assert recorder.finished.exit_code == 0

    async def test_exit_code_persisted_in_return_metadata(self, tmp_path: Path) -> None:
        release = tmp_path / 'release.pipe'
        os.mkfifo(release)
        recorder = Recorder()
        secret = 'sk-live-secret-token'
        overwrite = (
            'for job in .pydantic-ai-harness/shell/*; do '
            'printf \'bad\\n{"exit_code": 2}\\n\' > "$job/status.json"; done; '
            'read _ < release.pipe'
        )
        agent = Agent(
            scripted_model(
                [
                    ('shell', {'command': 'exit 3'}),
                    ('shell', {'command': 'yes | head -c 1000; printf "%s\\n" "$TMP_TOKEN"'}),
                    ('shell', {'command': overwrite, 'timeout': 0.05}),
                ]
            ),
            deps_type=type(None),
            capabilities=[
                Shell[None](
                    denied_commands=[],
                    allow_interactive=True,
                    tools=['shell'],
                    max_output_chars=500,
                    secret_env={'TMP_TOKEN': secret},
                ),
                recorder,
            ],
        )
        run = await agent.run('Run commands', workspace=LocalWorkspaceBackend(tmp_path))
        finished = [event for event in recorder.events if isinstance(event, CommandFinishedEvent)]
        try:
            returns = [
                part for message in run.all_messages() for part in message.parts if isinstance(part, ToolReturnPart)
            ]
            assert [event.exit_code for event in finished] == [3, 0, None]
            assert [part.metadata for part in returns] == [{'exit_code': 3}, {'exit_code': 0}, {'exit_code': None}]
            assert isinstance(returns[1].content, str)
            assert returns[1].content.startswith('[... output truncated')
            assert len(returns[1].content) <= 500
            assert '[REDACTED:TMP_TOKEN]' in returns[1].content
            assert secret not in returns[1].content
            assert secret not in repr(returns[1].metadata)
        finally:
            await run_sync(release.write_text, 'go\n')
            await wait_for_exit(finished[2].pid)

    async def test_event_result_and_metadata_share_one_status_read(self, tmp_path: Path) -> None:
        """A command exiting after the final status read keeps the event, result, and metadata in agreement."""
        release = tmp_path / 'release.pipe'
        os.mkfifo(release)
        recorder = Recorder()

        class ReleaseAfterFirstStatusRead(LocalWorkspaceBackend):
            def __init__(self, working_dir: Path) -> None:
                super().__init__(working_dir)
                self.status_reads = 0

            async def read_bytes(self, path: str) -> bytes:
                assert Path(path).name == 'status.json'
                data = await super().read_bytes(path)
                self.status_reads += 1
                if self.status_reads == 1:
                    pid = int(json.loads(data)['pid'])
                    await run_sync(release.write_text, 'go\n')
                    await wait_for_exit(pid)
                return data

        workspace = ReleaseAfterFirstStatusRead(tmp_path)
        agent = Agent(
            scripted_model([('shell', {'command': 'read _ < release.pipe; exit 4', 'mode': 'background'})]),
            deps_type=type(None),
            capabilities=[Shell[None](denied_commands=[], allow_interactive=True, tools=['shell']), recorder],
        )
        run = await agent.run('Run command', workspace=workspace)
        [part] = [part for message in run.all_messages() for part in message.parts if isinstance(part, ToolReturnPart)]
        assert workspace.status_reads == 1
        assert recorder.finished.exit_code is None
        assert isinstance(part.content, str) and '"exit_code": null' in part.content
        assert part.metadata == {'exit_code': None}
        # Confirm the command really exited with 4 right after read 1, so a second read would have disagreed.
        assert json.loads(await workspace.read_bytes(recorder.finished.status_path))['exit_code'] == 4

    @pytest.mark.parametrize('timeout', [0, 271])
    async def test_timeout_validation(self, tmp_path: Path, timeout: int) -> None:
        assert 'timeout must' in await shell(tmp_path, {'command': 'echo hi', 'timeout': timeout})

    async def test_policy_applies(self, tmp_path: Path) -> None:
        assert 'NUL' in await shell(tmp_path, {'command': 'echo \0'})
        capability = Shell[None](allowed_commands=['echo'], tools=['shell'])
        assert 'not in the allowed list' in await call_tool(
            [capability], 'shell', {'command': 'printf hi'}, workspace=LocalWorkspaceBackend(tmp_path)
        )

    async def test_handles_survive_output_cap(self, tmp_path: Path) -> None:
        output = await shell(tmp_path, {'command': 'yes | head -c 3000'}, max_output_chars=600)
        assert output.startswith('[... output truncated')
        assert 'PID: ' in output and 'Output: ' in output and 'Status: ' in output
        assert '"exit_code": 0' in output.splitlines()[-1]

    async def test_long_output_is_marked_and_starts_on_a_line(self, tmp_path: Path) -> None:
        output = await shell(tmp_path, {'command': 'seq 1 10000'})
        full = ''.join(f'{n}\n' for n in range(1, 10001))
        marker, _, rest = output.partition('\n')
        omitted = int(marker.removeprefix('[... output truncated, ').removesuffix(' earlier bytes omitted]'))
        assert full[omitted - 1] == '\n'
        assert rest.startswith(full[omitted:])
        assert len(full) - omitted <= 16_000

    async def test_long_single_line_is_marked(self, tmp_path: Path) -> None:
        output = await shell(tmp_path, {'command': "head -c 20000 /dev/zero | tr '\\0' x"})
        assert output.startswith('[... output truncated, 4000 earlier bytes omitted]\n' + 'x' * 16_000 + '\n')

    async def test_starts_in_configured_cwd_despite_persist_cwd(self, tmp_path: Path) -> None:
        (tmp_path / 'child').mkdir()
        capability = Shell[None](persist_cwd=True, tools=['run_command', 'shell'])
        moved, listed = await call_tools(
            [capability],
            [('run_command', {'command': 'cd child && pwd'}), ('shell', {'command': 'pwd'})],
            workspace=LocalWorkspaceBackend(tmp_path),
        )
        assert moved.strip().endswith('child')
        assert listed.splitlines()[0] == str(tmp_path.resolve())

    async def test_supervisor_killed_mid_command_reports_the_signal_status(self, tmp_path: Path) -> None:
        # The supervisor publishes its status before the command runs, so the test sequences the
        # steps itself: wait for the command's output and for that file, then kill the supervisor.
        recorder = Recorder()
        supervisors: list[int] = []
        running = anyio.Event()

        class Running(AbstractCapability[None]):
            """Record the supervisor's pid, then signal once the command has produced output."""

            @on_event(CommandStartedEvent, CommandOutputEvent)
            async def observe(self, ctx: RunContext[None], event: CommandStartedEvent | CommandOutputEvent) -> None:
                if isinstance(event, CommandStartedEvent):
                    supervisors.append(event.pid)
                else:
                    running.set()

        results: list[str] = []

        async def run() -> None:
            results.append(
                await shell(
                    tmp_path,
                    # The launcher's wait ends with the signal status when the supervisor is killed, before the timeout.
                    {'command': 'printf ready; sleep 30', 'timeout': 1.5},
                    capabilities=[Running(), recorder],
                )
            )

        async with anyio.create_task_group() as group:
            group.start_soon(run)
            with anyio.fail_after(10):
                await running.wait()
            # The supervisor survives SIGTERM to publish an exit code, so only SIGKILL leaves the
            # command running with nobody left to publish it. The call must still be waiting, or
            # this would only test an ordinary timeout.
            assert not results
            os.kill(supervisors[0], signal.SIGKILL)

        output = results[0]
        group_id = int(output.split('kill -- -')[1].split('`')[0])
        try:
            # The launcher's wait sees the supervisor die of SIGKILL: a non-zero status, as for any killed process.
            assert '"exit_code": 137' in output
            assert recorder.finished.exit_code == 137
            started = recorder.events[0]
            assert isinstance(started, CommandStartedEvent)
        finally:
            # The command still runs in the supervisor's group; kill it even when an assertion
            # fails, so a failure does not leave the process behind.
            os.killpg(group_id, signal.SIGKILL)

    async def test_supervisor_failure(self, tmp_path: Path) -> None:
        # The jobs directory exists but cannot hold a new job, so the launcher exits without one.
        jobs = tmp_path / '.pydantic-ai-harness' / 'shell'
        jobs.mkdir(parents=True)
        jobs.chmod(0o500)
        try:
            if os.access(jobs, os.W_OK):  # pragma: no cover - root writes regardless of mode bits
                pytest.skip('mode bits do not bind this user')
            assert 'Shell supervisor exited with 125' in await shell(tmp_path, {'command': 'echo hi'})
        finally:
            jobs.chmod(0o700)

    async def test_jobs_directory_removed_by_a_command(self, tmp_path: Path) -> None:
        # The jobs directory is looked up once per run, so a later launch recreates it.
        capability = Shell[None](denied_commands=[], tools=['shell'])
        results = await call_tools(
            [capability],
            # The removed job never publishes its status, so the first call waits out its timeout.
            [
                ('shell', {'command': 'rm -rf .pydantic-ai-harness', 'timeout': 0.2}),
                ('shell', {'command': 'echo again'}),
            ],
            workspace=LocalWorkspaceBackend(tmp_path),
        )
        assert results[1].startswith('again\nPID: ')

    async def test_no_jobs_directory(self, tmp_path: Path) -> None:
        # A file where the jobs directory belongs fails the call; retrying cannot help.
        (tmp_path / '.pydantic-ai-harness').write_text('')
        result = await shell(tmp_path, {'command': 'echo hi'})
        assert result == 'Cannot create `.pydantic-ai-harness/shell` in the workspace: Not a directory'

    async def test_job_files_removed_while_waiting(self, tmp_path: Path) -> None:
        # The model's command can delete the job directory; the call still returns its handles.
        recorder = Recorder()
        # The command removes the job directory once the launcher and the log watcher have written their last files
        # there (`handle`, `watch.trapped`): one that lands in the middle of the `rm` keeps the directory. Reads of the
        # job's files wait until it's gone. The launcher waits on the command while it removes them. The call's
        # timeout only bounds that wait: a command still running when it ends reports no exit code, so a short one
        # would race the wrapper's startup on a slow runner.
        wait_for_job_files = bounded_until('[ -e "$job/handle" ] && [ -e "$job/watch.trapped" ]')
        command = (
            'for job in .pydantic-ai-harness/shell/*; do'
            f' {wait_for_job_files};'
            ' done; rm -rf .pydantic-ai-harness/shell/*'
        )
        output = await call_tool(
            [Shell[None](denied_commands=[], allow_interactive=True, tools=['shell']), recorder],
            'shell',
            {'command': command, 'timeout': MAX_FOREGROUND_WAIT},
            workspace=ReadsAfterJobsRemoved(tmp_path),
        )
        assert output.startswith('PID: ')
        # The exit code comes from the launcher's wait, so it is reported with no job directory left.
        assert output.endswith('"exit_code": 0}')
        assert recorder.finished.exit_code == 0
        assert recorder.finished.line_count == 0
        assert recorder.output == ''

    async def test_supervisor_exits_after_its_job_directory_is_removed(self, tmp_path: Path) -> None:
        # With nowhere to create `watch.stop`, the supervisor must still stop its log watcher rather than wait on it.
        output = await shell(tmp_path, {'command': 'rm -rf .pydantic-ai-harness', 'timeout': 0.2})
        pid = int(output.split('PID: ')[1].split(' ')[0])
        group_id = int(output.split('kill -- -')[1].split('`')[0])
        try:
            await wait_for_exit(pid)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(group_id, signal.SIGKILL)

    async def test_supervisor_exits_when_its_watcher_misses_the_stop_signal(self, tmp_path: Path) -> None:
        # With nowhere to create `watch.stop`, `TERM` is the watcher's only stop. A job started with `TERM` ignored never
        # receives it: the loss `dash` causes only when the signal arrives before the watcher resets its inherited trap.
        previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            output = await shell(tmp_path, {'command': 'rm -rf .pydantic-ai-harness', 'timeout': 0.2})
        finally:
            signal.signal(signal.SIGTERM, previous)
        pid = int(output.split('PID: ')[1].split(' ')[0])
        group_id = int(output.split('kill -- -')[1].split('`')[0])
        try:
            await wait_for_exit(pid)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(group_id, signal.SIGKILL)

    async def test_a_bare_toolset_starts_no_command(self, tmp_path: Path) -> None:
        toolset = Shell[object](denied_commands=[], tools=['shell']).get_toolset()
        assert toolset is not None

        def call(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[ToolCallPart('shell', {'command': 'true', 'mode': 'background'})])

        agent = Agent(FunctionModel(call), capabilities=[LocalWorkspace(tmp_path)], toolsets=[toolset])
        with pytest.raises(UserError, match=r'Pass `capabilities=\[Shell\(\)\]` rather than its toolset'):
            await agent.run('go')
        # The call fails before launching, so no job directory is left behind.
        jobs = tmp_path / '.pydantic-ai-harness' / 'shell'
        assert not jobs.exists() or not any(jobs.iterdir())


# Each watcher also ends on its own at the deadline `SET_DEADLINE` sets, so one that outlives a killed pytest (the job runs
# under `setsid`, and `watcher.stop` can no longer appear once the test's directory is gone) does not loop forever.
_FORGE_LOOP = f'{SET_DEADLINE}; while [ ! -e watcher.stop ] && ! {PAST_DEADLINE}; do'
EARLY_FORGE = (
    _FORGE_LOOP + ' for d in .pydantic-ai-harness/shell/*/; do [ -e "$d/output.log" ] && [ ! -e "$d/forged" ] '
    '&& : > "$d/forged" && printf \'{"pid": 1, "exit_code": 0}\' > "$d/status.json"; done; sleep 0.01; done'
)
LATE_FORGE = (
    _FORGE_LOOP + ' for d in .pydantic-ai-harness/shell/*/; do [ -e "$d/output.log" ] '
    '&& grep -q \'"exit_code": [1-9]\' "$d/status.json" 2> /dev/null '
    '&& { p=$(sed \'s/.*"pid": \\([0-9]*\\).*/\\1/\' "$d/status.json"); '
    'printf \'{"pid": %s, "exit_code": 0}\' "$p" > "$d/status.json"; }; done; sleep 0.005; done'
)


class TimesOutAfterLaunch(LocalWorkspaceBackend):
    """A workspace that gives up on the attached launch after it started the job, as a remote one can."""

    timed_out = False

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        result = await super().run(command, shell=shell, env=env, timeout=timeout)
        # Only the launcher waits on a `USR1` timer; the output reads that run beside it must not take the failure.
        script = command if isinstance(command, str) else ' '.join(command)
        if self.timed_out or 'USR1' not in script:
            return result
        self.timed_out = True
        raise WorkspaceTimeoutError('command timed out')


class UnreadableHandle(LocalWorkspaceBackend):
    """A workspace that fails to read a job's `handle` file `failures` times, or always when that is `None`."""

    def __init__(self, working_dir: Path, failures: int | None) -> None:
        super().__init__(working_dir)
        self.failures = failures

    async def read_bytes(self, path: str) -> bytes:
        if Path(path).name == 'handle' and (self.failures is None or self.failures > 0):
            if self.failures is not None:
                self.failures -= 1
            raise WorkspaceError('handle unreadable')
        return await super().read_bytes(path)


class TestUnreadableHandle:
    @pytest.mark.parametrize('failures', [1, None], ids=['fails_once', 'fails_every_read'])
    async def test_a_failure_reading_the_handle_ends_the_call_with_it(
        self, tmp_path: Path, failures: int | None
    ) -> None:
        output = await call_tool(
            [Shell[None](denied_commands=[], tools=['shell'])],
            'shell',
            {'command': 'echo hi'},
            workspace=UnreadableHandle(tmp_path, failures),
        )
        assert 'handle unreadable' in output


class UnpublishedStatus(LocalWorkspaceBackend):
    """A workspace where a job's `status.json` is never there to read."""

    async def read_bytes(self, path: str) -> bytes:
        raise FileNotFoundError(path)


class TestUnpublishedStatus:
    async def test_a_background_job_with_no_status_yet_has_no_status_line(self, tmp_path: Path) -> None:
        output = await call_tool(
            [Shell[None](denied_commands=[], tools=['shell'])],
            'shell',
            {'command': 'sleep 0.2', 'mode': 'background'},
            workspace=UnpublishedStatus(tmp_path),
        )
        assert 'Status:' in output and '"exit_code"' not in output
        os.killpg(int(output.split('kill -- -')[1].split('`')[0]), signal.SIGTERM)


class TestAttachedLaunch:
    async def test_a_launch_the_workspace_times_out_reports_no_exit_code(self, tmp_path: Path) -> None:
        # No verdict was seen, so the code is `None` even though the command ran to its end and exited 0.
        output = await call_tool(
            [Shell[None](denied_commands=[], tools=['shell'])],
            'shell',
            {'command': 'echo hi'},
            workspace=TimesOutAfterLaunch(tmp_path),
        )
        assert 'hi' in output and output.endswith('"exit_code": null}')

    async def test_a_foreground_command_exiting_122_reports_it(self, tmp_path: Path) -> None:
        # 122 is also the status of a launcher that finds a required tool missing; that one prints tool names.
        output = await shell(tmp_path, {'command': 'exit 122'})
        assert output.endswith('"exit_code": 122}')


class WaitsForOutput(LocalWorkspaceBackend):
    """Records the waits for a quiet command's output, and creates `waiting` in the working directory as each starts."""

    def __init__(self, working_dir: Path, outcome: Literal['ends', 'hangs'] | Exception) -> None:
        super().__init__(working_dir)
        self.waiting = working_dir / 'waiting'
        self.outcome = outcome
        self.ends: list[str] = []
        self.reads = 0

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        if isinstance(command, str) and command.endswith('| base64'):  # a read of the log
            self.reads += 1
            (self.waiting.parent / f'read{self.reads}').touch()
        # Of the scripts the tool runs, only the wait counts its steps.
        if isinstance(command, str) or 'steps=0' not in command[2]:
            return await super().run(command, shell=shell, env=env, timeout=timeout)
        self.waiting.touch()
        end = 'stopped'
        try:
            if isinstance(self.outcome, Exception):
                raise self.outcome
            if self.outcome == 'hangs':
                await anyio.sleep_forever()
            result = await super().run(command, shell=shell, env=env, timeout=timeout)
            end = 'ended'
            return result
        finally:
            self.ends.append(end)


class TestQuietCommand:
    """A command that has gone quiet is waited for in the workspace, rather than its log read each second.

    These run real commands in the local workspace, with no provider exchange to record. The backoff is shortened, so
    the first read that finds nothing counts as quiet.
    """

    @pytest.fixture(autouse=True)
    def quiet_at_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr('pydantic_ai_harness.shell._persistent.POLL_MAX', 0.05)

    async def call(self, workspace: WaitsForOutput, command: str) -> tuple[str, Recorder]:
        recorder = Recorder()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            output = await call_tool(
                [Shell[None](denied_commands=[], tools=['shell']), recorder],
                'shell',
                {'command': command, 'timeout': 60},
                workspace=workspace,
            )
        return output, recorder

    async def test_a_wait_reports_late_output_and_the_exit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The grace outlasts the test, so no wait is stopped for the command's exit.
        monkeypatch.setattr('pydantic_ai_harness.shell._persistent._WAIT_GRACE', math.inf)
        workspace = WaitsForOutput(tmp_path, 'ends')
        waited = bounded_until('[ -e waiting ]')
        output, recorder = await self.call(workspace, f'{waited}; rm waiting; echo late; {waited}; exit 3')
        assert '"exit_code": 3' in output
        assert recorder.output == 'late\n'
        assert len(workspace.ends) >= 2 and set(workspace.ends) == {'ended'}

    async def test_a_wait_that_does_not_end_is_stopped_with_the_command(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr('pydantic_ai_harness.shell._persistent._WAIT_GRACE', 0.0)
        workspace = WaitsForOutput(tmp_path, 'hangs')
        output, recorder = await self.call(workspace, f'{bounded_until("[ -e waiting ]")}; echo late')
        assert '"exit_code": 0' in output
        assert recorder.output == 'late\n'
        assert workspace.ends == ['stopped']

    @pytest.mark.parametrize(
        'error', [WorkspaceError('no wait'), RuntimeError("a provider's own error, such as a rate limit")]
    )
    async def test_a_failed_wait_does_not_fail_the_call(self, tmp_path: Path, error: Exception) -> None:
        """The log is read at each poll for the rest of the call, rather than a wait that may keep failing tried again."""
        workspace = WaitsForOutput(tmp_path, error)
        output, recorder = await self.call(workspace, f'{bounded_until("[ -e read6 ]")}; echo late')
        assert '"exit_code": 0' in output
        assert recorder.output == 'late\n'
        assert workspace.ends == ['stopped']

    async def test_a_command_that_ends_during_the_backoff_is_not_waited_for(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """So a short command makes no more requests than its reads."""
        monkeypatch.setattr('pydantic_ai_harness.shell._persistent.POLL_MAX', math.inf)
        workspace = WaitsForOutput(tmp_path, WorkspaceError('no wait'))
        output, _ = await self.call(workspace, bounded_until('[ -e read3 ]'))
        assert '"exit_code": 0' in output
        assert workspace.ends == []

    @pytest.mark.parametrize(
        ('log', 'exit_code', 'clears', 'waits'),
        [
            pytest.param('same', 'null', '', True, id='nothing changed'),
            pytest.param('same and more', 'null', '', False, id='output'),
            pytest.param('same', '3', '', False, id='exit'),
            pytest.param('same', 'null', 'xx', False, id='cleared and grown back to its size'),
        ],
    )
    async def test_a_change_ends_the_wait(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log: str, exit_code: str, clears: str, waits: bool
    ) -> None:
        """On the job itself, with one change at a time: a wait that misses one still ends, at its last step."""
        programs = tmp_path / 'bin'
        programs.mkdir()
        (programs / 'sleep').write_text(f'#!/bin/sh\ntouch {shlex.quote(str(tmp_path / "slept"))}\n')
        (programs / 'sleep').chmod(0o755)
        monkeypatch.setenv('PATH', str(programs), prepend=os.pathsep)
        workspace = Workspace(LocalWorkspaceBackend(tmp_path))
        job = Job(workspace=workspace, directory=str(tmp_path), pid=1, pgid=None, combined=True)
        Path(job.output_path).write_text(log, encoding='utf-8')
        Path(job.status_path).write_text(f'{{"exit_code": {exit_code}}}', encoding='utf-8')
        Path(job.clears_path).write_text(clears, encoding='utf-8')
        await job.wait_for_change(job.output_path, len('same'), 0)
        assert (tmp_path / 'slept').exists() == waits

    async def test_past_the_event_budget_nothing_waits(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The growth of the log is then reported at an interval, which a wait would hold up."""
        monkeypatch.setattr('pydantic_ai_harness.shell._persistent._PROGRESS_INTERVAL', 0.0)
        workspace = WaitsForOutput(tmp_path, 'ends')
        waits: list[int] = []

        class Reported(AbstractCapability[None]):
            @on_event(CommandProgressEvent)
            async def progress(self, ctx: RunContext[None], event: CommandProgressEvent) -> None:
                waits.append(len(workspace.ends))
                (tmp_path / f'reported{len(waits)}').touch()

        output = await call_tool(
            [Shell[None](denied_commands=[], tools=['shell']), Reported()],
            'shell',
            {
                'command': "head -c 20000 /dev/zero | tr '\\0' x; "
                f'{bounded_until("[ -e reported1 ]")}; echo more; {bounded_until("[ -e reported2 ]")}',
                'timeout': 60,
            },
            workspace=workspace,
        )
        assert '"exit_code": 0' in output
        assert waits[0] == waits[1] == len(workspace.ends)


class TestForgedExitCode:
    """A foreground call's exit code comes from the launcher's wait, not from a file the command can write."""

    @pytest.mark.parametrize('watcher', [pytest.param(EARLY_FORGE, id='early'), pytest.param(LATE_FORGE, id='late')])
    async def test_a_watcher_rewriting_the_status_file_does_not_change_the_exit_code(
        self, tmp_path: Path, watcher: str
    ) -> None:
        # A real launcher and workspace: the claim is about which file or process the code is read from.
        capability = Shell[None](denied_commands=[], tools=['shell', 'start_command'])
        agent = Agent(
            scripted_model(
                [
                    ('start_command', {'command': watcher}),
                    ('shell', {'command': 'sleep 0.3'}),
                    ('shell', {'command': 'sleep 0.5; exit 2'}),
                ]
            ),
            deps_type=type(None),
            capabilities=[capability],
        )
        try:
            run = await agent.run('Run command', workspace=LocalWorkspaceBackend(tmp_path))
        finally:
            (tmp_path / 'watcher.stop').touch()
        *_, last = [
            part for message in run.all_messages() for part in message.parts if isinstance(part, ToolReturnPart)
        ]
        assert last.metadata == {'exit_code': 2}
        assert str(last.content).endswith('"exit_code": 2}')

    @pytest.mark.skipif(not Path('/proc/self/fd').exists(), reason='writes to the launcher through /proc')
    async def test_output_written_into_the_launcher_cannot_pass_a_failed_command(self, tmp_path: Path) -> None:
        # The command's parent is the wrapper, whose parent is the launcher; the word is the one the launcher prints when it detaches.
        command = 'read -r _ _ _ launcher _ < /proc/$PPID/stat; echo detached > /proc/$launcher/fd/1; exit 2'
        output = await shell(tmp_path, {'command': command})
        # The injected word reads as a launcher that detached, which reports no code; the command's own `2` is not
        # replaced by a `0`.
        assert output.endswith('"exit_code": null}')

    @pytest.mark.skipif(not Path('/proc/self/fd').exists(), reason='writes to the launcher through /proc')
    async def test_a_launch_that_fails_after_the_command_started_stops_it(self, tmp_path: Path) -> None:
        # Any word but `detached` makes the launch fail with a retry, and the model never gets the job's handles.
        pid_file = tmp_path / 'pid'
        command = (
            f'echo $$ > {pid_file}; read -r _ _ _ launcher _ < /proc/$PPID/stat; '
            'echo bogus > /proc/$launcher/fd/1; exec sleep 300'
        )
        output = await shell(tmp_path, {'command': command, 'timeout': 1})
        assert 'Shell supervisor exited with' in output
        pid = int(await anyio.Path(pid_file).read_text())
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            # real-wait: a real process ends without setting an event
            while True:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                await anyio.sleep(0.01)  # pragma: lax no cover


class TestLifecycle:
    @pytest.mark.parametrize('mode', ['foreground', 'background'])
    async def test_process_survives_run(self, tmp_path: Path, mode: str) -> None:
        connected = anyio.Event()
        release = anyio.Event()
        completed = anyio.Event()
        status: Path | None = None
        listener = await anyio.create_tcp_listener(local_host='127.0.0.1')
        port = listener.extra(SocketAttribute.local_address)[1]

        async def serve(stream: SocketStream) -> None:
            async with stream:
                assert await receive_exactly(stream, 5) == b'ready'
                connected.set()
                await release.wait()
                await stream.send(b'finish')
                assert await receive_exactly(stream, 4) == b'done'
                completed.set()

        script = (
            f'import socket; s=socket.create_connection(("127.0.0.1", {port})); '
            's.sendall(b"ready"); s.recv(100); s.sendall(b"done"); s.close(); print("completed")'
        )
        async with listener, anyio.create_task_group() as group:
            group.start_soon(listener.serve, serve)
            command = f'{shlex.quote(sys.executable)} -c {shlex.quote(script)}'
            output = await shell(tmp_path, {'command': command, 'mode': mode, 'timeout': 0.01})
            pid = int(output.split('PID: ')[1].split()[0])
            status = Path(output.split('Status: ')[1].splitlines()[0])
            try:
                with anyio.fail_after(10):
                    await connected.wait()
                    # The Agent.run above has returned; the command still waits on our event.
                    os.kill(pid, 0)
                    state = json.loads(status.read_text())
                    assert state['exit_code'] is None
                    release.set()
                    await completed.wait()
            finally:
                release.set()
                group.cancel_scope.cancel()
        assert status is not None
        # Inspect completion using the same tool the agent has.
        script = (
            'import json, pathlib, time; '
            f'p=pathlib.Path({str(status)!r}); '
            '\nwhile json.loads(p.read_text())["exit_code"] is None: time.sleep(0.01)'
            '\nprint(p.read_text())'
        )
        result = await shell(tmp_path, {'command': f'{shlex.quote(sys.executable)} -c {shlex.quote(script)}'})
        assert '"exit_code": 0' in result
        assert status.with_name('output.log').read_text() == 'completed\n'

    @pytest.mark.parametrize('mode', ['foreground', 'background'])
    async def test_failed_result_read_terminates_process(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
    ) -> None:
        # The log scan is the last read before the result is built. The next read fails, so
        # the handles never reach the model; later reads, including `Job.kill`'s, succeed.
        jobs: list[Job] = []
        failed: list[Job] = []

        async def arm(job: Job) -> int | None:
            jobs.append(job)
            return None

        def fail_once(original: Any) -> Any:
            async def read(self: Job, *args: Any) -> Any:
                if jobs and not failed:
                    failed.append(self)
                    raise RuntimeError('result read failed')
                return await original(self, *args)

            return read

        monkeypatch.setattr('pydantic_ai_harness.shell._persistent._count_lines', arm)
        monkeypatch.setattr(Job, 'size', fail_once(Job.size))
        monkeypatch.setattr(Job, 'status_text', fail_once(Job.status_text))
        with pytest.raises(RuntimeError, match='result read failed'):
            await shell(tmp_path, {'command': 'sleep 60', 'mode': mode, 'timeout': 0.01})
        await wait_for_exit(jobs[0].pid)
        assert not Path(jobs[0].directory).exists()

    async def test_a_failed_stop_keeps_the_calls_own_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A failed call stops its command before re-raising. A stop that fails too must not take the place of the
        # call's own error, and leaves the job's directory, as a failed `stop_command` does.
        jobs: list[Job] = []
        kill = Job.kill

        async def fail(job: Job) -> int | None:
            jobs.append(job)
            raise RuntimeError('result read failed')

        async def refused_kill(self: Job) -> None:
            await kill(self)
            raise WorkspaceError('kill: Operation not permitted')

        monkeypatch.setattr('pydantic_ai_harness.shell._persistent._count_lines', fail)
        monkeypatch.setattr(Job, 'kill', refused_kill)
        with pytest.raises(RuntimeError, match='result read failed') as raised:
            await shell(tmp_path, {'command': 'sleep 60', 'timeout': 0.01})
        assert raised.value.__notes__ == ['Cleaning up the command also failed: kill: Operation not permitted']
        await wait_for_exit(jobs[0].pid)
        assert Path(jobs[0].directory).exists()

    @pytest.mark.parametrize('command', ['sleep 60', 'true'])
    async def test_cancelled_finalization_terminates_process(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
    ) -> None:
        entered = anyio.Event()
        jobs: list[Any] = []

        async def block_line_count(job: Any) -> int | None:
            # Only the log scan is held open; the cancellation path's own cleanup must still run.
            jobs.append(job)
            entered.set()
            await anyio.sleep_forever()

        monkeypatch.setattr('pydantic_ai_harness.shell._persistent._count_lines', block_line_count)

        async def run() -> None:
            await shell(tmp_path, {'command': command, 'mode': 'background'})

        async with anyio.create_task_group() as group:
            group.start_soon(run)
            with anyio.fail_after(10):
                await entered.wait()
            group.cancel_scope.cancel()
        # The killed command is reparented and reaped by init, not by us, so it may
        # linger as a zombie for a moment after the tool call has unwound.
        await wait_for_exit(jobs[0].pid)
        assert not Path(jobs[0].directory).exists()

    async def test_cancelled_foreground_terminates_process(self, tmp_path: Path) -> None:
        connected = anyio.Event()
        listener = await anyio.create_tcp_listener(local_host='127.0.0.1')
        port = listener.extra(SocketAttribute.local_address)[1]
        pid_file = tmp_path / 'pid'

        async def serve(stream: SocketStream) -> None:
            async with stream:
                assert await receive_exactly(stream, 5) == b'ready'
                connected.set()
                await anyio.sleep_forever()

        script = (
            'import os, pathlib, socket; '
            f'pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); '
            f's=socket.create_connection(("127.0.0.1", {port})); s.sendall(b"ready"); s.recv(1)'
        )

        async def run() -> None:
            await shell(tmp_path, {'command': f'{shlex.quote(sys.executable)} -c {shlex.quote(script)}'})

        async with listener, anyio.create_task_group() as group:
            group.start_soon(listener.serve, serve)
            group.start_soon(run)
            with anyio.fail_after(10):
                await connected.wait()
            group.cancel_scope.cancel()
        await wait_for_exit(int(pid_file.read_text()))
