"""Live background-command footer counting, ownership isolation, descendants, and observation lifecycle."""

from __future__ import annotations

import contextlib
import io
import json
import os
import signal
from collections.abc import AsyncIterable, AsyncIterator, Mapping
from pathlib import Path

import anyio
import pytest
from rich.console import Console
from rich.text import Text

from pydantic_ai import Agent, AgentStreamEvent, RunContext
from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import (
    CommandResult,
    LocalWorkspaceBackend,
    Workspace,
    WorkspaceCommand,
    WorkspaceError,
    WorkspaceRef,
)
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.shell import CommandFinishedEvent, CommandHandle, CommandStatus, Shell
from pydantic_ai_harness.sub_agents import DelegationTask, DelegationTaskEvent, TaskProgressEvent
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.config import DEFAULT_FOOTER_FIELDS, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import TurnStart
from pydantic_ai_pax.runtime.background_commands import (
    BackgroundCommandObserver,
    BackgroundCommandStore,
)
from pydantic_ai_pax.runtime.process import ClaiProcess
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.tasks import TaskRouter
from pydantic_ai_pax.ui.menus.footer_menu import FOOTER_SETTING, FooterSource
from pydantic_ai_pax.ui.rendering.status import BackgroundCommandCounts
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.conftest import no_leaked_tasks
from tests.harness.shell.test_persistent import wait_for_exit
from tests.pax.dialog_script import Pick, ScriptedDialogs
from tests.pax.test_live_prompt import editor

pytestmark = [pytest.mark.skipif(os.name == 'nt', reason='POSIX shell commands and process groups')]


async def _kill_job_dir(directory: str | Path, *, sig: signal.Signals = signal.SIGKILL) -> None:
    pid_s, pgid_s = (Path(directory) / 'handle').read_text(encoding='utf-8').split()
    pid = int(pid_s)
    pgid = int(pgid_s) if pgid_s.isdigit() else pid
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, sig)
    await wait_for_exit(pid)


def _shell_call_model(calls: list[dict[str, object]]) -> FunctionModel:
    """Emit each `shell` tool call in `calls` once, then finish with `'done'`."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        done = sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
        if done >= len(calls):
            yield 'done'
            return
        yield {0: DeltaToolCall(name='shell', json_args=json.dumps(calls[done]), tool_call_id=f'call-{done}')}

    return FunctionModel(stream_function=stream)


class _ControllableWorkspace(LocalWorkspaceBackend):
    """Counts workspace calls and lets tests inject probe failures or block probes on demand."""

    def __init__(self, working_dir: Path) -> None:
        super().__init__(working_dir)
        self.fail_probe = False
        self.read_calls = 0
        self.run_calls = 0
        self.probe_started: anyio.Event | None = None
        self.release_probe: anyio.Event | None = None

    async def read_bytes(self, path: str) -> bytes:
        self.read_calls += 1
        if self.fail_probe and Path(path).name == 'status.json':
            raise WorkspaceError('workspace unreachable')
        return await super().read_bytes(path)

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        self.run_calls += 1
        if self.probe_started is not None:
            self.probe_started.set()
        if self.release_probe is not None:
            await self.release_probe.wait()
        return await super().run(command, shell=shell, env=env, timeout=timeout)


async def _launch_detached(workspace: Workspace, command: str) -> tuple[Path, CommandFinishedEvent]:
    captured: list[CommandFinishedEvent] = []

    async def capture(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            if isinstance(event, CommandFinishedEvent):
                captured.append(event)

    agent = Agent(
        _shell_call_model([{'command': command, 'mode': 'background'}]),
        capabilities=[Shell(denied_commands=[], allow_interactive=True, tools=['shell'])],
    )
    await agent.run('go', workspace=workspace.backend, event_stream_handler=capture)
    assert len(captured) == 1
    event = captured[0]
    return Path(event.status_path).parent, event


async def test_counts_unique_logical_jobs_for_background_and_foreground_timeouts(tmp_path: Path) -> None:
    work = tmp_path / 'work'
    work.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    model = _shell_call_model(
        [
            # Foreground command that finishes cleanly -> must not be counted.
            {'command': 'echo fast', 'mode': 'foreground'},
            # Background command spawning multiple OS children -> counts as 1 logical job.
            {'command': 'sleep 60 & sleep 60 & wait', 'mode': 'background'},
            # Foreground command that times out -> survives tool wait, counts as 2nd logical job.
            {'command': 'sleep 60', 'mode': 'foreground', 'timeout': 0.1},
        ]
    )
    shell = create_shell(
        Agent(model),
        deps=None,
        plugins=[Shell(denied_commands=[], allow_interactive=True, tools=['shell'])],
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None, footer_fields=['activity', 'background_commands']),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=work,
        headless=True,
        load_plugins=False,
    )
    job_dirs: list[str] = []
    try:
        # Headless `run_turn` outside `opened()` records surviving jobs without blocking on liveness probes.
        result = await shell.run_turn(TurnStart(text='run commands'), headless=True)
        assert result.outcome == 'completed', result.error
        assert shell.background_commands.counts() == BackgroundCommandCounts(running=0, unknown=2)
        assert shell.status.text() == 'ready | bg cmds: 2?'

        assert await shell.background_commands.refresh() == BackgroundCommandCounts(running=2)
        assert shell.status.text() == 'ready | bg cmds: 2'
        cid = shell.session.summary.id
        statuses = shell.process.background_commands.statuses(cid)
        assert len(statuses) == 2
        assert all(status == CommandStatus(state='running') for status in statuses.values())
        job_dirs = [directory for _, directory in statuses]

        # Cleanly stop one job -> count drops to 1; abruptly SIGKILL the other -> count drops to 0 and entries are released.
        await _kill_job_dir(job_dirs[0], sig=signal.SIGTERM)
        await shell.background_commands.refresh()
        assert shell.status.text() == 'ready | bg cmds: 1'
        assert len(shell.process.background_commands.statuses(cid)) == 1

        await _kill_job_dir(job_dirs[1])
        await shell.background_commands.refresh()
        assert shell.status.text() == 'ready'
        assert shell.process.background_commands.statuses(cid) == {}
    finally:
        for directory in job_dirs:
            await _kill_job_dir(directory)
        await shell.close('exit')


async def test_missing_exit_code_does_not_assume_liveness_and_failed_probe_stays_unknown(tmp_path: Path) -> None:
    backend = _ControllableWorkspace(tmp_path)
    workspace = Workspace(backend)
    store = BackgroundCommandStore()
    changes: list[BackgroundCommandCounts] = []
    observer = BackgroundCommandObserver(
        store=store,
        conversation_id=lambda: 'conv-1',
        on_change=lambda: changes.append(observer.counts()),
    )

    job1, event1 = await _launch_detached(workspace, 'sleep 60')
    job2, event2 = await _launch_detached(workspace, 'sleep 60')
    try:
        # Before probing, CommandFinishedEvent(exit_code=None) must read as unknown, not running or zero.
        assert store.record('conv-1', workspace, event1) is True
        assert observer.counts() == BackgroundCommandCounts(running=0, unknown=1)
        assert changes == [BackgroundCommandCounts(running=0, unknown=1)]

        # Rendering reads cached counts without invoking workspace I/O.
        reads_before, runs_before = backend.read_calls, backend.run_calls
        assert observer.counts() == BackgroundCommandCounts(running=0, unknown=1)
        assert (backend.read_calls, backend.run_calls) == (reads_before, runs_before)

        # Refresh verifies liveness -> transitions unknown -> running.
        assert await observer.refresh() == BackgroundCommandCounts(running=1, unknown=0)
        assert changes[-1] == BackgroundCommandCounts(running=1, unknown=0)

        # Failed probe on a running job must turn into unknown, never false zero or confirmed death.
        backend.fail_probe = True
        assert await observer.refresh() == BackgroundCommandCounts(running=0, unknown=1)
        assert workspace.ref is not None
        key1 = (workspace.ref, CommandHandle.from_event(workspace, event1).directory)
        assert store.statuses('conv-1')[key1] == CommandStatus(state='unknown')

        # Recovery restores running count; second job with failed probe yields mixed (running=1, unknown=1).
        backend.fail_probe = False
        assert await observer.refresh() == BackgroundCommandCounts(running=1, unknown=0)
        store.record('conv-1', workspace, event2)
        assert observer.counts() == BackgroundCommandCounts(running=1, unknown=1)
        assert await observer.refresh() == BackgroundCommandCounts(running=2, unknown=0)
    finally:
        observer.close()
        await _kill_job_dir(job1)
        await _kill_job_dir(job2)


async def test_descendant_tasks_are_included_and_sessions_sharing_directory_are_isolated(tmp_path: Path) -> None:
    work = tmp_path / 'shared'
    work.mkdir()
    store_db = SettingsStore(tmp_path / 'config.db')
    process = ClaiProcess[None].open(store_db)

    async def delegate_and_bg(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        first = messages[0]
        assert isinstance(first, ModelRequest)
        prompt = next(part.content for part in first.parts if isinstance(part, UserPromptPart))
        returns = sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
        if prompt == 'start child bg':
            if returns == 0:
                yield {
                    0: DeltaToolCall(
                        name='shell',
                        json_args=json.dumps({'command': 'sleep 60', 'mode': 'background'}),
                        tool_call_id='child-sh',
                    )
                }
                return
            yield 'child done'
            return
        if returns == 0:
            yield {
                0: DeltaToolCall(
                    name='delegate_task',
                    json_args=json.dumps({'agent_name': 'self', 'task': 'start child bg'}),
                    tool_call_id='del-1',
                )
            }
            return
        yield 'parent done'

    shell_a = create_shell(
        create_stock_agent(FunctionModel(stream_function=delegate_and_bg)),
        deps=None,
        plugins=[Coder(repo_context=False)],
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None, footer_fields=['activity', 'background_commands']),
        store=None,
        process=process,
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=work,
        headless=True,
        load_plugins=False,
    )
    shell_b = create_shell(
        Agent(TestModel(custom_output_text='hi')),
        deps=None,
        plugins=[],
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None, footer_fields=['activity', 'background_commands']),
        store=None,
        process=process,
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=work,
        headless=True,
        load_plugins=False,
    )

    unrelated_workspace = Workspace(LocalWorkspaceBackend(work))
    unrelated_job, _ = await _launch_detached(unrelated_workspace, 'sleep 60')
    child_dirs: list[str] = []
    try:
        async with shell_a.tasks.router.opened(view=shell_a.tasks):
            shell_a.session.delegations = shell_a.tasks.owner
            result = await shell_a.run_turn(TurnStart(text='delegate'))
            assert result.outcome == 'completed', result.error
        await shell_a.background_commands.refresh()

        # Owned descendant command is counted in shell_a, excluded from shell_b, and unrelated job is ignored by both.
        assert shell_a.status.text() == 'ready | bg cmds: 1'
        assert shell_b.status.text() == 'ready'

        conv_a = shell_a.session.summary.id
        child_dirs = [directory for _, directory in process.background_commands.statuses(conv_a)]
        assert len(child_dirs) == 1
        child_handle = CommandHandle(
            workspace=unrelated_workspace, status_path=str(Path(child_dirs[0]) / 'status.json')
        )

        # Conversation switch (/clear) hides conv_a's job without killing it; resuming conv_a restores it.
        await shell_a.session.clear()
        assert shell_a.status.text() == 'ready'
        assert await child_handle.status() == CommandStatus(state='running')

        await shell_a.session.resume(conv_a)
        assert await shell_a.background_commands.refresh() == BackgroundCommandCounts(running=1)
        assert shell_a.status.text() == 'ready | bg cmds: 1'

        # Deleting conv_a drops its tracked entries and workspace handles without killing the detached job.
        await shell_a.session.deleted(conv_a)
        assert process.background_commands.statuses(conv_a) == {}
        assert shell_a.status.text() == 'ready'
        assert await child_handle.status() == CommandStatus(state='running')
    finally:
        shell_a.session.delegations = None
        await _kill_job_dir(unrelated_job)
        for directory in child_dirs:
            await _kill_job_dir(directory)
        await shell_a.close('exit')
        await shell_b.close('exit')


async def test_replay_deduplication_stale_probe_guard_and_forwarded_events(tmp_path: Path) -> None:
    class _ReflessWorkspace(LocalWorkspaceBackend):
        @property
        def ref(self) -> WorkspaceRef | None:  # pyright: ignore[reportIncompatibleMethodOverride]
            return None

    backend = _ControllableWorkspace(tmp_path)
    workspace = Workspace(backend)
    store = BackgroundCommandStore()
    observer = BackgroundCommandObserver(store=store, conversation_id=lambda: 'conv-1')
    job, event = await _launch_detached(workspace, 'sleep 60')
    job2, event2 = await _launch_detached(workspace, 'sleep 60')
    try:
        # Events without a workspace or from a workspace with no WorkspaceRef are skipped safely.
        assert store.record('conv-none', None, event) is False
        assert store.record('conv-1', Workspace(_ReflessWorkspace(tmp_path)), event) is False

        # Recording the same logical job twice (same workspace, fresh workspace, and via TaskProgressEvent) deduplicates.
        store.record('conv-1', workspace, event)
        assert await observer.refresh() == BackgroundCommandCounts(running=1)
        store.record('conv-1', workspace, event)
        fresh = Workspace(LocalWorkspaceBackend(tmp_path))
        store.record('conv-1', fresh, event)
        # Even after a conversation recorded a workspace, workspace=None must never guess or attribute across workspaces.
        assert store.record('conv-1', None, event) is False
        assert await observer.refresh() == BackgroundCommandCounts(running=1)
        assert len(store.statuses('conv-1')) == 1

        # Forwarded TaskProgressEvent unwraps cleanly via TaskRouter.observe too.
        record = DelegationTask(id='t1', conversation_id='conv-1', agent_name='self', prompt='p', status='running')
        router = TaskRouter(directory=None, on_shell_command=store.record)
        await router.observe(
            DelegationTaskEvent(
                task=record,
                event=TaskProgressEvent(task_id='t1', agent_name='self', event=event),
                workspace=workspace,
            )
        )
        assert len(store.statuses('conv-1')) == 1

        # Finishing one of two jobs keeps the other tracked; finishing the last drops the conversation entry.
        store.record('conv-1', workspace, event2)
        finished2 = CommandFinishedEvent(
            pid=event2.pid,
            output_path=event2.output_path,
            status_path=event2.status_path,
            exit_code=0,
            truncated=False,
        )
        assert store.record('conv-1', workspace, finished2) is False
        assert len(store.statuses('conv-1')) == 1

        # If CommandFinishedEvent(exit_code=0) arrives mid-probe, the stale probe result cannot resurrect the job.
        backend.probe_started = anyio.Event()
        backend.release_probe = anyio.Event()
        finished_event = CommandFinishedEvent(
            pid=event.pid,
            output_path=event.output_path,
            status_path=event.status_path,
            exit_code=0,
            truncated=False,
        )
        store.record('conv-1', workspace, event)
        async with anyio.create_task_group() as group:
            group.start_soon(observer.refresh)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await backend.probe_started.wait()
            store.record('conv-1', workspace, finished_event)
            assert observer.counts() == BackgroundCommandCounts(running=0, unknown=0)
            backend.release_probe.set()
        assert observer.counts() == BackgroundCommandCounts(running=0, unknown=0)
        assert store.statuses('conv-1') == {}

        # Dropping a conversation mid-probe also discards the stale probe result.
        backend.probe_started = anyio.Event()
        backend.release_probe = anyio.Event()
        store.record('conv-1', workspace, event)
        async with anyio.create_task_group() as group:
            group.start_soon(observer.refresh)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await backend.probe_started.wait()
            store.drop('conv-1')
            store.drop('conv-missing')
            backend.release_probe.set()
        assert store.statuses('conv-1') == {}

        # Untracked finished events, empty lookups, idempotent join/close, and repeated finished replays are safe no-ops.
        assert store.statuses('conv-empty') == {}
        assert await BackgroundCommandObserver(store=store, conversation_id=lambda: 'conv-empty').refresh() == (
            BackgroundCommandCounts()
        )
        observer.join()
        assert store.record('conv-1', workspace, finished_event) is False
        assert (
            store.record(
                'conv-untracked',
                workspace,
                CommandFinishedEvent(
                    pid=1,
                    output_path=str(tmp_path / f'.pydantic-ai-harness/shell/{"a" * 32}/output.log'),
                    status_path=str(tmp_path / f'.pydantic-ai-harness/shell/{"a" * 32}/status.json'),
                    exit_code=0,
                    truncated=False,
                ),
            )
            is False
        )
    finally:
        observer.close()
        observer.close()
        await _kill_job_dir(job)
        await _kill_job_dir(job2)


async def test_background_observer_refreshes_outside_rendering_and_stops_without_killing_jobs(tmp_path: Path) -> None:
    backend = _ControllableWorkspace(tmp_path)
    workspace = Workspace(backend)
    store = BackgroundCommandStore()
    enabled = [True]
    observed_running = anyio.Event()
    observed_stopped = anyio.Event()

    def on_change() -> None:
        counts = observer.counts()
        if counts == BackgroundCommandCounts(running=1):
            observed_running.set()
        elif observed_running.is_set() and counts == BackgroundCommandCounts():
            observed_stopped.set()

    observer = BackgroundCommandObserver(
        store=store,
        conversation_id=lambda: 'conv-1',
        enabled=lambda: enabled[0],
        on_change=on_change,
        poll_interval=0.05,
    )
    job, event = await _launch_detached(workspace, 'sleep 60')
    try:
        with no_leaked_tasks():
            async with observer.opened():
                assert observer.running is True
                # Let `_watch` enter its idle wait, then verify recording an event wakes it immediately.
                await anyio.lowlevel.checkpoint()
                store.record('conv-1', workspace, event)
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await observed_running.wait()
                assert observer.counts() == BackgroundCommandCounts(running=1)

                # Hiding the field pauses polling; exiting `opened()` while running stops observation without killing the job.
                reads_before, runs_before = backend.read_calls, backend.run_calls
                probed_while_hidden = anyio.Event()
                backend.probe_started = probed_while_hidden
                enabled[0] = False
                observer.wake()
                with anyio.move_on_after(observer.poll_interval * 3):
                    await probed_while_hidden.wait()
                backend.probe_started = None
                assert (backend.read_calls, backend.run_calls) == (reads_before, runs_before)
                assert observer.counts() == BackgroundCommandCounts(running=1)

                # Exit `opened()` while the job is STILL running: observation stops without killing the job!
            assert observer.running is False
        assert await CommandHandle.from_event(workspace, event).status() == CommandStatus(state='running')

        # Re-open observer with field enabled, kill job with SIGKILL, verify periodic poll detects abrupt loss.
        enabled[0] = True
        with no_leaked_tasks():
            async with observer.opened():
                await _kill_job_dir(job)
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await observed_stopped.wait()
                assert observer.counts() == BackgroundCommandCounts()
    finally:
        observer.close()
        observer.close()
        await _kill_job_dir(job)


async def test_footer_menu_visibility_ordering_and_layout_reset(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=[],
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        headless=True,
        load_plugins=False,
    )
    try:
        assert 'background_commands' in DEFAULT_FOOTER_FIELDS
        source = FooterSource(shell.context)
        # Hide background_commands via footer menu.
        await source.configure('background_commands', ScriptedDialogs([Pick(value='toggle')]))
        assert 'background_commands' not in shell.context.settings.footer_fields
        # Show it again and move it earlier before activity.
        await source.configure('background_commands', ScriptedDialogs([Pick(value='toggle')]))
        assert 'background_commands' in shell.context.settings.footer_fields
        await source.configure('background_commands', ScriptedDialogs([Pick(value='earlier')]))
        fields = shell.context.settings.footer_fields
        assert fields.index('background_commands') < fields.index('activity')
        # Reset layout restores default order.
        await source.reset_layout(ScriptedDialogs([]))
        assert shell.context.settings.footer_fields == list(DEFAULT_FOOTER_FIELDS)
        assert FOOTER_SETTING not in shell.context.store.overrides()

        # With a live editor bound, background command changes repaint the footer frame directly.
        shell.context.set_setting([FOOTER_SETTING, '["activity", "background_commands"]'])
        workspace = Workspace(LocalWorkspaceBackend(tmp_path))
        job, event = await _launch_detached(workspace, 'sleep 60')
        try:
            async with editor(toolbar=shell.status.toolbar) as (live, _, _):
                shell.editor = live
                shell.process.background_commands.record(shell.session.summary.id, workspace, event)
                await shell.background_commands.refresh()
                assert 'bg cmds: 1' in Text.from_ansi(live.frame()[-1]).plain
                shell.editor = None
        finally:
            await _kill_job_dir(job)
    finally:
        await shell.close('exit')


async def test_rejects_status_paths_outside_workspace_shell_directory(tmp_path: Path) -> None:
    store = BackgroundCommandStore()
    work = tmp_path / 'work'
    work.mkdir()
    other = tmp_path / 'other'
    other.mkdir()
    backend = _ControllableWorkspace(work)
    workspace = Workspace(backend)

    job_id = 'a' * 32

    def _event(status_path: str) -> CommandFinishedEvent:
        return CommandFinishedEvent(
            pid=1, output_path='out.log', status_path=status_path, exit_code=None, truncated=False
        )

    # Reject relative paths, traversal, non-shell paths, invalid/NUL job IDs, UNC-like paths, and other workspaces.
    for bad_path in (
        f'.pydantic-ai-harness/shell/{job_id}/status.json',
        str(work / 'status.json'),
        str(work / f'.pydantic-ai-harness/shell/{job_id}/other.json'),
        str(work / '.pydantic-ai-harness/shell/../../etc/status.json'),
        str(work / f'.pydantic-ai-harness/shell/{job_id}/nested/status.json'),
        str(work / '.pydantic-ai-harness/shell/not-a-job-id/status.json'),
        str(work / f'.pydantic-ai-harness/shell/{"a" * 16}\x00{"a" * 15}/status.json'),
        str(other / f'.pydantic-ai-harness/shell/{job_id}/status.json'),
        f'//evil/share/.pydantic-ai-harness/shell/{job_id}/status.json',
    ):
        assert store.record('conv-1', workspace, _event(bad_path)) is False

    # Forwarded remote-style TaskProgressEvent through TaskRouter.observe with an out-of-workspace path is ignored.
    router = TaskRouter(directory=None, on_shell_command=store.record)
    record = DelegationTask(id='t-bad', conversation_id='conv-1', agent_name='remote', prompt='p', status='running')
    await router.observe(
        DelegationTaskEvent(
            task=record,
            event=TaskProgressEvent(
                task_id='t-bad',
                agent_name='remote',
                event=_event(str(other / f'.pydantic-ai-harness/shell/{job_id}/status.json')),
            ),
            workspace=workspace,
        )
    )
    assert store.counts('conv-1') == BackgroundCommandCounts()
    assert (backend.read_calls, backend.run_calls) == (0, 0)

    # Windows workspace rejects UNC, drive-relative, and cross-workspace paths, while accepting its own shell dir.
    class _WindowsStub(LocalWorkspaceBackend):
        workspace_platform = 'windows'

        @property
        def ref(self) -> WorkspaceRef:
            return WorkspaceRef(provider='windows', id='C:\\work')

    win_ws = Workspace(_WindowsStub(work))
    for bad_win in (
        f'\\\\evil\\share\\.pydantic-ai-harness\\shell\\{job_id}\\status.json',
        f'\\work\\.pydantic-ai-harness\\shell\\{job_id}\\status.json',
        f'C:\\other\\.pydantic-ai-harness\\shell\\{job_id}\\status.json',
    ):
        assert store.record('conv-win', win_ws, _event(bad_win)) is False
    assert store.record('conv-win', win_ws, _event(f'C:\\work\\.pydantic-ai-harness\\shell\\{job_id}\\status.json'))

    # Non-host workspace ref (e.g. container) accepts canonical `.pydantic-ai-harness/shell/<id>/status.json`.
    class _RemoteStub(LocalWorkspaceBackend):
        @property
        def ref(self) -> WorkspaceRef:
            return WorkspaceRef(provider='docker', id='container-1')

    remote_ws = Workspace(_RemoteStub(work))
    assert (
        store.record('conv-remote', remote_ws, _event(f'/workspace/.pydantic-ai-harness/shell/{job_id}/status.json'))
        is True
    )
    assert store.record('conv-remote', remote_ws, _event('/etc/status.json')) is False
    assert (
        store.record('conv-remote', remote_ws, _event(f'/work\x00/.pydantic-ai-harness/shell/{job_id}/status.json'))
        is False
    )


async def test_observer_contains_backend_exceptions_and_caps_probe_concurrency(tmp_path: Path) -> None:
    class _ProviderRateLimit(Exception):
        pass

    class _RateLimitedBackend(LocalWorkspaceBackend):
        async def read_bytes(self, path: str) -> bytes:
            raise _ProviderRateLimit('429')

    store = BackgroundCommandStore()
    observer = BackgroundCommandObserver(store=store, conversation_id=lambda: 'conv-1')
    workspace = Workspace(_RateLimitedBackend(tmp_path))
    event = CommandFinishedEvent(
        pid=1,
        output_path=str(tmp_path / f'.pydantic-ai-harness/shell/{"a" * 32}/output.log'),
        status_path=str(tmp_path / f'.pydantic-ai-harness/shell/{"a" * 32}/status.json'),
        exit_code=None,
        truncated=False,
    )
    try:
        assert store.record('conv-1', workspace, event) is True
        assert await observer.refresh() == BackgroundCommandCounts(unknown=1)
    finally:
        observer.close()

    # Probe concurrency is capped by `max_concurrent_probes` across many active jobs.
    cap = 2
    active = 0
    peak = 0
    reached_cap = anyio.Event()
    release = anyio.Event()

    class _CappedBackend(LocalWorkspaceBackend):
        async def read_bytes(self, path: str) -> bytes:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            if active == cap:
                reached_cap.set()
            try:
                await release.wait()
                return b'{"pid": 1, "exit_code": 0}'
            finally:
                active -= 1

    cap_store = BackgroundCommandStore()
    cap_observer = BackgroundCommandObserver(
        store=cap_store, conversation_id=lambda: 'conv-cap', max_concurrent_probes=cap
    )
    cap_ws = Workspace(_CappedBackend(tmp_path))
    for i in range(5):
        jid = f'{i:032x}'
        cap_store.record(
            'conv-cap',
            cap_ws,
            CommandFinishedEvent(
                pid=i + 1,
                output_path=str(tmp_path / f'.pydantic-ai-harness/shell/{jid}/output.log'),
                status_path=str(tmp_path / f'.pydantic-ai-harness/shell/{jid}/status.json'),
                exit_code=None,
                truncated=False,
            ),
        )
    try:
        async with anyio.create_task_group() as group:
            group.start_soon(cap_observer.refresh)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await reached_cap.wait()
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            assert peak == cap
            release.set()
        assert peak == cap
        assert cap_observer.counts() == BackgroundCommandCounts()
    finally:
        cap_observer.close()


async def test_opened_unwraps_a_single_body_exception() -> None:
    """`opened()` propagates a body error directly instead of wrapping it in an `ExceptionGroup`."""
    store = BackgroundCommandStore()
    observer = BackgroundCommandObserver(store=store, conversation_id=lambda: 'conv-err')
    try:
        with pytest.raises(RuntimeError, match='body failed'):
            async with observer.opened():
                assert observer.running is True
                raise RuntimeError('body failed')
        assert observer.running is False
    finally:
        observer.close()
