"""Ctrl+X after Esc names the background work still running, and a second Ctrl+X stops it.

Not VCR tests: local `FunctionModel` turns driven through the real terminal's keys, with no provider request.
"""

from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import anyio
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.text import Text

from pydantic_ai import Agent, ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.workspaces import WorkspaceError
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import BackgroundWork, Plugin
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness.shell._context import fake_job
from tests.pax.surface_terminal import SurfaceTerminal
from tests.pax.test_tasks import task
from tests.pax.test_timers import _timers_plugin, _wait_until_idle  # pyright: ignore[reportPrivateUsage]


class _BrokenWork(Plugin):
    def background_work(self) -> Sequence[BackgroundWork]:
        raise ValueError('no listing')


class _FileWatches(Plugin):
    watched = ('src', 'docs')

    def background_work(self) -> Sequence[BackgroundWork]:
        return [
            BackgroundWork(id=path, kind='file watch', plural='file watches', name=path, stop=partial(self._stop, path))
            for path in self.watched
        ]

    async def _stop(self, path: str) -> None:
        self.watched = tuple(other for other in self.watched if other != path)


@asynccontextmanager
async def _interrupted(
    tmp_path: Path, start: Callable[[SessionRuntime[None, str]], None], *plugins: PluginSettings
) -> AsyncGenerator[tuple[SessionRuntime[None, str], LivePrompt, list[str]]]:
    """A session whose first turn moved a tool call to the background and called `start`, then was stopped with Esc.

    Yields it with a log of its model requests and of the tool call's end.
    """
    streaming = anyio.Event()
    calling = anyio.Event()
    log: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        log.append('request')
        if len(log) == 1:
            yield {0: DeltaToolCall(name='slow_tool', json_args='{}', tool_call_id='slow')}
            return
        yield 'working'
        if len(log) == 2:
            start(shell)
            streaming.set()
            await anyio.sleep_forever()

    agent = Agent(FunctionModel(stream_function=stream), deps_type=type(None))

    @agent.tool_plain
    async def slow_tool() -> None:
        calling.set()
        try:
            await anyio.sleep_forever()
        finally:
            log.append('tool stopped')

    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=SurfaceTerminal(width=300, height=24), force_terminal=True, width=300, height=24),
        settings=Settings(model=None, permissions='full', code_mode=False),
        store=SettingsStore(tmp_path / 'settings.db'),
        builtin_plugins=plugins,
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    assert shell.terminal is not None
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        async with shell.process, anyio.create_task_group() as group:
            await shell.loader.load_all()
            group.start_soon(shell.terminal.drive, shell)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                shell.send_input('start')
                await calling.wait()
                live = shell.terminal.editor
                assert live is not None
                live.feed('ctrl-b')
                await streaming.wait()
                # Before Esc, Ctrl+X offers and stops nothing: each test checks after Esc that all of it still runs.
                for _ in range(2):
                    live.feed('ctrl-x')
                    assert live.notice == ''
                live.feed('escape')
                await _wait_until_idle(shell)
                yield shell, live, log
                shell.send_input('/exit')
    await shell.close('exit')


def _transcript(live: LivePrompt) -> str:
    transcript = live.output.transcript
    rows = (row for item in transcript.ids() for row in transcript.rows(item, width=300))
    return '\n'.join(Text.from_ansi(row).plain for row in rows)


async def _until(done: Callable[[], bool]) -> None:
    while not done():
        await anyio.lowlevel.checkpoint()


async def test_ctrl_x_twice_after_esc_stops_what_the_first_named(tmp_path: Path) -> None:
    killed = anyio.Event()

    async def status() -> tuple[bool, int | None]:
        return (False, 143) if killed.is_set() else (True, None)

    async def kill() -> None:
        killed.set()

    child = task(task_id='a' * 32)

    def start(shell: SessionRuntime[None, str]) -> None:
        cid = shell.session.summary.id
        child.conversation_id, child.background = cid, True
        shell.tasks.owner.records[child.id] = child
        shell.shell_jobs.on_job_started(fake_job(conversation_id=cid, status=status, kill=kill))
        _timers_plugin(shell).timers.schedule(prompt='check CI ' * 10, delay_seconds=1000, conversation_id=cid)

    timers = PluginSettings(id='timers', factory='pydantic_ai_pax.builtin_plugins.timers')
    async with _interrupted(tmp_path, start, timers) as (shell, live, log):
        cid = shell.session.summary.id
        named = (
            '1 background task (worker aaaaaaaa), 1 tool call (slow_tool), 1 shell job (echo hi), '
            '1 timer (check CI check CI check CI check CI c...)'
        )
        assert f'Still running in background: {named}. Ctrl+X stops all of it.' in _transcript(live)

        live.feed('ctrl-x')
        assert live.notice == f'Ctrl+X again stops {named}.'
        # Not named, so not stopped.
        registry = _timers_plugin(shell).timers
        later = registry.schedule(prompt='later', delay_seconds=1000, conversation_id=cid)
        live.feed('ctrl-x')
        assert live.notice == 'Stopping background work...'
        await _until(lambda: f'Stopped {named}.' in _transcript(live))

        assert (child.status, child.outcome, child.user_stopped) == ('finished', 'cancelled', True)
        assert killed.is_set()
        assert not shell.shell_jobs.running(cid)
        assert registry.list_timers(conversation_id=cid) == (later,)
        # The model hears of the stopped task and job in the next turn, which waits for the user.
        assert 'background task results, background shell output. Enter continues.' in live.notice
        assert log == ['request', 'request', 'tool stopped']

        live.feed('ctrl-x')
        registry.cancel(later.id, conversation_id=cid)
        live.feed('ctrl-x')
        assert live.notice == ''
        live.feed('ctrl-x')
        assert live.notice == ''


async def test_work_that_fails_to_stop_is_reported_and_a_prompt_can_go_on_meanwhile(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    release = anyio.Event()
    attempts: list[str] = []

    async def status() -> tuple[bool, int | None]:
        return True, None

    async def kill() -> None:
        attempts.append('kill')
        if len(attempts) == 2:
            await release.wait()
        raise WorkspaceError('sandbox is\x1b]52;c;aGk=\x07 gone')

    def start(shell: SessionRuntime[None, str]) -> None:
        shell.shell_jobs.on_job_started(fake_job(conversation_id=shell.session.summary.id, status=status, kill=kill))

    broken = PluginSettings(id='broken', factory=f'{__name__}:{_BrokenWork.__name__}')
    watches = PluginSettings(id='watches', factory=f'{__name__}:{_FileWatches.__name__}')
    async with _interrupted(tmp_path, start, broken, watches) as (shell, live, log):
        assert 'Plugin broken failed to list its background work' in caplog.text
        shell.console.width = 60
        live.feed('ctrl-x')
        assert live.notice == 'Ctrl+X again stops 1 tool call, 1 shell job, 2 file watches.'
        shell.console.width = 300
        live.feed('ctrl-x')
        await _until(lambda: 'Could not stop shell job echo hi: ' in _transcript(live))
        assert 'Stopped 1 tool call (slow_tool), 2 file watches (src, docs).' in _transcript(live)
        assert log.count('tool stopped') == 1

        live.feed('ctrl-x')
        assert live.notice == 'Ctrl+X again stops 1 shell job (echo hi).'
        live.feed('ctrl-x')
        shell.send_input('go on')
        await _until(lambda: log.count('request') == 3)
        await _wait_until_idle(shell)
        release.set()
        await _until(lambda: _transcript(live).count('Could not stop shell job echo hi: ') == 2)
        # Escaped, so a sandbox's error text can't drive the terminal.
        assert ']52;c;aGk=' in _transcript(live)
        assert _transcript(live).count('Stopped ') == 1
        assert live.notice == ''
