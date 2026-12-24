"""Ctrl+X after Esc names the background work still running, and a second Ctrl+X stops it.

Not VCR tests: local `FunctionModel` turns driven through the real terminal's keys, with no provider request.
"""

from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import anyio
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.text import Text

from pydantic_ai import Agent, ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.workspaces import WorkspaceError
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import BackgroundWork, Plugin
from pydantic_ai_pax.runtime.session_runtime import (
    SessionRuntime,
    _name_work,  # pyright: ignore[reportPrivateUsage]
    create_shell,
)
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness.shell._context import fake_job
from tests.pax.surface_terminal import SurfaceTerminal
from tests.pax.test_tasks import task
from tests.pax.test_timers import _timers_plugin, _wait_until_idle  # pyright: ignore[reportPrivateUsage]


class _BrokenWork(Plugin):
    def background_work(self) -> Sequence[BackgroundWork]:
        raise ValueError('no listing')


@asynccontextmanager
async def _interrupted(
    tmp_path: Path, start: Callable[[SessionRuntime[None, str]], None], *plugins: PluginSettings
) -> AsyncGenerator[tuple[SessionRuntime[None, str], LivePrompt, list[str]]]:
    """A session whose first turn called `start`, then was stopped with Esc; yields it with its prompts so far."""
    streaming = anyio.Event()
    prompts: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        prompts.append('turn')
        yield 'working'
        if len(prompts) == 1:
            start(shell)
            streaming.set()
            await anyio.sleep_forever()

    shell = create_shell(
        Agent(FunctionModel(stream_function=stream), deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=SurfaceTerminal(width=300, height=24), force_terminal=True, width=300, height=24),
        settings=Settings(model=None),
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
                await streaming.wait()
                live = shell.terminal.editor
                assert live is not None
                live.feed('escape')
                await _wait_until_idle(shell)
                yield shell, live, prompts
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
    async with _interrupted(tmp_path, start, timers) as (shell, live, prompts):
        cid = shell.session.summary.id
        named = (
            '1 background task (worker aaaaaaaa), 1 shell job (echo hi), '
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
        assert prompts == ['turn']

        live.feed('ctrl-x')
        registry.cancel(later.id, conversation_id=cid)
        live.feed('ctrl-x')
        assert live.notice == ''
        live.feed('ctrl-x')
        assert live.notice == ''


def test_work_is_named_with_its_own_plural() -> None:
    watches = [
        BackgroundWork(id=name, kind='file watch', plural='file watches', name=name, stop=anyio.lowlevel.checkpoint)
        for name in ('src', 'docs')
    ]
    assert _name_work(watches[:1]) == '1 file watch (src)'
    assert _name_work(watches) == '2 file watches (src, docs)'
    assert _name_work([replace(watch, kind='timer', plural=None) for watch in watches], names=False) == '2 timers'


async def test_work_that_fails_to_stop_is_reported_and_a_prompt_can_go_on_meanwhile(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    release = anyio.Event()

    async def status() -> tuple[bool, int | None]:
        return True, None

    async def kill() -> None:
        await release.wait()
        raise WorkspaceError('sandbox is\x1b]52;c;aGk=\x07 gone')

    def start(shell: SessionRuntime[None, str]) -> None:
        shell.shell_jobs.on_job_started(fake_job(conversation_id=shell.session.summary.id, status=status, kill=kill))

    broken = PluginSettings(id='broken', factory=f'{__name__}:{_BrokenWork.__name__}')
    async with _interrupted(tmp_path, start, broken) as (shell, live, prompts):
        assert 'Plugin broken failed to list its background work' in caplog.text
        shell.console.width = 40
        live.feed('ctrl-x')
        assert live.notice == 'Ctrl+X again stops 1 shell job.'
        shell.console.width = 300
        live.feed('ctrl-x')
        shell.send_input('go on')
        await _until(lambda: len(prompts) == 2)
        await _wait_until_idle(shell)
        release.set()
        await _until(lambda: 'Could not stop shell job echo hi: ' in _transcript(live))
        # Escaped, so a sandbox's error text can't drive the terminal.
        assert ']52;c;aGk=' in _transcript(live)
        assert 'Stopped' not in _transcript(live)
        assert live.notice == ''
