"""`!` lines run beside the live composer: it stays usable, the panel shows them, Esc stops and Ctrl+B backgrounds them.

Not VCR tests: they drive `SessionRuntime` and `LivePrompt` offline with local shell commands.
"""

import io
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.text import Text

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_pax.cli.bang_lines import BangLine, BangLines
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.session import ConversationWorkspace, ShellLineWorkspace
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt
from tests._timeouts import READINESS_WAIT_TIMEOUT

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='uses POSIX shell syntax')


@asynccontextmanager
async def live_shell(
    tmp_path: Path, *, model: Model | None = None, plugins: Sequence[ConversationWorkspace[None]] = ()
) -> AsyncGenerator[tuple[SessionRuntime[None, str], LivePrompt]]:
    """A session bound to an open live composer, with its `!` lines' task group open, as `loop` has them."""
    runtime = create_shell(
        Agent(model or TestModel(), deps_type=type(None)),
        deps=None,
        plugins=tuple(plugins),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=True, width=100),
        settings=Settings(model=None if model else 'test'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=tmp_path,
        load_plugins=False,
    )
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        live = LivePrompt(
            console=runtime.console,
            commands=runtime.commands,
            history=InMemoryHistory(),
            images=runtime.images,
            interrupts=runtime.interrupts,
            toolbar=lambda: runtime.status.toolbar(width=100),
            run_now=runtime.run_now,
        )
        async with runtime.process, live.opened(), runtime.bang_lines.opened():
            runtime.bind(live)
            try:
                yield runtime, live
            finally:
                runtime.bind(None)


def rows(runtime: SessionRuntime[None, str]) -> list[str]:
    return [Text.from_ansi(row).plain for row in runtime.bang_lines.rows('⠦')]


def transcript(runtime: SessionRuntime[None, str], live: LivePrompt) -> str:
    live.output.refresh()
    stream = live.output.output
    assert isinstance(stream, io.StringIO)
    return stream.getvalue()


async def saved(runtime: SessionRuntime[None, str]) -> str:
    """The conversation once the read loop saved finished lines, as it does before its next input."""
    await runtime._save_shell_parts()  # pyright: ignore[reportPrivateUsage]
    return '\n'.join(str(message) for message in runtime.session.messages)


@pytest.fixture
def shown(monkeypatch: pytest.MonkeyPatch) -> dict[str, anyio.Event]:
    """An event per expected row activity, set once a line's output shows it."""
    events: dict[str, anyio.Event] = {}
    output = BangLine.output

    def spy(line: BangLine, text: str) -> None:
        output(line, text)
        events.setdefault(line.activity, anyio.Event()).set()

    monkeypatch.setattr(BangLine, 'output', spy)
    return events


async def running_line(runtime: SessionRuntime[None, str], shown: dict[str, anyio.Event], activity: str) -> BangLine:
    """The one running line, once its row shows `activity`."""
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await shown.setdefault(activity, anyio.Event()).wait()
    [line] = runtime.bang_lines.lines
    return line


async def test_a_running_line_keeps_the_composer_and_moves_to_the_background(
    tmp_path: Path, shown: dict[str, anyio.Event]
) -> None:
    """#18775: on main, a `!` line suspends the editor until it exits, and Ctrl+B cannot move it."""
    release = tmp_path / 'release'
    command = f'printf "step 1\\n"; until [ -e "{release}" ]; do sleep 0.01; done; printf "finished bg\\n"'
    async with live_shell(tmp_path) as (runtime, live), anyio.create_task_group() as group:
        group.start_soon(runtime._dispatch_input, f'!{command}')  # pyright: ignore[reportPrivateUsage]
        line = await running_line(runtime, shown, 'step 1')

        assert live._suspended == 0  # pyright: ignore[reportPrivateUsage]
        live.feed('h')
        live.feed('i')
        assert live.buffer.text == 'hi'
        [row] = rows(runtime)
        assert row.startswith('⠦ ! printf ') and row.endswith(' · step 1 · Ctrl+B background')

        assert runtime.promote_background() == f'Moved `! {command}` to background.'
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            # The read loop is free again while the line runs on.
            while runtime.interrupts.active:
                await anyio.wait_all_tasks_blocked()
        assert rows(runtime)[0].endswith(' · step 1 · background')
        assert runtime.background_running()

        release.write_text('go')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await line.done.wait()
        assert 'finished bg' in await saved(runtime)
        assert 'Ran in the background; command and output saved for the next prompt' in transcript(runtime, live)
        assert rows(runtime) == []
        assert not runtime.background_running()


async def test_esc_stops_a_running_line(tmp_path: Path, shown: dict[str, anyio.Event]) -> None:
    async with live_shell(tmp_path) as (runtime, _), anyio.create_task_group() as group:
        group.start_soon(runtime._dispatch_input, '!echo started; exec sleep 30')  # pyright: ignore[reportPrivateUsage]
        line = await running_line(runtime, shown, 'started')
        assert runtime.interrupts.cancel()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await line.done.wait()
        assert 'Interrupted' in await saved(runtime)
        assert not runtime.interrupts.active


async def test_a_line_typed_during_a_turn_runs_at_once_and_is_saved_after_it(
    tmp_path: Path, shown: dict[str, anyio.Event]
) -> None:
    answer = anyio.Event()

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        await answer.wait()
        yield 'done'

    async with (
        live_shell(tmp_path, model=FunctionModel(stream_function=reply)) as (runtime, live),
        anyio.create_task_group() as group,
    ):
        assert not runtime.run_now('!echo before-turn')
        group.start_soon(runtime._dispatch_input, 'hello')  # pyright: ignore[reportPrivateUsage]
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while not runtime.session.running:
                await anyio.wait_all_tasks_blocked()
        # `!!` still waits for the turn to end: it takes the terminal.
        assert not runtime.run_now('!!vim')
        release = tmp_path / 'release'
        assert runtime.run_now(f'!echo mid-turn-output; until [ -e "{release}" ]; do sleep 0.01; done')
        line = await running_line(runtime, shown, 'mid-turn-output')
        # Off the session's interrupts: Esc still reaches the turn, and Ctrl+B leaves the line alone.
        assert runtime.interrupts.elapsed < READINESS_WAIT_TIMEOUT and len(runtime.interrupts._runs) == 1  # pyright: ignore[reportPrivateUsage]
        assert runtime.bang_lines.promote() == ''
        assert not rows(runtime)[0].endswith('Ctrl+B background')
        release.write_text('go')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await line.done.wait()
        assert runtime.session.running
        # Held while the turn's run holds the conversation, and kept out of the streaming transcript.
        assert 'mid-turn-output' not in await saved(runtime)
        shown_text = transcript(runtime, live)
        assert 'Ran during the turn; command and output saved for the next prompt' in shown_text
        # Its last output lines show with it, as the transcript did not stream them.
        assert 'mid-turn-output' in shown_text
        answer.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while runtime.session.running:
                await anyio.wait_all_tasks_blocked()
        # The turn saved the held line as it ended.
        assert 'mid-turn-output' in str(runtime.session.messages)


async def test_workspace_resolution_shows_in_the_panel(tmp_path: Path) -> None:
    """While a `!` line waits for its workspace, the editor stays live and its row says what it waits for."""
    attaching, attach = anyio.Event(), anyio.Event()

    class SlowWorkspace(ConversationWorkspace[None]):
        def supplies(self, messages: Sequence[ModelMessage]) -> bool:
            return True

        async def attach(self, messages: Sequence[ModelMessage]) -> None:
            attaching.set()
            await attach.wait()

        def shell_line_workspace(self, messages: Sequence[ModelMessage]) -> ShellLineWorkspace | None:
            return ShellLineWorkspace(workspace=LocalWorkspaceBackend(working_dir=tmp_path), name='the slow sandbox')

    async with live_shell(tmp_path, plugins=[SlowWorkspace()]) as (runtime, live), anyio.create_task_group() as group:
        group.start_soon(runtime._dispatch_input, '!echo hi')  # pyright: ignore[reportPrivateUsage]
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await attaching.wait()
        assert live._suspended == 0  # pyright: ignore[reportPrivateUsage]
        [row] = rows(runtime)
        assert ' · resolving workspace · ' in row
        # Esc stops a line still waiting for its workspace: nothing ran, so nothing is saved.
        assert runtime.interrupts.cancel()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while runtime.bang_lines.busy():
                await anyio.wait_all_tasks_blocked()
        assert runtime.session.messages == []
        group.start_soon(runtime._dispatch_input, '!echo hi')  # pyright: ignore[reportPrivateUsage]
        await anyio.wait_all_tasks_blocked()
        attach.set()
        # Wait for the saved output itself: `busy()` can read false before the line registers.
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while runtime.bang_lines.busy() or 'hi' not in await saved(runtime):
                await anyio.wait_all_tasks_blocked()


async def test_a_session_not_on_the_terminal_gives_a_line_no_terminal(tmp_path: Path) -> None:
    """A full-screen line of a session another one replaced on the terminal gets no terminal to take."""
    async with live_shell(tmp_path) as (runtime, live):
        runtime.bind(None)
        async with runtime._line_terminal() as granted:  # pyright: ignore[reportPrivateUsage]
            assert not granted
        runtime.bind(live)


async def test_one_line_at_a_time_has_the_terminal(tmp_path: Path) -> None:
    entered: list[str] = []

    async def second() -> None:
        async with runtime._line_terminal() as granted:  # pyright: ignore[reportPrivateUsage]
            entered.append(f'second {granted}')

    async with live_shell(tmp_path) as (runtime, live), anyio.create_task_group() as group:
        async with runtime._line_terminal() as granted:  # pyright: ignore[reportPrivateUsage]
            assert granted and live._suspended == 1  # pyright: ignore[reportPrivateUsage]
            group.start_soon(second)
            await anyio.wait_all_tasks_blocked()
            assert entered == []
        await anyio.wait_all_tasks_blocked()
        assert entered == ['second True']


def test_rows_and_promote_without_a_foreground_line() -> None:
    now = [10.0]
    lines = BangLines(clock=lambda: now[0])
    assert lines.promote() == ''
    line = BangLine('make\ntest', started=4.0, activity='', backgrounded=True, echo=False)
    lines.lines.append(line)
    line.output('  \n')
    assert [Text.from_ansi(row).plain for row in lines.rows('⠦')] == ['⠦ ! make test · 6s · background']
    assert lines.promote() == ''
