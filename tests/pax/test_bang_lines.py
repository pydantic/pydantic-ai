"""`!` lines run beside the live composer: it stays usable, the panel shows them, Esc stops and Ctrl+B backgrounds them.

Not VCR tests: they drive `SessionRuntime` and `LivePrompt` offline with local shell commands.
"""

import asyncio
import io
import sys
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from contextvars import Context
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import ParamSpec

import anyio
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.text import Text
from termflow.tui import MenuResult

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_pax.cli.bang_lines import BangLine, BangLines
from pydantic_ai_pax.cli.shell_passthrough import run_shell_command
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime import session_runtime as session_runtime_module
from pydantic_ai_pax.runtime.rewind import fork_points
from pydantic_ai_pax.runtime.session import ConversationWorkspace, ShellLineWorkspace
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, TurnEnd, create_shell
from pydantic_ai_pax.ui.menus.field_menu import TERMINAL
from pydantic_ai_pax.ui.menus.fork import fork_conversation
from pydantic_ai_pax.ui.menus.session_browser import SessionBrowser
from pydantic_ai_pax.ui.prompt.interrupts import Interrupts
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.menu_script import pick

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='uses POSIX shell syntax')

_RunPromptParams = ParamSpec('_RunPromptParams')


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
        assert row.startswith('⠦ ! printf ') and '[sh1] · ' in row and row.endswith(' · step 1 · Ctrl+B background')

        assert runtime.promote_background() == f'Moved `! {command}` to background.'
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            # The read loop is free again while the line runs on.
            while runtime.interrupts.active:
                await anyio.wait_all_tasks_blocked()
        assert rows(runtime)[0].endswith(' · step 1 · /tasks stop sh1')
        assert runtime.background_running()

        release.write_text('go')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await line.done.wait()
        assert 'finished bg' in await saved(runtime)
        assert 'Ran in the background; command and output saved for the next prompt' in transcript(runtime, live)
        assert rows(runtime) == []
        assert not runtime.background_running()


@pytest.mark.parametrize('key', ['escape', 'ctrl-c'])
async def test_esc_or_ctrl_c_stops_a_running_line(tmp_path: Path, shown: dict[str, anyio.Event], key: str) -> None:
    async with live_shell(tmp_path) as (runtime, live), anyio.create_task_group() as group:
        group.start_soon(runtime._dispatch_input, '!echo started; exec sleep 30')  # pyright: ignore[reportPrivateUsage]
        line = await running_line(runtime, shown, 'started')
        live.feed(key)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await line.done.wait()
        assert 'Interrupted' in await saved(runtime)
        assert not runtime.interrupts.active


@pytest.mark.parametrize('key', ['escape', 'ctrl-c'])
async def test_esc_or_ctrl_c_during_a_turn_stops_the_turn_not_its_line(
    tmp_path: Path, shown: dict[str, anyio.Event], key: str
) -> None:
    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        await anyio.sleep_forever()
        yield 'never'  # pragma: no cover

    release = tmp_path / 'release'
    async with (
        live_shell(tmp_path, model=FunctionModel(stream_function=reply)) as (runtime, live),
        anyio.create_task_group() as group,
    ):
        group.start_soon(runtime._dispatch_input, 'hello')  # pyright: ignore[reportPrivateUsage]
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while not runtime.session.running:
                await anyio.wait_all_tasks_blocked()
        assert runtime.run_now(f'!echo mid-turn; until [ -e "{release}" ]; do sleep 0.01; done')
        line = await running_line(runtime, shown, 'mid-turn')
        live.feed(key)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while runtime.session.running:
                await anyio.wait_all_tasks_blocked()
        assert not line.done.is_set()
        release.write_text('go')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await line.done.wait()
        assert 'mid-turn' in await saved(runtime)


async def test_a_line_typed_during_a_turn_runs_at_once_and_is_saved_after_it(
    tmp_path: Path, shown: dict[str, anyio.Event]
) -> None:
    answer = anyio.Event()

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        await answer.wait()
        yield 'done'

    turn_ended = anyio.Event()

    async def turn() -> None:
        await runtime._dispatch_input('hello')  # pyright: ignore[reportPrivateUsage]
        turn_ended.set()

    async with (
        live_shell(tmp_path, model=FunctionModel(stream_function=reply)) as (runtime, live),
        anyio.create_task_group() as group,
    ):
        assert not runtime.run_now('!echo before-turn')
        group.start_soon(turn)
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
        assert rows(runtime)[0].endswith('/tasks stop sh1')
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
            # Not `session.running`, which clears before the turn saves the held line.
            await turn_ended.wait()
        # The turn saved the held line as it ended.
        assert 'mid-turn-output' in str(runtime.session.messages)


async def from_key_reader(callback: Callable[[], None]) -> None:
    """Run `callback` as the terminal's input reader does: from the event loop, with no current task.

    The empty context matters too: anyio's pytest plugin names the running library in the test's own, which hides
    that a task group can't start a task there.
    """
    ran = anyio.Event()
    failed: list[BaseException] = []

    def read() -> None:
        try:
            callback()
        # Only a regression gets here: caught, it fails the test at once instead of after its readiness timeout.
        except BaseException as exc:  # pragma: no cover
            failed.append(exc)
        ran.set()

    asyncio.get_running_loop().call_soon(read, context=Context())
    await ran.wait()
    assert failed == []


@asynccontextmanager
async def turn_running(tmp_path: Path) -> AsyncGenerator[tuple[SessionRuntime[None, str], LivePrompt, anyio.Event]]:
    """A session in the middle of a turn, which ends once the event is set."""
    answer = anyio.Event()

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        await answer.wait()
        yield 'done'

    async with (
        live_shell(tmp_path, model=FunctionModel(stream_function=reply)) as (runtime, live),
        anyio.create_task_group() as group,
    ):
        group.start_soon(runtime._dispatch_input, 'hello')  # pyright: ignore[reportPrivateUsage]
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while not runtime.session.running:
                await anyio.wait_all_tasks_blocked()
        yield runtime, live, answer
        answer.set()


async def test_a_line_typed_during_a_turn_starts_from_the_key_reader_and_outlives_the_turn(
    tmp_path: Path, shown: dict[str, anyio.Event]
) -> None:
    """#20239: the line's task never started, so its row stayed at `resolving workspace` and could not be stopped."""
    async with turn_running(tmp_path) as (runtime, live, answer):

        def enter(text: str) -> None:
            live.buffer.replace(text)
            live.feed('enter')

        def type_line() -> None:
            enter('!echo started; exec sleep 30')
            assert rows(runtime) == [
                '⠦ ! echo started; exec sleep 30 [sh1] · 0s · resolving workspace · /tasks stop sh1'
            ]

        await from_key_reader(type_line)
        line = await running_line(runtime, shown, 'started')
        answer.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while runtime.session.running:
                await anyio.wait_all_tasks_blocked()
        assert runtime.bang_lines.lines == [line] and not line.done.is_set()
        assert await runtime.tasks_command(['stop', line.id])
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await line.done.wait()
        assert runtime.bang_lines.lines == []


async def test_tasks_stop_ends_a_line_before_it_starts(tmp_path: Path) -> None:
    started = tmp_path / 'started'
    async with turn_running(tmp_path) as (runtime, live, _):
        lines: list[BangLine] = []

        def type_line_and_stop() -> None:
            assert runtime.run_now(f'!touch "{started}"')
            lines.extend(runtime.bang_lines.lines)
            assert runtime.run_now('/tasks stop sh1')

        await from_key_reader(type_line_and_stop)
        [line] = lines
        assert live.notice.endswith('[sh1].')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await line.done.wait()
        assert runtime.bang_lines.lines == []
        assert not started.exists()


async def test_esc_ends_a_line_before_it_starts(tmp_path: Path) -> None:
    started = tmp_path / 'started'
    async with live_shell(tmp_path) as (runtime, live):
        waiting: list[bool] = []

        def esc() -> None:
            [line] = runtime.bang_lines.lines
            waiting.append(runtime.interrupts.active and not line._interrupts.active)  # pyright: ignore[reportPrivateUsage]
            live.feed('escape')

        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with anyio.create_task_group() as group:
                group.start_soon(runtime._dispatch_input, f'!touch "{started}"')  # pyright: ignore[reportPrivateUsage]
                # One loop step after the dispatch lists the line: the dispatch waits on it, and its own task has not run.
                loop = asyncio.get_running_loop()
                loop.call_soon(loop.call_soon, esc)
        assert waiting == [True]
        assert runtime.bang_lines.lines == []
        assert not started.exists()


async def test_a_line_that_cannot_start_is_not_listed() -> None:
    lines = BangLines()
    ran: list[BangLine] = []

    async def execute(line: BangLine) -> None:
        # Neither line starts.
        ran.append(line)  # pragma: no cover

    async with lines.opened():
        # The session ends before the line's task starts.
        lines.start('first', execute)
        assert lines.busy()
    assert not lines.busy()

    async with lines.opened():
        assert lines._starts is not None  # pyright: ignore[reportPrivateUsage]
        lines._starts.close()  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(anyio.ClosedResourceError):
            lines.start('second', execute)
        assert not lines.busy()
    assert ran == []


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
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            # Started, not just scheduled: under load the dispatch may still be on its way to the line.
            while not runtime.bang_lines.busy():
                await anyio.wait_all_tasks_blocked()
        [line] = runtime.bang_lines.lines
        attach.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await line.done.wait()
        assert 'hi' in await saved(runtime)


async def test_a_session_not_on_the_terminal_gives_a_line_no_terminal(tmp_path: Path) -> None:
    """A full-screen line of a session another one replaced on the terminal gets no terminal to take."""
    async with live_shell(tmp_path) as (runtime, live):
        runtime.bind(None)
        async with runtime._line_terminal() as granted:  # pyright: ignore[reportPrivateUsage]
            assert not granted
        runtime.bind(live)


@pytest.mark.parametrize('during_turn', [False, True])
async def test_tasks_stop_ends_a_line_esc_does_not_reach(
    tmp_path: Path, shown: dict[str, anyio.Event], during_turn: bool
) -> None:
    """A backgrounded line, or one typed during a turn, stops with `/tasks stop ID`, its parts saved."""
    async with live_shell(tmp_path) as (runtime, _):
        if during_turn:
            line = runtime._start_line('echo started; exec sleep 30', foreground=False)  # pyright: ignore[reportPrivateUsage]
        else:
            async with anyio.create_task_group() as group:
                group.start_soon(runtime._dispatch_input, '!echo started; exec sleep 30')  # pyright: ignore[reportPrivateUsage]
                await running_line(runtime, shown, 'started')
                assert runtime.promote_background()
            [line] = runtime.bang_lines.lines
        await running_line(runtime, shown, 'started')
        with pytest.raises(ValueError, match='can only be stopped'):
            await runtime.tasks_command(['background', line.id])
        assert (
            await runtime.tasks_command(['stop', line.id]) == f'Stopping `! echo started; exec sleep 30` [{line.id}].'
        )
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await line.done.wait()
        assert 'Interrupted' in await saved(runtime)


async def test_tasks_stop_typed_during_a_turn_ends_the_line_before_the_turn(
    tmp_path: Path, shown: dict[str, anyio.Event]
) -> None:
    """`/tasks stop ID` for a line runs at once mid-turn, through the editor, rather than waiting in the queue."""
    answer = anyio.Event()

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        await answer.wait()
        yield 'done'

    async with (
        live_shell(tmp_path, model=FunctionModel(stream_function=reply)) as (runtime, live),
        anyio.create_task_group() as group,
    ):
        group.start_soon(runtime._dispatch_input, 'hello')  # pyright: ignore[reportPrivateUsage]
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while not runtime.session.running:
                await anyio.wait_all_tasks_blocked()
        assert runtime.run_now('!echo mid-turn; exec sleep 30')
        line = await running_line(runtime, shown, 'mid-turn')
        live.buffer.replace(f'/tasks stop {line.id}')
        live.feed('enter')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await line.done.wait()
        assert runtime.session.running
        assert live.queued_messages == ()
        assert live.notice == f'Stopping `! echo mid-turn; exec sleep 30` [{line.id}].'
        # `/tasks stop` for anything else still waits for the turn, as before.
        assert not runtime.run_now('/tasks stop nothing')
        # With the session off the terminal, it still stops, with no editor to show the notice.
        assert runtime.run_now('!echo second; exec sleep 30')
        second = await running_line(runtime, shown, 'second')
        runtime.bind(None)
        assert runtime.run_now(f'/tasks stop {second.id}')
        runtime.bind(live)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await second.done.wait()
        answer.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while runtime.session.running:
                await anyio.wait_all_tasks_blocked()
        assert 'Interrupted' in await saved(runtime)


async def test_a_line_from_a_cleared_conversation_is_not_saved_into_the_next(
    tmp_path: Path, shown: dict[str, anyio.Event]
) -> None:
    release = tmp_path / 'release'
    async with live_shell(tmp_path) as (runtime, live):
        line = runtime._start_line(f'echo old-convo; until [ -e "{release}" ]; do sleep 0.01; done', foreground=False)  # pyright: ignore[reportPrivateUsage]
        await running_line(runtime, shown, 'old-convo')
        await runtime._dispatch_input('/clear')  # pyright: ignore[reportPrivateUsage]
        release.write_text('go')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await line.done.wait()
        assert 'old-convo' not in await saved(runtime)
        assert 'ended after you left its conversation' in transcript(runtime, live)


@dataclass
class HeldMenu:
    """A menu's worker thread, kept open until `picked` is set."""

    opened: anyio.Event = field(default_factory=anyio.Event)
    picked: threading.Event = field(default_factory=threading.Event)
    loop: asyncio.AbstractEventLoop = field(default_factory=asyncio.get_running_loop)

    def wait(self) -> None:
        self.loop.call_soon_threadsafe(self.opened.set)
        assert self.picked.wait(READINESS_WAIT_TIMEOUT)


async def stored(runtime: SessionRuntime[None, str], conversation_id: str) -> str:
    return str((await runtime.sessions.store.get(conversation_id=conversation_id)).messages)


def _ended_after(
    method: Callable[_RunPromptParams, Awaitable[TurnEnd]], ended: anyio.Event
) -> Callable[_RunPromptParams, Awaitable[TurnEnd]]:
    """`method` with `ended` set once it returns."""

    async def wrapped(*args: _RunPromptParams.args, **kwargs: _RunPromptParams.kwargs) -> TurnEnd:
        result = await method(*args, **kwargs)
        ended.set()
        return result

    return wrapped


async def test_a_line_held_when_the_turn_ends_under_the_resume_browser_is_saved_before_switching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The browser opened mid-turn keeps the turn from saving its held lines, and picking a session leaves them."""
    answer = anyio.Event()
    turn_started = anyio.Event()
    turn_ended = anyio.Event()

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        if 'wait' in str(messages[-1]):
            turn_started.set()
            await answer.wait()
        yield 'done'

    async with live_shell(tmp_path, model=FunctionModel(stream_function=reply)) as (runtime, live):
        await runtime._dispatch_input('other conversation')  # pyright: ignore[reportPrivateUsage]
        other = runtime.session.conversation_id
        await runtime._dispatch_input('/new')  # pyright: ignore[reportPrivateUsage]
        left = runtime.session.conversation_id
        real_run_prompt = session_runtime_module._run_prompt  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(session_runtime_module, '_run_prompt', _ended_after(real_run_prompt, turn_ended))
        menu = HeldMenu()

        def browse(browser: SessionBrowser) -> str:
            menu.wait()
            return other

        monkeypatch.setattr(SessionBrowser, 'run', browse)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            try:
                async with anyio.create_task_group() as group:
                    group.start_soon(runtime._dispatch_input, 'wait')  # pyright: ignore[reportPrivateUsage]
                    await turn_started.wait()
                    assert runtime.run_now('!echo held-output')
                    [line] = runtime.bang_lines.lines
                    await line.done.wait()
                    assert runtime.run_now('/resume')
                    await menu.opened.wait()
                    answer.set()
                    await turn_ended.wait()
                    menu.picked.set()
            finally:
                menu.picked.set()

        assert runtime.session.conversation_id == other
        assert 'held-output' in await stored(runtime, left)
        assert 'held-output' not in await saved(runtime)
        assert 'Not saved' not in transcript(runtime, live)


@pytest.mark.parametrize('case', ['resume', 'full fork', 'earlier fork'])
async def test_a_background_line_ending_under_a_menu_that_switches_is_saved_before_switching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A full fork gets the output too, as if the line had ended before `/fork`; one from an earlier turn doesn't."""
    release = tmp_path / 'release'
    async with live_shell(tmp_path) as (runtime, live):
        await runtime._dispatch_input('other conversation')  # pyright: ignore[reportPrivateUsage]
        other = runtime.session.conversation_id
        await runtime._dispatch_input('/new')  # pyright: ignore[reportPrivateUsage]
        await runtime._dispatch_input('first')  # pyright: ignore[reportPrivateUsage]
        await runtime._dispatch_input('second')  # pyright: ignore[reportPrivateUsage]
        left = runtime.session.conversation_id
        earlier, full = fork_points(runtime.session.messages)
        menu = HeldMenu()

        def browse(browser: SessionBrowser) -> str:
            menu.wait()
            return other

        def choose(_: object) -> MenuResult:
            menu.wait()
            return pick(earlier if case == 'earlier fork' else full)

        monkeypatch.setattr(SessionBrowser, 'run', browse)
        monkeypatch.setattr(
            'pydantic_ai_pax.runtime.session_runtime.fork_conversation',
            partial(fork_conversation, runners=replace(TERMINAL, run_list=choose)),
        )
        line = runtime._start_line(  # pyright: ignore[reportPrivateUsage]
            f'echo held-output; until [ -e "{release}" ]; do sleep 0.01; done', foreground=False
        )
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            try:
                async with anyio.create_task_group() as group:
                    group.start_soon(runtime._dispatch_input, '/resume' if case == 'resume' else '/fork')  # pyright: ignore[reportPrivateUsage]
                    await menu.opened.wait()
                    release.write_text('go')
                    await line.done.wait()
                    menu.picked.set()
            finally:
                menu.picked.set()

        assert runtime.session.conversation_id != left
        assert 'held-output' in await stored(runtime, left)
        assert ('held-output' in await saved(runtime)) is (case == 'full fork')
        assert 'Not saved' not in transcript(runtime, live)


async def test_a_line_waits_for_a_dialog_holding_the_screen(tmp_path: Path) -> None:
    """A `!` line takes the terminal through the same owner a dialog holds, so the two never read keys at once."""
    entered: list[bool] = []
    done = anyio.Event()

    async def line() -> None:
        async with runtime._line_terminal() as granted:  # pyright: ignore[reportPrivateUsage]
            entered.append(granted)
        done.set()

    async with live_shell(tmp_path) as (runtime, _), anyio.create_task_group() as group:
        async with runtime.screen.overlay():
            group.start_soon(line)
            await anyio.wait_all_tasks_blocked()
            assert entered == []
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await done.wait()
        assert entered == [True]


async def test_a_line_waits_for_an_idle_command_holding_the_terminal(tmp_path: Path) -> None:
    """An idle command or menu holds the terminal through `_released()`, so a `!` line asking for it waits."""
    entered: list[bool] = []
    done = anyio.Event()

    async def line() -> None:
        async with runtime._line_terminal() as granted:  # pyright: ignore[reportPrivateUsage]
            entered.append(granted)
        done.set()

    async with live_shell(tmp_path) as (runtime, _), anyio.create_task_group() as group:
        async with runtime._released():  # pyright: ignore[reportPrivateUsage]
            group.start_soon(line)
            await anyio.wait_all_tasks_blocked()
            assert entered == []
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await done.wait()
        assert entered == [True]


async def test_a_command_that_steps_the_editor_aside_while_a_line_waits_goes_first(tmp_path: Path) -> None:
    """A line that got the screen owner after an idle command suspended the editor lets the command finish first."""
    entered: list[bool] = []
    done = anyio.Event()

    async def line() -> None:
        async with runtime._line_terminal() as granted:  # pyright: ignore[reportPrivateUsage]
            entered.append(granted)
        done.set()

    async with live_shell(tmp_path) as (runtime, live), anyio.create_task_group() as group:
        owner = runtime.screen._owner  # pyright: ignore[reportPrivateUsage]
        await owner.acquire()
        group.start_soon(line)
        await anyio.wait_all_tasks_blocked()
        # The line waits for the owner; meanwhile a command steps the editor aside without it.
        async with runtime._released():  # pyright: ignore[reportPrivateUsage]
            owner.release()
            await anyio.wait_all_tasks_blocked()
            assert entered == [] and live.stepped_aside == 1
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await done.wait()
        assert entered == [True]


async def test_an_idle_command_waits_for_a_line_holding_the_terminal(tmp_path: Path) -> None:
    """A command or menu entering `_released()` while a `!` line holds the terminal waits, so it never reads its keys."""
    entered: list[int] = []
    done = anyio.Event()

    async def command() -> None:
        async with runtime._released():  # pyright: ignore[reportPrivateUsage]
            entered.append(live.stepped_aside)
        done.set()

    async with live_shell(tmp_path) as (runtime, live), anyio.create_task_group() as group:
        async with runtime._line_terminal() as granted:  # pyright: ignore[reportPrivateUsage]
            assert granted
            group.start_soon(command)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await anyio.wait_all_tasks_blocked()
            assert entered == []
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await done.wait()
        # The command had the editor stepped aside on its own, after the line gave the terminal back.
        assert entered == [1]


async def test_a_failed_save_keeps_finished_lines_for_the_next(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async with live_shell(tmp_path) as (runtime, _):
        await runtime._dispatch_input('!echo kept')  # pyright: ignore[reportPrivateUsage]
        assert 'kept' in await saved(runtime)
        commit = runtime.session.commit_messages

        async def locked(messages: object) -> None:
            raise OSError('database is locked')

        monkeypatch.setattr(runtime.session, 'commit_messages', locked)
        line = runtime._start_line('echo second', foreground=False)  # pyright: ignore[reportPrivateUsage]
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await line.done.wait()
        with pytest.raises(OSError, match='database is locked'):
            await runtime._save_shell_parts()  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(runtime.session, 'commit_messages', commit)
        assert 'second' in await saved(runtime)


async def test_one_line_at_a_time_has_the_terminal(tmp_path: Path) -> None:
    entered: list[str] = []
    done = anyio.Event()

    async def second() -> None:
        async with runtime._line_terminal() as granted:  # pyright: ignore[reportPrivateUsage]
            entered.append(f'second {granted}')
        done.set()

    async with live_shell(tmp_path) as (runtime, live), anyio.create_task_group() as group:
        async with runtime._line_terminal() as granted:  # pyright: ignore[reportPrivateUsage]
            assert granted and live._suspended == 1  # pyright: ignore[reportPrivateUsage]
            group.start_soon(second)
            await anyio.wait_all_tasks_blocked()
            assert entered == []
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await done.wait()
        assert entered == ['second True']


@pytest.mark.parametrize('save_fails', [False, True])
async def test_a_finished_background_line_is_saved_however_the_session_ends(
    tmp_path: Path, shown: dict[str, anyio.Event], monkeypatch: pytest.MonkeyPatch, save_fails: bool
) -> None:
    """The session's own loop saves a line that finished while idle, even when input ends without another line.

    A save that fails then is reported, and the rest of the teardown still runs.
    """
    release = tmp_path / 'release'
    shell = create_shell(
        Agent(TestModel(), deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=True, width=80, height=24),
        settings=Settings(model='test'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
        signals=False,
    )
    assert shell.terminal is not None
    ended: list[str] = []
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        async with shell.process, anyio.create_task_group() as group:

            async def drive() -> None:
                assert shell.terminal is not None
                ended.append(await shell.terminal.drive(shell))

            group.start_soon(drive)
            while (editor := shell.terminal.editor) is None:
                await anyio.wait_all_tasks_blocked()
            shell.send_input(f'!echo kept; until [ -e "{release}" ]; do sleep 0.01; done')
            line = await running_line(shell, shown, 'kept')
            assert shell.promote_background()
            release.write_text('go')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await line.done.wait()
            if save_fails:

                async def locked(messages: object) -> None:
                    raise OSError('database is locked')

                monkeypatch.setattr(shell.session, 'commit_messages', locked)
            editor.feed('ctrl-d')
        assert ended == ['eof']
    if save_fails:
        assert isinstance(output := shell.console.file, io.StringIO)
        assert '`!` output not saved: database is locked' in output.getvalue()
    else:
        assert 'kept' in str(shell.session.messages)
    await shell.close('exit')


async def test_a_line_with_no_output_names_where_it_ran(tmp_path: Path) -> None:
    output = io.StringIO()
    parts = await run_shell_command(
        ':',
        console=Console(file=output),
        interrupts=Interrupts(),
        cwd=tmp_path,
        line=BangLine(':', started=0.0, echo=False),
    )
    assert parts
    assert 'Ran during the turn; command and output saved for the next prompt' in output.getvalue()


def test_rows_and_promote_without_a_foreground_line() -> None:
    now = [10.0]
    lines = BangLines(clock=lambda: now[0])
    assert lines.promote() == ''
    line = BangLine('make\ntest', started=4.0, id='sh7', activity='', backgrounded=True, echo=False)
    lines.lines.append(line)
    line.output('  \n')
    assert [Text.from_ansi(row).plain for row in lines.rows('⠦')] == ['⠦ ! make test [sh7] · 6s · /tasks stop sh7']
    assert lines.find('sh7') is line and lines.find('sh8') is None
    assert lines.promote() == ''
