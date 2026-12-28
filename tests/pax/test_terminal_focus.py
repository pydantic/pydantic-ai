"""The terminal shows one live session at a time: `/resume` of one the browser opened shows it there."""

import io
import signal
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import ClassVar, cast

import anyio
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from pydantic import JsonValue
from rich.console import Console
from termflow.tui.completion import Completion
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent
from pydantic_ai.messages import BinaryContent, ModelMessage, ToolCallPart, UserContent, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.ask_user import AskUserAnswer, AskUserResponse
from pydantic_ai_harness.permissions import PermissionRequest
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary
from pydantic_ai_pax import chat
from pydantic_ai_pax.builtin_plugins.ask_user_menu import TerminalAnswerer
from pydantic_ai_pax.builtin_plugins.web import WebPlugin
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.input_bindings import QuestionPlacement
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import LiveSessions, NoSettings, Plugin, PluginHost, SessionStart
from pydantic_ai_pax.plugins.process_plugins import handling
from pydantic_ai_pax.runtime.live_runtimes import LiveRuntimes
from pydantic_ai_pax.runtime.permissions import TOOL_APPROVAL_WAIT
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.ui.menus import dialogs
from pydantic_ai_pax.ui.menus.session_browser import SessionBrowser
from pydantic_ai_pax.ui.menus.update_menu import VERSION
from pydantic_ai_pax.ui.prompt.interrupts import Interrupts
from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptBuffer
from pydantic_ai_pax.ui.prompt.terminal import NOWHERE, Terminal
from tests.pax.dialog_script import ScriptedDialogs
from tests.pax.menu_script import Script, pick
from tests.pax.surface_terminal import SurfaceTerminal
from tests.pax.test_input_ergonomics import question_request
from tests.pax.test_live_runtimes import RECORDER, Fleet, Recorder, blocked, until
from tests.pax.test_permissions import COMMAND, removing_agent
from tests.pax.test_web_sessions import WEB


class Desk(Fleet):
    """A terminal Pax: the session it started with, shown in a terminal, beside sessions the browser opens."""

    def __init__(
        self,
        root: Path,
        *,
        agent: Agent[None, str] | None = None,
        builtin: tuple[PluginSettings, ...] = (RECORDER,),
        settings: Settings | None = None,
    ) -> None:
        super().__init__(root, builtin=builtin)
        self.screen = SurfaceTerminal(width=100, height=30)
        self.home = create_shell(
            agent or Agent(TestModel()),
            deps=None,
            plugins=(),
            usage_limits=None,
            # A terminal by `isatty`, as a real one: `force_terminal` would hide a file handed elsewhere.
            console=Console(file=self.screen, width=100, height=30),
            settings=settings,
            store=None,
            builtin_plugins=(),
            project=ProjectSettings(),
            workspace=self.folder('home'),
            process=self.process,
        )
        assert self.home.terminal is not None
        self.terminal = self.home.terminal

    def shown(self) -> str:
        return '\n'.join([*self.screen.history, *self.screen.lines()])

    async def run(self, body: Callable[[], Awaitable[None]]) -> str:
        """Run the terminal's session while `body` drives the others; the reason the session shown last ended."""
        reasons: list[str] = []

        async def drive() -> None:
            reasons.append(await self.home.run())

        await self.home.loader.load_all()
        # Switching a new database to WAL can fail at once when two first saves race, so make it first.
        await self.process.conversations.listing()
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(20):
            async with self.live.serving(), anyio.create_task_group() as group:
                group.start_soon(drive)
                await body()
        return reasons[0]


def toolbar(runtime: SessionRuntime[None, str]) -> str:
    return ''.join(text for _, text in runtime.status.toolbar())


async def test_resume_of_a_session_live_in_the_browser_shows_it_without_forking(tmp_path: Path) -> None:
    """Focus moves mid-turn: the terminal shows its history and the rest of its turn; Ctrl+C follows."""
    started, release, calls = {'b': anyio.Event()}, {'b': anyio.Event()}, {'b': 0}
    desk = Desk(tmp_path)
    desk.agents['b'] = blocked('b', started, release, calls)
    home, terminal = desk.home, desk.terminal
    original = signal.getsignal(signal.SIGINT)

    async def body() -> None:
        home.send_input('/cost')
        await until(desk.live, lambda: home.idle)
        assert ' live' not in toolbar(home), 'one live session shows nothing new'
        b = await desk.live.new(directory=desk.folder('b'))
        other = desk.runtimes[b.id]
        b.send_input('go')
        await started['b'].wait()
        assert ' 2 live' in toolbar(home)
        conversation = b.conversation.conversation_id
        # A copy saved to continue it while another process ran it: the live session holding it still wins.
        await desk.process.conversations.save(
            summary=ConversationSummary(workspace=str(desk.folder('b')), title='Copy', forked_from=conversation),
            messages=[],
        )
        home.send_input(f'/resume {conversation}')
        await until(desk.live, lambda: terminal.shown is other and home.idle)
        assert desk.live.focused == b.id and other.terminal is terminal and home.terminal is None
        assert other.editor is terminal.editor and home.editor is None
        assert terminal.editor is not None and terminal.editor.interrupts.active, 'Esc interrupts the turn shown'
        assert other.interrupts.signals and not home.interrupts.signals
        assert signal.getsignal(signal.SIGINT) is not original, 'the turn shown takes Ctrl+C'
        assert other.session.conversation_id == conversation, 'no fork'
        assert [session.id for session in desk.live.listing()] == [home.live_session.id, b.id]
        assert ' 2 live' in toolbar(other)
        release['b'].set()
        await until(desk.live, lambda: other.idle)
        assert signal.getsignal(signal.SIGINT) is original
        # The session no longer shown still takes input, as the browser gives it, and prints nowhere.
        assert home.console.file is NOWHERE
        home.send_input('/cost')
        assert home.queued == 1
        await until(desk.live, lambda: home.idle)
        # The session shown moves the terminal on in turn: back to the first one, and to this one again.
        b.send_input(f'/resume {home.session.conversation_id}')
        await until(desk.live, lambda: terminal.shown is home and other.idle)
        home.send_input(f'/resume {conversation}')
        await until(desk.live, lambda: terminal.shown is other and home.idle)
        b.send_input('/exit')

    assert await desk.run(body) == 'exit'
    (other,) = desk.runtimes.values()
    assert terminal.ended_in is other
    assert terminal.shown is home and home.terminal is terminal
    assert f'Showing session {other.session.conversation_id}' in desk.shown()
    assert 'b answered' in desk.shown()
    assert home.console.file is not NOWHERE
    await home.close('exit')


async def test_restarts_are_refused_while_other_sessions_run_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = {name: anyio.Event() for name in 'bc'}
    release = {name: anyio.Event() for name in 'bc'}
    calls = {'b': 0, 'c': 0}
    desk = Desk(tmp_path)
    desk.agents = {name: blocked(name, started, release, calls) for name in 'bc'}
    home = desk.home

    async def update(args: list[str]) -> str:
        return 'Updated.'

    monkeypatch.setattr(home.updates, 'command', update)
    # Switching a new database to WAL can fail at once when two first saves race, so make it first.
    await desk.process.conversations.listing()
    with anyio.fail_after(20):
        async with desk.live.serving():
            b = await desk.live.new(directory=desk.folder('b'))
            c = await desk.live.new(directory=desk.folder('c'))
            b.send_input('go')
            c.send_input('go')
            await started['b'].wait()
            await started['c'].wait()
            for command in ('/reload', '/update now'):
                with pytest.raises(ValueError, match='2 other sessions are running turns; try again when they finish'):
                    await home.commands.execute_async(command)
            # Bare `/update` can still show its read-only status and channel while an install is refused; its
            # Update action says why and stays in the menu.
            shown = Script(lists=[pick(VERSION), MenuResult(cancelled=True)], choices=[], texts=[])
            monkeypatch.setattr(dialogs, 'RUNNERS', shown.runners)
            home.updates.fetch = lambda channel: home.updates.current.version
            home.updates.spawn = lambda work: work()
            assert (
                await home.commands.execute_async('/update')
                == '2 other sessions are running turns; try again when they finish.'
            )
            assert shown.opened == ['list', 'list']
            # The web UI's About menu refuses an install as an error, so the page shows no saved row.
            about = next(command for command in home.commands if command.name == 'update').menu
            assert about is not None
            with pytest.raises(ValueError, match='2 other sessions are running turns; try again when they finish'):
                await about().actions[VERSION](ScriptedDialogs([]))
            release['c'].set()
            await until(desk.live, lambda: not c.running)
            with pytest.raises(ValueError, match='1 other session is running a turn; try again when it finishes'):
                await home.commands.execute_async('/reload')
            release['b'].set()
            await until(desk.live, lambda: not b.running)
            assert await home.commands.execute_async('/update now') == 'Updated.'
            assert await home.commands.execute_async('/reload') == 'Reloading Pax...'
    assert home.reload_requested
    await home.close('exit')


async def test_a_session_shown_in_the_terminal_restarts_pax(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A hidden session cannot open a terminal menu or restart Pax; the shown session can restart."""
    desk = Desk(tmp_path)
    home, terminal = desk.home, desk.terminal
    monkeypatch.setattr(dialogs, 'RUNNERS', Script(lists=[MenuResult(cancelled=True)], choices=[], texts=[]).runners)
    home.updates.fetch = lambda channel: home.updates.current.version
    home.updates.spawn = lambda work: work()

    async def body() -> None:
        b = await desk.live.new()
        other = desk.runtimes[b.id]
        with pytest.raises(ValueError, match='Enter them in the session the terminal shows'):
            await other.commands.execute_async('/reload')
        assert await home.show_live(b.conversation.conversation_id) == ''
        # Hidden now, the session Pax started with cannot borrow the terminal's menu or restart.
        for command in ('/reload', '/update', '/update now'):
            with pytest.raises(ValueError, match='Enter them in the session the terminal shows'):
                await home.commands.execute_async(command)
        assert not home.reload_requested
        assert await home.show_live(home.session.conversation_id) is None, 'not while hidden'
        assert await other.show_live(other.session.conversation_id) is None, 'its own'
        assert await other.show_live('unknown') is None
        b.send_input('/reload')

    assert await desk.run(body) == 'exit'
    assert terminal.ended_in is not None and terminal.ended_in.reload_requested
    assert not terminal.home_closed
    await home.close('exit')


async def test_a_session_shown_from_another_folder_does_not_restart_clai(tmp_path: Path) -> None:
    """The restart resumes the session shown where Pax started, which works only in the session's own folder."""
    desk = Desk(tmp_path)
    home = desk.home

    async def body() -> None:
        b = await desk.live.new(directory=desk.folder('b'))
        assert await home.show_live(b.conversation.conversation_id) == ''
        for command in ('/reload', '/update now'):
            with pytest.raises(ValueError, match=r'where it started, and this session works in .*b; restart it'):
                await desk.runtimes[b.id].commands.execute_async(command)
        b.send_input('/exit')

    assert await desk.run(body) == 'exit'
    await home.close('exit')


async def test_the_session_clai_started_with_closes_when_idle_while_another_is_shown(tmp_path: Path) -> None:
    desk = Desk(tmp_path)
    home, terminal = desk.home, desk.terminal
    now = [0.0]
    desk.live.clock = lambda: now[0]

    async def body() -> None:
        now[0] += desk.live.idle_after
        await desk.live.close_idle()
        assert home.live_session in desk.live.listing(), 'never while shown'
        b = await desk.live.new(directory=desk.folder('b'))
        with pytest.raises(ValueError, match='runs under its own driver'):
            await desk.live.close(home.live_session.id)
        home.send_input(f'/resume {b.conversation.conversation_id}')
        await until(desk.live, lambda: terminal.shown is desk.runtimes[b.id] and home.idle)
        now[0] += desk.live.idle_after
        await desk.live.close_idle()
        assert [session.id for session in desk.live.listing()] == [b.id]
        assert ('home', 'exit') in Recorder.ended
        b.send_input('/exit')

    assert await desk.run(body) == 'exit'
    assert terminal.home_closed


async def test_the_session_clai_started_with_ends_with_its_own_input_while_another_is_shown(tmp_path: Path) -> None:
    desk = Desk(tmp_path)
    home, terminal = desk.home, desk.terminal

    async def body() -> None:
        b = await desk.live.new(directory=desk.folder('b'))
        await home.show_live(b.conversation.conversation_id)
        home.send_input('/exit')
        await until(desk.live, lambda: home.live_session not in desk.live.listing())
        assert ('home', 'exit') in Recorder.ended
        b.send_input('/exit')

    assert await desk.run(body) == 'exit'
    assert terminal.home_closed


async def test_ctrl_c_follows_the_terminal_between_running_operations() -> None:
    original = signal.getsignal(signal.SIGINT)
    shown, hidden = Interrupts(), Interrupts(signals=False)
    hidden.focus(signals=False)  # Nothing runs yet: only the switch changes.
    started = {name: anyio.Event() for name in ('shown', 'hidden')}
    release, interrupted = anyio.Event(), anyio.Event()
    results: dict[str, bool] = {}

    async def wait(name: str) -> None:
        started[name].set()
        await release.wait()

    async def run(name: str, interrupts: Interrupts) -> None:
        results[name] = await interrupts.run(wait(name))
        if name == 'hidden':
            interrupted.set()

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(run, 'shown', shown)
            await started['shown'].wait()
            group.start_soon(run, 'hidden', hidden)
            await started['hidden'].wait()
            taken = signal.getsignal(signal.SIGINT)
            assert taken is not original
            shown.focus(signals=False)
            hidden.focus(signals=True)
            hidden.focus(signals=True)
            assert signal.getsignal(signal.SIGINT) not in (original, taken)
            signal.raise_signal(signal.SIGINT)
            await interrupted.wait()
            assert signal.getsignal(signal.SIGINT) is original
            release.set()
    assert results == {'shown': True, 'hidden': False}
    assert signal.getsignal(signal.SIGINT) is original


async def test_a_hidden_session_lists_the_input_it_drops_in_the_terminal(tmp_path: Path) -> None:
    """A session the terminal isn't showing prints nowhere, so it names what it drops on the terminal shown."""
    started, release, calls = {'b': anyio.Event()}, {'b': anyio.Event()}, {'b': 0}
    desk = Desk(tmp_path)
    desk.agents = {'b': blocked('b', started, release, calls)}
    await desk.process.conversations.listing()
    async with desk.live.serving():
        b = await desk.live.new(directory=desk.folder('b'))
        b.send_input('go')
        await started['b'].wait()
        b.send_input('queued in b')
        b.send_input('x' * 5000)
        for n in range(25):
            b.send_input(f'more {n}')
        conversation = b.conversation.conversation_id
    shown = desk.shown()
    assert f'Input that never ran in session {conversation} is dropped:\n  queued in b\n' in shown
    assert f'  {"x" * 197}...  more 0' in shown.replace('\n', '')
    assert 'more 17\n  ... and 7 more' in shown
    assert 'queued in b' not in desk.outputs['b'].getvalue()
    await desk.home.close('exit')


async def test_a_hidden_session_lists_its_held_steering_in_the_terminal(tmp_path: Path) -> None:
    """Steering a hidden session's run never read, held for a next prompt that never comes, is listed on the
    terminal shown when the session closes, naming the session.

    Not a VCR test: it checks in-process session and terminal state with a blocked fake agent, and makes no provider
    request.
    """
    started, release, calls = {'b': anyio.Event()}, {'b': anyio.Event()}, {'b': 0}
    desk = Desk(tmp_path)
    desk.agents = {'b': blocked('b', started, release, calls)}
    await desk.process.conversations.listing()
    async with desk.live.serving():
        b = await desk.live.new(directory=desk.folder('b'))
        b.send_input('go')
        await started['b'].wait()
        assert desk.runtimes[b.id].steer('also the parser')
        conversation = b.conversation.conversation_id
    shown = desk.shown()
    listing = f'Input that never ran in session {conversation} is dropped:\n  also the parser (steering)\n'
    assert shown.count(listing) == 1
    # The hidden session's own output only echoes the steering as sent.
    assert 'never ran' not in desk.outputs['b'].getvalue()
    await desk.home.close('exit')


async def test_a_console_that_cannot_print_the_dropped_input_still_closes_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = Desk(tmp_path)
    async with desk.live.serving():
        b = desk.runtimes[(await desk.live.new(directory=desk.folder('b'))).id]
        b.session.unread_steering = ['caf\u00e9']
        shown = desk.live.shown_console = Console(file=io.StringIO())

        def unencodable(*args: object, **kwargs: object) -> None:
            raise UnicodeEncodeError('ascii', 'caf\u00e9', 3, 4, 'ordinal not in range')

        monkeypatch.setattr(shown, 'print', unencodable)
        await desk.live.close(b.live_session.id)
        assert b.live_session not in desk.live.listing()
    await desk.home.close('exit')


async def test_line_mode_terminal_follows_the_session_shown(tmp_path: Path) -> None:
    """Without a terminal console, the line prompt completes the commands of the session shown."""
    desk = Desk(tmp_path)
    terminal = Terminal[None, str](
        console=Console(file=io.StringIO()), transcript=TranscriptBuffer(), history=InMemoryHistory()
    )
    async with desk.live.serving():
        b = desk.runtimes[(await desk.live.new(directory=desk.folder('b'))).id]
        terminal.attach(desk.home)
        prompt = terminal.prompt
        terminal.attach(b)
        assert terminal.prompt is prompt and b.prompt is prompt and desk.home.prompt is None
        assert b.transcript is terminal.transcript and desk.home.transcript is None
        assert terminal._completer.commands is b.commands  # pyright: ignore[reportPrivateUsage]
    await desk.home.close('exit')


async def test_a_line_mode_terminal_has_no_composer_for_a_hidden_session_to_wait_for(tmp_path: Path) -> None:
    desk = Desk(tmp_path, settings=Settings(model=None, question_placement='composer'))
    terminal = Terminal[None, str](
        console=Console(file=io.StringIO()), transcript=TranscriptBuffer(), history=InMemoryHistory()
    )
    answers: list[AskUserResponse | None] = []
    async with desk.live.serving():
        b = desk.runtimes[(await desk.live.new(directory=desk.folder('b'))).id]
        terminal.attach(desk.home)
        terminal.attach(b)
        assert desk.home.terminal is None and desk.live.focused == b.live_session.id

        async def ask() -> None:
            answers.append(await desk.home.ask_in_composer(question_request(), approval=False, preamble=None))

        async with anyio.create_task_group() as group:
            group.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            group.cancel_scope.cancel()
    assert answers == [None], 'a line prompt never opens an editor, so nothing would ever show the request'
    await desk.home.close('exit')


async def test_the_terminal_raises_what_its_session_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    desk = Desk(tmp_path)

    async def broken() -> str:
        raise RuntimeError('the loop broke')

    monkeypatch.setattr(desk.home, 'loop', broken)
    # The editor's own task group wraps it once more; `chat` unwraps that.
    with pytest.raises(ExceptionGroup) as caught:
        await desk.home.run()
    assert caught.group_contains(RuntimeError, match='the loop broke', depth=1)
    await desk.home.close('error')


def test_sessions_opened_beside_the_terminal_print_in_its_colours() -> None:
    def colours(console: Console) -> str | None:
        terminal = Terminal[None, str](console=console, transcript=TranscriptBuffer(), history=InMemoryHistory())
        session = terminal.session_console()
        assert session.file is NOWHERE and not session.is_terminal
        return session.color_system

    assert colours(Console(file=io.StringIO(), force_terminal=True, color_system='truecolor')) == 'truecolor'
    assert colours(Console(file=io.StringIO(), color_system=None)) is None


async def test_serving_raises_what_its_block_raises(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match='from the block'):
        async with Fleet(tmp_path).live.serving():
            raise RuntimeError('from the block')


async def test_the_resume_browser_shows_a_live_session_and_wakes_it_for_its_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = Desk(tmp_path)
    home, terminal = desk.home, desk.terminal
    owner = home.tasks.owner
    reported: list[str] = []
    checked_again = anyio.Event()

    async def body() -> None:
        b = await desk.live.new(directory=desk.folder('b'))
        other = desk.runtimes[b.id]

        def reports(*, conversation_id: str) -> bool:
            # One report waits for the session shown next, once.
            if conversation_id != b.conversation.conversation_id:
                return False
            reported.append(conversation_id)
            if len(reported) > 1:
                checked_again.set()
            return len(reported) == 1

        def pick(browser: SessionBrowser) -> str:
            return b.conversation.conversation_id

        monkeypatch.setattr(SessionBrowser, 'run', pick)
        monkeypatch.setattr(owner, 'reports', reports)
        home.send_input('/resume')
        await until(desk.live, lambda: terminal.shown is other and home.idle)
        # A check that finds no report changes nothing, so `live` announces nothing and `until` would miss it.
        await checked_again.wait()
        await until(desk.live, lambda: other.idle)
        b.send_input('/exit')

    assert await desk.run(body) == 'exit'
    assert 'Showing session' in desk.shown()
    await home.close('exit')


async def test_prompts_queued_for_a_session_stay_its_own_when_the_terminal_shows_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The resume browser opens over a running turn; the prompt queued behind that turn runs in its session."""
    started, release, calls = {'home': anyio.Event()}, {'home': anyio.Event()}, {'home': 0}
    desk = Desk(tmp_path, agent=blocked('home', started, release, calls))
    home, terminal = desk.home, desk.terminal

    async def body() -> None:
        b = await desk.live.new(directory=desk.folder('b'))
        other = desk.runtimes[b.id]

        def pick(browser: SessionBrowser) -> str:
            return b.conversation.conversation_id

        monkeypatch.setattr(SessionBrowser, 'run', pick)
        home.send_input('first')
        await started['home'].wait()
        home.send_input('second')
        assert home.queued == 1
        home.send_input('/resume')
        await until(desk.live, lambda: terminal.shown is other)
        assert (home.queued, other.queued) == (1, 0)
        release['home'].set()
        await until(desk.live, lambda: calls['home'] == 2 and home.idle)
        b.send_input('/exit')

    assert await desk.run(body) == 'exit'
    (other,) = desk.runtimes.values()
    assert (prompts(home), prompts(other)) == (['first', 'second'], [])
    await home.close('exit')


async def test_a_session_shown_mid_answer_streams_the_rest_in_the_terminal(tmp_path: Path) -> None:
    streaming, release = anyio.Event(), anyio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'early words\nhalf a '
        streaming.set()
        await release.wait()
        yield 'line\nlate words\n'

    desk = Desk(tmp_path)
    desk.agents['b'] = Agent(FunctionModel(stream_function=stream))
    home, terminal = desk.home, desk.terminal

    async def body() -> None:
        b = await desk.live.new(directory=desk.folder('b'))
        other = desk.runtimes[b.id]
        b.send_input('go')
        await streaming.wait()
        home.send_input(f'/resume {b.conversation.conversation_id}')
        await until(desk.live, lambda: terminal.shown is other and home.idle)
        release.set()
        await until(desk.live, lambda: other.idle)
        b.send_input('/exit')

    assert await desk.run(body) == 'exit'
    assert 'half a line' in desk.shown() and 'late words' in desk.shown()
    assert 'early words' not in desk.shown(), 'streamed while hidden'
    await home.close('exit')


HELD = 'waits for approval to run'


async def settle(check: Callable[[], bool]) -> None:
    """Let every task run until `check` holds."""
    while not check():
        await anyio.wait_all_tasks_blocked()


async def test_a_session_shown_before_its_editor_opens_leaves_questions_to_the_picker(tmp_path: Path) -> None:
    home = Desk(tmp_path, settings=Settings(model=None, question_placement='composer')).home
    assert home.terminal is not None and home.editor is None
    assert await home.ask_in_composer(question_request(), approval=False, preamble=None) is None


@pytest.mark.parametrize('answerer', ['picker', 'composer'])
async def test_questions_keep_the_picker_unless_the_composer_is_chosen(
    tmp_path: Path, answerer: QuestionPlacement
) -> None:
    desk = Desk(tmp_path, settings=Settings(model=None, question_placement=answerer))
    home, terminal = desk.home, desk.terminal

    async def body() -> None:
        (recorder,) = [
            entry.loaded.plugin for entry in home.loader.entries() if entry.loaded and entry.name == 'recorder'
        ]
        await settle(lambda: terminal.editor is not None)
        assert terminal.editor is not None
        responses: list[AskUserResponse | None] = []

        async def ask() -> None:
            responses.append(await recorder.host.ask_in_composer(question_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await settle(lambda: bool(responses) or home.questions.menu is not None)
            if answerer == 'picker':
                assert responses == [None], 'no composer serves the session, so the picker asks'
            else:
                assert responses == [] and home.questions.menu is not None
                terminal.editor.feed('f2')
                await anyio.lowlevel.checkpoint()
                terminal.editor.feed('ctrl-c')
        if answerer == 'composer':
            (response,) = responses
            assert response is not None and response.cancelled
        home.live_session.send_input('/exit')

    assert await desk.run(body) == 'exit'


async def test_a_hidden_sessions_picker_waits_to_be_shown(tmp_path: Path) -> None:
    """With the default picker, a session the terminal does not show asks only once shown: the picker reads the
    terminal's keys, which are typed for the session it shows."""
    desk = Desk(tmp_path, settings=Settings(model=None, question_placement='picker'))
    home, terminal = desk.home, desk.terminal

    async def body() -> None:
        (recorder,) = [
            entry.loaded.plugin for entry in home.loader.entries() if entry.loaded and entry.name == 'recorder'
        ]
        await settle(lambda: terminal.editor is not None)
        b = await desk.live.new(directory=desk.folder('b'))
        await terminal.show(desk.runtimes[b.id])
        responses: list[AskUserResponse | None] = []

        async def ask() -> None:
            responses.append(await recorder.host.ask_in_composer(question_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            assert responses == [], 'the picker would read keys typed for the session shown'
            await terminal.show(home)
            await settle(lambda: bool(responses))
        assert responses == [None], 'once shown, the picker asks'
        home.live_session.send_input('/exit')

    assert await desk.run(body) == 'exit'


async def test_resuming_a_browser_session_with_a_held_command_opens_the_picker_on_its_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resuming a session that holds a command under the default picker suspends the editor and prints to its screen."""
    ran: list[str] = []
    desk = Desk(tmp_path, builtin=(RECORDER, WEB), settings=Settings(model=None, question_placement='picker'))
    desk.agents['b'] = removing_agent(tmp_path, ran)
    home, terminal = desk.home, desk.terminal

    with create_pipe_input() as qpipe:
        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.question_input.create_input', lambda: qpipe)

        async def body() -> None:
            (web,) = [entry.loaded.plugin for entry in home.loader.entries() if entry.loaded and entry.name == 'web']
            assert isinstance(web, WebPlugin)
            answerer = web.service.answerer
            b = await desk.live.new(directory=desk.folder('b'))
            other = desk.runtimes[b.id]
            b.send_input('/permissions auto')
            await until(desk.live, lambda: other.idle)
            b.send_input('clean up')
            await settle(lambda: bool(answerer.questions) or other.idle)
            assert answerer.questions and ran == []
            assert terminal.editor is not None and not terminal.editor._suspended  # pyright: ignore[reportPrivateUsage]
            home.send_input(f'/resume {b.conversation.conversation_id}')
            await until(desk.live, lambda: terminal.shown is other and home.idle)
            await settle(lambda: f'run_command {HELD}:\n{COMMAND}' in desk.shown())
            assert terminal.editor is not None and terminal.editor._suspended  # pyright: ignore[reportPrivateUsage]
            qpipe.send_text('\r')
            await until(desk.live, lambda: other.idle)
            assert ran == [COMMAND]
            assert not terminal.editor._suspended  # pyright: ignore[reportPrivateUsage]
            b.send_input('/exit')

        assert await desk.run(body) == 'exit'


async def test_a_picker_waiting_on_an_overlay_does_not_open_after_focus_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When focus moves away while a held call waited for the screen, the picker never opens unseen."""
    desk = Desk(tmp_path, builtin=(RECORDER, WEB), settings=Settings(model=None, question_placement='picker'))
    home, terminal = desk.home, desk.terminal

    with create_pipe_input() as qpipe:
        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.question_input.create_input', lambda: qpipe)

        async def body() -> None:
            (web,) = [entry.loaded.plugin for entry in home.loader.entries() if entry.loaded and entry.name == 'web']
            assert isinstance(web, WebPlugin)
            answerer = web.service.answerer
            b = await desk.live.new(directory=desk.folder('b'))
            other = desk.runtimes[b.id]
            await settle(lambda: home.editor is not None)
            decisions: list[bool] = []
            ask_now = anyio.Event()

            async def approve() -> None:
                await ask_now.wait()
                with handling(home.live_session):
                    decisions.append((await answerer.approve(held(COMMAND, 'call-1'))).approved)

            async with anyio.create_task_group() as group:
                # Start outside `overlay()` so `approve` does not inherit its re-entrancy contextvar, as a turn does.
                group.start_soon(approve)
                async with home.screen.overlay():
                    ask_now.set()
                    await settle(lambda: bool(answerer.questions))
                    await anyio.wait_all_tasks_blocked()
                    await terminal.show(other)
                await anyio.wait_all_tasks_blocked()
                assert answerer.questions and decisions == [], 'the approval stays pending in the browser'
                assert terminal.editor is not None and not terminal.editor._suspended  # pyright: ignore[reportPrivateUsage]
                assert COMMAND not in desk.shown()
                qpipe.send_text('\r')
                await anyio.wait_all_tasks_blocked()
                assert decisions == [], 'Enter in the shown session never approves the hidden session'
                (card,) = answerer.questions
                answerer.reply(card.id, None)
            assert decisions == [False]
            b.send_input('/exit')

        assert await desk.run(body) == 'exit'


async def test_resuming_another_session_stops_a_background_forks_open_picker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/resume ID` stops a background fork's open picker and detaches its key reader without resolving the browser card."""
    ran: list[str] = []
    desk = Desk(
        tmp_path,
        agent=removing_agent(tmp_path, ran),
        builtin=(RECORDER, WEB),
        settings=Settings(model=None, question_placement='picker'),
    )
    home, terminal = desk.home, desk.terminal
    opened, closed = anyio.Event(), anyio.Event()
    order: list[str] = []

    with create_pipe_input() as qpipe:
        original_close = qpipe.close
        original_attach = terminal.attach

        def open_input() -> object:
            opened.set()
            return qpipe

        def track_close() -> None:
            order.append('closed')
            closed.set()
            original_close()

        def track_attach(runtime: SessionRuntime[None, str]) -> None:
            if runtime is not home:
                order.append('attached')
            original_attach(runtime)

        monkeypatch.setattr(qpipe, 'close', track_close)
        monkeypatch.setattr(terminal, 'attach', track_attach)
        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.question_input.create_input', open_input)

        async def body() -> None:
            (web,) = [entry.loaded.plugin for entry in home.loader.entries() if entry.loaded and entry.name == 'web']
            assert isinstance(web, WebPlugin)
            answerer = web.service.answerer
            b = await desk.live.new(directory=desk.folder('b'))
            other = desk.runtimes[b.id]
            await settle(lambda: home.editor is not None)
            home.send_input('/permissions auto')
            await until(desk.live, lambda: home.idle)
            home.send_input('/fork clean up')
            await opened.wait()
            assert answerer.questions and ran == []
            assert terminal.editor is not None and terminal.editor._suspended  # pyright: ignore[reportPrivateUsage]
            home.send_input(f'/resume {b.conversation.conversation_id}')
            await until(desk.live, lambda: terminal.shown is other and not home.handling)
            assert closed.is_set() and order == ['closed', 'attached'], 'key reader detaches before focus moves'
            assert terminal.editor is not None and not terminal.editor._suspended  # pyright: ignore[reportPrivateUsage]
            assert answerer.questions and ran == [], 'the browser approval stays open'
            (card,) = answerer.questions
            answerer.reply(card.id, None)
            await home.forks.records[0].task
            assert ran == [] and not answerer.questions
            b.send_input('/exit')

        assert await desk.run(body) == 'exit'


async def test_resuming_another_session_waits_for_a_non_picker_full_screen_owner(tmp_path: Path) -> None:
    """`Terminal.show` leaves non-picker `host.full_screen()` owners running and defers focus until they finish."""
    desk = Desk(tmp_path, settings=Settings(model=None, question_placement='picker'))
    home, terminal = desk.home, desk.terminal
    entered, finish = anyio.Event(), anyio.Event()
    result: list[str] = []

    async def body() -> None:
        b = await desk.live.new(directory=desk.folder('b'))
        other = desk.runtimes[b.id]
        await settle(lambda: home.editor is not None)

        async def plugin_menu() -> None:
            async with home.screen.full():
                entered.set()
                await finish.wait()
                value = 'chosen'
            result.append(value)

        async with anyio.create_task_group() as group:
            group.start_soon(plugin_menu)
            await entered.wait()
            group.start_soon(terminal.show, other)
            await anyio.wait_all_tasks_blocked()
            assert terminal.shown is home and result == [], 'focus waits without cancelling the dialog'
            finish.set()
        assert result == ['chosen'] and terminal.shown is other
        b.send_input('/exit')

    assert await desk.run(body) == 'exit'


async def test_a_picker_asked_during_resume_redraw_waits_for_the_redraw_to_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An approval arriving while `/resume` redraws the incoming session waits until the redraw finishes."""
    desk = Desk(tmp_path, settings=Settings(model=None, question_placement='picker'))
    home, terminal = desk.home, desk.terminal
    redraw_entered, finish_redraw = anyio.Event(), anyio.Event()

    async def body() -> None:
        b = await desk.live.new(directory=desk.folder('b'))
        other = desk.runtimes[b.id]
        await settle(lambda: home.editor is not None)
        original_show = other.sessions.show_resumed

        async def slow_redraw() -> None:
            redraw_entered.set()
            await finish_redraw.wait()
            await original_show()

        monkeypatch.setattr(other.sessions, 'show_resumed', slow_redraw)
        responses: list[AskUserResponse | None] = []

        async def ask() -> None:
            responses.append(await other.ask_in_composer(question_request(), approval=True, preamble=None))

        async with anyio.create_task_group() as group:
            group.start_soon(terminal.show, other)
            await redraw_entered.wait()
            assert other.editor is not None
            group.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            assert responses == [], 'the picker must not open before show_resumed() finishes clearing the screen'
            finish_redraw.set()
        assert responses == [None]
        b.send_input('/exit')

    assert await desk.run(body) == 'exit'


class ProcessAsker(Plugin):
    """A process-scoped plugin following the `PLUGINS.md` recipe: `self.host.console`, no internal helpers."""

    scope = 'process'
    answerer: ClassVar[TerminalAnswerer | None] = None

    def __init__(self, host: PluginHost[None], settings: NoSettings) -> None:
        super().__init__(host, settings)
        ProcessAsker.answerer = TerminalAnswerer(
            full_screen=host.full_screen, console=host.console, composer=host.ask_in_composer
        )


async def test_a_process_scoped_plugin_using_host_console_opens_the_picker_for_a_resumed_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process-scoped plugin passing `self.host.console` opens the picker on the asking session after `/resume`."""
    ProcessAsker.answerer = None
    asker_plugin = PluginSettings(id='process_asker', factory=f'{__name__}:ProcessAsker')
    desk = Desk(tmp_path, builtin=(RECORDER, asker_plugin), settings=Settings(model=None, question_placement='picker'))
    home, terminal = desk.home, desk.terminal
    opened = anyio.Event()

    with create_pipe_input() as qpipe:

        def open_input() -> object:
            opened.set()
            return qpipe

        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.question_input.create_input', open_input)

        async def body() -> None:
            answerer = ProcessAsker.answerer
            assert answerer is not None
            b = await desk.live.new(directory=desk.folder('b'))
            other = desk.runtimes[b.id]
            await settle(lambda: home.editor is not None)
            responses: list[AskUserResponse] = []

            async def ask() -> None:
                with handling(other.live_session):
                    responses.append(await answerer(question_request()))

            async with anyio.create_task_group() as group:
                group.start_soon(ask)
                await anyio.wait_all_tasks_blocked()
                assert not opened.is_set() and responses == []
                home.send_input(f'/resume {b.conversation.conversation_id}')
                await until(desk.live, lambda: terminal.shown is other and home.idle)
                await anyio.wait_all_tasks_blocked()
                assert opened.is_set(), 'the resumed session opened its picker instead of parking on home NOWHERE'
                assert terminal.editor is not None and terminal.editor._suspended  # pyright: ignore[reportPrivateUsage]
                qpipe.send_text('\r')
            assert len(responses) == 1 and not responses[0].cancelled
            b.send_input('/exit')

        assert await desk.run(body) == 'exit'


async def test_terminal_answerer_keeps_an_explicit_non_session_console_when_composer_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit custom `Console` is not replaced by the handled session's console when `composer` is set."""
    desk = Desk(tmp_path, settings=Settings(model=None, question_placement='picker'))
    home = desk.home
    private = io.StringIO()

    with create_pipe_input() as qpipe:
        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.question_input.create_input', lambda: qpipe)

        async def body() -> None:
            await settle(lambda: home.editor is not None)
            answerer = TerminalAnswerer(
                full_screen=home.screen.full, console=Console(file=private), composer=home.ask_in_composer
            )
            qpipe.send_text('\r')
            with handling(home.live_session):
                response = await answerer(question_request())
            assert not response.cancelled
            assert 'Which approach?' in private.getvalue()
            assert 'Which approach?' not in desk.shown()
            home.live_session.send_input('/exit')

        assert await desk.run(body) == 'exit'


async def test_a_custom_console_picker_does_not_open_after_focus_moves_while_waiting_for_the_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Focus moving away while `_ask()` waits for the screen stops a custom-console picker from reading shared keys."""
    desk = Desk(tmp_path, settings=Settings(model=None, question_placement='picker'))
    home, terminal = desk.home, desk.terminal
    private = io.StringIO()

    with create_pipe_input() as qpipe:
        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.question_input.create_input', lambda: qpipe)

        async def body() -> None:
            b = await desk.live.new(directory=desk.folder('b'))
            other = desk.runtimes[b.id]
            await settle(lambda: home.editor is not None)
            answerer = TerminalAnswerer(
                full_screen=home.screen.full, console=Console(file=private), composer=home.ask_in_composer
            )
            responses: list[AskUserResponse] = []
            ask_now = anyio.Event()

            async def ask() -> None:
                await ask_now.wait()
                with handling(home.live_session):
                    responses.append(await answerer(question_request()))

            async with anyio.create_task_group() as group:
                group.start_soon(ask)
                async with home.screen.overlay():
                    ask_now.set()
                    await anyio.wait_all_tasks_blocked()
                    await terminal.show(other)
                await anyio.wait_all_tasks_blocked()
                assert private.getvalue() == '' and responses == [], 'hidden session must not open a picker'
                qpipe.send_text('\r')
                await anyio.wait_all_tasks_blocked()
                assert responses == [], 'Enter while another session is shown never answers the hidden session'
                await terminal.show(home)
                await anyio.wait_all_tasks_blocked()
            assert len(responses) == 1 and not responses[0].cancelled
            assert 'Which approach?' in private.getvalue()
            home.live_session.send_input('/exit')

        assert await desk.run(body) == 'exit'


async def test_a_picker_entering_during_a_pending_release_backs_off_instead_of_blocking_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If `/resume` arrives while `full()` is still draining before `picker_scope`, the picker backs off cleanly."""
    desk = Desk(tmp_path, builtin=(RECORDER, WEB), settings=Settings(model=None, question_placement='picker'))
    home, terminal = desk.home, desk.terminal
    draining, finish_drain = anyio.Event(), anyio.Event()

    @asynccontextmanager
    async def slow_take() -> AsyncGenerator[None]:
        draining.set()
        await finish_drain.wait()
        yield

    with create_pipe_input() as qpipe:
        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.question_input.create_input', lambda: qpipe)

        async def body() -> None:
            (web,) = [entry.loaded.plugin for entry in home.loader.entries() if entry.loaded and entry.name == 'web']
            assert isinstance(web, WebPlugin)
            answerer = web.service.answerer
            b = await desk.live.new(directory=desk.folder('b'))
            other = desk.runtimes[b.id]
            await settle(lambda: home.editor is not None)
            decisions: list[bool] = []

            async def approve() -> None:
                with handling(home.live_session):
                    decisions.append((await answerer.approve(held(COMMAND, 'call-drain'))).approved)

            async with anyio.create_task_group() as group:
                with home.screen.bound(slow_take):
                    group.start_soon(approve)
                    await draining.wait()
                    group.start_soon(terminal.show, other)
                    await anyio.wait_all_tasks_blocked()
                    finish_drain.set()
                    await anyio.wait_all_tasks_blocked()
                assert terminal.shown is other, 'picker backed off instead of opening and blocking /resume'
                assert COMMAND not in desk.shown()
                assert answerer.questions and decisions == []
                (card,) = answerer.questions
                answerer.reply(card.id, None)
            assert decisions == [False]
            b.send_input('/exit')

        assert await desk.run(body) == 'exit'


@pytest.mark.parametrize('answered_in', ['browser', 'terminal'])
async def test_a_hidden_sessions_approval_waits_to_be_shown_while_the_browser_can_answer(
    tmp_path: Path, answered_in: str
) -> None:
    """The approval a session asks while the terminal shows another is neither declined nor read from unseen keys."""
    ran: list[str] = []
    desk = Desk(
        tmp_path,
        agent=removing_agent(tmp_path, ran),
        builtin=(RECORDER, WEB),
        settings=Settings(model=None, question_placement='composer'),
    )
    home, terminal = desk.home, desk.terminal

    async def body() -> None:
        (web,) = [entry.loaded.plugin for entry in home.loader.entries() if entry.loaded and entry.name == 'web']
        assert isinstance(web, WebPlugin)
        answerer = web.service.answerer
        b = await desk.live.new(directory=desk.folder('b'))
        other = desk.runtimes[b.id]
        home.send_input('/permissions auto')
        home.send_input(f'/resume {b.conversation.conversation_id}')
        await until(desk.live, lambda: terminal.shown is other and home.idle)
        home.send_input('clean up')
        await settle(lambda: bool(answerer.questions) or home.idle)
        assert answerer.questions, 'the browser card stays open'
        assert terminal.editor is not None and terminal.editor.questions is other.questions
        assert other.questions.menu is None, 'the session shown is not asked'
        if answered_in == 'browser':
            (card,) = answerer.questions
            question = answerer.request(card.id).questions[0]
            answerer.reply(card.id, [AskUserAnswer(header=question.header, selected=(question.options[0].label,))])
        else:
            b.send_input(f'/resume {home.session.conversation_id}')
            await settle(lambda: terminal.shown is home and home.questions.menu is not None)
            printed = terminal.transcript.printed(width=100)
            assert printed.find(f'run_command {HELD}:\n{COMMAND}') > printed.find('Showing session'), 'once shown'
            terminal.editor.feed('f2')
            await anyio.lowlevel.checkpoint()
            terminal.editor.feed('enter')
        await until(desk.live, lambda: home.idle)
        assert ran == [COMMAND]
        (b if answered_in == 'browser' else home.live_session).send_input('/exit')

    assert await desk.run(body) == 'exit'


@pytest.mark.parametrize('placement', ['composer', 'picker'])
async def test_the_live_count_shows_a_hidden_session_waiting_on_an_approval(
    tmp_path: Path, placement: QuestionPlacement
) -> None:
    """The terminal counts other live sessions waiting on the user, excludes itself, and repaints immediately."""
    ran: list[str] = []
    desk = Desk(
        tmp_path,
        agent=removing_agent(tmp_path, ran),
        builtin=(RECORDER, WEB),
        settings=Settings(model=None, question_placement=placement),
    )
    home, terminal = desk.home, desk.terminal

    async def body() -> None:
        (web,) = [entry.loaded.plugin for entry in home.loader.entries() if entry.loaded and entry.name == 'web']
        assert isinstance(web, WebPlugin)
        answerer = web.service.answerer
        b = await desk.live.new(directory=desk.folder('b'))
        other = desk.runtimes[b.id]
        # Pin the editor clock so the idle repaint timer cannot mask a missing subscription repaint.
        assert terminal.editor is not None
        terminal.editor.clock = lambda: 0.0
        home.send_input('/permissions auto')
        home.send_input(f'/resume {b.conversation.conversation_id}')
        await until(desk.live, lambda: terminal.shown is other and home.idle)
        # A wait in the shown session itself is not counted in the live segment.
        shown_wait = b.wait_for_user('a question')
        assert toolbar(other).endswith(' 2 live')
        assert other.status.live() == '2 live'
        shown_wait()
        assert home.status.live() == '', 'hidden sessions render no live segment'
        home.send_input('clean up')
        await settle(lambda: bool(answerer.questions) or home.idle)
        assert home.live_session.waiting_for == TOOL_APPROVAL_WAIT
        assert toolbar(other).endswith(' 2 live · 1 waiting')
        assert any('2 live · 1 waiting' in line for line in desk.screen.lines())
        # A second hidden session waiting increases the count and repaints too.
        c = await desk.live.new(directory=desk.folder('c'))
        second_wait = c.wait_for_user('an ask_user question')
        assert toolbar(other).endswith(' 3 live · 2 waiting')
        assert any('3 live · 2 waiting' in line for line in desk.screen.lines())
        second_wait()
        await desk.live.close(c.id)
        assert toolbar(other).endswith(' 2 live · 1 waiting')
        (card,) = answerer.questions
        question = answerer.request(card.id).questions[0]
        answerer.reply(card.id, [AskUserAnswer(header=question.header, selected=(question.options[0].label,))])
        await until(desk.live, lambda: home.idle)
        assert ran == [COMMAND]
        assert home.live_session.waiting_for is None
        assert toolbar(other).endswith(' 2 live')
        assert any('2 live' in line and 'waiting' not in line for line in desk.screen.lines())
        b.send_input('/exit')

    assert await desk.run(body) == 'exit'


async def test_the_live_count_shows_a_terminal_only_hidden_session_waiting_on_an_approval(tmp_path: Path) -> None:
    """Without the `web` plugin, a hidden session's terminal approval still reports a wait and clears on interrupt."""
    ran: list[str] = []
    ask_user = PluginSettings(id='ask_user', factory='pydantic_ai_pax.builtin_plugins.ask_user_menu')
    desk = Desk(
        tmp_path,
        agent=removing_agent(tmp_path, ran),
        builtin=(RECORDER, ask_user),
        settings=Settings(model=None, question_placement='composer'),
    )
    home, terminal = desk.home, desk.terminal

    async def body() -> None:
        b = await desk.live.new(directory=desk.folder('b'))
        other = desk.runtimes[b.id]
        assert terminal.editor is not None
        terminal.editor.clock = lambda: 0.0
        home.send_input('/permissions auto')
        home.send_input(f'/resume {b.conversation.conversation_id}')
        await until(desk.live, lambda: terminal.shown is other and home.idle)
        home.send_input('clean up')
        await until(desk.live, lambda: home.live_session.waiting_for == TOOL_APPROVAL_WAIT)
        assert toolbar(other).endswith(' 2 live · 1 waiting')
        assert any('2 live · 1 waiting' in line for line in desk.screen.lines())
        assert home.live_session.interrupt()
        await until(desk.live, lambda: home.idle)
        assert ran == []
        assert home.live_session.waiting_for is None
        assert toolbar(other).endswith(' 2 live')
        assert any('2 live' in line and 'waiting' not in line for line in desk.screen.lines())
        b.send_input('/exit')

    assert await desk.run(body) == 'exit'


async def test_showing_a_session_again_drops_its_approvals_focus(tmp_path: Path) -> None:
    """An approval focused with F2 loses focus when another session is shown, so Enter later cannot approve it unseen."""
    ran: list[str] = []
    desk = Desk(
        tmp_path,
        agent=removing_agent(tmp_path, ran),
        builtin=(RECORDER, WEB),
        settings=Settings(model=None, question_placement='composer'),
    )
    home, terminal = desk.home, desk.terminal

    async def body() -> None:
        b = await desk.live.new(directory=desk.folder('b'))
        home.send_input('/permissions auto')
        home.send_input('clean up')
        await settle(lambda: home.questions.menu is not None)
        assert terminal.editor is not None
        terminal.editor.feed('f2')
        await anyio.lowlevel.checkpoint()
        assert home.questions.focused
        await terminal.show(desk.runtimes[b.id])
        terminal.editor.feed('f4')
        await anyio.lowlevel.checkpoint()
        await terminal.show(home)
        terminal.editor.feed('enter')
        await anyio.wait_all_tasks_blocked()
        assert ran == [] and home.questions.menu is not None, 'Enter through the open panel approved unseen'
        terminal.editor.feed('f2')
        await anyio.lowlevel.checkpoint()
        terminal.editor.feed('ctrl-c')
        await until(desk.live, lambda: home.idle)
        assert ran == []
        home.live_session.send_input('/exit')

    assert await desk.run(body) == 'exit'


async def test_closing_a_hidden_session_ends_the_approval_it_waits_to_show(tmp_path: Path) -> None:
    """Closing the session cancels its approval's wait to be shown; the command never runs."""
    ran: list[str] = []
    desk = Desk(
        tmp_path,
        agent=removing_agent(tmp_path, ran),
        builtin=(RECORDER, WEB),
        settings=Settings(model=None, question_placement='composer'),
    )
    home, terminal = desk.home, desk.terminal

    async def body() -> None:
        (web,) = [entry.loaded.plugin for entry in home.loader.entries() if entry.loaded and entry.name == 'web']
        assert isinstance(web, WebPlugin)
        answerer = web.service.answerer
        b = await desk.live.new(directory=desk.folder('b'))
        home.send_input('/permissions auto')
        home.send_input(f'/resume {b.conversation.conversation_id}')
        await until(desk.live, lambda: terminal.shown is desk.runtimes[b.id] and home.idle)
        home.send_input('clean up')
        await settle(lambda: bool(answerer.questions) or home.idle)
        assert answerer.questions, 'the approval waits for its session to be shown'
        await desk.live.close(home.live_session.id)
        await settle(lambda: not answerer.questions)
        assert ran == []
        assert [session.id for session in desk.live.listing()] == [b.id]
        b.send_input('/exit')

    assert await desk.run(body) == 'exit'
    assert terminal.home_closed


def held(command: str, call_id: str) -> PermissionRequest:
    return PermissionRequest(
        call=ToolCallPart('run_command', {'command': command}, tool_call_id=call_id),
        action='command',
        subject=command,
        reason='Asks.',
    )


async def test_an_approval_shown_again_prints_its_held_command_after_the_redraw(tmp_path: Path) -> None:
    ran: list[str] = []
    desk = Desk(
        tmp_path,
        agent=removing_agent(tmp_path, ran),
        builtin=(RECORDER, WEB),
        settings=Settings(model=None, question_placement='composer'),
    )
    home, terminal = desk.home, desk.terminal

    async def body() -> None:
        b = await desk.live.new(directory=desk.folder('b'))
        home.send_input('/permissions auto')
        home.send_input('clean up')
        await settle(lambda: home.questions.menu is not None)
        assert await home.show_live(b.conversation.conversation_id) == ''
        await terminal.show(home)
        printed = terminal.transcript.printed(width=100)
        assert printed.find(HELD) > printed.find('Showing session'), 'the redraw drops it, so it is printed after'
        assert terminal.editor is not None
        terminal.editor.feed('f2')
        await anyio.lowlevel.checkpoint()
        terminal.editor.feed('enter')
        await until(desk.live, lambda: home.idle)
        assert ran == [COMMAND]
        home.live_session.send_input('/exit')

    assert await desk.run(body) == 'exit'


async def test_an_approval_whose_turn_comes_while_hidden_prints_its_command_once_shown(tmp_path: Path) -> None:
    desk = Desk(tmp_path, builtin=(RECORDER, WEB), settings=Settings(model=None, question_placement='composer'))
    home, terminal = desk.home, desk.terminal

    async def body() -> None:
        (web,) = [entry.loaded.plugin for entry in home.loader.entries() if entry.loaded and entry.name == 'web']
        assert isinstance(web, WebPlugin)
        answerer = web.service.answerer
        b = await desk.live.new(directory=desk.folder('b'))
        await settle(lambda: home.editor is not None)

        async def approve(request: PermissionRequest) -> None:
            with handling(home.live_session):
                await answerer.approve(request)

        async with anyio.create_task_group() as group:
            group.start_soon(approve, held('rm -rf first', 'first'))
            await settle(lambda: home.questions.menu is not None)
            group.start_soon(approve, held('rm -rf second', 'second'))
            await settle(lambda: len(answerer.questions) == 2)
            assert await home.show_live(b.conversation.conversation_id) == ''
            first, second = answerer.questions
            question = answerer.request(first.id).questions[0]
            answerer.reply(first.id, [AskUserAnswer(header=question.header, selected=(question.options[0].label,))])
            await settle(lambda: len(answerer.questions) == 1 and home.questions.menu is not None)
            assert 'rm -rf second' not in terminal.transcript.printed(width=100), 'its turn came while hidden'
            await terminal.show(home)
            await anyio.wait_all_tasks_blocked()
            assert f'{HELD}:\nrm -rf second' in terminal.transcript.printed(width=100)
            answerer.reply(second.id, None)
        home.live_session.send_input('/exit')

    assert await desk.run(body) == 'exit'


async def test_a_pax_without_a_terminal_has_no_composer_to_ask_in(tmp_path: Path) -> None:
    runtime = Fleet(tmp_path).build(None)
    runtime.context.settings = runtime.context.settings.model_copy(update={'question_placement': 'composer'})
    assert runtime.terminal is None and not runtime.process.live.composer
    answers: list[AskUserResponse | None] = []

    async def ask() -> None:
        answers.append(await runtime.ask_in_composer(question_request(), approval=False, preamble=None))

    async with anyio.create_task_group() as group:
        group.start_soon(ask)
        await anyio.wait_all_tasks_blocked()
        group.cancel_scope.cancel()
    assert answers == [None]


async def test_queued_images_stay_with_their_prompt_as_the_terminal_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prompts queued with images behind running turns keep them, whether the terminal leaves or shows their session."""
    started = {name: anyio.Event() for name in ('home', 'b')}
    release = {name: anyio.Event() for name in ('home', 'b')}
    calls = {'home': 0, 'b': 0}
    desk = Desk(tmp_path, agent=blocked('home', started, release, calls))
    desk.agents['b'] = blocked('b', started, release, calls)
    home, terminal = desk.home, desk.terminal
    red, blue = BinaryContent(b'red', media_type='image/png'), BinaryContent(b'blue', media_type='image/png')
    green = BinaryContent(b'green', media_type='image/png')

    async def body() -> None:
        b = await desk.live.new(directory=desk.folder('b'))
        other = desk.runtimes[b.id]

        def pick(browser: SessionBrowser) -> str:
            return b.conversation.conversation_id

        monkeypatch.setattr(SessionBrowser, 'run', pick)
        home.send_input('first')
        b.send_input('first')
        await started['home'].wait()
        await started['b'].wait()
        # Home's in the terminal's editor, B's in its inbox; then the resume browser, open over the turn, shows B.
        home.send_input('home look', images=[red])
        b.send_input('b look', images=[blue])
        # As a prompt rejected for want of a model keeps its images for the retry.
        rejected = f'retry {home.images.attach([green])}'
        home.images.retry_text = rejected
        home.send_input('/resume')
        await until(desk.live, lambda: terminal.shown is other)
        held = {
            name: sorted(image.data for image in images.pending.values())
            for name, images in [('home', home.images), ('terminal', terminal.images)]
        }
        assert held == {'home': [b'green', b'red'], 'terminal': [b'blue']}, 'no image is held, and counted, twice'
        assert home.images.retry_text == rejected and home.images.resolve(rejected)[1] == [green]
        assert terminal.images.retry_text == '', 'it went with its session, not left for the one shown'
        release['home'].set()
        release['b'].set()
        await until(desk.live, lambda: calls == {'home': 2, 'b': 2} and home.idle and other.idle)
        b.send_input('/exit')

    assert await desk.run(body) == 'exit'
    (other,) = desk.runtimes.values()
    assert (user_content(home), user_content(other)) == (
        ['first', ['home look', red]],
        ['first', ['b look', blue]],
    )
    await home.close('exit')


def user_content(runtime: SessionRuntime[None, str]) -> list[str | Sequence[UserContent]]:
    return [
        part.content
        for message in runtime.session.messages
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]


def prompts(runtime: SessionRuntime[None, str]) -> list[str]:
    return [
        part.content
        for message in runtime.session.messages
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]


async def test_clai2_web_keeps_its_terminal_on_the_session_it_started_with(tmp_path: Path) -> None:
    fleet = Fleet(tmp_path)
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=SurfaceTerminal(width=100, height=30), width=100, height=30),
        settings=None,
        store=None,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=fleet.folder('web'),
        process=fleet.process,
    )
    assert shell.terminal is not None and shell.editor is None
    assert not shell.terminal.shows_others
    assert await shell.show_live(shell.session.conversation_id) is None
    await shell.close('exit')


class Opener(Plugin):
    """A process-wide plugin that keeps `host.live`, as the web UI does, to open sessions beside the terminal's."""

    scope = 'process'
    live: ClassVar[list[LiveSessions]] = []
    started: ClassVar[anyio.Event] = anyio.Event()

    async def on_session_start(self, event: SessionStart) -> None:
        assert self.host.live is not None
        Opener.live.append(self.host.live)
        Opener.started.set()


async def test_chat_opens_sessions_for_the_browser_beside_the_terminal(tmp_path: Path) -> None:
    """Opened beside the terminal's, a session gets the settings of its folder and moves the terminal's focus."""
    Opener.live.clear()
    Opener.started = anyio.Event()
    screen = SurfaceTerminal(width=100, height=30)
    elsewhere = tmp_path / 'elsewhere'
    (elsewhere / '.git').mkdir(parents=True)
    (elsewhere / '.clai').mkdir()
    (elsewhere / '.clai' / 'settings.json').write_text('{"instructions": "Work elsewhere."}')
    seen: list[dict[str, JsonValue]] = []

    def settings_for(project: ProjectSettings) -> Settings:
        seen.append(project.pending)  # Not approved, so it waits; read from that folder all the same.
        return Settings(model='test')

    async def drive() -> None:
        await Opener.started.wait()
        live = Opener.live[0]
        assert isinstance(live, LiveRuntimes)
        (home,) = live.listing()
        b = await live.new(directory=elsewhere)
        here = await live.new()
        assert b.directory == elsewhere.resolve() and here.directory == home.directory
        home.send_input(f'/resume {b.conversation.conversation_id}')
        await until(live, lambda: live.focused == b.id)
        # The session Pax started with ends first, from the browser; the terminal goes on showing the other.
        home.send_input('/exit')
        await until(live, lambda: home not in live.listing())
        b.send_input('/exit')

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(20):
        async with anyio.create_task_group() as group:
            group.start_soon(drive)
            await chat(
                Agent(TestModel()),
                deps=None,
                console=Console(file=screen, force_terminal=True, width=100, height=30),
                store=SettingsStore(tmp_path / 'config.db'),
                builtin_plugins=[PluginSettings(id='opener', factory=f'{__name__}:Opener')],
                settings_for=settings_for,
            )
    assert seen == [{'run.instructions': 'Work elsewhere.'}, {}]
    assert 'Showing session' in '\n'.join([*screen.history, *screen.lines()])


@pytest.mark.parametrize(
    'error, hinted',
    [(RuntimeError('broken source'), False), (ImportError('broken source', name='pydantic_ai_harness.coder'), True)],
)
async def test_a_failed_reload_from_a_shown_session_keeps_its_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, hinted: bool
) -> None:
    """Only a harness that failed to import points at a restart: `/reload` doesn't refresh it."""
    Opener.live.clear()
    Opener.started = anyio.Event()
    screen = SurfaceTerminal(width=100, height=30)

    def broken(build: Callable[[], object]) -> object:
        raise error

    monkeypatch.setattr('pydantic_ai_pax.app.reload_pax', broken)
    conversations: list[str] = []

    async def drive() -> None:
        await Opener.started.wait()
        live = Opener.live[0]
        assert isinstance(live, LiveRuntimes)
        (home,) = live.listing()
        b = await live.new()
        b.send_input('hello')
        await until(live, lambda: b.session_id is not None and not b.running)
        conversations.append(b.conversation.conversation_id)
        home.send_input(f'/resume {conversations[0]}')
        await until(live, lambda: live.focused == b.id)
        # Pax starts again in the session it started with, whose plugins load once its conversation is chosen.
        Opener.started = anyio.Event()
        b.send_input('/reload')
        await Opener.started.wait()
        (again,) = live.listing()
        assert again.conversation.conversation_id == conversations[0]
        served = live.runtime(again.conversation.conversation_id)
        assert isinstance(served, SessionRuntime)
        runtime = cast(SessionRuntime[None, str], served)
        # Closed for the reload, it hears titles and task events again, once.
        assert runtime.process.namer.listeners.count(runtime.sessions.named) == 1
        assert runtime.process.tasks.views.count(runtime.tasks) == 1
        again.send_input('/exit')

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(20):
        async with anyio.create_task_group() as group:
            group.start_soon(drive)
            await chat(
                Agent(TestModel()),
                deps=None,
                console=Console(file=screen, force_terminal=True, width=100, height=30),
                store=SettingsStore(tmp_path / 'config.db'),
                builtin_plugins=[PluginSettings(id='opener', factory=f'{__name__}:Opener')],
            )
    shown = '\n'.join([*screen.history, *screen.lines()])
    assert f'Reload failed: {type(error).__name__}: broken source' in shown
    assert ('Harness is not refreshed by /reload.' in shown) is hinted


async def test_showing_another_session_leaves_none_of_the_hidden_sessions_editor_state(tmp_path: Path) -> None:
    """A live switch hands the hidden session its queue and wakeup, and the one shown a clean composer."""
    started, release, calls = {'home': anyio.Event()}, {'home': anyio.Event()}, {'home': 0}
    desk = Desk(tmp_path, agent=blocked('home', started, release, calls))
    home, terminal = desk.home, desk.terminal

    async def body() -> None:
        b = await desk.live.new(directory=desk.folder('b'))
        other = desk.runtimes[b.id]
        await settle(lambda: home.editor is not None)
        home.send_input('go')
        await started['home'].wait()
        editor = terminal.editor
        assert editor is not None
        editor.buffer.replace('draft')
        editor.submit('queued')
        (entry,) = editor.queued_prompts()
        editor.edit_queue_entry(entry)
        editor.buffer.replace('edited')
        editor.search('ctrl-r')
        editor.submit(KeyboardInterrupt())
        editor.wake()
        editor.feed('ctrl-x')
        editor.queue_panel.open, editor.notice = True, 'notice'
        editor._recall_queue, editor._recall_target = [entry], entry  # pyright: ignore[reportPrivateUsage]
        editor._completions, editor._last_escape = [Completion('x')], 0.0  # pyright: ignore[reportPrivateUsage]
        editor.calibration.start()
        history = editor.buffer.history
        terminal.attach(other)
        assert editor.drafts == ('',) and editor.buffer.search is None and editor.buffer.history is history
        assert not (editor.queue_panel.open or editor.calibration.test or editor.notice)
        assert not (
            editor._chord_prefix  # pyright: ignore[reportPrivateUsage]
            or editor._submissions  # pyright: ignore[reportPrivateUsage]
            or editor._wake_pending  # pyright: ignore[reportPrivateUsage]
            or editor._last_escape is not None  # pyright: ignore[reportPrivateUsage]
            or editor._completions  # pyright: ignore[reportPrivateUsage]
            or editor._recall_queue  # pyright: ignore[reportPrivateUsage]
            or editor._recall_target  # pyright: ignore[reportPrivateUsage]
            or editor._search_target  # pyright: ignore[reportPrivateUsage]
        )
        assert home.queued == 1 and home._inbox.take_wake()  # pyright: ignore[reportPrivateUsage]
        editor.accept()
        assert editor.buffer.text == '', 'no hidden draft comes back'
        release['home'].set()
        b.send_input('/exit')

    assert await desk.run(body) == 'exit'
    await home.close('exit')
