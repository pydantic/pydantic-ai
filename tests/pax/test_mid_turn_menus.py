"""Menus opened while a turn streams: the run's output waits behind the menu, in order."""

import asyncio
import io
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Generator, Sequence
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import anyio
import pytest
from anyio.to_thread import run_sync as in_worker
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from pydantic import JsonValue
from rich.console import Console
from rich.text import Text
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent, ModelRequestContext, RunContext
from pydantic_ai.capabilities import AbstractCapability, Hooks
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai_pax import Session, chat
from pydantic_ai_pax.builtin_plugins.compaction import CompactionPlugin
from pydantic_ai_pax.builtin_plugins.day_ai import DayAIPlugin
from pydantic_ai_pax.builtin_plugins.google_workspace import GoogleWorkspacePlugin
from pydantic_ai_pax.builtin_plugins.grain import GrainPlugin
from pydantic_ai_pax.builtin_plugins.linear import LinearPlugin
from pydantic_ai_pax.builtin_plugins.logfire_mcp import LogfireMCPPlugin
from pydantic_ai_pax.builtin_plugins.notion import NotionPlugin
from pydantic_ai_pax.builtin_plugins.ordinal import OrdinalPlugin
from pydantic_ai_pax.builtin_plugins.posthog import PostHogPlugin
from pydantic_ai_pax.builtin_plugins.pylon import PylonPlugin
from pydantic_ai_pax.builtin_plugins.sandbox import SandboxPlugin
from pydantic_ai_pax.builtin_plugins.timers import TimersPlugin
from pydantic_ai_pax.builtin_plugins.web import WebPlugin
from pydantic_ai_pax.builtin_plugins.workspaces import WorkspacesPlugin
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.commands import Command, Commands
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Plugin, PluginHost, SessionEnd, collect, load_plugin, prepare_plugin
from pydantic_ai_pax.plugins.loader import TURN_NOTICE
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.session_settings import SessionSettings
from pydantic_ai_pax.runtime.session_workspace import SessionWorkspace
from pydantic_ai_pax.ui.menus import dialogs
from pydantic_ai_pax.ui.menus.field_menu import FieldMenu
from pydantic_ai_pax.ui.menus.key_menu import KeysSource
from pydantic_ai_pax.ui.menus.menu_worker import holding_output, run_worker
from pydantic_ai_pax.ui.menus.model_menu import ModelSettingsSource
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptBuffer
from pydantic_ai_pax.ui.prompt.screen import Screen
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN
from tests.pax.menu_script import Script, pick
from tests.pax.surface_terminal import scrollback
from tests.pax.test_tasks import task


def test_only_bare_opted_in_commands_run_during_a_turn() -> None:
    commands = Commands()
    commands.register(Command(name='menu', description='', handler=lambda _: '', during_turn=True))
    commands.register(Command(name='plain', description='', handler=lambda _: ''))
    commands.register(
        Command(name='sub', description='', handler=lambda _: '', during_turn_subcommands=('add',)),
    )
    commands.register(
        Command(name='apply', description='', handler=lambda _: '', during_turn=True, args_during_turn=True)
    )
    commands.register(Command(name='args', description='', handler=lambda _: '', args_during_turn=True))
    assert commands.runs_during_turn('/menu')
    assert not commands.runs_during_turn('/menu value')
    assert not commands.runs_during_turn('/sub')
    assert commands.runs_during_turn('/sub add')
    assert not commands.runs_during_turn('/sub other')
    assert not commands.runs_during_turn('/sub add value')
    assert not commands.runs_during_turn('/unknown add')
    assert commands.runs_during_turn('/apply')
    assert commands.runs_during_turn('/apply some value')
    assert not commands.runs_during_turn('/args')
    assert commands.runs_during_turn('/args value')
    assert not commands.runs_during_turn('/plain')
    assert not commands.runs_during_turn('/unknown')
    assert not commands.runs_during_turn('/tmp/menu')
    assert not commands.runs_during_turn('menu')


def _host(name: str, settings: dict[str, JsonValue] | None = None) -> PluginHost[None]:
    return PluginHost(name=name, console=Console(file=io.StringIO()), settings=settings or {})


async def test_key_login_resume_and_plugin_settings_menus_open_mid_turn(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'other.db')
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model='test'),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    assert all(shell.commands.runs_during_turn(text) for text in ('/keys', '/login', '/resume'))
    keys = shell.commands.get('keys')
    assert keys is not None and keys.menu is not None
    source = keys.menu().source
    assert isinstance(source, KeysSource) and source.store is store
    assert not any(shell.commands.runs_during_turn(text) for text in ('/login openai-codex', '/resume ID'))

    for name, loaded in (
        ('google_workspace', load_plugin(GoogleWorkspacePlugin, _host('google_workspace'))),
        ('grain', await prepare_plugin(GrainPlugin, _host('grain'))),
        ('pylon', load_plugin(PylonPlugin, _host('pylon'))),
    ):
        assert loaded.commands.runs_during_turn(f'/{name}')
        assert not loaded.commands.runs_during_turn(f'/{name} status')


async def test_run_worker_holds_output_only_while_the_widget_runs() -> None:
    log: list[str] = []

    @contextmanager
    def hold(*, leave_screen: bool) -> Generator[None]:
        log.append(f'hold leave_screen={leave_screen}')
        yield
        log.append('replay')

    with holding_output(hold):
        assert await run_worker(lambda: log.append('menu') or 'done') == 'done'
        await run_worker(lambda: log.append('inline'), inline=True)
    await run_worker(lambda: log.append('unheld'))
    assert log == [
        'hold leave_screen=True',
        'menu',
        'replay',
        'hold leave_screen=False',
        'inline',
        'replay',
        'unheld',
    ]


async def test_overlay_takes_turns_with_widgets_without_pausing_the_stream() -> None:
    log: list[str] = []
    screen = Screen()
    asked, entered = anyio.Event(), anyio.Event()

    @asynccontextmanager
    async def take() -> AsyncGenerator[None]:
        log.append('paused stream')
        yield

    async def question() -> None:
        # The agent's run started before the menu, so its tool calls are not the menu's own code.
        await asked.wait()
        async with screen.full():
            entered.set()

    with screen.bound(take):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(question)
            async with screen.overlay():
                asked.set()
                await anyio.wait_all_tasks_blocked()
                assert not entered.is_set()
                assert log == []
            await entered.wait()
    assert log == ['paused stream']


def test_session_changes_saved_during_a_turn_wait_for_it_to_end() -> None:
    session = Session(Agent(TestModel()), deps=None)
    applied = SessionSettings(session=session, console=Console(file=io.StringIO()), settings=Settings())
    applied('model', Settings(model='test:first'))
    assert session.model == 'test:first'
    with applied.turn():
        applied('model', Settings(model='test:second'))
        applied('run.tool_retries', Settings(tool_retries=7))
        applied('model', Settings(model='test:third'))
        applied('run.instructions', Settings(instructions='Be brief.'))
        applied('run.interrupt_note', Settings(interrupt_note='Stopped.'))
        applied('display.theme', Settings(theme='default'))
        assert (session.model, session.tool_retries, session.instructions) == ('test:first', None, '')
        assert session.interrupt_note == ''
    assert (session.model, session.tool_retries, session.instructions) == ('test:third', 7, 'Be brief.')
    assert session.interrupt_note == 'Stopped.'
    applied('run.request_limit', Settings(request_limit=12))
    assert session.usage_limits is not None and session.usage_limits.request_limit == 12


async def test_model_settings_saved_mid_turn_reach_the_running_models_next_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit saved from a menu worker thread while a tool runs applies to the same turn's next request."""
    working, finish, streamed, done = anyio.Event(), anyio.Event(), anyio.Event(), anyio.Event()

    class Surface(PromptSurface):
        def changed(self) -> None:
            super().changed()
            if 'Finished work' in _plain(self.transcript):
                streamed.set()

    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.PromptSurface', Surface)
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings('test', {'seed': 1})
    seen: list[ModelSettings | None] = []
    hooks = Hooks[None]()

    @hooks.on.before_model_request
    async def capture(ctx: RunContext[None], request_context: ModelRequestContext) -> ModelRequestContext:
        seen.append(request_context.model_settings)
        return request_context

    def edit() -> str:
        source = ModelSettingsSource(store, 'test')
        row = FieldMenu(source).row_for('max_tokens')
        assert row is not None
        return source.apply(row, '42')

    async def model_settings(args: list[str]) -> str:
        saved = await run_worker(edit)
        finish.set()
        return saved

    agent = Agent(TestModel(call_tools=['work'], custom_output_text='Finished work'), deps_type=type(None))

    @agent.tool_plain
    async def work() -> str:
        working.set()
        await finish.wait()
        return 'done'

    output = io.StringIO()
    menu = Command(name='edit_settings', description='Edit', handler=model_settings, during_turn=True)

    async def run() -> None:
        await chat(
            agent,
            deps=None,
            plugins=[hooks, _MenuCommand(menu)],
            console=Console(file=output, force_terminal=True, width=80, height=24),
            store=store,
        )
        done.set()

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(10):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run)
            pipe.send_text('start\r')
            await working.wait()
            pipe.send_text('/edit_settings\r')
            await streamed.wait()
            pipe.send_text('/exit\r')
            await done.wait()
    assert seen == [{'cache': True, 'seed': 1}, {'cache': True, 'seed': 1, 'max_tokens': 42}]
    assert 'Saved max_tokens for test.' in output.getvalue()


class _MenuCommand(AbstractCapability[None]):
    def __init__(self, menu: Command) -> None:
        self.menu = menu

    def get_commands(self, context: CommandContext) -> Sequence[Command]:
        return (self.menu,)


async def test_menu_opened_mid_turn_holds_the_run_output_until_it_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _open_menu_mid_turn(tmp_path, monkeypatch)


def test_menu_opens_mid_turn_on_a_plain_asyncio_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI uses `asyncio.run`, so key callbacks run with no task and no anyio backend marker."""
    asyncio.run(_open_menu_mid_turn(tmp_path, monkeypatch))


async def _open_menu_mid_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    working, finish, streamed, done = anyio.Event(), anyio.Event(), anyio.Event(), anyio.Event()
    opened, close = threading.Event(), threading.Event()

    class Surface(PromptSurface):
        def changed(self) -> None:
            super().changed()
            if 'Finished work' in _plain(self.transcript):
                streamed.set()

    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.PromptSurface', Surface)

    def menu() -> str:
        opened.set()
        close.wait(5)
        return 'menu closed'

    async def open_menu(args: list[str]) -> str:
        return await run_worker(menu)

    agent = Agent(TestModel(call_tools=['work'], custom_output_text='Finished work'), deps_type=type(None))

    @agent.tool_plain
    async def work() -> str:
        working.set()
        await finish.wait()
        return 'done'

    output = io.StringIO()

    async def run() -> None:
        await chat(
            agent,
            deps=None,
            plugins=[_MenuCommand(Command(name='menu', description='Menu', handler=open_menu, during_turn=True))],
            console=Console(file=output, force_terminal=True, width=80, height=24),
            store=SettingsStore(tmp_path / 'config.db'),
        )
        done.set()

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(10):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run)
            pipe.send_text('start\r')
            await working.wait()
            pipe.send_text('/menu\r')
            assert await in_worker(opened.wait, 5)
            finish.set()
            await streamed.wait()
            assert 'Finished work' not in output.getvalue()
            close.set()
            pipe.send_text('/exit\r')
            await done.wait()
    text = Text.from_ansi(scrollback(output.getvalue())).plain
    assert text.index('> /menu') < text.index('Finished work') < text.index('menu closed') < text.index('Goodbye.')


def test_only_opted_in_available_commands_run_live() -> None:
    commands = Commands()
    commands.register(Command(name='slow', description='Slow', handler=lambda args: 'done', live=True))
    commands.register(
        Command(name='hidden', description='Hidden', handler=lambda args: 'done', live=True, available=lambda: False)
    )
    commands.register(Command(name='menu', description='Menu', handler=lambda args: 'done'))
    assert commands.runs_live('/slow focus words')
    assert not commands.runs_live('/hidden')
    assert not commands.runs_live('/menu')
    assert not commands.runs_live('/missing')
    assert not commands.runs_live('/')


async def test_live_command_keeps_the_editor_working_and_cancellable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow command such as `/compact` keeps the prompt on screen with the spinner and stops on Ctrl+C.

    The draft typed meanwhile shows while it runs and is still there once it stops.
    """
    started, working, drafted, kept, done = (anyio.Event() for _ in range(5))

    class Surface(PromptSurface):
        def paint(self, rows: tuple[str, ...], *, select_pinned: bool = False) -> None:
            plain = [Text.from_ansi(row).plain.rstrip() for row in rows]
            busy = any(row.startswith('─ Working ') for row in plain)
            if started.is_set() and busy:
                working.set()
                if '❯ keep me' in plain:
                    drafted.set()
            elif drafted.is_set() and '❯ keep me' in plain:
                kept.set()
            super().paint(rows, select_pinned=select_pinned)

    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.PromptSurface', Surface)

    async def slow(args: list[str]) -> str:
        if args:
            return f'finished {args[0]}'
        started.set()
        await anyio.sleep_forever()
        raise AssertionError('unreachable')  # pragma: no cover

    output = io.StringIO()

    async def run() -> None:
        await chat(
            Agent(TestModel(), deps_type=type(None)),
            deps=None,
            plugins=[_MenuCommand(Command(name='slow', description='Slow', handler=slow, live=True))],
            console=Console(file=output, force_terminal=True, width=80, height=24),
            store=SettingsStore(tmp_path / 'config.db'),
        )
        done.set()

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(10):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run)
            pipe.send_text('/slow quickly\r')
            pipe.send_text('/slow\r')
            await working.wait()
            pipe.send_text('keep me')
            await drafted.wait()
            pipe.send_text('\x1b')
            await kept.wait()
            pipe.send_text('\x15/exit\r')
            await done.wait()
    text = Text.from_ansi(scrollback(output.getvalue())).plain
    assert text.index('finished quickly') < text.index('Command cancelled.') < text.index('Goodbye.')


class _SubmitThenWait(Plugin):
    def get_commands(self) -> Sequence[Command]:
        async def submit(args: list[str]) -> str:
            self.host.submit_prompt('run me')
            await anyio.sleep_forever()
            raise AssertionError('unreachable')  # pragma: no cover

        return (Command(name='submit', description='Submit, then wait', handler=submit, live=True),)


async def test_cancelling_a_command_discards_the_prompt_it_submitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prompt from `host.submit_prompt` runs only once its command returns, so Esc on the command drops it."""
    working, stopped, done = (anyio.Event() for _ in range(3))

    class Surface(PromptSurface):
        def paint(self, rows: tuple[str, ...], *, select_pinned: bool = False) -> None:
            busy = any(Text.from_ansi(row).plain.startswith('─ Working ') for row in rows)
            if busy:
                working.set()
            elif working.is_set():
                stopped.set()
            super().paint(rows, select_pinned=select_pinned)

    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.PromptSurface', Surface)
    requests: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
        requests.append(messages)
        return ModelResponse(parts=[TextPart('ran')])

    output = io.StringIO()

    async def run() -> None:
        await chat(
            Agent(FunctionModel(respond), deps_type=type(None)),
            deps=None,
            console=Console(file=output, force_terminal=True, width=80, height=24),
            store=SettingsStore(tmp_path / 'config.db'),
            builtin_plugins=(PluginSettings(id='submitter', factory=f'{__name__}:{_SubmitThenWait.__qualname__}'),),
        )
        done.set()

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(10):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run)
            pipe.send_text('/submit\r')
            await working.wait()
            pipe.send_text('\x1b')
            await stopped.wait()
            pipe.send_text('/exit\r')
            await done.wait()
    assert requests == []
    text = Text.from_ansi(scrollback(output.getvalue())).plain
    assert text.index('Command cancelled.') < text.index('Goodbye.')


async def test_overlay_commands_take_the_screen_without_waiting_for_themselves() -> None:
    """Plugin code a mid-turn `/plugins` runs, here or from its menu thread, already owns the screen."""
    screen = Screen()
    taken: list[str] = []
    asked, entered = anyio.Event(), anyio.Event()

    @asynccontextmanager
    async def take() -> AsyncGenerator[None]:
        taken.append('stream paused')
        yield

    async def from_tool() -> None:
        await asked.wait()
        async with screen.full():
            entered.set()

    def from_menu_thread(loop: asyncio.AbstractEventLoop) -> None:
        async def action() -> None:
            async with screen.full():
                taken.append('menu action')

        asyncio.run_coroutine_threadsafe(action(), loop).result()

    with screen.bound(take):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(from_tool)
            async with screen.overlay():
                asked.set()
                async with screen.full():
                    taken.append('configure')
                loop = asyncio.get_running_loop()
                await run_worker(lambda: from_menu_thread(loop))
                await anyio.wait_all_tasks_blocked()
                assert not entered.is_set()
            await entered.wait()
            async with screen.full():
                taken.append('later')
    assert taken == ['configure', 'menu action', 'stream paused', 'stream paused', 'later']


ALPHA = """
from pydantic_ai.capabilities import Hooks
from pydantic_ai_pax.plugins import Plugin, SessionEnd


class Alpha(Plugin):
    def get_capabilities(self):
        return (Hooks(),)

    async def on_session_end(self, event: SessionEnd) -> None:
        self.host.console.print('alpha ended')
"""


@pytest.mark.parametrize('delegating', [False, True])
async def test_plugins_typed_mid_turn_apply_at_once_and_end_after_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delegating: bool
) -> None:
    """`/plugins` with arguments runs as soon as it is entered; the turn keeps what it bound until it ends."""
    working, finish, applied, done = anyio.Event(), anyio.Event(), anyio.Event(), anyio.Event()
    written: list[str] = []
    reply = 'Plugin changes wait for delegated tasks' if delegating else 'Disabled alpha.'

    class Surface(PromptSurface):
        def write(self, text: str) -> int:
            written.append(text)
            if reply in ''.join(written):
                applied.set()
            return super().write(text)

    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.PromptSurface', Surface)
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'alpha.py').write_text(ALPHA)
    agent = Agent(TestModel(call_tools=['work'], custom_output_text='Finished work'), deps_type=type(None))
    output = io.StringIO()
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, force_terminal=True, width=120, height=24),
        settings=None,
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
    )

    @agent.tool_plain
    async def work() -> str:
        if delegating:
            child = task(conversation_id=shell.session.summary.id)
            shell.tasks.owner.records[child.id] = child
        working.set()
        await finish.wait()
        shell.tasks.owner.records.clear()
        return 'done'

    async def run() -> None:
        await shell.loader.load_all()
        assert await shell.run() == 'exit'
        await shell.loader.close('exit')
        done.set()

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(10):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run)
            pipe.send_text('start\r')
            await working.wait()
            pipe.send_text('/plugins disable alpha\r')
            await applied.wait()
            assert 'alpha ended' not in ''.join(written)
            assert [plugin.enabled for plugin in store.plugins()] == ([] if delegating else [False])
            finish.set()
            pipe.send_text('/exit\r')
            await done.wait()
    # The queued `/exit` echoes once the turn is over and its plugin hooks have run.
    text = Text.from_ansi(output.getvalue()).plain
    assert text.index('> /plugins disable alpha') < text.index(reply) < text.index('> /exit')
    if delegating:
        assert TURN_NOTICE not in text
        assert text.index('Goodbye.') < text.index('alpha ended')
    else:
        assert f'Disabled alpha.\n{TURN_NOTICE}' in text
        assert text.index(reply) < text.index('alpha ended') < text.index('> /exit')


@pytest.mark.parametrize('command', ['/cost', '/usage'])
async def test_usage_reports_answer_mid_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str) -> None:
    """`/cost` and `/usage` only read the retained history, so they report it at once instead of queueing."""
    working, finish, reported, done = anyio.Event(), anyio.Event(), anyio.Event(), anyio.Event()
    written: list[str] = []
    surfaces: list[PromptSurface] = []

    class Surface(PromptSurface):
        def write(self, text: str) -> int:
            written.append(text)
            surfaces.append(self)
            if 'Retained history cost' in ''.join(written):
                reported.set()
            return super().write(text)

    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.PromptSurface', Surface)

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        # The first prompt is answered at once, so the second turn's report has a finished turn to show.
        if len(messages) == 1:
            yield 'First answer'
        elif isinstance(messages[-1].parts[-1], UserPromptPart):
            yield {0: DeltaToolCall(name='work', json_args='{}')}
        else:
            yield 'Finished work'

    agent = Agent(FunctionModel(stream_function=respond), deps_type=type(None))

    @agent.tool_plain
    async def work() -> str:
        working.set()
        await finish.wait()
        return 'done'

    output = io.StringIO()
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, force_terminal=True, width=120, height=24),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
    )

    async def run() -> None:
        await shell.loader.load_all()
        assert await shell.run() == 'exit'
        await shell.loader.close('exit')
        done.set()

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(10):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run)
            pipe.send_text('first\r')
            pipe.send_text('second\r')
            await working.wait()
            pipe.send_text(f'{command}\r')
            await reported.wait()
            finish.set()
            pipe.send_text('/exit\r')
            await done.wait()
    # The transcript keeps rows in the order they were shown; the printed copy moves the finished turn's rows.
    text = _plain(surfaces[-1].transcript)
    assert text.index(f'> {command}') < text.index('Retained history cost') < text.index('> /exit')
    # Mid-turn, the report covers the turn that finished, not the running one.
    assert 'over 1 request.' in text


def _plain(transcript: TranscriptBuffer) -> str:
    """Streamed Markdown lands in the transcript, not in `write`."""
    return Text.from_ansi('\n'.join(transcript.frame(width=200, height=500).rows)).plain


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_speculation_toggled_mid_turn_shows_at_once_and_binds_on_the_next_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`Ctrl+X Ctrl+S` saves the switch and repaints at once; the running turn keeps its tools."""
    working, finish, noticed, answered, done = (anyio.Event() for _ in range(5))
    frames: list[str] = []

    class Surface(PromptSurface):
        def changed(self) -> None:
            super().changed()
            if _plain(self.transcript).count('Finished work') >= 2:
                answered.set()

        def paint(self, rows: tuple[str, ...], *, select_pinned: bool = False) -> None:
            frames.append('\n'.join(Text.from_ansi(row).plain for row in rows))
            if 'this turn keeps its tools' in frames[-1]:
                noticed.set()
            super().paint(rows, select_pinned=select_pinned)

    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.PromptSurface', Surface)
    store = SettingsStore(tmp_path / 'config.db')
    tools: list[list[str]] = []
    hooks = Hooks[None]()

    @hooks.on.before_model_request
    async def capture(ctx: RunContext[None], request_context: ModelRequestContext) -> ModelRequestContext:
        tools.append(sorted(tool.name for tool in request_context.model_request_parameters.function_tools))
        return request_context

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='work', json_args='{}')}
        else:
            yield 'Finished work'

    agent = Agent(FunctionModel(stream_function=respond), deps_type=type(None))

    @agent.tool_plain
    async def work() -> str:
        working.set()
        await finish.wait()
        return 'done'

    async def run() -> None:
        await chat(
            agent,
            deps=None,
            plugins=[hooks],
            console=Console(file=io.StringIO(), force_terminal=True, width=120, height=24),
            store=store,
        )
        done.set()

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(10):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run)
            pipe.send_text('start\r')
            await working.wait()
            pipe.send_text('\x18\x13')
            await noticed.wait()
            assert store.overrides() == {'run.speculative_code_mode': True}
            assert 'Speculative Execution  0 hits' in frames[-1]
            assert 'on from the next prompt' in frames[-1]
            finish.set()
            # The follow-up key, so the prompt is its own turn even if the first one is still running.
            pipe.send_text('again\x1b\r')
            await answered.wait()
            assert 'next prompt' not in frames[-1]
            pipe.send_text('/exit\r')
            await done.wait()
    first, after_tool, next_prompt = tools
    assert first == after_tool == ['work']
    assert 'run_code' in next_prompt and 'work' not in next_prompt


async def test_non_blocking_commands_run_during_turn(tmp_path: Path) -> None:
    """Every agreed non-blocking command runs mid-turn while state-changing/ordered forms stay queued."""
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model='openai-codex:gpt-6-astra'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    SessionWorkspace(
        session=shell.session,
        context=shell.context,
        loader=shell.loader,
        status=shell.status,
        settings=lambda _: Settings(),
    ).attach(sessions=shell.sessions, commands=shell.commands)

    allowed_shell = (
        '/config',
        '/config show',
        '/help',
        '/help extra',
        '/forks',
        '/cd',
        '/trust',
        '/project',
        '/project list',
        '/spinner',
        '/spinner dots',
        '/spinner zoomies 0.1',
        '/spinner init',
        '/effort',
        '/effort high',
        '/effort reset',
        '/fast',
        '/fast on',
        '/fast off',
        '/fast ultrafast',
    )
    queued_shell = (
        '/config get model',
        '/config set display.thinking false',
        '/config reset display.thinking',
        '/forks extra',
        '/cd /tmp',
        '/trust yes',
        '/trust no',
        '/project approve all',
        '/project revoke all',
        '/project list extra',
        '/set model test',
        '/settings model test',
        '/model test',
        '/update',
        '/update now',
        '/tasks stop aaaa',
        '/clear',
        '/new',
        '/exit',
        '/reload',
        '/fork check this',
        '/monty 1 + 1',
    )
    assert all(shell.commands.runs_during_turn(text) for text in allowed_shell)
    assert not any(shell.commands.runs_during_turn(text) for text in queued_shell)

    web = load_plugin(WebPlugin, _host('web'))
    assert all(web.commands.runs_during_turn(text) for text in ('/web', '/web start', '/web stop', '/web status'))

    sandbox = load_plugin(SandboxPlugin, _host('sandbox'))
    assert all(sandbox.commands.runs_during_turn(text) for text in ('/workspace', '/sandbox'))
    assert not any(
        sandbox.commands.runs_during_turn(text)
        for text in (
            '/workspace local',
            '/workspace bubblewrap',
            '/workspace delete',
            '/computer-use',
            '/computer-use on',
        )
    )

    workspaces = load_plugin(WorkspacesPlugin, _host('worktrees'))
    for name in ('/worktrees', '/workspaces'):
        assert workspaces.commands.runs_during_turn(name)
        assert workspaces.commands.runs_during_turn(f'{name} list')
        assert not any(
            workspaces.commands.runs_during_turn(f'{name} {rest}')
            for rest in ('create default', 'destroy ws1', 'list extra')
        )

    compaction = collect(CompactionPlugin.from_host(_host('compaction')))
    assert compaction.commands.runs_during_turn('/auto-compact')
    assert not any(
        compaction.commands.runs_during_turn(text)
        for text in ('/auto-compact 70%', '/auto-compact 150k', '/auto-compact reset', '/compact', '/compact focus')
    )

    timers = load_plugin(TimersPlugin, _host('timers'))
    assert all(
        timers.commands.runs_during_turn(text) for text in ('/timers', '/timers cancel all', '/timers cancel t1')
    )

    for names, loaded in (
        (('linear',), load_plugin(LinearPlugin, _host('linear', {'auth': 'oauth'}))),
        (('day_ai',), load_plugin(DayAIPlugin, _host('day_ai'))),
        (('notion',), load_plugin(NotionPlugin, _host('notion'))),
        (('posthog',), load_plugin(PostHogPlugin, _host('posthog'))),
        (('logfire', 'logfire_mcp'), load_plugin(LogfireMCPPlugin, _host('logfire_mcp'))),
        (('ordinal',), await prepare_plugin(OrdinalPlugin, _host('ordinal'))),
    ):
        for name in names:
            assert loaded.commands.runs_during_turn(f'/{name}')
            assert not any(loaded.commands.runs_during_turn(f'/{name} {sub}') for sub in ('login', 'logout', 'status'))


async def test_effort_and_fast_apply_mid_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`/effort` and `/fast` run mid-turn and reach the active model's next request in the same turn."""
    working, finish, applied, done = (anyio.Event() for _ in range(4))
    written: list[str] = []

    class Surface(PromptSurface):
        def write(self, text: str) -> int:
            written.append(text)
            if 'Codex speed standard' in ''.join(written):
                applied.set()
            return super().write(text)

    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.PromptSurface', Surface)
    model = 'openai-codex:gpt-6-astra'
    store = SettingsStore(tmp_path / 'config.db')
    seen: list[ModelSettings | None] = []
    hooks = Hooks[None]()

    @hooks.on.before_model_request
    async def capture(ctx: RunContext[None], request_context: ModelRequestContext) -> ModelRequestContext:
        seen.append(request_context.model_settings)
        return request_context

    agent = Agent(
        TestModel(model_name=model, call_tools=['work'], custom_output_text='Finished work'), deps_type=type(None)
    )

    @agent.tool_plain
    async def work() -> str:
        working.set()
        await finish.wait()
        return 'done'

    output = io.StringIO()

    async def run() -> None:
        await chat(
            agent,
            deps=None,
            plugins=[hooks],
            console=Console(file=output, force_terminal=True, width=120, height=24),
            store=store,
        )
        done.set()

    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
        anyio.fail_after(READINESS_WAIT_TIMEOUT),
    ):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run)
            pipe.send_text('start\r')
            await working.wait()
            pipe.send_text('/effort high\r')
            pipe.send_text('/fast off\r')
            await applied.wait()
            assert store.model_settings(model) == {
                'openai_reasoning_effort': 'high',
                'codex_speed': 'standard',
                'service_tier': 'default',
            }
            finish.set()
            pipe.send_text('/exit\r')
            await done.wait()
    assert len(seen) == 2
    assert seen[0] is not None and seen[0].get('openai_reasoning_effort') == 'medium'
    assert seen[0].get('openai_service_tier') == 'ultrafast'
    assert seen[1] is not None and seen[1].get('openai_reasoning_effort') == 'high'
    assert seen[1].get('openai_service_tier') == 'default'


async def test_auto_compact_menu_reloads_mid_turn_and_args_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bare `/auto-compact` reloads compaction mid-turn with deferred teardown while `/auto-compact VALUE` queues."""
    working, finish, menu_saved, queued, done = (anyio.Event() for _ in range(5))
    written: list[str] = []
    ended_plugins: list[str] = []

    class Surface(PromptSurface):
        def write(self, text: str) -> int:
            written.append(text)
            if 'Saved Compact at.' in ''.join(written):
                menu_saved.set()
            return super().write(text)

        def paint(self, rows: tuple[str, ...], *, select_pinned: bool = False) -> None:
            if any('Command (after turn): /auto-compact 60%' in Text.from_ansi(row).plain for row in rows):
                queued.set()
            super().paint(rows, select_pinned=select_pinned)

    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.PromptSurface', Surface)
    script = Script([pick('compact_at'), MenuResult(cancelled=True)], [pick('70%')], [])
    monkeypatch.setattr(dialogs, 'RUNNERS', script.runners)

    compaction_decl = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'compaction')
    store = SettingsStore(tmp_path / 'config.db')
    agent = Agent(TestModel(call_tools=['work'], custom_output_text='Finished work'), deps_type=type(None))

    @agent.tool_plain
    async def work() -> str:
        working.set()
        await finish.wait()
        return 'done'

    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=True, width=120, height=24),
        settings=None,
        store=store,
        builtin_plugins=(compaction_decl,),
        project=ProjectSettings(),
    )

    async def run() -> None:
        await shell.loader.load_all()
        loaded = shell.loader.entries()[0].loaded
        assert loaded is not None and isinstance(loaded.plugin, CompactionPlugin)
        original_end = loaded.plugin.on_session_end

        async def track_close(event: SessionEnd) -> None:
            ended_plugins.append('ended')
            await original_end(event)

        monkeypatch.setattr(loaded.plugin, 'on_session_end', track_close)
        assert await shell.run() == 'exit'
        await shell.loader.close('exit')
        done.set()

    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
        anyio.fail_after(READINESS_WAIT_TIMEOUT),
    ):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run)
            pipe.send_text('start\r')
            await working.wait()
            pipe.send_text('/auto-compact\r')
            await menu_saved.wait()
            # Reload happened immediately, but the old plugin ends only once the running turn finishes.
            assert store.plugins()[0].settings == {'threshold': 0.7}
            assert ended_plugins == []
            # `/auto-compact VALUE` stays queued behind the running turn until it finishes.
            pipe.send_text('/auto-compact 60%\r')
            await queued.wait()
            assert store.plugins()[0].settings == {'threshold': 0.7}
            assert ended_plugins == []
            finish.set()
            pipe.send_text('/exit\r')
            await done.wait()
    assert ended_plugins == ['ended']
    assert store.plugins()[0].settings == {'threshold': 0.6}


async def test_read_only_and_quick_control_commands_run_mid_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Status queries, `/spinner NAME`, and `/timers cancel` execute immediately while a turn is running."""
    working, finish, cancelled_timer, done = (anyio.Event() for _ in range(4))
    written: list[str] = []

    class Surface(PromptSurface):
        def write(self, text: str) -> int:
            written.append(text)
            if 'Cancelled 1 timer.' in ''.join(written):
                cancelled_timer.set()
            return super().write(text)

    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.PromptSurface', Surface)
    timers_decl = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'timers')
    sandbox_decl = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'workspace')
    store = SettingsStore(tmp_path / 'config.db')
    agent = Agent(TestModel(call_tools=['work'], custom_output_text='Finished work'), deps_type=type(None))

    @agent.tool_plain
    async def work() -> str:
        working.set()
        await finish.wait()
        return 'done'

    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=True, width=120, height=24),
        settings=None,
        store=store,
        builtin_plugins=(timers_decl, sandbox_decl),
        project=ProjectSettings(),
        workspace=tmp_path,
    )
    SessionWorkspace(
        session=shell.session,
        context=shell.context,
        loader=shell.loader,
        status=shell.status,
        settings=lambda _: Settings(),
    ).attach(sessions=shell.sessions, commands=shell.commands)

    async def run() -> None:
        await shell.loader.load_all()
        timers_loaded = next(entry.loaded for entry in shell.loader.entries() if entry.name == 'timers')
        assert timers_loaded is not None and isinstance(timers_loaded.plugin, TimersPlugin)
        timers_loaded.plugin.timers.schedule(
            delay_seconds=300.0,
            prompt='check later',
            conversation_id=shell.session.conversation_id,
        )
        assert await shell.run() == 'exit'
        await shell.loader.close('exit')
        done.set()

    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
        anyio.fail_after(READINESS_WAIT_TIMEOUT),
    ):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run)
            pipe.send_text('start\r')
            await working.wait()
            for cmd in (
                '/help',
                '/config show',
                '/forks',
                '/cd',
                '/trust',
                '/workspace',
                '/spinner dots',
                '/timers cancel all',
            ):
                pipe.send_text(f'{cmd}\r')
            await cancelled_timer.wait()
            raw_mid_turn = ''.join(written)
            mid_turn_text = ' '.join(raw_mid_turn.split())
            assert '/help: Show commands' in mid_turn_text
            assert '"thinking": true' in raw_mid_turn
            assert 'No forks yet.' in mid_turn_text
            assert f'This session works in {tmp_path}.' in mid_turn_text
            assert 'This folder is ' in mid_turn_text
            assert 'This conversation runs on this machine.' in mid_turn_text
            assert 'Spinner set to dots' in mid_turn_text
            assert shell.context.settings.spinner == 'dots'
            finish.set()
            pipe.send_text('/exit\r')
            await done.wait()
