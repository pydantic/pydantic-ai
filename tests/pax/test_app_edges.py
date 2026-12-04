"""Interactive application error, cancellation, and input boundaries."""

import asyncio
import io
import signal
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Generic, TypeVar

import pytest
from prompt_toolkit.styles import BaseStyle
from prompt_toolkit.utils import Event
from rich.color import Color
from rich.console import Console
from rich.text import Text
from termflow.tui import MenuItem
from termflow.tui.completion import CompleteEvent, Document
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent, ModelRequestContext, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax import chat
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.auth import CodexAuth
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config import Settings, api_keys
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins.menus import Dialogs
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.menus import key_menu
from pydantic_ai_pax.ui.menus.field_menu import FieldMenu, Runners
from pydantic_ai_pax.ui.menus.model_menu import ModelSettingsSource, model_settings_command, open_add_model_menu
from pydantic_ai_pax.ui.prompt.live_prompt import PromptWakeup
from pydantic_ai_pax.ui.prompt.prompt_surface import ENTER
from pydantic_ai_pax.ui.rendering import theme
from tests.pax.menu_script import Script, pick, typed
from tests.pax.test_tasks import task

PromptT = TypeVar('PromptT')


def inputs(monkeypatch: pytest.MonkeyPatch, values: list[str | BaseException]) -> None:
    class Prompt(Generic[PromptT]):
        def __init__(self, **kwargs: object) -> None:
            self.app = self
            self.on_reset: Event[Prompt[PromptT]] = Event(self)
            style = kwargs['style']
            assert isinstance(style, BaseStyle)
            for selector in ('class:bottom-toolbar', 'class:bottom-toolbar.text'):
                assert style.get_attrs_for_style_str(selector).color == theme.color(theme.THINKING).lstrip('#')

        async def prompt_async(self, label: str, **kwargs: object) -> str:
            value = values.pop(0)
            if isinstance(value, BaseException):
                raise value
            return value

    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.terminal.PromptSession', Prompt)


@pytest.mark.parametrize('mode', ['eof', 'interrupt', 'error', 'cancel', 'double', 'structured'])
async def test_chat_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    output = io.StringIO()
    values: list[str | BaseException] = [' ', '/bad', 'run', '/exit']
    if mode == 'eof':
        values = [EOFError()]
    elif mode == 'interrupt':
        values = [KeyboardInterrupt(), KeyboardInterrupt()]

    class Behaviour(AbstractCapability[None]):
        async def before_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            if mode == 'error':
                raise ValueError('broken provider')
            if mode in ('cancel', 'double'):
                signal.raise_signal(signal.SIGINT)
                if mode == 'double':
                    signal.raise_signal(signal.SIGINT)
                await asyncio.sleep(0)
            return request_context  # pragma: lax no cover

    inputs(monkeypatch, values)
    console = Console(file=output, width=20 if mode == 'eof' else 120)
    store = SettingsStore(tmp_path / 'config.db')
    if mode == 'structured':
        await chat(Agent(TestModel(), output_type=list[int]), deps=None, console=console, store=store)
    else:
        await chat(
            Agent(TestModel(), deps_type=type(None), capabilities=[Behaviour()]),
            deps=None,
            console=console,
            store=store,
        )
    if mode == 'error':
        assert 'broken provider' in output.getvalue()
        assert 'Retained history may include partial progress' in output.getvalue()
        assert 'Turn not saved' not in output.getvalue()
    elif mode == 'cancel':
        assert 'Interrupted. Type what to do instead.' in output.getvalue()
    elif mode == 'interrupt':
        assert 'Input cleared' in output.getvalue()


def stock_shell(tmp_path: Path, output: io.StringIO, model: FunctionModel | None = None):
    return create_shell(
        create_stock_agent(model),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, width=120),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
    )


async def test_plugin_commands_wait_for_a_running_delegated_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A running child may use a plugin's transports, so `/plugins` stays closed until it settles."""
    inputs(monkeypatch, ['/plugins list', '/exit'])
    output = io.StringIO()
    shell = stock_shell(tmp_path, output)
    child = task(conversation_id=shell.session.summary.id)
    shell.tasks.owner.records[child.id] = child
    assert await shell.run() == 'exit'
    assert output.getvalue().endswith(
        'Plugin changes wait for delegated tasks. Stop them in /tasks or wait for completion.\n\nGoodbye.\n\n'
    )


async def test_double_interrupt_during_a_background_report_turn_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A settled background report starts a turn on its own; pressing Ctrl+C twice there quits Pax."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'Reading the report'
        signal.raise_signal(signal.SIGINT)
        signal.raise_signal(signal.SIGINT)
        await asyncio.Event().wait()

    inputs(monkeypatch, [PromptWakeup()])
    output = io.StringIO()
    shell = stock_shell(tmp_path, output, FunctionModel(stream_function=stream))
    conversation = shell.session.summary.id
    report = task(conversation_id=conversation)
    report.background, report.status, report.outcome, report.output = True, 'finished', 'ok', 'child result'
    earlier = task(task_id='b' * 32, conversation_id=conversation)
    earlier.status, earlier.outcome = 'finished', 'cancelled'
    shell.tasks.owner.records.update({report.id: report, earlier.id: earlier})
    assert await shell.run() == 'exit'
    assert 'Interrupted. Type what to do instead.' in output.getvalue()
    # The interrupt stops only children this turn started; one an earlier turn left cancelled stays resumable.
    assert not earlier.user_stopped


async def test_settings_is_an_alias_of_set(tmp_path: Path) -> None:
    shell = stock_shell(tmp_path, io.StringIO())
    commands = shell.commands
    assert '/settings: Alias of /set' in await commands.execute_async('/help')
    assert 'settings' in [c.text for c in commands.get_completions(Document('/settin'), CompleteEvent())]
    assert [c.text for c in commands.get_completions(Document('/settings display.thinking f'), CompleteEvent())] == [
        'false'
    ]
    assert commands.runs_during_turn('/settings') and not commands.runs_during_turn('/settings model test')
    await commands.execute_async('/settings display.thinking false')
    assert await commands.execute_async('/set display.thinking') == 'False'
    await commands.execute_async('/set display.thinking true')
    assert await commands.execute_async('/settings display.thinking') == 'True'


async def test_model_string_and_non_command_plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs(monkeypatch, ['/set', '/set display.thinking', '/config show', '/plugins list', '/new', '/exit'])

    class Provider(AbstractCapability[None]):
        def get_commands(self, context: CommandContext) -> list[Command]:
            return [Command(name='legacy', description='Legacy command', handler=lambda args: 'ok')]

    await chat(
        Agent('test'),
        deps=None,
        plugins=[AbstractCapability(), Provider()],
        settings=Settings(model='test'),
        console=Console(file=io.StringIO()),
        store=SettingsStore(tmp_path / 'config.db'),
    )


@pytest.mark.parametrize('provider', ['openrouter', 'vllm', 'github-copilot'])
async def test_connected_provider_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    inputs(monkeypatch, ['hello', '/exit'])
    loop_thread = threading.get_ident()

    def model(name: str) -> TestModel:
        assert threading.get_ident() != loop_thread
        assert name == f'{provider}:test'
        return TestModel(custom_output_text='Connected response')

    monkeypatch.setattr(f'pydantic_ai_pax.models.{provider.replace("-", "_")}.model', model)
    output = io.StringIO()
    await chat(
        Agent(TestModel()),
        deps=None,
        settings=Settings(model=f'{provider}:test'),
        store=SettingsStore(tmp_path / 'config.db'),
        console=Console(file=output),
    )
    assert 'Connected response' in output.getvalue()


async def test_keys_command_in_shell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs(monkeypatch, ['/keys', '/help', '/exit'])
    script = Script(
        lists=[pick(key_menu.KeyAction(action='add')), MenuResult(cancelled=True)],
        choices=[],
        texts=[typed('shell_key'), typed('private-value')],
    )
    original = key_menu.run_keys_flow

    async def scripted(*, runners: Runners = script.runners) -> None:
        await original(runners=runners)

    monkeypatch.setattr(key_menu, 'run_keys_flow', scripted)
    output = io.StringIO()
    await chat(Agent(TestModel()), deps=None, console=Console(file=output), store=SettingsStore(tmp_path / 'config.db'))
    assert api_keys.load_keys()['SHELL_KEY'].get_secret_value() == 'private-value'
    assert '/keys' in output.getvalue()
    assert 'private-value' not in output.getvalue()


async def test_unknown_saved_model_settings_do_not_break_chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs(monkeypatch, ['hello', '/exit'])
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings('test', {'temperature': 0.5, 'future_setting': {'nested': True}})
    output = io.StringIO()
    await chat(
        Agent(TestModel(custom_output_text='Compatible settings work.')),
        deps=None,
        console=Console(file=output, width=120),
        store=store,
    )
    assert 'Compatible settings work.' in output.getvalue()
    assert 'Invalid saved model settings' not in output.getvalue()
    assert store.model_settings('test') == {'temperature': 0.5, 'future_setting': {'nested': True}}


@pytest.mark.parametrize('invalid_key', ['temperature', '', 'a..b'])
async def test_invalid_saved_model_settings_can_be_repaired_without_exiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid_key: str
) -> None:
    inputs(monkeypatch, ['first attempt', '/model settings test', 'second attempt', '/exit'])
    store = SettingsStore(tmp_path / 'config.db')
    if invalid_key == 'temperature':
        store.save_model_settings('test', {'temperature': 'private-invalid-value', 'future_setting': True})
    else:
        store.save_model_settings(
            'test', {'custom_params': {invalid_key: 'private-invalid-value'}, 'future_setting': True}
        )
    requests: list[str] = []

    store.add_model(name='test')
    if invalid_key == 'temperature':
        script = Script(lists=[pick('temperature'), MenuResult(cancelled=True)], choices=[], texts=[typed('0.5')])
    else:
        menu = FieldMenu(ModelSettingsSource(store, 'test'))
        reset = menu.reset_marker(object(), MenuItem('Custom params', value='custom_params'))
        script = Script(lists=[reset, MenuResult(cancelled=True)], choices=[], texts=[])

    async def edit_settings(context: CommandContext, args: list[str], *, runners: Runners) -> str:
        return await model_settings_command(context, args, runners=script.runners)

    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_menu.model_settings_command', edit_settings)

    class Repair(AbstractCapability[None]):
        async def before_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            requests.append('request')
            return request_context

    output = io.StringIO()
    await chat(
        Agent(TestModel(custom_output_text='Recovered successfully.'), deps_type=type(None), capabilities=[Repair()]),
        deps=None,
        console=Console(file=output, width=120),
        store=store,
    )
    assert requests == ['request']
    text = output.getvalue()
    assert 'Invalid saved model settings for test' in text
    assert 'Fix or reset them with /model settings test.' in text
    assert ('temperature:' if invalid_key == 'temperature' else 'custom_params:') in text
    assert 'private-invalid-value' not in text
    assert 'Recovered successfully.' in text
    expected = (
        {'temperature': 0.5, 'future_setting': True} if invalid_key == 'temperature' else {'future_setting': True}
    )
    assert store.model_settings('test') == expected


async def test_codex_login_and_turns_share_lazy_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs(monkeypatch, ['/login openai-codex', 'hello', 'again', '/exit'])
    instances: list[CodexAuth] = []

    async def login(self: CodexAuth, args: list[str], *, dialogs: Dialogs | None) -> str:
        assert args == [] and dialogs is None  # /login resolved the name; Codex gets no arguments
        instances.append(self)
        return 'Signed in.'

    def model(self: CodexAuth, name: str) -> TestModel:
        assert name == 'openai-codex:test'
        instances.append(self)
        return TestModel(custom_output_text='Connected response')

    monkeypatch.setattr(CodexAuth, 'login', login)
    monkeypatch.setattr(CodexAuth, 'model', model)
    output = io.StringIO()
    await chat(
        Agent(TestModel()),
        deps=None,
        settings=Settings(model='openai-codex:test', session_namer=False),
        store=SettingsStore(tmp_path / 'config.db'),
        console=Console(file=output),
    )
    assert len(instances) == 3
    assert all(instance is instances[0] for instance in instances)
    assert 'Signed in.' in output.getvalue()
    assert output.getvalue().count('Connected response') == 2


async def test_lazy_add_model_menu_and_named_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs(monkeypatch, ['/model add', '/add_model test', '/exit'])

    output = io.StringIO()
    shell = Console(file=output)

    async def add_model(context: CommandContext, *, console: Console, runners: Runners) -> str:
        assert console is shell, 'a provider sign-in prints through the shell console, into the transcript'
        return await open_add_model_menu(context, console=console, run=lambda menu: [])

    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_menu.open_add_model_menu', add_model)
    store = SettingsStore(tmp_path / 'config.db')
    await chat(Agent(TestModel()), deps=None, settings=Settings(model=None), store=store, console=shell)
    assert 'No changes.' in output.getvalue()
    assert 'Saved model. Applied.' in output.getvalue()
    assert store.load().model == 'test'


@pytest.mark.parametrize('name', theme.names())
@pytest.mark.parametrize(
    ('width', 'expected'),
    [
        (160, [theme.LITHIUM, theme.LITHIUM, theme.PURPLE, theme.PURPLE, theme.AI_CYAN, theme.AI_CYAN]),
        (16, [theme.LITHIUM]),
    ],
)
async def test_banner_keeps_brand_colours_under_every_theme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, width: int, expected: list[str]
) -> None:
    inputs(monkeypatch, ['/exit'])
    output = io.StringIO()
    console = Console(file=output, force_terminal=True, color_system='truecolor', width=width)
    await chat(
        Agent(TestModel()),
        deps=None,
        settings=Settings(model=None, theme=name),
        store=SettingsStore(tmp_path / 'config.db'),
        console=console,
    )
    # Before the live panel opens; its frames repaint the same banner from the transcript.
    text = Text.from_ansi(output.getvalue().split(ENTER, 1)[0])
    logo_rows = [line for line in text.split() if {'█', '═'} & set(line.plain) or line.plain == 'Pax']
    colours = [
        line.get_style_at_offset(console, len(line.plain) - len(line.plain.lstrip())).color for line in logo_rows
    ]
    assert colours == [Color.parse(colour) for colour in expected]


@pytest.mark.parametrize('trusted', [False, True])
async def test_chat_says_when_an_untrusted_folder_starts_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trusted: bool
) -> None:
    """With the folder's trust already saved, the notice comes from the public entry point, and only if it is untrusted."""
    monkeypatch.chdir(tmp_path)
    inputs(monkeypatch, ['/exit'])
    output = io.StringIO()
    store = SettingsStore(tmp_path / 'config.db')
    store.set_workspace_trust(tmp_path.resolve(), trusted=trusted)
    await chat(
        Agent(TestModel(), deps_type=type(None)),
        deps=None,
        console=Console(file=output, width=200),
        store=store,
    )
    assert ('Permissions are read-only here, as this folder is untrusted' in output.getvalue()) is not trusted


@pytest.mark.parametrize('trusted', [False, True])
async def test_chat_says_read_only_after_the_trust_question_is_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trusted: bool
) -> None:
    """In a folder nobody decided about, the question is asked first, and only answering No gets the notice after it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)
    inputs(monkeypatch, ['/exit'])
    output = io.StringIO()
    console = Console(file=output, force_terminal=True, width=200)

    async def ask_trust(details: str, *, console: Console, target: str = 'this folder') -> bool:
        console.print('Do you trust this folder?', markup=False)
        return trusted

    monkeypatch.setattr('pydantic_ai_pax.ui.menus.trust_prompt.ask_trust', ask_trust)
    await chat(
        Agent(TestModel(), deps_type=type(None)),
        deps=None,
        console=console,
        store=SettingsStore(tmp_path / 'config.db'),
    )
    text = Text.from_ansi(output.getvalue()).plain
    notice = 'Permissions are read-only here, as this folder is untrusted'
    assert text.count('Do you trust this folder?') == 1
    if trusted:
        assert notice not in text
    else:
        assert text.index('Do you trust this folder?') < text.index(notice)
