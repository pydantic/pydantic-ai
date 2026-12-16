"""UI telemetry: the shared chokepoints record what the user chose, nested, and typed text only as content."""

import io
import json
import threading
import time
from collections.abc import Generator
from functools import partial
from pathlib import Path

import anyio
import httpx
import logfire
import pytest
from opentelemetry import propagate
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from prompt_toolkit.application import create_app_session
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from termflow.tui import MenuItem
from termflow.tui.menu import Menu, MenuResult
from termflow.tui.textinput import TextInput, TextInputResult

from pydantic_ai import Agent
from pydantic_ai.exceptions import PydanticAIDeprecationWarning, UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.cli.self_update import Installed, Updates, latest
from pydantic_ai_pax.commands import Command, Commands
from pydantic_ai_pax.config import Settings, UpdateChannel
from pydantic_ai_pax.config.api_keys import delete_key, prompt_api_key, rename_key, save_key  # pyright: ignore[reportDeprecated]
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginError, PluginSettingsError
from pydantic_ai_pax.plugins.keys import choose_key
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.ui import telemetry
from pydantic_ai_pax.ui.menus.field_menu import FieldMenu, FieldRow, Runners, run_flow_async
from pydantic_ai_pax.ui.menus.menu_worker import run_worker, worker_stopping
from pydantic_ai_pax.ui.prompt.image_input import ImageInput
from pydantic_ai_pax.ui.prompt.interrupts import Interrupts
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt
from tests.pax.dialog_script import Answer, Back, Pick, ScriptedDialogs, Type, script_command_dialogs
from tests.pax.test_plugin_loader import Harness

Recorded = tuple[str, dict[str, object]]


@pytest.fixture
def exporter(tmp_path: Path) -> Generator[InMemorySpanExporter]:
    """A local Logfire instance subscribed to UI telemetry without message content, exporting to memory."""
    yield from _subscribed(tmp_path, include_content=False)


@pytest.fixture
def content_exporter(tmp_path: Path) -> Generator[InMemorySpanExporter]:
    """The same, subscribed with message content, as the `observability` plugin does by default."""
    yield from _subscribed(tmp_path, include_content=True)


def _subscribed(tmp_path: Path, *, include_content: bool) -> Generator[InMemorySpanExporter]:
    spans = InMemorySpanExporter()
    propagator = propagate.get_global_textmap()
    instance = logfire.configure(
        local=True,
        send_to_logfire=False,
        console=False,
        metrics=False,
        config_dir=tmp_path / 'logfire',
        data_dir=tmp_path / 'logfire',
        additional_span_processors=[SimpleSpanProcessor(spans)],
        scrubbing=logfire.ScrubbingOptions(callback=telemetry.keep_names),
        advanced=logfire.AdvancedOptions(emit_configuration_span=False),
    )
    propagate.set_global_textmap(propagator)
    unsubscribe = telemetry.subscribe(
        logfire.Logfire(config=instance.config, otel_scope=telemetry.SCOPE), include_content=include_content
    )
    try:
        yield spans
    finally:
        unsubscribe()
        unsubscribe()  # A second call is harmless.
        instance.shutdown(timeout_millis=3000)


def recorded(exporter: InMemorySpanExporter) -> list[Recorded]:
    """Each finished span or log as its message and the attributes a call site set."""
    return [(str(attributes(span)['logfire.msg']), _own(span)) for span in exporter.get_finished_spans()]


def attributes(span: ReadableSpan) -> dict[str, object]:
    return dict(span.attributes or {})


def _own(span: ReadableSpan) -> dict[str, object]:
    return {key: value for key, value in attributes(span).items() if not key.startswith(('logfire.', 'code.'))}


class Paint:
    title = 'Paint'

    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def rows(self) -> tuple[FieldRow, ...]:
        return (
            FieldRow(key='color', description='', default='red', choices=('red', 'blue')),
            FieldRow(key='note', description='', default=''),
        )

    def current(self, row: FieldRow) -> str:
        return self.values.get(row.key, row.default)

    def problem(self, row: FieldRow, text: str) -> str | None:
        return None

    def apply(self, row: FieldRow, raw: str) -> str:
        self.values[row.key] = raw
        return f'Saved {row.key}.'

    def reset(self, row: FieldRow) -> str:
        self.values.pop(row.key, None)
        return f'Reset {row.key}.'


def scripted(picks: list[str | None], choices: list[str], typed: list[str]) -> Runners:
    """Pick field rows by key (`None` closes the list), choose values, and type text, in order."""

    def run_list(menu: Menu) -> MenuResult:
        key = picks.pop(0)
        return MenuResult(cancelled=True) if key is None else MenuResult(item=MenuItem(key, value=key))

    def run_choice(menu: Menu) -> MenuResult:
        choice = choices.pop(0)
        return MenuResult(item=MenuItem(choice, value=choice))

    def run_text(widget: TextInput) -> TextInputResult:
        return TextInputResult(value=typed.pop(0))

    return Runners(run_list=run_list, run_choice=run_choice, run_text=run_text)


async def test_a_command_its_menu_and_the_fields_it_changes_nest(exporter: InMemorySpanExporter) -> None:
    source = Paint()
    runners = scripted(['color', 'note', None], ['blue'], ['my private note'])

    async def paint(args: list[str]) -> str:
        return '\n'.join(await run_flow_async(FieldMenu(source), runners))

    commands = Commands()
    commands.register(Command(name='paint', description='Paint', handler=paint))
    assert await commands.execute_async('/paint the fence') == 'Saved color.\nSaved note.'
    step, edit = 'ui.menus.field_menu:_next_step', 'ui.menus.field_menu:_edit'
    picked = (f'menu {step}', {'menu': step, 'result': 'tuple'})
    edited = (f'menu {edit}', {'menu': edit, 'result': 'str'})
    assert recorded(exporter) == [
        picked,
        ('Paint field color set', {'menu': 'Paint', 'field': 'color', 'choice': 'blue'}),
        edited,
        picked,
        ('Paint field note set', {'menu': 'Paint', 'field': 'note'}),
        edited,
        (f'menu {step}', {'menu': step, 'result': 'NoneType'}),
        ('command /paint', {'command': 'paint', 'arguments': 2}),
    ]
    *widgets, command = exporter.get_finished_spans()
    _, color, color_edit, _, note, note_edit, _ = widgets
    assert color.parent == color_edit.context and note.parent == note_edit.context
    menus = [span for span in widgets if span not in (color, note)]
    assert all(span.parent == command.context for span in menus)
    assert all(
        span.instrumentation_scope and span.instrumentation_scope.name == 'pax'
        for span in exporter.get_finished_spans()
    )
    assert all('logfire.tags' not in attributes(span) for span in exporter.get_finished_spans())
    assert 'my private note' not in json.dumps([_own(span) for span in exporter.get_finished_spans()])


async def test_reset_bare_commands_and_menu_results(exporter: InMemorySpanExporter) -> None:
    source = Paint()
    menu = FieldMenu(source)
    assert source.problem(menu.rows[0], 'red') is None
    assert menu.apply(menu.rows[0], '  ') == 'Reset color.'
    commands = Commands()
    commands.register(Command(name='help', description='Help', handler=lambda args: 'help'))
    assert await commands.execute_async('/') == '/help: Help'
    with pytest.raises(ValueError):
        await commands.execute_async('/sk-secret-looking')
    with pytest.raises(ValueError, match='rejected'), telemetry.span('failing'):
        raise ValueError('rejected sk-secret-value')
    assert (await run_worker(lambda: MenuResult(cancelled=True))).cancelled
    assert await run_worker(partial(TextInputResult, value='typed secret')) == TextInputResult(value='typed secret')
    assert 'sk-secret' not in json.dumps([attributes(span) for span in exporter.get_finished_spans()], default=str)
    assert all(not span.events for span in exporter.get_finished_spans())
    assert recorded(exporter) == [
        ('Paint field color reset', {'menu': 'Paint', 'field': 'color'}),
        ('command /help', {'command': 'help', 'arguments': 0}),
        ('command /unknown', {'command': 'unknown', 'arguments': 0, 'error': 'ValueError'}),
        ('failing', {'error': 'ValueError'}),
        (
            'menu tests.pax.test_ui_telemetry:test_reset_bare_commands_and_menu_results',
            {'menu': 'tests.pax.test_ui_telemetry:test_reset_bare_commands_and_menu_results', 'cancelled': True},
        ),
        (
            'menu termflow.tui.textinput:TextInputResult',
            {'menu': 'termflow.tui.textinput:TextInputResult', 'cancelled': False},
        ),
    ]


async def test_a_menu_its_owner_cancels_says_so(exporter: InMemorySpanExporter) -> None:
    started = threading.Event()

    def wait() -> None:
        started.set()
        while not worker_stopping():
            time.sleep(0.01)

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(run_worker, wait)
        await anyio.to_thread.run_sync(started.wait)
        tasks.cancel_scope.cancel()
    [(message, own)] = recorded(exporter)
    assert message == 'menu tests.pax.test_ui_telemetry:test_a_menu_its_owner_cancels_says_so.wait'
    assert own['closed_by'] == 'owner'


def test_operation_names_are_where_the_menu_was_written() -> None:
    assert telemetry.operation_name(run_flow_async) == 'ui.menus.field_menu:run_flow_async'
    assert telemetry.operation_name(partial(partial(run_flow_async))) == 'ui.menus.field_menu:run_flow_async'
    assert telemetry.operation_name(FieldMenu.build) == 'ui.menus.field_menu:FieldMenu.build'
    assert telemetry.operation_name(Paint()) == 'tests.pax.test_ui_telemetry:Paint'
    assert telemetry.operation_name(len) == 'builtins:len'


def test_only_the_newest_subscriber_records(exporter: InMemorySpanExporter, tmp_path: Path) -> None:
    other = InMemorySpanExporter()
    propagator = propagate.get_global_textmap()
    newer = logfire.configure(
        local=True,
        send_to_logfire=False,
        console=False,
        metrics=False,
        config_dir=tmp_path / 'newer',
        data_dir=tmp_path / 'newer',
        additional_span_processors=[SimpleSpanProcessor(other)],
        scrubbing=logfire.ScrubbingOptions(callback=telemetry.keep_names),
        advanced=logfire.AdvancedOptions(emit_configuration_span=False),
    )
    propagate.set_global_textmap(propagator)
    unsubscribe = telemetry.subscribe(logfire.Logfire(config=newer.config, otel_scope=telemetry.SCOPE))
    try:
        with telemetry.span('command /{command}', command='session'):
            telemetry.record('inner')
    finally:
        unsubscribe()
        newer.shutdown(timeout_millis=3000)
    telemetry.record('after')
    assert recorded(other) == [('inner', {}), ('command /session', {'command': 'session'})]
    inner, command = other.get_finished_spans()
    assert inner.parent == command.context
    assert recorded(exporter) == [('after', {})]


def test_a_root_only_subscriber_is_told_of_selection_but_gets_no_ui_telemetry(
    content_exporter: InMemorySpanExporter,
) -> None:
    selected: list[str] = []

    def root(name: str) -> None:
        selected.append(name)

    unsubscribe = telemetry.subscribe(logfire.DEFAULT_LOGFIRE_INSTANCE, root=partial(root, 'newer'), ui_events=False)
    try:
        telemetry.conversation_selected()
        assert selected == ['newer']
        # UI telemetry still goes to the newest subscriber with `ui_events`, under its content setting.
        assert telemetry.prompt_text('hello') == {telemetry.PROMPT: 'hello'}
        with telemetry.span('command /{command}', command='session'):
            telemetry.record('inner')
    finally:
        unsubscribe()
        unsubscribe()  # A second call is harmless.
    selected.clear()
    telemetry.conversation_selected()
    assert selected == []
    assert recorded(content_exporter) == [('inner', {}), ('command /session', {'command': 'session'})]


def test_nothing_is_recorded_without_a_subscriber() -> None:
    telemetry.record('ignored', value=1)
    with telemetry.span('ignored') as span:
        span.set('value', 1)
    telemetry.handled_error('ignored', RuntimeError('not recorded'))


async def test_unexpected_command_errors_are_recorded_under_the_command(content_exporter: InMemorySpanExporter) -> None:
    def rate_limited(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={'message': 'API rate limit exceeded'})

    def main_channel() -> UpdateChannel:
        return 'main'

    current = Installed(version='1.0.0', tool=True)
    updates = Updates(
        channel=main_channel,
        current=current,
        fetch=partial(latest, transport=httpx.MockTransport(rate_limited)),
        on_disk=lambda: current,
    )

    def sign_in(args: list[str]) -> str:
        raise UserError('Not signed in. Run /login.')

    commands = Commands()
    commands.register(Command(name='update', description='Update', handler=updates.command))
    commands.register(Command(name='login', description='Sign in', handler=sign_in))
    with pytest.raises(httpx.HTTPStatusError, match='403'):
        await commands.execute_async('/update')
    with pytest.raises(ValueError, match='Usage'):
        await commands.execute_async('/update later')
    with pytest.raises(UserError):
        await commands.execute_async('/login')
    # Usage errors keep only their type on the command's span; the unexpected failure is logged with its traceback.
    assert recorded(content_exporter) == [
        ('command /update failed', {'command': 'update'}),
        ('command /update', {'command': 'update', 'arguments': 0, 'error': 'HTTPStatusError'}),
        ('command /update', {'command': 'update', 'arguments': 1, 'error': 'ValueError'}),
        ('command /login', {'command': 'login', 'arguments': 0, 'error': 'UserError'}),
    ]
    failed, command, *usage = content_exporter.get_finished_spans()
    assert failed.parent == command.context
    assert failed.status.status_code is StatusCode.ERROR
    [exception] = failed.events
    attributes = exception.attributes or {}
    assert attributes['exception.type'] == 'httpx.HTTPStatusError'
    assert '403 Forbidden' in str(attributes['exception.message'])
    assert 'self_update.py' in str(attributes['exception.stacktrace'])
    assert all(not span.events for span in (command, *usage))


async def test_rejected_plugin_settings_are_usage_errors(
    content_exporter: InMemorySpanExporter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / 'site' / 'clai_strict_telemetry'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text(
        'from pydantic import BaseModel, ConfigDict\n'
        'from pydantic_ai_pax.plugins import Plugin, SessionStart\n'
        'class Settings(BaseModel):\n'
        "    model_config = ConfigDict(extra='forbid')\n"
        '    fail_on_start: bool = False\n'
        'class Strict(Plugin[Settings]):\n'
        '    async def on_session_start(self, event: SessionStart) -> None:\n'
        '        if self.settings.fail_on_start:\n'
        "            raise RuntimeError('could not start')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path / 'site'))  # pyright: ignore[reportUnknownMemberType]
    harness = Harness(tmp_path)
    harness.commands.register(Command(name='plugins', description='Plugins', handler=harness.loader.command))
    with pytest.raises(PluginSettingsError):
        await harness.commands.execute_async("""/plugins add strict clai_strict_telemetry '{"secret":"s3cr3t"}'""")
    with pytest.raises(PluginError, match='could not start'):
        await harness.commands.execute_async("""/plugins add strict clai_strict_telemetry '{"fail_on_start":true}'""")
    # Rejected settings can quote a pasted secret, so only a plugin that fails to start is recorded with its message.
    assert recorded(content_exporter) == [
        ('command /plugins', {'command': 'plugins', 'arguments': 4, 'error': 'PluginSettingsError'}),
        ('command /plugins failed', {'command': 'plugins'}),
        ('command /plugins', {'command': 'plugins', 'arguments': 4, 'error': 'PluginError'}),
    ]
    events = [dict(event.attributes or {}) for span in content_exporter.get_finished_spans() for event in span.events]
    assert [event['exception.message'] for event in events] == ["Plugin 'strict': RuntimeError: could not start"]
    assert 's3cr3t' not in json.dumps(events)


@pytest.mark.parametrize('content', [True, False])
def test_handled_errors_do_not_need_ui_events(exporter: InMemorySpanExporter, tmp_path: Path, content: bool) -> None:
    other = InMemorySpanExporter()
    propagator = propagate.get_global_textmap()
    errors_only = logfire.configure(
        local=True,
        send_to_logfire=False,
        console=False,
        metrics=False,
        config_dir=tmp_path / 'errors',
        data_dir=tmp_path / 'errors',
        additional_span_processors=[SimpleSpanProcessor(other)],
        advanced=logfire.AdvancedOptions(emit_configuration_span=False),
    )
    propagate.set_global_textmap(propagator)
    unsubscribe = telemetry.subscribe(
        logfire.Logfire(config=errors_only.config, otel_scope=telemetry.SCOPE), ui_events=False, include_content=content
    )
    try:
        telemetry.record('a UI event')
        telemetry.handled_error('plugin {plugin} failed', RuntimeError('handler failed'), plugin='alpha')
    finally:
        unsubscribe()
        errors_only.shutdown(timeout_millis=3000)
    # UI records skip a subscriber without `ui_events`, which still gets the newest handled errors.
    assert recorded(exporter) == [('a UI event', {})]
    [error] = other.get_finished_spans()
    assert error.status.status_code is StatusCode.ERROR
    assert recorded(other) == [('plugin alpha failed', {'plugin': 'alpha'})]
    assert (error.attributes or {})['logfire.level_num'] == 17
    if not content:
        # Without content the event keeps only the type: a handler's message can quote the prompt.
        assert [dict(event.attributes or {}) for event in error.events] == [
            {'exception.type': 'RuntimeError', 'exception.escaped': 'False'}
        ]
        return
    assert [(event.attributes or {}).get('exception.message') for event in error.events] == ['handler failed']


async def test_settings_and_keys_record_names_not_secrets(
    exporter: InMemorySpanExporter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: SettingsStore
) -> None:
    context = CommandContext(
        settings=Settings(),
        store=SettingsStore(tmp_path / 'config.db'),
        apply_setting=lambda key, settings: None,
    )
    context.set_setting(['display.thinking', 'false'])
    context.reset_setting('sessions.naming_model')
    context.set_setting(['display.spinner', 'puppy'])
    context.set_setting(['display.spinner', 'sk-pasted-secret'])
    save_key(name='OPENAI_API_KEY', value='first-secret')
    save_key(name='OPENAI_API_KEY', value='second-secret')
    rename_key(name='OPENAI_API_KEY', new_name='RENAMED', store=store)
    delete_key(name='RENAMED')

    class Unused:
        async def prompt_async(self, label: str, /, *, is_password: bool = False) -> str:
            raise NotImplementedError

    script_command_dialogs(monkeypatch, [Type(text='third-secret'), Back()])
    with pytest.warns(PydanticAIDeprecationWarning, match=r'`prompt_api_key` is deprecated, use `choose_key`'):
        assert await prompt_api_key(prompt=Unused(), label='API key value') == 'third-secret'  # pyright: ignore[reportDeprecated]
        assert await prompt_api_key(prompt=Unused(), label='API key value') is None  # pyright: ignore[reportDeprecated]
    assert recorded(exporter) == [
        ('setting display.thinking changed', {'setting': 'display.thinking', 'value': False}),
        ('setting sessions.naming_model changed', {'setting': 'sessions.naming_model', 'value': 'null'}),
        ('setting display.spinner changed', {'setting': 'display.spinner', 'value': 'puppy'}),
        ('setting display.spinner changed', {'setting': 'display.spinner', 'value': 'custom'}),
        ('key saved', {'key_name': 'OPENAI_API_KEY', 'replaced': False}),
        ('key saved', {'key_name': 'OPENAI_API_KEY', 'replaced': True}),
        ('key renamed', {'key_name': 'OPENAI_API_KEY', 'new_key_name': 'RENAMED'}),
        ('key deleted', {'key_name': 'RENAMED'}),
        ('key prompt', {'label': 'API key value', 'answer': 'typed'}),
        ('key prompt', {'label': 'API key value', 'answer': 'cancelled'}),
    ]
    assert 'secret' not in json.dumps([own for _, own in recorded(exporter)])


async def test_plugin_actions_are_recorded_as_requested(exporter: InMemorySpanExporter, tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    harness.write('alpha')
    await harness.loader.load_all()
    await harness.loader.command(['disable', 'alpha'])
    await harness.loader.command(['enable', 'alpha'])
    await harness.loader.command(['reload', 'alpha'])
    await harness.loader.command(['remove', 'alpha'])
    with pytest.raises(ValueError, match='Unknown plugin'):
        await harness.loader.command(['disable', 'sk-secret-looking'])
    assert recorded(exporter) == [
        (f'plugin alpha {action}', {'plugin': 'alpha', 'action': action})
        for action in ('disable', 'enable', 'reload', 'remove')
    ]


async def test_conversations_cleared_and_resumed(exporter: InMemorySpanExporter, tmp_path: Path) -> None:
    session = Session(
        Agent(TestModel(custom_output_text='answer')),
        deps=None,
        conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
        workspace=tmp_path,
    )
    await session.prompt('first')
    saved = session.summary.id
    await session.clear()
    await session.resume(saved)
    assert recorded(exporter) == [
        ('conversation cleared', {'messages': 2}),
        ('conversation resumed', {'outcome': 'completed', 'messages': 2, 'other_workspace': False, 'forked': False}),
    ]


async def test_prompt_submissions_interrupts_and_steering(exporter: InMemorySpanExporter) -> None:
    steered: list[str] = []
    commands = Commands()
    commands.register(Command(name='help', description='Help', handler=lambda args: 'help'))
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(5):
        live = LivePrompt(
            console=Console(file=io.StringIO(), force_terminal=True, width=80, height=24),
            commands=commands,
            history=InMemoryHistory(),
            images=ImageInput(),
            interrupts=Interrupts(),
            toolbar=lambda: [('', 'ready')],
            clock=lambda: 0,
            steer=lambda text: steered.append(text) is None,
        )
        async with live.opened():
            for text in ('a private prompt', '/help me', '/sk-secret', '!ls'):
                live.buffer.replace(text)
                live.feed('enter')
                assert await live.read() == text
            live.feed('up')
            live.feed('enter')
            assert await live.read() == '!ls'
            live.feed('ctrl-c')
            with pytest.raises(KeyboardInterrupt):
                await live.read()
            live.buffer.replace('steer this')
            live.feed('enter')
            live.feed('alt-enter')
            live.buffer.replace('steer that')
            live.feed('alt-enter')
    assert steered == ['steer this', 'steer that']
    assert recorded(exporter) == [
        ('prompt submitted', {'route': 'submitted', 'recalled': False, 'kind': 'prompt', 'chars': 16}),
        (
            'prompt submitted',
            {'route': 'submitted', 'recalled': False, 'kind': 'command', 'command': 'help', 'chars': 8},
        ),
        (
            'prompt submitted',
            {'route': 'submitted', 'recalled': False, 'kind': 'command', 'command': 'unknown', 'chars': 10},
        ),
        ('prompt submitted', {'route': 'submitted', 'recalled': False, 'kind': 'shell', 'chars': 3}),
        ('prompt submitted', {'route': 'submitted', 'recalled': True, 'kind': 'shell', 'chars': 3}),
        ('prompt interrupt', {'key': 'ctrl-c', 'cancelled_turn': False}),
        ('prompt submitted', {'route': 'submitted', 'recalled': False, 'kind': 'prompt', 'chars': 10}),
        ('prompt steer', {'steered': True, 'source': 'queue'}),
        ('prompt steer', {'steered': True, 'source': 'draft'}),
    ]


async def test_only_prompt_text_is_recorded_with_content(
    content_exporter: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With content on, prompts keep their words unscrubbed; `!` lines and command arguments stay out."""
    monkeypatch.setattr(telemetry, 'MAX_CONTENT_CHARS', 20)
    commands = Commands()
    commands.register(Command(name='plugins', description='Plugins', handler=lambda args: ''))
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(5):
        live = LivePrompt(
            console=Console(file=io.StringIO(), force_terminal=True, width=80, height=24),
            commands=commands,
            history=InMemoryHistory(),
            images=ImageInput(),
            interrupts=Interrupts(),
            toolbar=lambda: [('', 'ready')],
            clock=lambda: 0,
        )
        async with live.opened():
            for text in (
                'fix the session bug',
                'a prompt longer than twenty characters',
                '!export TOKEN=sk-y',
                '/plugins add x m {"token": "sk-x"}',
            ):
                live.buffer.replace(text)
                live.feed('enter')
                assert await live.read() == text
    assert recorded(content_exporter) == [
        (
            'prompt submitted',
            {'route': 'submitted', 'recalled': False, 'kind': 'prompt', 'chars': 19, 'prompt': 'fix the session bug'},
        ),
        (
            'prompt submitted',
            {'route': 'submitted', 'recalled': False, 'kind': 'prompt', 'chars': 38, 'prompt': 'a prompt longer than'},
        ),
        ('prompt submitted', {'route': 'submitted', 'recalled': False, 'kind': 'shell', 'chars': 18}),
        (
            'prompt submitted',
            {'route': 'submitted', 'recalled': False, 'kind': 'command', 'command': 'plugins', 'chars': 34},
        ),
    ]
    assert 'sk-' not in json.dumps([own for _, own in recorded(content_exporter)])


async def test_plugin_key_prompts_record_the_kind_of_answer_not_the_key(exporter: InMemorySpanExporter) -> None:
    save_key(name='SAVED', value='saved-secret')
    answers: list[list[Answer]] = [
        [Pick(value='SAVED')],
        [Pick(value='enter'), Type(text='typed-secret')],
        [Back()],
        [Pick(value='enter'), Type(text='  ')],
    ]
    for script in answers:
        await choose_key(name='DEMO_TOKEN', label='Demo token', dialogs=ScriptedDialogs(script))
    assert [entry for entry in recorded(exporter) if entry[0] == 'key prompt'] == [
        ('key prompt', {'key_name': 'DEMO_TOKEN', 'answer': 'saved key'}),
        ('key prompt', {'key_name': 'DEMO_TOKEN', 'answer': 'typed'}),
        ('key prompt', {'key_name': 'DEMO_TOKEN', 'answer': 'cancelled'}),
        ('key prompt', {'key_name': 'DEMO_TOKEN', 'answer': 'no key'}),
    ]
    assert 'secret' not in json.dumps([own for _, own in recorded(exporter)])


def test_ui_span_is_a_deprecated_alias_of_ui_span_class() -> None:
    from pydantic_ai.exceptions import PydanticAIDeprecationWarning

    with pytest.warns(PydanticAIDeprecationWarning, match='`UiSpan` has been renamed to `UISpan`'):
        from pydantic_ai_pax.ui.telemetry import UiSpan
    assert UiSpan is telemetry.UISpan
    assert not hasattr(telemetry, 'UiSpans')
