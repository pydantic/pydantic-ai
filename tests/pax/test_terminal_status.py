"""Terminal status reports (OSC 7501), tab titles (OSC 0), and tab progress (OSC 9;4).

Covers protocol formatting, state transitions, title save/restore and sanitization, terminal-capability
detection matrices, tmux passthrough, multi-session switching, and keeping conversation content out of reports.
"""

import base64
import io
import json
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal

import anyio
import pytest
from rich.console import Console

from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.ask_user import AskUser, AskUserRequest, AskUserResponse
from pydantic_ai_harness.permissions import PermissionDecision, PermissionRequest
from pydantic_ai_harness.planning import (
    InMemoryPlanStore,
    PlanCreatedEvent,
    PlanItem,
    Planning,
    PlanUpdatedEvent,
    SqlitePlanStore,
    TaskStatus,
)
from pydantic_ai_pax.app import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins.terminal_status import TerminalStatusPlugin
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    ForkInfo,
    LoadedPlugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    Transcript,
    TurnEnd,
    TurnOutcome,
    TurnStart,
    load_plugin,
)
from pydantic_ai_pax.plugins.process_plugins import handling
from pydantic_ai_pax.plugins.sign_in import wait_for_sign_in
from pydantic_ai_pax.runtime.permissions import approval_handler, session_permissions
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.ui.terminal_osc import (
    osc_notification,
    supports_osc_progress,
    supports_osc_title_stack,
    write_terminal_osc,
)
from tests.pax.dialog_script import Finish, ScriptedDialogs
from tests.pax.function_models import run_command_model, streamed

_REPORT = re.compile(r'\x1b\]7501;([^\x07\x1b]*)(?:\x1b\\|\x07)')
_PAIR = re.compile(r'[a-z]+=[A-Za-z0-9_.,+/=-]+')

IDLE = {'state': 'idle', 'app': 'pax'}
WORKING = {'state': 'working', 'app': 'pax'}
QUESTION = {'state': 'blocked', 'app': 'pax', 'kind': 'question', 'msg': 'Your input is needed.'}
PERMISSION = {'state': 'blocked', 'app': 'pax', 'kind': 'permission', 'msg': 'Approval needed.'}
AUTH = {'state': 'blocked', 'app': 'pax', 'kind': 'auth', 'msg': 'Finish signing in in the browser.'}
DONE = {'state': 'done', 'app': 'pax', 'msg': 'Task finished.'}
ERROR = {'state': 'error', 'app': 'pax', 'msg': 'Task failed.'}
CLEAR = {'state': 'clear', 'app': 'pax'}


class _Tty(io.StringIO):
    """Output that reads as a terminal, as the terminal's console file does."""

    def isatty(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def _terminal_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('TERM', 'xterm-256color')
    monkeypatch.delenv('FORCE_COLOR', raising=False)
    for name in (
        'TMUX',
        'TERM_PROGRAM',
        'TERM_PROGRAM_VERSION',
        'LC_TERMINAL',
        'LC_TERMINAL_VERSION',
        'TERM_FEATURES',
        'GHOSTTY_RESOURCES_DIR',
        'WEZTERM_EXECUTABLE',
        'WT_SESSION',
        'ConEmuANSI',
        'VTE_VERSION',
        'KONSOLE_VERSION',
        'KITTY_WINDOW_ID',
        'XTERM_VERSION',
    ):
        monkeypatch.delenv(name, raising=False)


def reports(output: io.StringIO) -> list[dict[str, str]]:
    """The OSC 7501 reports written to `output`, each checked for well-formed pairs, with `msg` decoded."""
    text = output.getvalue()
    assert text.count('\x1b]7501;') == len(_REPORT.findall(text))
    found: list[dict[str, str]] = []
    for payload in _REPORT.findall(text):
        pairs = payload.split(':')
        assert all(_PAIR.fullmatch(pair) for pair in pairs), payload
        report = dict(pair.split('=', 1) for pair in pairs)
        if 'msg' in report:
            report['msg'] = base64.b64decode(report['msg']).decode()
        found.append(report)
    return found


def loaded(output: io.StringIO, *, legacy_windows: bool = False) -> LoadedPlugin[None]:
    console = Console(file=output, legacy_windows=legacy_windows)
    return load_plugin(TerminalStatusPlugin, PluginHost(name='terminal_status', console=console, settings={}))


def status_shell(tmp_path: Path, console: Console) -> SessionRuntime[None, str]:
    """A shell with only `terminal_status` loaded from the built-ins."""
    return create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        settings=None,
        project=ProjectSettings(),
        console=console,
        store=SettingsStore(tmp_path / 'settings.db'),
        builtin_plugins=[plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'terminal_status'],
    )


@pytest.mark.parametrize(('outcome', 'expected'), [('completed', DONE), ('failed', ERROR), ('cancelled', IDLE)])
async def test_turn_outcomes(outcome: TurnOutcome, expected: dict[str, str]) -> None:
    output = _Tty()
    plugin = loaded(output)
    await plugin.dispatch(TurnStart(text='secret prompt'))
    await plugin.dispatch(TurnEnd(text='secret prompt', outcome=outcome, error=ValueError('secret error')))
    assert reports(output) == [WORKING, expected]
    assert 'secret' not in output.getvalue()


@pytest.mark.parametrize('where', ['redirected', 'forced', 'dumb', 'legacy_windows'])
async def test_no_reports_where_they_would_show_as_text(
    where: Literal['redirected', 'forced', 'dumb', 'legacy_windows'], monkeypatch: pytest.MonkeyPatch
) -> None:
    if where == 'forced':
        # Rich reads a console as a terminal under `FORCE_COLOR`, even when its output is redirected.
        monkeypatch.setenv('FORCE_COLOR', '1')
    if where == 'dumb':
        monkeypatch.setenv('TERM', 'dumb')
    output = io.StringIO() if where in ('redirected', 'forced') else _Tty()
    plugin = loaded(output, legacy_windows=where == 'legacy_windows')
    await plugin.dispatch(TurnStart(text='prompt'))
    await plugin.dispatch(TurnEnd(text='prompt', outcome='completed'))
    await plugin.dispatch(SessionEnd(reason='exit'))
    assert output.getvalue() == ''


async def test_session_start_and_end() -> None:
    output = _Tty()
    plugin = loaded(output)
    await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
    await plugin.dispatch(SessionEnd(reason='exit'))
    assert reports(output) == [IDLE, CLEAR]


async def test_session_lifecycle_through_the_shell(tmp_path: Path) -> None:
    output = _Tty()
    shell = status_shell(tmp_path, Console(file=output))
    await shell.loader.load_all()
    assert reports(output) == [IDLE]
    await shell.loader.fire(await shell.run_turn(TurnStart(text='private prompt'), headless=True))
    assert reports(output) == [IDLE, WORKING, DONE]
    await shell.loader.command(['disable', 'terminal_status'])
    assert reports(output) == [IDLE, WORKING, DONE, CLEAR]
    await shell.loader.close('exit')


async def test_loaded_mid_turn_reports_working(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`/plugins enable` runs during a turn or a `/fork`, so the plugin can start after their `turn_start`."""
    output = _Tty()
    shell = status_shell(tmp_path, Console(file=output))
    shell.turning = True
    fork = ForkInfo(id=1, model='test', prompt='private fork', status='running', elapsed=0, session_id=None)
    monkeypatch.setattr(shell.forks, 'listing', lambda: (fork,))
    await shell.loader.load_all()
    await shell.loader.fire(TurnEnd(text='private prompt', outcome='completed'))
    await shell.loader.fire(TurnEnd(text='private fork', outcome='failed'))
    assert reports(output) == [WORKING, WORKING, ERROR]
    await shell.loader.close('exit')


async def test_sign_in_reports_blocked_while_its_screen_waits(tmp_path: Path) -> None:
    output = _Tty()
    shell = status_shell(tmp_path, Console(file=output))
    await shell.loader.load_all()
    seen: list[list[dict[str, str]]] = []

    class Example:
        service = 'Example'

        async def sign_in(self, *, show: object) -> None:
            seen.append(reports(output))

    # A sign-in runs from a command, which the session handles.
    with handling(shell.loader.live_session):
        assert await wait_for_sign_in(Example(), dialogs=ScriptedDialogs([Finish()]))
    assert seen == [[IDLE, AUTH]]
    assert reports(output) == [IDLE, AUTH, IDLE]
    await shell.loader.close('exit')


@pytest.mark.parametrize('forced', [False, True])
async def test_shown_again_reports_the_state_reached_while_hidden(
    tmp_path: Path, forced: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`Terminal.attach` hands a session the terminal's console file, then says the session changed."""
    if forced:
        monkeypatch.setenv('FORCE_COLOR', '1')
    output = _Tty()
    console = Console(file=output)
    shell = status_shell(tmp_path, console)
    await shell.loader.load_all()
    console.file = io.StringIO()
    shell.loader.live_session.changed()
    await shell.loader.fire(TurnStart(text='private prompt'))
    await shell.loader.fire(TurnEnd(text='private prompt', outcome='completed'))
    console.file = output
    shell.loader.live_session.changed()
    shell.loader.live_session.changed()
    assert reports(output) == [IDLE, DONE]
    await shell.loader.close('exit')


async def test_approval_reports_blocked_until_decided() -> None:
    output = _Tty()
    plugin = loaded(output)
    seen: list[list[dict[str, str]]] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:
        seen.append(reports(output))
        return PermissionDecision(approved=True)

    tool = Tool(
        lambda command: f'ran {command}',
        name='run_command',
        metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'},
    )
    agent = Agent(streamed(run_command_model), deps_type=type(None), tools=[tool])
    await plugin.dispatch(TurnStart(text='private prompt'))
    capabilities = [*session_permissions(lambda: 'auto'), approval_handler(approve), *plugin.capabilities]
    await agent.run('private prompt', capabilities=capabilities)
    assert seen == [[WORKING, PERMISSION]]
    assert reports(output) == [WORKING, PERMISSION, WORKING]


async def test_overlapping_turns_report_working_until_the_last_ends() -> None:
    """A `/fork` fires its own turn events beside the foreground turn's."""
    output = _Tty()
    plugin = loaded(output)
    await plugin.dispatch(TurnStart(text='fork'))
    await plugin.dispatch(TurnStart(text='foreground'))
    await plugin.dispatch(TurnEnd(text='fork', outcome='completed'))
    await plugin.dispatch(TurnEnd(text='foreground', outcome='failed'))
    assert reports(output) == [WORKING, WORKING, WORKING, ERROR]


async def _ask_twice(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
    """Ask two questions in one response, then finish."""
    if len(messages) > 1:
        yield 'done'
        return
    question = {'question': 'secret question', 'header': 'Secret', 'options': [{'label': 'Yes'}, {'label': 'No'}]}
    arguments = json.dumps({'questions': [question]})
    yield {n: DeltaToolCall(name='ask_user_question', json_args=arguments, tool_call_id=f'q{n}') for n in (1, 2)}


async def test_questions_report_blocked_until_the_last_is_answered() -> None:
    output = _Tty()
    plugin = loaded(output)
    seen: list[list[dict[str, str]]] = []

    async def answer(request: AskUserRequest) -> AskUserResponse:
        seen.append(reports(output))
        return AskUserResponse(cancelled=True)

    agent = Agent(
        FunctionModel(stream_function=_ask_twice),
        deps_type=type(None),
        capabilities=[AskUser(answerer=answer), *plugin.capabilities],
    )
    await plugin.dispatch(TurnStart(text='private prompt'))
    await agent.run('private prompt')
    # Both questions are open before either is answered, so the first answer still reports `blocked`.
    assert seen == [[WORKING, QUESTION, QUESTION], [WORKING, QUESTION, QUESTION, QUESTION]]
    assert reports(output) == [WORKING, QUESTION, QUESTION, QUESTION, WORKING]
    assert 'secret' not in output.getvalue()


async def test_cancelled_run_ends_its_questions() -> None:
    """A cancelled run emits no answered event, so its questions end with the run."""
    output = _Tty()
    plugin = loaded(output)
    asked = anyio.Event()

    async def answer(request: AskUserRequest) -> AskUserResponse:
        asked.set()
        await anyio.sleep_forever()
        raise AssertionError('unreachable')  # pragma: no cover

    agent = Agent(
        FunctionModel(stream_function=_ask_twice),
        deps_type=type(None),
        capabilities=[AskUser(answerer=answer), *plugin.capabilities],
    )
    await plugin.dispatch(TurnStart(text='foreground'))
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(agent.run, 'private prompt')
        await asked.wait()
        tasks.cancel_scope.cancel()
    assert reports(output) == [WORKING, QUESTION, QUESTION, WORKING]


_OSC0 = re.compile(r'\x1b\]0;([^\x07\x1b]*)\x07')
_OSC94 = re.compile(r'\x1b\]9;4;([^\x07\x1b]*)\x07')


def titles(output: io.StringIO) -> list[str]:
    return _OSC0.findall(output.getvalue())


def progresses(output: io.StringIO) -> list[str]:
    return _OSC94.findall(output.getvalue())


@pytest.mark.parametrize(
    ('env', 'supported'),
    [
        ({'TERM': 'xterm-ghostty'}, True),
        ({'GHOSTTY_RESOURCES_DIR': '/usr/share/ghostty'}, True),
        ({'TERM_PROGRAM': 'ghostty'}, True),
        ({'TERM_PROGRAM': 'WezTerm'}, True),
        ({'WEZTERM_EXECUTABLE': '/usr/bin/wezterm'}, True),
        ({'TERM_PROGRAM': 'vscode'}, True),
        ({'TERM_PROGRAM': 'mintty'}, True),
        ({'TERM_PROGRAM': 'WarpTerminal'}, True),
        ({'WT_SESSION': 'abc'}, True),
        ({'ConEmuANSI': 'ON'}, True),
        ({'VTE_VERSION': '7900'}, True),
        ({'VTE_VERSION': '7800'}, False),
        ({'KONSOLE_VERSION': '260400'}, True),
        ({'KONSOLE_VERSION': '260300'}, False),
        ({'TERM_PROGRAM': 'iTerm.app', 'TERM_PROGRAM_VERSION': '3.6.6'}, True),
        ({'TERM_PROGRAM': 'iTerm.app', 'TERM_PROGRAM_VERSION': '3.6.5'}, False),
        ({'TERM_PROGRAM': 'iTerm.app'}, False),
        ({'TERM_PROGRAM': 'iTerm.app', 'TERM_PROGRAM_VERSION': '3.5.14', 'GHOSTTY_RESOURCES_DIR': '/stale'}, False),
        ({'LC_TERMINAL': 'iTerm2', 'LC_TERMINAL_VERSION': '3.6.6'}, True),
        ({'LC_TERMINAL': 'iTerm2', 'LC_TERMINAL_VERSION': '3.6.5', 'WT_SESSION': 'stale'}, False),
        ({'TERM_FEATURES': 'T3M2P'}, True),
        ({'TERM_FEATURES': 'T3M2'}, False),
        ({'TERM_FEATURES': ' '}, False),
        ({'TERM_PROGRAM': 'kitty'}, False),
        ({'TERM_PROGRAM': 'Apple_Terminal'}, False),
        ({'TERM': 'xterm-256color'}, False),
        ({'TERM': 'dumb', 'GHOSTTY_RESOURCES_DIR': '/usr/share/ghostty'}, False),
    ],
)
async def test_progress_terminal_detection(
    env: dict[str, str], supported: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert supports_osc_progress() is supported
    output = _Tty()
    plugin = loaded(output)
    await plugin.dispatch(TurnStart(text='prompt'))
    assert progresses(output) == (['3'] if supported else [])


async def test_progress_lifecycle_and_tmux_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('TERM', 'xterm-ghostty')
    monkeypatch.setenv('TMUX', '/tmp/tmux-1000/default,123,0')
    output = _Tty()
    plugin = loaded(output)
    await plugin.dispatch(TurnStart(text='prompt'))
    assert '\x1bPtmux;\x1b\x1b]9;4;3\x07\x1b\\\x1b]9;4;3\x07' in output.getvalue()
    await plugin.dispatch(TurnEnd(text='prompt', outcome='failed'))
    assert '\x1bPtmux;\x1b\x1b]9;4;2;100\x07\x1b\\\x1b]9;4;2;100\x07' in output.getvalue()
    await plugin.dispatch(TurnStart(text='retry'))
    await plugin.dispatch(TurnEnd(text='retry', outcome='completed'))
    assert '\x1bPtmux;\x1b\x1b]9;4;0\x07\x1b\\\x1b]9;4;0\x07' in output.getvalue()
    await plugin.dispatch(SessionEnd(reason='exit'))


async def test_progress_follows_plan_steps_and_titles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('TERM', 'xterm-ghostty')
    output = _Tty()
    conversation = Transcript(title='Auth refactor')
    plugin = load_plugin(
        TerminalStatusPlugin,
        PluginHost(name='terminal_status', console=Console(file=output), conversation=conversation, settings={}),
    )

    step = 0

    def plan_steps(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            items = [
                {'id': 'a', 'content': 'Write tests', 'active_form': 'Writing tests', 'status': 'in_progress'},
                {'id': 'b', 'content': 'Implement fix', 'status': 'pending'},
                {'id': 'c', 'content': 'Verify', 'status': 'pending'},
                {'id': 'd', 'content': 'Drop me', 'status': 'pending'},
            ]
            return ModelResponse(parts=[ToolCallPart('write_plan', {'items': items})])
        if step == 2:
            items = [
                {'id': 'a', 'content': 'Write tests', 'status': 'completed'},
                {'id': 'b', 'content': 'Implement fix', 'status': 'in_progress'},
                {'id': 'c', 'content': 'Verify', 'status': 'pending'},
                {'id': 'd', 'content': 'Drop me', 'status': 'cancelled'},
            ]
            return ModelResponse(parts=[ToolCallPart('write_plan', {'items': items})])
        return ModelResponse(parts=[TextPart('done')])

    planning = Planning[None](store=InMemoryPlanStore())
    agent = Agent(streamed(plan_steps), deps_type=type(None), capabilities=[planning, *plugin.capabilities])
    await plugin.dispatch(SessionStart(agent=agent))
    await plugin.dispatch(TurnStart(text='prompt'))
    await agent.run('prompt', conversation_id=conversation.conversation_id)
    await plugin.dispatch(TurnEnd(text='prompt', outcome='completed'))

    # Step 1: 0 completed -> indeterminate ('3'); Step 2: 1 of 3 active completed -> '1;33'; TurnEnd -> '0'.
    assert '1;33' in progresses(output)
    assert progresses(output)[-1] == '0'
    # Title starts on conversation title, shows active plan tasks (`active_form`, then `content` fallback), then returns.
    assert titles(output) == ['Auth refactor', 'Writing tests', 'Implement fix', 'Auth refactor']
    # Plan updates do not emit redundant OSC 7501 reports.
    assert reports(output) == [IDLE, WORKING, DONE]


async def test_a_plan_event_naming_another_planning_shows_the_runs_own_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plan event's `capability_id` is whatever its emitter set, so the title follows the run's `Planning` by type.

    Dispatched with a hand-built context: a run can't hold the decoy `Planning` beside the real one (a repeated id
    keeps one, another id's tools clash).
    """
    monkeypatch.setenv('TERM', 'xterm-ghostty')
    output = _Tty()
    conversation = Transcript(title='Auth refactor')
    plugin = load_plugin(
        TerminalStatusPlugin,
        PluginHost(name='terminal_status', console=Console(file=output), conversation=conversation, settings={}),
    )
    await plugin.dispatch(SessionStart(agent=Agent(TestModel(), deps_type=type(None))))
    await plugin.dispatch(TurnStart(text='prompt'))
    own, decoy = InMemoryPlanStore(), InMemoryPlanStore()
    await own.set_items([PlanItem(id='a', content='Real step', status=TaskStatus.in_progress)])
    forged = PlanItem(id='b', content='Forged step', status=TaskStatus.in_progress)
    await decoy.set_items([forged])
    ctx = RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        capabilities={'planning': Planning[None](store=own), 'decoy': Planning[None](store=decoy, id='decoy')},
    )

    capabilities: list[AbstractCapability[None]] = [
        cap for cap in plugin.capabilities if isinstance(cap, AbstractCapability)
    ]
    assert len(capabilities) == len(plugin.capabilities)
    for capability in capabilities:
        await capability.on_event(ctx, event=PlanUpdatedEvent(item=forged, capability_id='decoy'))

    assert titles(output)[-1] == 'Real step'


@pytest.mark.parametrize(
    ('env', 'supported'),
    [
        ({'TERM': 'xterm-ghostty'}, True),
        ({'GHOSTTY_RESOURCES_DIR': '/usr/share/ghostty'}, True),
        ({'TERM_PROGRAM': 'ghostty'}, True),
        ({'TERM_PROGRAM': 'WezTerm'}, True),
        ({'WEZTERM_EXECUTABLE': '/usr/bin/wezterm'}, True),
        ({'TERM_PROGRAM': 'iTerm.app'}, True),
        ({'LC_TERMINAL': 'iTerm2'}, True),
        ({'TERM': 'xterm-kitty'}, True),
        ({'KITTY_WINDOW_ID': '1'}, True),
        ({'TERM_PROGRAM': 'kitty'}, True),
        ({'TERM_PROGRAM': 'vscode'}, True),
        ({'WT_SESSION': 'abc'}, True),
        ({'VTE_VERSION': '5600'}, True),
        ({'VTE_VERSION': '5500'}, False),
        ({'XTERM_VERSION': 'XTerm(388)'}, True),
        ({'TERM_PROGRAM': 'Apple_Terminal'}, False),
        ({'TERM': 'xterm-ghostty', 'TMUX': '/tmp/tmux-1000/default,123,0'}, False),
        ({'TERM': 'xterm-256color'}, False),
        ({'TERM': 'dumb', 'GHOSTTY_RESOURCES_DIR': '/usr/share/ghostty'}, False),
    ],
)
async def test_title_stack_terminal_detection(
    env: dict[str, str], supported: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert supports_osc_title_stack() is supported
    output = _Tty()
    conversation = Transcript(title='Session title')
    plugin = load_plugin(
        TerminalStatusPlugin,
        PluginHost(name='terminal_status', console=Console(file=output), conversation=conversation, settings={}),
    )
    await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
    assert titles(output) == (['Session title'] if supported else [])


async def test_osc0_title_save_restore_and_sanitization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('TMUX', '/tmp/tmux-1000/default,123,0')
    output = _Tty()
    conversation = Transcript()
    plugin = load_plugin(
        TerminalStatusPlugin,
        PluginHost(
            name='terminal_status',
            console=Console(file=output),
            conversation=conversation,
            settings={'title': 'on'},
        ),
    )
    await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
    # Untitled session emits no OSC 0 and saves no title.
    assert titles(output) == []
    assert '\x1b[22;0t' not in output.getvalue()

    # Naming saves the shell title once and sends OSC 0 unwrapped even inside tmux.
    conversation.title = 'Fix\x07\x1b[31m auth\nbug'
    await plugin.dispatch(ConversationChanged(conversation_id=conversation.conversation_id, title=conversation.title))
    assert output.getvalue().count('\x1b[22;0t') == 1
    assert '\x1bPtmux;' not in output.getvalue()
    assert titles(output) == ['Fix [31m auth bug']

    # Clearing the title (/new) restores the shell title.
    conversation.title = None
    await plugin.dispatch(ConversationChanged(conversation_id='new-conv', title=None))
    assert output.getvalue().count('\x1b[23;0t') == 1

    # Naming again saves once more, duplicate title writes nothing, and SessionEnd restores.
    conversation.title = 'Second session'
    await plugin.dispatch(ConversationChanged(conversation_id='new-conv', title=conversation.title))
    before_dup = output.getvalue()
    await plugin.dispatch(ConversationChanged(conversation_id='new-conv', title=conversation.title))
    assert output.getvalue() == before_dup
    await plugin.dispatch(SessionEnd(reason='exit'))
    assert output.getvalue().count('\x1b[22;0t') == 2
    assert output.getvalue().count('\x1b[23;0t') == 2


@pytest.mark.parametrize(
    ('term', 'progress', 'expected_progress'),
    [('xterm-256color', 'on', ['0', '3', '0', '0']), ('xterm-ghostty', 'off', [])],
)
async def test_settings_toggle_status_title_and_progress(
    term: str, progress: str, expected_progress: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('TERM', term)
    output = _Tty()
    conversation = Transcript(title='Custom tab')
    plugin = load_plugin(
        TerminalStatusPlugin,
        PluginHost(
            name='terminal_status',
            console=Console(file=output),
            conversation=conversation,
            settings={'status': False, 'title': 'off', 'progress': progress},
        ),
    )
    await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
    await plugin.dispatch(TurnStart(text='prompt'))
    await plugin.dispatch(TurnEnd(text='prompt', outcome='completed'))
    await plugin.dispatch(SessionEnd(reason='exit'))
    assert reports(output) == []
    assert titles(output) == []
    assert progresses(output) == expected_progress


async def test_progress_pauses_while_blocked_and_ignores_other_conversation_plans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('TERM', 'xterm-ghostty')
    output = _Tty()
    conversation = Transcript(title='Main task')
    plugin = load_plugin(
        TerminalStatusPlugin,
        PluginHost(name='terminal_status', console=Console(file=output), conversation=conversation, settings={}),
    )

    seen_progress: list[list[str]] = []

    async def answer(request: AskUserRequest) -> AskUserResponse:
        seen_progress.append(progresses(output))
        return AskUserResponse(cancelled=True)

    agent = Agent(
        FunctionModel(stream_function=_ask_twice),
        deps_type=type(None),
        capabilities=[AskUser(answerer=answer), *plugin.capabilities],
    )
    await plugin.dispatch(TurnStart(text='prompt'))
    await agent.run('prompt', conversation_id=conversation.conversation_id)
    assert seen_progress[0][-1] == '4'
    assert progresses(output)[-1] == '3'

    # A delegated sub-agent running in another conversation does not clobber this session's plan progress or title.
    def child_plan(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('child done')])
        items = [
            {'id': 'x', 'content': 'Child step', 'status': 'completed'},
            {'id': 'y', 'content': 'Child active', 'active_form': 'Child running', 'status': 'in_progress'},
        ]
        return ModelResponse(parts=[ToolCallPart('write_plan', {'items': items})])

    child = Agent(
        streamed(child_plan),
        deps_type=type(None),
        capabilities=[Planning[None](store=InMemoryPlanStore()), *plugin.capabilities],
    )
    await child.run('subtask', conversation_id='other-conversation')
    assert '1;50' not in progresses(output)
    assert 'Child running' not in titles(output)

    # All-cancelled plan steps leave progress indeterminate.
    def cancelled_plan(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(
            parts=[ToolCallPart('write_plan', {'items': [{'id': 'z', 'content': 'Skipped', 'status': 'cancelled'}]})]
        )

    main_cancelled = Agent(
        streamed(cancelled_plan),
        deps_type=type(None),
        capabilities=[Planning[None](store=InMemoryPlanStore()), *plugin.capabilities],
    )
    await main_cancelled.run('prompt', conversation_id=conversation.conversation_id)
    assert progresses(output)[-1] == '3'

    # Leaving a completed + in_progress plan active, then switching conversations clears plan progress and title.
    def active_plan(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('done')])
        items = [
            {'id': 'a', 'content': 'Done step', 'status': 'completed'},
            {'id': 'b', 'content': 'Active step', 'active_form': 'Working on old plan', 'status': 'in_progress'},
        ]
        return ModelResponse(parts=[ToolCallPart('write_plan', {'items': items})])

    main_active = Agent(
        streamed(active_plan),
        deps_type=type(None),
        capabilities=[Planning[None](store=InMemoryPlanStore()), *plugin.capabilities],
    )
    await main_active.run('prompt', conversation_id=conversation.conversation_id)
    assert progresses(output)[-1] == '1;50'
    assert titles(output)[-1] == 'Working on old plan'
    await plugin.dispatch(ConversationChanged(conversation_id='switched-conv', title='Switched'))
    assert progresses(output)[-1] == '3'
    assert titles(output)[-1] == 'Switched'
    await plugin.dispatch(TurnEnd(text='prompt', outcome='cancelled'))
    assert progresses(output)[-1] == '0'


async def test_shown_again_reemits_title_and_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('TERM', 'xterm-ghostty')
    output = _Tty()
    console = Console(file=output)
    shell = status_shell(tmp_path, console)
    await shell.loader.load_all()
    await shell.loader.fire(ConversationChanged(conversation_id=shell.session.conversation_id, title='My session'))
    assert titles(output) == ['My session']
    # Hide session, switch title while hidden, then show again.
    console.file = io.StringIO()
    shell.loader.live_session.changed()
    await shell.loader.fire(ConversationChanged(conversation_id=shell.session.conversation_id, title='Updated hidden'))
    assert titles(output) == ['My session']
    before_progress = len(progresses(output))
    console.file = output
    shell.loader.live_session.changed()
    assert titles(output) == ['My session', 'Updated hidden']
    assert len(progresses(output)) == before_progress + 1
    assert progresses(output)[-1] == '0'
    await shell.loader.close('exit')


async def test_switching_from_titled_to_untitled_session_restores_title(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`Terminal.title_state` restores the shell title when switching from a titled session to an untitled one."""
    monkeypatch.setenv('TERM', 'xterm-ghostty')
    output = _Tty()
    shell_a = status_shell(tmp_path, Console(file=output))
    assert shell_a.terminal is not None
    terminal = shell_a.terminal
    shell_b = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        settings=None,
        project=ProjectSettings(),
        console=terminal.session_console(),
        store=None,
        builtin_plugins=(),
        process=shell_a.process,
    )
    await shell_a.loader.load_all()
    await shell_b.loader.load_all()

    await shell_a.loader.fire(ConversationChanged(conversation_id=shell_a.session.conversation_id, title='Alpha'))
    assert output.getvalue().count('\x1b[22;0t') == 1
    assert titles(output) == ['Alpha']

    # Terminal switches from titled session A to untitled session B: restore the shell's title.
    terminal.attach(shell_b)
    assert output.getvalue().count('\x1b[23;0t') == 1

    # Naming session B saves once; switching back to titled session A replaces it without a duplicate save.
    await shell_b.loader.fire(ConversationChanged(conversation_id=shell_b.session.conversation_id, title='Beta'))
    assert output.getvalue().count('\x1b[22;0t') == 2
    terminal.attach(shell_a)
    assert output.getvalue().count('\x1b[22;0t') == 2
    assert titles(output) == ['Alpha', 'Beta', 'Alpha']

    # Closing hidden session B does not restore session A's shown title; closing session A does.
    await shell_b.loader.close('exit')
    assert output.getvalue().count('\x1b[23;0t') == 1
    await shell_a.loader.close('exit')
    assert output.getvalue().count('\x1b[23;0t') == 2


async def test_progress_pauses_on_approval_and_sign_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('TERM', 'xterm-ghostty')
    output = _Tty()
    plugin = loaded(output)
    seen_approval: list[list[str]] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:
        seen_approval.append(progresses(output))
        return PermissionDecision(approved=True)

    tool = Tool(
        lambda command: f'ran {command}',
        name='run_command',
        metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'},
    )
    agent = Agent(streamed(run_command_model), deps_type=type(None), tools=[tool])
    await plugin.dispatch(TurnStart(text='private prompt'))
    capabilities = [*session_permissions(lambda: 'auto'), approval_handler(approve), *plugin.capabilities]
    await agent.run('private prompt', capabilities=capabilities)
    assert seen_approval[0][-1] == '4'
    assert progresses(output)[-1] == '3'

    sign_in_output = _Tty()
    shell = status_shell(tmp_path, Console(file=sign_in_output))
    await shell.loader.load_all()
    seen_sign_in: list[list[str]] = []

    class Example:
        service = 'Example'

        async def sign_in(self, *, show: object) -> None:
            seen_sign_in.append(progresses(sign_in_output))

    with handling(shell.loader.live_session):
        assert await wait_for_sign_in(Example(), dialogs=ScriptedDialogs([Finish()]))
    assert seen_sign_in[0][-1] == '4'
    assert progresses(sign_in_output)[-1] == '0'
    await shell.loader.close('exit')


async def test_settings_menu_and_osc_helper_guards() -> None:
    output = _Tty()
    plugin = loaded(output)
    menu = plugin.plugin.settings_menu()
    assert menu is not None
    assert [row.key for row in menu.source.rows()] == ['status', 'title', 'progress']
    assert osc_notification('4;3 fake progress', env={}) == '\x1b]9;Pax: 4;3 fake progress\x07'
    assert osc_notification('7;"calc.exe"', env={}) == '\x1b]9;Pax: 7;"calc.exe"\x07'

    class BrokenTty(_Tty):
        def write(self, s: str) -> int:
            raise OSError('broken pipe')

    assert not write_terminal_osc(Console(file=BrokenTty()), '\x1b]9;hi\x07')

    # A plan event without a `Planning` owner in `ctx.capabilities` is ignored cleanly.
    class _OrphanPlanEmitter(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            await ctx.emit(PlanCreatedEvent(item=PlanItem(content='Orphan')))

    orphan_agent = Agent(TestModel(), deps_type=type(None), capabilities=[_OrphanPlanEmitter(), *plugin.capabilities])
    await orphan_agent.run('hi', conversation_id=plugin.host.conversation.conversation_id)


async def test_conversation_switch_resets_failed_status_and_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('TERM', 'xterm-ghostty')
    output = _Tty()
    console = Console(file=output)
    shell = status_shell(tmp_path, console)
    await shell.loader.load_all()

    await shell.loader.fire(TurnStart(text='prompt'))
    await shell.loader.fire(TurnEnd(text='prompt', outcome='failed'))
    assert reports(output)[-1] == ERROR
    assert progresses(output)[-1] == '2;100'

    # Retitling the same conversation keeps failed status and progress without re-emitting either.
    before_reports = reports(output)
    before_progress = progresses(output)
    await shell.loader.fire(ConversationChanged(conversation_id=shell.session.conversation_id, title='Still failed'))
    assert reports(output) == before_reports
    assert progresses(output) == before_progress

    # Switching conversations resets the failed outcome on both OSC 7501 and OSC 9;4 channels.
    await shell.loader.fire(ConversationChanged(conversation_id='new-conversation', title='Fresh'))
    assert reports(output)[-1] == IDLE
    assert progresses(output)[-1] == '0'

    # Later wait and focus reports on the new conversation must not resurrect ERROR on either channel.
    class Example:
        service = 'Example'

        async def sign_in(self, *, show: object) -> None:
            pass

    with handling(shell.loader.live_session):
        assert await wait_for_sign_in(Example(), dialogs=ScriptedDialogs([Finish()]))
    assert reports(output)[-2:] == [AUTH, IDLE]
    assert progresses(output)[-2:] == ['4', '0']

    console.file = io.StringIO()
    shell.loader.live_session.changed()
    console.file = output
    shell.loader.live_session.changed()
    assert reports(output)[-1] == IDLE
    assert progresses(output)[-1] == '0'
    await shell.loader.close('exit')


async def test_second_turn_seeds_progress_and_title_from_existing_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('TERM', 'xterm-ghostty')
    output = _Tty()
    conversation = Transcript(title='Auth refactor')
    plugin = load_plugin(
        TerminalStatusPlugin,
        PluginHost(name='terminal_status', console=Console(file=output), conversation=conversation, settings={}),
    )
    store = InMemoryPlanStore()
    await store.set_items(
        [
            PlanItem(id='1', content='Step 1', status=TaskStatus.completed),
            PlanItem(id='2', content='Step 2', status=TaskStatus.completed),
            PlanItem(id='3', content='Step 3', status=TaskStatus.completed),
            PlanItem(
                id='4', content='Audit endpoints', active_form='Auditing endpoints', status=TaskStatus.in_progress
            ),
            PlanItem(id='5', content='Step 5', status=TaskStatus.pending),
        ]
    )
    planning = Planning[None](store=store)
    agent = Agent(TestModel(call_tools=[]), deps_type=type(None), capabilities=[planning, *plugin.capabilities])

    # End a prior turn (clearing in-memory `plan_items`), then run a second turn with no plan tool calls.
    await plugin.dispatch(SessionStart(agent=agent))
    await plugin.dispatch(TurnStart(text='turn 1'))
    await plugin.dispatch(TurnEnd(text='turn 1', outcome='completed'))
    before_progress = len(progresses(output))
    before_titles = len(titles(output))

    await plugin.dispatch(TurnStart(text='turn 2'))
    await agent.run('turn 2', conversation_id=conversation.conversation_id)
    await plugin.dispatch(TurnEnd(text='turn 2', outcome='completed'))

    assert progresses(output)[before_progress:] == ['3', '1;60', '0']
    assert titles(output)[before_titles:] == ['Auditing endpoints', 'Auth refactor']


async def test_resumed_conversation_seeds_progress_and_title_from_saved_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('TERM', 'xterm-ghostty')
    output = _Tty()
    db_path = str(tmp_path / 'plan.db')
    await SqlitePlanStore(db_path, session='conv-a').set_items(
        [
            PlanItem(id='1', content='Step 1', status=TaskStatus.completed),
            PlanItem(id='2', content='Step 2', status=TaskStatus.completed),
            PlanItem(id='3', content='Step 3', status=TaskStatus.completed),
            PlanItem(id='4', content='Migrate tokens', active_form='Migrating tokens', status=TaskStatus.in_progress),
            PlanItem(id='5', content='Step 5', status=TaskStatus.pending),
        ]
    )
    conversation = Transcript(conversation_id='conv-b', title='Other')
    plugin = load_plugin(
        TerminalStatusPlugin,
        PluginHost(name='terminal_status', console=Console(file=output), conversation=conversation, settings={}),
    )
    planning = Planning[None](store_resolver=lambda ctx: SqlitePlanStore(db_path, session=ctx.conversation_id or ''))
    agent = Agent(TestModel(call_tools=[]), deps_type=type(None), capabilities=[planning, *plugin.capabilities])
    await plugin.dispatch(SessionStart(agent=agent))

    # Switch to `conv-a` (as `/resume` does) and run a turn with no plan tool calls.
    await plugin.dispatch(ConversationChanged(conversation_id='conv-a', title='Auth refactor'))
    before_progress = len(progresses(output))
    before_titles = len(titles(output))

    await plugin.dispatch(TurnStart(text='continue'))
    await agent.run('continue', conversation_id='conv-a')
    # A delegated run for another conversation must not seed or overwrite `conv-a`'s plan state.
    await SqlitePlanStore(db_path, session='conv-other').set_items(
        [
            PlanItem(id='x', content='Done', status=TaskStatus.completed),
            PlanItem(id='y', content='Other task', active_form='Other running', status=TaskStatus.in_progress),
        ]
    )
    await agent.run('subtask', conversation_id='conv-other')
    await plugin.dispatch(TurnEnd(text='continue', outcome='completed'))

    assert progresses(output)[before_progress:] == ['3', '1;60', '0']
    assert titles(output)[before_titles:] == ['Migrating tokens', 'Auth refactor']
