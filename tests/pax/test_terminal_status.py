"""OSC 7501 terminal status reports are well formed, follow the session's state, and hold no conversation content."""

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

from pydantic_ai import Agent, Tool
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.ask_user import AskUser, AskUserRequest, AskUserResponse
from pydantic_ai_harness.permissions import PermissionDecision, PermissionRequest
from pydantic_ai_pax.app import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins.terminal_status import TerminalStatusPlugin
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import (
    ForkInfo,
    LoadedPlugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    TurnEnd,
    TurnOutcome,
    TurnStart,
    load_plugin,
)
from pydantic_ai_pax.plugins.process_plugins import handling
from pydantic_ai_pax.plugins.sign_in import wait_for_sign_in
from pydantic_ai_pax.runtime.permissions import approval_handler, session_permissions
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from tests.pax.dialog_script import Finish, ScriptedDialogs
from tests.pax.test_speculative_mode import streamed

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
    await plugin.dispatch(SessionStart(agent=Agent(TestModel()), settings=Settings()))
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
        assert await wait_for_sign_in(Example(), ScriptedDialogs([Finish()]))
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


def _run_command(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Run one shell command, which `/permissions auto` holds for approval, then say what it returned."""
    returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
    if returned:
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('run_command', {'command': 'rm -rf doomed'})])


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
    agent = Agent(streamed(_run_command), deps_type=type(None), tools=[tool])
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
