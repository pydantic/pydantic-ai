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

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.ask_user import AskUser, AskUserRequest, AskUserResponse
from pydantic_ai_pax.app import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins.terminal_status import TerminalStatusPlugin
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import (
    LoadedPlugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    TurnEnd,
    TurnOutcome,
    TurnStart,
    load_plugin,
)
from pydantic_ai_pax.runtime.session_runtime import create_shell

_REPORT = re.compile(r'\x1b\]7501;([^\x07\x1b]*)(?:\x1b\\|\x07)')
_PAIR = re.compile(r'[a-z]+=[A-Za-z0-9_.,+/=-]+')

IDLE = {'state': 'idle', 'app': 'pax'}
WORKING = {'state': 'working', 'app': 'pax'}
QUESTION = {'state': 'blocked', 'app': 'pax', 'kind': 'question', 'msg': 'Your input is needed.'}
DONE = {'state': 'done', 'app': 'pax', 'msg': 'Task finished.'}
ERROR = {'state': 'error', 'app': 'pax', 'msg': 'Task failed.'}
CLEAR = {'state': 'clear', 'app': 'pax'}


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


def loaded(output: io.StringIO, *, terminal: bool = True, legacy_windows: bool = False) -> LoadedPlugin[None]:
    console = Console(file=output, force_terminal=terminal, legacy_windows=legacy_windows)
    return load_plugin(TerminalStatusPlugin, PluginHost(name='terminal_status', console=console, settings={}))


@pytest.mark.parametrize(('outcome', 'expected'), [('completed', DONE), ('failed', ERROR), ('cancelled', IDLE)])
async def test_turn_outcomes(outcome: TurnOutcome, expected: dict[str, str]) -> None:
    output = io.StringIO()
    plugin = loaded(output)
    await plugin.dispatch(TurnStart(text='secret prompt'))
    await plugin.dispatch(TurnEnd(text='secret prompt', outcome=outcome, error=ValueError('secret error')))
    assert reports(output) == [WORKING, expected]
    assert 'secret' not in output.getvalue()


@pytest.mark.parametrize('where', ['redirected', 'dumb', 'legacy_windows'])
async def test_no_reports_where_they_would_show_as_text(
    where: Literal['redirected', 'dumb', 'legacy_windows'], monkeypatch: pytest.MonkeyPatch
) -> None:
    if where == 'dumb':
        monkeypatch.setenv('TERM', 'dumb')
    output = io.StringIO()
    plugin = loaded(output, terminal=where != 'redirected', legacy_windows=where == 'legacy_windows')
    await plugin.dispatch(TurnStart(text='prompt'))
    await plugin.dispatch(TurnEnd(text='prompt', outcome='completed'))
    await plugin.dispatch(SessionEnd(reason='exit'))
    assert output.getvalue() == ''


async def test_session_start_and_end() -> None:
    output = io.StringIO()
    plugin = loaded(output)
    await plugin.dispatch(SessionStart(agent=Agent(TestModel()), settings=Settings()))
    await plugin.dispatch(SessionEnd(reason='exit'))
    assert reports(output) == [IDLE, CLEAR]


async def test_session_lifecycle_through_the_shell(tmp_path: Path) -> None:
    output = io.StringIO()
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        settings=None,
        project=ProjectSettings(),
        console=Console(file=output, force_terminal=True),
        store=SettingsStore(tmp_path / 'settings.db'),
        builtin_plugins=[plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'terminal_status'],
    )
    await shell.loader.load_all()
    assert reports(output) == [IDLE]
    await shell.loader.fire(await shell.run_turn(TurnStart(text='private prompt'), headless=True))
    assert reports(output) == [IDLE, WORKING, DONE]
    await shell.loader.command(['disable', 'terminal_status'])
    assert reports(output) == [IDLE, WORKING, DONE, CLEAR]
    await shell.loader.close('exit')


async def test_overlapping_turns_report_working_until_the_last_ends() -> None:
    """A `/fork` fires its own turn events beside the foreground turn's."""
    output = io.StringIO()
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
    output = io.StringIO()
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
    output = io.StringIO()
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
