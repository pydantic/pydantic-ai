"""Desktop notifications and terminal status reports stay optional and do not expose conversation content."""

import base64
import io
import json
import re
import subprocess
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import anyio
import pytest
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent, ToolDefinition
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.ask_user import AskUser, AskUserRequest, AskUserResponse
from pydantic_ai_pax.app import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins import notifications
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import (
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


QUESTION = {'state': 'blocked', 'app': 'pax', 'kind': 'question', 'msg': 'Your input is needed.'}
WORKING = {'state': 'working', 'app': 'pax'}


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    messages: list[str] = []

    async def send(message: str) -> None:
        messages.append(message)

    monkeypatch.setattr(notifications, 'notify', send)
    monkeypatch.delenv('SSH_CONNECTION', raising=False)
    monkeypatch.delenv('SSH_TTY', raising=False)
    return messages


def host(*, terminal: bool = True, output: io.StringIO | None = None) -> PluginHost[None]:
    console = Console(file=output or io.StringIO(), force_terminal=terminal)
    return PluginHost(name='notifications', console=console, settings={})


@pytest.mark.parametrize(
    ('outcome', 'expected'),
    [
        ('completed', ['Task finished.']),
        ('failed', ['Task failed. Check the terminal for details.']),
        ('cancelled', []),
    ],
)
async def test_turn_outcomes(outcome: TurnOutcome, expected: list[str], sent: list[str]) -> None:
    plugin = load_plugin(notifications.NotificationsPlugin, host())
    await plugin.dispatch(TurnEnd(text='secret prompt', outcome=outcome, error=ValueError('secret error')))
    assert sent == expected


@pytest.mark.parametrize('environment', ['pipe', 'SSH_CONNECTION', 'SSH_TTY'])
async def test_nonlocal_or_noninteractive_is_quiet(
    environment: str, sent: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    if environment != 'pipe':
        monkeypatch.setenv(environment, 'remote')
    output = io.StringIO()
    plugin = load_plugin(notifications.NotificationsPlugin, host(terminal=environment != 'pipe', output=output))
    await plugin.dispatch(TurnEnd(text='secret prompt', outcome='completed'))
    assert sent == []
    # Status reports travel through the terminal, so they reach it over SSH too.
    expected = [] if environment == 'pipe' else [{'state': 'done', 'app': 'pax', 'msg': 'Task finished.'}]
    assert reports(output) == expected


@pytest.mark.parametrize(
    ('outcome', 'expected'),
    [
        ('completed', {'state': 'done', 'app': 'pax', 'msg': 'Task finished.'}),
        ('failed', {'state': 'error', 'app': 'pax', 'msg': 'Task failed. Check the terminal for details.'}),
        ('cancelled', {'state': 'idle', 'app': 'pax'}),
    ],
)
async def test_status_report_turn_outcomes(outcome: TurnOutcome, expected: dict[str, str], sent: list[str]) -> None:
    output = io.StringIO()
    plugin = load_plugin(notifications.NotificationsPlugin, host(output=output))
    await plugin.dispatch(TurnStart(text='secret prompt'))
    await plugin.dispatch(TurnEnd(text='secret prompt', outcome=outcome, error=ValueError('secret error')))
    assert reports(output) == [WORKING, expected]
    assert 'secret' not in output.getvalue()


async def test_status_report_session_lifecycle(tmp_path: Path, sent: list[str]) -> None:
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
        builtin_plugins=[plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'notifications'],
    )
    await shell.loader.load_all()
    assert reports(output) == [{'state': 'idle', 'app': 'pax'}]
    await shell.loader.fire(await shell.run_turn(TurnStart(text='private prompt'), headless=True))
    assert reports(output)[1:] == [WORKING, {'state': 'done', 'app': 'pax', 'msg': 'Task finished.'}]
    await shell.loader.close('exit')
    assert reports(output)[3:] == [{'state': 'clear', 'app': 'pax'}]


async def test_status_report_unload_clears(sent: list[str]) -> None:
    output = io.StringIO()
    plugin = load_plugin(notifications.NotificationsPlugin, host(output=output))
    await plugin.dispatch(SessionStart(agent=Agent(TestModel()), settings=Settings()))
    await plugin.dispatch(SessionEnd(reason='exit'))
    assert reports(output) == [{'state': 'idle', 'app': 'pax'}, {'state': 'clear', 'app': 'pax'}]


async def test_overlapping_turns_report_working_until_the_last_ends(sent: list[str]) -> None:
    """A `/fork` fires its own turn events beside the foreground turn's."""
    output = io.StringIO()
    plugin = load_plugin(notifications.NotificationsPlugin, host(output=output))
    await plugin.dispatch(TurnStart(text='fork'))
    await plugin.dispatch(TurnStart(text='foreground'))
    await plugin.dispatch(TurnEnd(text='fork', outcome='completed'))
    await plugin.dispatch(TurnStart(text='another fork'))
    await plugin.dispatch(TurnEnd(text='another fork', outcome='cancelled'))
    await plugin.dispatch(TurnEnd(text='foreground', outcome='failed'))
    error = {'state': 'error', 'app': 'pax', 'msg': 'Task failed. Check the terminal for details.'}
    assert reports(output) == [WORKING, error]


async def _ask_twice(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
    """Ask two questions in one response, then finish."""
    if len(messages) > 1:
        yield 'done'
        return
    question = {'question': 'secret question', 'header': 'Secret', 'options': [{'label': 'Yes'}, {'label': 'No'}]}
    arguments = json.dumps({'questions': [question]})
    yield {n: DeltaToolCall(name='ask_user_question', json_args=arguments, tool_call_id=f'q{n}') for n in (1, 2)}


class _Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


async def test_shown_again_reports_even_an_unchanged_state(sent: list[str]) -> None:
    """While the terminal shows another live session, that session writes to the pane instead."""
    output = _Tty()
    console = Console(file=output)
    plugin = load_plugin(
        notifications.NotificationsPlugin, PluginHost(name='notifications', console=console, settings={})
    )
    await plugin.dispatch(TurnStart(text='first'))
    console.file = io.StringIO()
    await plugin.dispatch(TurnEnd(text='first', outcome='completed'))
    console.file = output
    await plugin.dispatch(TurnStart(text='second'))
    assert reports(output) == [WORKING, WORKING]


async def test_questions_report_blocked_until_the_last_is_answered(sent: list[str]) -> None:
    output = io.StringIO()
    plugin = load_plugin(notifications.NotificationsPlugin, host(output=output))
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
    # Both questions are open before either is answered, so answering the first must not report `working`.
    assert seen == [[WORKING, QUESTION], [WORKING, QUESTION]]
    assert reports(output) == [WORKING, QUESTION, WORKING]
    assert 'secret' not in output.getvalue()


async def test_cancelled_run_ends_its_questions(sent: list[str]) -> None:
    """A cancelled run emits no answered event, so its questions end with the run."""
    output = io.StringIO()
    plugin = load_plugin(notifications.NotificationsPlugin, host(output=output))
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
    assert reports(output) == [WORKING, QUESTION, WORKING]


async def test_question_notifies_before_answerer(sent: list[str]) -> None:
    plugin = load_plugin(notifications.NotificationsPlugin, host())

    async def answer(request: AskUserRequest) -> AskUserResponse:
        assert sent == ['Your input is needed.']
        return AskUserResponse(cancelled=True)

    class QuestionModel(TestModel):
        def gen_tool_args(self, tool_def: ToolDefinition) -> JsonValue:
            return {
                'questions': [
                    {'question': 'secret question', 'header': 'Secret', 'options': [{'label': 'Yes'}, {'label': 'No'}]}
                ]
            }

    agent = Agent(
        QuestionModel(call_tools=['ask_user_question']),
        deps_type=type(None),
        capabilities=[AskUser(answerer=answer), *plugin.capabilities],
    )
    await agent.run('private prompt')
    assert sent == ['Your input is needed.']


async def test_default_plugin_disable_enable(tmp_path: Path, sent: list[str]) -> None:
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        settings=None,
        project=ProjectSettings(),
        console=Console(file=io.StringIO(), force_terminal=True),
        store=SettingsStore(tmp_path / 'settings.db'),
        builtin_plugins=[plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'notifications'],
    )
    await shell.loader.load_all()
    await shell.loader.fire(await shell.run_turn(TurnStart(text='private prompt'), headless=True))
    assert sent == ['Task finished.']
    await shell.loader.command(['disable', 'notifications'])
    await shell.loader.fire(await shell.run_turn(TurnStart(text='another private prompt'), headless=True))
    assert sent == ['Task finished.']
    await shell.loader.command(['enable', 'notifications'])
    await shell.loader.fire(await shell.run_turn(TurnStart(text='third private prompt'), headless=True))
    assert sent == ['Task finished.', 'Task finished.']
    await shell.loader.close('exit')


@pytest.mark.parametrize('platform', ['darwin', 'linux', 'win32'])
async def test_native_command(platform: str, monkeypatch: pytest.MonkeyPatch) -> None:
    commands: list[list[str]] = []

    async def run(command: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        assert kwargs == {'stdout': subprocess.DEVNULL, 'stderr': subprocess.DEVNULL, 'check': False}
        commands.append(list(command))
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(notifications.sys, 'platform', platform)
    monkeypatch.setattr(notifications.anyio, 'run_process', run)
    message = 'Quotes " and \\ and newlines\n are data'
    await notifications.notify(message)
    if platform == 'darwin':
        assert commands == [
            [
                '/usr/bin/osascript',
                '-e',
                'on run argv\n display notification (item 1 of argv) with title "Pax"\nend run',
                message,
            ]
        ]
    elif platform == 'linux':
        assert commands == [['/usr/bin/notify-send', '--app-name=Pax', '--', 'Pax', message]]
    else:
        assert commands == []


@pytest.mark.parametrize('error', [FileNotFoundError(), PermissionError(), TimeoutError()])
async def test_notification_service_failure(error: Exception, monkeypatch: pytest.MonkeyPatch) -> None:
    async def run(command: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise error

    monkeypatch.setattr(notifications.sys, 'platform', 'darwin')
    monkeypatch.setattr(notifications.anyio, 'run_process', run)
    await notifications.notify('Task finished.')


async def test_cancellation_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    started = anyio.Event()
    cleaned = anyio.Event()

    async def run(command: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        started.set()
        try:
            await anyio.sleep_forever()
        finally:
            cleaned.set()
        raise AssertionError('unreachable')  # pragma: no cover

    monkeypatch.setattr(notifications.sys, 'platform', 'darwin')
    monkeypatch.setattr(notifications.anyio, 'run_process', run)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(notifications.notify, 'Task finished.')
        await started.wait()
        tasks.cancel_scope.cancel()
    assert cleaned.is_set()
