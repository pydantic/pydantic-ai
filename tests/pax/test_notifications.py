"""Desktop notifications stay optional and do not expose conversation content."""

import io
import subprocess
from collections.abc import Sequence
from pathlib import Path

import anyio
import pytest
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent, Tool, ToolDefinition
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.ask_user import AskUser, AskUserRequest, AskUserResponse
from pydantic_ai_harness.permissions import PermissionDecision, PermissionRequest
from pydantic_ai_pax.app import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins import notifications
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginHost, TurnEnd, TurnOutcome, TurnStart, load_plugin
from pydantic_ai_pax.runtime.permissions import approval_handler, session_permissions
from pydantic_ai_pax.runtime.session_runtime import create_shell
from tests.pax.test_speculative_mode import streamed


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    messages: list[str] = []

    async def send(message: str) -> None:
        messages.append(message)

    monkeypatch.setattr(notifications, 'notify', send)
    monkeypatch.delenv('SSH_CONNECTION', raising=False)
    monkeypatch.delenv('SSH_TTY', raising=False)
    return messages


def host(*, terminal: bool = True) -> PluginHost[None]:
    return PluginHost(name='notifications', console=Console(file=io.StringIO(), force_terminal=terminal), settings={})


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
    plugin = load_plugin(notifications.NotificationsPlugin, host(terminal=environment != 'pipe'))
    assert plugin.capabilities == ()
    await plugin.dispatch(TurnEnd(text='secret prompt', outcome='completed'))
    assert sent == []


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


def _run_command(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Run one shell command, which `/permissions auto` holds for approval, then finish."""
    if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('run_command', {'command': 'rm -rf doomed'})])


async def test_approval_notifies_before_approver(sent: list[str]) -> None:
    plugin = load_plugin(notifications.NotificationsPlugin, host())

    async def approve(held: PermissionRequest) -> PermissionDecision:
        assert sent == ['Approval needed.']
        return PermissionDecision(approved=True)

    tool = Tool(
        lambda command: f'ran {command}',
        name='run_command',
        metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'},
    )
    agent = Agent(
        streamed(_run_command),
        deps_type=type(None),
        tools=[tool],
        capabilities=[*session_permissions(lambda: 'auto'), approval_handler(approve), *plugin.capabilities],
    )
    await agent.run('private prompt')
    assert sent == ['Approval needed.']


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
