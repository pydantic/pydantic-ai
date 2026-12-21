"""Notifications stay optional and carry no conversation content, over the desktop notifier locally and OSC 9 over SSH, tmux, or fallback."""

import io
import subprocess
from collections.abc import Sequence
from pathlib import Path

import anyio
import pytest
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent, Tool, ToolDefinition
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
from tests.pax.function_models import run_command_model, streamed


class _Tty(io.StringIO):
    """Output that reads as a terminal, as the terminal's console file does."""

    def isatty(self) -> bool:
        return True


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    messages: list[str] = []

    async def send(message: str) -> bool:
        messages.append(message)
        return True

    monkeypatch.setattr(notifications, 'notify', send)
    monkeypatch.delenv('SSH_CONNECTION', raising=False)
    monkeypatch.delenv('SSH_TTY', raising=False)
    monkeypatch.delenv('TMUX', raising=False)
    monkeypatch.setenv('TERM', 'xterm-256color')
    return messages


def host() -> PluginHost[None]:
    return PluginHost(name='notifications', console=Console(file=io.StringIO(), force_terminal=True), settings={})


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


async def test_redirected_console_is_quiet(sent: list[str]) -> None:
    output = io.StringIO()
    plugin = load_plugin(
        notifications.NotificationsPlugin,
        PluginHost(name='notifications', console=Console(file=output, force_terminal=False), settings={}),
    )
    assert plugin.capabilities == ()
    await plugin.dispatch(TurnEnd(text='secret prompt', outcome='completed'))
    assert sent == []
    assert output.getvalue() == ''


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
        streamed(run_command_model),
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


@pytest.mark.parametrize('ssh_var', ['SSH_CONNECTION', 'SSH_TTY'])
async def test_ssh_sends_osc9_notifications_on_tty(
    ssh_var: str, sent: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ssh_var, '1.2.3.4 5678 10.0.0.1 22')
    output = _Tty()
    plugin = load_plugin(
        notifications.NotificationsPlugin,
        PluginHost(name='notifications', console=Console(file=output), settings={}),
    )
    assert len(plugin.capabilities) == 1
    await plugin.dispatch(TurnEnd(text='secret prompt', outcome='completed'))
    await plugin.dispatch(TurnEnd(text='secret prompt', outcome='failed', error=ValueError('secret error')))
    await plugin.dispatch(TurnEnd(text='secret prompt', outcome='cancelled'))
    assert sent == []
    assert (
        output.getvalue()
        == '\x1b]9;Pax: Task finished.\x07\x1b]9;Pax: Task failed. Check the terminal for details.\x07'
    )
    assert 'secret' not in output.getvalue()


async def test_ssh_question_notifies_with_osc9_and_tmux_passthrough(
    sent: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('SSH_CONNECTION', 'remote')
    monkeypatch.setenv('TMUX', '/tmp/tmux-1000/default,123,0')
    output = _Tty()
    plugin = load_plugin(
        notifications.NotificationsPlugin,
        PluginHost(name='notifications', console=Console(file=output), settings={}),
    )

    async def answer(request: AskUserRequest) -> AskUserResponse:
        assert output.getvalue() == '\x1bPtmux;\x1b\x1b]9;Pax: Your input is needed.\x07\x1b\\'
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
    assert sent == []
    assert output.getvalue() == '\x1bPtmux;\x1b\x1b]9;Pax: Your input is needed.\x07\x1b\\'


@pytest.mark.parametrize(
    ('platform', 'returncode', 'expect_osc9'), [('linux', 0, False), ('linux', 1, True), ('win32', 0, True)]
)
async def test_local_falls_back_to_osc9_only_when_native_unavailable(
    platform: str, returncode: int, expect_osc9: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('SSH_CONNECTION', raising=False)
    monkeypatch.delenv('SSH_TTY', raising=False)
    monkeypatch.delenv('TMUX', raising=False)
    monkeypatch.setenv('TERM', 'xterm-256color')
    monkeypatch.setattr(notifications.sys, 'platform', platform)

    async def run(command: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(command, returncode)

    monkeypatch.setattr(notifications.anyio, 'run_process', run)
    output = _Tty()
    plugin = load_plugin(
        notifications.NotificationsPlugin,
        PluginHost(name='notifications', console=Console(file=output), settings={}),
    )
    await plugin.dispatch(TurnEnd(text='prompt', outcome='completed'))
    expected = '\x1b]9;Pax: Task finished.\x07' if expect_osc9 else ''
    assert output.getvalue() == expected


@pytest.mark.parametrize('where', ['redirected', 'forced', 'dumb', 'legacy_windows'])
async def test_osc9_suppressed_where_escapes_would_show_as_text(
    where: str, sent: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('SSH_CONNECTION', 'remote')
    if where == 'forced':
        monkeypatch.setenv('FORCE_COLOR', '1')
    if where == 'dumb':
        monkeypatch.setenv('TERM', 'dumb')
    output = io.StringIO() if where in ('redirected', 'forced') else _Tty()
    plugin = load_plugin(
        notifications.NotificationsPlugin,
        PluginHost(
            name='notifications', console=Console(file=output, legacy_windows=where == 'legacy_windows'), settings={}
        ),
    )
    assert plugin.capabilities == ()
    await plugin.dispatch(TurnEnd(text='prompt', outcome='completed'))
    assert output.getvalue() == ''
    assert sent == []
