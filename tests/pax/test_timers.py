"""Tests for the built-in `timers` Pax plugin and `SessionRuntime` wake-up integration."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from io import StringIO
from pathlib import Path

import anyio
import pytest
from rich.console import Console

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai_harness.timers import TimerFiredPart
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins.timers import TimersPlugin, TimersSettings
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    PluginHost,
    SessionEnd,
    SessionStart,
    load_plugin,
)
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.prompt.prompt_queue import PromptInbox, PromptWakeup, QueuedPrompt

from .._timeouts import READINESS_WAIT_TIMEOUT


def _streaming_model(
    respond: Callable[[list[ModelMessage], AgentInfo], Awaitable[ModelResponse]],
) -> FunctionModel:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        response = await respond(messages, info)
        for index, part in enumerate(response.parts):
            if isinstance(part, ToolCallPart):
                yield {
                    index: DeltaToolCall(
                        name=part.tool_name,
                        json_args=part.args_as_json_str(),
                        tool_call_id=part.tool_call_id,
                    )
                }
            elif isinstance(part, TextPart):
                yield part.content

    return FunctionModel(respond, stream_function=stream)


class FakeClock:
    """Deterministic monotonic clock and async sleep for timer tests without real waits."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start
        self.waiters: list[tuple[float, anyio.Event]] = []
        self.timer_scheduled = anyio.Event()

    def __call__(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        if delay <= 0:
            await anyio.lowlevel.checkpoint()
            return
        wake_at = self.now + delay
        event = anyio.Event()
        entry = (wake_at, event)
        self.waiters.append(entry)
        self.timer_scheduled.set()
        try:
            await event.wait()
        finally:
            if entry in self.waiters:
                self.waiters.remove(entry)

    async def advance(self, seconds: float) -> None:
        self.now += seconds
        for wake_at, event in list(self.waiters):
            if wake_at <= self.now:
                event.set()
        for _ in range(5):
            await anyio.lowlevel.checkpoint()


def test_timers_in_default_plugins() -> None:
    entry = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'timers')
    assert entry.factory == 'pydantic_ai_pax.builtin_plugins.timers'
    assert entry.enabled is True


def test_timers_settings_validation() -> None:
    defaults = TimersSettings()
    assert defaults.max_timers == 10
    assert defaults.max_recurring_fires == 10
    assert defaults.min_delay_seconds == 1.0
    assert defaults.max_delay_seconds == 86_400.0
    with pytest.raises(ValueError, match='max_delay_seconds'):
        TimersSettings(min_delay_seconds=60.0, max_delay_seconds=30.0)


async def test_prompt_inbox_wake_and_take_wake() -> None:
    inbox = PromptInbox()
    inbox.wake()
    assert inbox.take_wake() is True
    assert inbox.take_wake() is False

    inbox.wake()
    with pytest.raises(PromptWakeup):
        await inbox.get()

    inbox.put(QueuedPrompt('hello'))
    assert await inbox.get() == 'hello'


async def test_timers_plugin_lifecycle_commands_and_status() -> None:
    wakes = 0

    def wake() -> bool:
        nonlocal wakes
        wakes += 1
        return True

    host = PluginHost[None](name='timers', console=Console(file=StringIO()), settings={}, wake=wake)
    assert host.can_wake is True
    loaded = load_plugin(TimersPlugin, host)
    plugin = loaded.plugin
    assert isinstance(plugin, TimersPlugin)
    assert len(plugin.get_capabilities()) == 1

    clock = FakeClock()
    plugin.timers.clock = clock
    plugin.timers.sleep = clock.sleep

    start_event = SessionStart(agent=Agent('test'), settings=Settings())
    await plugin.on_session_start(start_event)
    await plugin.on_session_start(start_event)
    assert plugin.timers.is_open

    cmd = plugin.get_commands()[0]
    status_fn = plugin.get_status_segments()[0]
    assert status_fn() == ''
    assert cmd.handler([]) == 'No pending timers.'
    assert cmd.handler(['cancel', 'all']) == 'No pending timers to cancel.'
    with pytest.raises(ValueError, match='No pending timer'):
        cmd.handler(['cancel', 'missing'])
    with pytest.raises(ValueError, match='Usage:'):
        cmd.handler(['unknown'])

    t1 = plugin.timers.schedule(
        prompt='Check build', delay_seconds=60, conversation_id=host.conversation.conversation_id
    )
    assert status_fn() == '1 timer'
    t2 = plugin.timers.schedule(
        prompt='Poll deploy',
        delay_seconds=120,
        interval_seconds=60,
        max_fires=3,
        conversation_id=host.conversation.conversation_id,
    )
    assert status_fn() == '2 timers'
    listed = cmd.handler([])
    assert isinstance(listed, str)
    assert t1.id in listed and 'one-shot' in listed and 'Check build' in listed
    assert t2.id in listed and 'recurring every 1m, fired 0/3' in listed

    assert cmd.handler(['cancel', t1.id]) == f'Cancelled timer {t1.id}.'
    assert status_fn() == '1 timer'
    assert cmd.handler(['cancel', 'all']) == 'Cancelled 1 timer.'
    assert status_fn() == ''

    plugin.timers.schedule(prompt='Wake active', delay_seconds=10, conversation_id=host.conversation.conversation_id)
    plugin.timers.schedule(prompt='Wake other', delay_seconds=10, conversation_id='other-conv')
    await clock.advance(10)
    assert wakes == 1

    await plugin.on_conversation_changed(ConversationChanged(conversation_id='other-conv', title='Other'))
    assert wakes == 2

    await plugin.on_session_end(SessionEnd(reason='exit'))
    assert not plugin.timers.is_open


async def test_timers_plugin_disabled_in_headless_mode() -> None:
    host = PluginHost[None](name='timers', console=Console(file=StringIO()), settings={})
    assert host.can_wake is False
    assert host.wake() is False

    loaded = load_plugin(TimersPlugin, host)
    plugin = loaded.plugin
    assert isinstance(plugin, TimersPlugin)
    assert plugin.get_capabilities() == ()
    await plugin.on_session_end(SessionEnd(reason='exit'))


async def test_timers_plugin_disabled_in_line_mode(tmp_path: Path) -> None:
    """Line-mode sessions (non-TTY prompt without LivePrompt editor) cannot wake and expose no timer tools."""
    from prompt_toolkit.history import InMemoryHistory

    from pydantic_ai.models.test import TestModel
    from pydantic_ai.tools import RunContext
    from pydantic_ai.usage import RunUsage
    from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptBuffer
    from pydantic_ai_pax.ui.prompt.terminal import Terminal

    store = SettingsStore(tmp_path / 'settings.db')
    timers_decl = PluginSettings(id='timers', factory='pydantic_ai_pax.builtin_plugins.timers')
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(timers_decl,),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    await shell.loader.load_all()
    loaded = shell.loader._loaded['timers']  # pyright: ignore[reportPrivateUsage]
    plugin = loaded.plugin
    assert isinstance(plugin, TimersPlugin)
    assert shell.can_wake is True
    assert plugin.host.can_wake is True

    # Attach a non-TTY Terminal (terminal.lines is True, no LivePrompt editor).
    terminal: Terminal[None, str] = Terminal(
        console=Console(file=StringIO()),
        transcript=TranscriptBuffer(),
        history=InMemoryHistory(),
    )
    assert terminal.lines is True
    shell.shown_in(terminal)
    assert shell.can_wake is False
    assert shell.wake() is False
    assert plugin.host.can_wake is False
    assert plugin.get_capabilities() == ()
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    assert plugin._for_run(ctx) is None  # pyright: ignore[reportPrivateUsage]
    await shell.close('exit')


async def test_session_runtime_wakes_idle_session_for_scheduled_timer(tmp_path: Path) -> None:
    clock = FakeClock()
    turn_step = 0
    first_turn_done = anyio.Event()
    woken_done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(
                parts=[ToolCallPart('schedule_timer', {'prompt': 'Check status', 'delay_seconds': 30})]
            )
        if turn_step == 2:
            first_turn_done.set()
            return ModelResponse(parts=[TextPart('Will check in 30s.')])
        woken_done.set()
        return ModelResponse(parts=[TextPart('Status checked!')])

    agent = Agent(_streaming_model(respond))
    store = SettingsStore(tmp_path / 'settings.db')
    timers_decl = PluginSettings(id='timers', factory='pydantic_ai_pax.builtin_plugins.timers')
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(timers_decl,),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    shell.shown_in(None)
    await shell.loader.load_all()
    loaded = shell.loader._loaded['timers']  # pyright: ignore[reportPrivateUsage]
    plugin = loaded.plugin
    assert isinstance(plugin, TimersPlugin)
    plugin.timers.clock = clock
    plugin.timers.sleep = clock.sleep

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('check later')
            await clock.timer_scheduled.wait()
            await first_turn_done.wait()
            while shell.turning or shell.handling:
                await anyio.lowlevel.checkpoint()
            await clock.advance(30)
            await woken_done.wait()
            while shell.turning or shell.handling:
                await anyio.lowlevel.checkpoint()
            assert not plugin.timers.waiting(conversation_id=shell.session.summary.id)
            assert not plugin.timers.has_active(conversation_id=shell.session.summary.id)
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    received_wakeups = [
        part
        for msg in shell.session.messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, TimerFiredPart)
    ]
    assert len(received_wakeups) == 1
    assert received_wakeups[0].content == 'Check status'
    assert received_wakeups[0].fire_count == 1
    assert received_wakeups[0].schedule == 'one_shot'


async def test_user_prompt_clears_stale_wake_request(tmp_path: Path) -> None:
    clock = FakeClock()
    calls = 0
    first_turn_done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        first_turn_done.set()
        return ModelResponse(parts=[TextPart(f'reply-{calls}')])

    agent = Agent(_streaming_model(respond))
    store = SettingsStore(tmp_path / 'settings.db')
    timers_decl = PluginSettings(id='timers', factory='pydantic_ai_pax.builtin_plugins.timers')
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(timers_decl,),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    shell.shown_in(None)
    await shell.loader.load_all()
    loaded = shell.loader._loaded['timers']  # pyright: ignore[reportPrivateUsage]
    plugin = loaded.plugin
    assert isinstance(plugin, TimersPlugin)
    plugin.timers.clock = clock
    plugin.timers.sleep = clock.sleep

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            # Let a real timer fire while idle so plugin calls host.wake(), then queue a user prompt
            # before the loop consumes the wake.
            plugin.timers.schedule(
                prompt='Background check', delay_seconds=10, conversation_id=shell.session.summary.id
            )
            await clock.advance(10)
            shell.send_input('user message')
            await first_turn_done.wait()
            while shell.turning or shell.handling:
                await anyio.lowlevel.checkpoint()
            # Give the loop a chance to dequeue any lingering PromptWakeup before exiting.
            for _ in range(10):
                await anyio.lowlevel.checkpoint()
            assert not plugin.timers.waiting(conversation_id=shell.session.summary.id)
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    assert calls == 1
    received_wakeups = [
        part
        for msg in shell.session.messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, TimerFiredPart)
    ]
    assert len(received_wakeups) == 1
    assert received_wakeups[0].content == 'Background check'
