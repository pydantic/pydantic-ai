"""Tests for the built-in `scheduler` Pax plugin and `SessionRuntime` wake-up integration."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from io import StringIO
from pathlib import Path
from typing import Any

import anyio
import pytest
from rich.console import Console

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai_harness.scheduler import ScheduleFiredPart
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins.scheduler import SchedulerPlugin, SchedulerSettings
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


def test_scheduler_in_default_plugins() -> None:
    entry = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'scheduler')
    assert entry.factory == 'pydantic_ai_pax.builtin_plugins.scheduler'
    assert entry.enabled is True


def test_scheduler_settings_validation() -> None:
    defaults = SchedulerSettings()
    assert defaults.max_timers == 10
    assert defaults.min_delay_seconds == 1.0
    assert defaults.max_delay_seconds == 86_400.0
    with pytest.raises(ValueError, match='max_delay_seconds'):
        SchedulerSettings(min_delay_seconds=60.0, max_delay_seconds=30.0)


@pytest.mark.anyio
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


@pytest.mark.anyio
async def test_scheduler_plugin_lifecycle_commands_and_status() -> None:
    wakes = 0

    def wake() -> bool:
        nonlocal wakes
        wakes += 1
        return True

    host = PluginHost[None](name='scheduler', console=Console(file=StringIO()), settings={}, wake=wake)
    assert host.can_wake is True
    loaded = load_plugin(SchedulerPlugin, host)
    plugin = loaded.plugin
    assert isinstance(plugin, SchedulerPlugin)

    clock = FakeClock()
    plugin.timers.clock = clock
    plugin.timers.sleep = clock.sleep

    start_event = SessionStart(agent=Agent('test'), settings=Settings())
    await plugin.on_session_start(start_event)
    # Second call is a no-op.
    await plugin.on_session_start(start_event)

    status = loaded.status_segments[0]
    [cmd] = loaded.commands
    assert cmd.name == 'timers'
    assert status() == ''
    assert cmd.handler([]) == 'No pending timers.'
    assert cmd.handler(['cancel', 'all']) == 'No pending timers to cancel.'

    cid = host.conversation.conversation_id
    t1 = plugin.timers.schedule(prompt='Check CI', delay_seconds=60, conversation_id=cid)
    assert status() == '1 timer'
    t2 = plugin.timers.schedule(
        prompt='Poll build', delay_seconds=120, interval_seconds=60, max_fires=3, conversation_id=cid
    )
    t3 = plugin.timers.schedule(prompt='Open poll', delay_seconds=180, interval_seconds=60, conversation_id=cid)
    assert status() == '3 timers'

    listing = cmd.handler([])
    assert isinstance(listing, str)
    assert t1.id in listing and 'one-shot' in listing
    assert t2.id in listing and 'fired 0/3' in listing
    assert t3.id in listing and 'fired 0' in listing

    assert cmd.handler(['cancel', t1.id]) == f'Cancelled timer {t1.id}.'
    assert status() == '2 timers'
    with pytest.raises(ValueError, match='No pending timer'):
        cmd.handler(['cancel', 'missing'])
    with pytest.raises(ValueError, match='Usage:'):
        cmd.handler(['bogus'])

    assert cmd.handler(['cancel', 'all']) == 'Cancelled 2 timers.'
    assert status() == ''

    # Timer firing in active conversation wakes the host; another conversation does not.
    plugin.timers.schedule(prompt='Wake active', delay_seconds=10, conversation_id=cid)
    plugin.timers.schedule(prompt='Wake other', delay_seconds=10, conversation_id='other-conv')
    await clock.advance(10)
    assert wakes == 1

    # Switching to the other conversation triggers wake because it has a pending wake-up.
    await plugin.on_conversation_changed(ConversationChanged(conversation_id='other-conv', title='Other'))
    assert wakes == 2

    await plugin.on_session_end(SessionEnd(reason='exit'))
    assert not plugin.timers.is_open


@pytest.mark.anyio
async def test_scheduler_plugin_headless_keeps_run_alive() -> None:
    host = PluginHost[None](name='scheduler', console=Console(file=StringIO()), settings={})
    assert host.can_wake is False
    assert host.wake() is False

    loaded = load_plugin(SchedulerPlugin, host)
    plugin = loaded.plugin
    assert isinstance(plugin, SchedulerPlugin)
    cap = plugin._for_run(None)  # type: ignore[arg-type]
    assert cap.keep_run_alive is True


@pytest.mark.anyio
async def test_session_runtime_wakes_idle_session_for_scheduled_timer(tmp_path: Path) -> None:
    clock = FakeClock()
    turn_step = 0
    woken_done = anyio.Event()

    async def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(
                parts=[ToolCallPart('schedule_timer', {'prompt': 'Check status', 'delay_seconds': 30})]
            )
        if turn_step == 2:
            return ModelResponse(parts=[TextPart('Will check in 30s.')])
        woken_done.set()
        return ModelResponse(parts=[TextPart('Status checked!')])

    agent = Agent(_streaming_model(respond))
    store = SettingsStore(tmp_path / 'settings.db')
    scheduler_decl = PluginSettings(id='scheduler', factory='pydantic_ai_pax.builtin_plugins.scheduler')
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(scheduler_decl,),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    shell.shown_in(None)
    await shell.loader.load_all()
    loaded = shell.loader._loaded['scheduler']  # pyright: ignore[reportPrivateUsage]
    plugin = loaded.plugin
    assert isinstance(plugin, SchedulerPlugin)
    plugin.timers.clock = clock
    plugin.timers.sleep = clock.sleep

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('check later')
            while not clock.waiters:
                await anyio.lowlevel.checkpoint()
            while shell.turning or shell.handling:
                await anyio.lowlevel.checkpoint()
            await clock.advance(30)
            await woken_done.wait()
            while shell.turning or shell.handling:
                await anyio.lowlevel.checkpoint()
            # Verify the wake-up was acknowledged and no timer or pending wake-up remains.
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
        if isinstance(part, ScheduleFiredPart)
    ]
    assert len(received_wakeups) == 1
    assert received_wakeups[0].content == 'Check status'


@pytest.mark.anyio
async def test_user_prompt_clears_stale_wake_request(tmp_path: Path) -> None:
    calls = 0

    async def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[TextPart(f'reply-{calls}')])

    agent = Agent(_streaming_model(respond))
    store = SettingsStore(tmp_path / 'settings.db')
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    shell.shown_in(None)
    await shell.loader.load_all()

    # Queue both a wake and a user prompt: the user prompt runs first and clears the stale wake flag,
    # so the subsequent PromptWakeup does not start an unsolicited second turn.
    assert shell.wake() is True
    shell.send_input('user message')
    shell.send_input('/exit')
    reason = await shell.loop()
    await shell.close(reason)
    assert reason == 'exit'
    assert calls == 1
