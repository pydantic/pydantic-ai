"""Tests for the built-in `timers` Pax plugin and `SessionRuntime` wake-up integration."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import anyio
import pytest
from prompt_toolkit.history import InMemoryHistory
from rich.console import Console

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.capabilities import AbstractCapability, CompactionRequest, CompactionResult
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelSource
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.peers import PeerMessagePart
from pydantic_ai_harness.timers import TimerFiredPart
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins.timers import TimersPlugin, TimersSettings
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    ConversationDeleted,
    HostEvent,
    PluginHost,
    SessionEnd,
    SessionStart,
    TurnStart,
    load_plugin,
)
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.ui.prompt.prompt_queue import PromptInbox, PromptWakeup, QueuedPrompt
from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptBuffer
from pydantic_ai_pax.ui.prompt.terminal import Terminal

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
            else:
                assert isinstance(part, TextPart)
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
            self.waiters.remove(entry)

    async def advance(self, seconds: float) -> None:
        self.now += seconds
        for wake_at, event in list(self.waiters):
            if wake_at <= self.now:
                event.set()
        for _ in range(5):
            await anyio.lowlevel.checkpoint()


def _timers_plugin(shell: SessionRuntime[None, str]) -> TimersPlugin[None]:
    entry = next(entry for entry in shell.loader.entries() if entry.name == 'timers')
    assert entry.loaded is not None
    assert isinstance(entry.loaded.plugin, TimersPlugin)
    return entry.loaded.plugin


async def _wait_until_idle(shell: SessionRuntime[None, str]) -> None:
    idle = anyio.Event()

    def _check() -> None:
        if not shell.turning and not shell.handling:
            idle.set()

    unsubscribe = shell.process.live.subscribe(_check)
    try:
        _check()
        await idle.wait()
    finally:
        unsubscribe()


def test_timers_in_default_plugins() -> None:
    """Not a VCR test: inspects the static `DEFAULT_PLUGINS` tuple with no model request."""
    entry = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'timers')
    assert entry.factory == 'pydantic_ai_pax.builtin_plugins.timers'
    assert entry.enabled is True


def test_timers_settings_validation() -> None:
    """Not a VCR test: validates `TimersSettings` field defaults and bounds with no model request."""
    defaults = TimersSettings()
    assert defaults.max_timers == 10
    assert defaults.max_recurring_fires == 10
    assert defaults.min_delay_seconds == 1.0
    assert defaults.max_delay_seconds == 86_400.0
    with pytest.raises(ValueError, match='max_delay_seconds'):
        TimersSettings(min_delay_seconds=60.0, max_delay_seconds=30.0)


async def test_prompt_inbox_wake_and_take_wake() -> None:
    """Not a VCR test: pins `PromptInbox` wake flag and `PromptWakeup` queue mechanics with no model request."""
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

    # Before session start (registry not yet opened), the plugin exposes no timer tools.
    unopened_model = TestModel(call_tools=[])
    await Agent(unopened_model, deps_type=None, capabilities=plugin.get_capabilities()).run(
        'hello', conversation_id=host.conversation.conversation_id
    )
    assert unopened_model.last_model_request_parameters is not None
    assert unopened_model.last_model_request_parameters.function_tools == []

    start_event = SessionStart(agent=Agent('test'))
    await plugin.on_session_start(start_event)
    await plugin.on_session_start(start_event)
    assert plugin.timers.is_open

    # Foreground conversation gets timer tools; forked/other conversations do not.
    fg_model = TestModel(call_tools=[])
    await Agent(fg_model, deps_type=None, capabilities=plugin.get_capabilities()).run(
        'hello', conversation_id=host.conversation.conversation_id
    )
    assert fg_model.last_model_request_parameters is not None
    assert {t.name for t in fg_model.last_model_request_parameters.function_tools} == {
        'schedule_timer',
        'list_timers',
        'cancel_timer',
    }

    fork_model = TestModel(call_tools=[])
    await Agent(fork_model, deps_type=None, capabilities=plugin.get_capabilities()).run(
        'hello', conversation_id='fork-conv'
    )
    assert fork_model.last_model_request_parameters is not None
    assert fork_model.last_model_request_parameters.function_tools == []

    cmd = plugin.get_commands()[0]
    status_fn = plugin.get_status_segments()[0]
    assert status_fn() == ''
    assert cmd.handler([]) == 'No pending timers.'
    assert cmd.handler(['cancel', 'all']) == 'No pending timers to cancel.'
    with pytest.raises(ValueError, match='No pending timer'):
        cmd.handler(['cancel', 'missing'])
    with pytest.raises(ValueError, match='Usage:'):
        cmd.handler(['unknown'])

    raw_prompt = 'Check \x1b]52;c;aWQ=\x1b\\build\nforged'
    t1 = plugin.timers.schedule(prompt=raw_prompt, delay_seconds=60, conversation_id=host.conversation.conversation_id)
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
    assert '\x1b' not in listed
    assert len(listed.splitlines()) == 2
    assert '\\x1b]52;c;aWQ=\\x1b\\build\\x0aforged' in listed
    assert t1.id in listed and 'one-shot' in listed
    assert t2.id in listed and 'recurring every 1m, fired 0/3' in listed
    assert plugin.timers.list_timers(conversation_id=host.conversation.conversation_id)[0].prompt == raw_prompt

    assert cmd.handler(['cancel', t1.id]) == f'Cancelled timer {t1.id}.'
    assert status_fn() == '1 timer'
    assert cmd.handler(['cancel', 'all']) == 'Cancelled 1 timer.'
    assert status_fn() == ''

    plugin.timers.schedule(prompt='Wake active', delay_seconds=10, conversation_id=host.conversation.conversation_id)
    plugin.timers.schedule(prompt='Later', delay_seconds=60, conversation_id=host.conversation.conversation_id)
    plugin.timers.schedule(prompt='Deleted conv timer', delay_seconds=60, conversation_id='deleted-conv')
    await clock.advance(10)
    assert wakes == 1
    assert len(plugin.timers.list_timers(conversation_id=host.conversation.conversation_id)) == 1
    assert plugin.timers.waiting(conversation_id=host.conversation.conversation_id)
    await clock.advance(1)
    assert wakes == 1

    # Same-conversation title update keeps timers and does not re-wake.
    await plugin.on_conversation_changed(
        ConversationChanged(conversation_id=host.conversation.conversation_id, title='Same')
    )
    assert wakes == 1
    assert len(plugin.timers.list_timers(conversation_id=host.conversation.conversation_id)) == 1

    # Switching conversations cancels the left conversation's active timers and queued wake-ups.
    left_id = host.conversation.conversation_id
    await plugin.on_conversation_changed(ConversationChanged(conversation_id='other-conv', title='Other'))
    assert wakes == 1
    assert not plugin.timers.has_active(conversation_id=left_id)
    assert not plugin.timers.waiting(conversation_id=left_id)

    # Deleting a conversation cancels its timers too.
    assert plugin.timers.has_active(conversation_id='deleted-conv')
    await plugin.on_conversation_deleted(ConversationDeleted(conversation_id='deleted-conv'))
    assert not plugin.timers.has_active(conversation_id='deleted-conv')
    assert not plugin.timers.waiting(conversation_id='deleted-conv')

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
    shell.shown_in(None)
    await shell.loader.load_all()
    plugin = _timers_plugin(shell)
    assert shell.can_wake is True
    assert plugin.host.can_wake is True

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

    model = TestModel(call_tools=[])
    probe_agent = Agent(model, deps_type=None, capabilities=shell.run_plugins())
    await probe_agent.run('hello', conversation_id=shell.session.summary.id)
    assert model.last_model_request_parameters is not None
    assert model.last_model_request_parameters.function_tools == []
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
    plugin = _timers_plugin(shell)
    plugin.timers.clock = clock
    plugin.timers.sleep = clock.sleep

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('check later')
            await clock.timer_scheduled.wait()
            await first_turn_done.wait()
            await _wait_until_idle(shell)
            await clock.advance(30)
            await woken_done.wait()
            await _wait_until_idle(shell)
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
    assert received_wakeups[0].source == ModelSource('timers')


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
    plugin = _timers_plugin(shell)
    plugin.timers.clock = clock
    plugin.timers.sleep = clock.sleep

    # Fire a real timer while idle so the plugin calls host.wake(), then queue a user prompt
    # before the prompt loop reads either entry.
    plugin.timers.schedule(prompt='Background check', delay_seconds=10, conversation_id=shell.session.summary.id)
    await clock.advance(10)
    shell.send_input('user message')

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await first_turn_done.wait()
            await _wait_until_idle(shell)
            # Yield so the prompt loop processes the leftover PromptWakeup before /exit arrives.
            for _ in range(5):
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
    assert received_wakeups[0].source == ModelSource('timers')


async def test_timer_firing_before_the_run_starts_leaves_no_wake_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timer firing after a prompt's turn started, before its run took the wake-up, starts no empty turn after it.

    The prompt's run delivers the wake-up in its first request. A wake turn after it would send an empty
    request, which Anthropic rejects as assistant prefill.
    """
    clock = FakeClock()
    seen: list[list[ModelMessage]] = []
    first_turn_done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(list(messages))
        first_turn_done.set()
        return ModelResponse(parts=[TextPart(f'reply-{len(seen)}')])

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
    plugin = _timers_plugin(shell)
    plugin.timers.clock = clock
    plugin.timers.sleep = clock.sleep
    plugin.timers.schedule(prompt='Background check', delay_seconds=10, conversation_id=shell.session.summary.id)
    fire = shell.loader.fire

    async def fire_timer_at_turn_start(event: HostEvent) -> None:
        await fire(event)
        # The turn has started but its run has not, so the timer wakes the idle-looking session.
        if isinstance(event, TurnStart) and event.text == 'user message':
            await clock.advance(10)

    monkeypatch.setattr(shell.loader, 'fire', fire_timer_at_turn_start)
    shell.send_input('user message')

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await first_turn_done.wait()
            await _wait_until_idle(shell)
            # Yield so the prompt loop processes the leftover wake-up before /exit arrives.
            for _ in range(5):
                await anyio.lowlevel.checkpoint()
            await _wait_until_idle(shell)
            assert not plugin.timers.waiting(conversation_id=shell.session.summary.id)
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    assert len(seen) == 1
    requests = [msg for msg in shell.session.messages if isinstance(msg, ModelRequest)]
    assert all(request.parts for request in requests)
    received_wakeups = [part for request in requests for part in request.parts if isinstance(part, TimerFiredPart)]
    assert [part.content for part in received_wakeups] == ['Background check']


async def test_wake_while_waiting_for_the_first_response_starts_a_turn(tmp_path: Path) -> None:
    """A plugin's wake-up after the run started, while its first response is still pending, gets its own turn."""
    calls = 0
    woken_turn_done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            assert plugin.host.wake()
        else:
            woken_turn_done.set()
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
    plugin = _timers_plugin(shell)
    shell.send_input('user message')

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await woken_turn_done.wait()
            await _wait_until_idle(shell)
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    assert calls == 2


async def test_a_wake_turn_that_fails_does_not_wake_again(tmp_path: Path) -> None:
    """A wake-up turn failing with a `UserError` starts no other: the wake-up waits for the next prompt.

    The timer's wake-up goes back to pending when its run fails, which wakes the session again; once
    that run failed the same way, every turn after it did too, thousands of times a minute.

    Not a VCR test: `FunctionModel` scripts the failing compaction and turns, and the test pins which
    turns the shell starts without a provider request.
    """
    clock = FakeClock()
    attempts = 0
    fixed = False
    failed = anyio.Event()
    answered = anyio.Event()

    @dataclass
    class FailingCompaction(AbstractCapability[None]):
        """Fails to compact until `fixed`, as `NativeCompaction` did on a history the model could not be sent."""

        async def before_run(self, ctx: RunContext[None]) -> None:
            ctx.request_compaction(reason='threshold')

        async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
            nonlocal attempts
            attempts += 1
            if not fixed:
                failed.set()
                raise UserError('This history can never be sent.')
            return None

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered.set()
        return ModelResponse(parts=[TextPart('Checked.')])

    agent = Agent(_streaming_model(respond), deps_type=type(None), capabilities=[FailingCompaction()])
    output = StringIO()
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, width=200),
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'settings.db'),
        builtin_plugins=(PluginSettings(id='timers', factory='pydantic_ai_pax.builtin_plugins.timers'),),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    shell.shown_in(None)
    await shell.loader.load_all()
    plugin = _timers_plugin(shell)
    plugin.timers.clock = clock
    plugin.timers.sleep = clock.sleep
    conversation_id = shell.session.summary.id

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            plugin.timers.schedule(prompt='Morning check', delay_seconds=10, conversation_id=conversation_id)
            await clock.advance(10)
            await failed.wait()
            await _wait_until_idle(shell)
            # Enough for several more turns, had the failed one woken the session again.
            for _ in range(3000):
                await anyio.lowlevel.checkpoint()
            assert attempts == 1
            assert plugin.timers.waiting(conversation_id=conversation_id)
            assert 'Automatic wake-ups are paused' in output.getvalue()
            # The next prompt carries the wake-up that waited.
            nonlocal fixed
            fixed = True
            shell.send_input('carry on')
            await answered.wait()
            await _wait_until_idle(shell)
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    assert attempts == 2
    assert not plugin.timers.waiting(conversation_id=conversation_id)
    # The run that failed took the wake-up into its request, which the session kept, so the run of the
    # prompt that followed is sent it from there and not a second time.
    messages = shell.session.messages
    prompted = next(
        index
        for index, message in enumerate(messages)
        if isinstance(message, ModelRequest)
        and any(isinstance(part, UserPromptPart) and part.content == 'carry on' for part in message.parts)
    )
    wakeups = [
        (index, part.content)
        for index, message in enumerate(messages)
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, TimerFiredPart)
    ]
    assert [content for _, content in wakeups] == ['Morning check']
    assert wakeups[0][0] < prompted


async def _failing_shell(tmp_path: Path, agent: Agent[None, str], output: StringIO) -> SessionRuntime[None, str]:
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, width=200),
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'settings.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    shell.shown_in(None)
    await shell.loader.load_all()
    return shell


async def test_wake_ups_are_held_after_repeated_failures_until_a_turn_completes(tmp_path: Path) -> None:
    """An error that may not repeat holds wake-ups only from the third failure in a row; a completed turn frees them.

    Not a VCR test: `FunctionModel` answers, and what is pinned is which turns the shell starts.
    """
    failing = True
    requests = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal requests
        requests += 1
        if failing:
            raise RuntimeError('overloaded')
        return ModelResponse(parts=[TextPart('Done.')])

    output = StringIO()
    shell = await _failing_shell(tmp_path, Agent(_streaming_model(respond), deps_type=type(None)), output)

    def paused() -> int:
        return output.getvalue().count('Automatic wake-ups are paused')

    async def prompt(text: str) -> None:
        before = requests
        shell.send_input(text)
        while requests == before:
            await anyio.lowlevel.checkpoint()
        await _wait_until_idle(shell)

    async def drive() -> None:
        nonlocal failing
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await prompt('one')
            await prompt('two')
            assert paused() == 0
            await prompt('three')
            assert paused() == 1
            # A plugin's wake-up now starts no turn.
            assert shell.wake()
            for _ in range(3000):
                await anyio.lowlevel.checkpoint()
            assert requests == 3
            # A prompt that fails while wake-ups are held says nothing new.
            await prompt('again')
            assert paused() == 1
            failing = False
            await prompt('fixed')
            # The completed turn reset the count: two failures no longer hold wake-ups, the third does again.
            failing = True
            await prompt('four')
            await prompt('five')
            assert paused() == 1
            await prompt('six')
            assert paused() == 2
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)


async def test_a_peer_message_starts_a_turn_while_wake_ups_are_held(tmp_path: Path) -> None:
    """A peer message is new input: its sender is told its turn started, and it does, though failures hold wake-ups.

    Not a VCR test: `FunctionModel` answers, and what is pinned is which turns the shell starts.
    """
    failing = True
    seen: list[list[ModelMessage]] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        if failing:
            raise UserError('This history can never be sent.')
        return ModelResponse(parts=[TextPart('Read.')])

    output = StringIO()
    agent = Agent(_streaming_model(respond), deps_type=type(None), instructions='Be brief.')
    shell = await _failing_shell(tmp_path, agent, output)

    async def send(text: str) -> None:
        before = len(seen)
        assert shell.send_message(text, sender='bob') == 'started'
        while len(seen) == before:
            await anyio.lowlevel.checkpoint()
        await _wait_until_idle(shell)

    async def drive() -> None:
        nonlocal failing
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await send('first')
            assert 'Automatic wake-ups are paused' in output.getvalue()
            failing = False
            await send('second')
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    assert len(seen) == 2
    assert ('bob', 'second') in [
        (part.sender, part.content)
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, PeerMessagePart)
    ]


async def started_timers(wakes: list[bool]) -> TimersPlugin[None]:
    def wake() -> bool:
        wakes.append(True)
        return True

    host = PluginHost[None](name='timers', console=Console(file=StringIO()), settings={}, wake=wake)
    plugin = load_plugin(TimersPlugin, host).plugin
    assert isinstance(plugin, TimersPlugin)
    await plugin.on_session_start(SessionStart(agent=Agent('test')))
    return plugin


async def test_a_timer_wakes_only_its_own_conversation() -> None:
    wakes: list[bool] = []
    plugin = await started_timers(wakes)
    clock = FakeClock()
    plugin.timers.clock = clock
    plugin.timers.sleep = clock.sleep
    mine = plugin.host.conversation.conversation_id
    plugin.timers.schedule(prompt='elsewhere', delay_seconds=10, conversation_id='another-conversation')
    await clock.advance(10)
    # The foreign timer has fired and queued; deleting the conversation guard in `_on_wakeup`
    # would wake here, which the wake count (not `_active`, already popped) catches.
    assert plugin.timers.waiting(conversation_id='another-conversation')
    assert wakes == []
    plugin.timers.schedule(prompt='here', delay_seconds=10, conversation_id=mine)
    await clock.advance(10)
    assert plugin.timers.waiting(conversation_id=mine)
    assert wakes == [True]
    await plugin.on_session_end(SessionEnd(reason='exit'))


async def test_a_cancelled_session_end_still_closes_the_timers() -> None:
    wakes: list[bool] = []
    plugin = await started_timers(wakes)
    clock = FakeClock()
    plugin.timers.clock = clock
    plugin.timers.sleep = clock.sleep
    conversation_id = plugin.host.conversation.conversation_id
    plugin.timers.schedule(prompt='pending', delay_seconds=3600, conversation_id=conversation_id)
    await clock.timer_scheduled.wait()

    # A raw asyncio task: `cancel()` delivers once, so the drain wait in the except block can
    # finish (an anyio cancel scope would keep cancelling it and the raise would never run).
    task = asyncio.ensure_future(plugin.on_session_end(SessionEnd(reason='exit')))
    await anyio.lowlevel.checkpoint()
    await anyio.lowlevel.checkpoint()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not plugin.timers.is_open
    assert not plugin.timers.has_active(conversation_id=conversation_id)


async def test_a_runner_cancelled_elsewhere_ends_the_session_cleanly() -> None:
    wakes: list[bool] = []
    plugin = await started_timers(wakes)
    clock = FakeClock()
    plugin.timers.clock = clock
    plugin.timers.sleep = clock.sleep
    conversation_id = plugin.host.conversation.conversation_id
    plugin.timers.schedule(prompt='pending', delay_seconds=3600, conversation_id=conversation_id)
    await clock.timer_scheduled.wait()

    # e.g. loop teardown cancelling outstanding tasks: `asyncio.wait` returns normally for a
    # cancelled child, so the hook must not turn that into a CancelledError for its caller.
    runner = next(task for task in asyncio.all_tasks() if task.get_name() == 'pax-timers')
    runner.cancel()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await plugin.on_session_end(SessionEnd(reason='exit'))
    assert not plugin.timers.is_open
    assert not plugin.timers.has_active(conversation_id=conversation_id)


async def test_a_headless_session_starts_no_timer_task() -> None:
    loaded = load_plugin(TimersPlugin, PluginHost[None](name='timers', console=Console(file=StringIO()), settings={}))
    await loaded.dispatch(SessionStart(agent=Agent(TestModel())))
    assert not any(task.get_name() == 'pax-timers' for task in asyncio.all_tasks())
    await loaded.dispatch(SessionEnd(reason='exit'))


async def test_a_registry_that_fails_to_open_fails_session_start(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = load_plugin(
        TimersPlugin, PluginHost[None](name='timers', console=Console(file=StringIO()), settings={}, wake=lambda: True)
    ).plugin
    assert isinstance(plugin, TimersPlugin)

    @asynccontextmanager
    async def broken() -> AsyncGenerator[None]:
        raise RuntimeError('cannot open')
        yield

    monkeypatch.setattr(plugin.timers, 'opened', broken)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT), pytest.raises(RuntimeError, match='cannot open'):
        await plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
    await plugin.on_session_end(SessionEnd(reason='exit'))


async def test_timer_and_peer_wakes_are_held_after_user_interrupt_until_next_prompt(tmp_path: Path) -> None:
    """After Esc/interrupt, timers and peer messages do not restart the agent until the user sends input.

    Not a VCR test: `FunctionModel` streams locally and `FakeClock` drives timer scheduling with no provider request.
    """
    clock = FakeClock()
    streaming = anyio.Event()
    resumed = anyio.Event()
    after_resume = anyio.Event()
    calls = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            yield 'working '
            streaming.set()
            await anyio.sleep_forever()
        if calls == 2:
            yield 'resumed'
            resumed.set()
            return
        yield 'later-timer'
        after_resume.set()

    output = StringIO()
    shell = create_shell(
        Agent(FunctionModel(stream_function=stream), deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, width=200),
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'settings.db'),
        builtin_plugins=(PluginSettings(id='timers', factory='pydantic_ai_pax.builtin_plugins.timers'),),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    shell.shown_in(None)
    await shell.loader.load_all()
    plugin = _timers_plugin(shell)
    plugin.timers.clock = clock
    plugin.timers.sleep = clock.sleep
    conversation_id = shell.session.summary.id

    def fired() -> list[str]:
        return [
            part.content
            for message in shell.session.messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, TimerFiredPart)
        ]

    def peers() -> list[tuple[str, str]]:
        return [
            (part.sender, part.message.text)
            for message in shell.session.messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, PeerMessagePart)
        ]

    async def drive() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            shell.send_input('start')
            await streaming.wait()
            plugin.timers.schedule(prompt='Check status', delay_seconds=10, conversation_id=conversation_id)
            assert shell.interrupts.cancel(exit_on_repeat=False)
            await _wait_until_idle(shell)
            # Timer firing after Esc must NOT restart the agent.
            await clock.advance(10)
            # Peer message after Esc is queued rather than starting an unsolicited turn.
            assert shell.send_message('peer ping', sender='alice') == 'queued'
            for _ in range(200):
                await anyio.lowlevel.checkpoint()
            shell.wake()
            for _ in range(200):
                await anyio.lowlevel.checkpoint()
            assert calls == 1
            # Without an editor only a prompt resumes, and later wakes don't repeat the line.
            assert output.getvalue().count('Send a prompt to continue.') == 2
            assert 'Enter continues' not in output.getvalue()
            assert plugin.timers.waiting(conversation_id=conversation_id)
            # Next user prompt delivers held items and lifts the interrupt hold.
            shell.send_input('carry on')
            await resumed.wait()
            await _wait_until_idle(shell)
            assert fired() == ['Check status']
            assert peers() == [('alice', 'peer ping')]
            # After user resumed, a new timer wakes normally again.
            plugin.timers.schedule(prompt='Later check', delay_seconds=5, conversation_id=conversation_id)
            await clock.advance(5)
            await after_resume.wait()
            await _wait_until_idle(shell)
            shell.send_input('/exit')

    reason = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive)
        reason = await shell.loop()

    assert reason == 'exit'
    await shell.close(reason)
    assert calls == 3
    assert fired() == ['Check status', 'Later check']
    assert peers() == [('alice', 'peer ping')]
