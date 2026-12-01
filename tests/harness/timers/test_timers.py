"""Tests for the `Timers` capability and `TimerRegistry` owner."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import anyio
import pytest

from pydantic_ai import (
    Agent,
    DeferredToolRequests,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.durable_exec import BaseDurabilityCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai_harness import Timers
from pydantic_ai_harness.timers import TimerFiredPart, TimerRegistry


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

    def __init__(self, start: float = 1000.0) -> None:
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


def _timer_wakeups(messages: list[Any]) -> list[TimerFiredPart]:
    return [
        part
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, TimerFiredPart)
    ]


def _rendered_wakeup_texts(messages: list[Any]) -> list[str]:
    texts: list[str] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, UserPromptPart):
                    items = [part.content] if isinstance(part.content, str) else list(part.content)
                    joined = '\n'.join(
                        item if isinstance(item, str) else item.content
                        for item in items
                        if isinstance(item, (str, TextContent))
                    )
                    if '</scheduled_wakeup>' in joined:
                        texts.append(joined)
    return texts


@pytest.mark.anyio
async def test_standalone_one_shot_timer_wakes_run() -> None:
    clock = FakeClock()
    step = 0
    step2_done = anyio.Event()

    async def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[ToolCallPart('schedule_timer', {'prompt': 'Check CI status', 'delay_seconds': 300})]
            )
        if step == 2:
            step2_done.set()
            return ModelResponse(parts=[TextPart('Waiting for CI.')])
        rendered = _rendered_wakeup_texts(messages)
        assert len(rendered) == 1
        assert 'Check CI status' in rendered[0]
        assert 'schedule="one_shot"' in rendered[0]
        return ModelResponse(parts=[TextPart('CI is green!')])

    agent = Agent(_streaming_model(respond), capabilities=[Timers(clock=clock, sleep=clock.sleep)])

    async def drive_clock() -> None:
        await step2_done.wait()
        for _ in range(30):
            await anyio.lowlevel.checkpoint()
        await clock.advance(300)

    result = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive_clock)
        result = await agent.run('Watch CI')

    assert result is not None
    assert result.output == 'CI is green!'
    assert step == 3
    wakeups = _timer_wakeups(result.all_messages())
    assert len(wakeups) == 1
    assert wakeups[0].content == 'Check CI status'
    assert wakeups[0].fire_count == 1
    assert wakeups[0].schedule == 'one_shot'


@pytest.mark.anyio
async def test_standalone_recurring_timer_with_max_fires() -> None:
    clock = FakeClock()
    step = 0

    async def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'schedule_timer',
                        {'prompt': 'Poll deploy', 'interval_seconds': 60, 'max_fires': 2},
                    )
                ]
            )
        if step == 2:
            return ModelResponse(parts=[TextPart('Polling started.')])
        if step == 3:
            return ModelResponse(parts=[TextPart('Still deploying.')])
        return ModelResponse(parts=[TextPart('Deploy complete.')])

    agent = Agent(_streaming_model(respond), capabilities=[Timers(clock=clock, sleep=clock.sleep)])

    async def drive_clock() -> None:
        while not clock.waiters:
            await anyio.lowlevel.checkpoint()
        await clock.advance(60)
        while step < 3 or not clock.waiters:
            await anyio.lowlevel.checkpoint()
        await clock.advance(60)

    result = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive_clock)
        result = await agent.run('Watch deploy')

    assert result is not None
    assert result.output == 'Deploy complete.'
    wakeups = _timer_wakeups(result.all_messages())
    assert [(w.fire_count, w.schedule) for w in wakeups] == [(1, 'recurring'), (2, 'one_shot')]


@pytest.mark.anyio
async def test_recurring_timer_cancelled_by_model_ends_run() -> None:
    clock = FakeClock()
    step = 0
    scheduled_id = ''

    async def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal step, scheduled_id
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[ToolCallPart('schedule_timer', {'prompt': 'Check build', 'interval_seconds': 30})]
            )
        if step == 2:
            return ModelResponse(parts=[ToolCallPart('list_timers', {})])
        if step == 3:
            return ModelResponse(parts=[TextPart('Waiting on build.')])
        if step == 4:
            rendered = _rendered_wakeup_texts(messages)
            assert len(rendered) == 1
            marker = 'timer_id="'
            start = rendered[0].index(marker) + len(marker)
            scheduled_id = rendered[0][start : rendered[0].index('"', start)]
            return ModelResponse(parts=[ToolCallPart('cancel_timer', {'timer_id': scheduled_id})])
        return ModelResponse(parts=[TextPart('Build finished and timer cancelled.')])

    agent = Agent(
        _streaming_model(respond),
        capabilities=[Timers(max_recurring_fires=None, clock=clock, sleep=clock.sleep)],
    )

    async def drive_clock() -> None:
        while not clock.waiters:
            await anyio.lowlevel.checkpoint()
        await clock.advance(30)

    result = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive_clock)
        result = await agent.run('Watch build')

    assert result is not None
    assert result.output == 'Build finished and timer cancelled.'
    assert scheduled_id != ''


@pytest.mark.anyio
async def test_tool_validation_and_formatting() -> None:
    clock = FakeClock()
    step = 0
    tool_outputs: list[str] = []

    calls: list[tuple[str, dict[str, Any]]] = [
        ('list_timers', {}),
        ('schedule_timer', {'prompt': '   ', 'delay_seconds': 10}),
        ('schedule_timer', {'prompt': 'missing delay'}),
        ('schedule_timer', {'prompt': 'too short', 'delay_seconds': 0.5}),
        ('schedule_timer', {'prompt': 'too long', 'delay_seconds': 100_000}),
        ('schedule_timer', {'prompt': 'bad fires', 'interval_seconds': 10, 'max_fires': 0}),
        ('schedule_timer', {'prompt': 'too many fires', 'interval_seconds': 10, 'max_fires': 11}),
        ('schedule_timer', {'prompt': 'one-shot fires', 'delay_seconds': 10, 'max_fires': 2}),
        ('schedule_timer', {'prompt': 'one-shot hour', 'delay_seconds': 3665}),
        ('schedule_timer', {'prompt': 'exact hour', 'delay_seconds': 3600}),
        (
            'schedule_timer',
            {'prompt': 'recurring capped', 'delay_seconds': 120, 'interval_seconds': 60, 'max_fires': 3},
        ),
        ('schedule_timer', {'prompt': 'over limit', 'delay_seconds': 10}),
        ('list_timers', {}),
        ('cancel_timer', {'timer_id': 'nonexistent'}),
    ]

    async def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal step
        if messages:
            last = messages[-1]
            if isinstance(last, ModelRequest):
                for part in last.parts:
                    if isinstance(part, ToolReturnPart):
                        tool_outputs.append(str(part.content))
        if step < len(calls):
            name, args = calls[step]
            step += 1
            return ModelResponse(parts=[ToolCallPart(name, args)])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        _streaming_model(respond),
        capabilities=[Timers(max_timers=3, keep_run_alive=False, clock=clock, sleep=clock.sleep)],
        retries=10,
    )
    result = await agent.run('test validations')
    assert result.output == 'done'
    assert 'No pending timers.' in tool_outputs
    assert any('1h 1m 5s' in out for out in tool_outputs)
    assert any('in 1h.' in out for out in tool_outputs)
    assert any('every 1m (first in 2m, up to 3 times)' in out for out in tool_outputs)
    assert any('one-shot' in out and 'recurring every 1m, fired 0/3' in out for out in tool_outputs)


@pytest.mark.anyio
async def test_multi_turn_external_registry_wakes_between_turns() -> None:
    clock = FakeClock()
    woken: list[str | None] = []
    registry = TimerRegistry(clock=clock, sleep=clock.sleep, on_wakeup=woken.append)

    async with registry.opened():
        assert registry.is_open
        with pytest.raises(RuntimeError, match='already opened'):
            async with registry.opened():
                pass  # pragma: no cover

        turn1_step = 0

        async def turn1(messages: list[Any], info: AgentInfo) -> ModelResponse:
            nonlocal turn1_step
            turn1_step += 1
            if turn1_step == 1:
                return ModelResponse(
                    parts=[ToolCallPart('schedule_timer', {'prompt': 'Check PR', 'delay_seconds': 60})]
                )
            return ModelResponse(parts=[TextPart('Scheduled check.')])

        agent1 = Agent(
            _streaming_model(turn1),
            capabilities=[Timers(registry=registry, conversation_id='conv-1')],
        )
        res1 = await agent1.run('Schedule check')
        assert res1.output == 'Scheduled check.'
        assert registry.has_active(conversation_id='conv-1')
        assert not registry.has_active(conversation_id='conv-2')
        assert registry.list_timers(conversation_id='conv-2') == ()
        assert len(registry.list_timers(all_conversations=True)) == 1
        assert not registry.waiting(conversation_id='conv-1')

        await clock.advance(60)
        assert woken == ['conv-1']
        assert registry.waiting(conversation_id='conv-1')

        async def turn2(messages: list[Any], info: AgentInfo) -> ModelResponse:
            rendered = _rendered_wakeup_texts(messages)
            assert len(rendered) == 1
            assert 'Check PR' in rendered[0]
            return ModelResponse(parts=[TextPart('Checked PR.')])

        agent2 = Agent(
            _streaming_model(turn2),
            capabilities=[Timers(registry=registry, conversation_id='conv-1', priority='asap')],
        )
        res2 = await agent2.run(None)
        assert res2.output == 'Checked PR.'
        received = _timer_wakeups(res2.all_messages())
        assert len(received) == 1
        assert received[0].content == 'Check PR'
        assert not registry.waiting(conversation_id='conv-1')


@pytest.mark.anyio
async def test_unacknowledged_wakeup_preserved_when_run_fails() -> None:
    clock = FakeClock()
    woken: list[str | None] = []
    registry = TimerRegistry(clock=clock, sleep=clock.sleep, on_wakeup=woken.append)

    async with registry.opened():
        registry.schedule(prompt='Important check', delay_seconds=10, conversation_id='c1')

        async def failing_run(messages: list[Any], info: AgentInfo) -> ModelResponse:
            # Timer fires during the model call and is enqueued (not yet delivered/acknowledged),
            # then the run aborts.
            await clock.advance(10)
            raise RuntimeError('model crashed')

        agent = Agent(
            _streaming_model(failing_run),
            capabilities=[Timers(registry=registry, conversation_id='c1')],
        )
        with pytest.raises(RuntimeError, match='model crashed'):
            await agent.run('hi')

        assert registry.waiting(conversation_id='c1')
        assert woken == ['c1']

        # Next run receives the preserved wake-up.
        async def recover(messages: list[Any], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('Recovered.')])

        agent2 = Agent(
            _streaming_model(recover),
            capabilities=[Timers(registry=registry, conversation_id='c1', priority='asap')],
        )
        res = await agent2.run(None)
        assert res.output == 'Recovered.'
        wakeups = _timer_wakeups(res.all_messages())
        assert len(wakeups) == 1
        assert wakeups[0].content == 'Important check'
        assert not registry.waiting(conversation_id='c1')


@pytest.mark.anyio
async def test_pending_wakeups_coalesce_per_timer() -> None:
    clock = FakeClock()
    registry = TimerRegistry(clock=clock, sleep=clock.sleep)

    async with registry.opened():
        t1 = registry.schedule(
            prompt='Poll A', delay_seconds=10, interval_seconds=10, max_fires=3, conversation_id='c1'
        )
        t2 = registry.schedule(prompt='Poll B', delay_seconds=15, conversation_id='c1')
        await clock.advance(10)
        await clock.advance(5)
        await clock.advance(5)
        await clock.advance(10)

        async def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('Handled.')])

        agent = Agent(
            _streaming_model(respond),
            capabilities=[Timers(registry=registry, conversation_id='c1', priority='asap')],
        )
        res = await agent.run(None)
        wakeups = _timer_wakeups(res.all_messages())
        # t1 fired 3 times while idle, coalesced to its latest fire (fire_count=3); t2 kept alongside it.
        assert [(p.timer_id, p.fire_count) for p in wakeups] == [(t1.id, 3), (t2.id, 1)]


@pytest.mark.anyio
async def test_requeued_stale_wakeup_does_not_overwrite_newer_fire() -> None:
    clock = FakeClock()
    registry = TimerRegistry(clock=clock, sleep=clock.sleep)

    async with registry.opened():
        t1 = registry.schedule(prompt='Poll', delay_seconds=10, interval_seconds=10, max_fires=2, conversation_id='c1')

        # Receiver accepts fire 1 (unacknowledged), then rejects fire 2 (closed run) so fire 2 lands in pending.
        calls = 0

        def flaky_enqueue(part: TimerFiredPart) -> str | None:
            nonlocal calls
            calls += 1
            return 'enq-1' if calls == 1 else None

        with registry._receiving(conversation_id='c1', enqueue=flaky_enqueue):  # pyright: ignore[reportPrivateUsage]
            await clock.advance(10)
            await clock.advance(10)

        # On exit, enq-1 (fire_count=1) returns to pending but must NOT overwrite fire_count=2.
        async def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('Done.')])

        agent = Agent(
            _streaming_model(respond),
            capabilities=[Timers(registry=registry, conversation_id='c1', priority='asap')],
        )
        res = await agent.run(None)
        wakeups = _timer_wakeups(res.all_messages())
        assert [(p.timer_id, p.fire_count, p.schedule) for p in wakeups] == [(t1.id, 2, 'one_shot')]


@pytest.mark.anyio
async def test_cancel_and_cancel_all_drop_pending_wakeups() -> None:
    clock = FakeClock()
    registry = TimerRegistry(clock=clock, sleep=clock.sleep)

    async with registry.opened():
        t1 = registry.schedule(prompt='A', delay_seconds=10, conversation_id='c1')
        t2 = registry.schedule(prompt='B', delay_seconds=10, conversation_id='c1')
        t3 = registry.schedule(prompt='C', delay_seconds=10, conversation_id='c2')
        await clock.advance(10)
        assert registry.waiting(conversation_id='c1')
        assert registry.waiting(conversation_id='c2')

        # Cancelling an already-fired timer drops its queued undelivered wake-up.
        assert not registry.cancel(t1.id, conversation_id='c2')
        assert registry.cancel(t1.id, conversation_id='c1')
        assert registry.waiting(conversation_id='c1')  # t2 still pending
        assert registry.cancel(t2.id, conversation_id='c1')
        assert not registry.waiting(conversation_id='c1')

        # cancel_all(all_conversations=True) clears pending wake-ups across conversations.
        assert registry.waiting(conversation_id='c2')
        assert registry.cancel_all(all_conversations=True) == 0
        assert not registry.waiting(conversation_id='c2')
        assert not registry.cancel(t3.id, all_conversations=True)


@pytest.mark.anyio
async def test_external_cancel_unblocks_waiting_run() -> None:
    clock = FakeClock()
    registry = TimerRegistry(clock=clock, sleep=clock.sleep)

    async with registry.opened():
        step = 0
        step2_done = anyio.Event()

        async def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[ToolCallPart('schedule_timer', {'prompt': 'Never fires', 'delay_seconds': 300})]
                )
            step2_done.set()
            return ModelResponse(parts=[TextPart('Waiting.')])

        agent = Agent(
            _streaming_model(respond),
            capabilities=[Timers(registry=registry, keep_run_alive=True)],
        )

        async def cancel_externally() -> None:
            await step2_done.wait()
            for _ in range(30):
                await anyio.lowlevel.checkpoint()
            assert registry.cancel_all() == 1

        result = None
        async with anyio.create_task_group() as tg:
            tg.start_soon(cancel_externally)
            result = await agent.run('Wait')

        assert result is not None
        assert result.output == 'Waiting.'


@pytest.mark.anyio
async def test_deferred_tool_pause_does_not_block_on_pending_timer() -> None:
    clock = FakeClock()
    step = 0

    async def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('schedule_timer', {'prompt': 'Later', 'delay_seconds': 60})])
        return ModelResponse(parts=[ToolCallPart('needs_approval', {})])

    agent = Agent(
        _streaming_model(respond),
        output_type=[str, DeferredToolRequests],
        capabilities=[Timers(clock=clock, sleep=clock.sleep)],
    )

    @agent.tool_plain(requires_approval=True)
    def needs_approval() -> str:
        return 'ok'  # pragma: no cover

    result = await agent.run('Pause me')
    assert isinstance(result.output, DeferredToolRequests)


@pytest.mark.anyio
async def test_timers_opens_unopened_external_registry_and_isolates_cancel() -> None:
    clock = FakeClock()
    registry = TimerRegistry(clock=clock, sleep=clock.sleep)
    with pytest.raises(RuntimeError, match='not opened'):
        registry.schedule(prompt='x', delay_seconds=1)

    async def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('ok')])

    agent = Agent(_streaming_model(respond), capabilities=[Timers(registry=registry)])
    res = await agent.run('hi')
    assert res.output == 'ok'
    assert not registry.is_open

    async with registry.opened():
        t1 = registry.schedule(prompt='a', delay_seconds=10, conversation_id='c1')
        t2 = registry.schedule(prompt='b', delay_seconds=10, conversation_id='c2')
        assert not registry.cancel(t1.id, conversation_id='c2')
        assert registry.cancel(t1.id, conversation_id='c1')
        assert registry.cancel_all(conversation_id='c2') == 1
        assert not registry.cancel(t2.id, all_conversations=True)


def test_constructor_validation_combine_and_durability() -> None:
    with pytest.raises(UserError, match='max_timers'):
        Timers(max_timers=0)
    with pytest.raises(UserError, match='max_recurring_fires'):
        Timers(max_recurring_fires=0)
    with pytest.raises(UserError, match='min_delay_seconds'):
        Timers(min_delay_seconds=-1)
    with pytest.raises(UserError, match='max_delay_seconds'):
        Timers(min_delay_seconds=10, max_delay_seconds=5)

    assert Timers.get_serialization_name() is None

    a = Timers(max_timers=5)
    b = Timers(max_timers=5)
    assert Timers.combine([a, b]) == a

    with pytest.raises(UserError, match='disagree'):
        Timers.combine([Timers(max_timers=5), Timers(max_timers=10)])

    @dataclass
    class _FakeDurability(BaseDurabilityCapability[None]):
        def get_durable_operation_backend(self) -> Any:
            return None  # pragma: no cover

        @property
        def in_durable_context(self) -> bool:
            return False  # pragma: no cover

    with pytest.raises(UserError, match='does not support durable execution'):
        Agent('test', deps_type=None, capabilities=[Timers[None](), _FakeDurability()])


@pytest.mark.anyio
async def test_timer_toolset_outside_wrap_run_raises_user_error() -> None:
    cap = Timers[None]()
    toolset = cap.get_toolset()
    assert toolset is not None
    # Calling the toolset directly without entering wrap_run raises UserError.
    with pytest.raises(UserError, match='active run'):
        await toolset.tools['list_timers'].function()  # type: ignore[attr-defined]


@pytest.mark.anyio
async def test_enqueue_while_open_handles_closed_context() -> None:
    from pydantic_ai import ModelSource
    from pydantic_ai_harness.timers._capability import _enqueue_while_open  # pyright: ignore[reportPrivateUsage]

    class _ClosedCtx:
        def enqueue(self, part: Any, *, priority: str) -> str:
            raise UserError('closed')

    part = TimerFiredPart(content='x', source=ModelSource('timers'), timer_id='t1')
    assert _enqueue_while_open(_ClosedCtx(), part, priority='when_idle') is None  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_zero_delay_timer_delivers_during_active_run() -> None:
    clock = FakeClock()
    woken: list[str | None] = []
    registry = TimerRegistry(clock=clock, sleep=clock.sleep, on_wakeup=woken.append)

    async with registry.opened():
        step = 0

        async def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(parts=[ToolCallPart('schedule_timer', {'prompt': 'Now', 'delay_seconds': 0})])
            if step == 2:
                await clock.advance(0)
                return ModelResponse(parts=[TextPart('Scheduled.')])
            return ModelResponse(parts=[TextPart('Handled immediate wake.')])

        agent = Agent(
            _streaming_model(respond),
            capabilities=[Timers(registry=registry, conversation_id='c1', min_delay_seconds=0.0)],
        )
        res = await agent.run('go')
        assert res.output == 'Handled immediate wake.'
        assert woken == []
        assert not registry.waiting(conversation_id='c1')
