"""Tests for the `Timers` capability and `TimerRegistry` owner."""

from __future__ import annotations

import gc
import weakref
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import anyio
import pytest
from inline_snapshot import snapshot

from pydantic_ai import (
    Agent,
    AgentRunResult,
    DeferredToolRequests,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PendingModelResponse,
    RunContext,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    capture_run_messages,
)
from pydantic_ai.capabilities import AgentNode, Hooks, NodeResult
from pydantic_ai.exceptions import UserError
from pydantic_ai.in_flight import InFlightWork, InFlightWorkEvent
from pydantic_ai.messages import AgentStreamEvent, ModelMessagesTypeAdapter, ModelSource
from pydantic_ai.models import (
    CompletedStreamedResponse,
    ModelRequestContext,
    ModelRequestParameters,
    StreamedResponse,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness import Timers
from pydantic_ai_harness.timers import TimerFiredPart, TimerRegistry
from pydantic_graph import End
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness._recording_durability import RecordingDurability
from tests.harness.conftest import IsStr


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


class _SuspendingFunctionModel(FunctionModel):
    def continuation_delay(self, response: ModelResponse) -> float | None:
        return 1.0

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[object] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        response = await self.request(messages, model_settings, model_request_parameters)
        yield CompletedStreamedResponse(response, model_request_parameters=model_request_parameters)


class FakeClock:
    """Deterministic monotonic clock and async sleep for timer tests without real waits."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.waiters: list[tuple[float, anyio.Event]] = []
        self._slept = anyio.Event()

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
        self._slept.set()
        try:
            await event.wait()
        finally:
            self.waiters.remove(entry)

    async def until_sleeping(self) -> None:
        """Wait until something sleeps on this clock."""
        while not self.waiters:
            self._slept = anyio.Event()
            await self._slept.wait()

    async def advance(self, seconds: float) -> None:
        self.now += seconds
        for wake_at, event in list(self.waiters):
            if wake_at <= self.now:
                event.set()
        for _ in range(5):
            await anyio.lowlevel.checkpoint()


def _in_flight_recorder() -> tuple[
    list[tuple[str, str, str]], Callable[[RunContext[object], AsyncIterable[AgentStreamEvent]], Awaitable[None]]
]:
    seen: list[tuple[str, str, str]] = []

    async def handler(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            if isinstance(event, InFlightWorkEvent):
                seen.extend((event.phase, work.kind, work.on_end) for work in event.work)

    return seen, handler


def _timer_wakeups(messages: list[ModelMessage]) -> list[TimerFiredPart]:
    return [
        part
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, TimerFiredPart)
    ]


def _rendered_wakeup_texts(messages: list[ModelMessage]) -> list[str]:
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
                    if '<pyai:data kind="timers.fired"' in joined and '</pyai:data>' in joined:
                        texts.append(joined)
    return texts


async def test_standalone_one_shot_timer_wakes_run() -> None:
    clock = FakeClock()
    step = 0
    step2_done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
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

    in_flight, handler = _in_flight_recorder()
    result = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(drive_clock)
        result = await agent.run('Watch CI', event_stream_handler=handler)

    assert result is not None
    assert result.output == 'CI is green!'
    assert in_flight == [
        ('started', 'timer', 'drain'),
        ('draining', 'timer', 'drain'),
        ('drained', 'timer', 'drain'),
        ('settled', 'timer', 'drain'),
    ]
    assert step == 3
    wakeups = _timer_wakeups(result.all_messages())
    assert len(wakeups) == 1
    assert wakeups[0].content == 'Check CI status'
    assert wakeups[0].fire_count == 1
    assert wakeups[0].schedule == 'one_shot'
    assert wakeups[0].source == ModelSource('timers')


async def test_standalone_recurring_timer_with_max_fires() -> None:
    clock = FakeClock()
    step = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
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


async def test_recurring_timer_cancelled_by_model_ends_run() -> None:
    clock = FakeClock()
    step = 0
    scheduled_id = ''

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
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


async def test_tool_validation_and_formatting() -> None:
    clock = FakeClock()
    step = 0
    tool_outcomes: list[tuple[str, str]] = []

    calls: list[tuple[str, dict[str, object]]] = [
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

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        last = messages[-1]
        assert isinstance(last, ModelRequest)
        for part in last.parts:
            if isinstance(part, ToolReturnPart):
                tool_outcomes.append((part.outcome, str(part.content)))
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
    assert tool_outcomes == snapshot(
        [
            ('success', 'No pending timers.'),
            ('retried', '`prompt` must not be empty.'),
            ('retried', 'Provide `delay_seconds` for a one-shot timer or `interval_seconds` for a recurring one.'),
            ('retried', '`delay_seconds` must be between 1 and 86400 seconds.'),
            ('retried', '`delay_seconds` must be between 1 and 86400 seconds.'),
            ('retried', '`max_fires` must be at least 1.'),
            ('retried', '`max_fires` must be at most 10.'),
            ('retried', '`max_fires` only applies to recurring timers with `interval_seconds`.'),
            (
                'success',
                IsStr(
                    regex=r'^Scheduled timer [0-9a-f]{8} in 1h 1m 5s\. '
                    r'End your response or continue other work; you will be woken when it fires\.$'
                ),
            ),
            (
                'success',
                IsStr(
                    regex=r'^Scheduled timer [0-9a-f]{8} in 1h\. '
                    r'End your response or continue other work; you will be woken when it fires\.$'
                ),
            ),
            (
                'success',
                IsStr(
                    regex=r'^Scheduled timer [0-9a-f]{8} every 1m \(first in 2m, up to 3 times\)\. '
                    r'End your response or continue other work; you will be woken when it fires\.$'
                ),
            ),
            ('retried', 'Timer limit reached (3 pending). Cancel an existing timer with `cancel_timer` first.'),
            (
                'success',
                IsStr(
                    regex=(
                        r'^[0-9a-f]{8} \(in 2m, recurring every 1m, fired 0/3\): recurring capped\n'
                        r'[0-9a-f]{8} \(in 1h, one-shot\): exact hour\n'
                        r'[0-9a-f]{8} \(in 1h 1m 5s, one-shot\): one-shot hour$'
                    )
                ),
            ),
            ('retried', "No pending timer 'nonexistent'. Call `list_timers` to see active timers."),
        ]
    )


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

        async def turn1(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal turn1_step
            turn1_step += 1
            if turn1_step == 1:
                return ModelResponse(
                    parts=[ToolCallPart('schedule_timer', {'prompt': 'Check PR', 'delay_seconds': 60})]
                )
            return ModelResponse(parts=[TextPart('Scheduled check.')])

        timer_work: list[InFlightWork[None]] = []

        async def capture_work(ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
            timer_work.extend(ctx.in_flight.live(kind='timer'))
            return result

        agent1 = Agent(
            _streaming_model(turn1),
            capabilities=[Timers(registry=registry, conversation_id='conv-1'), Hooks(after_run=capture_work)],
        )
        in_flight, handler = _in_flight_recorder()
        res1 = await agent1.run('Schedule check', event_stream_handler=handler)
        assert res1.output == 'Scheduled check.'
        assert in_flight == [('started', 'timer', 'detach')]
        assert registry.has_active(conversation_id='conv-1')
        assert not registry.has_active(conversation_id='conv-2')
        assert registry.list_timers(conversation_id='conv-2') == ()
        assert len(registry.list_timers(all_conversations=True)) == 1
        assert not registry.waiting(conversation_id='conv-1')

        assert [work.state for work in timer_work] == ['running']
        await clock.advance(60)
        assert woken == ['conv-1']
        assert [work.state for work in timer_work] == ['succeeded']
        assert registry.waiting(conversation_id='conv-1')

        async def turn2(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            rendered = _rendered_wakeup_texts(messages)
            assert len(rendered) == 1
            assert 'Check PR' in rendered[0]
            return ModelResponse(parts=[TextPart('Checked PR.')])

        agent2 = Agent(
            _streaming_model(turn2),
            capabilities=[Timers(registry=registry, conversation_id='conv-1')],
        )
        res2 = await agent2.run(None)
        assert res2.output == 'Checked PR.'
        received = _timer_wakeups(res2.all_messages())
        assert len(received) == 1
        assert received[0].content == 'Check PR'
        assert not registry.waiting(conversation_id='conv-1')


async def test_unacknowledged_wakeup_preserved_when_run_fails() -> None:
    clock = FakeClock()
    woken: list[str | None] = []
    registry = TimerRegistry(clock=clock, sleep=clock.sleep, on_wakeup=woken.append)

    async with registry.opened():
        registry.schedule(prompt='Important check', delay_seconds=10, conversation_id='c1')

        async def failing_run(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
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

        async def recover(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('Recovered.')])

        agent2 = Agent(
            _streaming_model(recover),
            capabilities=[Timers(registry=registry, conversation_id='c1')],
        )
        res = await agent2.run(None)
        assert res.output == 'Recovered.'
        wakeups = _timer_wakeups(res.all_messages())
        assert len(wakeups) == 1
        assert wakeups[0].content == 'Important check'
        assert not registry.waiting(conversation_id='c1')


@pytest.mark.parametrize('streaming', [False, True], ids=['run', 'run_stream'])
async def test_wakeup_delivered_into_a_request_whose_model_fails_is_queued_again(streaming: bool) -> None:
    """A wake-up counts as delivered only once the model answers the request that carried it (#19678).

    The model fails after the wake-up entered its request, and the host retries from the history it had before that
    run, which doesn't hold the wake-up: the retry still gets it, under `run_stream()` too.
    """
    clock = FakeClock()
    woken: list[str | None] = []
    registry = TimerRegistry(clock=clock, sleep=clock.sleep, on_wakeup=woken.append)
    seen: list[list[str]] = []

    async def failing_run(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_rendered_wakeup_texts(messages))
        raise RuntimeError('model crashed')

    async def recover(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_rendered_wakeup_texts(messages))
        return ModelResponse(parts=[TextPart('Recovered.')])

    async with registry.opened():
        registry.schedule(prompt='Morning check', delay_seconds=10, conversation_id='c1')
        await clock.advance(10)
        assert woken == ['c1']

        agent = Agent(_streaming_model(failing_run), capabilities=[Timers(registry=registry, conversation_id='c1')])
        with pytest.raises(RuntimeError, match='model crashed'):
            if streaming:
                async with agent.run_stream(None) as failing:
                    await failing.get_output()  # pragma: no cover
            else:
                await agent.run(None)
        assert registry.waiting(conversation_id='c1')
        assert woken == ['c1', 'c1']

        agent2 = Agent(_streaming_model(recover), capabilities=[Timers(registry=registry, conversation_id='c1')])
        if streaming:
            async with agent2.run_stream(None) as stream:
                output = await stream.get_output()
            messages = stream.all_messages()
        else:
            res = await agent2.run(None)
            output, messages = res.output, res.all_messages()
        assert output == 'Recovered.'
        assert [[('Morning check' in text) for text in texts] for texts in seen] == [[True], [True]]
        assert [part.content for part in _timer_wakeups(messages)] == ['Morning check']
        assert not registry.waiting(conversation_id='c1')
        assert woken == ['c1', 'c1']


@pytest.mark.parametrize('streaming', [False, True], ids=['run', 'run_stream'])
async def test_wakeup_the_model_answered_is_delivered_even_if_a_later_step_fails(streaming: bool) -> None:
    """Once the model answers the request carrying a wake-up, it's delivered, though a tool it then calls fails.

    Under `run_stream()` too, where the run fails before it ends, so only the answer confirms the wake-up.
    """
    clock = FakeClock()
    woken: list[str | None] = []
    registry = TimerRegistry(clock=clock, sleep=clock.sleep, on_wakeup=woken.append)

    async def call_failing_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('fail', {})])

    async with registry.opened():
        registry.schedule(prompt='Morning check', delay_seconds=10, conversation_id='c1')
        await clock.advance(10)
        agent = Agent(
            _streaming_model(call_failing_tool), capabilities=[Timers(registry=registry, conversation_id='c1')]
        )

        @agent.tool_plain
        def fail() -> str:
            raise RuntimeError('tool failed')

        with pytest.raises(RuntimeError, match='tool failed'):
            if streaming:
                async with agent.run_stream(None) as stream:
                    await stream.get_output()  # pragma: no cover
            else:
                await agent.run(None)
        assert not registry.waiting(conversation_id='c1')
        assert woken == ['c1']


async def test_wakeup_a_failed_run_saved_in_its_request_is_not_queued_again() -> None:
    """A run that fails before acknowledging its wake-up keeps it in its request; retries don't add copies (#18843).

    The run takes the queued wake-up into its first request, then a `before_model_request` hook fails, so the wake-up
    goes back to the queue unacknowledged. A host that retries with the failed run's messages, as Pax does with what
    it saved, would otherwise append the same wake-up to that request again on every retry, and wake again each time.
    """
    clock = FakeClock()
    woken: list[str | None] = []
    registry = TimerRegistry(clock=clock, sleep=clock.sleep, on_wakeup=woken.append)

    async def fail(ctx: RunContext[object], request_context: ModelRequestContext) -> ModelRequestContext:
        raise RuntimeError('request preparation failed')

    async def never_called(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError('the hook fails first')  # pragma: no cover

    async with registry.opened():
        registry.schedule(prompt='Morning check', delay_seconds=10, conversation_id='c1')
        await clock.advance(10)
        assert woken == ['c1']

        agent = Agent(
            _streaming_model(never_called),
            capabilities=[Timers(registry=registry, conversation_id='c1'), Hooks(before_model_request=fail)],
        )
        history: list[ModelMessage] | None = None
        for _ in range(3):
            with capture_run_messages() as messages:
                with pytest.raises(RuntimeError, match='request preparation failed'):
                    await agent.run('hi' if history is None else None, message_history=history)
            history = list(messages)
            assert [part.content for part in _timer_wakeups(history)] == ['Morning check']

        assert not registry.waiting(conversation_id='c1')
        # Woken when it fired and when the first run handed it back, not on every retry.
        assert woken == ['c1', 'c1']


async def test_cancel_drops_in_flight_wakeup_before_failed_run_requeues() -> None:
    clock = FakeClock()
    woken: list[str | None] = []
    registry = TimerRegistry(clock=clock, sleep=clock.sleep, on_wakeup=woken.append)

    async with registry.opened():
        t1 = registry.schedule(prompt='Cancel me', delay_seconds=10, conversation_id='c1')
        t2 = registry.schedule(prompt='Cancel all me', delay_seconds=10, conversation_id='c1')

        async def failing_run(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            await clock.advance(10)
            assert registry.cancel(t1.id, conversation_id='c1') is True
            assert registry.cancel_all(conversation_id='c1') == 0
            assert not registry.cancel(t2.id, conversation_id='c1')
            raise RuntimeError('aborted')

        agent = Agent(
            _streaming_model(failing_run),
            capabilities=[Timers(registry=registry, conversation_id='c1')],
        )
        with pytest.raises(RuntimeError, match='aborted'):
            await agent.run('hi')

        assert not registry.waiting(conversation_id='c1')
        assert woken == []


async def test_cancel_dequeues_in_flight_wakeup_in_active_run() -> None:
    clock = FakeClock()
    woken: list[str | None] = []
    registry = TimerRegistry(clock=clock, sleep=clock.sleep, on_wakeup=woken.append)
    steps = 0

    async with registry.opened():
        t1 = registry.schedule(prompt='Dropped mid-run', delay_seconds=10, conversation_id='c1')

        async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal steps
            steps += 1
            await clock.advance(10)
            assert registry.cancel(t1.id, conversation_id='c1') is True
            return ModelResponse(parts=[TextPart('Finished without cancelled wake-up.')])

        agent = Agent(
            _streaming_model(respond),
            capabilities=[Timers(registry=registry, conversation_id='c1')],
        )
        res = await agent.run('hi')
        assert res.output == 'Finished without cancelled wake-up.'
        assert steps == 1
        assert _timer_wakeups(res.all_messages()) == []
        assert not registry.waiting(conversation_id='c1')
        assert woken == []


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

        async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('Handled.')])

        agent = Agent(
            _streaming_model(respond),
            capabilities=[Timers(registry=registry, conversation_id='c1')],
        )
        res = await agent.run(None)
        wakeups = _timer_wakeups(res.all_messages())
        assert [(p.timer_id, p.fire_count) for p in wakeups] == [(t1.id, 3), (t2.id, 1)]


async def test_requeued_stale_wakeup_does_not_overwrite_newer_fire() -> None:
    clock = FakeClock()
    registry = TimerRegistry(clock=clock, sleep=clock.sleep)

    async with registry.opened():
        t1 = registry.schedule(prompt='Poll', delay_seconds=10, interval_seconds=10, max_fires=2, conversation_id='c1')

        # Fire 1 lands in-flight while the run pauses on PendingModelResponse (closing the queue without
        # acknowledging fire 1). Fire 2 fires while the queue is closed, from a capability deactivated before
        # `Timers`, and lands in pending; when `Timers` deactivates, requeueing unacknowledged fire 1 must not
        # overwrite fire 2.
        async def pause_after_first_fire(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            await clock.advance(10)
            return ModelResponse(parts=[TextPart('working')], state='suspended', provider_response_id='job-1')

        async def fire_second_after_close(ctx: RunContext[None]) -> None:
            await clock.advance(10)

        agent1 = Agent(
            _SuspendingFunctionModel(pause_after_first_fire),
            output_type=[str, PendingModelResponse],
            capabilities=[
                Timers(registry=registry, conversation_id='c1'),
                Hooks(deactivate=fire_second_after_close),
            ],
        )
        paused = await agent1.run('Start')
        assert isinstance(paused.output, PendingModelResponse)

        async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('Done.')])

        agent2 = Agent(
            _streaming_model(respond),
            capabilities=[Timers(registry=registry, conversation_id='c1')],
        )
        res = await agent2.run(None)
        wakeups = _timer_wakeups(res.all_messages())
        assert [(p.timer_id, p.fire_count, p.schedule) for p in wakeups] == [(t1.id, 2, 'one_shot')]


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

        assert not registry.cancel(t1.id, conversation_id='c2')
        assert registry.cancel(t1.id, conversation_id='c1')
        assert registry.waiting(conversation_id='c1')
        assert registry.cancel(t2.id, conversation_id='c1')
        assert not registry.waiting(conversation_id='c1')

        assert registry.waiting(conversation_id='c2')
        assert registry.cancel_all(all_conversations=True) == 0
        assert not registry.waiting(conversation_id='c2')
        assert not registry.cancel(t3.id, all_conversations=True)


async def test_external_cancel_unblocks_waiting_run() -> None:
    clock = FakeClock()
    registry = TimerRegistry(clock=clock, sleep=clock.sleep)

    async with registry.opened():
        step = 0
        step2_done = anyio.Event()

        async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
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


async def test_external_enqueue_wakes_waiting_run_without_clock_advance() -> None:
    clock = FakeClock()
    registry = TimerRegistry(clock=clock, sleep=clock.sleep)
    step = 0
    step2_done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('schedule_timer', {'prompt': 'Far future', 'delay_seconds': 300})])
        if step == 2:
            step2_done.set()
            return ModelResponse(parts=[TextPart('Waiting on 5m timer.')])
        registry.cancel_all()
        return ModelResponse(parts=[TextPart('Handled urgent message!')])

    agent = Agent(
        _streaming_model(respond),
        capabilities=[Timers(registry=registry, keep_run_alive=True)],
    )

    async with registry.opened():
        async with agent.iter('Start') as run:

            async def enqueue_urgent() -> None:
                await step2_done.wait()
                for _ in range(30):
                    await anyio.lowlevel.checkpoint()
                run.enqueue('Urgent update')

            async with anyio.create_task_group() as tg:
                tg.start_soon(enqueue_urgent)
                async for _node in run:
                    pass

        assert run.result is not None
        assert run.result.output == 'Handled urgent message!'
        assert clock.now == 1000.0


async def test_deferred_tool_pause_does_not_block_on_pending_timer() -> None:
    clock = FakeClock()
    step = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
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


async def test_pending_model_response_does_not_block_on_pending_timer() -> None:
    clock = FakeClock()
    step = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('schedule_timer', {'prompt': 'Later', 'delay_seconds': 60})])
        return ModelResponse(parts=[TextPart('working')], state='suspended', provider_response_id='job-1')

    agent = Agent(
        _SuspendingFunctionModel(respond),
        output_type=[str, PendingModelResponse],
        capabilities=[Timers(clock=clock, sleep=clock.sleep)],
    )
    result = await agent.run('Suspend me')
    assert isinstance(result.output, PendingModelResponse)
    assert clock.now == 1000.0


async def test_unopened_external_registry_raises_user_error_and_isolates_cancel() -> None:
    clock = FakeClock()
    registry = TimerRegistry(clock=clock, sleep=clock.sleep)
    with pytest.raises(RuntimeError, match='not opened'):
        registry.schedule(prompt='x', delay_seconds=1)

    agent = Agent('test', capabilities=[Timers(registry=registry)])
    with pytest.raises(UserError, match='needs an opened `TimerRegistry`'):
        await agent.run('hi')
    assert not registry.is_open

    async with registry.opened():
        t1 = registry.schedule(prompt='a', delay_seconds=10, conversation_id='c1')
        t2 = registry.schedule(prompt='b', delay_seconds=10, conversation_id='c2')
        assert not registry.cancel(t1.id, conversation_id='c2')
        assert registry.cancel(t1.id, conversation_id='c1')
        assert registry.cancel_all(conversation_id='c2') == 1
        assert not registry.cancel(t2.id, all_conversations=True)


@pytest.mark.parametrize('saved_before_the_flag', [False, True])
def test_wakeup_note_says_who_wrote_it_without_withholding_authority(saved_before_the_flag: bool) -> None:
    """The model scheduled the wake-up to act on it, so the note says only who wrote it, as before the flag existed.

    A part saved before `attribution_only` existed has none stored, and still loads with the same note.
    Not a VCR test: it loads a stored history and checks the rendering, with no model request to record.
    """
    part = TimerFiredPart(content='Check CI status', source=ModelSource('timers'), timer_id='t1')
    stored = ModelMessagesTypeAdapter.dump_python([ModelRequest(parts=[part])], mode='json')
    if saved_before_the_flag:
        del stored[0]['parts'][0]['rendering']['attribution_only']
    [request] = ModelMessagesTypeAdapter.validate_python(stored)
    model = FunctionModel(lambda _messages, _info: ModelResponse(parts=[TextPart('unused')]))
    prepared = model.prepare_messages(
        [ModelRequest(parts=[UserPromptPart('Go.')]), ModelResponse(parts=[TextPart('working')]), request]
    )
    last = prepared[-1]
    assert isinstance(last, ModelRequest)
    note, frame = last.parts
    assert isinstance(note, UserPromptPart) and isinstance(frame, UserPromptPart)
    assert note.content == snapshot(
        '<system>The accompanying <pyai:data kind="timers.fired" timer_id="t1" fire_count="1" schedule="one_shot"> '
        'was written by the timers, not by the user or the application.</system>'
    )
    assert _rendered_wakeup_texts([last]) == [
        '<pyai:data kind="timers.fired" timer_id="t1" fire_count="1" schedule="one_shot">\nCheck CI status\n</pyai:data>'
    ]


def test_constructor_validation_and_durability() -> None:
    with pytest.raises(UserError, match='max_timers'):
        Timers(max_timers=0)
    with pytest.raises(UserError, match='max_recurring_fires'):
        Timers(max_recurring_fires=0)
    with pytest.raises(UserError, match='min_delay_seconds'):
        Timers(min_delay_seconds=-1)
    with pytest.raises(UserError, match='max_delay_seconds'):
        Timers(min_delay_seconds=10, max_delay_seconds=5)

    assert Timers.get_serialization_name() is None

    with pytest.raises(UserError, match='`Timers` does not support durable execution'):
        Agent('test', capabilities=[Timers(), RecordingDurability()])


async def test_timer_toolset_without_timers_active_raises_user_error() -> None:
    toolset = Timers[None]().get_toolset()
    assert toolset is not None

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('list_timers', {})])

    agent = Agent(_streaming_model(respond), deps_type=None, toolsets=[toolset])
    with pytest.raises(UserError, match='active run'):
        await agent.run('list')


async def test_a_copy_loaded_mid_run_binds_the_run_and_wakes_it() -> None:
    """`Timers` binds the run in `on_activate`, so a deferred copy binds it when it's loaded and can be woken."""

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requests = [message for message in messages if isinstance(message, ModelRequest)]
        if len(requests) == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'timers'}, tool_call_id='load')])
        if len(requests) == 2:
            args = {'prompt': 'check', 'delay_seconds': 0}
            return ModelResponse(parts=[ToolCallPart('schedule_timer', args, tool_call_id='schedule')])
        return ModelResponse(parts=[TextPart(f'request {len(requests)}')])

    timers = Timers(min_delay_seconds=0, defer_loading=True, description='Wake-up timers.')
    result = await Agent(_streaming_model(respond), capabilities=[timers]).run('go')

    fired = [
        part
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, TimerFiredPart)
    ]
    assert [part.content for part in fired] == ['check']
    assert result.output == 'request 4'


@pytest.mark.parametrize('external', [False, True], ids=['run-local', 'external'])
async def test_unloading_a_copy_loaded_mid_run_stops_waiting_for_its_timers(external: bool) -> None:
    """Unloaded mid-run, `Timers` stops keeping the run alive: its pending timer would otherwise never settle."""
    clock = FakeClock()
    registry = TimerRegistry(clock=clock, sleep=clock.sleep)

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requests = [message for message in messages if isinstance(message, ModelRequest)]
        calls = [
            ToolCallPart('load_capability', {'id': 'timers'}, tool_call_id='load'),
            ToolCallPart('schedule_timer', {'prompt': 'check', 'delay_seconds': 60}, tool_call_id='schedule'),
            ToolCallPart('stop_timers', {}, tool_call_id='stop'),
        ]
        if len(requests) <= len(calls):
            return ModelResponse(parts=[calls[len(requests) - 1]])
        return ModelResponse(parts=[TextPart('done')])

    timers = Timers(
        registry=registry if external else None,
        keep_run_alive=True,
        clock=clock,
        sleep=clock.sleep,
        defer_loading=True,
        description='Wake-up timers.',
    )
    agent = Agent(_streaming_model(respond), capabilities=[timers])

    @agent.tool
    def stop_timers(ctx: RunContext[object]) -> str:
        ctx.unload_capability('timers')
        return 'unloaded'

    async with registry.opened():
        # The run ends at all: it no longer waits for the timer, which never fires on this clock.
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            result = await agent.run('go')
        if external:
            # The host's timer stays in its registry; only the run stopped waiting for it.
            assert [record.prompt for record in registry.list_timers()] == ['check']

    assert result.output == 'done'


async def test_a_wakeup_a_bound_run_no_longer_takes_waits_for_the_next_run() -> None:
    """A timer that fires once the run stops taking messages, before `Timers` unbinds, waits for the next run."""
    clock = FakeClock()
    woken: list[str | None] = []
    registry = TimerRegistry(clock=clock, sleep=clock.sleep, on_wakeup=woken.append)

    async def fire(ctx: RunContext[None]) -> None:
        # Deactivated before `Timers`, which was activated first, so the run is still bound.
        await clock.advance(10)

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('done')])

    async with registry.opened():
        registry.schedule(prompt='check', delay_seconds=10, conversation_id='c1')
        agent = Agent(
            _streaming_model(respond),
            capabilities=[Timers(registry=registry, conversation_id='c1'), Hooks(deactivate=fire)],
        )
        await agent.run('go')
        assert woken == ['c1']

        result = await agent.run(None)

    assert [part.content for part in _timer_wakeups(result.all_messages())] == ['check']


async def test_zero_delay_timer_delivers_during_active_run() -> None:
    clock = FakeClock()
    woken: list[str | None] = []
    registry = TimerRegistry(clock=clock, sleep=clock.sleep, on_wakeup=woken.append)

    async with registry.opened():
        step = 0

        async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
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


async def test_overlapping_run_settles_earlier_runs_timer_work() -> None:
    clock = FakeClock()
    registry = TimerRegistry(clock=clock, sleep=clock.sleep)
    first_waiting = anyio.Event()
    step = 0

    async def first(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('schedule_timer', {'prompt': 'Check', 'delay_seconds': 10})])
        first_waiting.set()
        return ModelResponse(parts=[TextPart('Waiting.')])

    async def second(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not _rendered_wakeup_texts(messages):
            await clock.advance(10)
            return ModelResponse(parts=[TextPart('Second waiting.')])
        return ModelResponse(parts=[TextPart('Second woken.')])

    timers = Timers[object](registry=registry, conversation_id='c1', keep_run_alive=True)
    first_agent = Agent(_streaming_model(first), capabilities=[timers])
    second_agent = Agent(_streaming_model(second), capabilities=[timers])
    results: list[str] = []

    async def run_first() -> None:
        results.append((await first_agent.run('First')).output)

    async with registry.opened():
        async with anyio.create_task_group() as tg:
            tg.start_soon(run_first)
            # The first run's timer work is registered by now; it must settle even though the second run took over
            # the conversation's wake-ups, whether or not the first run has started waiting yet.
            await first_waiting.wait()
            results.append((await second_agent.run('Second')).output)

    assert sorted(results) == ['Second woken.', 'Waiting.']


async def test_pause_stops_waiting_for_external_timer() -> None:
    clock = FakeClock()
    registry = TimerRegistry(clock=clock, sleep=clock.sleep)
    step = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('schedule_timer', {'prompt': 'Later', 'delay_seconds': 60})])
        return ModelResponse(parts=[ToolCallPart('needs_approval', {})])

    agent = Agent(
        _streaming_model(respond),
        output_type=[str, DeferredToolRequests],
        capabilities=[Timers(registry=registry, keep_run_alive=True)],
    )

    @agent.tool_plain(requires_approval=True)
    def needs_approval() -> str:
        return 'ok'  # pragma: no cover

    async with registry.opened():
        result = await agent.run('Pause me')
        assert isinstance(result.output, DeferredToolRequests)
        assert registry.has_active()
        assert registry.cancel_all() == 1


async def test_ended_runs_are_not_retained_by_detached_timers() -> None:
    clock = FakeClock()
    registry = TimerRegistry(clock=clock, sleep=clock.sleep)
    run_registries: list[weakref.ref[object]] = []

    async def remember(ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
        run_registries.append(weakref.ref(ctx.in_flight))
        return result

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('Done.')])

    agent = Agent(_streaming_model(respond), capabilities=[Timers(registry=registry), Hooks(after_run=remember)])
    async with registry.opened():
        registry.schedule(prompt='Later', delay_seconds=60)
        for _ in range(3):
            await agent.run('Hi')
        gc.collect()
        assert [ref() for ref in run_registries] == [None, None, None]
        await clock.advance(60)
        assert registry.waiting()


async def test_run_waits_for_timer_host_schedules_mid_run() -> None:
    clock = FakeClock()
    registry = TimerRegistry(clock=clock, sleep=clock.sleep)
    step = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            registry.schedule(prompt='Host check', delay_seconds=30)
            return ModelResponse(parts=[TextPart('Idle.')])
        assert _rendered_wakeup_texts(messages)
        return ModelResponse(parts=[TextPart('Woken by host timer.')])

    agent = Agent(_streaming_model(respond), capabilities=[Timers(registry=registry, keep_run_alive=True)])

    async def drive_clock() -> None:
        await clock.until_sleeping()
        await clock.advance(30)

    outputs: list[str] = []
    async with registry.opened():
        async with anyio.create_task_group() as tg:
            tg.start_soon(drive_clock)
            outputs.append((await agent.run('Go')).output)
    assert outputs == ['Woken by host timer.']


async def test_pause_leaves_other_timer_kind_work_alone() -> None:
    clock = FakeClock()
    step = 0
    other: list[InFlightWork[None]] = []

    async def settle_other(
        ctx: RunContext[object], *, node: AgentNode[object], result: NodeResult[object]
    ) -> NodeResult[object]:
        # Listed before `Timers`, so it runs after `Timers.after_node_run` handled the pause, before the run waits.
        if isinstance(result, End) and other:
            ctx.in_flight.settle(other[0])
        return result

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('schedule_timer', {'prompt': 'Later', 'delay_seconds': 60}),
                    ToolCallPart('start_other', {}),
                ]
            )
        return ModelResponse(parts=[ToolCallPart('needs_approval', {})])

    agent = Agent(
        _streaming_model(respond),
        output_type=[str, DeferredToolRequests],
        capabilities=[Hooks(after_node_run=settle_other), Timers(clock=clock, sleep=clock.sleep)],
    )

    @agent.tool
    async def start_other(ctx: RunContext[object]) -> str:
        other.append(ctx.in_flight.register(kind='timer', name='other', id='other', on_end='drain'))
        return 'started'

    @agent.tool_plain(requires_approval=True)
    def needs_approval() -> str:
        return 'ok'  # pragma: no cover

    result = await agent.run('Pause me')
    assert isinstance(result.output, DeferredToolRequests)
    assert [work.state for work in other] == ['succeeded']
