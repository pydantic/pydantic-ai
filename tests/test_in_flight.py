"""Tests for `RunContext.in_flight`: work that outlives the step that started it, and the rule that ends a run with it.

They drive the run loop with `FunctionModel`, since what they check is when the run waits, cancels and records,
which no provider takes part in.
"""

from __future__ import annotations

import asyncio
import sys
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import timedelta
from functools import partial
from typing import Literal

import anyio
import pytest
from inline_snapshot import snapshot
from opentelemetry.trace import StatusCode
from pydantic import JsonValue, TypeAdapter

from pydantic_ai import Agent, EndStrategy, ModelRetry, RunCancelled, RunContext, ToolOutput
from pydantic_ai._enqueue import EnqueueGuard
from pydantic_ai.capabilities import AbstractCapability, HandleDeferredToolCalls, WrapperCapability, WrapRunHandler
from pydantic_ai.capabilities.instrumentation import Instrumentation
from pydantic_ai.durable_exec import _patches
from pydantic_ai.exceptions import ApprovalRequired, UserError
from pydantic_ai.external_events import ExternalEventWaiter, external_event_scope, wait_for_external_event
from pydantic_ai.in_flight import (
    InFlightRegistry,
    InFlightWork,
    InFlightWorkEvent,
    InFlightWorkPhase,
    InFlightWorkSnapshot,
    InFlightWorkState,
)
from pydantic_ai.messages import (
    AgentStreamEvent,
    DeferredToolRequestsEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.output import PendingModelResponse
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults
from pydantic_ai.usage import RunUsage

from ._timeouts import READINESS_WAIT_TIMEOUT
from .conftest import no_leaked_tasks, try_import

with try_import() as otel_sdk_installed:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


@dataclass
class _Emitted:
    """The `InFlightWorkEvent`s a run emitted, in order."""

    events: list[InFlightWorkEvent] = field(default_factory=list[InFlightWorkEvent])
    _changed: asyncio.Event = field(default_factory=asyncio.Event)

    def add(self, event: InFlightWorkEvent) -> None:
        self.events.append(event)
        self._changed.set()
        self._changed = asyncio.Event()

    @property
    def phases(self) -> list[InFlightWorkPhase]:
        return [event.phase for event in self.events]

    async def until(self, phase: InFlightWorkPhase, count: int = 1) -> None:
        """Wait until the run has emitted `count` events of `phase`, like the `'draining'` one it emits as it starts to wait."""
        while self.phases.count(phase) < count:
            await asyncio.wait_for(self._changed.wait(), READINESS_WAIT_TIMEOUT)


class _Recorder(list[AgentStreamEvent]):
    """Passes the registry's events on to the run's event buffer, and records them as they're emitted.

    The run's event stream drops the events emitted while no step streams, like those the run emits while it
    waits to end, and a step that does stream takes the events out of the buffer.
    """

    def __init__(self, buffer: list[AgentStreamEvent], emitted: _Emitted) -> None:
        super().__init__()
        self._buffer = buffer
        self._emitted = emitted

    def append(self, event: AgentStreamEvent) -> None:
        self._buffer.append(event)
        assert isinstance(event, InFlightWorkEvent)
        self._emitted.add(event)


@pytest.fixture
def emitted(monkeypatch: pytest.MonkeyPatch) -> _Emitted:
    emitted = _Emitted()
    init = InFlightRegistry.__init__

    def record(self: InFlightRegistry, event_stream_buffer: list[AgentStreamEvent]) -> None:
        init(self, _Recorder(event_stream_buffer, emitted))

    monkeypatch.setattr(InFlightRegistry, '__init__', record)
    return emitted


def _user_texts(messages: list[ModelMessage]) -> list[str]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]


def _snapshot(name: str, state: InFlightWorkState) -> InFlightWorkSnapshot:
    return InFlightWorkSnapshot(id=name, kind='test', name=name, on_end='drain', durable=False, state=state)


async def test_ending_with_output_waits_for_the_first_result_and_gives_the_model_a_turn(emitted: _Emitted):
    """The model gets a turn on each result as it lands: the run waits for the first one, then waits again."""
    seen: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_user_texts(messages))
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name='start', args={'name': 'a'}),
                    ToolCallPart(tool_name='start', args={'name': 'b'}),
                ]
            )
        return ModelResponse(parts=[TextPart(f'done {len(seen)}')])

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    async def start(ctx: RunContext, name: str) -> str:
        async def work() -> None:
            # `a` finishes once the run first waits to end, `b` once it waits again.
            await emitted.until('draining', 1 if name == 'a' else 2)
            ctx.enqueue(f'result {name}')

        ctx.in_flight.start(work, kind='test', name=name, id=name)
        return 'started'

    result = await agent.run('go')

    assert result.output == 'done 4'
    assert seen == [['go'], ['go'], ['go', 'result a'], ['go', 'result a', 'result b']]
    # The run stops waiting as soon as `a` has queued its result, before `a` itself has finished.
    assert emitted.phases == [
        'started',
        'started',
        'draining',
        'drained',
        'settled',
        'draining',
        'drained',
        'settled',
    ]
    assert emitted.events[2] == InFlightWorkEvent(
        phase='draining', work=(_snapshot('a', 'running'), _snapshot('b', 'running')), live=2
    )
    assert emitted.events[4] == InFlightWorkEvent(phase='settled', work=(_snapshot('a', 'succeeded'),), live=1)


async def test_ending_with_queued_content_gives_the_model_a_turn_before_waiting(emitted: _Emitted):
    """Content already queued when the model ends the run gets its turn without waiting for work."""
    seen: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_user_texts(messages))
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return ModelResponse(parts=[TextPart(f'done {len(seen)}')])

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def work() -> None:
            await emitted.until('draining')
            ctx.enqueue('result')

        ctx.in_flight.start(work, kind='test', name='work', id='work')
        ctx.enqueue('note', priority='when_idle')
        return 'started'

    result = await agent.run('go')

    assert result.output == 'done 4'
    assert seen == [['go'], ['go'], ['go', 'note'], ['go', 'note', 'result']]
    assert emitted.phases == ['started', 'draining', 'drained', 'settled']


async def test_ending_with_output_gives_the_model_a_turn_once_work_queues_a_result(emitted: _Emitted):
    """Work that queues a result and keeps running doesn't hold back the model's turn on the result."""
    seen: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_user_texts(messages))
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return ModelResponse(parts=[TextPart(f'done {len(seen)}')])

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def work() -> None:
            await emitted.until('draining')
            # From another thread, as a callback reporting progress might.
            await anyio.to_thread.run_sync(ctx.enqueue, 'partial')
            # Still running when the model gets its turn on `partial`, until the run waits again.
            await emitted.until('draining', 2)

        ctx.in_flight.start(work, kind='test', name='work', id='work')
        return 'started'

    result = await agent.run('go')

    assert result.output == 'done 3'
    assert seen == [['go'], ['go'], ['go', 'partial']]
    assert emitted.phases == ['started', 'draining', 'drained', 'draining', 'settled', 'drained']


async def test_work_settling_without_queuing_doesnt_end_the_wait(emitted: _Emitted):
    """Ending with output, the run keeps waiting when work settles without queuing anything while other draining work runs."""
    seen: list[list[str]] = []
    handles: dict[str, InFlightWork[None]] = {}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_user_texts(messages))
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return ModelResponse(parts=[TextPart(f'done {len(seen)}')])

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    async def start(ctx: RunContext) -> str:
        silent = ctx.in_flight.register(kind='test', name='silent', id='silent', on_end='drain')

        async def work() -> None:
            await emitted.until('draining')
            ctx.in_flight.settle(silent)
            # Let the run check again after `silent` settled, before this work queues its result.
            await asyncio.sleep(0)
            ctx.enqueue('result')

        handles['work'] = ctx.in_flight.start(work, kind='test', name='work', id='work')
        return 'started'

    result = await agent.run('go')

    assert result.output == 'done 3'
    assert seen == [['go'], ['go'], ['go', 'result']]
    assert handles['work'].state == 'succeeded'
    assert emitted.phases == ['started', 'started', 'draining', 'settled', 'drained', 'settled']


# --- An output tool call while work or content is pending ---


def _output_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'final_result'
    ]


def _answer(step: int) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool_name='final_result', args={'response': f'answer {step}'})])


@pytest.mark.parametrize('end_strategy', ['graceful', 'early', 'exhaustive'])
@pytest.mark.parametrize('text_allowed', [False, True])
async def test_an_output_while_work_runs_is_refused_and_waits_for_the_work(
    emitted: _Emitted, end_strategy: EndStrategy, text_allowed: bool
):
    """An output tool call made while `'drain'` work runs doesn't end the run, under every end strategy (#16679).

    The model gets a free `'unavailable_tool'` retry naming the work at once, so it can do something else meanwhile.
    When it calls the output tool again while the same work runs, its next request waits for the work's result,
    so it doesn't spend more turns on the same refusal.
    """
    seen: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_user_texts(messages))
        if len(seen) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return _answer(len(seen))

    output_type = [ToolOutput(str), str] if text_allowed else ToolOutput(str)
    agent = Agent(FunctionModel(model_fn), output_type=output_type, end_strategy=end_strategy)

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def work() -> None:
            await emitted.until('draining')
            ctx.enqueue('result')

        ctx.in_flight.start(work, kind='test', name='work', id='work')
        return 'started'

    result = await agent.run('go')

    assert result.output == 'answer 4'
    # The first refusal goes back at once; the second, for the same work, waits for its result.
    assert seen == [['go'], ['go'], ['go'], ['go', 'result']]
    refused, _, accepted = _output_returns(result.all_messages())
    assert (refused.outcome, refused.retry and refused.retry.cause, refused.retry and refused.retry.attempt) == (
        'retried',
        'unavailable_tool',
        None,
    )
    assert refused.content == (
        'Output not used as the final result - work this run started is still running. '
        'Call `final_result` again with your final result once its result has arrived; '
        'meanwhile you can work on something else.'
    )
    assert accepted.outcome == 'success'
    assert emitted.phases == ['started', 'draining', 'drained', 'settled']


@pytest.mark.parametrize('end_strategy', ['graceful', 'exhaustive'])
async def test_an_output_alongside_a_tool_that_starts_work_is_refused(emitted: _Emitted, end_strategy: EndStrategy):
    """Work a sibling call in the same response starts blocks the output, as a sibling's retry does (retry-wins)."""
    seen: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_user_texts(messages))
        if len(seen) == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='start', args={}), *_answer(1).parts],
            )
        return _answer(len(seen))

    agent = Agent(FunctionModel(model_fn), output_type=ToolOutput(str), end_strategy=end_strategy)

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def work() -> None:
            await emitted.until('draining')
            ctx.enqueue('result')

        ctx.in_flight.start(work, kind='test', name='work', id='work')
        return 'started'

    result = await agent.run('go')

    assert result.output == 'answer 3'
    assert seen == [['go'], ['go'], ['go', 'result']]


async def test_early_skips_a_sibling_that_would_start_work_so_the_output_stands(emitted: _Emitted):
    """Under `'early'` the sibling never runs, so nothing is pending and the output ends the run."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(tool_name='start', args={}), *_answer(1).parts])

    agent = Agent(FunctionModel(model_fn), output_type=ToolOutput(str), end_strategy='early')

    @agent.tool
    async def start(ctx: RunContext) -> str:  # pragma: no cover
        ctx.in_flight.start(anyio.sleep_forever, kind='test', name='work', id='work')
        return 'started'

    result = await agent.run('go')

    assert result.output == 'answer 1'
    assert emitted.phases == []


@pytest.mark.parametrize('priority', ['asap', 'when_idle'])
async def test_an_output_with_queued_content_is_refused_and_the_content_follows(priority: Literal['asap', 'when_idle']):
    """Content queued for the model blocks the output too, whatever its priority, and reaches the next request."""
    seen: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_user_texts(messages))
        if len(seen) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='note', args={}), *_answer(1).parts])
        return _answer(len(seen))

    agent = Agent(FunctionModel(model_fn), output_type=ToolOutput(str))

    @agent.tool
    async def note(ctx: RunContext) -> str:
        ctx.enqueue('please also check x', priority=priority)
        return 'noted'

    result = await agent.run('go')

    assert result.output == 'answer 2'
    assert seen == [['go'], ['go', 'please also check x']]
    refused, _ = _output_returns(result.all_messages())
    assert isinstance(refused.content, str) and 'new messages arrived for you' in refused.content


@pytest.mark.parametrize('on_end', ['cancel', 'detach'])
async def test_work_the_run_doesnt_wait_for_doesnt_block_the_output(on_end: Literal['cancel', 'detach']):
    """`'cancel'` and `'detach'` work is how an application lets an output win over work it started."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return _answer(2)

    agent = Agent(FunctionModel(model_fn), output_type=ToolOutput(str))
    release = anyio.Event()

    @agent.tool
    async def start(ctx: RunContext) -> str:
        if on_end == 'cancel':
            ctx.in_flight.start(release.wait, kind='test', name='work', id='work', on_end='cancel')
        else:
            ctx.in_flight.register(kind='test', name='work', id='work')
        return 'started'

    result = await agent.run('go')

    assert result.output == 'answer 2'
    release.set()


async def test_work_that_swallows_its_cancellation_is_abandoned_past_its_cancel_timeout():
    """The run stops waiting for cancelled work at its `cancel_timeout`, and reports it abandoned while it runs on."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return _answer(2)

    agent = Agent(FunctionModel(model_fn), output_type=ToolOutput(str))
    release = anyio.Event()
    finished = anyio.Event()
    works: list[InFlightWork[None]] = []

    async def stubborn() -> None:
        try:
            await anyio.sleep_forever()
        except anyio.get_cancelled_exc_class():
            # Swallowed: the work runs on until the test releases it.
            await release.wait()
        finished.set()

    @agent.tool
    async def start(ctx: RunContext) -> str:
        works.append(
            ctx.in_flight.start(stubborn, kind='test', name='work', id='work', on_end='cancel', cancel_timeout=0)
        )
        return 'started'

    result = await asyncio.wait_for(agent.run('go'), timeout=READINESS_WAIT_TIMEOUT)

    assert result.output == 'answer 2'
    [work] = works
    assert (work.state, work.abandoned, finished.is_set()) == ('cancelled', True, False)
    release.set()
    await asyncio.wait_for(finished.wait(), timeout=READINESS_WAIT_TIMEOUT)
    await asyncio.sleep(0)
    assert work.abandoned is False


async def test_work_that_fails_as_it_stops_within_its_cancel_timeout_reports_the_failure():
    """Cancelled work with a `cancel_timeout` is cancelled once, and a failure as it stops in time is reported."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return _answer(2)  # pragma: no cover

    agent = Agent(FunctionModel(model_fn), output_type=ToolOutput(str))
    started = anyio.Event()
    cleaning_up = anyio.Event()
    proceed = anyio.Event()

    async def cleanup_fails() -> None:
        try:
            started.set()
            await anyio.sleep_forever()
        except anyio.get_cancelled_exc_class():
            cleaning_up.set()
            # A second cancellation would cut this wait short, and the work would stop cancelled.
            await proceed.wait()
            raise RuntimeError('cleanup failed')

    @agent.tool
    async def start(ctx: RunContext) -> str:
        work = ctx.in_flight.start(cleanup_fails, kind='test', name='work', id='work', cancel_timeout=60)
        await started.wait()
        work.cancel()
        await cleaning_up.wait()
        work.cancel()
        proceed.set()
        await work.wait()
        assert (work.state, work.abandoned) == ('failed', False)
        return 'cancelled'

    with pytest.raises(RuntimeError, match='cleanup failed'):
        await asyncio.wait_for(agent.run('go'), timeout=READINESS_WAIT_TIMEOUT)


async def test_work_that_fails_at_once_when_cancelled_isnt_abandoned_by_a_zero_cancel_timeout():
    """A timeout that runs out as the work stops, before it has settled, leaves the work to settle as what it ended with."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return _answer(2)  # pragma: no cover

    agent = Agent(FunctionModel(model_fn), output_type=ToolOutput(str))
    started = anyio.Event()

    async def fails_at_once() -> None:
        try:
            started.set()
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise RuntimeError('cleanup failed')

    @agent.tool
    async def start(ctx: RunContext) -> str:
        work = ctx.in_flight.start(fails_at_once, kind='test', name='work', id='work', cancel_timeout=0)
        await started.wait()
        work.cancel()
        await work.wait()
        assert (work.state, work.abandoned) == ('failed', False)
        return 'cancelled'

    with pytest.raises(RuntimeError, match='cleanup failed'):
        await asyncio.wait_for(agent.run('go'), timeout=READINESS_WAIT_TIMEOUT)


async def test_work_abandoned_during_the_run_is_reported_in_its_settled_event(emitted: _Emitted):
    """Work cancelled during the run that outlives its `cancel_timeout` settles with an event that says it's abandoned."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return _answer(2)

    agent = Agent(FunctionModel(model_fn), output_type=ToolOutput(str))
    release = anyio.Event()
    started = anyio.Event()
    finished = anyio.Event()

    async def stubborn() -> None:
        try:
            started.set()
            await anyio.sleep_forever()
        except anyio.get_cancelled_exc_class():
            await release.wait()
        finally:
            finished.set()

    @agent.tool
    async def start(ctx: RunContext) -> str:
        work = ctx.in_flight.start(stubborn, kind='test', name='work', id='work', cancel_timeout=0)
        await started.wait()
        work.cancel()
        await work.wait()
        return 'abandoned'

    result = await asyncio.wait_for(agent.run('go'), timeout=READINESS_WAIT_TIMEOUT)

    assert result.output == 'answer 2'
    settled = [event for event in emitted.events if event.phase == 'settled']
    assert [(snapshot.state, snapshot.abandoned) for event in settled for snapshot in event.work] == [
        ('cancelled', True)
    ]
    release.set()
    await asyncio.wait_for(finished.wait(), timeout=READINESS_WAIT_TIMEOUT)


async def test_an_output_function_doesnt_run_for_a_refused_output(emitted: _Emitted):
    """An output refused for work an earlier step started is refused before its output function runs."""
    saved: list[str] = []

    def save(response: str) -> str:
        saved.append(response)
        return response

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return ModelResponse(parts=[ToolCallPart(tool_name='final_result', args={'response': f'answer {len(saved)}'})])

    agent = Agent(FunctionModel(model_fn), output_type=ToolOutput(save))

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def work() -> None:
            await emitted.until('draining')
            ctx.enqueue('result')

        ctx.in_flight.start(work, kind='test', name='work', id='work')
        return 'started'

    result = await agent.run('go')

    assert (result.output, saved) == ('answer 0', ['answer 0'])


async def test_a_submission_while_work_runs_isnt_processed(emitted: _Emitted):
    """A tool's `submit_output` while work runs is refused before the output function runs, and the tool's return stays."""
    saved: list[str] = []

    def save(response: str) -> str:
        saved.append(response)
        return response

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return ModelResponse(parts=[ToolCallPart(tool_name='finish', args={})])

    agent = Agent(FunctionModel(model_fn), output_type=ToolOutput(save))

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def work() -> None:
            await emitted.until('draining')
            ctx.enqueue('result')

        ctx.in_flight.start(work, kind='test', name='work', id='work')
        return 'started'

    @agent.tool
    async def finish(ctx: RunContext) -> str:
        await ctx.submit_output('final_result', {'response': f'answer {len(saved)}'})
        return 'submitted'

    result = await agent.run('go')

    assert (result.output, saved) == ('answer 0', ['answer 0'])
    refused = next(
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'finish'
    )
    assert refused.content == (
        'Output not used as the final result - work this run started is still running. '
        'Give your final result again once its result has arrived; meanwhile you can work on something else.'
    )


async def test_a_submission_with_queued_content_isnt_processed():
    """A tool's `submit_output` after a sibling queued content is refused before processing, and the content follows."""
    saved: list[str] = []
    seen: list[list[str]] = []

    def save(response: str) -> str:
        saved.append(response)
        return response

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_user_texts(messages))
        if len(seen) == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='note', args={}), ToolCallPart(tool_name='finish', args={})]
            )
        return ModelResponse(parts=[ToolCallPart(tool_name='finish', args={})])

    agent = Agent(FunctionModel(model_fn), output_type=ToolOutput(save))

    @agent.tool
    async def note(ctx: RunContext) -> str:
        ctx.enqueue('please also check x', priority='when_idle')
        return 'noted'

    @agent.tool
    async def finish(ctx: RunContext) -> str:
        await ctx.submit_output('final_result', {'response': f'answer {len(seen)}'})
        return 'submitted'

    result = await agent.run('go')

    assert (result.output, saved) == ('answer 2', ['answer 2'])
    assert seen == [['go'], ['go', 'please also check x']]


async def test_completed_results_hold_a_submissions_refusal():
    """The results announced with deferred calls hold a refused submission's refusal, as the paused history does."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(name, {}) for name in ('note', 'finish', 'publish')])

    agent = Agent(FunctionModel(model_fn), output_type=[ToolOutput(str), DeferredToolRequests])

    @agent.tool
    async def note(ctx: RunContext) -> str:
        ctx.enqueue('please also check x', priority='when_idle')
        return 'noted'

    @agent.tool
    async def finish(ctx: RunContext) -> str:
        await ctx.submit_output('final_result', {'response': 'answer'})
        return 'submitted'

    @agent.tool_plain(requires_approval=True)
    def publish() -> str:
        return 'published'  # pragma: no cover

    completed: list[ModelRequest | None] = []
    async with agent.iter('go') as run:
        async for node in run:
            if agent.is_call_tools_node(node):
                async with node.stream(run.ctx) as stream:
                    completed += [e.completed_results async for e in stream if isinstance(e, DeferredToolRequestsEvent)]
    [results] = completed
    assert results is not None
    assert results.parts == run.all_messages()[2].parts
    assert [p.content for p in results.parts if isinstance(p, ToolReturnPart)] == snapshot(
        [
            'noted',
            'Output not used as the final result - new messages arrived for you. Give your final result again once you have read what follows.',
        ]
    )


async def test_a_refused_submission_from_a_tool_that_then_fails_is_dropped(emitted: _Emitted):
    """A tool whose refused submission is followed by a retry gets that retry, not the refusal."""
    attempts = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return ModelResponse(parts=[ToolCallPart(tool_name='finish', args={})])

    agent = Agent(FunctionModel(model_fn), output_type=ToolOutput(str))

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def work() -> None:
            await emitted.until('draining')
            ctx.enqueue('result')

        ctx.in_flight.start(work, kind='test', name='work', id='work')
        return 'started'

    @agent.tool
    async def finish(ctx: RunContext) -> str:
        nonlocal attempts
        attempts += 1
        await ctx.submit_output('final_result', {'response': f'answer {attempts}'})
        if attempts == 1:
            raise ModelRetry('try again')
        return 'submitted'

    result = await agent.run('go')

    assert result.output == 'answer 4'
    first = next(
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'finish'
    )
    assert (first.outcome, first.content) == ('retried', 'try again')


async def test_a_refused_output_leaves_a_call_needing_approval_pending(emitted: _Emitted):
    """A call needing approval alongside a refused output isn't closed for the output: the run asks for it."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(tool_name='start', args={}),
                ToolCallPart(tool_name='delete', args={}),
                *_answer(1).parts,
            ]
        )

    agent = Agent(FunctionModel(model_fn), output_type=[ToolOutput(str), DeferredToolRequests])

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def work() -> None:
            await emitted.until('draining')
            ctx.enqueue('result')

        ctx.in_flight.start(work, kind='test', name='work', id='work')
        return 'started'

    @agent.tool(requires_approval=True)
    async def delete(ctx: RunContext) -> str:  # pragma: no cover
        return 'deleted'

    result = await agent.run('go')

    assert isinstance(result.output, DeferredToolRequests)
    assert [call.tool_name for call in result.output.approvals] == ['delete']


async def test_a_when_idle_result_arrives_with_the_request_after_the_hold(emitted: _Emitted):
    """`'when_idle'` content the work queues while the request is held goes out with that request."""
    seen: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_user_texts(messages))
        if len(seen) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return _answer(len(seen))

    agent = Agent(FunctionModel(model_fn), output_type=ToolOutput(str))

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def work() -> None:
            await emitted.until('draining')
            ctx.enqueue('result', priority='when_idle')

        ctx.in_flight.start(work, kind='test', name='work', id='work')
        return 'started'

    result = await agent.run('go')

    assert result.output == 'answer 4'
    assert seen == [['go'], ['go'], ['go'], ['go', 'result']]


async def test_a_refusal_holds_the_request_while_work_from_the_last_refusal_runs(emitted: _Emitted):
    """The hold applies while any work the previous refusal was for still runs, even if other work came and went.

    The first refusal is for `a` and `b`. `b` then finishes and `c` starts, so the second refusal is for `a` and `c`:
    `a` is still pending from the first, so the request after it waits for `a`'s result.
    """
    seen: list[list[str]] = []
    b_done = asyncio.Event()

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_user_texts(messages))
        if len(seen) == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='start_a', args={}), ToolCallPart(tool_name='start_b', args={})]
            )
        if len(seen) == 2:
            b_done.set()
            return _answer(2)
        if len(seen) == 3:
            return ModelResponse(parts=[ToolCallPart(tool_name='start_c', args={}), *_answer(3).parts])
        return _answer(len(seen))

    agent = Agent(FunctionModel(model_fn), output_type=ToolOutput(str))

    @agent.tool
    async def start_a(ctx: RunContext) -> str:
        async def a() -> None:
            await emitted.until('draining')
            ctx.enqueue('result')

        ctx.in_flight.start(a, kind='test', name='a', id='a')
        return 'started'

    @agent.tool
    async def start_b(ctx: RunContext) -> str:
        ctx.in_flight.start(b_done.wait, kind='test', name='b', id='b')
        return 'started'

    @agent.tool
    async def start_c(ctx: RunContext) -> str:
        ctx.in_flight.start(partial(emitted.until, 'draining'), kind='test', name='c', id='c')
        return 'started'

    result = await agent.run('go')

    assert result.output == 'answer 4'
    # The request after the second refusal waited for `a`'s result instead of going out at once.
    assert seen == [['go'], ['go'], ['go'], ['go', 'result']]


async def test_a_refusal_for_only_new_work_sends_the_next_request_at_once(emitted: _Emitted):
    """A second refusal in a row doesn't hold the next request when the work the first was for has settled.

    The first refusal is for `a`, which settles before the second response. The second refusal is for `c`, started
    since, so the request after it goes out at once. Only the third refusal, again for `c`, holds the request.
    """
    seen: list[list[str]] = []
    drains_before_request: list[int] = []
    a_done = asyncio.Event()

    async def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_user_texts(messages))
        drains_before_request.append(emitted.phases.count('draining'))
        if len(seen) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start_a', args={}), *_answer(1).parts])
        if len(seen) == 2:
            a_done.set()
            await emitted.until('settled')
            return ModelResponse(parts=[ToolCallPart(tool_name='start_c', args={}), *_answer(2).parts])
        return _answer(len(seen))

    agent = Agent(FunctionModel(model_fn), output_type=ToolOutput(str))

    @agent.tool
    async def start_a(ctx: RunContext) -> str:
        ctx.in_flight.start(a_done.wait, kind='test', name='a', id='a')
        return 'started'

    @agent.tool
    async def start_c(ctx: RunContext) -> str:
        async def c() -> None:
            await emitted.until('draining')
            ctx.enqueue('result')

        ctx.in_flight.start(c, kind='test', name='c', id='c')
        return 'started'

    result = await agent.run('go')

    assert result.output == 'answer 4'
    # The third request went out without waiting; only the one after the third refusal waited for `c`'s result.
    assert drains_before_request == [0, 0, 0, 1]
    assert seen == [['go'], ['go'], ['go'], ['go', 'result']]


async def test_a_capability_that_recorded_the_run_before_the_refusal_keeps_the_output():
    """A durability capability can keep an output its engine recorded as accepted, even behind a wrapper."""

    class RecordedBefore(AbstractCapability[object]):
        async def _refuses_output_while_pending(self, ctx: RunContext[object]) -> bool:
            return False

    calls = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='note', args={}), *_answer(1).parts])
        return _answer(calls)

    agent = Agent(
        FunctionModel(model_fn), output_type=ToolOutput(str), capabilities=[WrapperCapability(RecordedBefore())]
    )

    @agent.tool
    async def note(ctx: RunContext) -> str:
        ctx.enqueue('please also check x')
        return 'noted'

    result = await agent.run('go')

    # Accepted, then the end-of-run drain sends the content in another request, as before the refusal.
    assert result.output == 'answer 2'
    assert [part.outcome for part in _output_returns(result.all_messages())] == ['success', 'success']


async def test_run_stream_doesnt_commit_an_output_while_work_runs(emitted: _Emitted):
    """`run_stream()` checks before it commits a streamed output, so the output is refused as in `run()`."""
    calls = 0

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        nonlocal calls
        calls += 1
        if calls == 1:
            yield {0: DeltaToolCall(name='start', json_args='{}')}
        else:
            yield {0: DeltaToolCall(name='final_result', json_args=f'{{"response": "answer {calls}"}}')}

    agent = Agent(FunctionModel(stream_function=stream_fn), output_type=ToolOutput(str))

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def work() -> None:
            await emitted.until('draining')
            ctx.enqueue('result')

        ctx.in_flight.start(work, kind='test', name='work', id='work')
        return 'started'

    async with agent.run_stream('go') as result:
        assert await result.get_output() == 'answer 4'

    assert 'result' in _user_texts(result.all_messages())


async def test_run_stream_doesnt_commit_an_output_while_content_is_queued():
    """`run_stream()` doesn't commit a streamed output while content is queued for the model, `'when_idle'` included."""
    seen: list[list[str]] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        seen.append(_user_texts(messages))
        if len(seen) == 1:
            yield {0: DeltaToolCall(name='note', json_args='{}')}
        else:
            yield {0: DeltaToolCall(name='final_result', json_args=f'{{"response": "answer {len(seen)}"}}')}

    agent = Agent(FunctionModel(stream_function=stream_fn), output_type=ToolOutput(str))

    @agent.tool
    async def note(ctx: RunContext) -> str:
        ctx.enqueue('please also check x', priority='when_idle')
        return 'noted'

    async with agent.run_stream('go') as result:
        assert await result.get_output() == 'answer 3'

    assert seen == [['go'], ['go'], ['go', 'please also check x']]


async def test_run_stream_waits_for_work_but_doesnt_deliver_its_result(emitted: _Emitted):
    """`run_stream()` waits once its output has been consumed, but the output was already streamed, so the result goes nowhere."""
    handles: dict[str, InFlightWork[None]] = {}
    # `TestModel` calls the tool, then streams its answer.
    agent = Agent(TestModel(custom_output_text='final answer'))

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def work() -> None:
            await emitted.until('draining')
            ctx.enqueue('late result')

        handles['work'] = ctx.in_flight.start(work, kind='test', name='work', id='work')
        return 'started'

    async with agent.run_stream('go') as result:
        assert await result.get_output() == 'final answer'

    assert handles['work'].state == 'succeeded'
    assert 'late result' not in _user_texts(result.all_messages())
    assert emitted.phases == ['started', 'draining', 'drained', 'settled']


async def test_deferred_pause_waits_for_all_work_and_records_its_results(emitted: _Emitted):
    """A pause waits for every piece of `'drain'` work, records what it queued after the paused step, and stands."""
    model_calls = 0
    handles: dict[str, InFlightWork[None]] = {}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal model_calls
        model_calls += 1
        return ModelResponse(
            parts=[
                ToolCallPart(tool_name='start', args={'name': 'a'}),
                ToolCallPart(tool_name='start', args={'name': 'b'}),
                ToolCallPart(tool_name='needs_approval', args={}),
            ]
        )

    agent = Agent(FunctionModel(model_fn), output_type=[str, DeferredToolRequests])

    @agent.tool
    async def start(ctx: RunContext, name: str) -> str:
        async def work() -> None:
            await emitted.until('draining')
            if name == 'b':
                # Still running after `a` has settled, so the pause has to keep waiting.
                await handles['a'].wait()
            ctx.enqueue(f'result {name}')

        handles[name] = ctx.in_flight.start(work, kind='test', name=name, id=name)
        return 'started'

    @agent.tool_plain
    def needs_approval() -> str:
        raise ApprovalRequired

    result = await agent.run('go')

    assert isinstance(result.output, DeferredToolRequests)
    assert model_calls == 1
    messages = result.all_messages()
    assert len(messages) == 5
    assert _user_texts(messages) == ['go', 'result a', 'result b']
    assert emitted.phases == ['started', 'started', 'draining', 'settled', 'settled', 'drained']


async def test_drained_event_lists_work_started_while_waiting(emitted: _Emitted):
    """Draining work started while the run waits is waited for too, and the `'drained'` event lists it."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[ToolCallPart(tool_name='start', args={}), ToolCallPart(tool_name='needs_approval', args={})]
        )

    agent = Agent(FunctionModel(model_fn), output_type=[str, DeferredToolRequests])

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def follow_up() -> None:
            ctx.enqueue('follow-up result')

        async def work() -> None:
            await emitted.until('draining')
            ctx.in_flight.start(follow_up, kind='test', name='b', id='b')

        ctx.in_flight.start(work, kind='test', name='a', id='a')
        return 'started'

    @agent.tool_plain
    def needs_approval() -> str:
        raise ApprovalRequired

    result = await agent.run('go')

    assert isinstance(result.output, DeferredToolRequests)
    assert 'follow-up result' in _user_texts(result.all_messages())
    assert emitted.events[-1] == InFlightWorkEvent(
        phase='drained', work=(_snapshot('a', 'succeeded'), _snapshot('b', 'succeeded')), live=0
    )


class _PendingFunctionModel(FunctionModel):
    """A `FunctionModel` whose suspended responses are jobs to check on later, as a batch or background request is."""

    def continuation_delay(self, response: ModelResponse) -> float | None:
        return 0.0 if response.state == 'suspended' else None


async def test_pending_model_response_pause_waits_for_all_work(emitted: _Emitted):
    """Ending with a `PendingModelResponse`, the run waits for all `'drain'` work, as at a deferred tool pause."""
    handles: dict[str, InFlightWork[None]] = {}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name='start', args={'name': 'a'}),
                    ToolCallPart(tool_name='start', args={'name': 'b'}),
                ]
            )
        return ModelResponse(parts=[], state='suspended', provider_response_id='job')

    agent = Agent(_PendingFunctionModel(model_fn), output_type=[str, PendingModelResponse])

    @agent.tool
    async def start(ctx: RunContext, name: str) -> str:
        async def work() -> None:
            await emitted.until('draining')
            if name == 'b':
                # Still running after `a` has settled, so the pause has to keep waiting.
                await handles['a'].wait()
            ctx.enqueue(f'result {name}')

        handles[name] = ctx.in_flight.start(work, kind='test', name=name, id=name)
        return 'started'

    result = await agent.run('go')

    # What the run does with the queued results after this pause changes with #13054, so only the wait is checked.
    assert isinstance(result.output, PendingModelResponse)
    assert {name: work.state for name, work in handles.items()} == {'a': 'succeeded', 'b': 'succeeded'}
    assert emitted.phases[:6] == ['started', 'started', 'draining', 'settled', 'settled', 'drained']
    assert emitted.events[2] == InFlightWorkEvent(
        phase='draining', work=(_snapshot('a', 'running'), _snapshot('b', 'running')), live=2
    )


async def test_cancelling_the_run_cancels_all_but_detached_work(emitted: _Emitted):
    """Cancelling the run, here while it waits to end, cancels its work, except work built to outlive it."""
    handles: dict[str, InFlightWork[None]] = {}
    cancelled: list[str] = []
    contexts: list[RunContext] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def forever() -> None:
            await asyncio.Event().wait()

        async def cancel_the_run() -> None:
            await emitted.until('draining')
            ctx.cancel()
            await asyncio.Event().wait()

        contexts.append(ctx)
        handles['drain'] = ctx.in_flight.start(forever, kind='test', name='drain', id='drain')
        handles['cancel'] = ctx.in_flight.start(
            cancel_the_run, kind='test', name='cancel', id='cancel', on_end='cancel'
        )
        handles['job'] = ctx.in_flight.register(
            kind='test', name='job', id='job', on_end='drain', cancel=lambda: cancelled.append('job')
        )
        # Registered work lives elsewhere, so it's detached unless it says otherwise.
        handles['server'] = ctx.in_flight.register(
            kind='test', name='server', id='server', cancel=lambda: cancelled.append('server')
        )
        return 'started'

    with pytest.raises(RunCancelled):
        await agent.run('go')

    assert {name: work.state for name, work in handles.items()} == {
        'drain': 'cancelled',
        'cancel': 'cancelled',
        'job': 'cancelled',
        'server': 'running',
    }
    assert cancelled == ['job']

    # The registry has closed, but detached work can still be settled.
    registry = contexts[0].in_flight
    with pytest.raises(
        UserError, match=r'`ctx.in_flight.register\(\)` is not available because the agent run has ended'
    ):
        registry.register(kind='test', name='late', id='late')
    registry.settle(handles['server'])
    assert handles['server'].state == 'succeeded'
    # Nothing streams events once the run has ended, so none were emitted after the wait started.
    assert emitted.phases == ['started', 'started', 'started', 'started', 'draining']


async def test_a_failing_cancel_callback_doesnt_keep_other_work_running():
    """The run still cancels and waits for all its work when a registered work's `cancel` callback raises, then raises its error."""
    handles: dict[str, InFlightWork[None] | InFlightWork[bool]] = {}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model_fn))

    def fail_to_cancel() -> None:
        raise RuntimeError('process already gone')

    @agent.tool
    async def start(ctx: RunContext) -> str:
        # Registered first, so the run cancels it before the started work.
        handles['job'] = ctx.in_flight.register(
            kind='test', name='job', id='job', on_end='cancel', cancel=fail_to_cancel
        )
        handles['task'] = ctx.in_flight.start(
            asyncio.Event().wait, kind='test', name='task', id='task', on_end='cancel'
        )
        return 'started'

    with no_leaked_tasks(), pytest.raises(RuntimeError, match='process already gone'):
        await agent.run('go')

    assert handles['job'].state == 'cancelled'
    assert handles['task'].state == 'cancelled'


async def test_a_failing_cancel_callback_doesnt_replace_the_runs_own_error():
    """When the run fails anyway, the caller gets its error, not the one a `cancel` callback raised while it ended."""
    handles: dict[str, InFlightWork[None]] = {}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])

    agent = Agent(FunctionModel(model_fn))

    def fail_to_cancel() -> None:
        raise RuntimeError('process already gone')

    @agent.tool
    async def start(ctx: RunContext) -> str:
        handles['job'] = ctx.in_flight.register(
            kind='test', name='job', id='job', on_end='cancel', cancel=fail_to_cancel
        )
        raise ValueError('the run fails')

    with pytest.raises(ValueError, match='the run fails') as error:
        await agent.run('go')

    assert handles['job'].state == 'cancelled'
    # Not raised, but in the run's error's notes, so its traceback still shows it.
    assert "Cancelling in-flight work also failed: RuntimeError('process already gone')" in error.value.__notes__


async def test_a_failing_cancel_callback_is_noted_on_the_runs_cancellation():
    """A cancelled run raises its cancellation, with what a `cancel` callback raised as it ended in the notes."""
    scope = anyio.CancelScope()
    cancelled: list[BaseException] = []

    async def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        scope.cancel()
        await anyio.lowlevel.checkpoint()
        raise NotImplementedError  # pragma: no cover

    agent = Agent(FunctionModel(model_fn))

    def fail_to_cancel() -> None:
        raise RuntimeError('process already gone')

    @agent.tool
    async def start(ctx: RunContext) -> str:
        ctx.in_flight.register(kind='test', name='job', id='job', on_end='cancel', cancel=fail_to_cancel)
        return 'started'

    with scope:
        try:
            await agent.run('go')
        except anyio.get_cancelled_exc_class() as error:
            cancelled.append(error)
            raise

    assert scope.cancelled_caught
    assert cancelled[0].__notes__ == ["Cancelling in-flight work also failed: RuntimeError('process already gone')"]


async def test_a_failing_cancel_callback_is_noted_on_the_error_of_a_run_that_fails_while_it_starts():
    """A run that fails in `before_run`, before its toolset is entered, still cancels the work it started then.

    The run's own error is what it raises, with what the work's `cancel` callback raised in its notes.
    """

    def fail_to_cancel() -> None:
        raise RuntimeError('process already gone')

    @dataclass
    class _StartsThenFails(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            ctx.in_flight.register(kind='test', name='job', id='job', on_end='cancel', cancel=fail_to_cancel)
            raise ValueError('setup failed')

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise NotImplementedError  # pragma: no cover

    agent = Agent(FunctionModel(model_fn), capabilities=[_StartsThenFails()], deps_type=type(None))

    with pytest.raises(ValueError, match='setup failed') as error:
        await agent.run('go')

    assert error.value.__notes__ == ["Cancelling in-flight work also failed: RuntimeError('process already gone')"]


async def test_a_cancellation_while_an_abandoned_run_stops_its_work_is_not_replaced_by_a_failing_on_deactivate():
    """A run left by a `break` has no error of its own. A cancellation landing while it waits for its work to stop, as
    an enclosing `asyncio.timeout` can, is what it leaves with: what `on_deactivate` raised goes in its notes."""
    started = asyncio.Event()
    driver: list[asyncio.Task[None]] = []
    cancelled: list[BaseException] = []

    @dataclass
    class _Leasing(AbstractCapability[None]):
        async def on_activate(self, ctx: RunContext[None]) -> None:
            async def uses_the_lease() -> None:
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    # The run waits for this work to stop, so the cancellation lands in that wait.
                    driver[0].cancel()

            ctx.in_flight.start(uses_the_lease, kind='test', name='lease', id='lease', on_end='cancel')

        async def on_deactivate(self, ctx: RunContext[None]) -> None:
            raise RuntimeError('cannot release the lease')

    async def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await started.wait()
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model_fn), capabilities=[_Leasing()], deps_type=type(None))

    async def abandon() -> None:
        try:
            async with agent.iter('go') as run:
                async for node in run:
                    if Agent.is_call_tools_node(node):
                        break
        except asyncio.CancelledError as error:
            cancelled.append(error)
            raise

    task = asyncio.create_task(abandon())
    driver.append(task)
    with pytest.raises(asyncio.CancelledError):
        await task

    assert cancelled[0].__notes__ == [
        "Deactivating the capabilities also failed: RuntimeError('cannot release the lease')"
    ]


async def test_work_failing_at_a_step_boundary_ends_the_run():
    """An error raised by started work ends the run at the next step boundary, as a failing tool would."""
    model_called = asyncio.Event()
    work: InFlightWork[None] | None = None

    async def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        model_called.set()
        assert work is not None
        with pytest.raises(ValueError, match='boom'):
            await work.result()
        return ModelResponse(parts=[TextPart('not handled')])

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    async def start(ctx: RunContext) -> str:
        nonlocal work

        async def fail() -> None:
            await model_called.wait()
            raise ValueError('boom')

        work = ctx.in_flight.start(fail, kind='test', name='fail', id='fail')
        return 'started'

    with pytest.raises(ValueError, match='boom'):
        await agent.run('go')
    assert work is not None
    assert work.state == 'failed'


async def test_work_failing_while_the_run_waits_ends_the_run(emitted: _Emitted):
    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def fail() -> None:
            await emitted.until('draining')
            raise ValueError('boom')

        ctx.in_flight.start(fail, kind='test', name='fail', id='fail')
        return 'started'

    with pytest.raises(ValueError, match='boom'):
        await agent.run('go')
    assert emitted.phases == ['started', 'draining', 'settled']


@pytest.mark.skipif(not otel_sdk_installed(), reason='opentelemetry-sdk not installed')
async def test_drain_span_records_a_failure_without_content(emitted: _Emitted):
    """With content capture off, the `in_flight drain` span keeps the failed work's error type, not its message."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[
            Instrumentation(settings=InstrumentationSettings(include_content=False, tracer_provider=provider))
        ],
    )

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def fail() -> None:
            await emitted.until('draining')
            raise ValueError('secret result')

        ctx.in_flight.start(fail, kind='test', name='fail', id='fail')
        return 'started'

    with pytest.raises(ValueError, match='secret result'):
        await agent.run('go')

    [span] = [span for span in exporter.get_finished_spans() if span.name == 'in_flight drain']
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is None
    assert [(event.name, dict(event.attributes or {})) for event in span.events] == [
        ('exception', {'exception.type': 'ValueError', 'exception.escaped': 'False'})
    ]


async def test_registered_work_handles_and_waiting_for_idle():
    """Registered work settles when its producer says so, an error it settles with doesn't end the run, and detached work isn't waited for."""
    handles: dict[str, InFlightWork[None]] = {}
    registries: list[InFlightRegistry] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='use_registry', args={})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    async def use_registry(ctx: RunContext) -> str:
        registry = ctx.in_flight
        registries.append(registry)
        job = registry.register(kind='job', name='job', id='job', on_end='drain')
        handles['server'] = registry.register(kind='job', name='server', id='server')
        assert handles['server'].on_end == 'detach'

        async def finish_job() -> int:
            registry.settle(job)
            return 42

        answer = registry.start(finish_job, kind='other', name='answer', id='answer')
        assert [work.id for work in registry.live(kind='job')] == ['job', 'server']
        await registry.wait_idle(kind='job')
        assert job.state == 'succeeded'
        await job.result()
        assert await answer.result() == 42
        answer.cancel()
        assert answer.state == 'succeeded'
        assert [work.id for work in registry.live()] == ['server']

        failing = registry.register(kind='other', name='failing', id='failing')
        registry.settle(failing, error=RuntimeError('job failed'))
        assert failing.state == 'failed'
        with pytest.raises(RuntimeError, match='job failed'):
            await failing.result()

        untracked = registry.register(kind='other', name='untracked', id='untracked')
        with pytest.raises(UserError, match=r'`ctx\.in_flight\.settle\(\)` must be called from the event loop'):
            await anyio.to_thread.run_sync(registry.settle, untracked)
        with pytest.raises(UserError, match=r'`ctx\.in_flight\.live\(\)` must be called from the event loop'):
            await anyio.to_thread.run_sync(registry.live)

        async def register_on_another_loop() -> None:
            registry.register(kind='other', name='foreign', id='foreign')

        # An event loop a sync tool might start in its worker thread isn't the one running the agent.
        with pytest.raises(UserError, match=r'`ctx\.in_flight\.register\(\)` must be called from the event loop'):
            await anyio.to_thread.run_sync(asyncio.run, register_on_another_loop())
        untracked.cancel()
        # Settling work that has already settled does nothing.
        registry.settle(untracked)
        assert untracked.state == 'cancelled'
        with pytest.raises(asyncio.CancelledError):
            await untracked.result()

        running = asyncio.Event()

        async def forever() -> None:
            running.set()
            await asyncio.Event().wait()

        slow = registry.start(forever, kind='other', name='slow', id='slow', on_end='cancel')
        with pytest.raises(UserError, match=r"In-flight work 'slow' was started with `start\(\)`"):
            registry.settle(slow)
        await asyncio.wait_for(running.wait(), READINESS_WAIT_TIMEOUT)
        slow.cancel()
        await slow.wait()
        assert slow.state == 'cancelled'

        with pytest.raises(UserError, match="In-flight work 'server' is already running in this run"):
            registry.register(kind='job', name='server', id='server')
        with pytest.raises(UserError, match='takes `on_end` of `drain` or `cancel`'):
            registry.start(
                forever,
                kind='other',
                name='detached',
                id='detached',
                on_end='detach',  # pyright: ignore[reportArgumentType]
            )
        return 'checked'

    result = await agent.run('go')

    assert result.output == 'done'
    assert handles['server'].state == 'running'

    async def settle_on_another_loop() -> None:
        registries[0].settle(handles['server'])

    # Detached work outlives the run, so once the run has ended it can settle from wherever its resource finishes.
    await anyio.to_thread.run_sync(asyncio.run, settle_on_another_loop())
    assert handles['server'].state == 'succeeded'


async def test_settling_work_the_ending_run_still_stops_off_the_loop_raises():
    """As the run ends, it stops its `'cancel'` and `'drain'` work on its loop, so only `'detach'` work settles from anywhere."""
    handles: dict[str, InFlightWork[None]] = {}
    registries: list[InFlightRegistry] = []
    errors: list[UserError] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='use_registry', args={})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model_fn))

    async def settle_on_another_loop() -> None:
        registries[0].settle(handles['job'])

    def report_job_done() -> None:
        try:
            asyncio.run(settle_on_another_loop())
        except UserError as error:
            errors.append(error)

    def stop_server() -> None:
        # Stopping the server finishes the job it ran, which reports that from its own thread.
        thread = threading.Thread(target=report_job_done)
        thread.start()
        thread.join()

    @agent.tool
    async def use_registry(ctx: RunContext) -> str:
        registries.append(ctx.in_flight)
        handles['server'] = ctx.in_flight.register(
            kind='job', name='server', id='server', on_end='cancel', cancel=stop_server
        )
        handles['job'] = ctx.in_flight.register(kind='job', name='job', id='job', on_end='cancel')
        return 'registered'

    result = await agent.run('go')

    assert result.output == 'done'
    assert [str(error) for error in errors] == [
        '`ctx.in_flight.settle()` must be called from the event loop running the agent, such as from an async tool '
        'or a capability hook.'
    ]
    assert handles['job'].state == 'cancelled'


@pytest.mark.parametrize('method', ['start', 'register'])
async def test_adding_work_off_the_event_loop_raises(method: str):
    """A sync tool runs in a worker thread, where the registry's bookkeeping isn't safe to touch."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(tool_name='add_in_thread', args={})])

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def add_in_thread(ctx: RunContext) -> None:
        if method == 'start':
            ctx.in_flight.start(lambda: asyncio.sleep(0), kind='test', name='work', id='work')
        else:
            ctx.in_flight.register(kind='test', name='work', id='work')

    with pytest.raises(UserError, match=rf'`ctx\.in_flight\.{method}\(\)` must be called from the event loop'):
        await agent.run('go')


@pytest.mark.parametrize('anyio_backend', ['trio'])
async def test_adding_work_requires_asyncio():
    """The registry's tasks and events are asyncio's, so another backend gets an error that says so."""
    registry = InFlightRegistry([])
    with pytest.raises(UserError, match=r'`ctx\.in_flight\.register\(\)` requires the asyncio event loop'):
        registry.register(kind='test', name='work', id='work')


async def test_concurrent_runs_track_their_own_work():
    barrier = asyncio.Barrier(2)
    live: dict[str, list[str]] = {}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model_fn), deps_type=str)

    @agent.tool
    async def start(ctx: RunContext[str]) -> str:
        ctx.in_flight.start(asyncio.Event().wait, kind='test', name=ctx.deps, id=ctx.deps, on_end='cancel')
        # Both runs have started their work before either lists its own.
        await asyncio.wait_for(barrier.wait(), READINESS_WAIT_TIMEOUT)
        live[ctx.deps] = [work.id for work in ctx.in_flight.live()]
        return 'started'

    # Each run cancels and waits for the work it started before it returns.
    with no_leaked_tasks():
        await asyncio.gather(agent.run('go', deps='one'), agent.run('go', deps='two'))

    assert live == {'one': ['one'], 'two': ['two']}


async def test_events_reach_the_event_stream():
    """Work starting during a step is reported in that step's event stream."""
    # `TestModel` calls the tool, then answers; unlike a plain `FunctionModel`, it streams.
    agent = Agent(TestModel())

    @agent.tool
    async def start(ctx: RunContext) -> str:
        ctx.in_flight.start(asyncio.Event().wait, kind='test', name='work', id='work', on_end='cancel')
        return 'started'

    async with agent.run_stream_events('go') as stream:
        events = [event async for event in stream if isinstance(event, InFlightWorkEvent)]

    assert events == [
        InFlightWorkEvent(
            phase='started',
            work=(
                InFlightWorkSnapshot(
                    id='work', kind='test', name='work', on_end='cancel', durable=False, state='running'
                ),
            ),
            live=1,
        )
    ]


def test_in_flight_needs_a_run_outside_durable_units():
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    with pytest.raises(UserError, match=r'`ctx\.in_flight` is only available during an agent run'):
        _ = ctx.in_flight

    in_activity = RunContext(
        deps=None, model=TestModel(), usage=RunUsage(), pending_messages=EnqueueGuard('activity', 'workflow')
    )
    with pytest.raises(
        UserError,
        match=r'`ctx.in_flight` is not supported inside a durable activity: .* so work it started or registered '
        r'would be lost\.$',
    ):
        _ = in_activity.in_flight


@dataclass
class _EngineWaiter(ExternalEventWaiter):
    """Stands in for a durable engine that keeps the run's tasks running while it waits: it asks, then lets `on_asked` run."""

    on_asked: Callable[[], None] = lambda: None
    asked: int = 0

    async def wait(
        self, name: str, *, ask: Callable[[str], Awaitable[JsonValue]], timeout: timedelta | None
    ) -> JsonValue:
        self.asked += 1
        answer = await ask('token')
        self.on_asked()
        return answer


def _start_then_delete_then_report(seen: list[list[str]]) -> FunctionModel:
    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_user_texts(messages))
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        if len(messages) == 3:
            return ModelResponse(parts=[ToolCallPart(tool_name='delete', args={})])
        return ModelResponse(parts=[TextPart('done')])

    return FunctionModel(model_fn)


def _approve_all(ctx: RunContext, requests: DeferredToolRequests, token: str) -> DeferredToolResults:
    return requests.build_results(approve_all=True)


async def test_a_durable_wait_cancels_cancel_work_and_goes_on_without_waiting_for_drain_work():
    """At a wait the engine records, `'cancel'` work is cancelled first, and `'drain'` work runs on past the wait.

    The run goes on once the wait has its answer, so the approved call runs while the `'drain'` work is still running,
    and the work's result reaches a later request.
    """
    seen: list[list[str]] = []
    handles: dict[str, InFlightWork[None] | InFlightWork[bool]] = {}
    approved = asyncio.Event()
    states_when_asked: dict[str, InFlightWorkState] = {}
    states_when_approved: dict[str, InFlightWorkState] = {}
    asked = asyncio.Event()

    def on_asked() -> None:
        states_when_asked.update({name: work.state for name, work in handles.items()})
        asked.set()

    agent = Agent(
        _start_then_delete_then_report(seen),
        capabilities=[HandleDeferredToolCalls(_approve_all, timeout=timedelta(minutes=1))],
    )

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def report() -> None:
            # Still running when the approved call runs: it finishes only after that call.
            await asked.wait()
            await approved.wait()
            ctx.enqueue('background result')

        handles['cancel'] = ctx.in_flight.start(
            asyncio.Event().wait, kind='test', name='cancel', id='cancel', on_end='cancel'
        )
        handles['drain'] = ctx.in_flight.start(report, kind='test', name='drain', id='drain')
        return 'started'

    @agent.tool_plain(requires_approval=True)
    async def delete() -> str:
        states_when_approved.update({name: work.state for name, work in handles.items()})
        approved.set()
        return 'deleted'

    with no_leaked_tasks(), external_event_scope(_EngineWaiter(on_asked=on_asked)):
        result = await agent.run('go')

    assert result.output == 'done'
    assert states_when_asked == {'cancel': 'cancelled', 'drain': 'running'}
    assert states_when_approved == {'cancel': 'cancelled', 'drain': 'running'}
    assert seen == snapshot([['go'], ['go'], ['go', 'background result']])


@pytest.mark.parametrize('recorded_before', [True, False])
async def test_a_run_recorded_before_the_change_still_waits_for_drain_work_after_a_durable_wait(
    recorded_before: bool, monkeypatch: pytest.MonkeyPatch
):
    """Replaying a run its engine recorded before the change, the wait goes on only once `'drain'` work has finished.

    A new run goes on without it, so the approved call runs first.
    """
    patches: list[str] = []

    async def patched(ctx: RunContext[None], patch_id: str) -> bool:
        patches.append(patch_id)
        return not recorded_before

    monkeypatch.setattr(_patches, 'replay_patched', patched)
    order: list[str] = []
    asked = asyncio.Event()
    release = asyncio.Event()

    agent = Agent(
        _start_then_delete_then_report([]),
        capabilities=[HandleDeferredToolCalls(_approve_all, timeout=timedelta(minutes=1))],
    )

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def report() -> None:
            await release.wait()
            order.append('drain work finished')

        async def release_later() -> None:
            # Many turns of the event loop after the approver answered: the approved call runs within them, unless
            # the wait holds it back for this work.
            await asked.wait()
            for _ in range(50):
                await anyio.lowlevel.checkpoint()
            release.set()

        ctx.in_flight.start(report, kind='test', name='drain', id='drain')
        # `'drain'` work too: the wait cancels `'cancel'` work, which would leave the report waiting forever.
        ctx.in_flight.start(release_later, kind='test', name='release', id='release')
        return 'started'

    @agent.tool_plain(requires_approval=True)
    async def delete() -> str:
        order.append('approved call ran')
        return 'deleted'

    with no_leaked_tasks(), external_event_scope(_EngineWaiter(on_asked=asked.set)):
        result = await agent.run('go')

    assert result.output == 'done'
    assert patches == ['pydantic_ai.in_flight.no_drain_after_durable_wait']
    if recorded_before:
        assert order == ['drain work finished', 'approved call ran']
    else:
        assert order == ['approved call ran', 'drain work finished']


async def test_drain_work_waiting_on_an_approved_call_lets_the_run_finish():
    """Background work that waits for what an approval-gated call does doesn't hold that call back.

    A watcher started next to an approval-gated deploy waits for the deploy. If the wait held the approved call back
    until the watcher finished, neither could ever finish.
    """
    seen: list[list[str]] = []
    deployed = asyncio.Event()

    agent = Agent(
        _start_then_delete_then_report(seen),
        capabilities=[HandleDeferredToolCalls(_approve_all, timeout=timedelta(minutes=1))],
    )

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def watch() -> None:
            await deployed.wait()
            ctx.enqueue('deploy is live')

        ctx.in_flight.start(watch, kind='test', name='watch', id='watch')
        return 'watching'

    @agent.tool_plain(requires_approval=True)
    async def delete() -> str:
        deployed.set()
        return 'deployed'

    with no_leaked_tasks(), external_event_scope(_EngineWaiter()):
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            result = await agent.run('go')

    assert result.output == 'done'
    assert 'deploy is live' in seen[-1]


@pytest.mark.parametrize('ending', ['error', 'cancelled', 'abandoned'])
async def test_a_run_that_does_not_finish_stops_its_work_before_the_capabilities_wrap_run_unwinds(
    ending: Literal['error', 'cancelled', 'abandoned'],
):
    """An outer `wrap_run` that releases what in-flight work uses does so only once that work has stopped.

    That holds for a run that fails, one that's cancelled, and one abandoned with a `break` out of iterating it.
    """
    handles: dict[str, InFlightWork[bool]] = {}
    states_at_unwind: list[InFlightWorkState] = []

    class ReleasesResources(AbstractCapability[None]):
        async def wrap_run(self, ctx: RunContext[None], *, handler: WrapRunHandler) -> AgentRunResult[object]:
            try:
                return await handler()
            finally:
                states_at_unwind.append(handles['work'].state)

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return ModelResponse(parts=[ToolCallPart(tool_name='fail', args={})])

    agent = Agent(FunctionModel(model_fn), deps_type=type(None), capabilities=[ReleasesResources()])

    @agent.tool
    async def start(ctx: RunContext) -> str:
        handles['work'] = ctx.in_flight.start(asyncio.Event().wait, kind='test', name='work', id='work')
        return 'started'

    @agent.tool_plain
    async def fail() -> str:
        if ending == 'cancelled':
            raise asyncio.CancelledError
        raise RuntimeError('tool broke')

    with no_leaked_tasks():
        if ending == 'abandoned':
            async with agent.iter('go') as run:
                async for _ in run:
                    if 'work' in handles:
                        break
        else:
            with pytest.raises(asyncio.CancelledError if ending == 'cancelled' else RuntimeError):
                await agent.run('go')

    assert states_at_unwind == ['cancelled']


async def test_a_failing_cancel_callback_at_a_durable_wait_fails_the_run_without_asking():
    """The run's other `'cancel'` work is still cancelled, and the error is raised before the engine is asked."""
    handles: dict[str, InFlightWork[None] | InFlightWork[bool]] = {}
    waiter = _EngineWaiter()

    def fail_to_cancel() -> None:
        raise RuntimeError('process already gone')

    agent = Agent(
        _start_then_delete_then_report([]),
        capabilities=[HandleDeferredToolCalls(_approve_all, timeout=timedelta(minutes=1))],
    )

    @agent.tool
    async def start(ctx: RunContext) -> str:
        handles['job'] = ctx.in_flight.register(
            kind='test', name='job', id='job', on_end='cancel', cancel=fail_to_cancel
        )
        handles['task'] = ctx.in_flight.start(
            asyncio.Event().wait, kind='test', name='task', id='task', on_end='cancel'
        )
        return 'started'

    @agent.tool_plain(requires_approval=True)
    def delete() -> str:
        return 'deleted'  # pragma: no cover

    with no_leaked_tasks(), external_event_scope(waiter), pytest.raises(RuntimeError, match='process already gone'):
        await agent.run('go')

    assert waiter.asked == 0
    assert handles['job'].state == 'cancelled'
    assert handles['task'].state == 'cancelled'


@dataclass
class _RefusingWaiter(ExternalEventWaiter):
    """Stands in for an engine that refuses the wait: it asks, then raises."""

    on_ask: Callable[[], None]

    async def wait(
        self, name: str, *, ask: Callable[[str], Awaitable[JsonValue]], timeout: timedelta | None
    ) -> JsonValue:
        self.on_ask()
        await ask('token')
        raise UserError('waits are not supported here')


@pytest.mark.skipif(not otel_sdk_installed(), reason='opentelemetry-sdk not installed')
async def test_a_refused_durable_wait_raises_without_waiting_for_drain_work(emitted: _Emitted):
    """The waiter's error ends the run once `'cancel'` work is cancelled, without waiting for `'drain'` work."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    handles: dict[str, InFlightWork[bool]] = {}
    states_when_asked: dict[str, InFlightWorkState] = {}

    agent = Agent(
        _start_then_delete_then_report([]),
        capabilities=[
            HandleDeferredToolCalls(_approve_all, timeout=timedelta(minutes=1)),
            Instrumentation(settings=InstrumentationSettings(tracer_provider=provider)),
        ],
    )

    @agent.tool
    async def start(ctx: RunContext) -> str:
        handles['cancel'] = ctx.in_flight.start(
            asyncio.Event().wait, kind='test', name='cancel', id='cancel', on_end='cancel'
        )
        handles['drain'] = ctx.in_flight.start(asyncio.Event().wait, kind='test', name='drain', id='drain')
        return 'started'

    @agent.tool_plain(requires_approval=True)
    def delete() -> str:
        return 'deleted'  # pragma: no cover

    def on_ask() -> None:
        states_when_asked.update({name: work.state for name, work in handles.items()})

    with (
        no_leaked_tasks(),
        external_event_scope(_RefusingWaiter(on_ask)),
        pytest.raises(UserError, match='waits are not supported here'),
    ):
        # The drain work never finishes, so only a regression that waits for it reaches the timeout.
        await asyncio.wait_for(agent.run('go'), READINESS_WAIT_TIMEOUT)

    assert states_when_asked == {'cancel': 'cancelled', 'drain': 'running'}
    assert handles['drain'].state == 'cancelled'
    assert 'draining' not in emitted.phases and 'drained' not in emitted.phases
    assert not [span for span in exporter.get_finished_spans() if span.name == 'in_flight drain']


async def test_work_that_reaches_a_durable_wait_doesnt_wait_for_itself():
    """Work that asks for approvals itself, here from tasks it starts, reaches the durable wait, which doesn't wait for it."""
    handles: dict[str, InFlightWork[list[DeferredToolResults | None]]] = {}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[HandleDeferredToolCalls(_approve_all, timeout=timedelta(minutes=1))],
    )

    @agent.tool
    async def start(ctx: RunContext) -> str:
        tool_manager = ctx.tool_manager
        assert tool_manager is not None

        async def ask_for_approvals() -> list[DeferredToolResults | None]:
            return await asyncio.gather(
                *(
                    tool_manager.resolve_deferred_tool_calls(
                        DeferredToolRequests(
                            approvals=[ToolCallPart(tool_name='delete', args={}, tool_call_id=call_id)]
                        )
                    )
                    for call_id in ('a', 'b')
                )
            )

        handles['work'] = ctx.in_flight.start(ask_for_approvals, kind='test', name='work', id='work')
        return 'started'

    with no_leaked_tasks(), external_event_scope(_EngineWaiter()):
        await agent.run('go')

    assert [list(results.approvals) if results else None for results in await handles['work'].result()] == [
        ['a'],
        ['b'],
    ]


@dataclass
class _WaiterAnsweringTogether(ExternalEventWaiter):
    """Stands in for a durable engine that answers its waits only once `expected` of them have asked."""

    expected: int
    asked: int = 0
    all_asked: asyncio.Event = field(default_factory=asyncio.Event)

    async def wait(
        self, name: str, *, ask: Callable[[str], Awaitable[JsonValue]], timeout: timedelta | None
    ) -> JsonValue:
        answer = await ask('token')
        self.asked += 1
        if self.asked == self.expected:
            self.all_asked.set()
        await self.all_asked.wait()
        return answer


async def test_sibling_work_in_durable_waits_doesnt_wait_for_each_other():
    """Two pieces of `'drain'` work in durable waits at once: each wait goes on without waiting for the other piece."""
    handles: dict[str, InFlightWork[DeferredToolResults | None]] = {}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[HandleDeferredToolCalls(_approve_all, timeout=timedelta(minutes=1))],
    )

    @agent.tool
    async def start(ctx: RunContext) -> str:
        tool_manager = ctx.tool_manager
        assert tool_manager is not None
        for call_id in ('a', 'b'):
            requests = DeferredToolRequests(approvals=[ToolCallPart(tool_name='delete', args={}, tool_call_id=call_id)])

            async def ask_for_approval(requests: DeferredToolRequests = requests) -> DeferredToolResults | None:
                return await tool_manager.resolve_deferred_tool_calls(requests)

            handles[call_id] = ctx.in_flight.start(ask_for_approval, kind='test', name=call_id, id=call_id)
        return 'started'

    with no_leaked_tasks(), external_event_scope(_WaiterAnsweringTogether(expected=2)):
        await agent.run('go')

    results = {call_id: await handle.result() for call_id, handle in handles.items()}
    assert {call_id: list(result.approvals) if result else None for call_id, result in results.items()} == {
        'a': ['a'],
        'b': ['b'],
    }


async def test_work_waiting_for_work_that_reaches_a_durable_wait_isnt_waited_for_either():
    """Work that started the work that asks for an approval, and waits for it in turn, doesn't hold the wait either."""
    handles: dict[str, InFlightWork[DeferredToolResults | None]] = {}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[HandleDeferredToolCalls(_approve_all, timeout=timedelta(minutes=1))],
    )

    @agent.tool
    async def start(ctx: RunContext) -> str:
        tool_manager = ctx.tool_manager
        assert tool_manager is not None
        requests = DeferredToolRequests(approvals=[ToolCallPart(tool_name='delete', args={}, tool_call_id='call')])

        async def ask_for_approval() -> DeferredToolResults | None:
            return await tool_manager.resolve_deferred_tool_calls(requests)

        async def start_and_wait() -> DeferredToolResults | None:
            return await ctx.in_flight.start(ask_for_approval, kind='test', name='inner', id='inner').result()

        handles['outer'] = ctx.in_flight.start(start_and_wait, kind='test', name='outer', id='outer')
        return 'started'

    with no_leaked_tasks(), external_event_scope(_EngineWaiter()):
        await agent.run('go')

    results = await handles['outer'].result()
    assert results is not None
    assert list(results.approvals) == ['call']


@pytest.mark.skipif(sys.version_info < (3, 12), reason='`asyncio.eager_task_factory` is new in Python 3.12')
async def test_started_work_runs_under_an_eager_task_factory():
    """An eager task factory runs the work's coroutine before `start()` returns, which then tracks it as usual."""
    loop = asyncio.get_running_loop()
    previous = loop.get_task_factory()
    # Looked up by name, as the type checker targets Python 3.11.
    loop.set_task_factory(vars(asyncio)['eager_task_factory'])
    try:
        registry = InFlightRegistry([])

        async def work() -> str:
            # Runs inside `create_task()`, before `start()` has added the work, whose `id` is reserved already.
            with pytest.raises(UserError, match="In-flight work 'work' is already running"):
                registry.start(work, kind='test', name='again', id='work')
            return 'done'

        handle = registry.start(work, kind='test', name='work', id='work')
        assert await handle.result() == 'done'
    finally:
        loop.set_task_factory(previous)
    assert registry.live() == ()


async def test_a_durable_wait_outside_a_run_has_no_work_to_apply():
    async def ask(token: str) -> str:
        return f'answered {token}'

    with external_event_scope(_EngineWaiter()):
        assert await wait_for_external_event('question', ask=ask) == 'answered token'


async def test_durable_flag_reaches_handles_snapshots_and_events(emitted: _Emitted):
    """`durable=True` on started and registered work is reported on the handle, in snapshots and in events."""
    handles: dict[str, InFlightWork[None]] = {}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='start', args={})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    async def start(ctx: RunContext) -> str:
        async def work() -> None:
            ctx.enqueue('result')

        handles['started'] = ctx.in_flight.start(work, kind='test', name='started', id='started', durable=True)
        handles['registered'] = ctx.in_flight.register(kind='test', name='registered', id='registered', durable=True)
        ctx.in_flight.settle(handles['registered'])
        return 'started'

    await agent.run('go')

    assert [handle.durable for handle in handles.values()] == [True, True]
    assert [event.work for event in emitted.events if event.phase == 'started'] == [
        (
            InFlightWorkSnapshot(
                id='started', kind='test', name='started', on_end='drain', durable=True, state='running'
            ),
        ),
        (
            InFlightWorkSnapshot(
                id='registered', kind='test', name='registered', on_end='detach', durable=True, state='running'
            ),
        ),
    ]
    settled = {
        snapshot.id: snapshot.durable for event in emitted.events if event.phase == 'settled' for snapshot in event.work
    }
    assert settled == {'started': True, 'registered': True}


def test_in_flight_work_event_round_trips():
    event = InFlightWorkEvent(phase='started', work=(_snapshot('a', 'running'),), live=1)
    adapter = TypeAdapter[AgentStreamEvent](AgentStreamEvent)

    assert event.kind == 'in_flight.work'
    assert event.capability_id is None
    assert adapter.validate_json(adapter.dump_json(event)) == event
