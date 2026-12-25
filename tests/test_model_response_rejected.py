"""`ModelResponseRejectedEvent`: a streamed response that's rejected is reported before the response replacing it.

These run through `FunctionModel` rather than recorded provider responses: the rejection is decided by the agent
graph and its hooks after the model has answered, so no provider behavior is involved.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable, AsyncIterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import anyio
import pytest

from pydantic_ai import (
    Agent,
    AgentRunResultEvent,
    AgentStreamEvent,
    CapabilityEvent,
    FinalResultEvent,
    ModelRequestAttempt,
    ModelResponse,
    ModelResponseRejectedEvent,
    ModelRetry,
    NativeToolCallPart,
    PartEndEvent,
    PartStartEvent,
    PendingModelResponse,
    RequestUsage,
    RetryFeedbackPart,
    RetryInfo,
    RunContext,
    TextPart,
    ToolReturnPart,
    UnexpectedModelBehavior,
    UserError,
    UserPromptPart,
)
from pydantic_ai.capabilities import AbstractCapability, ModelFallback, WrapModelRequestHandler, on_event
from pydantic_ai.exceptions import FallbackExceptionGroup, ModelAPIError, SkipModelRequest
from pydantic_ai.messages import ModelMessage, ModelRequest
from pydantic_ai.models import Model, ModelRequestContext
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.output import OutputDataT
from pydantic_ai.run import AgentRun
from pydantic_ai.usage import RunUsage

from ._inline_snapshot import snapshot
from ._timeouts import READINESS_WAIT_TIMEOUT
from .conftest import IsDatetime, IsInstance, IsStr, no_leaked_tasks
from .continuation_utils import ScriptedContinuationModel, StreamSegment
from .rejected_response_utils import (
    ANNOUNCEMENT,
    ANSWER,
    FEEDBACK,
    CompletedStreamModel,
    ReattemptAnnouncements,
    RejectAnnouncements,
    RetryAnnouncements,
    always_announce,
    announce_then_answer,
    answer,
    is_announcement,
    reject_announcements,
)


def summarize(events: Sequence[AgentStreamEvent | AgentRunResultEvent[Any]]) -> list[object]:
    """Reduce a run's events to what a consumer sets apart: text it saw, rejections, and the output."""
    seen: list[object] = []
    for event in events:
        if isinstance(event, PartEndEvent) and isinstance(event.part, TextPart):
            seen.append(('text', event.part.content))
        elif isinstance(event, ModelResponseRejectedEvent):
            seen.append(('rejected', event.response.text, event.run_step, event.attempt))
        elif isinstance(event, AgentRunResultEvent):
            seen.append(('output', event.result.output))
    return seen


async def collect(agent: Agent[None, OutputDataT]) -> list[AgentStreamEvent | AgentRunResultEvent[OutputDataT]]:
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with agent.run_stream_events('When does the store open?') as stream:
            return [event async for event in stream]


async def test_output_validator_retry_is_reported_between_the_responses():
    agent = Agent(FunctionModel(stream_function=announce_then_answer))
    agent.output_validator(reject_announcements)

    events = await collect(agent)

    assert summarize(events) == [
        ('text', ANNOUNCEMENT),
        ('rejected', ANNOUNCEMENT, 1, 1),
        ('text', ANSWER),
        ('output', ANSWER),
    ]
    rejected = next(event for event in events if isinstance(event, ModelResponseRejectedEvent))
    assert rejected == snapshot(
        ModelResponseRejectedEvent(
            response=ModelResponse(
                parts=[TextPart(content="I'll look that up.")],
                usage=IsInstance(RequestUsage),
                model_name='function::announce_then_answer',
                model_id='function:function::announce_then_answer',
                timestamp=IsDatetime(),
                run_id=IsInstance(str),
                conversation_id=IsInstance(str),
            ),
            reason=RetryFeedbackPart(
                content='Answer the question.',
                retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                timestamp=IsDatetime(),
            ),
            run_step=1,
            attempt=1,
        )
    )
    # The reason is the very part the retry sends.
    run_result = events[-1]
    assert isinstance(run_result, AgentRunResultEvent)
    retry_request = next(
        message
        for message in run_result.result.all_messages()
        if isinstance(message, ModelRequest) and isinstance(message.parts[0], RetryFeedbackPart)
    )
    assert retry_request.parts == [rejected.reason]


async def fail_before_streaming(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    raise ModelAPIError(model_name='failing', message='boom')
    yield ''  # pragma: no cover


@dataclass
class AttemptListener(AbstractCapability[Any]):
    """Records the run step and attempt of each rejected response it hears of."""

    rejected: list[tuple[int, int]] = field(default_factory=list[tuple[int, int]])

    @on_event(ModelResponseRejectedEvent)
    async def record(self, ctx: RunContext[Any], event: ModelResponseRejectedEvent) -> None:
        self.rejected.append((event.run_step, event.attempt))


@pytest.mark.parametrize('stream', [True, False])
@pytest.mark.parametrize(
    ('fallback', 'attempt'),
    [
        pytest.param('FallbackModel', 1, id='fallback-model'),
        pytest.param('ModelFallback', 2, id='model-fallback'),
    ],
)
async def test_rejection_names_the_attempt_that_streamed_the_response(fallback: str, attempt: int, stream: bool):
    """The rejection's `run_step` and `attempt` are the `origin` of the rejected response's own events.

    A `FallbackModel` moves on to its next model inside one attempt, while `ModelFallback` moving on attempts the
    model again, as `ModelResponseOrigin.attempt` counts them. A run that doesn't stream reports the same attempt.
    """
    model: Model
    capabilities: list[AbstractCapability[Any]]
    if fallback == 'FallbackModel':
        model = FallbackModel(
            FunctionModel(stream_function=fail_before_streaming), FunctionModel(stream_function=announce_then_answer)
        )
        capabilities = []
    else:
        model = FunctionModel(stream_function=fail_before_streaming)
        capabilities = [ModelFallback(FunctionModel(stream_function=announce_then_answer))]
    listener = AttemptListener()
    agent = Agent(model, capabilities=[*capabilities, listener])
    agent.output_validator(reject_announcements)

    if stream:
        events = await collect(agent)
        start = next(event for event in events if isinstance(event, PartStartEvent))
        assert start.origin is not None
        assert (start.origin.run_step, start.origin.attempt) == (1, attempt)
    else:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            result = await agent.run('When does the store open?')
        assert result.output == ANSWER

    assert listener.rejected == [(1, attempt)]


async def test_response_without_output_is_reported():
    async def blank_then_answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield ANSWER if len(messages) > 1 else ''

    events = await collect(Agent(FunctionModel(stream_function=blank_then_answer)))

    assert summarize(events) == [('text', ''), ('rejected', '', 1, 1), ('text', ANSWER), ('output', ANSWER)]
    rejected = next(event for event in events if isinstance(event, ModelResponseRejectedEvent))
    assert isinstance(rejected.reason, RetryFeedbackPart)
    assert rejected.reason.retry.cause == 'no_output'


async def test_none_output_retry_is_reported():
    """An output that allows `None` validates a response without output, and its validator can still reject it."""

    async def blank_then_answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield ANSWER if len(messages) > 1 else ''

    agent = Agent(FunctionModel(stream_function=blank_then_answer), output_type=str | None)

    @agent.output_validator
    def require_an_answer(ctx: RunContext, output: str | None) -> str | None:
        if output is None:
            raise ModelRetry(FEEDBACK)
        return output

    events = await collect(agent)

    assert summarize(events) == [('text', ''), ('rejected', '', 1, 1), ('text', ANSWER), ('output', ANSWER)]


async def test_after_model_request_retry_is_reported_from_the_model_stream():
    """The rejection is reported before the model stream ends, so a consumer of the node's stream sees it there."""
    agent = Agent(FunctionModel(stream_function=announce_then_answer), capabilities=[RejectAnnouncements()])
    node_streams: list[list[AgentStreamEvent]] = []

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with agent.iter('When does the store open?') as run:
            async for node in run:
                if Agent.is_model_request_node(node):
                    async with node.stream(run.ctx) as stream:
                        node_streams.append([event async for event in stream])

    assert [summarize(events) for events in node_streams] == [
        [('text', ANNOUNCEMENT), ('rejected', ANNOUNCEMENT, 1, 1)],
        [('text', ANSWER)],
    ]
    assert run.result is not None
    assert run.result.output == ANSWER


@pytest.mark.parametrize('source', ['output validator', 'after_model_request', 'wrap_model_request'])
@pytest.mark.parametrize('output_retries', [0, 1])
async def test_rejection_that_uses_up_the_retry_budget_is_reported_before_the_run_fails(
    source: str, output_retries: int
):
    """Every rejection is reported, the one that uses up the output retry budget included, before the run fails.

    A `wrap_model_request` retry decided after its handler returned has no next request's stream to be reported from
    then, so the run delivers it before the error propagates.
    """
    agent = Agent(
        FunctionModel(stream_function=always_announce),
        capabilities={
            'output validator': [],
            'after_model_request': [RejectAnnouncements()],
            'wrap_model_request': [RetryAnnouncements()],
        }[source],
        retries={'output': output_retries},
    )
    if source == 'output validator':
        agent.output_validator(reject_announcements)
    events: list[AgentStreamEvent | AgentRunResultEvent[str]] = []

    with pytest.raises(UnexpectedModelBehavior, match=rf'Exceeded maximum output retries \({output_retries}\)'):
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with agent.run_stream_events('When does the store open?') as stream:
                async for event in stream:
                    events.append(event)

    assert summarize(events) == [
        seen
        for run_step in range(1, output_retries + 2)
        for seen in (('text', ANNOUNCEMENT), ('rejected', ANNOUNCEMENT, run_step, 1))
    ]
    rejected = events[-1]
    assert isinstance(rejected, ModelResponseRejectedEvent)
    # Not stamped as a retry, as there is none left.
    assert rejected.reason == RetryFeedbackPart(
        content=FEEDBACK, retry=RetryInfo(cause='model_retry'), timestamp=IsDatetime()
    )


@dataclass
class RejectionListener(AbstractCapability[Any]):
    """Records the run step of each rejected response it hears of."""

    rejected: list[int] = field(default_factory=list[int])

    @on_event(ModelResponseRejectedEvent)
    async def record(self, ctx: RunContext[Any], event: ModelResponseRejectedEvent) -> None:
        self.rejected.append(event.run_step)


@pytest.mark.parametrize('consumer', ['run_stream_events', 'event_stream_handler', 'on_event under iter()'])
async def test_wrapper_rejection_that_ends_the_run_reaches_every_consumer_before_the_error(consumer: str):
    """A `wrap_model_request` retry decided after its handler returned waits for the next request's stream.

    When it uses up the output retry budget, the run delivers it to the run's stream and its listeners before
    `UnexpectedModelBehavior` propagates.
    """
    listener = RejectionListener()
    agent = Agent(
        FunctionModel(stream_function=always_announce),
        capabilities=[RetryAnnouncements(), listener],
        retries={'output': 0},
    )
    streamed: list[AgentStreamEvent | AgentRunResultEvent[str]] = []

    async def handler(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        streamed.extend([event async for event in events])

    with pytest.raises(UnexpectedModelBehavior, match=r'Exceeded maximum output retries \(0\)'):
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            if consumer == 'run_stream_events':
                async with agent.run_stream_events('When does the store open?') as stream:
                    async for event in stream:
                        streamed.append(event)
            elif consumer == 'event_stream_handler':
                await agent.run('When does the store open?', event_stream_handler=handler)
            else:
                async with agent.iter('When does the store open?') as run:
                    async for _ in run:
                        pass

    assert listener.rejected == [1]
    if consumer != 'on_event under iter()':
        assert summarize(streamed) == [('text', ANNOUNCEMENT), ('rejected', ANNOUNCEMENT, 1, 1)]


@dataclass
class RetryEverything(AbstractCapability[Any]):
    """Rejects every response from `wrap_model_request`, after its handler returned."""

    async def wrap_model_request(
        self, ctx: RunContext[Any], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
    ) -> ModelResponse:
        await handler(request_context)
        raise ModelRetry(FEEDBACK)


async def call_a_tool(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
    yield {0: DeltaToolCall(name='look_up', json_args='{}', tool_call_id='call-look-up')}


@pytest.mark.parametrize('final_output', [False, True], ids=['tool call', 'final text'])
async def test_wrapper_rejection_that_ends_a_streamed_run_reaches_its_handler_and_listeners(final_output: bool):
    """Under `run_stream()`, a `wrap_model_request` retry that uses up the output retry budget reaches the run's
    `event_stream_handler` and listeners before `UnexpectedModelBehavior` propagates.

    A response that isn't the final output fails the run before `run_stream()` yields a result; one that is fails it
    when the `async with` block exits.
    """
    listener = RejectionListener()
    agent = Agent(
        FunctionModel(stream_function=always_announce if final_output else call_a_tool),
        capabilities=[RetryEverything(), listener],
        retries={'output': 0},
    )

    @agent.tool_plain
    def look_up() -> str:
        return ANSWER  # pragma: no cover

    rejected: list[int] = []

    async def handler(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        rejected.extend([event.run_step async for event in events if isinstance(event, ModelResponseRejectedEvent)])

    with pytest.raises(UnexpectedModelBehavior, match=r'Exceeded maximum output retries \(0\)'):
        async with agent.run_stream('When does the store open?', event_stream_handler=handler) as result:
            assert await result.get_output() == ANNOUNCEMENT

    assert rejected == [1]
    assert listener.rejected == [1]


@dataclass(kw_only=True)
class GaveUpEvent(CapabilityEvent, namespace='rejection_tests'):
    pass


@pytest.mark.parametrize('consumer', ['event_stream_handler', 'on_event under iter()'])
async def test_failure_without_a_rejection_leaves_buffered_events_undelivered(consumer: str):
    """An error that ends the run with no rejection buffered delivers nothing that a run without this event got."""
    seen: list[str] = []

    @dataclass
    class EmitThenFail(AbstractCapability[Any]):
        async def wrap_model_request(
            self, ctx: RunContext[Any], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
        ) -> ModelResponse:
            await handler(request_context)
            await ctx.emit(GaveUpEvent())
            raise RuntimeError('gave up')

        @on_event(GaveUpEvent)
        async def record(self, ctx: RunContext[Any], event: GaveUpEvent) -> None:
            seen.append('listener')  # pragma: no cover

    agent = Agent(FunctionModel(stream_function=always_announce), capabilities=[EmitThenFail()])

    async def handler(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        seen.extend([type(event).__name__ async for event in events])

    with pytest.raises(RuntimeError, match='gave up'):
        if consumer == 'event_stream_handler':
            await agent.run('When does the store open?', event_stream_handler=handler)
        else:
            async with agent.iter('When does the store open?') as run:
                async for _ in run:
                    pass

    assert 'GaveUpEvent' not in seen and 'listener' not in seen


async def test_wrap_model_request_retry_is_reported_before_the_retried_response():
    """A retry `wrap_model_request` decides on after its handler returned is reported once the stream has ended."""
    events = await collect(
        Agent(FunctionModel(stream_function=announce_then_answer), capabilities=[RetryAnnouncements()])
    )

    assert summarize(events) == [
        ('text', ANNOUNCEMENT),
        ('rejected', ANNOUNCEMENT, 1, 1),
        ('text', ANSWER),
        ('output', ANSWER),
    ]


async def test_retry_a_wrapper_recovers_from_is_not_reported():
    @dataclass
    class AcceptAnyway(AbstractCapability[Any]):
        async def wrap_model_request(
            self, ctx: RunContext[Any], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
        ) -> ModelResponse:
            try:
                return await handler(request_context)
            except ModelRetry:
                return ModelResponse(parts=[TextPart(content='Recovered.')])

    # `AcceptAnyway` comes first, so it wraps the capability that rejects the announcement.
    agent = Agent(FunctionModel(stream_function=always_announce), capabilities=[AcceptAnyway(), RejectAnnouncements()])

    events = await collect(agent)

    assert summarize(events) == [('text', ANNOUNCEMENT), ('output', 'Recovered.')]


async def test_retry_a_wrapper_turns_into_an_error_is_not_reported():
    @dataclass
    class FailInstead(AbstractCapability[Any]):
        async def wrap_model_request(
            self, ctx: RunContext[Any], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
        ) -> ModelResponse:
            try:
                return await handler(request_context)
            except ModelRetry as e:
                raise UserError('Gave up.') from e

    agent = Agent(FunctionModel(stream_function=always_announce), capabilities=[FailInstead(), RejectAnnouncements()])
    events: list[AgentStreamEvent | AgentRunResultEvent[str]] = []

    with pytest.raises(UserError, match='Gave up'):
        async with agent.run_stream_events('When does the store open?') as stream:
            async for event in stream:
                events.append(event)

    assert summarize(events) == [('text', ANNOUNCEMENT)]


@dataclass
class CutShort(AbstractCapability[Any]):
    """Stops its handler after the model's first chunk, like a parallel input guardrail that blocks the prompt."""

    first_chunk_sent: asyncio.Event
    retry: bool = False
    calls: list[int] = field(default_factory=list[int])

    async def wrap_model_request(
        self, ctx: RunContext[Any], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
    ) -> ModelResponse:
        self.calls.append(ctx.run_step)
        if len(self.calls) > 1:
            return await handler(request_context)
        handler_task = asyncio.ensure_future(handler(request_context))
        await self.first_chunk_sent.wait()
        handler_task.cancel()
        await asyncio.gather(handler_task, return_exceptions=True)
        if self.retry:
            raise ModelRetry('Try again.')
        raise SkipModelRequest(ModelResponse(parts=[TextPart(content='Blocked.')]))


def stalls_after_first_chunk(first_chunk_sent: asyncio.Event):
    """Stalls after its first chunk on the first request, and answers on the next.

    A cut-short response isn't kept in history, so whether the first chunk was sent is what tells them apart.
    """

    async def stream_function(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        if first_chunk_sent.is_set():
            yield ANSWER
            return
        yield 'Leaked '
        first_chunk_sent.set()
        await asyncio.Event().wait()
        yield 'never'  # pragma: no cover

    return stream_function


async def test_response_a_wrapper_replaces_mid_stream_is_reported_before_the_replacement():
    first_chunk_sent = asyncio.Event()
    agent = Agent(
        FunctionModel(stream_function=stalls_after_first_chunk(first_chunk_sent)),
        capabilities=[CutShort(first_chunk_sent)],
    )

    events = await collect(agent)

    # The cut-short part never ends, so only what replaced it shows as text.
    assert [type(event).__name__ for event in events] == snapshot(
        [
            'ModelResponseStartEvent',
            'PartStartEvent',
            'FinalResultEvent',
            'ModelResponseEndEvent',
            'ModelResponseRejectedEvent',
            'ModelResponseStartEvent',
            'PartStartEvent',
            'FinalResultEvent',
            'PartEndEvent',
            'ModelResponseEndEvent',
            'AgentRunResultEvent',
        ]
    )
    assert isinstance(events[1], PartStartEvent) and isinstance(events[2], FinalResultEvent)
    rejected = events[4]
    assert rejected == snapshot(
        ModelResponseRejectedEvent(
            response=ModelResponse(
                parts=[TextPart(content='Leaked ')],
                usage=IsInstance(RequestUsage),
                model_name='function::stream_function',
                model_id='function:function::stream_function',
                timestamp=IsDatetime(),
                state='incomplete',
            ),
            reason=ModelRequestAttempt(
                model_name='function::stream_function',
                provider_name='function',
                outcome='rejected',
                timestamp=IsDatetime(),
                duration=IsInstance(timedelta),
                usage=IsInstance(RequestUsage),
            ),
            run_step=1,
            attempt=1,
        )
    )
    # The rejection names the cut-short response's attempt, and the replacement streams as the next one.
    replacement_start = events[6]
    assert isinstance(replacement_start, PartStartEvent)
    assert events[1].origin is not None and replacement_start.origin is not None
    assert (events[1].origin.attempt, replacement_start.origin.attempt) == (1, 2)
    assert summarize(events[5:]) == [('text', 'Blocked.'), ('output', 'Blocked.')]


async def test_retry_a_wrapper_raises_mid_stream_is_reported_before_the_retried_response():
    first_chunk_sent = asyncio.Event()
    agent = Agent(
        FunctionModel(stream_function=stalls_after_first_chunk(first_chunk_sent)),
        capabilities=[CutShort(first_chunk_sent, retry=True)],
    )

    events = await collect(agent)

    assert summarize(events) == [('rejected', 'Leaked ', 1, 1), ('text', ANSWER), ('output', ANSWER)]
    rejected = next(event for event in events if isinstance(event, ModelResponseRejectedEvent))
    assert isinstance(rejected.reason, RetryFeedbackPart)
    assert rejected.reason.content == 'Try again.'


async def test_consumer_leaving_the_stream_early_still_gets_the_rejection_before_the_retry():
    """A consumer that stops reading before the model stream ends gets the rejection from the next request's stream."""
    agent = Agent(FunctionModel(stream_function=announce_then_answer), capabilities=[RejectAnnouncements()])
    node_streams: list[list[AgentStreamEvent]] = []

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with agent.iter('When does the store open?') as run:
            async for node in run:
                if Agent.is_model_request_node(node):
                    async with node.stream(run.ctx) as stream:
                        events: list[AgentStreamEvent] = []
                        async for event in stream:  # pragma: no branch
                            events.append(event)
                            if isinstance(event, FinalResultEvent):
                                break
                        node_streams.append(events)

    assert [[type(event).__name__ for event in events] for events in node_streams] == snapshot(
        [
            ['ModelResponseStartEvent', 'PartStartEvent', 'FinalResultEvent'],
            ['ModelResponseRejectedEvent', 'ModelResponseStartEvent', 'PartStartEvent', 'FinalResultEvent'],
        ]
    )
    assert run.result is not None
    assert run.result.output == ANSWER


@dataclass
class AcceptEverything(AbstractCapability[Any]):
    """Has an `after_model_request` hook, so the model stream waits for its verdict, which accepts every response."""

    async def after_model_request(
        self, ctx: RunContext[Any], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        return response


@pytest.mark.parametrize('capabilities', [[], [AcceptEverything()]], ids=['no hooks', 'accepting hook'])
async def test_accepted_response_reports_nothing(capabilities: list[AbstractCapability[Any]]):
    events = await collect(Agent(FunctionModel(stream_function=always_announce), capabilities=capabilities))

    assert [type(event).__name__ for event in events] == [
        'ModelResponseStartEvent',
        'PartStartEvent',
        'FinalResultEvent',
        'PartEndEvent',
        'ModelResponseEndEvent',
        'AgentRunResultEvent',
    ]


async def test_run_stream_usage_counts_a_hooked_response_once():
    """The hooks pass their verdict once the model stream ends, so the response's usage is already counted then."""
    agent = Agent(FunctionModel(stream_function=always_announce), capabilities=[AcceptEverything()])

    async with agent.run_stream('When does the store open?') as result:
        assert await result.get_output() == ANNOUNCEMENT
        streamed_usage = result.usage

    assert streamed_usage == result.usage


@dataclass
class PassThrough(AbstractCapability[Any]):
    """Has only a `wrap_model_request` hook, which returns what its handler returns."""

    async def wrap_model_request(
        self, ctx: RunContext[Any], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
    ) -> ModelResponse:
        return await handler(request_context)


@pytest.mark.parametrize(
    ('capabilities', 'counted_before_leaving'),
    [([], False), ([AcceptEverything()], True), ([PassThrough()], False)],
    ids=['no after_model_request hook', 'after_model_request hook', 'wrap_model_request hook'],
)
async def test_response_usage_is_counted_when_after_model_request_passes_its_verdict(
    capabilities: list[AbstractCapability[Any]], counted_before_leaving: bool
):
    """With an `after_model_request` hook, the hooks pass their verdict when the model stream ends, so the run counts
    the response's usage then; without one, it's counted when the consumer leaves the stream, as it always was.

    No output retry is left, so a `wrap_model_request` retry would end the run, and the stream still doesn't wait for
    `wrap_model_request`.
    """
    agent = Agent(FunctionModel(stream_function=always_announce), capabilities=capabilities, retries={'output': 0})
    counted_after_exhausting: bool | None = None

    async with agent.iter('When does the store open?') as run:
        async for node in run:
            if Agent.is_model_request_node(node):
                async with node.stream(run.ctx) as stream:
                    async for _ in stream:
                        pass
                    counted_after_exhausting = run.usage.output_tokens > 0
                assert run.usage.output_tokens > 0

    assert counted_after_exhausting is counted_before_leaving


@pytest.mark.parametrize('capabilities', [[], [AcceptEverything()]], ids=['no hooks', 'accepting hook'])
async def test_consumer_raising_after_the_verdict_counts_the_response_once(capabilities: list[AbstractCapability[Any]]):
    """A consumer that raises after reading the whole stream commits the response as interrupted.

    With an `after_model_request` hook its usage was already counted when the hooks passed their verdict, so the
    interrupted commit doesn't count it again.
    """
    agent = Agent(FunctionModel(stream_function=always_announce), capabilities=capabilities)
    runs: list[AgentRun[None, str]] = []

    with pytest.raises(RuntimeError, match='consumer failed'):
        async with agent.iter('When does the store open?') as run:
            runs.append(run)
            async for node in run:  # pragma: no branch
                if Agent.is_model_request_node(node):
                    async with node.stream(run.ctx) as stream:
                        async for _ in stream:
                            pass
                        raise RuntimeError('consumer failed')

    assert runs[0].usage == RunUsage(input_tokens=50, output_tokens=5, requests=1)


async def test_consumer_cancelled_while_the_hooks_pass_their_verdict_leaves_no_task_behind():
    """A consumer cancelled while its stream waits for the `after_model_request` verdict stops the hook and the request.

    The stream waits for the verdict once the model stream ends, so the cancellation lands in that wait, and the
    request step's teardown has to cancel the hook it is waiting on rather than leave it running.
    """
    verdict_started = anyio.Event()
    verdict_cancelled = anyio.Event()

    @dataclass
    class SlowVerdict(AbstractCapability[Any]):
        async def after_model_request(
            self, ctx: RunContext[Any], *, request_context: ModelRequestContext, response: ModelResponse
        ) -> ModelResponse:
            verdict_started.set()
            try:
                await anyio.sleep_forever()
            finally:
                verdict_cancelled.set()
            raise AssertionError('unreachable')  # pragma: no cover

    agent = Agent(FunctionModel(stream_function=always_announce), capabilities=[SlowVerdict()])
    events: list[AgentStreamEvent] = []

    with no_leaked_tasks(), anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as tg:

            async def cancel_once_the_verdict_started() -> None:
                await verdict_started.wait()
                tg.cancel_scope.cancel()

            tg.start_soon(cancel_once_the_verdict_started)
            async with agent.iter('When does the store open?') as run:
                async for node in run:  # pragma: no branch
                    if Agent.is_model_request_node(node):
                        async with node.stream(run.ctx) as stream:
                            async for event in stream:  # pragma: no branch
                                events.append(event)

    assert tg.cancel_scope.cancelled_caught
    assert verdict_cancelled.is_set()
    # The whole response reached the consumer before the stream waited for the verdict.
    assert summarize(events) == [('text', ANNOUNCEMENT)]


# --- Another attempt after a streamed response ---


def announcing_model() -> FunctionModel:
    return FunctionModel(stream_function=always_announce, model_name='announcing')


def answering_model() -> FunctionModel:
    return FunctionModel(stream_function=answer, model_name='answering')


def reattempting(source: str) -> list[AbstractCapability[Any]]:
    """A hook that rejects the announcement for an attempt at the answering model."""
    if source == 'RetryModelRequest':
        return [ReattemptAnnouncements(answering_model())]
    return [ModelFallback(answering_model(), fallback_on=is_announcement)]


# A hook's `RetryModelRequest` and `ModelFallback` end the same way: the rejected announcement, then the answer.
REATTEMPTED_REJECTION = snapshot(
    ModelResponseRejectedEvent(
        response=ModelResponse(
            parts=[TextPart(content="I'll look that up.")],
            usage=RequestUsage(input_tokens=50, output_tokens=5),
            model_name='announcing',
            model_id='function:announcing',
            timestamp=IsDatetime(),
        ),
        reason=ModelRequestAttempt(
            model_name='announcing',
            provider_name='function',
            outcome='rejected',
            timestamp=IsDatetime(),
            duration=IsInstance(timedelta),
            usage=RequestUsage(input_tokens=50, output_tokens=5),
        ),
        run_step=1,
        attempt=1,
    )
)
REATTEMPTED_HISTORY = snapshot(
    [
        ModelRequest(
            parts=[UserPromptPart(content='When does the store open?', timestamp=IsDatetime())],
            timestamp=IsDatetime(),
            run_id=IsStr(),
            conversation_id=IsStr(),
        ),
        ModelResponse(
            parts=[TextPart(content='The store opens at 9 am.')],
            usage=RequestUsage(input_tokens=50, output_tokens=7),
            model_name='answering',
            model_id='function:answering',
            timestamp=IsDatetime(),
            run_id=IsStr(),
            conversation_id=IsStr(),
            failed_attempts=[
                ModelRequestAttempt(
                    model_name='announcing',
                    provider_name='function',
                    outcome='rejected',
                    timestamp=IsDatetime(),
                    duration=IsInstance(timedelta),
                    usage=RequestUsage(input_tokens=50, output_tokens=5),
                )
            ],
        ),
    ]
)


@pytest.mark.parametrize(
    ('source', 'expected_rejection', 'expected_history'),
    [
        pytest.param('RetryModelRequest', REATTEMPTED_REJECTION, REATTEMPTED_HISTORY, id='RetryModelRequest'),
        pytest.param('ModelFallback', REATTEMPTED_REJECTION, REATTEMPTED_HISTORY, id='ModelFallback'),
    ],
)
async def test_response_rejected_for_another_attempt_is_reported_before_its_stream(
    source: str, expected_rejection: ModelResponseRejectedEvent, expected_history: list[ModelMessage]
):
    """A hook's `RetryModelRequest` after a streamed response makes another attempt, which streams after the rejection.

    The rejected response's events, then `ModelResponseRejectedEvent` with the failed attempt as its `reason`, then
    the next attempt's events, in the request step's one stream. The history holds the answer, which lists the rejected
    attempt, as for a request that isn't streamed. `ModelFallback` judges the streamed response with its response
    handlers instead of warning that it can't.
    """
    agent = Agent(announcing_model(), capabilities=reattempting(source))

    events = await collect(agent)

    assert summarize(events) == [
        ('text', ANNOUNCEMENT),
        ('rejected', ANNOUNCEMENT, 1, 1),
        ('text', ANSWER),
        ('output', ANSWER),
    ]
    assert [
        (event.origin.run_step, event.origin.attempt)
        for event in events
        if isinstance(event, PartStartEvent) and event.origin is not None
    ] == [(1, 1), (1, 2)]
    rejected = next(event for event in events if isinstance(event, ModelResponseRejectedEvent))
    assert rejected == expected_rejection
    run_result = events[-1]
    assert isinstance(run_result, AgentRunResultEvent)
    assert run_result.result.all_messages() == expected_history
    assert run_result.result.response.failed_attempts == [rejected.reason]


async def test_another_attempt_streams_in_the_request_steps_own_node_stream():
    """A consumer of the node's stream reads the next attempt in the same stream, after the rejection."""
    agent = Agent(announcing_model(), capabilities=reattempting('ModelFallback'))
    node_streams: list[list[AgentStreamEvent]] = []

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with agent.iter('When does the store open?') as run:
            async for node in run:
                if Agent.is_model_request_node(node):
                    async with node.stream(run.ctx) as stream:
                        node_streams.append([event async for event in stream])

    assert [summarize(events) for events in node_streams] == [
        [('text', ANNOUNCEMENT), ('rejected', ANNOUNCEMENT, 1, 1), ('text', ANSWER)]
    ]
    assert run.result is not None
    assert run.result.output == ANSWER


async def first_attempt_final_text(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield ANNOUNCEMENT


async def first_attempt_output_tool(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
    yield {0: DeltaToolCall(name='final_result', json_args='{"response": 1}')}


def not_from_the_second_attempt(response: ModelResponse) -> bool:
    # `run_stream()` accepts the response without consulting the handlers, so the test never reaches this.
    return response.model_name != 'second'  # pragma: no cover


@pytest.mark.parametrize('first', ['final text', 'output tool call'])
async def test_run_stream_accepts_the_response_the_handlers_reject(first: str):
    """`run_stream()` hands out its result at the first attempt's final result, so it takes no other attempt.

    `ModelFallback` accepts the response its handlers reject there, with the warning, as it did before it judged
    streamed responses: the result holds the first attempt's output and tool call, never a mix of two attempts, and the
    second model is never asked.
    """
    asked: list[str] = []

    async def second_attempt(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        asked.append('second')  # pragma: no cover
        yield ANSWER  # pragma: no cover

    first_model = FunctionModel(
        stream_function=first_attempt_final_text if first == 'final text' else first_attempt_output_tool,
        model_name='first',
    )
    agent = Agent(
        first_model,
        output_type=str if first == 'final text' else int,
        capabilities=[
            ModelFallback(
                FunctionModel(stream_function=second_attempt, model_name='second'),
                fallback_on=not_from_the_second_attempt,
            )
        ],
    )

    with (
        anyio.fail_after(READINESS_WAIT_TIMEOUT),
        pytest.warns(UserWarning, match='response handlers in `fallback_on` are not applied to streamed requests'),
    ):
        async with agent.run_stream('When does the store open?') as stream:
            output = await stream.get_output()

    assert output == (ANNOUNCEMENT if first == 'final text' else 1)
    assert stream.response.model_name == 'first'
    assert stream.response.failed_attempts is None
    assert asked == []
    if first == 'output tool call':
        returns = [
            part
            for message in stream.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        assert [part.content for part in returns] == ['Final result processed.']


async def test_run_stream_gives_a_hook_that_rejects_the_response_a_user_error():
    """A hook raising `RetryModelRequest` on a response `run_stream()` streams raises `UserError`, as it always has."""
    agent = Agent(announcing_model(), capabilities=reattempting('RetryModelRequest'))

    with (
        anyio.fail_after(READINESS_WAIT_TIMEOUT),
        pytest.raises(UserError, match=r'or that `run_stream\(\)` is streaming'),
    ):
        async with agent.run_stream('When does the store open?') as stream:
            await stream.get_output()


async def test_another_attempt_at_the_same_model_is_a_retry():
    """`RetryModelRequest()` without a model attempts the same model again, recorded as a retry."""
    attempts: list[int] = []

    async def announce_then_answer_again(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        attempts.append(len(attempts) + 1)
        yield ANSWER if len(attempts) > 1 else ANNOUNCEMENT

    agent = Agent(FunctionModel(stream_function=announce_then_answer_again), capabilities=[ReattemptAnnouncements()])

    events = await collect(agent)

    assert summarize(events) == [
        ('text', ANNOUNCEMENT),
        ('rejected', ANNOUNCEMENT, 1, 1),
        ('text', ANSWER),
        ('output', ANSWER),
    ]
    rejected = next(event for event in events if isinstance(event, ModelResponseRejectedEvent))
    assert isinstance(rejected.reason, ModelRequestAttempt)
    assert rejected.reason.kind == 'retry'


async def test_rejection_of_every_candidate_is_reported_before_the_group():
    """The last candidate's rejection is reported too, before the `FallbackExceptionGroup` that lists every attempt."""
    second = FunctionModel(stream_function=always_announce, model_name='announcing again')
    agent = Agent(announcing_model(), capabilities=[ModelFallback(second, fallback_on=is_announcement)])
    events: list[AgentStreamEvent | AgentRunResultEvent[str]] = []

    with anyio.fail_after(READINESS_WAIT_TIMEOUT), pytest.raises(FallbackExceptionGroup) as exc_info:
        async with agent.run_stream_events('When does the store open?') as stream:
            async for event in stream:
                events.append(event)

    assert summarize(events) == [
        ('text', ANNOUNCEMENT),
        ('rejected', ANNOUNCEMENT, 1, 1),
        ('text', ANNOUNCEMENT),
        ('rejected', ANNOUNCEMENT, 1, 2),
    ]
    rejections = [event for event in events if isinstance(event, ModelResponseRejectedEvent)]
    assert exc_info.value.attempts == [rejection.reason for rejection in rejections]


async def test_consumer_leaving_after_a_rejection_still_ends_the_step_with_the_next_attempt():
    """The step makes the attempt it asked for even when the consumer leaves its stream after the rejection."""
    agent = Agent(announcing_model(), capabilities=reattempting('ModelFallback'))
    node_streams: list[list[AgentStreamEvent]] = []

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with agent.iter('When does the store open?') as run:
            async for node in run:
                if Agent.is_model_request_node(node):
                    async with node.stream(run.ctx) as stream:
                        events: list[AgentStreamEvent] = []
                        async for event in stream:  # pragma: no branch
                            events.append(event)
                            if isinstance(event, ModelResponseRejectedEvent):
                                break
                        node_streams.append(events)

    assert [summarize(events) for events in node_streams] == [
        [('text', ANNOUNCEMENT), ('rejected', ANNOUNCEMENT, 1, 1)]
    ]
    assert run.result is not None
    assert run.result.output == ANSWER
    assert [attempt.model_name for attempt in run.result.response.failed_attempts or []] == ['announcing']


@pytest.mark.parametrize('source', ['RetryModelRequest', 'ModelFallback'])
async def test_response_the_provider_cut_off_gets_another_attempt_once_read_to_the_end(source: str):
    """A streamed response the provider cut off is judged once the consumer read it to the end, like any other.

    Its `state` is `'incomplete'`, but only a response the consumer stopped reading before it ended gets no other
    attempt.
    """
    cut_off = ModelResponse(parts=[TextPart(ANNOUNCEMENT)], state='incomplete', model_name='announcing')
    agent = Agent(CompletedStreamModel(cut_off), capabilities=reattempting(source))

    events = await collect(agent)

    assert summarize(events) == [
        ('text', ANNOUNCEMENT),
        ('rejected', ANNOUNCEMENT, 1, 1),
        ('text', ANSWER),
        ('output', ANSWER),
    ]
    rejected = next(event for event in events if isinstance(event, ModelResponseRejectedEvent))
    assert rejected.response.state == 'incomplete'


@pytest.mark.parametrize('stop', ['leave', 'cancel'])
@pytest.mark.parametrize('source', ['RetryModelRequest', 'ModelFallback'])
async def test_consumer_that_stops_the_stream_before_it_ends_gets_no_other_attempt(source: str, stop: str):
    """A response the consumer stopped reading, or cancelled, partway can't be followed by another attempt's stream.

    `ModelFallback` accepts it as is, with the warning that its handlers didn't judge it, as the consumer didn't read it
    to the end, and a hook raising `RetryModelRequest` on it gets a `UserError`. The answering model is never asked.
    """
    asked: list[str] = []

    async def answer_and_record(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        asked.append('answering')  # pragma: no cover
        yield ANSWER  # pragma: no cover

    answering = FunctionModel(stream_function=answer_and_record, model_name='answering')
    hook: AbstractCapability[Any] = (
        ReattemptAnnouncements(answering)
        if source == 'RetryModelRequest'
        else ModelFallback(answering, fallback_on=is_announcement)
    )
    agent = Agent(announcing_model(), capabilities=[hook])

    async def stop_at_the_first_event() -> str | None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with agent.iter('When does the store open?') as run:
                async for node in run:
                    if Agent.is_model_request_node(node):
                        async with node.stream(run.ctx) as stream:
                            async for _ in stream:  # pragma: no branch
                                if stop == 'cancel':
                                    await stream.cancel()
                                    continue
                                break
        assert run.result is not None
        return run.result.output

    if source == 'ModelFallback':
        with pytest.warns(UserWarning, match='response handlers in `fallback_on` are not applied to streamed requests'):
            assert await stop_at_the_first_event() == ANNOUNCEMENT
    else:
        with pytest.raises(UserError, match='consumer stopped reading or cancelled before it ended'):
            await stop_at_the_first_event()
    assert asked == []


async def test_next_attempt_retried_before_it_streams_leaves_the_rejected_response_out_of_history():
    """A next attempt that `prepare_model_request` ends in `ModelRetry` keeps the rejected response out of history.

    The rejection was reported once, when the consumer read the rejected response, and the history matches the run's
    when nothing streams it.
    """

    @dataclass
    class RetryBeforeTheFirstAnswer(AbstractCapability[Any]):
        retried: bool = False

        async def prepare_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            if request_context.model.model_name == 'answering' and not self.retried:
                self.retried = True
                raise ModelRetry('Answer once the lookup is done.')
            return request_context

    def build_agent() -> Agent[None, str]:
        def announce(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart(ANNOUNCEMENT)])

        def answer_now(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart(ANSWER)])

        answering = FunctionModel(answer_now, stream_function=answer, model_name='answering')
        return Agent(
            FunctionModel(announce, stream_function=always_announce, model_name='announcing'),
            capabilities=[ReattemptAnnouncements(answering), RetryBeforeTheFirstAnswer()],
        )

    def history_shape(messages: Sequence[ModelMessage]) -> list[tuple[str, list[str], str | None, list[str]]]:
        """Each message's kind, part kinds and model, with the models of the attempts a response lists as failed."""
        return [
            (
                type(message).__name__,
                [type(part).__name__ for part in message.parts],
                message.model_name if isinstance(message, ModelResponse) else None,
                [attempt.model_name for attempt in message.failed_attempts or []]
                if isinstance(message, ModelResponse)
                else [],
            )
            for message in messages
        ]

    events = await collect(build_agent())
    not_streamed = await build_agent().run('When does the store open?')

    run_result = events[-1]
    assert isinstance(run_result, AgentRunResultEvent)
    assert history_shape(run_result.result.all_messages()) == history_shape(not_streamed.all_messages())
    assert summarize(events) == snapshot(
        [
            ('text', "I'll look that up."),
            ('rejected', "I'll look that up.", 1, 1),
            ('text', "I'll look that up."),
            ('rejected', "I'll look that up.", 2, 1),
            ('text', 'The store opens at 9 am.'),
            ('output', 'The store opens at 9 am.'),
        ]
    )


async def test_next_attempt_failing_after_the_consumer_left_reaches_the_consumer():
    """An error the next attempt raises while the step reads it for a consumer that left reaches that consumer.

    The step still tears its stream down, so nothing is left running.
    """

    async def fail_midway(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'The store'
        raise RuntimeError('stream broke')

    agent = Agent(
        announcing_model(),
        capabilities=[ReattemptAnnouncements(FunctionModel(stream_function=fail_midway, model_name='failing'))],
    )

    with no_leaked_tasks(), anyio.fail_after(READINESS_WAIT_TIMEOUT), pytest.raises(RuntimeError, match='stream broke'):
        async with agent.iter('When does the store open?') as run:
            async for node in run:  # pragma: no branch
                if Agent.is_model_request_node(node):  # pragma: no branch
                    async with node.stream(run.ctx) as stream:
                        async for event in stream:  # pragma: no branch
                            if isinstance(event, ModelResponseRejectedEvent):
                                break


class PollingContinuationModel(ScriptedContinuationModel):
    """A model whose suspended responses the provider is still working on, to be checked on again later."""

    def continuation_delay(self, response: ModelResponse) -> float | None:
        return 0.001


async def test_rejected_pending_stream_has_its_job_cancelled():
    """A streamed response the provider is still working on, which a hook rejects for another attempt, is cancelled.

    With `PendingModelResponse` in the output type, the stream ends on the pending response instead of waiting for it.
    Nothing continues the rejected one, so its job is cancelled, as for a request that isn't streamed. Not a VCR test:
    `FunctionModel` can't stream a suspended response.
    """
    pending = PollingContinuationModel(
        segments=[
            StreamSegment(
                texts=[ANNOUNCEMENT], state='suspended', provider_response_id='job', input_tokens=1, output_tokens=1
            )
        ]
    )
    agent = Agent(pending, output_type=[str, PendingModelResponse], capabilities=reattempting('RetryModelRequest'))

    events = await collect(agent)

    assert summarize(events) == [
        ('text', ANNOUNCEMENT),
        ('rejected', ANNOUNCEMENT, 1, 1),
        ('text', ANSWER),
        ('output', ANSWER),
    ]
    assert [response.provider_response_id for response in pending.cancelled] == ['job']


@dataclass
class GiveUpOnEveryResponse(AbstractCapability[Any]):
    """Ends the request by giving up on its fallback chain, whatever the response."""

    async def after_model_request(
        self, ctx: RunContext[Any], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        raise FallbackExceptionGroup('All fallback models failed', [RuntimeError('gave up')])


@pytest.mark.parametrize('read_to_the_end', [True, False], ids=['read to the end', 'left'])
async def test_chain_given_up_on_reports_its_rejection_only_to_a_consumer_still_reading(read_to_the_end: bool):
    """A chain given up on over a streamed response is reported as a rejection only while the consumer still reads.

    A consumer that stopped reading the stream gets no rejection, before or after the `FallbackExceptionGroup`.
    """
    listener = AttemptListener()
    agent = Agent(announcing_model(), capabilities=[GiveUpOnEveryResponse(), listener])
    seen: list[AgentStreamEvent] = []

    with anyio.fail_after(READINESS_WAIT_TIMEOUT), pytest.raises(FallbackExceptionGroup, match='All fallback'):
        async with agent.iter('When does the store open?') as run:
            async for node in run:  # pragma: no branch
                if Agent.is_model_request_node(node):  # pragma: no branch
                    async with node.stream(run.ctx) as stream:
                        async for event in stream:
                            seen.append(event)
                            if not read_to_the_end:
                                break

    expected = [(1, 1)] if read_to_the_end else []
    assert listener.rejected == expected
    assert [
        (event.run_step, event.attempt) for event in seen if isinstance(event, ModelResponseRejectedEvent)
    ] == expected


async def test_consumer_raising_during_another_attempt_leaves_no_task_behind():
    """A consumer that raises after the rejection stops the step's next attempt, and leaves the rejected response out.

    The rejected attempt's tokens count once, and no response answers the request.
    """
    agent = Agent(announcing_model(), capabilities=reattempting('ModelFallback'))
    runs: list[AgentRun[None, str]] = []

    with no_leaked_tasks(), anyio.fail_after(READINESS_WAIT_TIMEOUT), pytest.raises(RuntimeError, match='stop'):
        async with agent.iter('When does the store open?') as run:
            runs.append(run)
            async for node in run:  # pragma: no branch
                if Agent.is_model_request_node(node):  # pragma: no branch
                    async with node.stream(run.ctx) as stream:
                        async for event in stream:  # pragma: no branch
                            if isinstance(event, ModelResponseRejectedEvent):
                                raise RuntimeError('stop')

    # The rejected attempt's tokens count, but its response stays out of history, and no response counts as a request.
    assert runs[0].usage == snapshot(RunUsage(input_tokens=50, output_tokens=5))
    assert runs[0].all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='When does the store open?', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            )
        ]
    )


@pytest.mark.parametrize('source', ['RetryModelRequest', 'ModelFallback'])
async def test_cancel_after_a_rejection_stops_the_next_attempts_stream(source: str):
    """A consumer that cancels the stream when it reads the rejection gets none of the next attempt's events.

    The cancel was meant for the response it was reading, which is the next attempt's from then on.
    """
    agent = Agent(announcing_model(), capabilities=reattempting(source))
    seen: list[AgentStreamEvent] = []
    cancelled: list[bool] = []

    # The cancelled next attempt is accepted as is, which `ModelFallback` warns of.
    with (
        anyio.fail_after(READINESS_WAIT_TIMEOUT),
        pytest.warns(UserWarning) if source == 'ModelFallback' else nullcontext(),
    ):
        async with agent.iter('When does the store open?') as run:
            async for node in run:  # pragma: no branch
                if Agent.is_model_request_node(node):  # pragma: no branch
                    async with node.stream(run.ctx) as stream:
                        async for event in stream:
                            seen.append(event)
                            if isinstance(event, ModelResponseRejectedEvent):
                                await stream.cancel()
                                cancelled.append(stream.cancelled)
                        cancelled.append(stream.cancelled)
                    break

    assert summarize(seen) == [('text', ANNOUNCEMENT), ('rejected', ANNOUNCEMENT, 1, 1)]
    assert cancelled == [True, True]


async def test_stream_text_deltas_do_not_carry_the_rejected_texts_state_into_the_next_attempt():
    """A native tool call that starts the next attempt doesn't interrupt the rejected attempt's text.

    `stream_text(delta=True)` adds a separator where a native tool call interrupts text, but the rejected response's
    text is another response's.
    """
    second = ModelResponse(
        parts=[NativeToolCallPart(tool_name='web_search', args={}, tool_call_id='search'), TextPart(ANSWER)],
        model_name='native',
    )
    agent = Agent(announcing_model(), capabilities=[ReattemptAnnouncements(CompletedStreamModel(second))])
    deltas: list[str] = []

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with agent.iter('When does the store open?') as run:
            async for node in run:
                if Agent.is_model_request_node(node):
                    async with node.stream(run.ctx) as stream:
                        deltas = [text async for text in stream.stream_text(delta=True, debounce_by=None)]

    assert deltas == [ANNOUNCEMENT, ANSWER]


async def test_next_attempt_rejected_with_model_retry_does_not_hand_over_its_stream_again():
    """An attempt after a rejection that `after_model_request` rejects with `ModelRetry` ends the step's stream.

    The stream of that attempt was handed over once, so the rejection that follows has no other attempt's stream to
    read, rather than the same exhausted one over and over.
    """
    asked: list[int] = []

    async def bad_then_answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        asked.append(len(messages))
        yield ANSWER if len(messages) > 1 else 'BAD'

    @dataclass
    class RetryBad(AbstractCapability[Any]):
        async def after_model_request(
            self, ctx: RunContext[Any], *, request_context: ModelRequestContext, response: ModelResponse
        ) -> ModelResponse:
            if response.text == 'BAD':
                raise ModelRetry(FEEDBACK)
            return response

    second = FunctionModel(stream_function=bad_then_answer, model_name='second')
    agent = Agent(announcing_model(), capabilities=[ReattemptAnnouncements(second), RetryBad()])

    events = await collect(agent)

    assert summarize(events) == [
        ('text', ANNOUNCEMENT),
        ('rejected', ANNOUNCEMENT, 1, 1),
        ('text', 'BAD'),
        ('rejected', 'BAD', 1, 2),
        ('text', ANNOUNCEMENT),
        ('rejected', ANNOUNCEMENT, 2, 1),
        ('text', ANSWER),
        ('output', ANSWER),
    ]
