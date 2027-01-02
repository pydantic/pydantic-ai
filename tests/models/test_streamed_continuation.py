"""End-to-end tests for streamed model continuations driven through the full agent graph.

These are unit tests rather than VCR tests for two reasons: `FunctionModel` cannot emit a
*suspended streaming* segment (the input a real continuation needs), and a cassette wouldn't
reliably protect this behavior anyway — our VCR matchers aren't sensitive to the reindex payload,
so a regression in the accumulate-vs-replace offset boundary could still match an existing recording
and pass green. So these tests use a small scripted streaming model (`_ScriptedModel`) whose
`request`/`request_stream` return a `suspended → complete` chain. Driving
`agent.run`/`agent.run_stream`/`agent.iter` against it exercises the continuation loop inside
`ModelRequestNode`: the streamed composite stitches every segment into one `AgentStream`,
model-request hooks fire once around the whole chain, usage is summed once, and cancellation kills
the server-side job without requesting further segments.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal, cast

import pytest

from pydantic_ai import Agent, Conversation, capture_run_messages
from pydantic_ai._agent_graph import _interrupted_stream_response  # pyright: ignore[reportPrivateUsage]
from pydantic_ai._context_size import context_input_tokens, mark_context_input_tokens
from pydantic_ai._run_context import RunContext
from pydantic_ai.capabilities import AbstractCapability, Hooks, ModelFallback
from pydantic_ai.capabilities.instrumentation import Instrumentation
from pydantic_ai.exceptions import (
    ModelAPIError,
    SkipModelRequest,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.messages import (
    AgentStreamEvent,
    ModelMessage,
    ModelRequest,
    ModelRequestAttempt,
    ModelResponse,
    ModelResponseStreamEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import (
    CompletedStreamedResponse,
    Model,
    ModelRequestContext,
    ModelRequestParameters,
    StreamedResponse,
)
from pydantic_ai.models._continuation import (
    _ContinuationStreamedResponse,
    billed_beyond,
    usage_beyond,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import DeferredToolResults
from pydantic_ai.usage import RequestUsage, RunUsage, UsageLimits
from pydantic_graph import End

from .._inline_snapshot import snapshot
from ..conftest import try_import

with try_import() as otel_imports_successful:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

_TIMESTAMP = datetime(2024, 1, 1, tzinfo=UTC)


@dataclass
class _StreamSegment:
    """One scripted `request_stream` call: the text parts it streams and the segment's metadata."""

    texts: list[str]
    state: Literal['suspended', 'complete']
    provider_response_id: str
    input_tokens: int
    output_tokens: int
    cost: Decimal | None = None
    context_input_tokens: int | None = None


@dataclass
class _ScriptedStreamedResponse(StreamedResponse):
    """Streams a segment's text parts through the parts manager, exposing scripted metadata via `get()`."""

    _segment: _StreamSegment = field(default=None)  # type: ignore[assignment]
    _model_name: str = 'scripted'
    _provider_name: str = 'scripted'
    _timestamp: datetime = _TIMESTAMP

    def __post_init__(self) -> None:
        segment = self._segment
        # Populate metadata up front so the composite can resolve replace-vs-accumulate on the first
        # reindexable event, mirroring a real provider stream that knows its id from the start.
        self.provider_response_id = segment.provider_response_id
        self.state = segment.state
        if segment.context_input_tokens is not None:
            mark_context_input_tokens(self, segment.context_input_tokens)
        self._usage = RequestUsage(
            input_tokens=segment.input_tokens, output_tokens=segment.output_tokens, cost=segment.cost
        )

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        for index, text in enumerate(self._segment.texts):
            # An empty delta opens the part (`PartStartEvent`); the content follows (`PartDeltaEvent`).
            for event in self._parts_manager.handle_text_delta(vendor_part_id=index, content=''):
                yield event
            for event in self._parts_manager.handle_text_delta(vendor_part_id=index, content=text):
                yield event

    async def close_stream(self) -> None:
        pass

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def provider_url(self) -> str:
        return 'scripted'

    @property
    def timestamp(self) -> datetime:
        return self._timestamp


class _ScriptedModel(Model):
    """A `Model` whose `request`/`request_stream` replay scripted `suspended → complete` chains."""

    def __init__(
        self,
        *,
        responses: list[ModelResponse] | None = None,
        segments: list[_StreamSegment] | None = None,
        model_name: str = 'scripted',
        provider_name: str = 'scripted',
        timestamp: datetime = _TIMESTAMP,
    ) -> None:
        super().__init__()
        self._responses = responses or []
        self._segments = segments or []
        self._model_name = model_name
        self.provider_name = provider_name
        self.timestamp = timestamp
        self.request_calls = 0
        self.request_stream_calls = 0
        self.cancelled: list[ModelResponse] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def system(self) -> str:
        return 'scripted'

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        self.request_calls += 1
        return self._responses.pop(0)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        self.request_stream_calls += 1
        segment = self._segments.pop(0)
        yield _ScriptedStreamedResponse(
            model_request_parameters,
            _segment=segment,
            _model_name=self.model_name,
            _provider_name=self.provider_name,
            _timestamp=self.timestamp,
        )

    async def cancel_suspended_response(self, response: ModelResponse) -> None:
        self.cancelled.append(response)


def _suspended(
    *,
    texts: list[str],
    provider_response_id: str,
    input_tokens: int,
    output_tokens: int,
    cost: Decimal | None = None,
) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart(content=t) for t in texts],
        model_name='scripted',
        provider_name='scripted',
        provider_response_id=provider_response_id,
        usage=RequestUsage(input_tokens=input_tokens, output_tokens=output_tokens, cost=cost),
        state='suspended',
        timestamp=_TIMESTAMP,
    )


def _continuation_model(
    stream: bool,
    usages: list[RequestUsage],
    *,
    model_name: str = 'scripted',
    provider_name: str = 'scripted',
    timestamp: datetime = _TIMESTAMP,
) -> _ScriptedModel:
    states: list[Literal['suspended', 'complete']] = []
    for index in range(len(usages)):
        states.append('complete' if index == len(usages) - 1 else 'suspended')
    if stream:
        segments = [
            _StreamSegment([text], state, f'r{index}', usage.input_tokens, usage.output_tokens, usage.cost)
            for index, (text, state, usage) in enumerate(zip('abc', states, usages, strict=True), start=1)
        ]
        return _ScriptedModel(
            segments=segments, model_name=model_name, provider_name=provider_name, timestamp=timestamp
        )

    responses = [
        ModelResponse(
            parts=[TextPart(text)],
            model_name=model_name,
            provider_name=provider_name,
            provider_response_id=f'r{index}',
            usage=usage,
            state=state,
            timestamp=timestamp,
        )
        for index, (text, state, usage) in enumerate(zip('abc', states, usages, strict=True), start=1)
    ]
    return _ScriptedModel(responses=responses, model_name=model_name, provider_name=provider_name, timestamp=timestamp)


async def _collect_stream_events(agent: Agent[None, str], prompt: str, **iter_kwargs: Any) -> list[AgentStreamEvent]:
    """Drive `agent.iter`, streaming each `ModelRequestNode`, and collect the raw stream events."""
    events: list[AgentStreamEvent] = []
    async with agent.iter(prompt, **iter_kwargs) as run:
        node = run.next_node
        while not isinstance(node, End):
            if Agent.is_model_request_node(node):
                async with node.stream(run.ctx) as stream:
                    async for event in stream:
                        events.append(event)
            node = await run.next(node)
    return events


def _part_indices(events: list[AgentStreamEvent]) -> list[tuple[str, int]]:
    return [
        (type(event).__name__, event.index) for event in events if isinstance(event, (PartStartEvent, PartDeltaEvent))
    ]


async def test_streamed_accumulate_offsets_part_indices() -> None:
    """Anthropic-shape accumulate: the second segment's parts get offset indices with no collision."""
    model = _ScriptedModel(
        segments=[
            _StreamSegment(
                texts=['A', 'B'], state='suspended', provider_response_id='r1', input_tokens=5, output_tokens=2
            ),
            _StreamSegment(texts=['C'], state='complete', provider_response_id='r2', input_tokens=3, output_tokens=4),
        ]
    )
    assert model.model_name == 'scripted'
    assert model.system == 'scripted'
    agent = Agent(model)

    events = await _collect_stream_events(agent, 'go')

    # First segment keeps indices [0, 1]; the second segment is offset past them to [2].
    assert _part_indices(events) == snapshot(
        [
            ('PartStartEvent', 0),
            ('PartDeltaEvent', 0),
            ('PartStartEvent', 1),
            ('PartDeltaEvent', 1),
            ('PartStartEvent', 2),
            ('PartDeltaEvent', 2),
        ]
    )
    assert model.request_stream_calls == 2


async def test_streamed_replace_reuses_part_indices() -> None:
    """OpenAI-shape replace (same provider_response_id): the second segment reuses the index space."""
    model = _ScriptedModel(
        segments=[
            _StreamSegment(texts=['X'], state='suspended', provider_response_id='r1', input_tokens=5, output_tokens=2),
            _StreamSegment(
                texts=['X', 'Y'], state='complete', provider_response_id='r1', input_tokens=8, output_tokens=6
            ),
        ]
    )
    agent = Agent(model)

    events = await _collect_stream_events(agent, 'go')

    # Offset stays 0: the second segment reuses indices [0, 1] rather than appending.
    assert _part_indices(events) == snapshot(
        [
            ('PartStartEvent', 0),
            ('PartDeltaEvent', 0),
            ('PartStartEvent', 0),
            ('PartDeltaEvent', 0),
            ('PartStartEvent', 1),
            ('PartDeltaEvent', 1),
        ]
    )


async def test_streamed_continuation_merges_into_one_message() -> None:
    """The stitched stream produces a single final message with all accumulated parts in order."""
    model = _ScriptedModel(
        segments=[
            _StreamSegment(
                texts=['first '], state='suspended', provider_response_id='r1', input_tokens=5, output_tokens=2
            ),
            _StreamSegment(
                texts=['second'], state='complete', provider_response_id='r2', input_tokens=3, output_tokens=4
            ),
        ]
    )
    agent = Agent(model)

    async with agent.run_stream('go') as result:
        output = await result.get_output()

    assert output == snapshot('first second')
    messages = result.all_messages()
    assert len(messages) == snapshot(2)  # one request, one merged response
    merged = messages[-1]
    assert isinstance(merged, ModelResponse)
    assert [p.content for p in merged.parts if isinstance(p, TextPart)] == snapshot(['first ', 'second'])
    assert merged.state == 'complete'


@pytest.mark.parametrize('stream', [False, True])
async def test_hooks_fire_once_around_continuation_chain(stream: bool) -> None:
    """`before`/`after`/`wrap` model-request hooks fire exactly once across a suspended → complete chain.

    `after_model_request` must receive the final merged response, not an intermediate suspended one.
    """
    hooks = Hooks()
    calls: list[str] = []
    after_responses: list[ModelResponse] = []

    @hooks.on.before_model_request
    async def _before(ctx: RunContext[Any], request_context: ModelRequestContext) -> ModelRequestContext:
        calls.append('before')
        return request_context

    @hooks.on.model_request
    async def _wrap(ctx: RunContext[Any], *, request_context: ModelRequestContext, handler: Any) -> ModelResponse:
        calls.append('wrap')
        return await handler(request_context)

    @hooks.on.after_model_request
    async def _after(
        ctx: RunContext[Any], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        calls.append('after')
        after_responses.append(response)
        return response

    def _make_model() -> _ScriptedModel:
        if stream:
            return _ScriptedModel(
                segments=[
                    _StreamSegment(
                        texts=['a'], state='suspended', provider_response_id='r1', input_tokens=5, output_tokens=2
                    ),
                    _StreamSegment(
                        texts=['b'], state='complete', provider_response_id='r2', input_tokens=3, output_tokens=4
                    ),
                ]
            )
        return _ScriptedModel(
            responses=[
                _suspended(texts=['a'], provider_response_id='r1', input_tokens=5, output_tokens=2),
                ModelResponse(
                    parts=[TextPart(content='b')],
                    model_name='scripted',
                    provider_response_id='r2',
                    usage=RequestUsage(input_tokens=3, output_tokens=4),
                ),
            ]
        )

    agent = Agent(_make_model(), capabilities=[hooks])

    if stream:
        async with agent.run_stream('go') as result:
            await result.get_output()
    else:
        await agent.run('go')

    assert calls == snapshot(['wrap', 'before', 'after'])
    # The single `after_model_request` call sees the final merged (complete) response.
    assert len(after_responses) == 1
    assert after_responses[0].state == 'complete'
    assert [p.content for p in after_responses[0].parts if isinstance(p, TextPart)] == snapshot(['a', 'b'])


@pytest.mark.parametrize('stream', [False, True])
async def test_usage_summed_once_across_segments(stream: bool) -> None:
    """A multi-segment run sums usage and per-request costs exactly once."""
    # Before 2026-03-13, Claude Opus 4.6 input pricing doubles above 200k tokens. Each request below
    # stays in the base tier; incorrectly pricing their merged 300k tokens would double the input cost.
    model = _continuation_model(
        stream,
        [RequestUsage(input_tokens=100_000, output_tokens=n) for n in (3, 4, 5)],
        model_name='claude-opus-4-6',
        provider_name='anthropic',
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
    )
    agent = Agent(model)

    if stream:
        async with agent.run_stream('go') as result:
            await result.get_output()
        usage = result.usage
    else:
        run_result = await agent.run('go')
        usage = run_result.usage

    assert usage.requests == snapshot(1)
    assert usage.input_tokens == snapshot(300000)
    assert usage.output_tokens == snapshot(12)
    assert usage.cost == snapshot(Decimal('1.500300'))


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize(
    ('costs', 'expected_calls'),
    [([Decimal('0.012')] * 3, 1), ([Decimal('0.006')] * 3, 2)],
)
async def test_cost_limit_mid_continuation_cancels_job(
    stream: bool,
    costs: list[Decimal],
    expected_calls: int,
) -> None:
    """Each billed segment is checked individually and cumulatively before another request."""

    model = _continuation_model(stream, [RequestUsage(input_tokens=1, output_tokens=1, cost=cost) for cost in costs])

    agent = Agent(model)
    limits = UsageLimits(cost_limit=Decimal('0.01'))
    with pytest.raises(UsageLimitExceeded, match='cost_limit'):
        if stream:
            async with agent.run_stream('go', usage_limits=limits) as result:
                await result.get_output()
        else:
            await agent.run('go', usage_limits=limits)

    # Cancelled exactly once: the streamed composite's own cancel leaves nothing for the graph to cancel again.
    assert [response.provider_response_id for response in model.cancelled] == [f'r{expected_calls}']
    assert model.cancelled[0].state == 'suspended'
    if stream:
        assert model.request_stream_calls == expected_calls
    else:
        assert model.request_calls == expected_calls


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize(
    ('output_tokens_limit', 'expected_texts'),
    [
        pytest.param(150, ['a', 'b'], id='mid-chain'),
        pytest.param(250, ['a', 'b', 'c'], id='completed-merge'),
    ],
)
async def test_usage_limit_on_a_continuation_keeps_the_merged_response(
    stream: bool, output_tokens_limit: int, expected_texts: list[str]
) -> None:
    """A continued response that crosses a token or cost limit is kept in the captured history, as `'interrupted'`.

    Its segments were billed, so a run resumed from the captured messages doesn't request them again. It's
    `'interrupted'`, not `'suspended'`, as the run cancelled the job and stopped before acting on it. The scripted
    stream reports a segment's usage before its text, so the streamed response keeps only the text before the trip.
    """
    model = _continuation_model(stream, [RequestUsage(input_tokens=1, output_tokens=100)] * 3)
    agent = Agent(model)
    limits = UsageLimits(output_tokens_limit=output_tokens_limit)
    usage = RunUsage()
    with capture_run_messages() as messages, pytest.raises(UsageLimitExceeded, match='output_tokens_limit'):
        if stream:
            async with agent.run_stream('go', usage_limits=limits, usage=usage) as result:
                await result.get_output()
        else:
            await agent.run('go', usage_limits=limits, usage=usage)

    response = messages[-1]
    assert isinstance(response, ModelResponse)
    assert response.state == 'interrupted'
    texts = [part.content for part in response.parts if isinstance(part, TextPart)]
    assert texts == (expected_texts[:-1] + [''] if stream else expected_texts)
    # The kept response is the merge through the segment the limit stopped on, with every segment's billed usage.
    assert response.provider_response_id == f'r{len(expected_texts)}'
    assert response.usage == RequestUsage(input_tokens=len(expected_texts), output_tokens=100 * len(expected_texts))
    # Keeping the response in history doesn't bill it again: the run counts each segment once.
    assert (usage.input_tokens, usage.output_tokens) == (len(expected_texts), 100 * len(expected_texts))


@pytest.mark.parametrize('stream', [False, True])
async def test_cost_limit_mid_continuation_prices_the_segment_before_checking(stream: bool) -> None:
    """A segment that reports no cost of its own is priced before the check, so one over the limit alone stops the turn."""
    model = _continuation_model(
        stream,
        [RequestUsage(input_tokens=100_000, output_tokens=n) for n in (3, 4, 5)],
        model_name='claude-opus-4-6',
        provider_name='anthropic',
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
    )
    agent = Agent(model)
    limits = UsageLimits(cost_limit=Decimal('0.4'))
    with pytest.raises(UsageLimitExceeded, match='cost_limit'):
        if stream:
            async with agent.run_stream('go', usage_limits=limits) as result:
                await result.get_output()
        else:
            await agent.run('go', usage_limits=limits)

    assert [response.provider_response_id for response in model.cancelled] == ['r1']
    if stream:
        assert model.request_stream_calls == 1
    else:
        assert model.request_calls == 1


@pytest.mark.parametrize('stream', [False, True])
async def test_carried_cost_is_checked_before_resuming_suspended_history(stream: bool) -> None:
    """A conversation whose carried usage is already over the limit is refused before the model is called again.

    The suspended response's cost belongs to the run that produced it, so it reaches the resuming run's
    limits through the usage that run carries in, not through the response.
    """
    seed = _suspended(
        texts=['partial'],
        provider_response_id='r1',
        input_tokens=1,
        output_tokens=1,
        cost=Decimal('0.02'),
    )
    history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='go')]), seed]
    if stream:
        model = _ScriptedModel(segments=[_StreamSegment(['done'], 'complete', 'r2', input_tokens=1, output_tokens=1)])
    else:
        model = _ScriptedModel(responses=[ModelResponse(parts=[TextPart('done')])])

    agent = Agent(model)
    carried = RunUsage(requests=1, input_tokens=1, output_tokens=1, cost=Decimal('0.02'))
    limits = UsageLimits(cost_limit=Decimal('0.01'))
    with pytest.raises(UsageLimitExceeded, match='cost_limit'):
        if stream:
            async with agent.run_stream(message_history=history, usage=carried, usage_limits=limits):
                pass
        else:
            await agent.run(message_history=history, usage=carried, usage_limits=limits)

    assert model.request_stream_calls == 0
    assert model.request_calls == 0


@pytest.mark.parametrize('stream', [False, True])
async def test_resuming_suspended_history_does_not_count_its_cost_again(stream: bool) -> None:
    """Without carried usage, a resumed run's limits see only what it billed, not the response it resumed."""
    seed = _suspended(
        texts=['partial'],
        provider_response_id='r1',
        input_tokens=1,
        output_tokens=1,
        cost=Decimal('0.02'),
    )
    history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='go')]), seed]
    segment = _StreamSegment(['done'], 'complete', 'r2', input_tokens=2, output_tokens=1, cost=Decimal('0.003'))
    if stream:
        model = _ScriptedModel(segments=[segment])
    else:
        model = _ScriptedModel(
            responses=[
                ModelResponse(
                    parts=[TextPart('done')],
                    provider_response_id='r2',
                    usage=RequestUsage(input_tokens=2, output_tokens=1, cost=Decimal('0.003')),
                )
            ]
        )
    limits = UsageLimits(cost_limit=Decimal('0.01'))

    if stream:
        async with Agent(model).run_stream(message_history=history, usage_limits=limits) as result:
            await result.get_output()
        usage = result.usage
    else:
        usage = (await Agent(model).run(message_history=history, usage_limits=limits)).usage

    assert (usage.input_tokens, usage.output_tokens, usage.cost) == (2, 1, Decimal('0.003'))


@pytest.mark.parametrize('stream', [False, True])
async def test_resuming_unpriced_suspended_history_counts_what_the_run_billed(stream: bool) -> None:
    """A resumed response saved without its cost is priced before it's merged, so the run counts the new segment's cost."""
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    seed = ModelResponse(
        parts=[TextPart('partial')],
        model_name='claude-opus-4-6',
        provider_name='anthropic',
        provider_response_id='r1',
        usage=RequestUsage(input_tokens=100_000, output_tokens=3),
        state='suspended',
        timestamp=timestamp,
    )
    history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='go')]), seed]
    # Anthropic `pause_turn`: the next segment is a separately billed request, under a new response id.
    model = _ScriptedModel(
        responses=[
            replace(
                seed,
                parts=[TextPart('done')],
                provider_response_id='r2',
                usage=RequestUsage(input_tokens=100_000, output_tokens=4),
                state='complete',
            )
        ],
        segments=[_StreamSegment(['done'], 'complete', 'r2', input_tokens=100_000, output_tokens=4)],
        model_name='claude-opus-4-6',
        provider_name='anthropic',
        timestamp=timestamp,
    )

    if stream:
        async with Agent(model).run_stream(message_history=history) as result:
            await result.get_output()
        usage = result.usage
        messages = result.all_messages()
    else:
        run_result = await Agent(model).run(message_history=history)
        usage = run_result.usage
        messages = run_result.all_messages()

    assert usage.cost == snapshot(Decimal('0.500100'))
    response = messages[-1]
    assert isinstance(response, ModelResponse)
    assert response.usage.cost == snapshot(Decimal('1.000175'))


async def test_cancel_mid_continuation_cancels_job_and_stops() -> None:
    """Cancelling between segments cancels the server-side job once and requests no further segment."""
    model = _ScriptedModel(
        segments=[
            _StreamSegment(
                texts=['a', 'b'],
                state='suspended',
                provider_response_id='r1',
                input_tokens=5,
                output_tokens=2,
            ),
            _StreamSegment(texts=['c'], state='complete', provider_response_id='r2', input_tokens=3, output_tokens=4),
        ]
    )
    agent = Agent(model)

    async with agent.iter('go') as run:
        node = run.next_node
        while not isinstance(node, End):  # pragma: no branch
            if Agent.is_model_request_node(node):
                async with node.stream(run.ctx) as stream:
                    iterator = stream.__aiter__()
                    await iterator.__anext__()  # start the first (suspended) segment
                    await stream.cancel()
                    async for _ in iterator:  # draining must not request the second segment
                        pass
                    assert stream.response.state == 'interrupted'
                break
            node = await run.next(node)

    assert len(model.cancelled) == 1
    assert model.cancelled[0].provider_response_id == 'r1'
    assert model.request_stream_calls == 1  # the second segment was never requested


@pytest.mark.parametrize('stream', [False, True])
async def test_resume_from_trailing_suspended_history(stream: bool) -> None:
    """A history ending in a suspended response resumes via continuation; hooks fire once."""
    hooks = Hooks()
    calls: list[str] = []

    @hooks.on.before_model_request
    async def _before(ctx: RunContext[Any], request_context: ModelRequestContext) -> ModelRequestContext:
        calls.append('before')
        return request_context

    @hooks.on.after_model_request
    async def _after(
        ctx: RunContext[Any], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        calls.append('after')
        return response

    suspended = _suspended(texts=['partial '], provider_response_id='r1', input_tokens=5, output_tokens=2)
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='go')]),
        suspended,
    ]

    if stream:
        model: Model = _ScriptedModel(
            segments=[
                _StreamSegment(
                    texts=['done'], state='complete', provider_response_id='r2', input_tokens=3, output_tokens=4
                ),
            ]
        )
    else:

        def _model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('done')], provider_response_id='r2')

        model = FunctionModel(_model_fn)

    agent = Agent(model, capabilities=[hooks])

    if stream:
        async with agent.run_stream(message_history=history) as result:
            output = await result.get_output()
        new_messages = result.new_messages()
    else:
        run_result = await agent.run(message_history=history)
        output = run_result.output
        new_messages = run_result.new_messages()

    assert 'done' in output
    # Only the final merged response is new (the suspended response was resumed, not re-recorded).
    assert len(new_messages) == snapshot(1)
    merged = new_messages[0]
    assert isinstance(merged, ModelResponse)
    assert merged.state == 'complete'
    # Hooks fire once around the resumed chain.
    assert calls == snapshot(['before', 'after'])


async def test_resume_hook_rewriting_persistent_history_trims_the_suspended_seed() -> None:
    class PersistRequestView(AbstractCapability[Any]):
        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            ctx.messages[:] = request_context.messages
            return request_context

    suspended = _suspended(texts=['partial '], provider_response_id='r1', input_tokens=5, output_tokens=2)
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='go')]),
        suspended,
    ]
    result = await Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('done')], provider_response_id='r2')),
        capabilities=[PersistRequestView()],
    ).run(message_history=history)

    assert result.output == 'done'
    assert (
        sum(isinstance(message, ModelResponse) and message.state == 'suspended' for message in result.all_messages())
        == 0
    )


@pytest.mark.parametrize('stream', [False, True])
async def test_resume_wrap_short_circuit_replaces_suspended_response_in_history(stream: bool) -> None:
    """A `wrap_model_request` short-circuit on a resumed run must not leave the suspended
    response dangling in history: the replacement response is appended after the base history,
    exactly as it would be for a completed continuation."""
    hooks = Hooks()

    @hooks.on.model_request
    async def _wrap(ctx: RunContext[Any], *, request_context: ModelRequestContext, handler: Any) -> ModelResponse:
        raise SkipModelRequest(ModelResponse(parts=[TextPart('cached')]))

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='go')]),
        _suspended(texts=['partial '], provider_response_id='r1', input_tokens=5, output_tokens=2),
    ]
    agent = Agent(FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('never called')])), capabilities=[hooks])

    if stream:
        async with agent.run_stream(message_history=history) as result:
            output = await result.get_output()
        all_messages = result.all_messages()
        new_messages = result.new_messages()
    else:
        run_result = await agent.run(message_history=history)
        output = run_result.output
        all_messages = run_result.all_messages()
        new_messages = run_result.new_messages()

    assert output == 'cached'
    assert [type(m).__name__ for m in all_messages] == ['ModelRequest', 'ModelResponse']
    replacement = all_messages[-1]
    assert isinstance(replacement, ModelResponse)
    assert replacement.state == 'complete'
    assert [type(m).__name__ for m in new_messages] == ['ModelResponse']


async def test_new_prompt_after_trailing_suspended_history_errors() -> None:
    """A new prompt on top of a suspended-ending history is rejected, not silently started as a fresh turn.

    Falling through to a new request would abandon the paused turn and leak the provider's server-side
    job; the caller must resume it (run with the suspended history and no new prompt) first.
    """
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='go')]),
        _suspended(texts=['partial '], provider_response_id='r1', input_tokens=5, output_tokens=2),
    ]
    agent = Agent(FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('done')])))

    with pytest.raises(UserError, match='ends in a suspended response'):
        await agent.run('new prompt', message_history=history)


async def test_nonstream_continuation_cancel_failure_preserves_original_error() -> None:
    """A failing cancel during a non-streamed continuation must not mask the error that aborted the run.

    If `request()` raises mid-continuation and cancelling the suspended job then also raises (e.g. a
    transport error from the provider's cancel call), the caller must still see the original error, and
    the cancel must have been attempted (best-effort teardown of the server-side job).
    """

    class _CancelFailsModel(WrapperModel):
        def __init__(self, wrapped: Model) -> None:
            super().__init__(wrapped)
            self.cancel_attempts = 0

        async def cancel_suspended_response(self, response: ModelResponse) -> None:
            self.cancel_attempts += 1
            raise RuntimeError('cleanup failure')

    calls = 0

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(parts=[TextPart('paused')], state='suspended')
        raise RuntimeError('original failure')

    model = _CancelFailsModel(FunctionModel(fn))
    agent = Agent(model)

    with pytest.raises(RuntimeError, match='original failure'):
        await agent.run('go')

    assert model.cancel_attempts == 1


class _RecordingCancelModel(WrapperModel):
    """A `WrapperModel` that records every `cancel_suspended_response` call."""

    def __init__(self, wrapped: Model) -> None:
        super().__init__(wrapped)
        self.cancelled: list[ModelResponse] = []

    async def cancel_suspended_response(self, response: ModelResponse) -> None:
        self.cancelled.append(response)

    def continuation_delay(self, response: ModelResponse) -> float | None:
        if (response.provider_details or {}).get('background'):
            return 0.5
        return None


async def test_nonstream_cancel_during_retry_sleep_cancels_job() -> None:
    """A cancellation during the inter-poll retry sleep cancels the suspended job and propagates the error.

    The sleep between continuation polls sits outside the request's cancel guard, so a `CancelledError`
    raised while parked in it must still tear down the server-side job before propagating, or the
    background job leaks.
    """

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('paused')], state='suspended', provider_details={'background': True})

    model = _RecordingCancelModel(FunctionModel(fn))
    agent = Agent(model)

    async def _cancel_during_sleep(delay: float) -> None:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError), Agent.using_sleep(_cancel_during_sleep):
        await agent.run('go')

    assert len(model.cancelled) == 1
    assert model.cancelled[0].state == 'suspended'


async def test_nonstream_max_generation_continuations_cancels_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hitting the max-continuations limit cancels the still-suspended job before raising, so it doesn't leak."""
    monkeypatch.setattr('pydantic_ai._agent_graph.MAX_GENERATION_CONTINUATIONS', 2)

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('paused')], state='suspended')

    model = _RecordingCancelModel(FunctionModel(fn))
    agent = Agent(model)

    with pytest.raises(UnexpectedModelBehavior, match='suspended more than the maximum'):
        await agent.run('go')

    assert len(model.cancelled) == 1
    assert model.cancelled[0].state == 'suspended'


async def test_nonstream_usage_limit_mid_continuation_cancels_job() -> None:
    """A token-limit trip on a still-suspended merged response cancels the job before raising, so it doesn't leak.

    The provisional usage check between non-streamed continuation segments sits outside the request's
    cancel guard; without cancelling here, hitting the limit mid-chain would leave the background job
    running (billing, unresumable, uncancellable). Mirrors the streamed composite's
    `test_check_usage_error_cancels_suspended_job`.
    """

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('paused')], state='suspended', usage=RequestUsage(input_tokens=1, output_tokens=100)
        )

    model = _RecordingCancelModel(FunctionModel(fn))
    agent = Agent(model)

    # First segment alone is 100 output tokens; the merge with the second trips the 150 limit.
    with pytest.raises(UsageLimitExceeded):
        await agent.run('go', usage_limits=UsageLimits(output_tokens_limit=150))

    assert len(model.cancelled) == 1
    assert model.cancelled[0].state == 'suspended'


@pytest.mark.parametrize('resumed', [False, True])
async def test_nonstream_usage_limit_mid_continuation_keeps_billed_usage(resumed: bool) -> None:
    """A continuation that trips a limit leaves the usage billed so far on the run's usage.

    A resumed run counts only what it billed itself, not the suspended response it resumed from history. The
    response is kept in history, so it counts as the run's one request step, and on a resumed run it replaces the
    suspended response it continued.
    """

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('paused')], state='suspended', usage=RequestUsage(input_tokens=100, output_tokens=1)
        )

    history: list[ModelMessage] | None = None
    if resumed:
        seed = ModelResponse(
            parts=[TextPart('earlier')], state='suspended', usage=RequestUsage(input_tokens=1000, output_tokens=10)
        )
        history = [ModelRequest(parts=[UserPromptPart(content='go')]), seed]
    usage = RunUsage()
    with capture_run_messages() as messages, pytest.raises(UsageLimitExceeded):
        await Agent(FunctionModel(fn)).run(
            None if resumed else 'go',
            message_history=history,
            usage=usage,
            usage_limits=UsageLimits(input_tokens_limit=5),
        )

    assert usage == RunUsage(requests=1, input_tokens=100, output_tokens=1)
    responses = [message for message in messages if isinstance(message, ModelResponse)]
    assert [
        (response.state, [part.content for part in response.parts if isinstance(part, TextPart)])
        for response in responses
    ] == [('interrupted', ['earlier', 'paused'] if resumed else ['paused'])]
    assert messages[-1] is responses[0]


async def test_nonstream_usage_limit_on_completed_merge_does_not_cancel() -> None:
    """A token-limit trip on an already-`'complete'` final merge raises without cancelling anything.

    The cancel guard is scoped to `state == 'suspended'`: once the chain resolves to a completed response
    there's no live server-side job to tear down, so hitting the limit on that final merge must just
    propagate — cancelling a finished job would be spurious (and for OpenAI a 400)."""
    calls = 0

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        state: Literal['suspended', 'complete'] = 'suspended' if calls == 1 else 'complete'
        return ModelResponse(parts=[TextPart('x')], state=state, usage=RequestUsage(input_tokens=1, output_tokens=100))

    model = _RecordingCancelModel(FunctionModel(fn))
    agent = Agent(model)

    # The second (final) segment completes the turn; the merged 200 output tokens then trips the 150 limit.
    with pytest.raises(UsageLimitExceeded):
        await agent.run('go', usage_limits=UsageLimits(output_tokens_limit=150))

    assert model.cancelled == []


async def test_error_on_first_streamed_segment_propagates_from_consumer_and_cancels_wrap() -> None:
    """A streamed model error after the first event surfaces in the consumer task and cancels the model-request wrapper.

    An error before the first event is raised while the stream is primed instead, where an
    `on_model_request_error` hook can still handle it: see `test_model_request_attempts.py`.
    """

    @dataclass
    class _ExplodingStream(StreamedResponse):
        async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
            for event in self._parts_manager.handle_text_delta(vendor_part_id=0, content='partial'):
                yield event
            raise RuntimeError('stream exploded')

        async def close_stream(self) -> None:
            pass

        @property
        def model_name(self) -> str:
            return 'scripted'

        @property
        def provider_name(self) -> str:
            return 'scripted'

        @property
        def provider_url(self) -> str:
            return 'scripted'

        @property
        def timestamp(self) -> datetime:
            return _TIMESTAMP

    class _ExplodingModel(_ScriptedModel):
        @asynccontextmanager
        async def request_stream(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
            run_context: RunContext[Any] | None = None,
        ) -> AsyncGenerator[StreamedResponse]:
            yield _ExplodingStream(model_request_parameters)

    hooks = Hooks()
    calls: list[str] = []

    @hooks.on.model_request
    async def _wrap(ctx: RunContext[Any], *, request_context: ModelRequestContext, handler: Any) -> ModelResponse:
        calls.append('wrap:before')
        try:
            return await handler(request_context)
        except asyncio.CancelledError:
            calls.append('wrap:cancelled')
            raise

    @hooks.on.model_request_error
    async def _on_error(
        ctx: RunContext[Any], *, request_context: ModelRequestContext, error: Exception
    ) -> ModelResponse:
        calls.append('on_error')  # pragma: no cover
        raise error  # pragma: no cover

    agent = Agent(_ExplodingModel(), capabilities=[hooks])

    with pytest.raises(RuntimeError, match='stream exploded'):
        async with agent.run_stream('go') as result:
            await result.get_output()

    assert calls == ['wrap:before', 'wrap:cancelled']


@pytest.mark.parametrize('stream', [False, True])
async def test_resume_history_without_preceding_request(stream: bool) -> None:
    """Resuming a history whose base messages contain no `ModelRequest` leaves `resumed_request` unset.

    A completed response precedes the suspended one, with no `ModelRequest` anywhere in the base
    history, so the reverse scan for the resumed request finds nothing and falls through.
    """
    prior = ModelResponse(parts=[TextPart('earlier')], model_name='scripted', provider_response_id='r0')
    suspended = _suspended(texts=['partial '], provider_response_id='r1', input_tokens=5, output_tokens=2)
    history: list[ModelMessage] = [prior, suspended]

    if stream:
        model: Model = _ScriptedModel(
            segments=[
                _StreamSegment(
                    texts=['done'], state='complete', provider_response_id='r2', input_tokens=3, output_tokens=4
                ),
            ]
        )
    else:

        def _model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('done')], provider_response_id='r2')

        model = FunctionModel(_model_fn)

    agent = Agent(model)

    if stream:
        async with agent.run_stream(message_history=history) as result:
            output = await result.get_output()
    else:
        output = (await agent.run(message_history=history)).output

    assert 'done' in output


async def test_resume_hook_dropping_suspended_response_errors() -> None:
    """A `before_model_request` hook that strips the trailing suspended response breaks the resume precondition."""
    hooks = Hooks()

    @hooks.on.before_model_request
    async def _before(ctx: RunContext[Any], request_context: ModelRequestContext) -> ModelRequestContext:
        # Remove the trailing suspended response so the processed history no longer ends in one.
        return replace(request_context, messages=request_context.messages[:-1])

    suspended = _suspended(texts=['partial '], provider_response_id='r1', input_tokens=5, output_tokens=2)
    history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='go')]), suspended]

    agent = Agent(FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('done')])), capabilities=[hooks])

    with pytest.raises(UserError, match='must end with a suspended'):
        await agent.run(message_history=history)


@pytest.mark.parametrize('hook', ['before', 'wrap'])
@pytest.mark.parametrize('stream', [False, True])
async def test_resume_hook_run_context_messages_remain_persistent(
    hook: Literal['before', 'wrap'], stream: bool
) -> None:
    """Resume bookkeeping must not replace persistent history from request-only messages."""
    hooks = Hooks()
    marker = ModelRequest(parts=[UserPromptPart(content='persistent marker')])

    def update_history(ctx: RunContext[Any]) -> None:
        ctx.messages.insert(0, marker)

    if hook == 'before':

        @hooks.on.before_model_request
        async def _before(ctx: RunContext[Any], request_context: ModelRequestContext) -> ModelRequestContext:
            update_history(ctx)
            return request_context

    else:

        @hooks.on.model_request
        async def _wrap(ctx: RunContext[Any], *, request_context: ModelRequestContext, handler: Any) -> ModelResponse:
            update_history(ctx)
            return await handler(request_context)

    suspended = _suspended(texts=['partial '], provider_response_id='r1', input_tokens=5, output_tokens=2)
    history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='go')]), suspended]
    if stream:
        model: Model = _ScriptedModel(
            segments=[
                _StreamSegment(
                    texts=['done'], state='complete', provider_response_id='r2', input_tokens=3, output_tokens=4
                )
            ]
        )
    else:
        model = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('done')]))

    agent = Agent(model, capabilities=[hooks])
    if stream:
        async with agent.run_stream(message_history=history) as result:
            await result.get_output()
            all_messages = result.all_messages()
    else:
        all_messages = (await agent.run(message_history=history)).all_messages()

    assert marker in all_messages


async def test_streaming_wrap_error_propagates() -> None:
    """A `model_request` (wrap) hook raising a non-retry error in the streaming short-circuit propagates it."""
    hooks = Hooks()

    @hooks.on.model_request
    async def _wrap(ctx: RunContext[Any], *, request_context: ModelRequestContext, handler: Any) -> ModelResponse:
        raise RuntimeError('wrap boom')  # never calls the handler → streaming short-circuit path

    model = _ScriptedModel(
        segments=[
            _StreamSegment(texts=['x'], state='complete', provider_response_id='r1', input_tokens=1, output_tokens=1),
        ]
    )
    agent = Agent(model, capabilities=[hooks])

    with pytest.raises(RuntimeError, match='wrap boom'):
        async with agent.run_stream('go'):
            pass


@pytest.mark.parametrize('stream', [False, True])
async def test_background_poll_survives_past_max_generation_continuations(
    stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A replace-style (same-id) background poll chain isn't killed by `MAX_GENERATION_CONTINUATIONS`.

    Each poll of a still-pending background job re-fetches the *same* job (shared `provider_response_id`),
    so it must not count against the accumulate ceiling that guards a runaway `pause_turn` model — a
    healthy background job that legitimately runs long has to be allowed to finish.
    """
    monkeypatch.setattr('pydantic_ai._agent_graph.MAX_GENERATION_CONTINUATIONS', 3)

    poll_count = 8  # far past the strict cap of 3
    if stream:
        segments = [
            _StreamSegment(texts=[], state='suspended', provider_response_id='job1', input_tokens=1, output_tokens=0)
            for _ in range(poll_count)
        ]
        segments.append(
            _StreamSegment(
                texts=['done'], state='complete', provider_response_id='job1', input_tokens=1, output_tokens=1
            )
        )
        model = _ScriptedModel(segments=segments)
    else:
        responses = [
            ModelResponse(
                parts=[],
                model_name='scripted',
                provider_response_id='job1',
                usage=RequestUsage(input_tokens=1, output_tokens=0),
                state='suspended',
                timestamp=_TIMESTAMP,
            )
            for _ in range(poll_count)
        ]
        responses.append(
            ModelResponse(
                parts=[TextPart('done')],
                model_name='scripted',
                provider_response_id='job1',
                usage=RequestUsage(input_tokens=1, output_tokens=1),
            )
        )
        model = _ScriptedModel(responses=responses)

    agent = Agent(model)

    if stream:
        async with agent.run_stream('go') as result:
            output = await result.get_output()
    else:
        output = (await agent.run('go')).output

    assert 'done' in output
    # The chain completed without raising `UnexpectedModelBehavior` and without cancelling the healthy job.
    assert model.cancelled == []


async def test_streamed_background_detach_records_suspended_and_resumes() -> None:
    """A streamed background run detached mid-flight records `state='suspended'` and resumes later.

    Kicking off a long background job over streaming, walking away (stop iterating, no `cancel()`), and
    resuming from the persisted history must work — consistent with the non-streaming path. Detaching
    leaves the server-side job alive (no cancel), records the trailing response as resumable
    `'suspended'`, and feeding that history back into a fresh run issues the continuation.
    """
    model = _ScriptedModel(
        segments=[
            _StreamSegment(
                texts=['partial '], state='suspended', provider_response_id='job1', input_tokens=5, output_tokens=2
            ),
            # Same id → a background poll would replace, not accumulate; never reached (we detach first).
            _StreamSegment(
                texts=['done'], state='complete', provider_response_id='job1', input_tokens=8, output_tokens=6
            ),
        ]
    )
    agent = Agent(model)

    recorded: list[ModelMessage] = []
    async with agent.iter('go') as run:
        node = run.next_node
        while not isinstance(node, End):  # pragma: no branch
            if Agent.is_model_request_node(node):
                async with node.stream(run.ctx) as stream:
                    iterator = stream.__aiter__()
                    await iterator.__anext__()  # first (suspended) background segment now in flight
                    # Detach: stop iterating WITHOUT cancelling.
                assert stream.response.state == 'suspended'
                recorded = run.ctx.state.message_history[:]
                break
            node = await run.next(node)

    # Detaching left the server-side job alive (no cancel) and requested no further poll.
    assert model.cancelled == []
    assert model.request_stream_calls == 1
    # The recorded trailing response is a resumable suspended response.
    assert isinstance(recorded[-1], ModelResponse)
    assert recorded[-1].state == 'suspended'
    assert recorded[-1].provider_response_id == 'job1'

    # Resume: feed the persisted suspended history to a fresh run; it must issue the continuation.
    resume_model = _ScriptedModel(
        segments=[
            _StreamSegment(
                texts=['done'], state='complete', provider_response_id='job1', input_tokens=8, output_tokens=6
            ),
        ]
    )
    resume_agent = Agent(resume_model)
    async with resume_agent.run_stream(message_history=recorded) as result:
        output = await result.get_output()
    new_messages = result.new_messages()

    assert 'done' in output
    assert resume_model.request_stream_calls == 1  # it resumed the turn rather than erroring or starting fresh
    # Only the final merged (complete) response is new; the suspended response was resumed, not re-recorded.
    assert len(new_messages) == snapshot(1)
    assert isinstance(new_messages[-1], ModelResponse)
    assert new_messages[-1].state == 'complete'


@pytest.mark.parametrize('polled', [False, True], ids=['continued', 'polled'])
async def test_nonstream_model_change_chain_counts_against_strict_ceiling(
    polled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model-change replace chain is bound by `MAX_GENERATION_CONTINUATIONS`, not the poll backstop.

    Also when the model waits between segments: only a batch request, whose model bounds its own polls, is
    counted as a poll under a new ID.

    Each suspended segment reports a different `model_name`, so the merge *replaces* — but as *fresh*
    generation, not a same-id re-poll of one background job. It must therefore count against the strict
    cap (the runaway guard) rather than inherit the generous same-id backstop, and cancel the still-live
    job before raising.
    """
    monkeypatch.setattr('pydantic_ai._agent_graph.MAX_GENERATION_CONTINUATIONS', 2)

    def _suspended_model_change(model_name: str, provider_response_id: str) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('x')],
            model_name=model_name,
            provider_response_id=provider_response_id,
            usage=RequestUsage(input_tokens=1, output_tokens=1),
            state='suspended',
            timestamp=_TIMESTAMP,
        )

    # Three fresh suspensions under different models — past the strict cap of 2, which the generous same-id
    # background-poll backstop (1000) would otherwise let sail through.
    model = _ScriptedModel(
        responses=[
            _suspended_model_change('m1', 'r1'),
            _suspended_model_change('m2', 'r2'),
            _suspended_model_change('m3', 'r3'),
        ]
    )
    if polled:

        def poll_at_once(response: ModelResponse) -> float:
            return 0.0

        monkeypatch.setattr(model, 'continuation_delay', poll_at_once)
    agent = Agent(model)

    with pytest.raises(UnexpectedModelBehavior, match=r"Model response 'r3' was suspended more than the maximum"):
        await agent.run('go')

    # The still-suspended job was cancelled before the raise, so it doesn't leak.
    assert len(model.cancelled) == 1
    assert model.cancelled[0].provider_response_id == 'r3'


async def test_call_tools_node_rejects_suspended_response() -> None:
    """Driving `CallToolsNode` with a suspended response raises `UserError` instead of finalizing on partial output.

    After a streamed background run is detached under `agent.iter`, the trailing suspended response is
    persisted and `ModelRequestNode.run()` hands it to a `CallToolsNode`. A user who keeps driving the
    graph would otherwise have `CallToolsNode` treat the partial text as completed output — ending the run
    on a mid-turn answer while the server-side job keeps running. The guard rejects it, symmetric with
    `UserPromptNode`'s suspended guard.
    """
    model = _ScriptedModel(
        segments=[
            _StreamSegment(
                texts=['partial '], state='suspended', provider_response_id='job1', input_tokens=5, output_tokens=2
            ),
        ]
    )
    agent = Agent(model)

    async with agent.iter('go') as run:
        user_prompt_node = run.next_node
        assert not isinstance(user_prompt_node, End)
        node = await run.next(user_prompt_node)  # UserPromptNode → ModelRequestNode
        assert Agent.is_model_request_node(node)
        async with node.stream(run.ctx) as stream:
            iterator = stream.__aiter__()
            await iterator.__anext__()  # first (suspended) background segment now in flight
            # Detach: stop iterating WITHOUT cancelling.
        assert stream.response.state == 'suspended'

        # Keep driving: `ModelRequestNode.run()` returns a `CallToolsNode` holding the suspended response.
        call_tools_node = await run.next(node)
        assert Agent.is_call_tools_node(call_tools_node)
        with pytest.raises(UserError, match='suspended model response'):
            await run.next(call_tools_node)


async def test_run_stream_background_output_is_complete() -> None:
    """`run_stream` over a suspended→complete background job yields the COMPLETE output, not the partial.

    The suspended first segment streams partial text (and its own recognized `FinalResultEvent`), but the
    turn's final output is the terminal segment's — `run_stream`'s `get_output()` drains the whole chain
    before validating, so it never finalizes the run on the mid-turn partial.
    """
    model = _ScriptedModel(
        segments=[
            _StreamSegment(
                texts=['partial'], state='suspended', provider_response_id='job1', input_tokens=1, output_tokens=1
            ),
            # Same id → the terminal segment *replaces* the partial with the full answer.
            _StreamSegment(
                texts=['complete answer'],
                state='complete',
                provider_response_id='job1',
                input_tokens=1,
                output_tokens=1,
            ),
        ]
    )
    agent = Agent(model)

    async with agent.run_stream('go') as result:
        output = await result.get_output()

    assert output == snapshot('complete answer')
    assert model.request_stream_calls == 2  # it polled the job to completion, not stopped on the partial


async def test_run_stream_early_break_records_suspended_and_resumes() -> None:
    """Walking away from a streamed background job (`run_stream` break, no `cancel()`) keeps it resumable.

    Exiting `run_stream` after an early break sends `GeneratorExit` into the model-request stream. Only the
    graph can tell that apart from a genuine downstream failure: it records the trailing response as
    resumable `'suspended'` (not `'interrupted'`) and leaves the server-side job alive, mirroring the
    non-streaming detach. Feeding the persisted history to a fresh run issues the continuation.
    """
    model = _ScriptedModel(
        segments=[
            _StreamSegment(
                texts=['partial '], state='suspended', provider_response_id='job1', input_tokens=5, output_tokens=2
            ),
            _StreamSegment(
                texts=['done'], state='complete', provider_response_id='job1', input_tokens=8, output_tokens=6
            ),
        ]
    )
    agent = Agent(model)

    with capture_run_messages() as messages:
        async with agent.run_stream('go') as result:
            async for _ in result.stream_text(delta=True, debounce_by=None):  # pragma: no branch
                break  # walk away mid background job WITHOUT cancelling

    # Detaching left the server-side job alive (no cancel) and requested no further poll.
    assert model.cancelled == []
    assert model.request_stream_calls == 1
    # The persisted trailing response is a resumable suspended response.
    assert isinstance(messages[-1], ModelResponse)
    assert messages[-1].state == 'suspended'
    assert messages[-1].provider_response_id == 'job1'

    # Resume: feed the persisted suspended history to a fresh run; it issues the continuation.
    resume_model = _ScriptedModel(
        segments=[
            _StreamSegment(
                texts=['done'], state='complete', provider_response_id='job1', input_tokens=8, output_tokens=6
            ),
        ]
    )
    async with Agent(resume_model).run_stream(message_history=messages) as result:
        output = await result.get_output()
    assert 'done' in output
    assert resume_model.request_stream_calls == 1


async def test_interrupted_later_segment_cost_is_checked_before_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    def finalize(response: ModelResponse) -> None:
        if response.usage.cost is None:
            response.usage.cost = Decimal(response.usage.input_tokens) / 1000

    monkeypatch.setattr('pydantic_ai._agent_graph.fill_response_cost', finalize)
    model = _ScriptedModel(
        segments=[
            _StreamSegment(['first'], 'suspended', 'r1', input_tokens=6, output_tokens=1, cost=Decimal('0.006')),
            _StreamSegment(['second'], 'suspended', 'r2', input_tokens=5, output_tokens=1),
        ]
    )

    with capture_run_messages() as messages:
        async with Agent(model).run_stream('go') as result:
            async for _ in result.stream_text(delta=True, debounce_by=None):
                if model.request_stream_calls == 2:
                    break

    response = messages[-1]
    assert isinstance(response, ModelResponse)
    assert response.state == 'suspended'

    assert response.usage.cost == Decimal('0.011')
    assert result.usage.cost == Decimal('0.011')

    resume_model = _ScriptedModel(
        responses=[ModelResponse(parts=[TextPart('done')], usage=RequestUsage(cost=Decimal('0.001')))]
    )
    with pytest.raises(UsageLimitExceeded, match='cost_limit'):
        await Agent(resume_model).run(
            message_history=messages, usage=result.usage, usage_limits=UsageLimits(cost_limit=Decimal('0.01'))
        )
    assert resume_model.request_calls == 0


_RESUMED_SHAPES: dict[str, tuple[list[_StreamSegment], int]] = {
    # What the resuming run requests after the walk-away, and the tokens the provider billed for the whole turn.
    # Anthropic `pause_turn`: every segment is a separately billed request, under a new response id.
    'pause-turn': ([_StreamSegment(['b'], 'complete', 'r2', input_tokens=8, output_tokens=6)], 7 + 14),
    # OpenAI background mode: polls of one job, whose final response reports the job's cumulative usage.
    'background-poll': ([_StreamSegment(['b'], 'complete', 'r1', input_tokens=8, output_tokens=6)], 14),
    'three-segment': (
        [
            _StreamSegment(['b'], 'suspended', 'r2', input_tokens=4, output_tokens=1),
            _StreamSegment(['c'], 'complete', 'r3', input_tokens=3, output_tokens=1),
        ],
        7 + 5 + 4,
    ),
}


def _resuming_model(stream: bool, segments: list[_StreamSegment]) -> _ScriptedModel:
    if stream:
        return _ScriptedModel(segments=list(segments))
    return _ScriptedModel(
        responses=[
            ModelResponse(
                parts=[TextPart(text) for text in segment.texts],
                model_name='scripted',
                provider_response_id=segment.provider_response_id,
                usage=RequestUsage(input_tokens=segment.input_tokens, output_tokens=segment.output_tokens),
                state=segment.state,
            )
            for segment in segments
        ]
    )


async def _walk_away() -> tuple[list[ModelMessage], RunUsage]:
    """Walk away from a streamed turn the provider suspended after billing 7 tokens, leaving it to resume."""
    model = _ScriptedModel(segments=[_StreamSegment(['a'], 'suspended', 'r1', input_tokens=5, output_tokens=2)])
    with capture_run_messages() as messages:
        async with Agent(model).run_stream('go') as result:
            async for _ in result.stream_text(delta=True, debounce_by=None):  # pragma: no branch
                break
    assert isinstance(messages[-1], ModelResponse) and messages[-1].state == 'suspended'
    return list(messages), result.usage


async def _resume(stream: bool, segments: list[_StreamSegment], **kwargs: Any) -> tuple[RunUsage, ModelResponse]:
    agent = Agent(_resuming_model(stream, segments))
    if stream:
        async with agent.run_stream(**kwargs) as result:
            await result.get_output()
        usage, messages = result.usage, result.all_messages()
    else:
        run_result = await agent.run(**kwargs)
        usage, messages = run_result.usage, run_result.all_messages()
    response = messages[-1]
    assert isinstance(response, ModelResponse) and response.state == 'complete'
    return usage, response


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('shape', list(_RESUMED_SHAPES))
async def test_walk_away_and_resume_count_what_the_provider_billed(shape: str, stream: bool) -> None:
    """The run that walked away counted the suspended response, so the run that resumes it counts only the rest."""
    segments, billed = _RESUMED_SHAPES[shape]
    messages, walked_away = await _walk_away()
    assert walked_away.total_tokens == 7

    resumed, response = await _resume(stream, segments, message_history=messages)

    assert walked_away.total_tokens + resumed.total_tokens == billed
    # The committed response still covers the whole turn, as it replaced the suspended one in history.
    assert response.usage.total_tokens == billed


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('shape', list(_RESUMED_SHAPES))
@pytest.mark.parametrize('carry', ['usage', 'conversation'])
async def test_resuming_with_carried_usage_caps_the_conversation_total(shape: str, stream: bool, carry: str) -> None:
    """Carried into the resuming run, the conversation's usage reaches the provider's total, and limits cap that."""
    segments, billed = _RESUMED_SHAPES[shape]
    messages, walked_away = await _walk_away()
    # The tightest cap the conversation's true total stays within.
    limits = UsageLimits(total_tokens_limit=billed)
    if carry == 'usage':
        kwargs: dict[str, Any] = {'message_history': messages, 'usage': walked_away}
    else:
        kwargs = {'conversation': Conversation(messages=messages, usage=walked_away)}

    resumed, _ = await _resume(stream, segments, usage_limits=limits, **kwargs)

    assert resumed.total_tokens == billed


@pytest.mark.skipif(not otel_imports_successful(), reason='opentelemetry-sdk not installed')
@pytest.mark.parametrize('shape', list(_RESUMED_SHAPES))
async def test_walk_away_and_resume_spans_report_what_the_provider_billed(shape: str) -> None:
    """Summed over a trace, the `chat` and agent run spans of a walk-away and its resume report the turn once."""
    segments, billed = _RESUMED_SHAPES[shape]
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    instrument = InstrumentationSettings(tracer_provider=tracer_provider)

    model = _ScriptedModel(segments=[_StreamSegment(['a'], 'suspended', 'r1', input_tokens=5, output_tokens=2)])
    with capture_run_messages() as messages:
        async with Agent(model, capabilities=[Instrumentation(settings=instrument)]).run_stream('go') as result:
            async for _ in result.stream_text(delta=True, debounce_by=None):  # pragma: no branch
                break
    async with Agent(
        _ScriptedModel(segments=list(segments)), capabilities=[Instrumentation(settings=instrument)]
    ).run_stream(message_history=messages) as result:
        await result.get_output()

    def reported_tokens(prefix: str, input_key: str, output_key: str) -> int:
        return sum(
            int(cast(int, (span.attributes or {}).get(input_key, 0)))
            + int(cast(int, (span.attributes or {}).get(output_key, 0)))
            for span in exporter.get_finished_spans()
            if span.name.startswith(prefix)
        )

    assert reported_tokens('chat ', 'gen_ai.usage.input_tokens', 'gen_ai.usage.output_tokens') == billed
    assert (
        reported_tokens(
            'invoke_agent ', 'gen_ai.aggregated_usage.input_tokens', 'gen_ai.aggregated_usage.output_tokens'
        )
        == billed
    )


@pytest.mark.parametrize('stream', [False, True])
async def test_resumed_run_does_not_count_the_attempts_of_the_response_it_resumes(stream: bool) -> None:
    """Attempts that failed before the suspended response were counted with it, by the run that produced it."""
    rejected = ModelRequestAttempt(
        model_name='rejected',
        outcome='rejected',
        timestamp=_TIMESTAMP,
        duration=timedelta(0),
        usage=RequestUsage(input_tokens=100, output_tokens=10),
    )
    seed = replace(
        _suspended(texts=['a'], provider_response_id='r1', input_tokens=5, output_tokens=2),
        failed_attempts=[rejected],
    )
    history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='go')]), seed]

    resumed, response = await _resume(stream, _RESUMED_SHAPES['pause-turn'][0], message_history=history)

    assert resumed.total_tokens == 14
    assert response.failed_attempts == [rejected]


@pytest.mark.parametrize('shape', list(_RESUMED_SHAPES))
async def test_resumed_stream_live_usage_counts_only_what_it_billed(shape: str) -> None:
    """Mid-stream, a resumed run's live usage leaves out the suspended response the run that walked away counted."""
    segments, billed = _RESUMED_SHAPES[shape]
    messages, walked_away = await _walk_away()

    live: list[int] = []
    async with Agent(_ScriptedModel(segments=list(segments))).run_stream(message_history=messages) as result:
        async for _ in result.stream_text(delta=True, debounce_by=None):
            live.append(result.usage.total_tokens)

    assert live
    # Each reading is what this run billed so far, never more than the turn's rest.
    assert all(tokens <= billed - walked_away.total_tokens for tokens in live)
    assert result.usage.total_tokens == billed - walked_away.total_tokens


async def test_resumed_stream_usage_before_its_first_segment_is_zero() -> None:
    """Before the resumed stream opens a segment, it has billed nothing, whatever the suspended response it resumes."""
    messages, _ = await _walk_away()
    agent = Agent(_ScriptedModel(segments=list(_RESUMED_SHAPES['pause-turn'][0])))

    async with agent.iter(message_history=messages) as run:
        first = run.next_node
        assert not isinstance(first, End)
        node = await run.next(first)
        assert Agent.is_model_request_node(node)
        async with node.stream(run.ctx) as stream:
            assert stream.usage.total_tokens == 0
            async for _ in stream:
                pass

    assert run.usage.total_tokens == 14


class _ReplayedModel(_ScriptedModel):
    """Serves each response already complete, as durable execution does."""

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        yield CompletedStreamedResponse(
            self._responses.pop(0), model_request_parameters=model_request_parameters, replay_events=True
        )


async def _assert_token_reads_match_the_snapshot(model: Model, **kwargs: Any) -> list[int]:
    """After every event, what token limits read equals what the full response snapshot holds.

    This reads private state because the claim is that two internal ways of reading it agree.
    """
    context_sizes: list[int] = []
    async with Agent(model).iter(**kwargs) as run:
        node = run.next_node
        while not isinstance(node, End):
            if Agent.is_model_request_node(node):
                async with node.stream(run.ctx) as stream:
                    async for _ in stream:
                        raw = stream._raw_stream_response  # pyright: ignore[reportPrivateUsage]
                        assert isinstance(raw, _ContinuationStreamedResponse)
                        full = raw.get()
                        assert raw.usage == billed_beyond(full, raw.initial_suspended_response).usage
                        partless = raw._response_without_parts()  # pyright: ignore[reportPrivateUsage]
                        assert context_input_tokens(partless) == context_input_tokens(full)
                        context_sizes.append(context_input_tokens(partless))
            node = await run.next(node)
    return context_sizes


@pytest.mark.parametrize('resumed', [False, True])
@pytest.mark.parametrize('shape', list(_RESUMED_SHAPES))
async def test_live_token_reads_match_the_response_snapshot(shape: str, resumed: bool) -> None:
    first, *rest = _RESUMED_SHAPES[shape][0]
    model = _ScriptedModel(segments=[replace(first, context_input_tokens=3), *rest])
    kwargs: dict[str, Any] = {'user_prompt': 'go'}
    if resumed:
        kwargs = {'message_history': (await _walk_away())[0]}

    context_sizes = await _assert_token_reads_match_the_snapshot(model, **kwargs)

    # The first segment's mark, not its input tokens, is what was read.
    assert context_sizes[0] == 3


@pytest.mark.parametrize('resumed', [False, True])
async def test_live_token_reads_of_a_replayed_response_match_its_snapshot(resumed: bool) -> None:
    response = ModelResponse(parts=[TextPart('a'), TextPart('b')], usage=RequestUsage(input_tokens=9, output_tokens=2))
    mark_context_input_tokens(response, 4)

    kwargs: dict[str, Any] = {'user_prompt': 'go'}
    if resumed:
        kwargs = {'message_history': (await _walk_away())[0]}

    context_sizes = await _assert_token_reads_match_the_snapshot(_ReplayedModel(responses=[response]), **kwargs)

    assert set(context_sizes) == {4}


def test_usage_beyond_subtracts_every_counter() -> None:
    """`usage_beyond` is the field-by-field inverse of `RequestUsage.incr`, except for an unknown baseline cost.

    Unit-tested directly: no scripted response in the `Agent`-level resume tests above carries `details`, a
    provider-specific counter or a known cost on both sides, so they don't reach those parts of the subtraction.
    """
    usage = RequestUsage(input_tokens=10, cache_read_tokens=4, details={'reasoning_tokens': 3}, cost=Decimal('0.5'))
    usage.__dict__['provider_note'] = 'kept'
    baseline = RequestUsage(input_tokens=6, cache_read_tokens=1, details={'reasoning_tokens': 1, 'gone': 2})

    beyond = usage_beyond(usage, baseline)

    assert (beyond.input_tokens, beyond.cache_read_tokens) == (4, 3)
    assert beyond.details == {'reasoning_tokens': 2, 'gone': -2}
    # An unknown baseline cost leaves the cost as reported.
    assert beyond.cost == Decimal('0.5')
    assert beyond.__dict__['provider_note'] == 'kept'
    # The usage it was given, such as the merged response's in history, is left as it was.
    assert usage.details == {'reasoning_tokens': 3}
    assert usage.input_tokens == 10
    assert usage_beyond(usage, RequestUsage(cost=Decimal('0.2'))).cost == Decimal('0.3')


async def test_run_stream_downstream_error_interrupts_and_cancels_job() -> None:
    """A genuine downstream error during `run_stream` interrupts the turn and cancels the still-live job.

    Unlike a walk-away detach, an exception raised by the consumer is a real failure: the graph records the
    trailing response as non-resumable `'interrupted'` and best-effort cancels the server-side job so it
    doesn't leak, mirroring the non-streaming cancel-on-error policy.
    """
    model = _ScriptedModel(
        segments=[
            _StreamSegment(
                texts=['partial '], state='suspended', provider_response_id='job1', input_tokens=5, output_tokens=2
            ),
            _StreamSegment(
                texts=['done'], state='complete', provider_response_id='job1', input_tokens=8, output_tokens=6
            ),
        ]
    )
    agent = Agent(model)

    with capture_run_messages() as messages:
        with pytest.raises(ValueError, match='downstream boom'):
            async with agent.run_stream('go') as result:
                async for _ in result.stream_text(delta=True, debounce_by=None):  # pragma: no branch
                    raise ValueError('downstream boom')

    assert isinstance(messages[-1], ModelResponse)
    assert messages[-1].state == 'interrupted'  # non-resumable
    # The still-live background job was cancelled best-effort so it doesn't leak.
    assert len(model.cancelled) == 1
    assert model.cancelled[0].provider_response_id == 'job1'


class _FailingContinuationModel(_ScriptedModel):
    """A `_ScriptedModel` whose continuation request (every `request_stream` after the first) fails."""

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        if self.request_stream_calls:
            raise ModelAPIError('scripted', 'continuation failed')
        async with super().request_stream(messages, model_settings, model_request_parameters, run_context) as response:
            yield response


async def test_run_stream_continuation_error_cancels_job_once() -> None:
    """A continuation request that fails mid-`run_stream` cancels the suspended job exactly once.

    The streamed composite cancels the job itself when a later segment fails, so the response it then
    reports must not look like a resumable detach, or the graph's interrupted-stream path cancels it again.
    """
    model = _FailingContinuationModel(
        segments=[
            _StreamSegment(texts=[], state='suspended', provider_response_id='job1', input_tokens=5, output_tokens=2)
        ]
    )

    with capture_run_messages() as messages:
        with pytest.raises(ModelAPIError, match='continuation failed'):
            # The suspended segment streams no output, so opening the stream already reaches the failing continuation.
            async with Agent(model).run_stream('go'):
                pass  # pragma: no cover

    assert [response.provider_response_id for response in model.cancelled] == ['job1']
    assert isinstance(messages[-1], ModelResponse)
    assert messages[-1].state == 'interrupted'  # non-resumable: the job is gone


async def test_iter_node_stream_early_break_records_suspended() -> None:
    """Breaking out of a `ModelRequestNode` stream via `agent.iter` mid-suspended-segment detaches.

    Unlike the `run_stream` early break (which records via the composite's own detach path), exiting a
    `node.stream(...)` context sends `GeneratorExit` into the graph's model-request stream, where
    `_interrupted_stream_response` records the trailing response as resumable `'suspended'` and leaves
    the server-side job alive — the graph-level detach branch.
    """
    model = _ScriptedModel(
        segments=[
            _StreamSegment(
                texts=['partial '], state='suspended', provider_response_id='job1', input_tokens=5, output_tokens=2
            ),
            _StreamSegment(
                texts=['done'], state='complete', provider_response_id='job1', input_tokens=8, output_tokens=6
            ),
        ]
    )
    agent = Agent(model)

    with capture_run_messages() as messages:
        async with agent.iter('go') as run:
            node = run.next_node
            assert not isinstance(node, End)
            node = await run.next(node)
            assert Agent.is_model_request_node(node)
            async with node.stream(run.ctx) as stream:
                async for _ in stream:  # pragma: no branch
                    break  # walk away mid suspended segment, without cancelling

    assert model.cancelled == []  # detach left the job alive
    assert isinstance(messages[-1], ModelResponse)
    assert messages[-1].state == 'suspended'  # resumable
    assert messages[-1].provider_response_id == 'job1'


def test_interrupted_stream_response_detach_vs_error() -> None:
    """`_interrupted_stream_response`: a `GeneratorExit` walk-away with a suspended partial is a
    resumable detach (`'suspended'`); any other error is a genuine failure (`'interrupted'`), whose
    still-live job the graph then best-effort cancels.

    Unit-tested directly on the graph helper: whether the `GeneratorExit`-vs-error branch fires depends on
    stream-teardown ordering (which handle is closed first) that the `run_stream`/`iter` early-break tests
    above don't deterministically drive, so the branch itself is pinned here.
    """
    suspended = _suspended(texts=['partial '], provider_response_id='job1', input_tokens=1, output_tokens=1)

    detached = _interrupted_stream_response(GeneratorExit(), suspended)
    assert detached.state == 'suspended'
    # A detach is resumed rather than acted on, so it isn't marked as skipping `after_model_request`.
    assert detached.metadata is None
    failed = _interrupted_stream_response(RuntimeError('boom'), suspended)
    assert failed.state == 'interrupted'
    assert failed.metadata == {'__pydantic_ai__': {'after_model_request_skipped': True}}


async def test_cancel_through_wrapper_model_delegates() -> None:
    """Cancelling a continuation on a `WrapperModel` forwards `cancel_suspended_response` to the wrapped model."""
    inner = _ScriptedModel(
        segments=[
            _StreamSegment(
                texts=['a', 'b'],
                state='suspended',
                provider_response_id='r1',
                input_tokens=5,
                output_tokens=2,
            ),
            _StreamSegment(texts=['c'], state='complete', provider_response_id='r2', input_tokens=3, output_tokens=4),
        ]
    )
    agent = Agent(WrapperModel(inner))

    async with agent.run_stream('go') as result:
        async for _ in result.stream_text(delta=True, debounce_by=None):  # pragma: no branch
            break  # first (suspended) segment now in flight
        await result.cancel()

    assert len(inner.cancelled) == 1
    assert inner.cancelled[0].provider_response_id == 'r1'


async def test_usage_limit_on_a_continuation_an_error_hook_replaced_stays_out_of_history() -> None:
    """The continued response a limit stopped on isn't kept when an error hook replaced it and the step still ends on the limit.

    Here `ModelFallback` rejects the hook's response, and the chain then raises the limit its attempts exceeded.
    """

    @dataclass
    class RecoverWithNope(AbstractCapability[Any]):
        async def on_model_request_error(
            self, ctx: RunContext[Any], *, request_context: ModelRequestContext, error: Exception
        ) -> ModelResponse:
            return ModelResponse(parts=[TextPart('nope')])

    def reject_nope(response: ModelResponse) -> bool:
        return any(isinstance(part, TextPart) and part.content == 'nope' for part in response.parts)

    model = _continuation_model(False, [RequestUsage(input_tokens=1, output_tokens=100)] * 3)
    agent = Agent(model, capabilities=[RecoverWithNope(), ModelFallback(model, fallback_on=reject_nope)])
    with capture_run_messages() as messages, pytest.raises(UsageLimitExceeded, match='output_tokens_limit'):
        await agent.run('go', usage_limits=UsageLimits(output_tokens_limit=150))

    assert [type(message) for message in messages] == [ModelRequest]


async def test_usage_limit_on_a_continuation_is_not_acted_on_when_resumed() -> None:
    """A run resumed from a continued response a limit stopped mid-request doesn't run its tool calls.

    The limit stopped the request before `after_model_request` saw the response, so a run resumed with no new
    prompt closes out its calls and sends a fresh request instead, and `deferred_tool_results` can't answer them.

    It isn't a VCR test: what it checks is the agent graph's handling of a usage limit hit on a continued response
    and of the history that leaves, which no provider exchange decides, and a recording couldn't hit the limit at
    the same point mid-continuation on replay.
    """
    tools_run: list[str] = []
    calls = 0

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls > 2:
            return ModelResponse(parts=[TextPart('fresh')])
        parts = [TextPart('paused')] if calls == 1 else [ToolCallPart('do_work', {}, tool_call_id='call-1')]
        return ModelResponse(parts=parts, state='suspended', usage=RequestUsage(input_tokens=1, output_tokens=100))

    agent = Agent(FunctionModel(fn))

    @agent.tool_plain
    def do_work() -> str:
        tools_run.append('do_work')  # pragma: no cover
        return 'worked'  # pragma: no cover

    with capture_run_messages() as messages, pytest.raises(UsageLimitExceeded, match='output_tokens_limit'):
        await agent.run('go', usage_limits=UsageLimits(output_tokens_limit=150))
    kept = messages[-1]
    assert isinstance(kept, ModelResponse)
    assert kept.state == 'interrupted'
    assert [call.tool_call_id for call in kept.tool_calls] == ['call-1']

    with pytest.raises(UserError, match='cut off before its checks ran'):
        await agent.run(message_history=messages, deferred_tool_results=DeferredToolResults(approvals={'call-1': True}))

    result = await agent.run(message_history=messages)
    assert tools_run == []
    assert result.output == 'fresh'
    closed_out = result.all_messages()[2]
    assert isinstance(closed_out, ModelRequest)
    assert [(part.tool_call_id, part.outcome) for part in closed_out.parts if isinstance(part, ToolReturnPart)] == [
        ('call-1', 'interrupted')
    ]


@pytest.mark.parametrize('complete_is_current', [False, True])
async def test_get_output_after_leaving_replayed_continuation(complete_is_current: bool) -> None:
    """A replayed segment holds its whole response, but a suspended one is not the whole of the model's."""
    suspended = _suspended(texts=['Hello'], provider_response_id='r1', input_tokens=1, output_tokens=1)
    complete = ModelResponse(
        parts=[TextPart(', world')], model_name='scripted', provider_name='scripted', provider_response_id='r2'
    )
    agent = Agent(_ReplayedModel(responses=[suspended, complete]))
    async with agent.run_stream('go') as result:
        texts = result.stream_text(debounce_by=None)
        assert await anext(texts) == 'Hello'
        if complete_is_current:
            assert await anext(texts) == 'Hello, world'

    if complete_is_current:
        assert await result.get_output() == 'Hello, world'
    else:
        with pytest.raises(UserError, match="The model's response was only partly read"):
            await result.get_output()
