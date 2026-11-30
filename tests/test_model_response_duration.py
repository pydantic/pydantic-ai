"""`ModelResponse.duration`: how long the model took to produce a response, measured where its request is sent."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import Any

import pytest

from pydantic_ai import Agent, ModelMessage, ModelResponse, PartDeltaEvent, RunContext, TextPart
from pydantic_ai.capabilities import ModelFallback, RetryOnModelErrors
from pydantic_ai.exceptions import ModelUnavailableError
from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelResponseStreamEvent
from pydantic_ai.models import ModelRequestParameters, StreamedResponse
from pydantic_ai.models._continuation import merge_responses
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings

from .continuation_utils import ScriptedContinuationModel, ScriptedStreamedResponse, StreamSegment


class Clock:
    """`time` as `pydantic_ai.models` sees it, with a `perf_counter_ns` the test moves forward."""

    def __init__(self) -> None:
        self.ns = 0

    def advance(self, seconds: float) -> None:
        self.ns += int(seconds * 1_000_000_000)

    def perf_counter_ns(self) -> int:
        return self.ns

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr('pydantic_ai.models.time', clock)
    return clock


async def test_a_response_records_how_long_its_request_took(clock: Clock):
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        clock.advance(2)
        return ModelResponse(parts=[TextPart('hello')])

    result = await Agent(FunctionModel(respond)).run('hi')

    response = result.response
    assert response.duration == timedelta(seconds=2)
    # Serialized, it's kept.
    loaded = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(result.all_messages()))
    assert isinstance(loaded[-1], ModelResponse)
    assert loaded[-1].duration == timedelta(seconds=2)
    # It differs between otherwise identical responses, so equality and `repr()` leave it out.
    assert response == replace(response, duration=None)
    assert 'duration' not in repr(response)


async def test_a_response_that_has_a_duration_keeps_it(clock: Clock):
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        clock.advance(2)
        return ModelResponse(parts=[TextPart('hello')], duration=timedelta(seconds=5))

    result = await Agent(FunctionModel(respond)).run('hi')

    assert result.response.duration == timedelta(seconds=5)


async def test_a_streamed_response_is_timed_to_the_providers_last_event(clock: Clock):
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        clock.advance(1)
        yield 'hel'
        clock.advance(1)
        yield 'lo'
        # The provider's tail after its last event, like a usage chunk, counts.
        clock.advance(0.5)

    agent = Agent(FunctionModel(stream_function=stream))
    async with agent.iter('hi') as run:
        async for node in run:
            if Agent.is_model_request_node(node):
                async with node.stream(run.ctx) as events:
                    async for event in events:
                        if isinstance(event, PartDeltaEvent):
                            # A consumer slow to get to the end of the stream after the last event doesn't count.
                            clock.advance(10)

    assert run.result is not None
    assert run.result.response.duration == timedelta(seconds=2.5)


def _failing_once(clock: Clock) -> Callable[[list[ModelMessage], AgentInfo], ModelResponse]:
    """A model function whose first request fails after 3 seconds, and whose later ones answer after 1."""
    calls: list[int] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(len(calls))
        if len(calls) == 1:
            clock.advance(3)
            raise ModelUnavailableError(model_name='flaky', message='unavailable')
        clock.advance(1)
        return ModelResponse(parts=[TextPart('hello')])

    return respond


@pytest.mark.parametrize('kind', ['FallbackModel', 'ModelFallback', 'RetryOnModelErrors'])
async def test_a_response_after_failed_attempts_records_only_its_own(clock: Clock, kind: str):
    respond = _failing_once(clock)
    model = FunctionModel(respond)
    if kind == 'FallbackModel':
        agent = Agent(FallbackModel(model, model))
    elif kind == 'ModelFallback':
        agent = Agent(model, capabilities=[ModelFallback(FunctionModel(respond, model_name='fallback'))])
    else:
        agent = Agent(model, capabilities=[RetryOnModelErrors(initial_delay=0)])

    result = await agent.run('hi')

    response = result.response
    assert response.duration == timedelta(seconds=1)
    assert response.failed_attempts is not None and len(response.failed_attempts) == 1


async def test_a_continued_response_adds_up_its_requests(clock: Clock):
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if isinstance(messages[-1], ModelResponse):
            clock.advance(2)
            return ModelResponse(parts=[TextPart('lo')], provider_response_id='second')
        clock.advance(1)
        return ModelResponse(parts=[TextPart('hel')], state='suspended', provider_response_id='first')

    result = await Agent(FunctionModel(respond)).run('hi')

    assert result.output == 'hello'
    assert result.response.duration == timedelta(seconds=3)


@dataclass
class _TimedStreamedResponse(ScriptedStreamedResponse):
    clock: Clock | None = None
    seconds: float = 0

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        assert self.clock is not None
        self.clock.advance(self.seconds)
        async for event in super()._get_event_iterator():
            yield event


class _TimedSegmentsModel(ScriptedContinuationModel):
    def __init__(self, clock: Clock, segments: list[tuple[StreamSegment, float]]) -> None:
        super().__init__()
        self.clock = clock
        self.timed_segments = segments

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        segment, seconds = self.timed_segments.pop(0)
        yield _TimedStreamedResponse(model_request_parameters, _segment=segment, clock=self.clock, seconds=seconds)


async def test_a_continued_streamed_response_adds_up_its_requests(clock: Clock):
    model = _TimedSegmentsModel(
        clock,
        [
            (StreamSegment(['hel'], 'suspended', 'first', input_tokens=1, output_tokens=1), 1),
            (StreamSegment(['lo'], 'complete', 'second', input_tokens=1, output_tokens=1), 2),
        ],
    )

    async with Agent(model).run_stream('hi') as result:
        assert await result.get_output() == 'hello'

    assert result.response.duration == timedelta(seconds=3)


def test_merging_a_segment_without_a_duration_leaves_it_unknown():
    timed = ModelResponse(parts=[TextPart('hel')], state='suspended', duration=timedelta(seconds=1))
    untimed = ModelResponse(parts=[TextPart('lo')])

    assert merge_responses(timed, untimed).duration is None
    assert merge_responses(untimed, timed).duration is None
