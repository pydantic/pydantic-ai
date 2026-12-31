from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponseStreamEvent,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import CompletedStreamedResponse, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import UsageLimits

pytestmark = [pytest.mark.benchmark]


@pytest.fixture
def blockbuster_enabled() -> bool:
    return False


@pytest.fixture
async def agent() -> Agent[None, str]:
    agent = Agent(TestModel(custom_output_text='ok'))
    await agent.run('hello')
    return agent


async def test_agent_run_without_capabilities(agent: Agent[None, str]) -> None:
    result = await agent.run('hello')
    assert result.output == 'ok'
    assert result.usage.requests == 1


@pytest.fixture(
    params=[
        pytest.param(1000, id='1000-fragments'),
        pytest.param(5000, id='5000-fragments', marks=pytest.mark.codspeed_only),
    ]
)
async def synthetic_history(agent: Agent[None, str], request: pytest.FixtureRequest) -> list[ModelMessage]:
    history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('Earlier question')])]
    history.extend(ModelResponse(parts=[TextPart('A response fragment')]) for _ in range(request.param))
    await agent.run('hello', message_history=history)
    return history


async def test_agent_run_with_synthetic_history(agent: Agent[None, str], synthetic_history: list[ModelMessage]) -> None:
    result = await agent.run('hello', message_history=synthetic_history)
    assert result.output == 'ok'
    assert len(result.all_messages()[1].parts) == len(synthetic_history) - 1


@pytest.fixture(
    params=[pytest.param(1000, id='1000-chunks'), pytest.param(5000, id='5000-chunks', marks=pytest.mark.codspeed_only)]
)
async def captured_text_stream(request: pytest.FixtureRequest) -> tuple[ModelResponse, list[ModelResponseStreamEvent]]:
    async def stream_text(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        for _ in range(request.param):
            yield 'x' * 256

    model = FunctionModel(stream_function=stream_text)
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('hello')])]
    async with model.request_stream(messages, None, ModelRequestParameters()) as stream:
        events = [event async for event in stream]
        return stream.get(), events


@pytest.mark.benchmark(max_time=15)
async def test_replay_text_stream(captured_text_stream: tuple[ModelResponse, list[ModelResponseStreamEvent]]) -> None:
    response, events = captured_text_stream
    stream = CompletedStreamedResponse(
        response, model_request_parameters=ModelRequestParameters(), replay_events=events
    )
    async for _ in stream:
        pass
    assert stream.get() == response


@pytest.fixture(
    params=[pytest.param(50, id='50-steps'), pytest.param(200, id='200-steps', marks=pytest.mark.codspeed_only)]
)
async def many_step_agent(request: pytest.FixtureRequest) -> tuple[Agent[None, str], int]:
    def call_tool_until_done(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) < 2 * request.param:
            return ModelResponse(parts=[ToolCallPart('double', {'x': len(messages)})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(call_tool_until_done))

    @agent.tool_plain
    def double(x: int) -> str:
        return f'{x} doubled is {2 * x}'

    await agent.run('hello', usage_limits=UsageLimits(request_limit=None))
    return agent, request.param


@pytest.mark.benchmark(max_time=15)
async def test_agent_run_with_many_steps(many_step_agent: tuple[Agent[None, str], int]) -> None:
    agent, steps = many_step_agent
    result = await agent.run('hello', usage_limits=UsageLimits(request_limit=None))
    assert result.output == 'done'
    assert result.usage.requests == steps + 1
