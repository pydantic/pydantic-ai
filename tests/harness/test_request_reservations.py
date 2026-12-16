"""Capabilities that make nested requests count the parent's pending request once, and an in-flight judgment once."""

from __future__ import annotations

import asyncio

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_harness.tool_call_judge import ToolCallJudge
from pydantic_ai_harness.trajectory_judge import TrajectoryJudge
from tests._timeouts import READINESS_WAIT_TIMEOUT


async def test_trajectory_judge_in_flight_leaves_the_parents_next_request() -> None:
    """With `request_limit=3`, an evaluation in flight and the parent's two requests are three requests, not four.

    The judge's claim in `usage.requests` and its nested run's reservation are the same request.
    """
    gate = asyncio.Event()  # never set: the run ends first and cancels the evaluation
    judge_entered = asyncio.Event()

    async def judge_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: lax no cover
        judge_entered.set()
        await gate.wait()
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {})])

    def parent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('work', {})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(parent_fn), capabilities=[TrajectoryJudge(model=FunctionModel(judge_fn), every=1)])

    @agent.tool_plain
    async def work() -> str:
        await asyncio.wait_for(judge_entered.wait(), timeout=READINESS_WAIT_TIMEOUT)
        return 'worked'

    usage = RunUsage()
    result = await agent.run('go', usage=usage, usage_limits=UsageLimits(request_limit=3))
    assert result.output == 'done'
    assert usage.requests == 2


async def test_parallel_tool_call_judgments_count_once_in_flight() -> None:
    """Three judgments in flight and the parent's two requests are five requests, which `request_limit=5` allows."""
    judge_calls: list[str] = []

    async def judge_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        judge_calls.append('no')
        await asyncio.sleep(0)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'response': 'yes'})])

    def parent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('danger', {'x': i}, tool_call_id=f'c{i}') for i in range(3)])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(parent_fn),
        capabilities=[
            ToolCallJudge(FunctionModel(judge_fn), tools=['danger'], question='Would this cause harm?'),
        ],
    )

    @agent.tool_plain
    def danger(x: int) -> str:
        return f'ran {x}'

    result = await agent.run('go', usage_limits=UsageLimits(request_limit=5))
    assert result.output == 'done'
    assert len(judge_calls) == 3
    assert result.usage.requests == 5
