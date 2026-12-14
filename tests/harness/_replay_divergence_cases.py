"""The replay-divergence cases Absurd and pgtask share, so the two engines' tests don't drift apart."""

from __future__ import annotations

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets import FunctionToolset

FALLBACK_CODE = 'try:\n    x = await read()\nexcept ValueError:\n    x = 11\ny = await multiply(x=x)\n[x, y]'


def falling_back_toolset() -> tuple[FunctionToolset[object], list[int], list[int]]:
    """`read` fails on the first attempt and returns 12 after; `multiply` records each `x` it runs with."""
    toolset = FunctionToolset[object](id='tools')
    multiplied: list[int] = []
    attempts: list[int] = []

    @toolset.tool_plain
    def read() -> int:
        if attempts[-1] == 1:
            raise ValueError('offline')
        return 12

    @toolset.tool_plain
    def multiply(x: int) -> int:
        multiplied.append(x)
        return x * 10

    return toolset, multiplied, attempts


def run_code_model(code: str) -> FunctionModel:
    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for part in (p for m in messages for p in m.parts):
            if isinstance(part, ToolReturnPart) and part.tool_name == 'run_code':
                return ModelResponse(parts=[TextPart(content=f'done: {part.content}')])
        return ModelResponse(parts=[ToolCallPart('run_code', {'code': code}, 'tc1')])

    return FunctionModel(model_fn)


def lookup_agents(
    name: str, durability: AbstractCapability[object], model: Model
) -> tuple[Agent[object, str], Agent[object, str], list[str]]:
    """Two deploys of an agent whose `model` calls `lookup(key='a')`; two deploys of an agent calling `lookup(key='a')`, the second giving `lookup` a defaulted parameter."""
    calls: list[str] = []
    before, after = FunctionToolset[object](id='tools'), FunctionToolset[object](id='tools')

    @before.tool_plain(name='lookup')
    def lookup_before(key: str) -> str:
        calls.append(key)
        return key.upper()

    @after.tool_plain(name='lookup')
    def lookup_after(key: str, verbose: bool = False) -> str:  # pragma: no cover
        calls.append(key)
        return key.upper()

    return (
        Agent(model, name=name, toolsets=[before], capabilities=[durability]),
        Agent(model, name=name, toolsets=[after], capabilities=[durability]),
        calls,
    )
