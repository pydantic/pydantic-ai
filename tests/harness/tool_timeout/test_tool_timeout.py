"""Tests for `ToolTimeout`, driven through `Agent(..., capabilities=[ToolTimeout(...)])`."""

from __future__ import annotations

from dataclasses import dataclass

import anyio
import pytest

from pydantic_ai import Agent, Tool
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets import AgentToolset, FunctionToolset
from pydantic_ai_harness import CodeMode, ToolTimeout

pytestmark = pytest.mark.anyio

_TIMED_OUT = ['Timed out after 0.01 seconds.']


def _call_first_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call the first tool the model is offered, then answer `'done'`."""
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart(info.function_tools[0].name)])
    return ModelResponse(parts=[TextPart('done')])


async def hang() -> str:
    """A tool that never returns on its own."""
    await anyio.Event().wait()
    return 'finished'  # pragma: no cover


async def answer() -> str:
    """A tool that returns at once."""
    return 'finished'


@dataclass
class _Contributes(AbstractCapability[AgentDepsT]):
    """A capability that contributes `hang` through its own toolset."""

    def get_toolset(self) -> AgentToolset[AgentDepsT]:
        return FunctionToolset([hang], id='contributed')


def _tool_results(messages: list[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


class TestToolTimeout:
    async def test_bounds_a_tool_of_a_toolset(self) -> None:
        agent = Agent(
            FunctionModel(_call_first_tool), toolsets=[FunctionToolset([hang])], capabilities=[ToolTimeout(0.01)]
        )

        result = await agent.run('go')

        assert _tool_results(result.all_messages()) == _TIMED_OUT

    async def test_bounds_a_tool_another_capability_contributes(self) -> None:
        agent = Agent(FunctionModel(_call_first_tool), capabilities=[_Contributes(), ToolTimeout(0.01)])

        result = await agent.run('go')

        assert _tool_results(result.all_messages()) == _TIMED_OUT

    async def test_bounds_a_tool_registered_on_the_agent(self) -> None:
        agent = Agent(FunctionModel(_call_first_tool), tools=[hang], capabilities=[ToolTimeout(0.01)])

        result = await agent.run('go')

        assert _tool_results(result.all_messages()) == _TIMED_OUT

    async def test_wins_over_the_default_of_a_toolset(self) -> None:
        toolset = FunctionToolset([hang], timeout=3600)
        agent = Agent(FunctionModel(_call_first_tool), toolsets=[toolset], capabilities=[ToolTimeout(0.01)])

        result = await agent.run('go')

        assert _tool_results(result.all_messages()) == _TIMED_OUT

    async def test_a_tool_keeps_its_own_timeout(self) -> None:
        toolset = FunctionToolset([Tool(hang, timeout=0.01)])
        agent = Agent(FunctionModel(_call_first_tool), toolsets=[toolset], capabilities=[ToolTimeout(3600)])

        result = await agent.run('go')

        assert _tool_results(result.all_messages()) == _TIMED_OUT

    async def test_a_call_within_the_timeout_returns(self) -> None:
        agent = Agent(
            FunctionModel(_call_first_tool), toolsets=[FunctionToolset([answer])], capabilities=[ToolTimeout(3600)]
        )

        result = await agent.run('go')

        assert _tool_results(result.all_messages()) == ['finished']

    async def test_bounds_each_tool_a_code_mode_snippet_calls(self) -> None:
        def run_snippet(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('run_code', {'code': 'await hang()'})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(run_snippet),
            toolsets=[FunctionToolset([hang])],
            capabilities=[CodeMode(), ToolTimeout(0.01)],
        )

        result = await agent.run('go')

        [returned] = _tool_results(result.all_messages())
        assert 'Timed out after 0.01 seconds.' in returned

    async def test_the_shorter_of_two_timeouts_applies(self) -> None:
        agent = Agent(
            FunctionModel(_call_first_tool),
            toolsets=[FunctionToolset([hang])],
            capabilities=[ToolTimeout(0.01), ToolTimeout(3600)],
        )

        result = await agent.run('go')

        assert _tool_results(result.all_messages()) == _TIMED_OUT

    @pytest.mark.parametrize('timeout', [0, -1, float('nan')])
    def test_refuses_a_timeout_that_is_not_positive(self, timeout: float) -> None:
        with pytest.raises(UserError, match='must be greater than zero'):
            ToolTimeout(timeout)
