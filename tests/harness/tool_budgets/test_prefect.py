"""`ToolBudgets` under `PrefectDurability`: budgets are counted in flow code."""

from __future__ import annotations

from pathlib import Path

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturn
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness import ToolBudgets
from tests.conftest import try_import

from ._search_agent import refusal, refusals, search, searches, searching_model

with try_import() as imports_successful:
    from prefect import flow
    from prefect.settings import PREFECT_LOCAL_STORAGE_PATH, temporary_settings

    from pydantic_ai.durable_exec.prefect import PrefectDurability

pytestmark = [
    pytest.mark.xdist_group(name='prefect'),
    pytest.mark.skipif(not imports_successful(), reason='prefect not installed'),
]


async def test_flow_refuses_the_call_over_budget(prefect_test_server: None, tmp_path: Path) -> None:
    agent = Agent(
        FunctionModel(searching_model),
        name='tool_budgets_prefect',
        tools=[search],
        capabilities=[ToolBudgets(per_tool={'search': 2}), PrefectDurability()],
    )

    @flow
    async def run() -> list[ModelMessage]:
        return (await agent.run('Research it')).all_messages()

    searches.clear()
    with temporary_settings({PREFECT_LOCAL_STORAGE_PATH: tmp_path}):
        messages = await run()

    assert refusals(messages) == [refusal('per_tool')]
    assert searches == ['q0', 'q1']


async def test_calls_a_task_makes_through_the_tool_manager_count(prefect_test_server: None, tmp_path: Path) -> None:
    """A tool task's calls through `ctx.tool_manager`, as `ToolBridge` makes, count against the run's budgets."""
    nested: list[object] = []

    async def bridge(ctx: RunContext[None]) -> str:
        assert ctx.tool_manager is not None
        for index in range(2):
            result = await ctx.tool_manager.handle_call(
                ToolCallPart('search', {'query': f'nested-{index}'}, tool_call_id=f'nested-{index}')
            )
            nested.append(result.metadata if isinstance(result, ToolReturn) else result)
        return 'bridged'

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('bridge', {}, tool_call_id='call-bridge')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model),
        name='tool_budgets_prefect_bridge',
        deps_type=type(None),
        tools=[bridge, search],
        capabilities=[ToolBudgets(per_tool={'search': 1}), PrefectDurability()],
    )

    @flow
    async def run() -> str:
        return (await agent.run('Research it')).output

    searches.clear()
    with temporary_settings({PREFECT_LOCAL_STORAGE_PATH: tmp_path}):
        assert await run() == 'done'

    assert searches == ['nested-0']
    assert nested == ['results for nested-0', refusal('per_tool')]
