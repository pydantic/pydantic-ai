"""`MCPAppToolResult.tool_input` under Temporal, whose tool activity gets no message history."""

from __future__ import annotations

import sys
import uuid
from typing import Any

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import ToolDefinition

try:
    from temporalio import workflow
    from temporalio.client import Client
    from temporalio.worker import UnsandboxedWorkflowRunner, Worker

    from pydantic_ai.durable_exec.temporal import AgentPlugin, TemporalDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)

if sys.version_info >= (3, 14):  # pragma: lax no cover
    pytest.skip(
        'temporalio sandbox is incompatible with Python 3.14: '
        'sandbox module state accumulates across validation cycles causing import failures after ~22 workflows '
        '(remove when https://github.com/temporalio/sdk-python/issues/1326 closes)',
        allow_module_level=True,
    )

try:
    from ..mcp_app_scenario import mcp_app_model, mcp_app_toolset
except ImportError:  # pragma: lax no cover
    pytest.skip('mcp not installed', allow_module_level=True)

with workflow.unsafe.imports_passed_through():
    from ._shared import BASE_ACTIVITY_CONFIG, TASK_QUEUE

pytestmark = [pytest.mark.xdist_group(name='temporal-mcp-apps')]


class _AddUnits(AbstractCapability[Any]):
    async def before_tool_execute(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        return {**args, 'units': 'metric'}


_agent = Agent(
    mcp_app_model(),
    name='mcp_app',
    toolsets=[mcp_app_toolset()],
    capabilities=[_AddUnits(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class McpAppWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _agent.run(prompt)).output


async def test_mcp_app_tool_input_crosses_into_its_activity(client: Client):
    """`tool_input` holds the model's arguments, not those a capability or `process_tool_call` added."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[McpAppWorkflow],
        plugins=[AgentPlugin(_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        output = await client.execute_workflow(
            McpAppWorkflow.run,
            args=['Weather?'],
            id=f'{McpAppWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
    assert output == "{'city': 'a'}"
