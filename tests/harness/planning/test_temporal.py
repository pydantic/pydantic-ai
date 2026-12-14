"""`Planning`'s default plan under Temporal: kept by the workflow, not by the activity that ran a plan tool.

Each plan tool call runs in its own activity, which may run in another process. A plan one call wrote must reach
the next call, and replaying the workflow from its history must reach the same plan without running the activities
again.
"""

from __future__ import annotations

import re
from datetime import timedelta
from uuid import uuid4

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

pytest.importorskip('temporalio')

from temporalio import workflow
from temporalio.client import Client
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from pydantic_ai.durable_exec.temporal import PydanticAIPlugin, PydanticAIWorkflow, TemporalDurability
from pydantic_ai_harness.planning import Planning
from tests.harness._temporal import skip_temporal_sandbox_on_314
from tests.temporal_utils import temporal_dev_server_cache_dir

pytestmark = [pytest.mark.temporal, pytest.mark.xdist_group(name='harness-temporal'), skip_temporal_sandbox_on_314]


def _tool_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]


def _model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Adds two steps at once, marks the first in progress, reads the plan, then answers with what `read_plan` returned."""
    returns = _tool_returns(messages)
    if not returns:
        return ModelResponse(
            parts=[
                ToolCallPart('add_task', {'content': 'step one'}, tool_call_id='add-1'),
                ToolCallPart('add_task', {'content': 'step two'}, tool_call_id='add-2'),
            ]
        )
    if len(returns) == 2:
        match = re.search(r'with id: (\w+)', str(returns[0].content))
        assert match is not None
        return ModelResponse(
            parts=[
                ToolCallPart(
                    'update_task_status', {'task_id': match[1], 'status': 'in_progress'}, tool_call_id='update'
                )
            ]
        )
    if len(returns) == 3:
        return ModelResponse(parts=[ToolCallPart('read_plan', {}, tool_call_id='read')])
    return ModelResponse(parts=[TextPart(str(returns[-1].content))])


agent = Agent(
    FunctionModel(_model),
    name='planning_temporal',
    capabilities=[Planning(), TemporalDurability(activity_config={'start_to_close_timeout': timedelta(seconds=30)})],
)


@workflow.defn
class PlanningWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [agent]

    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await agent.run(prompt)).output


async def test_plan_written_in_one_activity_is_read_in_the_next_and_on_replay() -> None:
    workflow_id = uuid4().hex
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types')
    )
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        async with Worker(client, task_queue='planning-temporal', workflows=[PlanningWorkflow], workflow_runner=runner):
            output = await client.execute_workflow(
                PlanningWorkflow.run,
                'plan it',
                id=workflow_id,
                task_queue='planning-temporal',
                execution_timeout=timedelta(seconds=120),
            )
        history = await client.get_workflow_handle(workflow_id).fetch_history()

    # Both steps added at once made it into the plan, and the next call changed the plan the first two left.
    assert re.fullmatch(
        r'Current plan:\n1\. \[~\] \[\w+\] step one\n2\. \[ \] \[\w+\] step two\n\n'
        r'Summary: 0 completed, 1 in progress, 1 pending',
        output,
    ), output

    # Replaying the history runs no activity, so the plan only comes back if the recorded results carry it.
    await Replayer(workflows=[PlanningWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=runner).replay_workflow(
        history
    )
