"""`ToolOutputLimits` spills under `TemporalDurability`."""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

pytest.importorskip('temporalio')

from temporalio import workflow
from temporalio.client import Client
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin, TemporalDurability
from pydantic_ai_harness.tool_output_limits import Band, Spill, ToolOutputLimits
from tests.harness._temporal import ignore_source_reads_left_open, skip_temporal_sandbox_on_314
from tests.temporal_utils import temporal_dev_server_cache_dir

pytestmark = [
    pytest.mark.temporal,
    pytest.mark.xdist_group(name='harness-temporal-tool-output-limits'),
    skip_temporal_sandbox_on_314,
    ignore_source_reads_left_open,
]

AGENTS: dict[str, Agent[None, str]] = {}
"""Set by the test, whose workspace is a temporary directory; the workflow reads it through the passthrough."""


def _call_large_output(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('large_output', {})])


@workflow.defn
class SpillingWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await AGENTS['spill-permissions'].run('go')).output


@pytest.mark.skipif(not hasattr(os, 'geteuid'), reason='POSIX permissions')
async def test_spills_are_owner_only(tmp_path: Path) -> None:
    """The store restricts the directory with host I/O, which only works inside an activity."""
    agent = Agent(
        FunctionModel(_call_large_output),
        name='spill-permissions',
        deps_type=type(None),
        capabilities=[
            LocalWorkspace[None](tmp_path),
            ToolOutputLimits[None](bands=[Band(over=100, action=Spill())]),
            TemporalDurability[None](),
        ],
    )

    @agent.tool_plain
    def large_output() -> str:
        return 'x' * 1000

    AGENTS['spill-permissions'] = agent
    # A spill imports `ag_ui` lazily in the workflow, which the sandbox warns about.
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(
            __name__, 'ag_ui', 'annotated_types', 'coverage'
        )
    )
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        async with Worker(
            client,
            task_queue='spill-permissions',
            workflows=[SpillingWorkflow],
            plugins=[AgentPlugin(agent)],
            workflow_runner=runner,
        ):
            await client.execute_workflow(
                SpillingWorkflow.run,
                id=uuid4().hex,
                task_queue='spill-permissions',
                execution_timeout=timedelta(seconds=60),
            )

    directory = tmp_path / '.pydantic-ai-harness'
    [spilled] = [path for path in (directory / 'tool-output').rglob('*') if path.is_file()]
    assert directory.stat().st_mode & 0o777 == 0o700
    assert spilled.stat().st_mode & 0o777 == 0o600
