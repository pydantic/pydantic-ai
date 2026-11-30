"""`CompactOnRequest` under `TemporalDurability`: the requested compaction is an activity, and replay is deterministic."""

from __future__ import annotations

from datetime import timedelta
from uuid import uuid4

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.compaction import CompactOnRequest, SummarizingCompaction

pytest.importorskip('temporalio')

from temporalio import workflow
from temporalio.client import Client
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from pydantic_ai.durable_exec.temporal import PydanticAIPlugin, PydanticAIWorkflow, TemporalDurability
from tests.harness._temporal import ignore_source_reads_left_open, skip_temporal_sandbox_on_314
from tests.temporal_utils import temporal_dev_server_cache_dir

pytestmark = [
    pytest.mark.temporal,
    pytest.mark.xdist_group(name='harness-temporal'),
    skip_temporal_sandbox_on_314,
    ignore_source_reads_left_open,
]

summaries: list[str] = []


def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    summaries.append(str(messages[-1].parts[-1]))
    return ModelResponse(parts=[TextPart('requested summary')])


def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('compact_context', {'focus': 'the plan'}, tool_call_id='c1')])


agent = Agent(
    FunctionModel(respond),
    name='compact_on_request_temporal',
    deps_type=type(None),
    capabilities=[
        CompactOnRequest(
            SummarizingCompaction(
                model=FunctionModel(summarize), max_messages=1, keep_messages=2, preserve_first_user_message=False
            )
        ),
        TemporalDurability[None](),
    ],
)


@workflow.defn
class CompactOnRequestWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [agent]

    @workflow.run
    async def run(self) -> list[str]:
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('explore')]),
            ModelResponse(parts=[TextPart('explored')]),
        ]
        result = await agent.run('continue', message_history=history)
        return [
            part.content
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, CompactionPart) and part.content is not None
        ]


async def test_requested_compaction_runs_as_an_activity_and_survives_replay() -> None:
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    summaries.clear()
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        workflow_id = uuid4().hex
        async with Worker(
            client, task_queue='compact-on-request', workflows=[CompactOnRequestWorkflow], workflow_runner=runner
        ):
            compactions = await client.execute_workflow(
                CompactOnRequestWorkflow.run,
                id=workflow_id,
                task_queue='compact-on-request',
                execution_timeout=timedelta(seconds=60),
            )
        history = await client.get_workflow_handle(workflow_id).fetch_history()

    assert compactions == ['requested summary']
    assert len(summaries) == 1
    assert 'the plan' in summaries[0]
    replayer = Replayer(workflows=[CompactOnRequestWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=runner)
    replay = await replayer.replay_workflow(history, raise_on_replay_failure=False)
    assert replay.replay_failure is None
    assert len(summaries) == 1, 'the replay summarized again'
