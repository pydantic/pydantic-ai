"""`WrapUpAtLimits` under `TemporalDurability`: the triggers decide the same on replay."""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Literal
from uuid import uuid4

import pytest

from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import UsageLimits

pytest.importorskip('temporalio')

from temporalio import workflow
from temporalio.client import Client, WorkflowHistory
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from pydantic_ai.durable_exec.temporal import PydanticAIPlugin, PydanticAIWorkflow, TemporalDurability
from pydantic_ai_harness.wrap_up_at_limits import DEFAULT_WRAP_UP_PROMPT, WrapUpAtLimits
from tests.harness._temporal import ignore_source_reads_left_open, skip_temporal_sandbox_on_314
from tests.temporal_utils import temporal_dev_server_cache_dir

from ._messages import wrap_ups
from .main_recorded_temporal import (
    BRANCH_ON_WRAP_UP_ID,
    EVENT_STREAM_HANDLER_ID,
    HISTORIES,
    BranchOnWrapUpWorkflow,
    EventStreamHandlerWorkflow,
)

pytestmark = [
    pytest.mark.temporal,
    pytest.mark.xdist_group(name='harness-temporal-wrap-up-at-limits'),
    skip_temporal_sandbox_on_314,
    ignore_source_reads_left_open,
]


def _model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if info.model_settings and info.model_settings.get('tool_choice') == 'none':
        return ModelResponse(parts=[TextPart('what I found so far')])
    if any(isinstance(part, UserPromptPart) and part.content == 'Delegate' for part in messages[0].parts):
        return ModelResponse(parts=[ToolCallPart('delegate')])
    return ModelResponse(parts=[ToolCallPart('look_up', {'topic': 'a'})])


def look_up(topic: str) -> str:
    return f'notes on {topic}'


async def _helper_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1:
        return ModelResponse(parts=[TextPart('notes')])
    return ModelResponse(parts=[ToolCallPart('fetch', {'topic': topic}) for topic in ('a', 'b')])


async def fetch(topic: str) -> str:
    return f'notes on {topic}'


helper = Agent(FunctionModel(_helper_model), tools=[fetch])


async def delegate(ctx: RunContext[object]) -> str:
    result = await helper.run('Research', usage=ctx.usage)
    return result.output


# A 60s reserve on a 30s timeout makes the first request the last, whatever the steps take.
# Without a timeout, a `tool_calls_limit` of 1 makes the second request the last. A `delegate` step counts three calls
# from a batch of one, so under a limit of 5 only the step's size makes the second request the last.
agent = Agent(
    FunctionModel(_model),
    name='wrap_up_temporal',
    # `delegate` runs in workflow code, so the calls its helper makes are counted again on replay.
    tools=[look_up, Tool(delegate, metadata={'temporal': False})],
    capabilities=[WrapUpAtLimits(timeout_margin=60), TemporalDurability()],
)


Case = Literal['timeout', 'tool_calls_limit', 'delegated_tool_calls']


@workflow.defn
class WrapUpWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [agent]

    @workflow.run
    async def run(self, case: Case) -> bytes:
        if case == 'timeout':
            result = await agent.run('Research', timeout=30)
        elif case == 'tool_calls_limit':
            result = await agent.run('Research', usage_limits=UsageLimits(tool_calls_limit=1))
        else:
            result = await agent.run('Delegate', usage_limits=UsageLimits(tool_calls_limit=5))
        return ModelMessagesTypeAdapter.dump_json(result.all_messages())


@pytest.mark.parametrize(
    'case, limit, responses',
    [
        ('timeout', 'timeout', 1),
        ('tool_calls_limit', 'tool_calls_limit', 2),
        ('delegated_tool_calls', 'tool_calls_limit', 2),
    ],
)
async def test_wraps_up_in_workflow_code_and_survives_replay(case: Case, limit: str, responses: int) -> None:
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        workflow_id = uuid4().hex
        async with Worker(client, task_queue='wrap-up-at-limits', workflows=[WrapUpWorkflow], workflow_runner=runner):
            dumped = await client.execute_workflow(
                WrapUpWorkflow.run,
                case,
                id=workflow_id,
                task_queue='wrap-up-at-limits',
                execution_timeout=timedelta(seconds=60),
            )
        history = await client.get_workflow_handle(workflow_id).fetch_history()

    messages = ModelMessagesTypeAdapter.validate_json(dumped)
    assert wrap_ups(messages) == [(DEFAULT_WRAP_UP_PROMPT, limit)]
    assert sum(isinstance(message, ModelResponse) for message in messages) == responses
    assert isinstance(messages[-1], ModelResponse)
    assert messages[-1].text == 'what I found so far'
    # Replaying re-runs the hooks in workflow code against the workflow clock and the replayed usage; a different
    # decision would be a nondeterminism error.
    replayer = Replayer(workflows=[WrapUpWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=runner)
    replay = await replayer.replay_workflow(history, raise_on_replay_failure=False)
    assert replay.replay_failure is None


# The id `workflow.patched` records for the change, which a recorded history holds and so must never change.
_LARGEST_STEP_PATCH = 'pydantic_ai_harness.wrap_up_at_limits.largest_step'


# `WorkflowHistory.from_json` parses the payloads' standard Base64 with `protobuf`'s URL-safe decoder, which Python 3.15
# warns about; it decodes them the same.
@pytest.mark.filterwarnings('ignore:invalid character .* in URL-safe Base64 data:FutureWarning')
@pytest.mark.parametrize(
    'workflow_id, workflow_cls',
    [
        (EVENT_STREAM_HANDLER_ID, EventStreamHandlerWorkflow),
        (BRANCH_ON_WRAP_UP_ID, BranchOnWrapUpWorkflow),
    ],
)
async def test_histories_recorded_before_the_largest_step_reserve_replay(
    workflow_id: str, workflow_cls: type[EventStreamHandlerWorkflow | BranchOnWrapUpWorkflow]
) -> None:
    """A run recorded before the reserve counted its largest step isn't wrapped up any earlier on replay.

    Wrapping up would schedule an activity the history doesn't have: the event stream handler's in one workflow, and
    in the other the one the workflow runs itself when `wrapped_up_by` returns a limit.
    """
    history = WorkflowHistory.from_json(workflow_id, (HISTORIES / f'{workflow_id}.json').read_text())
    # A history regenerated on the current code would wrap up after its first step and record the patch marker, so
    # this replay would no longer exercise the gate.
    assert _LARGEST_STEP_PATCH not in [
        json.loads(event.marker_recorded_event_attributes.details['patch-data'].payloads[0].data)['id']
        for event in history.events
        if event.HasField('marker_recorded_event_attributes')
    ]
    model_requests = [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
        and '__model_request' in event.activity_task_scheduled_event_attributes.activity_type.name
    ]
    assert len(model_requests) == 3
    replayer = Replayer(
        workflows=[workflow_cls], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
    )
    replay = await replayer.replay_workflow(history, raise_on_replay_failure=False)
    assert replay.replay_failure is None
