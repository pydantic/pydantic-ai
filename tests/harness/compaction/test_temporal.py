"""Under Temporal, failed summary operations still arrive as `ActivityError` (#12291), so automatic recovery cannot catch them yet."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import timedelta
from uuid import uuid4

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, on_event
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior
from pydantic_ai.messages import (
    CompactionEndEvent,
    CompactionPart,
    CompactionStartEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

pytest.importorskip('temporalio')

from temporalio import workflow
from temporalio.client import Client, WorkflowFailureError
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from pydantic_ai.durable_exec.temporal import PydanticAIPlugin, PydanticAIWorkflow, TemporalDurability
from pydantic_ai_harness.compaction import CompactOnRequest, SummarizingCompaction, TieredCompaction
from tests.harness._temporal import ignore_source_reads_left_open, skip_temporal_sandbox_on_314
from tests.temporal_utils import temporal_dev_server_cache_dir

pytestmark = [
    pytest.mark.temporal,
    pytest.mark.xdist_group(name='harness-temporal'),
    skip_temporal_sandbox_on_314,
    ignore_source_reads_left_open,
]


def _summary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if 'api_failure' in str(messages):
        raise ModelAPIError('summary', 'unavailable')
    raise UnexpectedModelBehavior('invalid summary')


def _answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
    return ModelResponse(parts=[TextPart('done')])


agent = Agent(
    FunctionModel(_answer),
    name='failed_summary',
    capabilities=[
        SummarizingCompaction(
            model=FunctionModel(_summary), max_messages=1, keep_messages=1, preserve_first_user_message=False
        ),
        TemporalDurability(
            activity_config={
                'start_to_close_timeout': timedelta(seconds=10),
                'retry_policy': RetryPolicy(maximum_attempts=1),
            }
        ),
    ],
)


@workflow.defn
class FailedSummaryWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [agent]

    @workflow.run
    async def run(self, failure: str) -> str:
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(failure)]),
            ModelResponse(parts=[TextPart('earlier answer')]),
        ]
        return (await agent.run('Next?', message_history=history)).output


async def test_temporal_summary_failures_still_propagate_as_activity_errors() -> None:
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        async with Worker(
            client, task_queue='failed-summary', workflows=[FailedSummaryWorkflow], workflow_runner=runner
        ):
            for failure, error_type in [
                ('invalid_summary', 'UnexpectedModelBehavior'),
                ('api_failure', 'ModelAPIError'),
            ]:
                with pytest.raises(WorkflowFailureError) as caught:
                    await client.execute_workflow(
                        FailedSummaryWorkflow.run,
                        failure,
                        id=uuid4().hex,
                        task_queue='failed-summary',
                        execution_timeout=timedelta(seconds=30),
                    )
                assert isinstance(caught.value.cause, ActivityError)
                assert isinstance(caught.value.cause.cause, ApplicationError)
                assert caught.value.cause.cause.type == error_type


_events: list[str] = []


@dataclass
class _RecordEvents(AbstractCapability[None]):
    @on_event(CompactionStartEvent, CompactionEndEvent)
    async def record(self, ctx: RunContext[None], event: CompactionStartEvent | CompactionEndEvent) -> None:
        _events.append(event.event_kind)


def _request_compaction(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
    raise NotImplementedError('a listener streams the run')


async def _stream_request_compaction(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        yield 'done'
    else:
        yield {0: DeltaToolCall('compact_context', '{}', tool_call_id='c1')}


class _Summary:
    """A tier that writes a summary without a model, keeping the step that asked for it."""

    async def compact(self, messages: list[ModelMessage], ctx: RunContext[None]) -> list[ModelMessage]:
        return [ModelRequest(parts=[CompactionPart(content='requested summary')]), *messages[-2:]]


composed_agent = Agent(
    FunctionModel(_request_compaction, stream_function=_stream_request_compaction),
    name='composed_compact_on_request',
    deps_type=type(None),
    capabilities=[
        _RecordEvents(),
        CompactOnRequest(TieredCompaction[None](tiers=[_Summary()], target_tokens=1)),
        TemporalDurability(activity_config={'start_to_close_timeout': timedelta(seconds=10)}),
    ],
)


@workflow.defn
class ComposedCompactOnRequestWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [composed_agent]

    @workflow.run
    async def run(self) -> list[str]:
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('explore')]),
            ModelResponse(parts=[TextPart('explored')]),
        ]
        result = await composed_agent.run('continue', message_history=history)
        return [
            part.content
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, CompactionPart) and part.content is not None
        ]


async def test_temporal_composed_strategy_emits_one_pair_from_the_workflow() -> None:
    """The tiers run inside the `compact` activity and emit nothing there; the workflow emits the outer pair."""
    _events.clear()
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        async with Worker(
            client,
            task_queue='composed-compact-on-request',
            workflows=[ComposedCompactOnRequestWorkflow],
            workflow_runner=runner,
        ):
            handle = await client.start_workflow(
                ComposedCompactOnRequestWorkflow.run,
                id=uuid4().hex,
                task_queue='composed-compact-on-request',
                execution_timeout=timedelta(seconds=30),
            )
            summaries = await handle.result()
            recorded = await handle.fetch_history()

        assert summaries == ['requested summary']
        assert _events == ['compaction_start', 'compaction_end']

        # Replaying the recorded history runs the workflow code again, including the hooks that emit the events, and
        # fails with a nondeterminism error if that schedules different commands.
        _events.clear()
        await Replayer(
            workflows=[ComposedCompactOnRequestWorkflow], workflow_runner=runner, plugins=[PydanticAIPlugin()]
        ).replay_workflow(recorded)

    assert _events == ['compaction_start', 'compaction_end']
