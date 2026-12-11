"""Harness compaction under Temporal.

Failed summary operations still arrive as `ActivityError` (#12291), so automatic recovery cannot catch them yet. A
compaction the model requests with `CompactOnRequest` runs in workflow code, where `SummarizingCompaction` can read the
run's capabilities (#16016).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import timedelta
from uuid import uuid4

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionRequest,
    CompactionResult,
    CompactionThreshold,
    on_event,
)
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior
from pydantic_ai.messages import (
    CompactionEndEvent,
    CompactionPart,
    CompactionStartEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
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
from pydantic_ai_harness.compaction import (
    CompactOnRequest,
    RelevanceCompaction,
    SummarizingCompaction,
    TieredCompaction,
)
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
        CompactionThreshold(tokens=1),
        SummarizingCompaction(model=FunctionModel(_summary), keep_messages=1),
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


def _requested_summary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('the summary')])


def _request_compaction(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('compact_context', {'focus': 'the plan'}, tool_call_id='c1')])


requesting_agent = Agent(
    FunctionModel(_request_compaction),
    name='requested_compaction',
    capabilities=[
        # `receipts=True` reads the run's capabilities, which an activity's context doesn't carry (#16016).
        SummarizingCompaction(model=FunctionModel(_requested_summary), keep_messages=2, receipts=True),
        CompactOnRequest(),
        TemporalDurability(activity_config={'start_to_close_timeout': timedelta(seconds=10)}),
    ],
)


@workflow.defn
class RequestedCompactionWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [requesting_agent]

    @workflow.run
    async def run(self) -> list[str]:
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('explore')]),
            ModelResponse(parts=[TextPart('explored the repository ' * 50)]),
        ]
        result = await requesting_agent.run('continue', message_history=history)
        return [record.handler for record in result.compactions]


async def test_temporal_compacts_when_the_model_asks_with_a_summarizer_that_reads_capabilities() -> None:
    """#16016: the summary ran in a `compact` activity without the run's capabilities; now it's workflow code."""
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        async with Worker(
            client, task_queue='requested-compaction', workflows=[RequestedCompactionWorkflow], workflow_runner=runner
        ):
            handlers = await client.execute_workflow(
                RequestedCompactionWorkflow.run,
                id=uuid4().hex,
                task_queue='requested-compaction',
                execution_timeout=timedelta(seconds=30),
            )
    assert handlers == ['summarizing']


_events: list[str] = []


@dataclass
class _RecordEvents(AbstractCapability[None]):
    @on_event(CompactionStartEvent, CompactionEndEvent)
    async def record(self, ctx: RunContext[None], event: CompactionStartEvent | CompactionEndEvent) -> None:
        _events.append(event.event_kind)


async def _stream_request_compaction(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        yield 'done'
    else:
        yield {0: DeltaToolCall('compact_context', '{}', tool_call_id='c1')}


@dataclass
class _Summary(AbstractCapability[None]):
    """A tier that writes a summary without a model, keeping the step that asked for it."""

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        part = CompactionPart(content='requested summary')
        kept = request.messages[-2:]
        return CompactionResult(messages=[ModelRequest(parts=[part]), *kept], part=part, handler='summary', kept_from=1)


composed_agent = Agent(
    FunctionModel(stream_function=_stream_request_compaction),
    name='composed_compact_on_request',
    deps_type=type(None),
    capabilities=[
        _RecordEvents(),
        TieredCompaction[None](tiers=[_Summary()], target_tokens=1),
        CompactOnRequest(),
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
    """Core's compaction step emits one pair for the composed handler, in workflow code, and replays it."""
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

        # Replaying the recorded history runs the workflow code again, including the step that emits the events, and
        # fails with a nondeterminism error if that schedules different commands.
        _events.clear()
        await Replayer(
            workflows=[ComposedCompactOnRequestWorkflow], workflow_runner=runner, plugins=[PydanticAIPlugin()]
        ).replay_workflow(recorded)

    assert _events == ['compaction_start', 'compaction_end']


def _judge_unneeded(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Judges every step unneeded, so each one that can be is dropped."""
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'needed_verbatim': 0, 'still_matters': 0})])


_judge_usage: list[int] = []


@dataclass
class _RecordUsage(AbstractCapability[None]):
    @on_event(CompactionEndEvent)
    async def record(self, ctx: RunContext[None], event: CompactionEndEvent) -> None:
        _judge_usage.append(event.usage.input_tokens)


async def _stream_done(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'done'


relevance_agent = Agent(
    # Streamed: the event listener has the run stream its requests.
    FunctionModel(stream_function=_stream_done),
    name='relevance_replay',
    deps_type=type(None),
    capabilities=[
        _RecordUsage(),
        CompactionThreshold(tokens=1),
        RelevanceCompaction[None](FunctionModel(_judge_unneeded), target_tokens=1, keep_tokens=1),
        TemporalDurability(activity_config={'start_to_close_timeout': timedelta(seconds=10)}),
    ],
)


@workflow.defn
class RelevanceReplayWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [relevance_agent]

    @workflow.run
    async def run(self) -> list[str]:
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('explore')]),
            ModelResponse(parts=[ToolCallPart('look', {'at': 'a'}, tool_call_id='a')]),
            ModelRequest(parts=[ToolReturnPart('look', 'saw a ' * 50, tool_call_id='a')]),
            ModelResponse(parts=[ToolCallPart('look', {'at': 'b'}, tool_call_id='b')]),
            ModelRequest(parts=[ToolReturnPart('look', 'saw b ' * 50, tool_call_id='b')]),
            ModelResponse(parts=[TextPart('explored')]),
        ]
        result = await relevance_agent.run('continue', message_history=history)
        return [record.handler for record in result.compactions]


async def test_temporal_replays_judgements_an_earlier_release_recorded_as_a_bare_list() -> None:
    """The `judge` activity of an earlier release returned a bare list of judgements, without their usage.

    Its recorded result is rewritten into that shape: the replay reads it, compacts the same way, and, having no judge
    usage recorded with it, counts none (the earlier release had counted it in the run's usage itself).
    """
    _judge_usage.clear()
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        async with Worker(
            client, task_queue='relevance-replay', workflows=[RelevanceReplayWorkflow], workflow_runner=runner
        ):
            handle = await client.start_workflow(
                RelevanceReplayWorkflow.run,
                id=uuid4().hex,
                task_queue='relevance-replay',
                execution_timeout=timedelta(seconds=30),
            )
            assert await handle.result() == ['relevance']
            recorded = await handle.fetch_history()

        [judged_usage] = _judge_usage
        assert judged_usage > 0
        judge_ids = {
            event.event_id
            for event in recorded.events
            if event.HasField('activity_task_scheduled_event_attributes')
            and event.activity_task_scheduled_event_attributes.activity_type.name.endswith('judge')
        }
        [completed] = [
            event.activity_task_completed_event_attributes
            for event in recorded.events
            if event.HasField('activity_task_completed_event_attributes')
            and event.activity_task_completed_event_attributes.scheduled_event_id in judge_ids
        ]
        [payload] = completed.result.payloads
        result = json.loads(payload.data)
        result['value'] = result['value']['judgements']
        payload.data = json.dumps(result).encode()

        _judge_usage.clear()
        await Replayer(
            workflows=[RelevanceReplayWorkflow], workflow_runner=runner, plugins=[PydanticAIPlugin()]
        ).replay_workflow(recorded)

    assert _judge_usage == [0]
