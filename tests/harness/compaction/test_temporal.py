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
from typing import Any
from uuid import uuid4

import pytest
from typing_extensions import TypedDict

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionRequest,
    CompactionResult,
    CompactionThreshold,
    ValidatedToolArgs,
    WrapToolExecuteHandler,
    on_event,
)
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior
from pydantic_ai.messages import (
    CompactionEndEvent,
    CompactionPart,
    CompactionStartEvent,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    TextPart,
    ToolCallPart,
    ToolKind,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import ToolDefinition

pytest.importorskip('temporalio')

from temporalio import activity, workflow
from temporalio.client import Client, WorkflowFailureError
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from pydantic_ai.durable_exec.temporal import PydanticAIPlugin, PydanticAIWorkflow, TemporalDurability
from pydantic_ai_harness.compaction import (
    ClampOversizedMessages,
    CompactOnRequest,
    InContextCompaction,
    RelevanceCompaction,
    SummarizingCompaction,
    TieredCompaction,
)
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY
from tests.harness._temporal import ignore_source_reads_left_open, skip_temporal_sandbox_on_314
from tests.temporal_utils import temporal_dev_server_cache_dir

pytestmark = [
    pytest.mark.temporal,
    pytest.mark.xdist_group(name='harness-temporal-compaction'),
    skip_temporal_sandbox_on_314,
    ignore_source_reads_left_open,
]


def _summary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if 'api_failure' in str(messages):
        raise ModelAPIError('summary', 'unavailable')
    raise UnexpectedModelBehavior('invalid summary')


def _answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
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


@dataclass
class _SkipsFirstCall(AbstractCapability[None]):
    """Answers the call `first` itself, without running it."""

    async def wrap_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        if call.tool_call_id == 'first':
            return 'cached'
        return await handler(args)


@dataclass
class _FocusCompactor(AbstractCapability[None]):
    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult:
        part = CompactionPart(content=f'compacted for {request.focus}')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), *request.messages[-2:]], part=part, handler='focus', kept_from=1
        )


def _skipped_request(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returned = [part.tool_call_id for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if 'second' in returned:
        return ModelResponse(parts=[TextPart('done')])
    call_id = 'second' if returned else 'first'
    return ModelResponse(parts=[ToolCallPart('compact_context', {'focus': call_id}, tool_call_id=call_id)])


skipped_agent = Agent(
    FunctionModel(_skipped_request),
    name='skipped_compaction',
    deps_type=type(None),
    capabilities=[
        _FocusCompactor(),
        CompactOnRequest(max_per_run=1),
        _SkipsFirstCall(),
        TemporalDurability(activity_config={'start_to_close_timeout': timedelta(seconds=10)}),
    ],
)


@workflow.defn
class SkippedCompactionWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [skipped_agent]

    @workflow.run
    async def run(self) -> list[str]:
        result = await skipped_agent.run('continue')
        return [
            str(part.content)
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, CompactionPart)
        ]


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_temporal_compact_context_call_a_wrapper_answers_is_not_requested() -> None:
    """A call another capability answers without running it asks for nothing, and leaves the allowance."""
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        async with Worker(
            client, task_queue='skipped-compaction', workflows=[SkippedCompactionWorkflow], workflow_runner=runner
        ):
            compacted = await client.execute_workflow(
                SkippedCompactionWorkflow.run,
                id=uuid4().hex,
                task_queue='skipped-compaction',
                execution_timeout=timedelta(seconds=30),
            )
    assert compacted == ['compacted for second']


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


class _CountsArgs(TypedDict):
    counts: dict[str, int]


class _CountsCallPart(ToolCallPart[_CountsArgs], kind=ToolKind('test_temporal', 'counts', args=_CountsArgs)): ...


clamping_agent = Agent(
    FunctionModel(_answer),
    name='clamp_replay',
    capabilities=[
        ClampOversizedMessages(max_part_chars=1_000, keep_head_chars=50, keep_tail_chars=50),
        TemporalDurability(activity_config={'start_to_close_timeout': timedelta(seconds=10)}),
    ],
)
_clamped_calls: list[str] = []


@workflow.defn
class ClampReplayWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [clamping_agent]

    @workflow.run
    async def run(self) -> None:
        counts = {f'k{i}': i for i in range(500)}
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('count')]),
            ModelResponse(parts=[_CountsCallPart('count', {'counts': counts}, tool_call_id='c1')]),
            ModelRequest(parts=[ToolReturnPart('count', 'ok', tool_call_id='c1')]),
        ]
        result = await clamping_agent.run('continue', message_history=history)
        response, request = result.all_messages()[1:3]
        (call,), (returned,) = response.parts, request.parts
        assert type(call) is ToolCallPart and isinstance(returned, ToolReturnPart)
        assert call.tool_call_id == returned.tool_call_id == 'c1'
        _clamped_calls.append(call.args_as_json_str())


async def test_temporal_replays_a_clamped_typed_call() -> None:
    """The clamp runs in workflow code, so a replay has to leave the same call, still paired with its return."""
    _clamped_calls.clear()
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        async with Worker(client, task_queue='clamp-replay', workflows=[ClampReplayWorkflow], workflow_runner=runner):
            handle = await client.start_workflow(
                ClampReplayWorkflow.run,
                id=uuid4().hex,
                task_queue='clamp-replay',
                execution_timeout=timedelta(seconds=30),
            )
            await handle.result()
            recorded = await handle.fetch_history()
        await Replayer(
            workflows=[ClampReplayWorkflow], workflow_runner=runner, plugins=[PydanticAIPlugin()]
        ).replay_workflow(recorded)

    first, replayed = _clamped_calls
    assert first == replayed
    assert json.loads(first)['_clamped'].count('[clamped:') == 1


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


_IN_CONTEXT_SUMMARY = 'The user asked the assistant to explore the repository, which it did.'

_record_requests: list[tuple[str, bool]] = []
"""The first prompt of each record request the model answered, and whether it answered in an activity."""
_cancelled: list[bool] = []
"""Whether each suspended record the model cancelled was cancelled in an activity."""
_in_context_results: list[str] = []
"""The history each run of `InContextCompactionWorkflow` returned, a replay's included."""


def _respond_with_record(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Answer the record request with a record, or a suspended one when the history starts with `suspend`."""
    last = messages[-1].parts[-1]
    if not (isinstance(last, UserPromptPart) and '<compaction>' in str(last.content)):
        return ModelResponse(parts=[TextPart('done')])
    first = messages[0].parts[0]
    assert isinstance(first, UserPromptPart) and isinstance(first.content, str)
    _record_requests.append((first.content, activity.in_activity()))
    record = TextPart(f'<summary>{_IN_CONTEXT_SUMMARY}</summary>')
    return ModelResponse(parts=[record], state='suspended' if first.content == 'suspend' else 'complete')


class _CancellingModel(FunctionModel):
    async def cancel_suspended_response(self, response: ModelResponse) -> None:
        _cancelled.append(activity.in_activity())


in_context_agent = Agent(
    _CancellingModel(_respond_with_record, model_name='in_context'),
    name='in_context_compaction',
    deps_type=type(None),
    capabilities=[
        CompactionThreshold(tokens=1),
        InContextCompaction[None](),
        TemporalDurability(activity_config={'start_to_close_timeout': timedelta(seconds=10)}),
    ],
)


@workflow.defn
class InContextCompactionWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [in_context_agent]

    @workflow.run
    async def run(self, prompt: str) -> str:
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(prompt)]),
            ModelResponse(parts=[TextPart('explored the repository ' * 50)]),
        ]
        result = await in_context_agent.run('continue', message_history=history)
        _in_context_results.append(result.all_messages_json().decode())
        return _in_context_results[-1]


def _parts(messages_json: str) -> list[ModelRequestPart | ModelResponsePart]:
    return [part for message in ModelMessagesTypeAdapter.validate_json(messages_json) for part in message.parts]


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
@pytest.mark.parametrize(
    ('prompt', 'summaries', 'activities'),
    [
        ('explore', [_IN_CONTEXT_SUMMARY], ['model_request', 'model_request']),
        ('suspend', [], ['model_request', 'model_cancel_suspended_response', 'model_request']),
    ],
)
async def test_temporal_records_the_in_context_record_request_and_replays_it(
    prompt: str, summaries: list[str], activities: list[str]
) -> None:
    """`InContextCompaction`'s record request is a model activity, and so is cancelling a suspended record.

    Core sends it with the run's durable model, so it's recorded like the run's own request. The replay reads the
    recorded responses: it doesn't ask the model again, and compacts the history as the run did.
    """
    _record_requests.clear()
    _cancelled.clear()
    _in_context_results.clear()
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        async with Worker(
            client, task_queue='in-context-compaction', workflows=[InContextCompactionWorkflow], workflow_runner=runner
        ):
            handle = await client.start_workflow(
                InContextCompactionWorkflow.run,
                prompt,
                id=uuid4().hex,
                task_queue='in-context-compaction',
                execution_timeout=timedelta(seconds=30),
            )
            compacted = await handle.result()
            recorded = await handle.fetch_history()

        assert [
            event.activity_task_scheduled_event_attributes.activity_type.name
            for event in recorded.events
            if event.HasField('activity_task_scheduled_event_attributes')
        ] == [f'agent__in_context_compaction__{name}' for name in activities]
        assert [part.content for part in _parts(compacted) if isinstance(part, CompactionPart)] == summaries
        assert _record_requests == [(prompt, True)]
        assert _cancelled == ([True] if prompt == 'suspend' else [])

        await Replayer(
            workflows=[InContextCompactionWorkflow], workflow_runner=runner, plugins=[PydanticAIPlugin()]
        ).replay_workflow(recorded)

    # The same history, but for the timestamps the replay's run stamps anew.
    first, replayed = (
        [(part.part_kind, getattr(part, 'content', None)) for part in _parts(run)] for run in _in_context_results
    )
    assert replayed == first
    assert _record_requests == [(prompt, True)]
    assert _cancelled == ([True] if prompt == 'suspend' else [])
