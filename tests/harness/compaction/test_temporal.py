"""Harness compaction under Temporal.

A failed summary operation of a registered `SummarizingCompaction` still arrives as `ActivityError` (#12291), so
automatic recovery cannot catch it yet. A strategy nested in `TieredCompaction` or `FallbackCompaction` (#14743) runs
as its outermost composite's `summarize_strategy` or `compact_strategy` activity instead, and a failure that composite
handles comes back as data. A compaction the model requests with `CompactOnRequest` runs in workflow code, where
`SummarizingCompaction` can read the run's capabilities (#16016).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from uuid import uuid4

import httpx2
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionRequest,
    CompactionResult,
    CompactionThreshold,
    WrapperCapability,
    durable_operation,
    on_event,
)
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior
from pydantic_ai.messages import (
    BinaryContent,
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
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import ModelProfile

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
    ClearToolResults,
    CompactionReceiptPart,
    CompactOnRequest,
    FallbackCompaction,
    InContextCompaction,
    RelevanceCompaction,
    ResetCompaction,
    ResetNoticePart,
    SlidingWindowCompaction,
    SummarizingCompaction,
    TieredCompaction,
)
from pydantic_ai_harness.work_log import InMemoryWorkLogStore, WorkLog
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY
from tests.harness._temporal import ignore_source_reads_left_open, skip_temporal_sandbox_on_314
from tests.temporal_utils import temporal_dev_server_cache_dir

pytestmark = [
    pytest.mark.temporal,
    pytest.mark.xdist_group(name='harness-temporal'),
    skip_temporal_sandbox_on_314,
    ignore_source_reads_left_open,
]


@pytest.fixture(scope='module')
async def temporal_client() -> AsyncIterator[Client]:
    """One Temporal dev server shared across the module; each test opens its own worker."""
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        yield await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])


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


async def test_temporal_summary_failures_still_propagate_as_activity_errors(temporal_client: Client) -> None:
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    async with Worker(
        temporal_client, task_queue='failed-summary', workflows=[FailedSummaryWorkflow], workflow_runner=runner
    ):
        for failure, error_type in [
            ('invalid_summary', 'UnexpectedModelBehavior'),
            ('api_failure', 'ModelAPIError'),
        ]:
            with pytest.raises(WorkflowFailureError) as caught:
                await temporal_client.execute_workflow(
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


async def test_temporal_compacts_when_the_model_asks_with_a_summarizer_that_reads_capabilities(
    temporal_client: Client,
) -> None:
    """#16016: the summary ran in a `compact` activity without the run's capabilities; now it's workflow code."""
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    async with Worker(
        temporal_client,
        task_queue='requested-compaction',
        workflows=[RequestedCompactionWorkflow],
        workflow_runner=runner,
    ):
        handlers = await temporal_client.execute_workflow(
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


async def test_temporal_composed_strategy_emits_one_pair_from_the_workflow(temporal_client: Client) -> None:
    """Core's compaction step emits one pair for the composed handler, in workflow code, and replays it."""
    _events.clear()
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    async with Worker(
        temporal_client,
        task_queue='composed-compact-on-request',
        workflows=[ComposedCompactOnRequestWorkflow],
        workflow_runner=runner,
    ):
        handle = await temporal_client.start_workflow(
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


async def test_temporal_replays_judgements_an_earlier_release_recorded_as_a_bare_list(temporal_client: Client) -> None:
    """The `judge` activity of an earlier release returned a bare list of judgements, without their usage.

    Its recorded result is rewritten into that shape: the replay reads it, compacts the same way, and, having no judge
    usage recorded with it, counts none (the earlier release had counted it in the run's usage itself).
    """
    _judge_usage.clear()
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    async with Worker(
        temporal_client, task_queue='relevance-replay', workflows=[RelevanceReplayWorkflow], workflow_runner=runner
    ):
        handle = await temporal_client.start_workflow(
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
    prompt: str, summaries: list[str], activities: list[str], temporal_client: Client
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
    async with Worker(
        temporal_client,
        task_queue='in-context-compaction',
        workflows=[InContextCompactionWorkflow],
        workflow_runner=runner,
    ):
        handle = await temporal_client.start_workflow(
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


# Strategies nested in `TieredCompaction` or `FallbackCompaction` (#14743).


summary_calls: list[str] = []
_http_port = 0
_http_requests = 0


def _summarizer(
    label: str, *, fail: bool = False, loopback_http: bool = False, receipts: bool = False
) -> SummarizingCompaction[None]:
    async def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        summary_calls.append(label)
        if loopback_http:
            async with httpx2.AsyncClient(timeout=3) as client:
                response = await client.get(f'http://127.0.0.1:{_http_port}/summary')
                response.raise_for_status()
        if fail:
            raise ModelAPIError(label, 'unavailable')
        return ModelResponse(parts=[TextPart(f'{label} summary')])

    return SummarizingCompaction(model=FunctionModel(summarize), keep_messages=1, receipts=receipts)


custom_tier_tools: list[list[str]] = []


def lookup(key: str) -> str:
    """Look up *key*."""
    return key  # pragma: no cover


@dataclass(kw_only=True)
class _CustomDurableTier(AbstractCapability[None]):
    """A non-summarizer durable strategy to exercise the `compact_strategy` activity path under Temporal."""

    label: str
    id: str | None = 'custom_durable'

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        custom_tier_tools.append([tool.name for tool in request.conversation_request.parameters.function_tools])
        return await self._run(ctx, request.messages)

    @durable_operation('run')
    async def _run(self, ctx: RunContext[None], messages: list[ModelMessage]) -> CompactionResult:
        summary_calls.append(self.label)
        part = CompactionPart(content=f'{self.label} custom')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), messages[-1]],
            part=part,
            handler='custom',
            kept_from=1,
        )


def _respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('done')])


def _agent(
    name: str, capability: AbstractCapability[None], *, tools: Sequence[Callable[[str], str]] = ()
) -> Agent[None, str]:
    return Agent(
        FunctionModel(_respond),
        name=name,
        deps_type=type(None),
        tools=tools,
        capabilities=[
            CompactionThreshold(tokens=1),
            capability,
            TemporalDurability[None](activity_config={'start_to_close_timeout': timedelta(seconds=10)}),
        ],
    )


def _nested_agents() -> list[tuple[Agent[None, str], bool]]:
    return [
        (
            _agent(
                'tiered',
                TieredCompaction(
                    tiers=[ClearToolResults(), _summarizer('tier', loopback_http=True, receipts=True)],
                    target_tokens=1,
                    id='tiers',
                ),
            ),
            False,
        ),
        (_agent('fallback', FallbackCompaction([_summarizer('chain')], id='chain')), False),
        (
            _agent(
                'nested',
                TieredCompaction(
                    tiers=[ClearToolResults(), FallbackCompaction([_summarizer('inner')])], target_tokens=1, id='outer'
                ),
            ),
            False,
        ),
        # The sliding window succeeds in workflow code, receipt and all, without calling the nested summarizer.
        (
            _agent(
                'receipts',
                FallbackCompaction(
                    [SlidingWindowCompaction(keep_messages=1, receipts=True), _summarizer('unused')], id='chain'
                ),
            ),
            False,
        ),
        (
            _agent(
                'skip',
                TieredCompaction(
                    tiers=[_summarizer('down', fail=True), _summarizer('up')], target_tokens=1, id='tiers'
                ),
            ),
            False,
        ),
        (
            _agent(
                'fall_back',
                FallbackCompaction(
                    [_summarizer('failing', fail=True), SlidingWindowCompaction(keep_messages=1)], id='chain'
                ),
            ),
            True,
        ),
        (
            _agent(
                'custom',
                TieredCompaction(tiers=[_CustomDurableTier(label='other')], target_tokens=1, id='tiers'),
                tools=[lookup],
            ),
            False,
        ),
    ]


def _history() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart('first ' + 'detail ' * 30)]),
        ModelResponse(parts=[TextPart('response ' + 'detail ' * 30)]),
        ModelRequest(parts=[UserPromptPart('second')]),
        ModelResponse(parts=[TextPart('response')]),
    ]


def _summaries(messages: list[ModelMessage]) -> list[str]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, CompactionPart) and part.content is not None
    ]


def _has_receipt_part(messages: list[ModelMessage]) -> bool:
    return any(
        isinstance(part, CompactionReceiptPart)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


class _CheapTiered(TieredCompaction[None]):
    pass


@workflow.defn
class NestedCompactionWorkflow(PydanticAIWorkflow):
    cases: list[tuple[Agent[None, str], bool]]

    @workflow.run
    async def run(self) -> list[tuple[list[str], bool]]:
        results: list[tuple[list[str], bool]] = []
        tiers = TieredCompaction[None](tiers=[ClearToolResults()], target_tokens=1)
        subclass = _CheapTiered(tiers=[ClearToolResults()], target_tokens=1)
        await self.cases[0][0].run('continue', capabilities=[tiers, subclass, WrapperCapability(tiers)])
        for agent, compact in self.cases:
            messages = (await agent.run('continue', message_history=_history(), compact=compact)).all_messages()
            results.append((_summaries(messages), _has_receipt_part(messages)))
        return results


async def _http_server(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    global _http_requests
    await reader.readuntil(b'\r\n\r\n')
    _http_requests += 1
    writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok')
    await writer.drain()
    writer.close()
    await writer.wait_closed()


async def test_nested_strategies_under_temporal(temporal_client: Client) -> None:
    global _http_port, _http_requests
    _http_requests = 0
    summary_calls.clear()
    NestedCompactionWorkflow.cases = _nested_agents()
    NestedCompactionWorkflow.__pydantic_ai_agents__ = [agent for agent, _ in NestedCompactionWorkflow.cases]
    custom_tier_tools.clear()
    server = await asyncio.start_server(_http_server, '127.0.0.1', 0)
    _http_port = server.sockets[0].getsockname()[1]
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    try:
        workflow_id = uuid4().hex
        async with Worker(
            temporal_client,
            task_queue='nested-compaction',
            workflows=[NestedCompactionWorkflow],
            workflow_runner=runner,
        ):
            results = await temporal_client.execute_workflow(
                NestedCompactionWorkflow.run,
                id=workflow_id,
                task_queue='nested-compaction',
                execution_timeout=timedelta(seconds=60),
            )
        history = await temporal_client.get_workflow_handle(workflow_id).fetch_history()
    finally:
        server.close()
        await server.wait_closed()

    summaries = [summary for summary, _ in results]
    receipt_parts = [has_receipt for _, has_receipt in results]
    assert _http_requests == 1
    assert summaries[:3] == [['tier summary'], ['chain summary'], ['inner summary']]
    # `SummarizingCompaction(receipts=True)` now assembles its receipt in workflow code under Temporal too.
    assert receipt_parts[0] is True
    # The receipts agent's sliding window wrote its receipt in workflow code, where `ctx.capabilities` is available.
    assert len(summaries[3]) == 1 and summaries[3][0].startswith('[History before this point')
    assert summaries[4] == ['up summary']
    assert len(summaries[5]) == 1 and 'were left out.' in summaries[5][0]
    assert summaries[6] == ['other custom']
    # The `compact_strategy` activity rebuilds the request with the conversation's tool definitions.
    assert custom_tier_tools == [['lookup']]
    assert summary_calls == ['tier', 'chain', 'inner', 'down', 'up', 'failing', 'other']
    activities = [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
    ]
    assert [name for name in activities if '__capability__' in name] == [
        'agent__tiered__capability__tiers__summarize_strategy',
        'agent__fallback__capability__chain__summarize_strategy',
        'agent__nested__capability__outer__summarize_strategy',
        'agent__skip__capability__tiers__summarize_strategy',
        'agent__skip__capability__tiers__summarize_strategy',
        'agent__fall_back__capability__chain__summarize_strategy',
        'agent__custom__capability__tiers__compact_strategy',
    ]
    replayer = Replayer(workflows=[NestedCompactionWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=runner)
    replay = await replayer.replay_workflow(history, raise_on_replay_failure=False)
    assert replay.replay_failure is None
    assert summary_calls == ['tier', 'chain', 'inner', 'down', 'up', 'failing', 'other'], (
        'the replay asked a summarizer again'
    )


# A `TieredCompaction` tier that raises on `'manual'` compaction (`compact=True`) is captured for the outer
# `FallbackCompaction`, which falls back across the real activity boundary.
fallback_around_tiered = _agent(
    'fallback_around_tiered',
    FallbackCompaction(
        [TieredCompaction(tiers=[_summarizer('tier', fail=True)], target_tokens=1), _summarizer('backup')],
        id='outer',
    ),
)


@workflow.defn
class FallbackAroundTieredWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [fallback_around_tiered]

    @workflow.run
    async def run(self) -> list[str]:
        return _summaries(
            (await fallback_around_tiered.run('continue', message_history=_history(), compact=True)).all_messages()
        )


async def test_an_outer_fallback_moves_on_from_a_tier_that_raised_in_the_activity(temporal_client: Client) -> None:
    """A tier's error crosses the activity boundary as data for the outer `FallbackCompaction`, which falls back."""
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    summary_calls.clear()
    workflow_id = uuid4().hex
    async with Worker(
        temporal_client,
        task_queue='nested-compaction',
        workflows=[FallbackAroundTieredWorkflow],
        workflow_runner=runner,
    ):
        summaries = await temporal_client.execute_workflow(
            FallbackAroundTieredWorkflow.run,
            id=workflow_id,
            task_queue='nested-compaction',
            execution_timeout=timedelta(seconds=60),
        )
    history = await temporal_client.get_workflow_handle(workflow_id).fetch_history()

    assert summaries == ['backup summary']
    assert summary_calls == ['tier', 'backup']
    activities = [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
    ]
    assert [name for name in activities if '__capability__' in name] == [
        'agent__fallback_around_tiered__capability__outer__summarize_strategy',
        'agent__fallback_around_tiered__capability__outer__summarize_strategy',
    ]


_TAIL_SENTINEL = 'RETAINED_TAIL_SENTINEL_NEVER_IN_ACTIVITY'


def _bounded_chunk_summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    summary_calls.append('chunk')
    return ModelResponse(parts=[TextPart(f'chunk {len(summary_calls)} summary')])


def _huge_history() -> list[ModelMessage]:
    """2,000 messages with large binary attachments and a large retained tail."""
    messages: list[ModelMessage] = []
    for index in range(998):
        if index < 4:
            messages.append(
                ModelRequest(
                    parts=[
                        UserPromptPart(
                            [f'turn {index}', BinaryContent(data=b'B' * 8_000, media_type='application/octet-stream')]
                        )
                    ]
                )
            )
        else:
            messages.append(ModelRequest(parts=[UserPromptPart(f'turn {index} ' + 'a' * 120)]))
        messages.append(ModelResponse(parts=[TextPart(f'reply {index} ' + 'b' * 120)]))
    messages.append(ModelRequest(parts=[UserPromptPart(f'{_TAIL_SENTINEL} ' + 'Z' * 20_000)]))
    messages.append(ModelResponse(parts=[TextPart(f'{_TAIL_SENTINEL} response ' + 'Z' * 20_000)]))
    return messages


def _bounded_summarizer() -> SummarizingCompaction[None]:
    return SummarizingCompaction(
        model=FunctionModel(_bounded_chunk_summarize, profile=ModelProfile(context_window=60_000)),
        keep_messages=4,
    )


bounded_agents = [
    _agent('bounded_tiered', TieredCompaction(tiers=[_bounded_summarizer()], target_tokens=1, id='tiers')),
    _agent('bounded_fallback', FallbackCompaction([_bounded_summarizer()], id='chain')),
]


@workflow.defn
class BoundedPayloadWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = bounded_agents

    @workflow.run
    async def run(self, which: int) -> list[str]:
        result = await bounded_agents[which].run('continue', message_history=_huge_history())
        return _summaries(result.all_messages())


async def test_nested_summarizer_activity_payloads_are_bounded_and_omit_retained_tail(temporal_client: Client) -> None:
    """Cutoff, attachment stripping and chunking happen in workflow code; activity inputs carry only bounded prompts."""
    whole_history_bytes = len(ModelMessagesTypeAdapter.dump_json(_huge_history()))
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    async with Worker(
        temporal_client,
        task_queue='bounded-compaction',
        workflows=[BoundedPayloadWorkflow],
        workflow_runner=runner,
    ):
        for which, expected_activity in [
            (0, 'agent__bounded_tiered__capability__tiers__summarize_strategy'),
            (1, 'agent__bounded_fallback__capability__chain__summarize_strategy'),
        ]:
            summary_calls.clear()
            workflow_id = uuid4().hex
            summaries = await temporal_client.execute_workflow(
                BoundedPayloadWorkflow.run,
                which,
                id=workflow_id,
                task_queue='bounded-compaction',
                execution_timeout=timedelta(seconds=60),
            )
            history = await temporal_client.get_workflow_handle(workflow_id).fetch_history()

            scheduled = [
                event.activity_task_scheduled_event_attributes
                for event in history.events
                if event.HasField('activity_task_scheduled_event_attributes')
                and '__capability__' in event.activity_task_scheduled_event_attributes.activity_type.name
            ]
            assert len(scheduled) == len(summary_calls) >= 2
            assert all(attrs.activity_type.name == expected_activity for attrs in scheduled)
            assert summaries == [f'chunk {len(summary_calls)} summary']

            payload_bytes = [b''.join(payload.data for payload in attrs.input.payloads) for attrs in scheduled]
            assert all(_TAIL_SENTINEL.encode() not in data for data in payload_bytes)
            assert all(b'B' * 500 not in data for data in payload_bytes)
            assert sum(len(data) for data in payload_bytes) < whole_history_bytes // 2

            replayer = Replayer(
                workflows=[BoundedPayloadWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=runner
            )
            replay = await replayer.replay_workflow(history, raise_on_replay_failure=False)
            assert replay.replay_failure is None
            assert len(summary_calls) == len(scheduled)


def _judge_not_needed(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[ToolCallPart(info.output_tools[0].name, {'needed_verbatim': 0.1, 'still_matters': 0.5})]
    )


def _tool_history() -> list[ModelMessage]:
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('do the task')])]
    for index in range(3):
        messages.append(ModelResponse(parts=[ToolCallPart('read', {'n': index}, tool_call_id=f'c{index}')]))
        messages.append(ModelRequest(parts=[ToolReturnPart('read', 'result ' * 400, tool_call_id=f'c{index}')]))
    messages.append(ModelResponse(parts=[TextPart('done')]))
    return messages


class _Transcript(AbstractCapability[None]):
    def compaction_transcript_handle(self) -> str:
        return 'nested-transcript'


_work_log = WorkLog[None](InMemoryWorkLogStore())
nested_receipt_agents = {
    'relevance': Agent(
        FunctionModel(_respond),
        name='nested_relevance',
        deps_type=type(None),
        capabilities=[
            _Transcript(),
            CompactionThreshold(tokens=1),
            TieredCompaction(
                tiers=[
                    RelevanceCompaction(
                        FunctionModel(_judge_not_needed),
                        summarizer=_summarizer('relevance'),
                        target_tokens=3_000,
                        keep_tokens=10,
                        receipts=True,
                    )
                ],
                target_tokens=1,
                id='tiers',
            ),
            TemporalDurability[None](activity_config={'start_to_close_timeout': timedelta(seconds=10)}),
        ],
    ),
    'reset': Agent(
        FunctionModel(_respond),
        name='nested_reset',
        deps_type=type(None),
        capabilities=[
            _work_log,
            CompactionThreshold(tokens=1),
            TieredCompaction(tiers=[ResetCompaction(_work_log)], target_tokens=1, id='tiers'),
            TemporalDurability[None](activity_config={'start_to_close_timeout': timedelta(seconds=10)}),
        ],
    ),
}


@workflow.defn
class NestedReceiptsWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = list(nested_receipt_agents.values())

    @workflow.run
    async def run(self, which: str) -> list[tuple[str, str | None]]:
        messages = (await nested_receipt_agents[which].run('go', message_history=_tool_history())).all_messages()
        if which == 'relevance':
            assert any(
                'nested-transcript' in part.content
                for message in messages
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, CompactionReceiptPart)
            )
        return [
            (type(part).__name__, part.capability_id)
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, CompactionReceiptPart | ResetNoticePart)
        ]


@pytest.mark.parametrize(
    ('which', 'written'),
    [('relevance', ('CompactionReceiptPart', 'tiers')), ('reset', ('ResetNoticePart', 'tiers'))],
)
async def test_nested_relevance_and_reset_write_their_part_in_the_compact_strategy_activity(
    temporal_client: Client, which: str, written: tuple[str, str]
) -> None:
    """The receipt's owner and transcript handle are resolved in workflow code, where `ctx.capabilities` exists."""
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    workflow_id = uuid4().hex
    async with Worker(
        temporal_client, task_queue='nested-receipts', workflows=[NestedReceiptsWorkflow], workflow_runner=runner
    ):
        parts = await temporal_client.execute_workflow(
            NestedReceiptsWorkflow.run,
            which,
            id=workflow_id,
            task_queue='nested-receipts',
            execution_timeout=timedelta(seconds=30),
        )
    history = await temporal_client.get_workflow_handle(workflow_id).fetch_history()

    assert parts == [written]
    activities = [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
    ]
    assert f'agent__nested_{which}__capability__tiers__compact_strategy' in activities
    replayer = Replayer(workflows=[NestedReceiptsWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=runner)
    assert (await replayer.replay_workflow(history, raise_on_replay_failure=False)).replay_failure is None
