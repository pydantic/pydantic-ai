"""Strategies nested in `TieredCompaction` or `FallbackCompaction` under Temporal (#14743).

A nested summarizer runs as its outermost composite's `compact_strategy` activity, named by its path,
and replays without calling the model again. Every other strategy stays in workflow code, where a
sliding window's receipt can read the run's capabilities. A model failure in the activity comes back
as data, so `skip_on` and `fallback_on` still match it instead of an `ActivityError`.
"""

from __future__ import annotations

from datetime import timedelta
from uuid import uuid4

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import CompactionPart, ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

pytest.importorskip('temporalio')

from temporalio import workflow
from temporalio.client import Client
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from pydantic_ai.durable_exec.temporal import PydanticAIPlugin, PydanticAIWorkflow, TemporalDurability
from pydantic_ai_harness.compaction import (
    ClearToolResults,
    CompactionReceiptPart,
    FallbackCompaction,
    SlidingWindowCompaction,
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

summary_calls: list[str] = []


def _summarizer(label: str, *, fail: bool = False) -> SummarizingCompaction[None]:
    def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        summary_calls.append(label)
        if fail:
            raise ModelAPIError(label, 'unavailable')
        return ModelResponse(parts=[TextPart(f'{label} summary')])

    return SummarizingCompaction(
        model=FunctionModel(summarize), max_messages=1, keep_messages=1, preserve_first_user_message=False
    )


def _respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('done')])


def _agent(name: str, capability: AbstractCapability[None]) -> Agent[None, str]:
    return Agent(
        FunctionModel(_respond), name=name, deps_type=type(None), capabilities=[capability, TemporalDurability[None]()]
    )


agents = [
    _agent('tiered', TieredCompaction(tiers=[ClearToolResults(), _summarizer('tier')], target_tokens=1, id='tiers')),
    _agent('fallback', FallbackCompaction([_summarizer('chain')], max_tokens=1, id='chain')),
    _agent(
        'nested',
        TieredCompaction(
            tiers=[ClearToolResults(), FallbackCompaction([_summarizer('inner')])], target_tokens=1, id='outer'
        ),
    ),
    # Macroscope's case: the sliding window succeeds in workflow code, receipt and all.
    _agent(
        'receipts',
        FallbackCompaction(
            [SlidingWindowCompaction(keep_messages=1, receipts=True), _summarizer('unused')], max_tokens=1, id='chain'
        ),
    ),
    _agent(
        'skip',
        TieredCompaction(tiers=[_summarizer('down', fail=True), _summarizer('up')], target_tokens=1, id='tiers'),
    ),
    _agent(
        'fall_back',
        FallbackCompaction(
            [_summarizer('failing', fail=True), SlidingWindowCompaction(keep_messages=1)], max_tokens=1, id='chain'
        ),
    ),
]


def _history() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart('first')]),
        ModelResponse(parts=[TextPart('response')]),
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


def _has_receipt(messages: list[ModelMessage]) -> bool:
    return any(
        isinstance(part, CompactionReceiptPart)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


@workflow.defn
class NestedCompactionWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = agents

    @workflow.run
    async def run(self) -> list[tuple[list[str], bool]]:
        results: list[tuple[list[str], bool]] = []
        for agent in agents:
            messages = (await agent.run('continue', message_history=_history())).all_messages()
            results.append((_summaries(messages), _has_receipt(messages)))
        return results


async def test_nested_strategies_under_temporal() -> None:
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    summary_calls.clear()
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        workflow_id = uuid4().hex
        async with Worker(
            client, task_queue='nested-compaction', workflows=[NestedCompactionWorkflow], workflow_runner=runner
        ):
            summaries = await client.execute_workflow(
                NestedCompactionWorkflow.run,
                id=workflow_id,
                task_queue='nested-compaction',
                execution_timeout=timedelta(seconds=60),
            )
        history = await client.get_workflow_handle(workflow_id).fetch_history()

    assert [summary for summary, _ in summaries] == [
        ['tier summary'],
        ['chain summary'],
        ['inner summary'],
        [],
        ['up summary'],
        [],
    ]
    # The receipts agent's sliding window wrote its receipt in workflow code, where `ctx.capabilities` is available;
    # inside an activity it would have raised instead.
    assert [receipt for _, receipt in summaries] == [False, False, False, True, False, False]
    assert summary_calls == ['tier', 'chain', 'inner', 'down', 'up', 'failing']
    activities = [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
    ]
    assert [name for name in activities if '__capability__' in name] == [
        'agent__tiered__capability__tiers__compact_strategy',
        'agent__fallback__capability__chain__compact_strategy',
        'agent__nested__capability__outer__compact_strategy',
        'agent__skip__capability__tiers__compact_strategy',
        'agent__skip__capability__tiers__compact_strategy',
        'agent__fall_back__capability__chain__compact_strategy',
    ]
    replayer = Replayer(workflows=[NestedCompactionWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=runner)
    replay = await replayer.replay_workflow(history, raise_on_replay_failure=False)
    assert replay.replay_failure is None
    assert summary_calls == ['tier', 'chain', 'inner', 'down', 'up', 'failing'], 'the replay asked a summarizer again'


# `TieredCompaction` doesn't skip a failing tier when it's nested, so only the outer `FallbackCompaction` handles it.
fallback_around_tiered = _agent(
    'fallback_around_tiered',
    FallbackCompaction(
        [TieredCompaction(tiers=[_summarizer('tier', fail=True)], target_tokens=1), _summarizer('backup')],
        max_tokens=1,
        id='outer',
    ),
)


@workflow.defn
class FallbackAroundTieredWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [fallback_around_tiered]

    @workflow.run
    async def run(self) -> list[str]:
        return _summaries((await fallback_around_tiered.run('continue', message_history=_history())).all_messages())


async def test_an_outer_fallback_moves_on_from_a_tier_that_raised_in_the_activity() -> None:
    """A tier's error crosses the activity boundary as data for the outer `FallbackCompaction`, which falls back."""
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    summary_calls.clear()
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        workflow_id = uuid4().hex
        async with Worker(
            client, task_queue='nested-compaction', workflows=[FallbackAroundTieredWorkflow], workflow_runner=runner
        ):
            summaries = await client.execute_workflow(
                FallbackAroundTieredWorkflow.run,
                id=workflow_id,
                task_queue='nested-compaction',
                execution_timeout=timedelta(seconds=60),
            )
        history = await client.get_workflow_handle(workflow_id).fetch_history()

    assert summaries == ['backup summary']
    assert summary_calls == ['tier', 'backup']
    activities = [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
    ]
    assert [name for name in activities if '__capability__' in name] == [
        'agent__fallback_around_tiered__capability__outer__compact_strategy',
        'agent__fallback_around_tiered__capability__outer__compact_strategy',
    ]
