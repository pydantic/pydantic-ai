"""Strategies nested in `TieredCompaction` or `FallbackCompaction` under Temporal (#14743).

A nested summarizer runs as its outermost composite's `compact_strategy` activity, named by its path,
and replays without calling the model again. Every other strategy stays in workflow code, where a
sliding window's receipt can read the run's capabilities. A model failure handled by a composite
comes back as data, so `fallback_on` still matches it instead of an `ActivityError`.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from uuid import uuid4

import httpx2
import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, CompactionThreshold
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
_http_port = 0
_http_requests = 0


def _summarizer(label: str, *, fail: bool = False, loopback_http: bool = False) -> SummarizingCompaction[None]:
    async def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        summary_calls.append(label)
        if loopback_http:
            async with httpx2.AsyncClient(timeout=3) as client:
                response = await client.get(f'http://127.0.0.1:{_http_port}/summary')
                response.raise_for_status()
        if fail:
            raise ModelAPIError(label, 'unavailable')
        return ModelResponse(parts=[TextPart(f'{label} summary')])

    return SummarizingCompaction(model=FunctionModel(summarize), keep_messages=1)


def _respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('done')])


def _agent(name: str, capability: AbstractCapability[None]) -> Agent[None, str]:
    return Agent(
        FunctionModel(_respond),
        name=name,
        deps_type=type(None),
        capabilities=[
            CompactionThreshold(tokens=1),
            capability,
            TemporalDurability[None](activity_config={'start_to_close_timeout': timedelta(seconds=10)}),
        ],
    )


agents: list[tuple[Agent[None, str], bool]] = [
    (
        _agent(
            'tiered',
            TieredCompaction(
                tiers=[ClearToolResults(), _summarizer('tier', loopback_http=True)], target_tokens=1, id='tiers'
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
            TieredCompaction(tiers=[_summarizer('down', fail=True), _summarizer('up')], target_tokens=1, id='tiers'),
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


@workflow.defn
class NestedCompactionWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [agent for agent, _ in agents]

    @workflow.run
    async def run(self) -> list[list[str]]:
        results: list[list[str]] = []
        for agent, compact in agents:
            messages = (await agent.run('continue', message_history=_history(), compact=compact)).all_messages()
            results.append(_summaries(messages))
        return results


async def _http_server(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    global _http_requests
    await reader.readuntil(b'\r\n\r\n')
    _http_requests += 1
    writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok')
    await writer.drain()
    writer.close()
    await writer.wait_closed()


async def test_nested_strategies_under_temporal() -> None:
    global _http_port, _http_requests
    _http_requests = 0
    summary_calls.clear()
    server = await asyncio.start_server(_http_server, '127.0.0.1', 0)
    _http_port = server.sockets[0].getsockname()[1]
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    try:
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
    finally:
        server.close()
        await server.wait_closed()

    assert _http_requests == 1
    assert summaries[:3] == [['tier summary'], ['chain summary'], ['inner summary']]
    # The receipts agent's sliding window wrote its receipt in workflow code, where `ctx.capabilities` is available;
    # inside an activity `discover_transcript_handle` would have raised instead.
    assert len(summaries[3]) == 1 and summaries[3][0].startswith('[History before this point')
    assert summaries[4] == ['up summary']
    assert len(summaries[5]) == 1 and 'were left out.' in summaries[5][0]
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
