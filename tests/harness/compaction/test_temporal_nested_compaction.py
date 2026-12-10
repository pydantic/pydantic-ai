"""Strategies nested in `TieredCompaction` or `FallbackCompaction` under Temporal (#14743).

A nested `SummarizingCompaction` computes its cutoff, bounded prompt chunks, pinning and receipts in
workflow code and runs only each summary prompt as its outermost composite's `summarize_strategy`
activity, so neither the retained tail nor raw attachments enter the activity payload. Any other nested
durable strategy runs as `compact_strategy`. Every other strategy stays in workflow code, and handled
failures come back as data rather than `ActivityError`.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import timedelta
from uuid import uuid4

import httpx2
import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionRequest,
    CompactionResult,
    CompactionThreshold,
    durable_operation,
)
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import (
    BinaryContent,
    CompactionPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import RunContext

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


@dataclass(kw_only=True)
class _CustomDurableTier(AbstractCapability[None]):
    """A non-summarizer durable strategy to exercise the `compact_strategy` activity path under Temporal."""

    label: str
    id: str | None = 'custom_durable'

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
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
    (
        _agent(
            'custom',
            TieredCompaction(tiers=[_CustomDurableTier(label='other')], target_tokens=1, id='tiers'),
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


@workflow.defn
class NestedCompactionWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [agent for agent, _ in agents]

    @workflow.run
    async def run(self) -> list[tuple[list[str], bool]]:
        results: list[tuple[list[str], bool]] = []
        for agent, compact in agents:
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
                results = await client.execute_workflow(
                    NestedCompactionWorkflow.run,
                    id=workflow_id,
                    task_queue='nested-compaction',
                    execution_timeout=timedelta(seconds=60),
                )
            history = await client.get_workflow_handle(workflow_id).fetch_history()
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


async def test_nested_summarizer_activity_payloads_are_bounded_and_omit_retained_tail() -> None:
    """Cutoff, attachment stripping and chunking happen in workflow code; activity inputs carry only bounded prompts."""
    whole_history_bytes = len(ModelMessagesTypeAdapter.dump_json(_huge_history()))
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        async with Worker(
            client, task_queue='bounded-compaction', workflows=[BoundedPayloadWorkflow], workflow_runner=runner
        ):
            for which, expected_activity in [
                (0, 'agent__bounded_tiered__capability__tiers__summarize_strategy'),
                (1, 'agent__bounded_fallback__capability__chain__summarize_strategy'),
            ]:
                summary_calls.clear()
                workflow_id = uuid4().hex
                summaries = await client.execute_workflow(
                    BoundedPayloadWorkflow.run,
                    which,
                    id=workflow_id,
                    task_queue='bounded-compaction',
                    execution_timeout=timedelta(seconds=60),
                )
                history = await client.get_workflow_handle(workflow_id).fetch_history()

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
