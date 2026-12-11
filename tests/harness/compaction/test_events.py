"""Harness strategies emit core's `CompactionStartEvent` and `CompactionEndEvent` around their compaction.

These are conformance tests: once the strategies move onto core's `compact_history` hook (ruling 203,
A2), core emits the events by construction and the same assertions hold.
"""

from __future__ import annotations

import copy
import json
from collections.abc import AsyncIterator, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from unittest.mock import AsyncMock, patch

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, Hooks, on_event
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
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.compaction import (
    ClearToolResults,
    CompactOnRequest,
    DeduplicateFileReads,
    FallbackCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
    TieredCompaction,
    compact_now,
)
from tests.conftest import try_import

with try_import() as otel_sdk_available:
    from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

pytestmark = pytest.mark.skipif(not otel_sdk_available(), reason='opentelemetry-sdk not installed')

Event = CompactionStartEvent | CompactionEndEvent


@dataclass
class Recorder(AbstractCapability[None]):
    """Records the compaction events and cancels the first `cancel` start events."""

    cancel: int = 0
    events: list[Event] = field(default_factory=list[Event])

    @on_event(CompactionStartEvent, CompactionEndEvent)
    async def record(self, ctx: RunContext[None], event: Event) -> None:
        self.events.append(event)
        if isinstance(event, CompactionStartEvent) and self.cancel:
            self.cancel -= 1
            event.cancel('activity in progress')

    @property
    def kinds(self) -> list[str]:
        return [event.event_kind for event in self.events]


async def stream_reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'done'


def main_model() -> FunctionModel:
    # A listener on an immediately dispatched event streams the run, so the model streams too.
    return FunctionModel(stream_function=stream_reply, model_name='main')


def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('the summary')])


def history(count: int = 4) -> list[ModelMessage]:
    messages: list[ModelMessage] = []
    for index in range(count // 2):
        messages.append(ModelRequest.user_text_prompt(f'question {index} ' * 20))
        messages.append(ModelResponse(parts=[TextPart(f'answer {index} ' * 20)]))
    return messages


def summarizing() -> SummarizingCompaction[None]:
    return SummarizingCompaction(
        model=FunctionModel(summarize, model_name='summarizer'),
        max_messages=3,
        keep_messages=1,
        preserve_first_user_message=False,
    )


def sliding() -> SlidingWindowCompaction[None]:
    return SlidingWindowCompaction(max_messages=3, keep_messages=1, preserve_first_user_message=False)


def agent(*capabilities: AbstractCapability[None]) -> Agent[None, str]:
    return Agent(main_model(), deps_type=type(None), capabilities=list(capabilities))


def summaries(messages: list[ModelMessage]) -> list[str]:
    return [part.content for m in messages for part in m.parts if isinstance(part, CompactionPart) and part.content]


@contextmanager
def traced() -> Generator[InMemorySpanExporter]:
    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    Agent.instrument_all(InstrumentationSettings(tracer_provider=provider))
    try:
        yield spans
    finally:
        Agent.instrument_all(False)


def compact_spans(spans: InMemorySpanExporter) -> list[ReadableSpan]:
    return [span for span in spans.get_finished_spans() if span.name == 'compact_messages']


async def test_a_summary_emits_start_and_end_with_its_record() -> None:
    recorder = Recorder()
    result = await agent(summarizing(), recorder).run('next', message_history=history())

    start, end = recorder.events
    assert isinstance(start, CompactionStartEvent) and isinstance(end, CompactionEndEvent)
    assert (start.reason, start.model_name, start.provider_name, start.messages_before, start.cancelled) == (
        'threshold',
        'main',
        'function',
        5,
        False,
    )
    record = end.record
    assert (record.handler, record.reason, record.model_name, record.messages_before) == (
        'summarizing',
        'threshold',
        'main',
        5,
    )
    assert record.replaced is not None and len(record.replaced) == 5
    compacted = result.all_messages()[: record.messages_after]
    assert compacted[record.part_message_index].parts[record.part_index] is record.part
    assert record.part.content == 'the summary'
    # The kept tail is the request being answered, as it was.
    assert record.messages_after - record.kept_from == 1
    assert summaries(result.all_messages()) == ['the summary']


async def test_a_prune_emits_a_start_event_and_no_end_event() -> None:
    """A strategy that only drops messages leaves no `CompactionPart` for a record, so no end event follows."""
    recorder = Recorder()
    result = await agent(sliding(), recorder).run('next', message_history=history())

    [start] = recorder.events
    assert isinstance(start, CompactionStartEvent)
    assert (start.reason, start.messages_before) == ('threshold', 5)
    assert len(result.all_messages()) < 6, 'the window was applied'


@pytest.mark.parametrize('compaction', [sliding, summarizing], ids=['sliding_window', 'summarizing'])
async def test_a_cancelled_start_skips_the_compaction(
    compaction: Callable[[], SlidingWindowCompaction[None] | SummarizingCompaction[None]],
) -> None:
    hooks = Hooks[None]()

    @hooks.on.event(CompactionStartEvent)
    async def hold(ctx: RunContext[None], event: CompactionStartEvent) -> None:
        event.cancel('activity in progress')

    recorder = Recorder()
    with traced() as spans:
        result = await agent(hooks, compaction(), recorder).run('next', message_history=history())

    [start] = recorder.events
    assert isinstance(start, CompactionStartEvent)
    assert (start.cancelled, start.cancel_reason) == (True, 'activity in progress')
    assert len(result.all_messages()) == 6, 'the history was kept whole'
    assert compact_spans(spans) == [], 'a cancelled attempt is not recorded as a compaction'


async def test_an_agent_listener_can_cancel() -> None:
    built = agent(sliding())
    seen: list[str] = []

    @built.on_event(CompactionStartEvent)
    async def hold(ctx: RunContext[None], event: CompactionStartEvent) -> None:
        seen.append(event.reason)
        event.cancel()

    result = await built.run('next', message_history=history())

    assert seen == ['threshold']
    assert len(result.all_messages()) == 6


@dataclass
class Counted:
    """A strategy that records its calls, and fails with `fails`."""

    fails: bool = False
    calls: list[str] = field(default_factory=list[str])

    async def compact(self, messages: list[ModelMessage], ctx: RunContext[None]) -> list[ModelMessage]:
        self.calls.append('compact')
        if self.fails:
            raise RuntimeError('unavailable')
        return messages


def tiered(counted: Counted) -> TieredCompaction[None]:
    return TieredCompaction(tiers=[counted, summarizing()], target_tokens=1)


def fallback(counted: Counted) -> FallbackCompaction[None]:
    counted.fails = True
    return FallbackCompaction([counted, summarizing()], fallback_on=(RuntimeError,), max_tokens=1)


Composite = TieredCompaction[None] | FallbackCompaction[None]


@pytest.mark.parametrize(('composite', 'handler'), [(tiered, 'tiered'), (fallback, 'fallback')])
async def test_a_composite_emits_one_pair(composite: Callable[[Counted], Composite], handler: str) -> None:
    recorder = Recorder()
    counted = Counted()
    await agent(composite(counted), recorder).run('next', message_history=history())

    assert counted.calls == ['compact']
    assert recorder.kinds == ['compaction_start', 'compaction_end']
    end = recorder.events[1]
    assert isinstance(end, CompactionEndEvent) and end.record.handler == handler


@pytest.mark.parametrize('composite', [tiered, fallback], ids=['tiered', 'fallback'])
async def test_cancelling_a_composite_skips_every_tier(composite: Callable[[Counted], Composite]) -> None:
    recorder = Recorder(cancel=1)
    counted = Counted()
    result = await agent(composite(counted), recorder).run('next', message_history=history())

    assert recorder.kinds == ['compaction_start']
    assert counted.calls == [], 'no tier ran'
    assert summaries(result.all_messages()) == []


def requesting(*call_ids: str, focus: str | None = None) -> FunctionModel:
    """A model that calls `compact_context` once per id, one call per response, then answers."""
    pending = list(call_ids)
    args = json.dumps({'focus': focus} if focus is not None else {})

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if pending:
            yield {0: DeltaToolCall('compact_context', args, tool_call_id=pending.pop(0))}
        else:
            yield 'done'

    return FunctionModel(stream_function=respond, model_name='main')


def compact_returns(messages: list[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'compact_context'
    ]


async def test_a_cancelled_compaction_request_does_not_count_against_max_per_run() -> None:
    recorder = Recorder(cancel=1)
    strategy = Counted()
    built = Agent(
        requesting('c1', 'c2'),
        deps_type=type(None),
        capabilities=[CompactOnRequest(strategy, max_per_run=1), recorder],
    )

    result = await built.run('go', message_history=history())

    started = [event for event in recorder.events if isinstance(event, CompactionStartEvent)]
    assert [(event.reason, event.focus, event.cancelled) for event in started] == [
        ('model_requested', None, True),
        ('model_requested', None, False),
    ]
    assert strategy.calls == ['compact'], 'only the request that was not cancelled ran'
    assert all(text.startswith('Compaction scheduled') for text in compact_returns(result.all_messages())), (
        'the cancelled request was not counted, so the second one was accepted'
    )


class WritesSummary:
    """A strategy declaring an id that differs from the one its class name would give (`writes_summary`)."""

    strategy_id = 'counted_custom'

    async def compact(self, messages: list[ModelMessage], ctx: RunContext[None]) -> list[ModelMessage]:
        # Keeps the step that asked for it: the `compact_context` call and its return.
        return [ModelRequest(parts=[CompactionPart(content='custom summary')]), *messages[-2:]]


async def test_a_compaction_request_reports_its_focus_and_the_declared_strategy_id() -> None:
    recorder = Recorder()
    built = Agent(
        requesting('c1', focus='auth'),
        deps_type=type(None),
        capabilities=[CompactOnRequest(WritesSummary()), recorder],
    )

    with traced() as spans:
        result = await built.run('go', message_history=history())

    start, end = recorder.events
    assert isinstance(start, CompactionStartEvent) and isinstance(end, CompactionEndEvent)
    assert (start.reason, start.focus) == ('model_requested', 'auth')
    assert end.record.handler == 'counted_custom', 'the declared id, not the class-name fallback'
    [span] = compact_spans(spans)
    assert span.attributes is not None and span.attributes['pydantic_ai.compaction.strategy'] == 'counted_custom'
    assert summaries(result.all_messages()) == ['custom summary']


def tool_history() -> list[ModelMessage]:
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('read the files')]
    for index, path in enumerate(['a.py', 'a.py', 'b.py', 'a.py']):
        call_id = f'r{index}'
        messages.append(ModelResponse(parts=[ToolCallPart('read_file', {'path': path}, tool_call_id=call_id)]))
        messages.append(ModelRequest(parts=[ToolReturnPart('read_file', f'{path} body ' * 30, tool_call_id=call_id)]))
    return messages


def file_key(call: ToolCallPart) -> str | None:
    args = call.args
    return args.get('path') if isinstance(args, dict) and isinstance(args.get('path'), str) else None


def returns(messages: list[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'read_file'
    ]


@pytest.mark.parametrize(
    ('prune', 'strategy'),
    [
        pytest.param(
            lambda: ClearToolResults(max_messages=3, keep_pairs=1), 'clear_tool_results', id='clear_tool_results'
        ),
        pytest.param(
            lambda: DeduplicateFileReads(file_key=file_key), 'deduplicate_file_reads', id='deduplicate_file_reads'
        ),
    ],
)
async def test_a_cancelled_prune_is_not_recorded_and_runs_on_the_next_request(
    prune: Callable[[], ClearToolResults[None] | DeduplicateFileReads[None]], strategy: str
) -> None:
    recorder = Recorder(cancel=1)
    with traced() as spans:
        first = await agent(prune(), recorder).run('next', message_history=tool_history())
        assert compact_spans(spans) == []
        assert returns(first.all_messages()) == returns(tool_history()), 'the cancelled prune changed nothing'

        second = await agent(prune(), recorder).run('again', message_history=first.all_messages())

    assert recorder.kinds == ['compaction_start', 'compaction_start']
    [span] = compact_spans(spans)
    assert span.attributes is not None and span.attributes['pydantic_ai.compaction.strategy'] == strategy
    assert returns(second.all_messages()) != returns(tool_history())


class CopyingDrop:
    """A strategy that drops the oldest message and copies the rest, as a history loaded from storage would be."""

    async def compact(self, messages: list[ModelMessage], ctx: RunContext[None]) -> list[ModelMessage]:
        return copy.deepcopy(messages[1:])


async def test_a_copied_summary_is_not_a_new_one() -> None:
    """A summary the history already held is not reported as a compaction, even as an equal copy."""
    recorder = Recorder()
    earlier = history()
    # After the first exchange; the strategy drops only the oldest message.
    earlier.insert(2, ModelRequest(parts=[CompactionPart(content='an earlier summary')]))

    result = await agent(TieredCompaction[None](tiers=[CopyingDrop()], target_tokens=1), recorder).run(
        'next', message_history=earlier
    )

    assert recorder.kinds == ['compaction_start'], 'no end event: the copied summary is not new'
    assert summaries(result.all_messages()) == ['an earlier summary']


async def test_compact_now_emits_no_events() -> None:
    """`compact_now` runs between runs, where there is no event stream and no listener to cancel."""
    with patch.object(RunContext, '_publish_event', new_callable=AsyncMock) as publish:
        compacted = await compact_now(
            TieredCompaction(tiers=[summarizing()], target_tokens=1), history(), model=main_model()
        )

    publish.assert_not_awaited()
    assert summaries(compacted) == ['the summary']
