"""Core's `CompactionStartEvent` and `CompactionEndEvent` around a harness strategy's compaction.

Every strategy is a `compact_history` handler, so core's compaction step emits the events; no harness code does.
These are conformance tests of that: one pair per compaction, the strategy's handler id, one pair for a composite,
a start event without an end event when the strategy declines, and a cancelled attempt that doesn't compact.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from unittest.mock import AsyncMock, patch

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionRequest,
    CompactionResult,
    CompactionThreshold,
    Hooks,
    on_event,
)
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
    return SummarizingCompaction(model=FunctionModel(summarize, model_name='summarizer'), keep_messages=1)


def sliding() -> SlidingWindowCompaction[None]:
    return SlidingWindowCompaction(keep_messages=1, preserve_first_user_message=False)


def threshold() -> CompactionThreshold:
    """Asks for a compaction before every request."""
    return CompactionThreshold(tokens=1)


def agent(*capabilities: AbstractCapability[None]) -> Agent[None, str]:
    return Agent(main_model(), deps_type=type(None), capabilities=[threshold(), *capabilities])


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
    assert result.compactions == [record]


async def test_a_drop_emits_start_and_end_for_its_note() -> None:
    """A strategy that drops messages leaves a note of what it left out, which the end event's record locates."""
    recorder = Recorder()
    result = await agent(sliding(), recorder).run('next', message_history=history())

    start, end = recorder.events
    assert isinstance(start, CompactionStartEvent) and isinstance(end, CompactionEndEvent)
    assert (start.reason, start.messages_before) == ('threshold', 5)
    assert end.record.handler == 'sliding_window'
    assert end.record.part.content is not None and end.record.part.content.startswith('4 earlier messages')
    assert len(result.all_messages()) < 6, 'the window was applied'


async def test_a_strategy_that_declines_emits_a_start_event_and_no_end_event() -> None:
    """With nothing to drop, the strategy returns no result, so there is no part for a record and no end event."""
    recorder = Recorder()
    result = await agent(SlidingWindowCompaction(keep_messages=10), recorder).run('next', message_history=history())

    [start] = recorder.events
    assert isinstance(start, CompactionStartEvent)
    assert len(result.all_messages()) == 6, 'the history was kept whole'
    assert result.compactions == []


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
class Counted(AbstractCapability[None]):
    """A tier that records its calls and declines, or fails with `fails`."""

    fails: bool = False
    calls: list[str] = field(default_factory=list[str])

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        self.calls.append('compact')
        if self.fails:
            raise RuntimeError('unavailable')
        return None


def tiered(counted: Counted) -> TieredCompaction[None]:
    return TieredCompaction(tiers=[counted, summarizing()], target_tokens=1)


def fallback(counted: Counted) -> FallbackCompaction[None]:
    counted.fails = True
    return FallbackCompaction([counted, summarizing()], fallback_on=(RuntimeError,))


Composite = TieredCompaction[None] | FallbackCompaction[None]


@pytest.mark.parametrize(
    ('composite', 'handler'),
    [
        (tiered, 'tiered'),
        # `FallbackCompaction` reports the handler of the strategy whose compaction it kept.
        (fallback, 'summarizing'),
    ],
    ids=['tiered', 'fallback'],
)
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


@dataclass
class WritesSummary(AbstractCapability[None]):
    """A compaction capability of your own, which names itself with its result's `handler`."""

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        part = CompactionPart(content='custom summary')
        # Keeps the step that asked for it: the `compact_context` call and its return.
        kept = request.messages[-2:]
        return CompactionResult(messages=[ModelRequest(parts=[part]), *kept], part=part, handler='counted_custom')


async def test_a_cancelled_compaction_request_is_dropped_and_does_not_count_against_max_per_run() -> None:
    """Only a request whose compaction is kept counts: after a cancelled one, the model can ask again."""
    recorder = Recorder(cancel=1)
    built = Agent(
        requesting('c1', 'c2', 'c3'),
        deps_type=type(None),
        capabilities=[WritesSummary(), CompactOnRequest(max_per_run=1), recorder],
    )

    result = await built.run('go', message_history=history())

    started = [event for event in recorder.events if isinstance(event, CompactionStartEvent)]
    assert [(event.reason, event.cancelled) for event in started] == [
        ('model_requested', True),
        ('model_requested', False),
    ]
    assert [record.handler for record in result.compactions] == ['counted_custom']
    # The compaction kept the second call's step; the second request was accepted, the third refused.
    second, third = compact_returns(result.all_messages())
    assert second.startswith('Compaction scheduled')
    assert third == 'Not compacted: the limit of 1 compaction requests for this run has been reached.'


async def test_a_compaction_request_reports_its_focus_and_the_handler_id() -> None:
    recorder = Recorder()
    built = Agent(
        requesting('c1', focus='auth'),
        deps_type=type(None),
        capabilities=[WritesSummary(), CompactOnRequest(), recorder],
    )

    result = await built.run('go', message_history=history())

    start, end = recorder.events
    assert isinstance(start, CompactionStartEvent) and isinstance(end, CompactionEndEvent)
    assert (start.reason, start.focus) == ('model_requested', 'auth')
    assert end.record.handler == 'counted_custom'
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
        pytest.param(lambda: ClearToolResults(keep_pairs=1), 'clear_tool_results', id='clear_tool_results'),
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

    assert recorder.kinds == ['compaction_start', 'compaction_start', 'compaction_end']
    end = recorder.events[-1]
    assert isinstance(end, CompactionEndEvent) and end.record.handler == strategy
    [span] = compact_spans(spans)
    assert span.attributes is not None and span.attributes['pydantic_ai.compaction.strategy'] == strategy
    assert returns(second.all_messages()) != returns(tool_history())


async def test_compact_now_compacts_through_core_s_compaction_step() -> None:
    """`compact_now` compacts on a throwaway agent, whose compaction step emits the pair with reason `'manual'`."""
    with patch.object(RunContext, '_publish_event', new_callable=AsyncMock) as publish:
        compacted = await compact_now(
            TieredCompaction(tiers=[summarizing()], target_tokens=1), history(), model=main_model()
        )

    start, end = (call.args[0] for call in publish.await_args_list)
    assert isinstance(start, CompactionStartEvent) and start.reason == 'manual'
    assert isinstance(end, CompactionEndEvent) and end.record.handler == 'tiered'
    assert summaries(compacted) == ['the summary']
