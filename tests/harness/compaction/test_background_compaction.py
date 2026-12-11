"""`FallbackCompaction(background_start=...)`: summarize ahead of the trigger, swap the summary in when due."""

import asyncio
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace

import anyio
import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from pydantic_ai import Agent, AgentRunResult, ModelHTTPError, RunContext
from pydantic_ai.capabilities import AbstractCapability, CompactionRequest, CompactionResult, CompactionThreshold
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    BinaryContent,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage, UsageLimits
from pydantic_ai_harness.compaction import (
    FallbackCompaction,
    ResetCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
)
from pydantic_ai_harness.compaction._fallback_compaction import MAX_BACKGROUND_COMPACTIONS
from pydantic_ai_harness.work_log import InMemoryWorkLogStore, WorkLog
from tests._timeouts import READINESS_WAIT_TIMEOUT

TRIGGER = 2_000
"""`max_tokens` of every chain here; `background_start=0.5` starts the summary above 1,000."""

OLD = 'old ' * 4_000
"""The opening prompt: about 4,000 tokens of text, which the summary replaces."""

OVER = 'more ' * 800
"""A prompt of about 1,000 tokens: after a 1,150-token response, it takes the next request over the trigger."""


@dataclass
class Summarizer:
    """The summary model: waits for `release`, then answers, raises while `failures` remain, or is cancelled."""

    release: asyncio.Event = field(default_factory=asyncio.Event)
    started: asyncio.Event = field(default_factory=asyncio.Event)
    failures: int = 0
    cancel: bool = False
    calls: int = 0
    finished: int = 0
    cancelled: int = 0

    async def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.calls += 1
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if self.cancel:
            self.cancel = False
            raise asyncio.CancelledError
        if self.failures:
            self.failures -= 1
            raise ModelHTTPError(status_code=503, model_name='summarizer', body=None)
        self.finished += 1
        return ModelResponse(parts=[TextPart(f'summary {self.calls}')])

    async def wait_started(self) -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await self.started.wait()


@dataclass
class Main:
    """The conversation's model. Each response reports `input_tokens`, the context size the trigger reads."""

    input_tokens: list[int]
    tool_first: bool = False
    answer_after: Summarizer | None = None
    """When set, the final answer waits until this summarizer has started."""

    async def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        usage = RequestUsage(input_tokens=self.input_tokens.pop(0))
        last = messages[-1]
        if self.tool_first and not any(isinstance(part, ToolReturnPart) for part in last.parts):
            return ModelResponse(parts=[ToolCallPart('lookup', {}, tool_call_id='call-1')], usage=usage)
        if self.answer_after is not None:
            await self.answer_after.wait_started()
        return ModelResponse(parts=[TextPart('done')], usage=usage)


@dataclass
class Requesting(AbstractCapability[None]):
    """Sets `event` as a request starts, before the compaction listed after it runs."""

    event: asyncio.Event = field(default_factory=asyncio.Event)

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.event.set()
        return request_context

    async def wait(self) -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await self.event.wait()


def chain(summarizer: Summarizer, *, background_start: float | None = 0.5) -> FallbackCompaction[None]:
    return FallbackCompaction(
        fallback_chain=[
            SummarizingCompaction(model=FunctionModel(summarizer, model_name='summarizer'), keep_messages=1),
            SlidingWindowCompaction(keep_messages=1),
        ],
        max_tokens=None if background_start is None else TRIGGER,
        background_start=background_start,
        id='compaction',
    )


def agent(
    main: Main,
    compaction: FallbackCompaction[None],
    name: str = 'main',
    *,
    before: tuple[AbstractCapability[None], ...] = (),
) -> Agent[None, str]:
    built = Agent(
        FunctionModel(main, model_name=name),
        deps_type=type(None),
        # The threshold compacts; the chain's `max_tokens` only says what `background_start` is a share of.
        capabilities=[*before, CompactionThreshold(tokens=TRIGGER), compaction],
    )

    @built.tool_plain
    def lookup() -> str:
        return 'found it'

    return built


def opening(input_tokens: int) -> list[ModelMessage]:
    """A first turn, from an earlier run, whose response reported `input_tokens`."""
    return [
        ModelRequest.user_text_prompt(OLD),
        ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=input_tokens)),
    ]


def summaries(messages: list[ModelMessage]) -> list[str | None]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, CompactionPart)
    ]


@contextmanager
def traced(*, include_content: bool = True) -> Generator[InMemorySpanExporter]:
    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    Agent.instrument_all(InstrumentationSettings(tracer_provider=provider, include_content=include_content))
    try:
        yield spans
    finally:
        Agent.instrument_all(False)


def named(spans: InMemorySpanExporter, name: str) -> list[ReadableSpan]:
    return [span for span in spans.get_finished_spans() if span.name == name]


async def start_background(summarizer: Summarizer, compaction: FallbackCompaction[None]) -> list[ModelMessage]:
    """One run that starts a background summary and ends while it is still being written."""
    first = await agent(Main([1_150]), compaction).run('next', message_history=opening(1_100), conversation_id='c')
    await summarizer.wait_started()
    return first.all_messages()


@pytest.mark.parametrize(('input_tokens', 'starts'), [(990, False), (1_100, True)])
async def test_starts_above_the_background_threshold_only(input_tokens: int, starts: bool) -> None:
    summarizer = Summarizer()
    compaction = chain(summarizer)
    result = await agent(Main([input_tokens]), compaction).run(
        'next', message_history=opening(input_tokens), conversation_id='c'
    )
    assert ('c' in pydantic_ai.compaction.background_conversations) == starts
    if starts:
        await summarizer.wait_started()
    assert summarizer.calls == int(starts)
    assert len(result.all_messages()) == 4, 'the run went on without waiting for the summary'
    await compaction.aclose()


async def test_off_by_default_compacts_only_at_the_trigger() -> None:
    summarizer = Summarizer()
    summarizer.release.set()
    compaction = chain(summarizer, background_start=None)
    first = await agent(Main([1_900]), compaction).run('next', message_history=opening(1_900), conversation_id='c')
    assert 'c' not in pydantic_ai.compaction.background_conversations and summarizer.calls == 0
    second = await agent(Main([500]), compaction).run(
        'more ' * 200, message_history=first.all_messages(), conversation_id='c'
    )
    assert summarizer.calls == 1
    assert summaries(second.all_messages()) == ['summary 1']


async def test_held_summary_swaps_in_and_keeps_what_came_after_verbatim() -> None:
    summarizer = Summarizer()
    compaction = chain(summarizer)
    with traced() as spans:
        first = await agent(Main([1_150, 1_200], tool_first=True), compaction).run(
            'next', message_history=opening(1_100), conversation_id='c'
        )
        await summarizer.wait_started()
        assert 'c' in pydantic_ai.compaction.background_conversations and summarizer.finished == 0
        # The run called a tool and answered while the summary was still being written.
        added = first.all_messages()[3:]
        assert [type(message) for message in added] == [ModelResponse, ModelRequest, ModelResponse]
        assert first.usage.requests == 2, 'nothing has finished yet to count'

        summarizer.release.set()
        second = await agent(Main([500]), compaction).run(
            OVER, message_history=first.all_messages(), conversation_id='c'
        )
    summary, kept, *rest = second.all_messages()
    assert summaries([summary]) == ['summary 1']
    assert kept == first.all_messages()[2], 'the request the snapshot ended with is the tail the summary kept'
    assert rest[:3] == added, 'the tool call and its return, added during the summary, are kept verbatim'
    assert summarizer.calls == 1, 'no second summary: the held one was used'
    assert 'c' not in pydantic_ai.compaction.background_conversations
    assert first.usage.requests == 3, 'the summary request counts toward the run that started it'
    assert second.usage.requests == 1
    [background] = named(spans, 'background_compaction')
    assert dict(background.attributes or {}) == {
        'pydantic_ai.capability.id': 'compaction',
        'pydantic_ai.capability.namespace': 'compaction',
        'pydantic_ai.compaction.strategy': 'summarizing',
        'pydantic_ai.compaction.messages_before': 3,
    }
    [compacted] = named(spans, 'compact_messages')
    assert compacted.attributes is not None and compacted.attributes['pydantic_ai.compaction.background'] == 'used'


async def test_waits_for_a_summary_still_being_written() -> None:
    summarizer = Summarizer()
    compaction = chain(summarizer)
    history = await start_background(summarizer, compaction)
    requesting = Requesting()
    run = asyncio.create_task(
        agent(Main([500]), compaction, before=(requesting,)).run(OVER, message_history=history, conversation_id='c')
    )
    await requesting.wait()
    assert not run.done() and summarizer.finished == 0
    summarizer.release.set()
    second = await run
    assert summarizer.calls == 1
    assert summaries(second.all_messages()) == ['summary 1']


async def test_cancelled_wait_leaves_the_summary_for_later() -> None:
    summarizer = Summarizer()
    compaction = chain(summarizer)
    history = await start_background(summarizer, compaction)
    requesting = Requesting()
    run = asyncio.create_task(
        agent(Main([500]), compaction, before=(requesting,)).run(OVER, message_history=history, conversation_id='c')
    )
    await requesting.wait()
    run.cancel()
    await asyncio.wait((run,))
    assert 'c' in pydantic_ai.compaction.background_conversations and summarizer.cancelled == 0
    summarizer.release.set()
    second = await agent(Main([500]), compaction).run(OVER, message_history=history, conversation_id='c')
    assert summarizer.calls == 1
    assert summaries(second.all_messages()) == ['summary 1']


async def test_discarding_while_a_request_waits_falls_back_to_blocking_compaction() -> None:
    summarizer = Summarizer()
    compaction = chain(summarizer)
    history = await start_background(summarizer, compaction)
    requesting = Requesting()
    run = asyncio.create_task(
        agent(Main([500]), compaction, before=(requesting,)).run(OVER, message_history=history, conversation_id='c')
    )
    await requesting.wait()
    await compaction.aclose()
    assert summarizer.cancelled == 1
    summarizer.release.set()
    second = await run
    assert summarizer.calls == 2 and summarizer.finished == 1
    assert summaries(second.all_messages()) == ['summary 2']
    assert not pydantic_ai.compaction.background_conversations


async def compact_after(
    summarizer: Summarizer, prompt: str, *, model: str = 'main', outcome: str = 'stale'
) -> list[ModelMessage]:
    """Start a background summary in one run, then let `prompt` push the next run over the trigger."""
    compaction = chain(summarizer)
    history = await start_background(summarizer, compaction)
    summarizer.release.set()
    with traced() as spans:
        second = await agent(Main([500]), compaction, model).run(prompt, message_history=history, conversation_id='c')
    assert 'c' not in pydantic_ai.compaction.background_conversations
    [compacted] = named(spans, 'compact_messages')
    assert compacted.attributes is not None and compacted.attributes['pydantic_ai.compaction.background'] == outcome
    return second.all_messages()


async def test_too_much_new_content_falls_back_to_blocking_compaction() -> None:
    """The new prompt alone keeps the swapped-in history above the trigger."""
    summarizer = Summarizer()
    messages = await compact_after(summarizer, 'more ' * 6_000)
    assert summarizer.calls == 2, 'the held summary was dropped and the chain summarized again'
    assert summaries(messages) == ['summary 2']


async def start_counted(summarizer: Summarizer, compaction: FallbackCompaction[None]) -> AgentRunResult[str]:
    """One run that starts a background summary, which is then written: its usage is the run's."""
    first = await agent(Main([1_150]), compaction).run('next', message_history=opening(1_100), conversation_id='c')
    await summarizer.wait_started()
    (task,) = [task for task in asyncio.all_tasks() if task.get_name() == 'background_compaction']
    summarizer.release.set()
    await asyncio.wait((task,))
    assert first.usage.output_tokens == 2, 'the summary counts in the run that started it once it is written'
    return first


async def test_a_stale_summary_counts_once_in_the_run_that_started_it() -> None:
    """The dropped summary's tokens count in the run that started it; the blocking summary's in the run that wrote it."""
    summarizer = Summarizer()
    compaction = chain(summarizer)
    first = await start_counted(summarizer, compaction)
    second = await agent(Main([500]), compaction).run(
        'more ' * 6_000, message_history=first.all_messages(), conversation_id='c'
    )
    assert summarizer.calls == 2
    assert first.usage.output_tokens == 2
    assert second.usage.output_tokens == 2, 'only the blocking summary'


async def test_a_used_summary_counts_once_in_the_run_that_started_it() -> None:
    summarizer = Summarizer()
    compaction = chain(summarizer)
    first = await start_counted(summarizer, compaction)
    second = await agent(Main([500]), compaction).run(OVER, message_history=first.all_messages(), conversation_id='c')
    assert summaries(second.all_messages()) == ['summary 1']
    assert first.usage.output_tokens == 2
    assert second.usage.output_tokens == 0


async def test_a_discarded_summary_counts_in_the_run_that_started_it() -> None:
    summarizer = Summarizer()
    compaction = chain(summarizer)
    first = await start_counted(summarizer, compaction)
    await compaction.discard_background_compaction('c')
    assert first.usage.output_tokens == 2


async def test_a_summary_taken_outside_a_run_counts_in_the_run_that_started_it() -> None:
    summarizer = Summarizer()
    compaction = chain(summarizer)
    first = await start_counted(summarizer, compaction)
    history = [*first.all_messages(), ModelRequest.user_text_prompt('later')]
    main = FunctionModel(Main([]), model_name='main')
    compacted = await compaction.take_background_compaction(history, model=main, conversation_id='c')
    assert compacted is not None and summaries(compacted) == ['summary 1']
    assert first.usage.output_tokens == 2


async def test_a_background_summary_does_not_spend_the_runs_last_turn() -> None:
    """An early automatic compaction: a summary that would leave the run no turn after its request isn't written.

    With 3 requests, the summary would be the second, and the tool call's answer the third and last.
    """
    summarizer = Summarizer()
    summarizer.release.set()
    compaction = chain(summarizer)
    result = await agent(Main([1_150, 1_150], tool_first=True), compaction).run(
        'next',
        message_history=opening(1_100),
        conversation_id='c',
        usage_limits=UsageLimits(request_limit=3),
    )
    await compaction.aclose()
    assert result.output == 'done'
    assert summarizer.calls == 0
    assert result.usage.requests == 2


async def test_model_switch_falls_back_to_blocking_compaction() -> None:
    summarizer = Summarizer()
    messages = await compact_after(summarizer, OVER, model='other')
    assert summarizer.calls == 2
    assert summaries(messages) == ['summary 2']


async def test_summary_failure_falls_back_to_blocking_compaction() -> None:
    summarizer = Summarizer(failures=1)
    messages = await compact_after(summarizer, OVER, outcome='failed')
    assert summarizer.calls == 2 and summarizer.finished == 1
    assert summaries(messages) == ['summary 2']


@pytest.mark.parametrize('include_content', [False, True])
async def test_a_failed_summary_records_its_error_message_only_with_content(include_content: bool) -> None:
    """The error message can quote the conversation, so it is content."""
    summarizer = Summarizer(failures=1)
    compaction = chain(summarizer)
    with traced(include_content=include_content) as spans:
        history = await start_background(summarizer, compaction)
        summarizer.release.set()
        await agent(Main([500]), compaction).run(OVER, message_history=history, conversation_id='c')
    [background] = named(spans, 'background_compaction')
    [event] = [event for event in background.events if event.name == 'exception']
    message = str(ModelHTTPError(status_code=503, model_name='summarizer', body=None))
    assert background.status.status_code.name == 'ERROR'
    assert background.status.description == (f'ModelHTTPError: {message}' if include_content else None)
    assert (event.attributes or {}).get('exception.message') == (message if include_content else None)


async def test_cancelled_summary_falls_back_to_blocking_compaction() -> None:
    summarizer = Summarizer(cancel=True)
    messages = await compact_after(summarizer, OVER, outcome='failed')
    assert summarizer.calls == 2 and summarizer.finished == 1
    assert summaries(messages) == ['summary 2']


async def test_rewritten_history_drops_the_summary() -> None:
    summarizer = Summarizer()
    compaction = chain(summarizer)
    history = await start_background(summarizer, compaction)
    # A side run with a history of its own leaves it alone.
    await agent(Main([10]), compaction).run('side', conversation_id='c')
    assert 'c' in pydantic_ai.compaction.background_conversations and summarizer.cancelled == 0
    # Rewinding the conversation below the background threshold cancels it.
    rewound = [history[0], ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=200))]
    await agent(Main([210]), compaction).run('again', message_history=rewound, conversation_id='c')
    assert 'c' not in pydantic_ai.compaction.background_conversations and summarizer.cancelled == 1


async def test_another_history_above_the_threshold_replaces_the_summary() -> None:
    summarizer = Summarizer()
    compaction = chain(summarizer)
    await start_background(summarizer, compaction)
    other = [
        ModelRequest.user_text_prompt('elsewhere'),
        ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=1_100)),
    ]
    summarizer.started.clear()
    await agent(Main([1_150]), compaction).run('next', message_history=other, conversation_id='c')
    await summarizer.wait_started()
    assert summarizer.cancelled == 1 and summarizer.calls == 2
    assert 'c' in pydantic_ai.compaction.background_conversations
    await compaction.aclose()
    assert summarizer.cancelled == 2


async def test_a_conversations_first_run_leaves_its_summary_running() -> None:
    """The summary started in the run that began the conversation can finish before the next run."""
    summarizer = Summarizer()
    compaction = chain(summarizer)
    main = Main([1_100, 1_200], tool_first=True, answer_after=summarizer)
    result = await agent(main, compaction).run('go', conversation_id='c')
    assert summarizer.calls == 1, 'started on the second request'
    assert 'c' in pydantic_ai.compaction.background_conversations and summarizer.cancelled == 0
    assert len(result.all_messages()) == 4
    await compaction.discard_background_compaction('c')
    assert summarizer.cancelled == 1


async def test_a_run_ending_over_the_trigger_keeps_its_summary_for_the_next_request() -> None:
    summarizer = Summarizer()
    compaction = chain(summarizer)
    await agent(Main([2_100]), compaction).run('next', message_history=opening(1_100), conversation_id='c')
    await summarizer.wait_started()
    assert 'c' in pydantic_ai.compaction.background_conversations and summarizer.calls == 1
    await compaction.aclose()


async def test_take_background_compaction_outside_a_run() -> None:
    summarizer = Summarizer()
    compaction = chain(summarizer)
    history = [*await start_background(summarizer, compaction), ModelRequest.user_text_prompt('later')]
    summarizer.release.set()
    main = FunctionModel(Main([]), model_name='main')
    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    compacted = await compaction.take_background_compaction(
        history, model=main, conversation_id='c', tracer=provider.get_tracer('test')
    )
    assert compacted is not None and summaries(compacted) == ['summary 1']
    [span] = named(spans, 'compact_messages')
    assert span.attributes is not None and span.attributes['pydantic_ai.compaction.background'] == 'used'
    # The span names the strategy that ran and, like an in-run compaction's record, the one whose result it kept.
    assert (span.attributes['pydantic_ai.compaction.strategy'], span.attributes['pydantic_ai.compaction.handler']) == (
        'fallback',
        'summarizing',
    )
    assert compacted[-3:] == history[-3:]
    assert summarizer.calls == 1 and 'c' not in pydantic_ai.compaction.background_conversations
    assert await compaction.take_background_compaction(history, model=main, conversation_id='c') is None


async def test_take_background_compaction_drops_a_stale_one() -> None:
    summarizer = Summarizer()
    compaction = chain(summarizer)
    history = await start_background(summarizer, compaction)
    other = FunctionModel(Main([]), model_name='other')
    assert await compaction.take_background_compaction(history, model=other, conversation_id='c') is None
    assert 'c' not in pydantic_ai.compaction.background_conversations and summarizer.cancelled == 1


async def test_discard_and_aclose_cancel_running_work() -> None:
    summarizer = Summarizer()
    compaction = chain(summarizer)
    await start_background(summarizer, compaction)
    (discarded,) = [task for task in asyncio.all_tasks() if task.get_name() == 'background_compaction']
    await compaction.discard_background_compaction('c')
    assert discarded.done()
    await compaction.discard_background_compaction('c')
    assert 'c' not in pydantic_ai.compaction.background_conversations and summarizer.cancelled == 1
    summarizer.started.clear()
    await start_background(summarizer, compaction)
    (closed,) = [task for task in asyncio.all_tasks() if task.get_name() == 'background_compaction']
    await compaction.aclose()
    assert closed.done()
    assert 'c' not in pydantic_ai.compaction.background_conversations and summarizer.cancelled == 2


async def test_a_run_ending_in_the_background_band_starts_a_summary_for_the_next_run() -> None:
    summarizer = Summarizer()
    compaction = chain(summarizer)
    first = await agent(Main([1_200]), compaction).run('next', message_history=opening(900), conversation_id='c')
    await summarizer.wait_started()
    assert 'c' in pydantic_ai.compaction.background_conversations and summarizer.calls == 1, 'started when the run ended'
    summarizer.release.set()
    second = await agent(Main([500]), compaction).run(
        'more ' * 900, message_history=first.all_messages(), conversation_id='c'
    )
    assert summaries(second.all_messages()) == ['summary 1'] and summarizer.calls == 1
    await compaction.aclose()


async def test_holds_a_bounded_number_of_conversations() -> None:
    """Conversations that end without a discard, such as one-shot runs, never pile up past the bound."""
    summarizer = Summarizer()
    compaction = chain(summarizer)
    conversations = [f'c{index}' for index in range(MAX_BACKGROUND_COMPACTIONS + 1)]
    for conversation_id in conversations:
        await agent(Main([1_150]), compaction).run(
            'next', message_history=opening(1_100), conversation_id=conversation_id
        )
    assert pydantic_ai.compaction.background_conversations == frozenset(conversations[1:]), 'the oldest was cancelled'
    # Replacing a held conversation's summary reuses its slot instead of evicting another.
    other = [
        ModelRequest.user_text_prompt('elsewhere'),
        ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=1_100)),
    ]
    await agent(Main([1_150]), compaction).run('next', message_history=other, conversation_id=conversations[3])
    assert pydantic_ai.compaction.background_conversations == frozenset(conversations[1:])
    await compaction.aclose()


async def test_rejected_inside_a_durable_workflow() -> None:
    class DBOSDurability(AbstractCapability[None]):
        in_durable_context = True

    DBOSDurability.__module__ = 'pydantic_ai.durable_exec.dbos'
    compaction = chain(Summarizer())
    with pytest.raises(UserError, match='durable workflow or flow'):
        await agent(Main([]), compaction, before=(DBOSDurability(),)).run('hi')


@dataclass
class KeepLast(AbstractCapability[None]):
    """A handler of the application's own: a note, then the last message."""

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        part = CompactionPart(content='Earlier messages were left out.')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), request.messages[-1]], part=part, handler='keep_last', kept_from=1
        )


@pytest.mark.parametrize(
    ('make', 'strategy'),
    [
        pytest.param(lambda: SlidingWindowCompaction(keep_messages=1, receipts=True), 'sliding_window', id='receipt'),
        pytest.param(
            lambda: ResetCompaction(WorkLog[None](InMemoryWorkLogStore()), keep_messages=1), 'reset', id='reset'
        ),
        pytest.param(KeepLast, 'keep_last', id='own-handler'),
    ],
)
async def test_a_held_compaction_of_any_strategy_swaps_in(
    make: Callable[[], AbstractCapability[None]], strategy: str
) -> None:
    """What a strategy records as it compacts in the background, like a receipt or a reset's number, isn't lost."""
    first_in_chain = make()
    compaction = FallbackCompaction(fallback_chain=[first_in_chain], max_tokens=TRIGGER, background_start=0.5)
    before = (first_in_chain.work_log,) if isinstance(first_in_chain, ResetCompaction) else ()
    # A short prompt, which a reset and a sliding window keep, then a long tool result they leave out.
    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('hi'),
        ModelResponse(parts=[ToolCallPart('lookup', {}, tool_call_id='old')]),
        ModelRequest(parts=[ToolReturnPart('lookup', OLD, tool_call_id='old')]),
        ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=1_100)),
    ]
    with traced() as spans:
        first = await agent(Main([1_150]), compaction, before=before).run(
            'next', message_history=history, conversation_id='c'
        )
        await asyncio.gather(*(task for task in asyncio.all_tasks() if task.get_name() == 'background_compaction'))
        second = await agent(Main([500]), compaction, before=before).run(
            OVER, message_history=first.all_messages(), conversation_id='c'
        )
    [background] = named(spans, 'background_compaction')
    assert background.attributes is not None and background.attributes['pydantic_ai.compaction.strategy'] == strategy
    [compacted] = named(spans, 'compact_messages')
    assert compacted.attributes is not None and compacted.attributes['pydantic_ai.compaction.background'] == 'used'
    assert [record.handler for record in second.compactions] == [strategy]


@pytest.mark.parametrize('start', [0.0, 1.0])
def test_background_start_is_a_fraction_below_one(start: float) -> None:
    with pytest.raises(ValueError, match='background_start must be'):
        FallbackCompaction(fallback_chain=[SlidingWindowCompaction()], max_tokens=1, background_start=start)


def test_background_start_needs_a_trigger() -> None:
    with pytest.raises(ValueError, match='needs a max_tokens or max_fraction trigger'):
        FallbackCompaction(fallback_chain=[SlidingWindowCompaction()], background_start=0.5)


async def compact_image_history(summarizer: Summarizer, prompt: str) -> list[ModelMessage]:
    """An image billed at 900 tokens, which the text estimate can't see, is summarized away, then `prompt` follows.

    The overhead before the first response, instructions and tool definitions, is 200 tokens.
    """
    compaction = chain(summarizer)
    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('hi'),
        ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=200)),
        ModelRequest(parts=[UserPromptPart(['look', BinaryContent(b'\x89PNG', media_type='image/png')])]),
        ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=1_100)),
    ]
    first = await agent(Main([1_150]), compaction).run('next', message_history=history, conversation_id='c')
    await summarizer.wait_started()
    summarizer.release.set()
    second = await agent(Main([500]), compaction).run(prompt, message_history=first.all_messages(), conversation_id='c')
    assert 'c' not in pydantic_ai.compaction.background_conversations
    return second.all_messages()


async def test_held_summary_of_content_the_text_estimate_underprices_is_used() -> None:
    """About 1,200 tokens after the swap: the image's billed size, not its text estimate, is what the summary freed."""
    summarizer = Summarizer()
    messages = await compact_image_history(summarizer, OVER)
    assert summaries(messages) == ['summary 1']
    assert summarizer.calls == 1, 'no second summary: the held one was used'


async def test_held_summary_of_content_the_text_estimate_underprices_still_goes_stale() -> None:
    """About 2,300 tokens after the swap, over the trigger, so the chain summarizes again."""
    summarizer = Summarizer()
    messages = await compact_image_history(summarizer, 'more ' * 1_700)
    assert summaries(messages) == ['summary 2']
    assert summarizer.calls == 2


@pytest.mark.parametrize(
    ('prompt', 'outcome'),
    [
        pytest.param(OVER, 'used', id='fits'),
        pytest.param('more ' * 1_200, 'stale', id='over-the-trigger'),
    ],
)
async def test_overhead_in_the_first_usage_is_not_credited_as_reclaimed(prompt: str, outcome: str) -> None:
    """The first response's usage bills 600 tokens of tool definitions the text estimate can't see.

    They stay in every request, so a summary that leaves the next one about 2,100 tokens is still stale.
    """
    summarizer = Summarizer()
    compaction = chain(summarizer)
    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('word ' * 400),
        ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=1_100)),
    ]
    first = await agent(Main([1_150]), compaction).run('next', message_history=history, conversation_id='c')
    await summarizer.wait_started()
    summarizer.release.set()
    with traced() as spans:
        await agent(Main([500]), compaction).run(prompt, message_history=first.all_messages(), conversation_id='c')
    [compacted] = named(spans, 'compact_messages')
    assert compacted.attributes is not None and compacted.attributes['pydantic_ai.compaction.background'] == outcome
    assert summarizer.calls == (1 if outcome == 'used' else 2)


@dataclass
class Routed:
    """The model an earlier capability routes every request to: it answers the conversation and writes summaries."""

    main: Main
    summary_settings: list[ModelSettings | None] = field(default_factory=list[ModelSettings | None])
    answer_after: asyncio.Event | None = None
    """When set, the conversation's answer waits for it."""
    answering: asyncio.Event = field(default_factory=asyncio.Event)

    async def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.instructions is not None and 'summarization assistant' in info.instructions:
            self.summary_settings.append(info.model_settings)
            return ModelResponse(parts=[TextPart('routed summary')])
        self.answering.set()
        if self.answer_after is not None:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await self.answer_after.wait()
        return await self.main(messages, info)


@dataclass
class RouteTo(AbstractCapability[None]):
    """Sends every request to `model` with `settings`, as a routing capability ahead of the compaction would."""

    model: FunctionModel
    settings: ModelSettings

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        return replace(request_context, model=self.model, model_settings=self.settings)


async def test_concurrent_runs_on_one_conversation_start_with_their_own_routes() -> None:
    """A run's background summary goes to its own request's route while another run on the conversation goes elsewhere."""
    first_done = asyncio.Event()
    eu = Routed(Main([1_150]))
    us = Routed(Main([10]), answer_after=first_done)
    eu.answer_after = us.answering
    compaction = FallbackCompaction(
        fallback_chain=[SummarizingCompaction(keep_messages=1), SlidingWindowCompaction(keep_messages=1)],
        max_tokens=TRIGGER,
        background_start=0.5,
    )
    route_eu = RouteTo(FunctionModel(eu, model_name='eu'), {'extra_headers': {'x-route': 'eu'}})
    route_us = RouteTo(FunctionModel(us, model_name='us'), {'extra_headers': {'x-route': 'us'}})

    async def first_run() -> None:
        # Below `background_start` at its request, above it once answered: its `after_run` starts the summary.
        await agent(Main([]), compaction, before=(route_eu,)).run(
            'next', message_history=opening(900), conversation_id='c'
        )
        first_done.set()

    # The second run's request is routed while the first's is in flight, and it ends after the first.
    await asyncio.gather(first_run(), agent(Main([]), compaction, before=(route_us,)).run('hi', conversation_id='c'))
    (task,) = [task for task in asyncio.all_tasks() if task.get_name() == 'background_compaction']
    await asyncio.wait((task,))

    assert [settings and settings.get('extra_headers') for settings in eu.summary_settings] == [{'x-route': 'eu'}]
    assert us.summary_settings == []
    await compaction.aclose()


async def test_a_background_summary_goes_to_the_model_and_settings_the_request_was_routed_to() -> None:
    """A summarizer without a `model` writes it with the request's model and settings, not the run's."""
    routed = Routed(Main([1_150]))
    compaction = FallbackCompaction(
        fallback_chain=[SummarizingCompaction(keep_messages=1), SlidingWindowCompaction(keep_messages=1)],
        max_tokens=TRIGGER,
        background_start=0.5,
    )
    route = RouteTo(FunctionModel(routed, model_name='routed'), {'extra_headers': {'x-route': 'eu'}})

    first = await agent(Main([]), compaction, before=(route,)).run(
        'next', message_history=opening(1_100), conversation_id='c'
    )
    (task,) = [task for task in asyncio.all_tasks() if task.get_name() == 'background_compaction']
    await asyncio.wait((task,))

    # The run's data-handling settings, which a summary on its model inherits.
    assert [settings and settings.get('extra_headers') for settings in routed.summary_settings] == [{'x-route': 'eu'}]
    history = [*first.all_messages(), ModelRequest.user_text_prompt('later')]
    compacted = await compaction.take_background_compaction(history, model=route.model, conversation_id='c')
    assert compacted is not None and summaries(compacted) == ['routed summary'], 'held for the routed model'


async def test_a_failed_or_cancelled_run_leaves_no_route_behind() -> None:
    """The request's route is dropped however the run ends, not only in `after_run`, which a failed run skips."""
    requested = asyncio.Event()

    async def failing(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            return ModelResponse(parts=[ToolCallPart('lookup', {}, tool_call_id='call-1')])
        raise ModelHTTPError(status_code=500, model_name='main', body=None)

    async def hanging(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requested.set()
        await asyncio.Event().wait()
        raise AssertionError('unreachable')  # pragma: no cover

    compaction = chain(Summarizer())

    with pytest.raises(ModelHTTPError):
        await agent(Main([]), compaction, before=(RouteTo(FunctionModel(failing), {}),)).run('hi')
    assert compaction._requested_with == {}  # pyright: ignore[reportPrivateUsage]

    run = asyncio.ensure_future(agent(Main([]), compaction, before=(RouteTo(FunctionModel(hanging), {}),)).run('hi'))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await requested.wait()
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert compaction._requested_with == {}  # pyright: ignore[reportPrivateUsage]
