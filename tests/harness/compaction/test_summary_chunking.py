"""`SummarizingCompaction` fitting its summary requests into a summarizer model's smaller context window."""

from __future__ import annotations

import re
from collections.abc import Callable

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import CompactionModelRequest, CompactionRequest, CompactionThreshold
from pydantic_ai.exceptions import ModelContextWindowExceededError, UsageLimitExceeded
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_harness.compaction import (
    FallbackCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
    estimate_token_count,
)
from pydantic_ai_harness.compaction._shared import HARNESS_HISTORY_NOTE
from tests.harness.compaction._compact import handled

try:
    from logfire.testing import CaptureLogfire

    logfire_installed = True
except ImportError:  # pragma: no cover
    logfire_installed = False


_NOTE_TOKENS = len(HARNESS_HISTORY_NOTE) // 4
"""What the note on reading the transcript, which every summary request's instructions carry, takes of a window."""

_WINDOW = 2_300 + _NOTE_TOKENS
"""The summarizer's context window in these tests, far smaller than the histories they summarize, with room for the note."""


class _Summarizer:
    """A summarizer with a *window*-token context window that rejects a request over it, as a provider does.

    Its profile states the window unless *known* is false, so the capability has none to fit. Each request's
    prompt is recorded, and its summary names the request, so a test can see which summary the next request
    was asked to update.
    """

    def __init__(self, *, window: int = _WINDOW, known: bool = True, settings: ModelSettings | None = None) -> None:
        self.window = window
        self.prompts: list[str] = []
        self.request_tokens: list[int] = []
        profile = ModelProfile(context_window=window) if known else None
        self.model = FunctionModel(self._summarize, profile=profile, settings=settings)

    def _summarize(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tokens = estimate_token_count(messages)
        if tokens > self.window:
            raise ModelContextWindowExceededError(model_name='small-summarizer', message='prompt is too long')
        self.request_tokens.append(tokens)
        self.prompts.append(
            '\n'.join(
                part.content
                for message in messages
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            )
        )
        return ModelResponse(parts=[TextPart(f'summary {len(self.prompts)}')])


def _reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('done')])


def _agent(compaction: SummarizingCompaction[None]) -> Agent[None, str]:
    return Agent(FunctionModel(_reply), deps_type=type(None), capabilities=[CompactionThreshold(tokens=1), compaction])


def _turns(count: int, size: int = 1_200) -> list[ModelMessage]:
    """*count* question-and-answer turns, each answer *size* characters, each turn numbered."""
    history: list[ModelMessage] = []
    for index in range(count):
        history += [
            ModelRequest(parts=[UserPromptPart(f'question {index}')]),
            ModelResponse(parts=[TextPart(f'answer {index} ' + 'x' * size)]),
        ]
    return history


def _tool_turns(count: int, size: int = 400) -> list[ModelMessage]:
    """*count* tool calls, each to its own tool and answered by a *size*-character return, after one question."""
    history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('question')])]
    for index in range(count):
        history += [
            ModelResponse(parts=[ToolCallPart(f'tool_{index}', {}, tool_call_id=f'call_{index}')]),
            ModelRequest(parts=[ToolReturnPart(f'tool_{index}', 'y' * size, tool_call_id=f'call_{index}')]),
        ]
    return [*history, ModelResponse(parts=[TextPart('all tools ran')])]


def _compaction(
    summarizer: _Summarizer,
    *,
    tool_return_max_chars: int | None = 500,
    model_settings: ModelSettings | None = None,
    instructions: str = SummarizingCompaction.instructions,
    tokenizer: Callable[[str], int] | None = None,
    summary_prompt: str = SummarizingCompaction.summary_prompt,
    incremental: bool = True,
    incremental_instruction: str | None = None,
    max_summary_tokens: int | None = None,
) -> SummarizingCompaction[None]:
    """A compaction that summarizes all of a history with *summarizer* when the next prompt is added."""
    return SummarizingCompaction(
        summarizer.model,
        keep_messages=1,
        tool_return_max_chars=tool_return_max_chars,
        model_settings=model_settings,
        instructions=instructions,
        tokenizer=tokenizer,
        summary_prompt=summary_prompt,
        incremental=incremental,
        incremental_instruction=incremental_instruction,
        max_summary_tokens=max_summary_tokens,
    )


_TINY_WINDOW = 200 + _NOTE_TOKENS
"""A window that a handful of short turns overflows many times over, so the request bound is reached cheaply.

It holds the note on reading the transcript that every summary request's instructions carry, on top of 200 tokens.
"""


def _tiny_compaction(
    summarizer: _Summarizer,
    *,
    tool_return_max_chars: int | None = 500,
    tokenizer: Callable[[str], int] | None = None,
) -> SummarizingCompaction[None]:
    """A compaction with a bare prompt and instructions, leaving most of `_TINY_WINDOW` to the transcript.

    The summary's reserve is the 50 tokens a quarter of 200 is, so the note doesn't grow it.
    """
    return _compaction(
        summarizer,
        tool_return_max_chars=tool_return_max_chars,
        model_settings=ModelSettings(max_tokens=50),
        tokenizer=tokenizer,
        summary_prompt='{messages}',
        instructions='Summarize.',
    )


async def _compact_directly(compaction: SummarizingCompaction[None], history: list[ModelMessage]) -> list[ModelMessage]:
    """Call the `compact_history` hook itself, as a manual compaction does."""
    return await handled(compaction, history)


async def _assert_skipped_on_its_trigger(
    compaction: SummarizingCompaction[None], history: list[ModelMessage], capfire: CaptureLogfire
) -> None:
    """On its own trigger, the overflowing summary is a skipped attempt: the run goes on with the history unchanged."""
    agent = _agent(compaction)
    agent.instrument = InstrumentationSettings()

    result = await agent.run('next', message_history=history)

    assert result.output == 'done'
    assert result.all_messages()[: len(history)] == history
    assert not any(isinstance(part, CompactionPart) for message in result.all_messages() for part in message.parts)
    [span] = [span for span in capfire.exporter.exported_spans_as_dict() if span['name'] == 'compact_messages']
    assert span['attributes']['compaction.skipped'] == 'summary_failed'
    assert span['attributes']['error.type'] == 'pydantic_ai.exceptions.ModelContextWindowExceededError'


def _summary(messages: list[ModelMessage]) -> str:
    [summary] = [part.content for message in messages for part in message.parts if isinstance(part, CompactionPart)]
    assert summary is not None
    return summary


class TestSummarizingCompaction:
    async def test_a_history_over_the_summarizer_window_is_summarized_in_chunks(self) -> None:
        """The #12115 repro: the history doesn't fit the summarizer's window, and the run still gets its summary."""
        summarizer = _Summarizer()
        history = _turns(12)
        assert estimate_token_count(history) > _WINDOW
        agent = _agent(_compaction(summarizer))

        result = await agent.run('next', message_history=history)

        assert len(summarizer.prompts) == snapshot(6)
        assert _summary(result.all_messages()) == f'summary {len(summarizer.prompts)}'
        assert all(tokens <= _WINDOW for tokens in summarizer.request_tokens)

    @pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
    async def test_one_request_overflows_without_a_known_window(self, capfire: CaptureLogfire) -> None:
        """Without a window to fit, the request goes out whole, as before, and the provider rejects it.

        On the capability's own trigger that's a failed summary, so the attempt is skipped.
        """
        await _assert_skipped_on_its_trigger(_compaction(_Summarizer(known=False)), _turns(12), capfire)

    async def test_one_request_overflowing_without_a_known_window_raises_from_a_direct_call(self) -> None:
        with pytest.raises(ModelContextWindowExceededError, match='prompt is too long'):
            await _compact_directly(_compaction(_Summarizer(known=False)), _turns(12))

    async def test_each_chunk_updates_the_summary_of_the_chunks_before_it(self) -> None:
        summarizer = _Summarizer()
        history = _turns(12)
        agent = _agent(_compaction(summarizer))

        await agent.run('next', message_history=history)

        anchors = [
            re.findall(r'<previous-summary>\n(.*?)\n</previous-summary>', prompt) for prompt in summarizer.prompts
        ]
        assert anchors == snapshot([[], ['summary 1'], ['summary 2'], ['summary 3'], ['summary 4'], ['summary 5']])
        # Every turn is summarized exactly once, oldest first.
        questions = [re.findall(r'question (\d+)', prompt) for prompt in summarizer.prompts]
        assert [int(index) for chunk in questions for index in chunk] == list(range(12))

    async def test_the_incremental_instruction_applies_between_chunks_without_incremental(self) -> None:
        summarizer = _Summarizer()
        notes = 'Keep the list of open PRs current.'
        agent = _agent(_compaction(summarizer, incremental=False, incremental_instruction=notes))

        await agent.run('next', message_history=_turns(12))

        assert len(summarizer.prompts) > 1
        assert notes not in summarizer.prompts[0]
        assert all(f'{notes}\n\n<previous-summary>' in prompt for prompt in summarizer.prompts[1:])

    async def test_the_caller_anchor_starts_the_chain(self) -> None:
        """An earlier compaction's summary is what the first chunk updates."""
        summarizer = _Summarizer()
        history: list[ModelMessage] = [
            ModelRequest(parts=[CompactionPart(content='earlier summary', metadata=_ours_metadata())]),
            *_turns(12),
        ]
        agent = _agent(_compaction(summarizer))

        result = await agent.run('next', message_history=history)

        anchors = [
            re.findall(r'<previous-summary>\n(.*?)\n</previous-summary>', prompt) for prompt in summarizer.prompts
        ]
        assert anchors == snapshot(
            [['earlier summary'], ['summary 1'], ['summary 2'], ['summary 3'], ['summary 4'], ['summary 5']]
        )
        assert _summary(result.all_messages()) == f'summary {len(summarizer.prompts)}'

    async def test_a_chunk_keeps_each_tool_call_with_its_return(self) -> None:
        summarizer = _Summarizer()
        history = _tool_turns(40)
        agent = _agent(_compaction(summarizer, tool_return_max_chars=None))

        await agent.run('next', message_history=history)

        assert len(summarizer.prompts) == snapshot(7)
        for index in range(40):
            [prompt] = [prompt for prompt in summarizer.prompts if f'tool="tool_{index}"' in prompt]
            assert prompt.count(f'tool="tool_{index}"') == 2
            assert re.search(rf'<summary_part role="tool_call" step="\d+" tool="tool_{index}"', prompt)
            assert re.search(rf'<summary_part role="tool_return" step="\d+" tool="tool_{index}"', prompt)

    async def test_the_summary_budget_is_left_free_in_every_request(self) -> None:
        """The summarizer's `max_tokens` is reserved for the summary, so a larger one makes smaller chunks."""
        history = _turns(12)
        default = _Summarizer()
        reserved = _Summarizer(settings=ModelSettings(max_tokens=1_200))

        for summarizer in (default, reserved):
            agent = _agent(_compaction(summarizer))
            await agent.run('next', message_history=history)

        # The default reserve is a quarter of the window, at most 8,192 tokens.
        assert all(tokens <= _WINDOW - _WINDOW // 4 for tokens in default.request_tokens)
        assert all(tokens <= _WINDOW - 1_200 for tokens in reserved.request_tokens)
        assert (len(default.prompts), len(reserved.prompts)) == snapshot((6, 12))

    async def test_a_summarizer_setting_reserve_on_the_capability_counts(self) -> None:
        history = _turns(12)
        summarizer = _Summarizer()
        compaction = _compaction(summarizer, model_settings=ModelSettings(max_tokens=1_200))
        agent = _agent(compaction)

        await agent.run('next', message_history=history)

        assert all(tokens <= _WINDOW - 1_200 for tokens in summarizer.request_tokens)
        assert len(summarizer.prompts) == snapshot(12)

    async def test_a_smaller_max_summary_tokens_sets_the_reserve(self) -> None:
        history = _turns(12)
        summarizer = _Summarizer(settings=ModelSettings(max_tokens=1_200))
        agent = _agent(_compaction(summarizer, max_summary_tokens=500))

        await agent.run('next', message_history=history)

        assert all(tokens <= _WINDOW - 500 for tokens in summarizer.request_tokens)
        assert len(summarizer.prompts) == snapshot(4)

    async def test_a_message_larger_than_a_chunk_has_its_tool_output_cut_to_fit(self) -> None:
        summarizer = _Summarizer()
        history = _tool_turns(3, size=20_000)
        agent = _agent(_compaction(summarizer, tool_return_max_chars=None))

        result = await agent.run('next', message_history=history)

        assert len(summarizer.prompts) == snapshot(5)
        assert all(tokens <= _WINDOW for tokens in summarizer.request_tokens)
        for index in range(3):
            # Each return is summarized, cut with the truncation marker rather than dropped.
            [prompt] = [prompt for prompt in summarizer.prompts if f'tool="tool_{index}"' in prompt]
            assert re.search(rf'tool="tool_{index}" [^>]*>y+ \[cut\]</summary_part>', prompt)
        assert _summary(result.all_messages()) == f'summary {len(summarizer.prompts)}'

    async def test_a_history_that_fits_is_summarized_in_one_unchanged_request(self) -> None:
        history = _turns(12)
        small = _Summarizer()
        large = _Summarizer(window=1_000_000)
        unknown = _Summarizer(window=1_000_000, known=False)

        for summarizer in (large, unknown, small):
            agent = _agent(_compaction(summarizer))
            await agent.run('next', message_history=history)

        # A window the request fits sends the one request a summarizer without a known window gets.
        assert len(large.prompts) == 1
        assert large.prompts == unknown.prompts
        assert all(f'question {index}' in large.prompts[0] for index in range(12))
        assert '<previous-summary>' not in large.prompts[0]
        assert len(small.prompts) > 1

    @pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
    async def test_a_request_whose_fixed_part_alone_overflows_goes_out_whole(self, capfire: CaptureLogfire) -> None:
        """With no room for any transcript, the request isn't chunked: the provider decides, as before."""
        summarizer = _Summarizer()
        compaction = _compaction(summarizer, instructions='Summarize. ' * 2_000)

        await _assert_skipped_on_its_trigger(compaction, _turns(2, size=10), capfire)

        assert summarizer.prompts == []

    async def test_a_request_whose_fixed_part_alone_overflows_raises_from_a_direct_call(self) -> None:
        compaction = _compaction(_Summarizer(), instructions='Summarize. ' * 2_000)

        with pytest.raises(ModelContextWindowExceededError, match='prompt is too long'):
            await _compact_directly(compaction, _turns(2, size=10))

    @pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
    async def test_the_span_records_the_summary_calls(self, capfire: CaptureLogfire) -> None:
        history = _turns(12)
        for summarizer in (_Summarizer(), _Summarizer(window=1_000_000)):
            agent = _agent(_compaction(summarizer))
            agent.instrument = InstrumentationSettings()
            await agent.run('next', message_history=history)

        spans = [span for span in capfire.exporter.exported_spans_as_dict() if span['name'] == 'compact_messages']
        assert [span['attributes'].get('compaction.summary_calls') for span in spans] == [6, None]

    @pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
    async def test_a_history_estimated_over_32_requests_fails_before_any_request(self, capfire: CaptureLogfire) -> None:
        """A history that needs more than 32 requests fails as an overflowing request would, without sending one.

        On the capability's own trigger, that's a skipped attempt.
        """
        summarizer = _Summarizer(window=_TINY_WINDOW)

        await _assert_skipped_on_its_trigger(_tiny_compaction(summarizer), _turns(40, size=600), capfire)

        assert summarizer.prompts == []

    async def test_a_history_estimated_over_32_requests_raises_from_a_direct_call(self) -> None:
        summarizer = _Summarizer(window=_TINY_WINDOW)

        with pytest.raises(ModelContextWindowExceededError, match='more than 32 summary requests'):
            await _compact_directly(_tiny_compaction(summarizer), _turns(40, size=600))

        assert summarizer.prompts == []

    async def test_fallback_compaction_falls_back_on_a_history_over_32_requests(self) -> None:
        """`FallbackCompaction` moves on to its next strategy when the summary would need more than 32 requests."""
        summarizer = _Summarizer(window=_TINY_WINDOW)
        history = _turns(40, size=600)
        sliding = SlidingWindowCompaction[None](keep_messages=4)
        result = await handled(FallbackCompaction[None]([_tiny_compaction(summarizer), sliding]), history)

        assert summarizer.prompts == []
        assert result == await handled(sliding, history)
        assert len(result) < len(history)

    async def test_a_return_over_32_requests_long_is_cut_rather_than_refused(self) -> None:
        """The bound counts a return as the request it's cut to fit, not its full length."""
        summarizer = _Summarizer(window=_TINY_WINDOW)
        # Uncut, the return alone is more than 32 requests' worth of tokens.
        history = _tool_turns(1, size=8_000)
        agent = _agent(_tiny_compaction(summarizer, tool_return_max_chars=None))

        result = await agent.run('next', message_history=history)

        assert len(summarizer.prompts) == snapshot(3)
        assert all(tokens <= _TINY_WINDOW for tokens in summarizer.request_tokens)
        [prompt] = [prompt for prompt in summarizer.prompts if 'tool="tool_0"' in prompt]
        assert re.search(r'tool="tool_0" [^>]*>y+ \[cut\]</summary_part>', prompt)
        assert _summary(result.all_messages()) == f'summary {len(summarizer.prompts)}'

    async def test_a_summary_never_takes_more_than_32_requests(self) -> None:
        """Chunks that hold less than the budget are caught once the rest can't fit the requests left."""
        summarizer = _Summarizer(window=_TINY_WINDOW)
        # Each tool call and its return take over half of what a chunk can hold, so a chunk holds one of the 40.
        history = _tool_turns(40, size=200)

        with pytest.raises(ModelContextWindowExceededError, match='more than 32 summary requests'):
            await _compact_directly(_tiny_compaction(summarizer, tool_return_max_chars=None), history)

        assert 0 < len(summarizer.prompts) < 32
        assert all(prompt.count('role="tool_return"') == 1 for prompt in summarizer.prompts)

    @pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
    async def test_a_summary_past_32_requests_on_its_trigger_is_skipped(self, capfire: CaptureLogfire) -> None:
        """Stopped mid-way on the capability's own trigger, the attempt is skipped, the summaries so far dropped."""
        summarizer = _Summarizer(window=_TINY_WINDOW)
        compaction = _tiny_compaction(summarizer, tool_return_max_chars=None)

        await _assert_skipped_on_its_trigger(compaction, _tool_turns(40, size=200), capfire)

        assert 0 < len(summarizer.prompts) < 32

    async def test_each_message_is_measured_about_once_however_many_chunks(self) -> None:
        """Choosing a chunk measures only its own candidates, never the rest of the history.

        Measured against the transcript sent, the text tokenized stays the same as the history doubles, where
        re-measuring the rest of the history for each chunk would double it too.
        """
        requests: list[int] = []
        ratios: list[float] = []
        for turns in (6, 12, 24):
            measured: list[int] = []

            def tokenizer(text: str) -> int:
                measured.append(len(text))
                return len(text) // 4

            summarizer = _Summarizer(window=_TINY_WINDOW)
            agent = _agent(_tiny_compaction(summarizer, tokenizer=tokenizer))
            await agent.run('next', message_history=_turns(turns, size=100))

            requests.append(len(summarizer.prompts))
            ratios.append(sum(measured) / sum(len(prompt) for prompt in summarizer.prompts))

        assert requests == snapshot([5, 11, 23])
        assert all(ratio < 12 for ratio in ratios)
        assert ratios[-1] < 1.5 * ratios[0]


def _ours_metadata() -> dict[str, object]:
    """The metadata marking a `CompactionPart` as a summary `SummarizingCompaction` wrote."""
    return {'pydantic-ai-harness.compaction.summary.v1': True}


class _SpendingSummarizer(_Summarizer):
    """A summarizer during whose first request the run it compacts for makes its last requests."""

    def __init__(self, usage: RunUsage) -> None:
        self.usage = usage
        super().__init__()

    def _summarize(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.usage.requests = 9
        return super()._summarize(messages, info)


async def test_each_chunk_is_checked_against_what_the_run_spent_meanwhile() -> None:
    """A later chunk is checked against the run's usage as it is then, which may have moved since the summary started."""
    usage = RunUsage()
    summarizer = _SpendingSummarizer(usage)
    model = TestModel()
    ctx = RunContext[None](deps=None, model=model, usage=usage, usage_limits=UsageLimits(request_limit=10))
    request = CompactionRequest(
        reason='manual',
        messages=_turns(12),
        conversation_request=CompactionModelRequest(model=model, settings=None, parameters=ModelRequestParameters()),
    )

    with pytest.raises(UsageLimitExceeded, match='request_limit'):
        await _compaction(summarizer).compact_history(ctx, request)
    assert len(summarizer.prompts) == 1


class _RecordingSummarizer(_Summarizer):
    """A summarizer that records the shared usage's request count at each of its requests."""

    def __init__(self, usage: RunUsage) -> None:
        self.usage = usage
        self.seen: list[int] = []
        super().__init__()

    def _summarize(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.seen.append(self.usage.requests)
        return super()._summarize(messages, info)


async def test_chunks_are_not_counted_early_without_a_request_limit() -> None:
    """With no `request_limit`, finished chunks count in `usage.requests` only at settle."""
    usage = RunUsage()
    summarizer = _RecordingSummarizer(usage)
    model = TestModel()
    ctx = RunContext[None](deps=None, model=model, usage=usage)
    request = CompactionRequest(
        reason='manual',
        messages=_turns(12),
        conversation_request=CompactionModelRequest(model=model, settings=None, parameters=ModelRequestParameters()),
    )

    await _compaction(summarizer).compact_history(ctx, request)

    assert len(summarizer.seen) > 1
    assert summarizer.seen == [0] * len(summarizer.seen)
    assert usage.requests == len(summarizer.seen)


async def test_each_chunk_is_counted_once_as_it_completes_with_a_request_limit() -> None:
    """With a `request_limit`, each finished chunk is in `usage.requests` while the next runs, and settle doesn't count it again."""
    usage = RunUsage()
    summarizer = _RecordingSummarizer(usage)
    model = TestModel()
    ctx = RunContext[None](deps=None, model=model, usage=usage, usage_limits=UsageLimits(request_limit=100))
    request = CompactionRequest(
        reason='manual',
        messages=_turns(12),
        conversation_request=CompactionModelRequest(model=model, settings=None, parameters=ModelRequestParameters()),
    )

    await _compaction(summarizer).compact_history(ctx, request)

    assert len(summarizer.seen) > 1
    assert summarizer.seen == list(range(len(summarizer.seen)))
    assert usage.requests == len(summarizer.seen)


class _FailingSecondSummarizer(_RecordingSummarizer):
    """A recording summarizer whose second request fails."""

    def _summarize(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if self.seen:
            raise RuntimeError('summarizer down')
        return super()._summarize(messages, info)


async def test_a_failed_chunk_does_not_count_the_earlier_chunks_twice() -> None:
    """The chunk that completed before the failure is counted once, as it completed; the failure doesn't count it again."""
    usage = RunUsage()
    summarizer = _FailingSecondSummarizer(usage)
    model = TestModel()
    ctx = RunContext[None](deps=None, model=model, usage=usage, usage_limits=UsageLimits(request_limit=100))
    request = CompactionRequest(
        reason='manual',
        messages=_turns(12),
        conversation_request=CompactionModelRequest(model=model, settings=None, parameters=ModelRequestParameters()),
    )

    with pytest.raises(RuntimeError, match='summarizer down'):
        await _compaction(summarizer).compact_history(ctx, request)

    assert summarizer.seen == [0]
    assert usage.requests == 1
    # Nothing stays reserved on the failed chunk's exit: a run sharing `usage` still gets the request the limit leaves it.
    await Agent(TestModel()).run('hi', usage=usage, usage_limits=UsageLimits(request_limit=usage.requests + 1))
