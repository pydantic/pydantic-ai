"""Automatic summary attempts are discarded when they fail (#12307) or do not shrink history (#11436)."""

from __future__ import annotations

from typing import Any

import pytest
from dirty_equals import IsInt
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import CompactionRequest, CompactionResult, CompactionThreshold
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior, UsageLimitExceeded, UserError
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.compaction import (
    CompactOnRequest,
    FallbackCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
    compact_now,
    estimate_token_count,
)
from tests.harness.compaction._compact import compacted

try:
    from logfire.testing import CaptureLogfire
except ImportError:  # pragma: no cover
    pytest.skip('logfire not installed', allow_module_level=True)

VERBOSE_SUMMARY = '\n\n'.join(
    f'## {heading}\n' + 'The user is planning the search relevance upgrade with Elena and wants a next step. ' * 2
    for heading in ('Intent', 'Key decisions', 'Current state', 'Next steps')
)
"""A summary longer than the short turns it replaces, as a small model can write for the default prompt."""


def _history() -> list[ModelMessage]:
    history: list[ModelMessage] = []
    for turn in range(6):
        history.append(ModelRequest(parts=[UserPromptPart(f'Turn {turn}: short user message.')]))
        history.append(ModelResponse(parts=[TextPart(f'Short reply {turn}.')]))
    return history


def _summarizer(summary: str, calls: list[str]) -> FunctionModel:
    def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(summary)
        return ModelResponse(parts=[TextPart(summary)])

    return FunctionModel(summarize)


def _agent(
    compaction: SummarizingCompaction[None] | FallbackCompaction[None], sent: list[list[ModelMessage]]
) -> Agent[None, str]:
    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(messages)
        return ModelResponse(parts=[TextPart('ok')])

    agent = Agent(FunctionModel(answer), deps_type=type(None), capabilities=[CompactionThreshold(tokens=1), compaction])
    agent.instrument = InstrumentationSettings()
    return agent


def _compact_spans(capfire: CaptureLogfire) -> list[dict[str, Any]]:
    return [span for span in capfire.exporter.exported_spans_as_dict() if span['name'] == 'compact_messages']


def _compaction_attributes(span: dict[str, Any]) -> dict[str, Any]:
    """The attributes compaction sets on its span, without the ones core's instrumentation adds."""
    return {
        key: value
        for key, value in span['attributes'].items()
        if key.startswith('pydantic_ai.compaction.') or key == 'gen_ai.conversation.compacted'
    }


def _compaction_contents(messages: list[ModelMessage]) -> list[str | None]:
    """What each compaction part in the history says: a summary, or a note of what was left out."""
    return [part.content for message in messages for part in message.parts if isinstance(part, CompactionPart)]


def _imitate_tool_call(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """A toolless summarizer imitating a tool call it read in the transcript."""
    return ModelResponse(parts=[ToolCallPart('lookup', {'query': 'x'})])


def _empty_summary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart(' \n')])


def _unavailable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ModelAPIError('summarizer', 'unavailable')


FAILING_SUMMARIZERS = {
    'tool_call': (FunctionModel(_imitate_tool_call), 'UnexpectedModelBehavior'),
    'empty_summary': (FunctionModel(_empty_summary), 'UnexpectedModelBehavior'),
    'api_error': (FunctionModel(_unavailable), 'ModelAPIError'),
    'fallback_model': (
        FallbackModel(FunctionModel(_unavailable), FunctionModel(_unavailable)),
        'FallbackExceptionGroup',
    ),
}


class TestSummarizingCompaction:
    @pytest.mark.parametrize('keep_tokens', [None, 5], ids=['keep_messages', 'keep_tokens'])
    async def test_a_summary_that_would_grow_the_history_is_not_committed(
        self, keep_tokens: int | None, capfire: CaptureLogfire
    ) -> None:
        calls: list[str] = []
        sent: list[list[ModelMessage]] = []
        compaction = SummarizingCompaction[None](
            model=_summarizer(VERBOSE_SUMMARY, calls),
            keep_messages=2,
            keep_tokens=keep_tokens,
            receipts=True,
        )
        history = _history()

        result = await _agent(compaction, sent).run('Next?', message_history=history)

        assert calls == [VERBOSE_SUMMARY]
        # The request goes out with the history as it was, and the run's history keeps it.
        assert sent[0][:-1] == history
        assert VERBOSE_SUMMARY not in _compaction_contents(result.all_messages())
        [span] = _compact_spans(capfire)
        attributes = _compaction_attributes(span)
        assert attributes == snapshot(
            {
                'pydantic_ai.compaction.strategy': 'summarizing',
                'pydantic_ai.compaction.skipped': 'not_smaller',
                'pydantic_ai.compaction.messages_before': 13,
                'pydantic_ai.compaction.messages_after': IsInt(),
                'pydantic_ai.compaction.tokens_before': 62,
                'pydantic_ai.compaction.tokens_after': IsInt(),
            }
        )
        assert attributes['pydantic_ai.compaction.tokens_after'] > attributes['pydantic_ai.compaction.tokens_before']

    @pytest.mark.parametrize('failure', FAILING_SUMMARIZERS)
    async def test_a_failed_summary_leaves_the_history_unchanged(self, failure: str, capfire: CaptureLogfire) -> None:
        model, error_type = FAILING_SUMMARIZERS[failure]
        sent: list[list[ModelMessage]] = []
        compaction = SummarizingCompaction[None](
            model=model,
            keep_messages=2,
            receipts=True,
        )
        history = _history()

        result = await _agent(compaction, sent).run('Next?', message_history=history)

        assert result.output == 'ok'
        assert sent[0][:-1] == history
        assert _compaction_contents(result.all_messages()) == []
        [span] = _compact_spans(capfire)
        assert span['attributes']['error.type'] == f'pydantic_ai.exceptions.{error_type}'
        assert _compaction_attributes(span) == {
            'pydantic_ai.compaction.strategy': 'summarizing',
            'pydantic_ai.compaction.skipped': 'summary_failed',
            'pydantic_ai.compaction.messages_before': 13,
            'pydantic_ai.compaction.tokens_before': 62,
        }

    async def test_a_usage_limit_hit_by_the_summary_still_stops_the_run(self) -> None:
        sent: list[list[ModelMessage]] = []
        compaction = SummarizingCompaction[None](model=FunctionModel(_empty_summary), keep_messages=2, retries=2)

        # The limit leaves a turn after the request, so the summary is written; one request is reserved for the
        # parent, so the summary's retries exceed the parent's own budget.
        with pytest.raises(UsageLimitExceeded):
            await _agent(compaction, sent).run(
                'Next?', message_history=_history(), usage_limits=UsageLimits(request_limit=3)
            )
        assert sent == []

    async def test_a_programming_error_still_stops_the_run(self) -> None:
        def broken(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise UserError('misconfigured summarizer')

        sent: list[list[ModelMessage]] = []
        compaction = SummarizingCompaction[None](model=FunctionModel(broken), keep_messages=2)

        with pytest.raises(UserError, match='misconfigured summarizer'):
            await _agent(compaction, sent).run('Next?', message_history=_history())
        assert sent == []

    @pytest.mark.parametrize('entrypoint', ['compact', 'compact_now'])
    async def test_an_explicit_compaction_still_raises(self, entrypoint: str) -> None:
        compaction = SummarizingCompaction[None](
            model=FunctionModel(_imitate_tool_call),
            keep_messages=2,
        )

        with pytest.raises(UnexpectedModelBehavior, match="Tool 'lookup' exceeded max retries count of 1"):
            if entrypoint == 'compact_now':
                await compact_now(compaction, _history(), model=FunctionModel(_imitate_tool_call))
            else:
                await compacted(compaction, _history())

    async def test_a_failed_summary_the_model_asked_for_does_not_fail_the_run(self, capfire: CaptureLogfire) -> None:
        """Only a `'manual'` compaction raises a failed summary: one the model asked for is skipped, as a threshold's is."""
        calls = 0

        def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                return ModelResponse(parts=[ToolCallPart('compact_context', {'focus': 'the plan'})])
            return ModelResponse(parts=[TextPart('done')])

        compaction = SummarizingCompaction[None](model=FunctionModel(_imitate_tool_call), keep_messages=2)
        agent = Agent(FunctionModel(answer), deps_type=type(None), capabilities=[compaction, CompactOnRequest()])
        agent.instrument = InstrumentationSettings()

        result = await agent.run('Next?', message_history=_history())

        assert result.output == 'done'
        assert result.compactions == []
        [span] = _compact_spans(capfire)
        assert span['attributes']['pydantic_ai.compaction.skipped'] == 'summary_failed'
        assert span['attributes']['error.type'] == 'pydantic_ai.exceptions.UnexpectedModelBehavior'
        with pytest.raises(UnexpectedModelBehavior, match="Tool 'lookup' exceeded max retries count of 1"):
            await compacted(compaction, _history(), reason='manual')

    async def test_a_failed_attempt_discards_its_receipts(self, capfire: CaptureLogfire) -> None:
        class FailsAfterWritingReceipt(SummarizingCompaction[None]):
            async def _summarized(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
                await super()._summarized(ctx, request)
                raise UnexpectedModelBehavior('failed after writing the receipt')

        def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('Summary.')])

        compaction = FailsAfterWritingReceipt(model=FunctionModel(summarize), keep_messages=2, receipts=True)
        sent: list[list[ModelMessage]] = []
        history = _history()

        await _agent(compaction, sent).run('Next?', message_history=history)

        assert sent[0][:-1] == history
        [span] = _compact_spans(capfire)
        assert span['attributes']['pydantic_ai.compaction.skipped'] == 'summary_failed'
        assert not span.get('events') or all(event['name'] != 'compaction.receipt' for event in span['events'])


class TestFallbackCompaction:
    async def test_a_summary_that_would_grow_the_history_falls_through_to_the_next_strategy(
        self, capfire: CaptureLogfire
    ) -> None:
        calls: list[str] = []
        sent: list[list[ModelMessage]] = []
        compaction = FallbackCompaction[None](
            fallback_chain=[
                SummarizingCompaction(
                    model=_summarizer(VERBOSE_SUMMARY, calls),
                    keep_messages=2,
                    receipts=True,
                ),
                SlidingWindowCompaction(keep_messages=2, receipts=True),
            ],
        )
        history = _history()

        await _agent(compaction, sent).run('Next?', message_history=history)

        assert calls == [VERBOSE_SUMMARY]
        assert VERBOSE_SUMMARY not in _compaction_contents(sent[0])
        assert estimate_token_count(sent[0]) < estimate_token_count(history)
        skipped, compacted = _compact_spans(capfire)
        assert _compaction_attributes(skipped) == snapshot(
            {
                'pydantic_ai.compaction.strategy': 'summarizing',
                'pydantic_ai.compaction.skipped': 'not_smaller',
                'pydantic_ai.compaction.messages_before': 13,
                'pydantic_ai.compaction.messages_after': 4,
                'pydantic_ai.compaction.tokens_before': 62,
                'pydantic_ai.compaction.tokens_after': 232,
            }
        )
        assert _compaction_attributes(compacted) == snapshot(
            {
                'gen_ai.conversation.compacted': True,
                'pydantic_ai.compaction.strategy': 'fallback',
                'pydantic_ai.compaction.handler': 'sliding_window',
                'pydantic_ai.compaction.reason': 'threshold',
                'pydantic_ai.compaction.messages_before': 13,
                'pydantic_ai.compaction.messages_after': 4,
                'pydantic_ai.compaction.tokens_before': 62,
                'pydantic_ai.compaction.tokens_after': 54,
            }
        )
        # Only the strategy whose result was kept leaves a receipt.
        assert [event['attributes']['pydantic_ai.compaction.receipt.strategy'] for event in compacted['events']] == [
            'sliding_window'
        ]

    async def test_a_summary_that_shrinks_the_history_is_kept(self, capfire: CaptureLogfire) -> None:
        calls: list[str] = []
        sent: list[list[ModelMessage]] = []
        compaction = FallbackCompaction[None](
            fallback_chain=[
                SummarizingCompaction(model=_summarizer('Short.', calls), keep_messages=2),
                SlidingWindowCompaction(keep_messages=2),
            ],
        )

        await _agent(compaction, sent).run('Next?', message_history=_history())

        assert calls == ['Short.']
        assert 'Short.' in _compaction_contents(sent[0])
        [span] = _compact_spans(capfire)
        assert _compaction_attributes(span) == snapshot(
            {
                'gen_ai.conversation.compacted': True,
                'pydantic_ai.compaction.strategy': 'fallback',
                'pydantic_ai.compaction.handler': 'summarizing',
                'pydantic_ai.compaction.reason': 'threshold',
                'pydantic_ai.compaction.messages_before': 13,
                'pydantic_ai.compaction.messages_after': IsInt(),
                'pydantic_ai.compaction.tokens_before': 62,
                'pydantic_ai.compaction.tokens_after': IsInt(),
            }
        )

    async def test_the_history_is_unchanged_when_no_strategy_shrinks_it(self, capfire: CaptureLogfire) -> None:
        calls: list[str] = []
        sent: list[list[ModelMessage]] = []
        compaction = FallbackCompaction[None](
            fallback_chain=[SummarizingCompaction(model=_summarizer(VERBOSE_SUMMARY, calls), keep_messages=2)],
        )
        history = _history()

        result = await _agent(compaction, sent).run('Next?', message_history=history)

        assert calls == [VERBOSE_SUMMARY]
        assert sent[0][:-1] == history
        assert result.all_messages()[:-2] == history
        [span] = _compact_spans(capfire)
        assert _compaction_attributes(span) == snapshot(
            {
                'pydantic_ai.compaction.strategy': 'summarizing',
                'pydantic_ai.compaction.skipped': 'not_smaller',
                'pydantic_ai.compaction.messages_before': 13,
                'pydantic_ai.compaction.messages_after': 3,
                'pydantic_ai.compaction.tokens_before': 62,
                'pydantic_ai.compaction.tokens_after': 188,
            }
        )

    @pytest.mark.parametrize('rejected_first', [True, False], ids=['rejected_then_raises', 'raises_then_rejected'])
    async def test_a_rejected_summary_next_to_a_failing_strategy_leaves_the_history_unchanged(
        self, rejected_first: bool
    ) -> None:
        def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelAPIError('summarizer', 'unavailable')

        calls: list[str] = []
        sent: list[list[ModelMessage]] = []
        rejected = SummarizingCompaction[None](
            model=_summarizer(VERBOSE_SUMMARY, calls),
            keep_messages=2,
        )
        failing = SummarizingCompaction[None](model=FunctionModel(fail), keep_messages=2)
        chain = [rejected, failing] if rejected_first else [failing, rejected]
        history = _history()

        await _agent(FallbackCompaction[None](fallback_chain=chain), sent).run('Next?', message_history=history)

        assert calls == [VERBOSE_SUMMARY]
        assert sent[0][:-1] == history

    async def test_a_failed_summary_falls_through_to_the_next_strategy_by_default(self) -> None:
        sent: list[list[ModelMessage]] = []
        compaction = FallbackCompaction[None](
            fallback_chain=[
                SummarizingCompaction(model=FunctionModel(_imitate_tool_call), keep_messages=2),
                SlidingWindowCompaction(keep_messages=2, receipts=False),
            ],
        )

        await _agent(compaction, sent).run('Next?', message_history=_history())

        [note] = _compaction_contents(sent[0])
        assert note is not None and note.endswith('were left out.'), 'the sliding window note, not a summary'
        assert len(sent[0]) == snapshot(3)
