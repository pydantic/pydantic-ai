"""`TieredCompaction` -- escalation orchestrator over a sequence of strategies."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import KW_ONLY, dataclass, field, replace

from pydantic_ai.capabilities import AbstractCapability, CompactionRequest, CompactionResult
from pydantic_ai.capabilities.compaction import _take_back_record  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.compaction._context_window import DEFAULT_CONTEXT_WINDOW, target_window
from pydantic_ai_harness.compaction._handler import (
    kept_tail_start,
    reject_trigger_fields,
    spent_earlier,
    sum_usage,
    traced_compaction,
)
from pydantic_ai_harness.compaction._shared import (
    estimate_context_tokens,
    estimate_token_count,
    record_span_attributes,
    validate_token_trigger,
)
from pydantic_ai_harness.compaction._summary import MigratesLegacySummaries

_logger = logging.getLogger(__name__)
_escalating: ContextVar[bool] = ContextVar('pydantic_ai_harness.compaction.escalating', default=False)


@reject_trigger_fields('max_messages', 'max_tokens', 'max_fraction')
@dataclass
class TieredCompaction(MigratesLegacySummaries[AgentDepsT], AbstractCapability[AgentDepsT]):
    """Escalation orchestrator over a sequence of compaction strategies.

    When compaction is requested, it runs each tier's `compact_history` in order, re-measuring the
    token count after each, and stops as soon as the conversation fits `target_tokens`. Order tiers
    cheap-to-expensive (e.g. clear tool results, deduplicate reads, then summarize) so the expensive
    summarization tier is only reached when the cheap passes cannot reclaim enough. A compaction asked
    for by hand or by the model (reasons `'manual'` and `'model_requested'`) runs at least one tier,
    even when the history already fits.

    A tier that can't compact, or fails on any reason but `'manual'`, returns `None` and escalation
    moves on to the next tier. The compacted history is the last tier's; its usage is the tiers' summed,
    and its metadata lists the handlers that ran, under `'tiers'`. It decides how far to compact, not
    when: add `CompactionThreshold` to compact as the conversation grows.

    Example:
        ```python
        from pydantic_ai import Agent
        from pydantic_ai.capabilities import CompactionThreshold
        from pydantic_ai_harness.compaction import (
            ClearToolResults,
            SummarizingCompaction,
            TieredCompaction,
        )

        agent = Agent(
            'openai:gpt-4o',
            capabilities=[
                CompactionThreshold(fraction=0.8),
                TieredCompaction(
                    tiers=[
                        ClearToolResults(),
                        SummarizingCompaction(model='openai:gpt-4o-mini'),
                    ],
                    target_fraction=0.5,
                ),
            ],
        )
        ```
    """

    strategy_id = 'tiered'

    tiers: Sequence[AbstractCapability[AgentDepsT]]
    """Strategies to apply in order, cheap-to-expensive.  The last is typically a summarizer."""

    _: KW_ONLY
    target_tokens: int | None = None
    """Stop escalating once the estimated token count is at or below this value.

    Mutually exclusive with `target_fraction`; exactly one of the two must be set.
    """

    target_fraction: float | None = field(default=None, kw_only=True)
    """Target expressed as a fraction of the serving model's context window, resolved per request.

    Use this instead of `target_tokens` when the same agent runs on models with different windows. The window is
    the one the latest response from that model recorded under durable execution, so a replay escalates as far as
    the recorded run did. Mutually exclusive with `target_tokens`.
    """

    context_window: int | None = field(default=None, kw_only=True)
    """Window override in tokens. `None` resolves it from the request's model.

    Unlike `fallback_context_window`, this applies whether or not resolution succeeds. Reach
    for it when the registry is confidently wrong: a beta- or tier-gated window it records as
    the maximum, or a self-hosted endpoint whose model id describes someone else's
    deployment. Only consulted alongside `target_fraction`."""

    fallback_context_window: int = field(default=DEFAULT_CONTEXT_WINDOW, kw_only=True)
    """Window assumed when the model is not in the pricing registry.

    Only consulted alongside `target_fraction`. Supply the real number for a deployment the
    registry cannot resolve."""

    tokenizer: Callable[[str], int] | None = None
    """Optional tokenizer for accurate token counting.

    A callable that returns the token count for a given string.
    When `None`, uses the built-in text estimate, which counts dense text such as non-ASCII
    scripts, base64 and compact JSON higher than prose.
    """

    def __post_init__(self) -> None:
        if not self.tiers:
            raise ValueError('tiers must not be empty.')
        if any(not isinstance(tier, AbstractCapability) for tier in self.tiers):
            raise TypeError(
                '`TieredCompaction.tiers` must contain `AbstractCapability` instances. '
                'Construct `TieredCompaction` in Python and pass it via `capabilities=` to `Agent.from_spec`.'
            )
        if self.target_tokens is None and self.target_fraction is None:
            raise ValueError('One of target_tokens or target_fraction must be set.')
        validate_token_trigger(
            self.target_tokens,
            self.target_fraction,
            self.fallback_context_window,
            self.context_window,
            tokens_name='target_tokens',
            fraction_name='target_fraction',
        )

    def _target(self, request: CompactionRequest) -> int:
        """Absolute token target, resolved against the serving model's window when expressed as a fraction."""
        if self.target_tokens is not None:
            return self.target_tokens
        assert self.target_fraction is not None
        window = target_window(
            request.messages,
            request.conversation_request.model,
            context_window=self.context_window,
            fallback_context_window=self.fallback_context_window,
        )
        return max(1, int(window * self.target_fraction))

    async def compact_history(self, ctx: RunContext[AgentDepsT], request: CompactionRequest) -> CompactionResult | None:
        """Apply tiers in order until the history fits the target or tiers run out. A `focus` reaches every tier."""
        return await traced_compaction(
            ctx,
            strategy=self.strategy_id,
            request=request,
            compact=lambda: self._escalate(ctx, request),
            tokenizer=self.tokenizer,
        )

    async def _escalate(self, ctx: RunContext[AgentDepsT], request: CompactionRequest) -> CompactionResult | None:
        target = self._target(request)
        # The usage anchor describes the request as it was sent, so a tier's rewrite of older
        # messages is invisible to re-anchoring. Subtract the estimated tokens of the text a
        # tier removed from the anchored baseline instead: the reclaim is measured only on
        # message text, so the baseline's fixed overhead (tool definitions, instructions) is
        # never treated as compacted away. On content the estimator undercounts, this
        # understates the reclaim and escalates a tier early -- the cheap direction.
        baseline = estimate_context_tokens(
            request.messages, self.tokenizer, model_request_parameters=request.conversation_request.parameters
        )
        heuristic_baseline = estimate_token_count(request.messages, self.tokenizer)
        estimate = baseline
        # Asked for by hand or by the model: compact even when the history already fits.
        forced = request.reason in ('manual', 'model_requested')
        results: list[CompactionResult] = []
        current = request
        nested = _escalating.get()
        token = _escalating.set(True)
        try:
            for tier in self.tiers:
                if estimate <= target and not (forced and not results):
                    break
                result = await _run_tier(ctx, tier, current, [result.usage for result in results])
                if result is None:
                    continue
                results.append(result)
                current = replace(current, messages=result.messages)
                after = estimate_token_count(result.messages, self.tokenizer)
                reclaimed = heuristic_baseline - after
                # The two counts are on different bases, and the anchor's can be the smaller one: content a
                # provider's tokenizer merges costs it far fewer tokens than the heuristic charges it. Crediting
                # that text's removal against the smaller baseline subtracts more than the anchor ever counted;
                # flooring the result at 0 would then report the history the tier just rewrote as fitting while
                # it still holds `after` tokens. Keep the surviving text's own count as the floor instead.
                estimate = max(baseline - reclaimed, after)
        finally:
            _escalating.reset(token)
        if estimate > target and not nested:
            # Every tier ran and the history is still over target: what the tiers keep (a `keep_tokens`
            # floor, the first user message, the current turn) costs more than the target allows.
            record_span_attributes(
                {
                    'compaction.target_unreached': True,
                    'compaction.target_tokens': target,
                    'compaction.estimate': estimate,
                }
            )
            _logger.warning(
                '`TieredCompaction` ran every tier and left the history at an estimated %d tokens, above its '
                'target of %d. The messages its tiers keep cost more than the target.',
                estimate,
                target,
            )
        if not results:
            return None
        last = results[-1]
        return CompactionResult(
            messages=last.messages,
            part=last.part,
            handler=self.strategy_id,
            kept_from=kept_tail_start(last.messages, request.messages, last.part),
            usage=sum_usage([result.usage for result in results]),
            metadata={'tiers': [result.handler for result in results]},
        )


async def _run_tier(
    ctx: RunContext[AgentDepsT],
    tier: AbstractCapability[AgentDepsT],
    request: CompactionRequest,
    spent: Sequence[RequestUsage],
) -> CompactionResult | None:
    """Run *tier*, checked against the run's limits with what the earlier tiers *spent*.

    When it raises, no result carries what the earlier tiers spent, so the run's usage counts it.
    """
    with spent_earlier(spent):
        try:
            result = await tier.compact_history(ctx, request)
        except Exception:
            ctx.usage.incr(sum_usage(spent))
            _discard_records(request, spent)
            raise
    _take_back_record(request, result)
    return result


def _discard_records(request: CompactionRequest, spent: Sequence[RequestUsage]) -> None:
    """Note as unused each record among *spent*, the usage of the earlier tiers' results, which are now dropped.

    A record is one only while a tier's result carries its own usage, unchanged: usage summed with another call's
    could hold a cost for only part of it.
    """
    notes: list[tuple[RequestUsage, RequestUsage]] = getattr(request, '_record_notes', [])
    for usage in spent:
        # One note for each result: a cached response can answer two record requests, only one of them discarded.
        for index, (noted, returned) in enumerate(notes):
            if usage is noted and usage == returned:
                request._billed_unused.append((noted, returned))  # pyright: ignore[reportPrivateUsage]
                del notes[index]
                break
