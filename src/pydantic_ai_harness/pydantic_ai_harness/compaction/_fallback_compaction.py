"""`FallbackCompaction` -- try compaction strategies until one succeeds."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from pydantic_ai.capabilities import AbstractCapability, CompactionRequest, CompactionResult
from pydantic_ai.exceptions import FallbackExceptionGroup, ModelAPIError, UnexpectedModelBehavior
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness.compaction._context_window import DEFAULT_CONTEXT_WINDOW
from pydantic_ai_harness.compaction._handler import TRIGGER_FIELDS, reject_trigger_fields, traced_compaction
from pydantic_ai_harness.compaction._nested import ComposingCompaction

_BACKGROUND_REMOVED = (
    '`FallbackCompaction` no longer takes `background_start`: background compaction was removed. Compact between '
    'runs with `agent.compact_history()` instead, or drop the argument to compact when the trigger fires.'
)


@reject_trigger_fields(
    *TRIGGER_FIELDS,
    removed={'background_start': _BACKGROUND_REMOVED},
    unset={**dict.fromkeys(('background_start', *TRIGGER_FIELDS)), 'fallback_context_window': DEFAULT_CONTEXT_WINDOW},
)
@dataclass
class FallbackCompaction(ComposingCompaction[AgentDepsT]):
    """Try compaction strategies in order: the first one that compacts wins, and one that raises falls back.

    When compaction is requested, each strategy's `compact_history` is asked in turn. One that returns
    `None` leaves the request to the next. `fallback_on` defaults to model API errors, including an
    exhausted `FallbackModel`, and `UnexpectedModelBehavior`, such as a summary that failed its retries,
    which a strategy raises on a `'manual'` compaction; programming errors and usage limits pass through.
    The last matching exception is re-raised if every strategy fails. Entries must derive from
    `Exception`, so cancellation and other `BaseException` subclasses are never caught. It decides how
    to compact, not when: add `CompactionThreshold` to compact as the conversation grows.

    Under durable execution, a nested `SummarizingCompaction` computes its cutoff and bounded prompt
    chunks in workflow code and records each summary call as this capability's `summarize_strategy`
    operation; any other strategy with durable operations (`RelevanceCompaction`, `ResetCompaction`)
    runs as `compact_strategy`. Both require an explicit `id`. Every other strategy runs in workflow
    code.
    """

    strategy_id = 'fallback'

    fallback_chain: Sequence[AbstractCapability[AgentDepsT]]
    fallback_on: tuple[type[Exception], ...] = (ModelAPIError, FallbackExceptionGroup, UnexpectedModelBehavior)

    tokenizer: Callable[[str], int] | None = field(default=None, kw_only=True)
    """Optional token counter; defaults to the built-in text estimate."""

    def __post_init__(self) -> None:
        if not self.fallback_chain:
            raise ValueError('fallback_chain must not be empty.')
        if not self.fallback_on:
            raise ValueError('fallback_on must not be empty.')
        if not all(_is_exception_type(exception) for exception in self.fallback_on):
            raise ValueError('fallback_on must contain only Exception subclasses.')

    def _nested_strategies(self) -> Sequence[AbstractCapability[AgentDepsT]]:
        return self.fallback_chain

    def _handled_errors(self) -> tuple[type[Exception], ...]:
        return self.fallback_on

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        await self._check_durable_id(ctx)

    async def compact_history(self, ctx: RunContext[AgentDepsT], request: CompactionRequest) -> CompactionResult | None:
        """The first strategy's compaction that doesn't decline or raise `fallback_on`; a `focus` reaches each one."""
        return await traced_compaction(
            ctx,
            strategy=self.strategy_id,
            request=request,
            compact=lambda: self._compact(ctx, request),
            tokenizer=self.tokenizer,
        )

    async def _compact(self, ctx: RunContext[AgentDepsT], request: CompactionRequest) -> CompactionResult | None:
        last_error: Exception | None = None
        for index in range(len(self.fallback_chain)):
            try:
                result = await self._compact_nested(index, ctx, request)
            except self.fallback_on as error:
                last_error = error
                continue
            if result is not None:
                return result
        if last_error is not None:
            raise last_error
        return None


def _is_exception_type(value: object) -> bool:
    return isinstance(value, type) and issubclass(value, Exception)
