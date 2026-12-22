"""`ReportContextUsage` -- report how full the context is, for a host application."""

from __future__ import annotations

import warnings
from collections.abc import Awaitable, Callable
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING, ClassVar

from pydantic_ai.capabilities import AbstractCapability, CapabilityState, on_event
from pydantic_ai.messages import AgentStreamEvent, CompactionEndEvent, ModelMessage
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._warn import HarnessDeprecationWarning, positional_args_deprecated
from pydantic_ai_harness.compaction._context_window import DEFAULT_CONTEXT_WINDOW, resolve_context_window
from pydantic_ai_harness.compaction._events import ContextUsageMeasuredEvent
from pydantic_ai_harness.compaction._shared import (
    estimate_context_tokens,
)

if TYPE_CHECKING:
    from pydantic_ai.models import AbstractModel, ModelRequestContext, ModelRequestParameters


@dataclass(frozen=True)
class ContextUsage:
    """A single reading of how full the context is."""

    used_tokens: int
    """Estimated tokens in the message history about to be sent.

    Counted by `estimate_context_tokens`: the provider-reported usage of the most recent model
    response (tool schemas included) plus an estimate of messages and newly revealed tool schemas
    added since. With no reported usage, message text falls back to the character heuristic;
    schemas named by availability deltas are still estimated from the pending request
    parameters, but other tool schemas remain outside that heuristic.
    """

    window_tokens: int
    """Context window the reading is measured against."""

    resolved: bool
    """Whether `window_tokens` is the model's real window or the fallback.

    A gauge can render an unresolved window differently -- the percentage is a guess when
    the model is not in the pricing registry.
    """

    @property
    def fraction(self) -> float:
        """`used_tokens` as a fraction of the window."""
        return self.used_tokens / self.window_tokens


@dataclass
class _LastMeasured:
    """What a run's last reading measured, for the reading after the history is compacted."""

    parameters: ModelRequestParameters | None = None
    """The parameters of the request last measured: its tool definitions count."""


@positional_args_deprecated('on_usage', 'context_window', 'fallback_context_window', 'tokenizer')
@dataclass
class ReportContextUsage(AbstractCapability[AgentDepsT]):
    """Report context usage to the application before each model request.

    A compaction strategy knows when to act but says nothing about how close the run is to
    the limit, so an application that wants to show "context: 73%" has to re-count the
    history itself and guess the denominator. This capability does neither: it reuses the
    same estimator the strategies use and the model's real context window.

    It only observes -- it never edits the history.

    It measures in `before_model_request`, which runs before the history is compacted for the
    request, so a reading taken when compaction runs is the size that triggered it; the next
    response's reported usage measures the compacted history. Set `measure_after_compaction`
    to also measure the compacted history as soon as it's compacted.

    Example:
        ```python
        from pydantic_ai import Agent
        from pydantic_ai.capabilities import CompactionThreshold
        from pydantic_ai_harness.compaction import ReportContextUsage, SummarizingCompaction

        agent = Agent(
            'anthropic:claude-sonnet-4-6',
            capabilities=[
                CompactionThreshold(fraction=0.9),
                SummarizingCompaction(keep_messages=20),
                ReportContextUsage(),
            ],
        )
        ```
    """

    _: KW_ONLY
    on_usage: Callable[[ContextUsage], None | Awaitable[None]] | None = None
    """Deprecated callback with a fresh reading before every model request.

    Subscribe to `ContextUsageMeasuredEvent` instead. A coroutine function is awaited and an exception
    raised here propagates and fails the run.
    """

    context_window: int | None = None
    """Window override in tokens. `None` resolves it from the request's model."""

    fallback_context_window: int = DEFAULT_CONTEXT_WINDOW
    """Window assumed when the request's model is not in the pricing registry."""

    tokenizer: Callable[[str], int] | None = None
    """Optional tokenizer, matching the one your compaction strategy uses."""

    measure_after_compaction: bool = False
    """Also measure the history once a compaction ends, so a gauge shows the compacted size right away.

    The reading is taken by listening for `CompactionEndEvent`, and a run with an event listener
    streams every model request, so leave this off for a model that can't stream. With it off, the
    reading taken when a compaction runs is the size that triggered it, until the next request.
    """

    # Only `before_model_request` and the `CompactionEndEvent` listener read and change it, in the run's own
    # code, which a durable engine replays, so the default `tool_access='refuse'` keeps it out of every durable
    # unit's payload.
    _last_measured: ClassVar[CapabilityState[_LastMeasured]] = CapabilityState(_LastMeasured)

    def __post_init__(self) -> None:
        if self.on_usage is not None:
            warnings.warn(
                '`ReportContextUsage.on_usage` is deprecated; subscribe to `ContextUsageMeasuredEvent` with '
                '`@agent.on_event` instead, or with `@on_event` on a capability of your own.',
                HarnessDeprecationWarning,
                stacklevel=2,
            )
        if self.context_window is not None and self.context_window < 1:
            raise ValueError('context_window must be positive.')
        if self.fallback_context_window < 1:
            raise ValueError('fallback_context_window must be positive.')

    def _measure(self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext) -> ContextUsage:
        """Build a reading for the request as it stands."""
        return self._reading(
            list(request_context.messages), request_context.model, request_context.model_request_parameters
        )

    def _reading(
        self,
        messages: list[ModelMessage],
        model: AbstractModel,
        parameters: ModelRequestParameters | None,
    ) -> ContextUsage:
        used = estimate_context_tokens(messages, self.tokenizer, model_request_parameters=parameters)
        if self.context_window is not None:
            return ContextUsage(used_tokens=used, window_tokens=self.context_window, resolved=True)
        # Resolved from the request's model rather than the run's: a capability may replace
        # `ModelRequestContext.model`, and the gauge should track where the request goes.
        window = resolve_context_window(model)
        return ContextUsage(
            used_tokens=used,
            window_tokens=window if window is not None else self.fallback_context_window,
            resolved=window is not None,
        )

    async def _report(self, ctx: RunContext[AgentDepsT], reading: ContextUsage) -> None:
        await ctx.emit(
            ContextUsageMeasuredEvent(
                used_tokens=reading.used_tokens,
                window_tokens=reading.window_tokens,
                resolved=reading.resolved,
                fraction=reading.fraction,
            )
        )
        if self.on_usage is not None:
            outcome = self.on_usage(reading)
            if isinstance(outcome, Awaitable):
                await outcome

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Measure the pending history, emit it, and invoke the compatibility callback."""
        if self.measure_after_compaction:
            self._last_measured(ctx).parameters = request_context.model_request_parameters
        await self._report(ctx, self._measure(ctx, request_context))
        return request_context

    # The listener is registered only with `measure_after_compaction` on: a run with any event
    # listener streams every model request, which a model that can't stream doesn't support.
    @property
    def has_on_event(self) -> bool:
        return self.measure_after_compaction

    def listens_to(self, event: AgentStreamEvent) -> bool:
        return self.measure_after_compaction and super().listens_to(event)

    @on_event(CompactionEndEvent)
    async def _after_compaction(self, ctx: RunContext[AgentDepsT], event: CompactionEndEvent) -> None:
        """Measure the compacted history, which replaces the reading taken before it was compacted."""
        parameters = self._last_measured(ctx).parameters
        await self._report(ctx, self._reading(list(ctx.messages), ctx.model, parameters))
