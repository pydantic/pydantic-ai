"""The [`CompactionThreshold`][pydantic_ai.capabilities.CompactionThreshold] capability."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import Any

from pydantic_ai._context_size import recorded_context_window
from pydantic_ai._token_estimate import estimate_context_tokens
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import AgentDepsT, RunContext

from .abstract import AbstractCapability, DeferLoading

__all__ = ('CompactionThreshold',)

_DEFAULT_FRACTION = 0.85


class _DefaultId(str):
    """The default `id`, told apart from the same string passed explicitly."""

    __slots__ = ()


_DEFAULT_ID = _DefaultId('compaction_threshold')


@dataclass
class CompactionThreshold(AbstractCapability[Any]):
    """Requests compaction when the message history fills a share of the context window, or a number of tokens.

    Before each attempt at a model request, it estimates the tokens the request would fill and, when that's over
    the threshold, calls [`request_compaction`][pydantic_ai.tools.RunContext.request_compaction] with reason
    `'threshold'`, so the attempt is compacted by the capabilities'
    [`compact_history`][pydantic_ai.capabilities.AbstractCapability.compact_history] hooks, like
    [`NativeCompaction`][pydantic_ai.capabilities.NativeCompaction]'s. It only asks: add a capability that compacts.

    The estimate starts from the usage the latest response reported, and estimates the messages after it at about
    four characters per token, priced up for denser text. A fraction is of the
    [`context_window`][pydantic_ai.models.AbstractModel.context_window] of the model serving the attempt, so under
    [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] each candidate is measured against its own window.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import CompactionThreshold, NativeCompaction

    agent = Agent(
        'anthropic:claude-sonnet-5',
        capabilities=[CompactionThreshold(fraction=0.8), NativeCompaction()],
    )
    ```

    With `capability`, only that capability compacts at this threshold, and the others only with `fallback=True`, so a
    threshold that comes with its own way of compacting doesn't make another compaction capability compact sooner
    than its own threshold:

    ```python
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import CompactionThreshold, NativeCompaction

    native = NativeCompaction()
    agent = Agent(
        'anthropic:claude-sonnet-5',
        capabilities=[CompactionThreshold(fraction=0.6, capability=native), native],
    )
    ```
    """

    _: KW_ONLY

    fraction: float | None = None
    """The share of the serving model's context window, greater than 0 and at most 1, to compact past.

    With neither `fraction` nor `tokens`, it's `0.85`. When the window isn't known, because the model's
    [profile][pydantic_ai.profiles.ModelProfile.context_window] doesn't say and `context_window` isn't set, it
    doesn't compact, and warns once: a request that overflows the window is still compacted and retried.
    """

    tokens: int | None = None
    """The number of tokens to compact past, whatever the model's context window. Can't be set with `fraction`."""

    context_window: int | None = None
    """The context window `fraction` is of, in place of the serving model's.

    Set it when the model's profile doesn't know the window, or knows one that requests don't get, like a beta-gated
    one. Under durable execution, a model request records the window of the model that served it, and a replay
    measures with that; before the history has one, as on a run's first request, the model's current window is used,
    which another release or pricing data could change. Set this, or `tokens`, for a decision that holds on replay from
    the first request on.
    """

    capability: AbstractCapability[Any] | None = None
    """The capability to compact with past the threshold, the same object the agent is given, or `None` for any.

    See `capability` on [`RunContext.request_compaction`][pydantic_ai.tools.RunContext.request_compaction]. Not
    available in an [agent spec](../agent-spec.md), which can't refer to another capability.
    """

    fallback: bool = False
    """Whether the other capabilities may compact past the threshold when `capability` declines. Only valid with `capability`."""

    id: str | None = _DEFAULT_ID
    """One-off: an agent compacts past one threshold, so the id is fixed by default.

    Two of them resolve to the later one via [`combine`][pydantic_ai.capabilities.AbstractCapability.combine],
    which replaces the earlier one whole, as `fraction` and `tokens` can't both be set. One with a `capability` is
    that capability's own threshold, so it has no default id, and the agent keeps it next to another threshold; pass
    `id='compaction_threshold'` to have it replace the agent's other threshold instead.
    """

    _warned_unknown_window: bool = field(default=False, init=False, repr=False, compare=False)
    _warned_live_window: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.fraction is not None and self.tokens is not None:
            raise UserError('Set at most one of `fraction` or `tokens` on `CompactionThreshold`.')
        if self.fraction is not None and not 0 < self.fraction <= 1:
            raise UserError('`CompactionThreshold.fraction` must be greater than 0 and at most 1.')
        if self.tokens is not None and self.tokens < 1:
            raise UserError('`CompactionThreshold.tokens` must be positive.')
        if self.context_window is not None and self.context_window < 1:
            raise UserError('`CompactionThreshold.context_window` must be positive.')
        if self.context_window is not None and self.tokens is not None:
            raise UserError('`CompactionThreshold.context_window` only applies to `fraction`, not `tokens`.')
        if self.fallback and self.capability is None:
            raise UserError('`CompactionThreshold.fallback` only applies with a `capability`.')
        if self.capability is not None and isinstance(self.id, _DefaultId):
            self.id = None

    @classmethod
    def from_spec(
        cls,
        *,
        id: str | None = _DEFAULT_ID,
        description: str | None = None,
        defer_loading: DeferLoading = False,
        fraction: float | None = None,
        tokens: int | None = None,
        context_window: int | None = None,
    ) -> CompactionThreshold:
        """Create from spec arguments: everything but `capability` and `fallback`, as a spec can't refer to a capability."""
        return cls(
            id=id,
            description=description,
            defer_loading=defer_loading,
            fraction=fraction,
            tokens=tokens,
            context_window=context_window,
        )

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        # The later threshold replaces the earlier one whole: a `fraction` and `tokens` from different ones would
        # conflict.
        return capabilities[-1]

    async def prepare_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        limit = self._limit(ctx, request_context)
        if limit is not None and (
            estimate_context_tokens(
                request_context.messages, model_request_parameters=request_context.model_request_parameters
            )
            > limit
        ):
            ctx.request_compaction(reason='threshold', capability=self.capability, fallback=self.fallback)
        return request_context

    def _limit(self, ctx: RunContext[Any], request_context: ModelRequestContext) -> int | None:
        """The tokens to compact past for this attempt, or `None` when the window `fraction` is of isn't known."""
        if self.tokens is not None:
            return self.tokens
        window = self.context_window or self._window(ctx, request_context)
        if window is None:
            if not self._warned_unknown_window:
                self._warned_unknown_window = True
                warnings.warn(
                    f'`CompactionThreshold` measures a `fraction` of the context window, which model '
                    f'{request_context.model.model_name!r} has no known `context_window` for, so it does not '
                    'compact. Set `context_window` or `tokens` on `CompactionThreshold`, or `context_window` on the '
                    "model's profile.",
                    UserWarning,
                )
            return None
        fraction = self.fraction if self.fraction is not None else _DEFAULT_FRACTION
        return max(1, int(window * fraction))

    def _window(self, ctx: RunContext[Any], request_context: ModelRequestContext) -> int | None:
        """The serving model's context window: as a durable model request recorded it, or as the model reports it now.

        Under durable execution, a model request records the window of the model that served it on its response, so
        a replay reads the window the recorded run decided with. Before the history has one for this model, the window
        is the model's own, which a release or pricing data with another window could change on replay. A recorded
        window is used whenever the history has one, durable or not: the deprecated `TemporalAgent`, `DBOSAgent` and
        `PrefectAgent` run without a durability capability, so a run can't tell it's in a workflow being replayed.
        """
        model = request_context.model
        if (recorded := recorded_context_window(request_context.messages, model.model_name)) is not None:
            return recorded
        window = model.context_window
        if window is not None and ctx.in_durable_context and not self._warned_live_window:
            self._warned_live_window = True
            warnings.warn(
                f'`CompactionThreshold` measured a `fraction` of the `context_window` model {model.model_name!r} '
                'reports now, as no response in the history recorded one for it, so a replay with another release '
                'or pricing data can decide differently. Set `context_window` or `tokens` on `CompactionThreshold` '
                'for a decision that holds on replay.',
                UserWarning,
            )
        return window
