"""`_FallbackWindowThreshold` -- the compaction threshold `Coder` and Pax add, with a fallback window."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic_ai._context_size import recorded_context_window
from pydantic_ai.capabilities import AbstractCapability, CompactionThreshold
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.compaction._context_window import DEFAULT_CONTEXT_WINDOW


@dataclass
class _FallbackWindowThreshold(AbstractCapability[Any]):
    """Requests compaction past `fraction` of the serving model's context window, or of `fallback_window` without one.

    The threshold `Coder` and Pax add. `CompactionThreshold` doesn't compact when the window isn't known, and its
    `context_window` replaces even a known one, so this decides per attempt: a model with a known window is measured
    by a plain `CompactionThreshold(fraction=...)`, and one without by a `CompactionThreshold` with `fallback_window`
    as its window. A window a durable model request recorded on the history counts as known, ahead of what the model
    reports now, so a replay decides as the recorded run did. Under `ModelFallback`, each candidate is
    measured against its own window.

    It has no default `id`, so a `CompactionThreshold` added next to it isn't combined with it: each requests
    compaction past its own threshold. `capability` and `fallback` scope its requests, as on `CompactionThreshold`:
    `Coder`'s are for its bundled `ClearToolResults` first, then fall back to the others.
    """

    fraction: float
    """The share of the window to compact past."""

    fallback_window: int = DEFAULT_CONTEXT_WINDOW
    """The window `fraction` is of when the serving model doesn't know its own."""

    capability: AbstractCapability[Any] | None = None
    """The capability to compact with past the threshold, or `None` for any: see `CompactionThreshold.capability`."""

    fallback: bool = False
    """Whether the other capabilities may compact when `capability` declines: see `CompactionThreshold.fallback`."""

    _known: CompactionThreshold = field(init=False, repr=False, compare=False)
    _fallback: CompactionThreshold = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._known = CompactionThreshold(fraction=self.fraction, capability=self.capability, fallback=self.fallback)
        self._fallback = CompactionThreshold(
            fraction=self.fraction,
            context_window=self.fallback_window,
            capability=self.capability,
            fallback=self.fallback,
        )

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None

    async def prepare_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        model = request_context.model
        # The recorded window first, as `CompactionThreshold` reads it: a replay decides as the recorded run did,
        # even when the model, under another release or pricing data, no longer reports one.
        known = (
            recorded_context_window(request_context.messages, model.model_name) is not None
            or model.context_window is not None
        )
        threshold = self._known if known else self._fallback
        return await threshold.prepare_model_request(ctx, request_context)
