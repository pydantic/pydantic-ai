"""Process-wide in-memory tracking of models whose provider quota is exhausted until reset."""

from __future__ import annotations

import time
from collections.abc import Callable

from pydantic_ai.exceptions import ModelQuotaExceededError
from pydantic_ai_harness.sub_agents._errors import extract_retry_after, format_reset_duration

_DEFAULT_QUOTA_COOLDOWN_SECONDS = 900.0
"""Fallback cooldown (15 minutes) when a `ModelQuotaExceededError` omits a reset time."""


class ModelCooldowns:
    """Track models that hit a provider quota limit until their reported reset time."""

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._resets_at: dict[str, float] = {}

    def record_error(self, model_id: str | None, exc: BaseException) -> float | None:
        """Record `model_id` as quota-exhausted when `exc` is a `ModelQuotaExceededError`; returns `resets_at`."""
        if not model_id or not isinstance(exc, ModelQuotaExceededError):
            return None
        now = self._clock()
        wait = extract_retry_after(exc, now=now)
        seconds = _DEFAULT_QUOTA_COOLDOWN_SECONDS if wait is None or wait <= 0 else wait
        resets_at = now + seconds
        previous = self._resets_at.get(model_id, 0.0)
        self._resets_at[model_id] = max(previous, resets_at)
        return self._resets_at[model_id]

    def clear(self, model_id: str | None) -> None:
        """Clear any recorded quota cooldown for `model_id` (e.g. after a successful response)."""
        if model_id:
            self._resets_at.pop(model_id, None)

    def remaining(self, model_id: str) -> float | None:
        """Seconds remaining in `model_id`'s quota cooldown, pruning expired entries."""
        resets_at = self._resets_at.get(model_id)
        if resets_at is None:
            return None
        left = resets_at - self._clock()
        if left <= 0:
            self._resets_at.pop(model_id, None)
            return None
        return left

    def status_label(self, model_id: str) -> str | None:
        """Human-readable cooldown suffix for UI and prompts, or `None` when not exhausted."""
        left = self.remaining(model_id)
        if left is None:
            return None
        return f'quota exhausted, resets in {format_reset_duration(left)}'

    def active(self) -> dict[str, float]:
        """All models currently in quota cooldown, mapped to remaining seconds."""
        now = self._clock()
        expired = [name for name, resets_at in self._resets_at.items() if resets_at <= now]
        for name in expired:
            self._resets_at.pop(name, None)
        return {name: resets_at - now for name, resets_at in self._resets_at.items()}
