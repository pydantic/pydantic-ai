"""Process-wide tracking of models whose provider quota is exhausted until reset, optionally persisted."""

from __future__ import annotations

import logging
import sqlite3
import time
import weakref
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic_ai.exceptions import ModelQuotaExceededError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.sub_agents._errors import extract_retry_after, format_reset_duration, format_reset_time

if TYPE_CHECKING:
    from pydantic_ai_pax.config.settings_store import SettingsStore

_DEFAULT_QUOTA_COOLDOWN_SECONDS = 900.0
"""Fallback cooldown (15 minutes) when a `ModelQuotaExceededError` omits a reset time."""


_BY_DATABASE: weakref.WeakValueDictionary[Path, ModelCooldowns] = weakref.WeakValueDictionary()
"""The cooldowns bound to each settings database, which the built-in `coder` plugin reads by its host's database."""


def cooldowns_for(database: Path) -> ModelCooldowns | None:
    """The cooldowns the process keeps for the settings database at `database`, or `None` when none is bound."""
    return _BY_DATABASE.get(database)


class ModelCooldowns:
    """Track models that hit a provider quota limit until their reported reset time.

    Reads never touch the store: expired entries are dropped from memory, and from the store when it next loads.
    A store that can't be written is logged and skipped, so cooldown bookkeeping never fails a request.
    """

    def __init__(self, *, store: SettingsStore | None = None, clock: Callable[[], float] = time.time) -> None:
        self._store = store
        self._clock = clock
        self._resets_at: dict[str, float] = {}
        if store is not None:
            self._attach(store)

    def bind_store(self, store: SettingsStore) -> None:
        """Attach `store` when constructed without one, loading any persisted active cooldowns."""
        if self._store is None:
            self._attach(store)

    def _attach(self, store: SettingsStore) -> None:
        self._store = store
        _BY_DATABASE[store.path] = self
        self._load(store)

    def _load(self, store: SettingsStore) -> None:
        now = self._clock()
        try:
            saved = store.model_cooldowns()
        except sqlite3.Error as exc:
            logging.getLogger(__name__).warning('Could not read the saved quota cooldowns: %s', exc)
            return
        for model_id, resets_at in saved.items():
            if resets_at > now:
                self._resets_at[model_id] = max(self._resets_at.get(model_id, 0.0), resets_at)
            else:
                self._persist(store.clear_model_cooldown, model_id)

    def record_error(self, model_id: str | None, exc: BaseException) -> float | None:
        """Record `model_id` as quota-exhausted when `exc` is a `ModelQuotaExceededError`; returns `resets_at`."""
        if not model_id or not isinstance(exc, ModelQuotaExceededError):
            return None
        now = self._clock()
        wait = extract_retry_after(exc, now=now)
        if wait is not None and wait <= 0:
            return None
        seconds = _DEFAULT_QUOTA_COOLDOWN_SECONDS if wait is None else wait
        resets_at = now + seconds
        updated = max(self._resets_at.get(model_id, 0.0), resets_at)
        self._resets_at[model_id] = updated
        if self._store is not None:
            self._persist(self._store.save_model_cooldown, model_id, updated)
        return updated

    def clear(self, model_id: str | None) -> None:
        """Clear any recorded quota cooldown for `model_id` (e.g. after a successful response)."""
        if model_id and self._resets_at.pop(model_id, None) is not None and self._store is not None:
            self._persist(self._store.clear_model_cooldown, model_id)

    def clear_after(self, response: ModelResponse, model_id: str | None) -> None:
        """Clear `model_id`'s cooldown after `response` answered on it; a fallback model's answer keeps it."""
        if not any(attempt.kind == 'fallback' for attempt in response.failed_attempts or ()):
            self.clear(model_id)

    @staticmethod
    def _persist(write: Callable[..., None], model_id: str, *args: float) -> None:
        try:
            write(model_id, *args)
        except sqlite3.Error as exc:
            logging.getLogger(__name__).warning('Could not save the quota cooldown for %s: %s', model_id, exc)

    def resets_at(self, *model_ids: str) -> float | None:
        """When the first of `model_ids`' quota cooldowns ends, or `None` unless all of them are exhausted."""
        active = self.active()
        if not all(model_id in active for model_id in model_ids):
            return None
        return min((self._resets_at[model_id] for model_id in model_ids), default=None)

    def remaining(self, *model_ids: str) -> float | None:
        """Seconds until the first of `model_ids` resets, or `None` unless all of them are exhausted."""
        resets_at = self.resets_at(*model_ids)
        return None if resets_at is None else resets_at - self._clock()

    def status_label(self, *model_ids: str) -> str | None:
        """Human-readable cooldown suffix for UI and prompts, or `None` when not exhausted."""
        left = self.remaining(*model_ids)
        if left is None:
            return None
        return f'quota exhausted, resets in {format_reset_duration(left)}'

    def notice_label(self, *model_ids: str) -> str | None:
        """Cooldown suffix naming the absolute reset time, stable for the whole cooldown, for model-facing text."""
        resets_at = self.resets_at(*model_ids)
        if resets_at is None:
            return None
        until = format_reset_time(resets_at)
        return f'quota exhausted until {until}' if until else 'quota exhausted'

    def active(self) -> dict[str, float]:
        """All models currently in quota cooldown, mapped to remaining seconds."""
        now = self._clock()
        self._resets_at = {name: resets_at for name, resets_at in self._resets_at.items() if resets_at > now}
        return {name: resets_at - now for name, resets_at in self._resets_at.items()}


@dataclass(init=False)
class CooldownModel(WrapperModel):
    """One model of a chain or pool, recording its quota cooldown as `name`: the run knows only the chain's name.

    While the cooldown lasts, requests fail without being sent, so a chain moves on to its next model.
    """

    def __init__(self, wrapped: Model | str, *, name: str, cooldowns: ModelCooldowns) -> None:
        super().__init__(wrapped)
        self._name = name
        self._cooldowns = cooldowns

    def _refuse_in_cooldown(self) -> None:
        if (left := self._cooldowns.remaining(self._name)) is not None:
            raise ModelQuotaExceededError(self._name, 'quota exhausted', retry_after=left)

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        self._refuse_in_cooldown()
        try:
            return await super().request(messages, model_settings, model_request_parameters)
        except ModelQuotaExceededError as exc:
            self._cooldowns.record_error(self._name, exc)
            raise

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        self._refuse_in_cooldown()
        try:
            async with super().request_stream(
                messages, model_settings, model_request_parameters, run_context
            ) as response:
                yield response
        except ModelQuotaExceededError as exc:
            self._cooldowns.record_error(self._name, exc)
            raise
