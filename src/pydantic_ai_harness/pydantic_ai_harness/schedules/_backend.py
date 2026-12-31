"""Schedule storage protocol and in-memory reference backend."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

import anyio

from pydantic_ai._utils import now_utc

from ._types import (
    CronTrigger,
    OnceTrigger,
    SchedulePatch,
    ScheduleRecord,
    ScheduleSpec,
)


def _require_aware(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError('`now()` must return a timezone-aware datetime.')
    return dt


class ScheduleRefused(Exception):
    """Raised by a `ScheduleBackend` when it declines a mutation; `message` is shown to the model."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@runtime_checkable
class ScheduleBackend(Protocol):
    """Application-owned storage protocol for durable agent schedules.

    Implementations must obey six rules:

    1. **Check `idempotency_key` first.** A known key for a committed outcome must return that
       original outcome and change nothing, even if a one-shot time has since passed, time zone
       data has changed, or a newer edit has occurred. Refusals do not commit and need not be
       cached.
    2. **Then validate the trigger and apply refusals.** Raise `ScheduleRefused` for past times,
       scope limits, or host policy, or `UnknownTimezoneError` / `NonExistentLocalTimeError` /
       `LocalTimeOverflowError` (for example via `CronTrigger.load_timezone()` and
       `OnceTrigger.resolve()`, run in a worker thread such as `anyio.to_thread.run_sync` from
       async backends because `ZoneInfo` may read time zone files from disk) for invalid time
       zones or DST gaps.
    3. **Hide other scopes.** An id belonging to another scope must yield the same result as an
       unknown id (`None` from `update`, `False` from `delete`).
    4. **Commit and return.** These methods run inside durable steps (for example, a DBOS step
       cannot start a workflow); a separate reconciler or outbox starts any wait afterwards.
    5. **Choose `id` and compute `next_run_at`.** Only the firing engine knows its own cron and DST rules.
    6. **Persist and preserve `metadata`.** Store `spec.metadata` on `create`, keep it intact across
       `update` calls, and return it on `ScheduleRecord` (`Schedules` strips it before tool returns
       reach the model).
    """

    async def create(self, scope: str, spec: ScheduleSpec, *, idempotency_key: str) -> ScheduleRecord:
        """Create a schedule in `scope` and return the committed `ScheduleRecord`."""
        ...

    async def list(self, scope: str) -> Sequence[ScheduleRecord]:
        """List all schedules belonging to `scope`."""
        ...

    async def update(
        self, scope: str, schedule_id: str, patch: SchedulePatch, *, idempotency_key: str
    ) -> ScheduleRecord | None:
        """Apply `patch` to `schedule_id` in `scope`, or return `None` if not found in `scope`."""
        ...

    async def delete(self, scope: str, schedule_id: str, *, idempotency_key: str) -> bool:
        """Delete `schedule_id` from `scope`; return `True` if deleted or `False` if not found in `scope`."""
        ...


def _clone_record(record: ScheduleRecord) -> ScheduleRecord:
    if record.metadata is None:
        return record
    return replace(record, metadata=deepcopy(record.metadata))


class InMemoryScheduleBackend:
    """In-memory `ScheduleBackend` for tests and scripts.

    Enforces scope isolation, idempotency keys, per-scope limits, zone validation, and future
    checks for one-shot schedules. Never fires schedules itself and leaves `next_run_at` as `None`
    for cron schedules.

    Intended for tests and short-lived scripts only: idempotency result caches grow without bound
    for the lifetime of the backend, and past one-shot schedules remain stored with their original
    `next_run_at` (and continue counting toward `max_per_scope`) until explicitly deleted or
    rescheduled.
    """

    def __init__(self, *, max_per_scope: int = 100, now: Callable[[], datetime] = now_utc) -> None:
        if max_per_scope < 1:
            raise ValueError('`max_per_scope` must be at least 1.')
        self._max_per_scope = max_per_scope
        self._now = now
        self._lock = anyio.Lock()
        self._seq = 0
        self._records: dict[str, dict[str, ScheduleRecord]] = {}
        self._create_results: dict[tuple[str, str], ScheduleRecord] = {}
        self._update_results: dict[tuple[str, str], ScheduleRecord | None] = {}
        self._delete_results: dict[tuple[str, str], bool] = {}

    async def _check_once_future(self, trigger: OnceTrigger) -> datetime:
        run_at = await anyio.to_thread.run_sync(trigger.resolve)
        current = _require_aware(self._now())
        # Compare in UTC: PEP 495 ignores `fold` when comparing two datetimes with the same `ZoneInfo`.
        if run_at.astimezone(UTC) <= current.astimezone(UTC):
            raise ScheduleRefused('The scheduled time is in the past. Give a future time.')
        return run_at

    async def _validate_cron_zone(self, trigger: CronTrigger) -> None:
        await anyio.to_thread.run_sync(trigger.load_timezone)

    async def _compute_updated_next_run(
        self, existing: ScheduleRecord, patch: SchedulePatch, new_paused: bool
    ) -> datetime | None:
        new_trigger = existing.trigger if patch.trigger is None else patch.trigger
        if isinstance(patch.trigger, OnceTrigger):
            run_at = await self._check_once_future(patch.trigger)
            return None if new_paused else run_at
        if isinstance(patch.trigger, CronTrigger):
            await self._validate_cron_zone(patch.trigger)
            return None
        if new_paused:
            return None
        if patch.paused is False and existing.paused:
            if isinstance(new_trigger, OnceTrigger):
                return await self._check_once_future(new_trigger)
            await self._validate_cron_zone(new_trigger)
            return None
        return existing.next_run_at

    async def create(self, scope: str, spec: ScheduleSpec, *, idempotency_key: str) -> ScheduleRecord:
        cache_key = (scope, idempotency_key)
        async with self._lock:
            if cache_key in self._create_results:
                return _clone_record(self._create_results[cache_key])

            scope_records = self._records.setdefault(scope, {})
            if len(scope_records) >= self._max_per_scope:
                raise ScheduleRefused(
                    f'Schedule limit reached ({self._max_per_scope} schedules). Delete an existing schedule first.'
                )

            if isinstance(spec.trigger, OnceTrigger):
                next_run_at = await self._check_once_future(spec.trigger)
            else:
                await self._validate_cron_zone(spec.trigger)
                next_run_at = None

            self._seq += 1
            schedule_id = f'sched_{self._seq}'
            record = ScheduleRecord(
                id=schedule_id,
                name=spec.name,
                prompt=spec.prompt,
                trigger=spec.trigger,
                paused=False,
                next_run_at=next_run_at,
                metadata=None if spec.metadata is None else deepcopy(spec.metadata),
            )
            scope_records[schedule_id] = record
            self._create_results[cache_key] = record
            return _clone_record(record)

    async def list(self, scope: str) -> Sequence[ScheduleRecord]:
        async with self._lock:
            return [_clone_record(record) for record in self._records.get(scope, {}).values()]

    async def update(
        self, scope: str, schedule_id: str, patch: SchedulePatch, *, idempotency_key: str
    ) -> ScheduleRecord | None:
        cache_key = (scope, idempotency_key)
        async with self._lock:
            if cache_key in self._update_results:
                cached = self._update_results[cache_key]
                return None if cached is None else _clone_record(cached)

            scope_records = self._records.get(scope)
            existing = None if scope_records is None else scope_records.get(schedule_id)
            if existing is None:
                self._update_results[cache_key] = None
                return None

            new_paused = existing.paused if patch.paused is None else patch.paused
            next_run_at = await self._compute_updated_next_run(existing, patch, new_paused)
            updated = ScheduleRecord(
                id=existing.id,
                name=existing.name if patch.name is None else patch.name,
                prompt=existing.prompt if patch.prompt is None else patch.prompt,
                trigger=existing.trigger if patch.trigger is None else patch.trigger,
                paused=new_paused,
                next_run_at=next_run_at,
                metadata=existing.metadata,
            )
            assert scope_records is not None
            scope_records[schedule_id] = updated
            self._update_results[cache_key] = updated
            return _clone_record(updated)

    async def delete(self, scope: str, schedule_id: str, *, idempotency_key: str) -> bool:
        cache_key = (scope, idempotency_key)
        async with self._lock:
            if cache_key in self._delete_results:
                return self._delete_results[cache_key]

            scope_records = self._records.get(scope)
            existed = scope_records is not None and scope_records.pop(schedule_id, None) is not None
            self._delete_results[cache_key] = existed
            return existed
