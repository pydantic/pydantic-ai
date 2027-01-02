"""Durable wall-clock schedules capability backed by an application-owned `ScheduleBackend`."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, cast

from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError
from pydantic_core import PydanticSerializationError

from pydantic_ai.capabilities import AbstractCapability, durable_operation
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import AgentToolset
from pydantic_ai_harness._combine import one_per_id

from ._backend import ScheduleBackend, ScheduleRefused
from ._toolset import OperationRefusal, SchedulesToolset
from ._types import (
    LocalTimeOverflowError,
    NonExistentLocalTimeError,
    OnceTrigger,
    SchedulePatch,
    ScheduleRecord,
    ScheduleSpec,
    ScheduleTrigger,
    UnknownTimezoneError,
)

if TYPE_CHECKING:
    from pydantic_ai._instructions import AgentInstructions

_INSTRUCTIONS = (
    'Use `create_schedule` for work that should run later or repeatedly at a wall-clock time. '
    "Give `cron` for repeating work or `at` for one run, in the user's time zone; ask if you do not know it. "
    'Write `prompt` so that it makes sense without this conversation. '
    'Check `next_run_at` in the result, when it is set, before you tell the user when it will run. '
    'Call `list_schedules` to find an id before you update or delete a schedule.'
)


def _refusal_from_trigger_error(
    exc: UnknownTimezoneError | NonExistentLocalTimeError | LocalTimeOverflowError,
    trigger: ScheduleTrigger | None,
) -> OperationRefusal:
    tz_name = exc.timezone if exc.timezone is not None else (None if trigger is None else trigger.timezone)
    if isinstance(exc, UnknownTimezoneError):
        if tz_name is not None:
            return OperationRefusal(
                f'{tz_name!r} is not a known time zone. Use an IANA name such as `Europe/Amsterdam`.'
            )
        return OperationRefusal(str(exc))
    at_val = exc.at if exc.at is not None else (trigger.at if isinstance(trigger, OnceTrigger) else None)
    if isinstance(exc, NonExistentLocalTimeError):
        if at_val is not None and tz_name is not None:
            return OperationRefusal(
                f'{at_val} does not happen in {tz_name}: the clocks go forward then. Give another time.'
            )
        return OperationRefusal(str(exc))
    if at_val is not None and tz_name is not None:
        return OperationRefusal(f'{at_val} in {tz_name} is outside the supported date range.')
    return OperationRefusal(str(exc))


_METADATA_ADAPTER: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(
    dict[str, JsonValue],
    config=ConfigDict(strict=True, allow_inf_nan=False),
)
# `dict[str, JsonValue]` replaces unpaired surrogates in top-level keys with U+FFFD on dump;
# dumping through `TypeAdapter(JsonValue)` rejects surrogates in both keys and values.
_JSON_VALUE_ADAPTER: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)


def _validate_metadata(value: object) -> dict[str, JsonValue]:
    if not isinstance(value, Mapping):
        raise UserError('`Schedules.metadata` must be a mapping with string keys and JSON values, or None.')
    raw_dict: dict[object, object] = dict(cast(Mapping[object, object], value))
    try:
        validated = _METADATA_ADAPTER.validate_python(raw_dict)
        return _METADATA_ADAPTER.validate_json(_JSON_VALUE_ADAPTER.dump_json(validated))
    except (ValidationError, PydanticSerializationError, ValueError) as exc:
        raise UserError(
            f'`Schedules.metadata` must contain string keys and strict JSON values (no NaN/Inf or non-JSON objects): {exc}'
        ) from exc


def _unknown_id_refusal(schedule_id: str) -> OperationRefusal:
    return OperationRefusal(f'No schedule has the id {schedule_id!r}. Call `list_schedules` to see the ids.')


@dataclass(kw_only=True)
class Schedules(AbstractCapability[AgentDepsT]):
    """Let an agent manage durable wall-clock schedules in an application-owned `ScheduleBackend`.

    Provides `create_schedule`, `list_schedules`, `update_schedule`, and `delete_schedule`.
    `Schedules` manages schedule records only and never runs a firing loop itself; the host
    application fires due schedules and passes [`ScheduleFiredPart`][pydantic_ai_harness.schedules.ScheduleFiredPart]
    into the scheduled run.
    """

    backend: ScheduleBackend
    """Application-owned schedule store implementing `ScheduleBackend`."""

    scope: str | Callable[[RunContext[AgentDepsT]], str | Awaitable[str]]
    """Required non-empty tenant or owner scope string, or a sync/async resolver taking `RunContext`."""

    metadata: (
        Mapping[str, JsonValue]
        | Callable[[RunContext[AgentDepsT]], Mapping[str, JsonValue] | None | Awaitable[Mapping[str, JsonValue] | None]]
        | None
    ) = None
    """Optional host-supplied strict-JSON metadata (or sync/async `RunContext` resolver) attached to `ScheduleSpec.metadata` on create.

    Describes creation context only (not updates); resolvers may run more than once on durable retry and must be
    side-effect-free. Never exposed as a model tool argument, and stripped from `ScheduleRecord` before tool results
    are returned to the model.
    """

    id: str | None = 'schedules'

    _toolset: SchedulesToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.backend, ScheduleBackend):
            raise UserError('`Schedules` requires a `ScheduleBackend`.')
        if isinstance(self.scope, str):
            if not self.scope.strip():
                raise UserError('`Schedules.scope` must be a non-empty string or a callable returning one.')
        elif not callable(self.scope):
            raise UserError('`Schedules.scope` must be a non-empty string or a callable returning one.')
        if self.metadata is not None and not callable(self.metadata):
            self.metadata = _validate_metadata(self.metadata)

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Two `Schedules` under one id must agree: merging two scopes would widen access."""
        return one_per_id(capabilities)

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Not spec-serializable: holds a live `ScheduleBackend`."""
        return None

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        return _INSTRUCTIONS

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        if self._toolset is None:
            self._toolset = SchedulesToolset(self)
        return self._toolset

    async def _resolve_scope(self, ctx: RunContext[AgentDepsT]) -> str:
        raw = self.scope(ctx) if callable(self.scope) else self.scope
        resolved = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(resolved, str) or not resolved.strip():
            raise UserError('`Schedules.scope` must resolve to a non-empty string.')
        return resolved

    async def _resolve_metadata(self, ctx: RunContext[AgentDepsT]) -> dict[str, JsonValue] | None:
        if self.metadata is None:
            return None
        raw = self.metadata(ctx) if callable(self.metadata) else self.metadata
        resolved = await raw if inspect.isawaitable(raw) else raw
        if resolved is None:
            return None
        return _validate_metadata(resolved)

    @durable_operation('create')
    async def _create(
        self, ctx: RunContext[AgentDepsT], spec: ScheduleSpec, idempotency_key: str
    ) -> ScheduleRecord | OperationRefusal:
        scope = await self._resolve_scope(ctx)
        metadata = await self._resolve_metadata(ctx)
        if metadata is not None:
            spec = replace(spec, metadata=metadata)
        try:
            return await self.backend.create(scope, spec, idempotency_key=idempotency_key)
        except (UnknownTimezoneError, NonExistentLocalTimeError, LocalTimeOverflowError) as exc:
            return _refusal_from_trigger_error(exc, spec.trigger)
        except ScheduleRefused as exc:
            return OperationRefusal(exc.message)

    @durable_operation('list')
    async def _list(self, ctx: RunContext[AgentDepsT]) -> list[ScheduleRecord]:
        scope = await self._resolve_scope(ctx)
        return list(await self.backend.list(scope))

    @durable_operation('update')
    async def _update(
        self, ctx: RunContext[AgentDepsT], schedule_id: str, patch: SchedulePatch, idempotency_key: str
    ) -> ScheduleRecord | OperationRefusal:
        scope = await self._resolve_scope(ctx)
        try:
            record = await self.backend.update(scope, schedule_id, patch, idempotency_key=idempotency_key)
        except (UnknownTimezoneError, NonExistentLocalTimeError, LocalTimeOverflowError) as exc:
            return _refusal_from_trigger_error(exc, patch.trigger)
        except ScheduleRefused as exc:
            return OperationRefusal(exc.message)
        if record is None:
            return _unknown_id_refusal(schedule_id)
        return record

    @durable_operation('delete')
    async def _delete(
        self, ctx: RunContext[AgentDepsT], schedule_id: str, idempotency_key: str
    ) -> bool | OperationRefusal:
        scope = await self._resolve_scope(ctx)
        try:
            deleted = await self.backend.delete(scope, schedule_id, idempotency_key=idempotency_key)
        except ScheduleRefused as exc:
            return OperationRefusal(exc.message)
        if not deleted:
            return _unknown_id_refusal(schedule_id)
        return True
