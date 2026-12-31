"""Model-facing toolset for managing durable wall-clock schedules."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING

from pydantic_ai.exceptions import ModelRetry, ToolFailed
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import FunctionToolset, ToolsetTool

from ._cron import MAX_CRON_CHARS, CronStepError, CronSyntaxError, ImpossibleCronDateError, validate_cron
from ._types import (
    MAX_TIMEZONE_CHARS,
    CronTrigger,
    InvalidLocalDateError,
    OnceTrigger,
    SchedulePatch,
    ScheduleRecord,
    ScheduleSpec,
    ScheduleTrigger,
    parse_local_at,
)

if TYPE_CHECKING:
    from ._capability import Schedules

_MAX_NAME_CHARS = 100
_MAX_PROMPT_CHARS = 4_000
_UNICODE_LINE_BREAKS = frozenset({'\x85', '\u2028', '\u2029'})


@dataclass(frozen=True)
class OperationRefusal:
    """A recorded operational refusal returned from a durable step and raised as `ToolFailed`."""

    message: str


def _has_control_or_linebreak(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch in _UNICODE_LINE_BREAKS for ch in value)


def _validate_name(name: str) -> None:
    if not name.strip() or len(name) > _MAX_NAME_CHARS or _has_control_or_linebreak(name):
        raise ModelRetry('Give a name of 1 to 100 characters on one line.')


def _validate_prompt(prompt: str) -> None:
    if not prompt.strip() or len(prompt) > _MAX_PROMPT_CHARS or '\x00' in prompt:
        raise ModelRetry('Give a prompt of 1 to 4,000 characters.')


def _validate_timezone_str(timezone: str) -> None:
    if len(timezone) > MAX_TIMEZONE_CHARS or _has_control_or_linebreak(timezone):
        raise ModelRetry('Give a valid IANA time zone name such as `Europe/Amsterdam`.')


def _validate_cron_str(cron: str) -> None:
    if len(cron) > MAX_CRON_CHARS:
        raise ModelRetry('The `cron` value is too long; give a five-field cron expression, such as `0 9 * * 1`.')
    try:
        validate_cron(cron)
    except ImpossibleCronDateError as exc:
        raise ModelRetry(f'{cron!r} names a date that never occurs. Give one that does.') from exc
    except CronStepError as exc:
        raise ModelRetry(
            f'{cron!r} is not a valid five-field cron expression: its step produces fewer than two values '
            '(try a smaller step, such as `*/15 * * * *`).'
        ) from exc
    except CronSyntaxError as exc:
        raise ModelRetry(f'{cron!r} is not a five-field cron expression, such as `0 9 * * 1`.') from exc


def _validate_at_str(at: str) -> None:
    try:
        parse_local_at(at)
    except InvalidLocalDateError as exc:
        raise ModelRetry(f'{at!r} is not a valid calendar date or time.') from exc
    except ValueError as exc:
        raise ModelRetry('Give `at` as local time, `YYYY-MM-DDTHH:MM`, with no seconds or offset.') from exc


def _validate_create_args(
    ctx: RunContext[AgentDepsT],
    name: str,
    prompt: str,
    timezone: str,
    cron: str | None = None,
    at: str | None = None,
) -> None:
    del ctx
    _validate_name(name)
    _validate_prompt(prompt)
    _validate_timezone_str(timezone)
    if (cron is None) == (at is None):
        raise ModelRetry('Give exactly one of `cron` (repeats) or `at` (runs once).')
    if cron is not None:
        _validate_cron_str(cron)
    else:
        assert at is not None
        _validate_at_str(at)


def _validate_update_args(
    ctx: RunContext[AgentDepsT],
    schedule_id: str,
    name: str | None = None,
    prompt: str | None = None,
    timezone: str | None = None,
    cron: str | None = None,
    at: str | None = None,
    paused: bool | None = None,
) -> None:
    del ctx, schedule_id
    if all(value is None for value in (name, prompt, timezone, cron, at, paused)):
        raise ModelRetry('Give at least one field to change.')
    if name is not None:
        _validate_name(name)
    if prompt is not None:
        _validate_prompt(prompt)
    _validate_update_timing(timezone, cron, at)


def _validate_update_timing(timezone: str | None, cron: str | None, at: str | None) -> None:
    if cron is not None and at is not None:
        raise ModelRetry('Give exactly one of `cron` (repeats) or `at` (runs once).')
    has_time = cron is not None or at is not None
    if has_time != (timezone is not None):
        raise ModelRetry('To change the time, give `timezone` with `cron` or `at`.')
    if timezone is not None:
        _validate_timezone_str(timezone)
    if cron is not None:
        _validate_cron_str(cron)
    elif at is not None:
        _validate_at_str(at)


def _build_trigger(timezone: str, cron: str | None, at: str | None) -> ScheduleTrigger:
    if cron is not None:
        return CronTrigger(cron=' '.join(cron.split()), timezone=timezone)
    assert at is not None
    return OnceTrigger(at=at, timezone=timezone)


def _idempotency_key(ctx: RunContext[AgentDepsT]) -> str:
    if not ctx.run_id:
        raise RuntimeError('schedule mutations require a stable run_id')
    if not ctx.tool_call_id:
        raise RuntimeError('schedule mutations require a stable tool_call_id')
    return f'{ctx.run_id}:{ctx.run_step}:{ctx.tool_call_id}'


# Model-facing return type omitting host-only `metadata` so neither tool returns nor return schemas mention it.
@dataclass(frozen=True, kw_only=True)
class _ScheduleView:
    """A saved schedule."""

    id: str
    name: str
    prompt: str
    trigger: ScheduleTrigger
    paused: bool = False
    next_run_at: datetime | None = None


def _to_view(record: ScheduleRecord) -> _ScheduleView:
    return _ScheduleView(
        id=record.id,
        name=record.name,
        prompt=record.prompt,
        trigger=record.trigger,
        paused=record.paused,
        next_run_at=record.next_run_at,
    )


class SchedulesToolset(FunctionToolset[AgentDepsT]):
    """Toolset exposing `create_schedule`, `list_schedules`, `update_schedule`, and `delete_schedule`."""

    def __init__(self, capability: Schedules[AgentDepsT]) -> None:
        super().__init__(id=capability.id)
        self._capability = capability
        self.tool(args_validator=_validate_create_args)(self.create_schedule)
        self.add_function(self.list_schedules)
        self.tool(args_validator=_validate_update_args)(self.update_schedule)
        self.add_function(self.delete_schedule)

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        tools = await super().get_tools(ctx)
        if not ctx.durability.runs_function_tools_inline:
            return tools
        return {name: replace(tool, tool_def=replace(tool.tool_def, sequential=True)) for name, tool in tools.items()}

    async def create_schedule(
        self,
        ctx: RunContext[AgentDepsT],
        name: str,
        prompt: str,
        timezone: str,
        cron: str | None = None,
        at: str | None = None,
    ) -> _ScheduleView:
        """Create a repeating (`cron`) or one-shot (`at`) wall-clock schedule.

        Args:
            ctx: Framework-provided run context.
            name: Short single-line schedule name (1 to 100 characters).
            prompt: Self-contained task prompt to run when the schedule fires (1 to 4,000 characters).
            timezone: IANA time zone name such as `Europe/Amsterdam` or `UTC`.
            cron: Five-field cron expression for repeating work (minute, hour, day-of-month, month, day-of-week).
            at: Local wall time `YYYY-MM-DDTHH:MM` (no seconds or offset) for a one-shot run.
        """
        spec = ScheduleSpec(name=name.strip(), prompt=prompt.strip(), trigger=_build_trigger(timezone, cron, at))
        result = await self._capability._create(ctx, spec, _idempotency_key(ctx))  # pyright: ignore[reportPrivateUsage]
        if isinstance(result, OperationRefusal):
            raise ToolFailed(result.message)
        return _to_view(result)

    async def list_schedules(self, ctx: RunContext[AgentDepsT]) -> list[_ScheduleView]:
        """List all schedules in the current scope."""
        return [_to_view(record) for record in await self._capability._list(ctx)]  # pyright: ignore[reportPrivateUsage]

    async def update_schedule(
        self,
        ctx: RunContext[AgentDepsT],
        schedule_id: str,
        name: str | None = None,
        prompt: str | None = None,
        timezone: str | None = None,
        cron: str | None = None,
        at: str | None = None,
        paused: bool | None = None,
    ) -> _ScheduleView:
        """Update an existing schedule's name, prompt, timing, or paused state.

        Args:
            ctx: Framework-provided run context.
            schedule_id: Schedule id from `list_schedules` or `create_schedule`.
            name: Optional replacement single-line name.
            prompt: Optional replacement task prompt.
            timezone: Replacement IANA time zone; required together with `cron` or `at` when changing timing.
            cron: Replacement five-field cron expression (requires `timezone`).
            at: Replacement local wall time `YYYY-MM-DDTHH:MM` (requires `timezone`).
            paused: Pass `True` to pause or `False` to resume the schedule.
        """
        trigger = _build_trigger(timezone, cron, at) if timezone is not None else None
        patch = SchedulePatch(
            name=None if name is None else name.strip(),
            prompt=None if prompt is None else prompt.strip(),
            trigger=trigger,
            paused=paused,
        )
        result = await self._capability._update(ctx, schedule_id, patch, _idempotency_key(ctx))  # pyright: ignore[reportPrivateUsage]
        if isinstance(result, OperationRefusal):
            raise ToolFailed(result.message)
        return _to_view(result)

    async def delete_schedule(self, ctx: RunContext[AgentDepsT], schedule_id: str) -> str:
        """Delete a schedule by its id.

        Args:
            ctx: Framework-provided run context.
            schedule_id: Schedule id from `list_schedules` or `create_schedule`.
        """
        result = await self._capability._delete(ctx, schedule_id, _idempotency_key(ctx))  # pyright: ignore[reportPrivateUsage]
        if isinstance(result, OperationRefusal):
            raise ToolFailed(result.message)
        return f'Deleted schedule {schedule_id}.'
