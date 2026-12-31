"""Schedule trigger, specification, patch, and record types."""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, field
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pydantic
from pydantic import JsonValue

_LOCAL_AT_RE = re.compile(r'^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})$', re.ASCII)
_DISALLOWED_ZONES = frozenset({'localtime', 'posixrules'})
MAX_TIMEZONE_CHARS = 128


class InvalidLocalDateError(ValueError):
    """Raised when a `YYYY-MM-DDTHH:MM` string matches the format but names a non-existent date or time."""


class UnknownTimezoneError(ValueError):
    """Raised when an IANA time zone name cannot be resolved."""

    def __init__(self, message: str, *, timezone: str | None = None) -> None:
        super().__init__(message)
        self.timezone = timezone


class NonExistentLocalTimeError(ValueError):
    """Raised when a local wall time falls inside a DST spring-forward gap."""

    def __init__(self, message: str, *, at: str | None = None, timezone: str | None = None) -> None:
        super().__init__(message)
        self.at = at
        self.timezone = timezone


class LocalTimeOverflowError(ValueError):
    """Raised when converting a local wall time to UTC overflows `datetime` bounds."""

    def __init__(self, message: str, *, at: str | None = None, timezone: str | None = None) -> None:
        super().__init__(message)
        self.at = at
        self.timezone = timezone


def parse_local_at(at: str) -> _dt.datetime:
    """Parse a strict local wall-clock timestamp `YYYY-MM-DDTHH:MM` into a naive `datetime`.

    Pure string and Gregorian calendar check with no time zone database access.
    Raises `ValueError` for format mismatches and `InvalidLocalDateError` for impossible dates/times.
    """
    match = _LOCAL_AT_RE.fullmatch(at)
    if match is None:
        raise ValueError(f'Invalid local timestamp {at!r}: expected YYYY-MM-DDTHH:MM.')
    year, month, day, hour, minute = (int(group) for group in match.groups())
    try:
        return _dt.datetime(year, month, day, hour, minute)
    except ValueError as exc:
        raise InvalidLocalDateError(f'{at!r} is not a valid calendar date or time.') from exc


def load_timezone(name: str) -> ZoneInfo:
    """Load an IANA time zone by name, raising `UnknownTimezoneError` if unknown or malformed."""
    if (
        not name
        or len(name) > MAX_TIMEZONE_CHARS
        or name != name.strip()
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in name)
        or name in _DISALLOWED_ZONES
    ):
        raise UnknownTimezoneError(f'Unknown time zone: {name!r}', timezone=name)
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
        raise UnknownTimezoneError(f'Unknown time zone: {name!r}', timezone=name) from exc


def resolve_local_in_zone(at: str, zone: ZoneInfo, timezone_name: str) -> _dt.datetime:
    """Resolve `at` in `zone`, returning an aware `datetime` (first occurrence on fall-back).

    Raises `ValueError` for invalid format/date, `NonExistentLocalTimeError` for a DST gap,
    or `LocalTimeOverflowError` when UTC conversion overflows `datetime` bounds.
    """
    naive = parse_local_at(at)
    local = naive.replace(tzinfo=zone, fold=0)
    try:
        roundtrip = local.astimezone(_dt.UTC).astimezone(zone)
    except OverflowError as exc:
        raise LocalTimeOverflowError(
            f'{at} in {timezone_name} overflows datetime range.', at=at, timezone=timezone_name
        ) from exc
    if roundtrip.replace(tzinfo=None) != naive:
        raise NonExistentLocalTimeError(f'{at} does not occur in {timezone_name}.', at=at, timezone=timezone_name)
    return local


@dataclass(frozen=True, kw_only=True)
class CronTrigger:
    """A repeating wall-clock trigger described by a five-field cron expression and IANA time zone.

    Does not validate on construction so time zone database updates never break stored records.
    """

    cron: str
    """Five-field cron expression (minute, hour, day-of-month, month, day-of-week)."""

    timezone: str
    """IANA time zone name, such as `'Europe/Amsterdam'` or `'UTC'`."""

    kind: Literal['cron'] = 'cron'

    def load_timezone(self) -> ZoneInfo:
        """Load and return `ZoneInfo(self.timezone)`.

        May read time zone data from disk; call via `anyio.to_thread.run_sync` from async backends.
        Raises `UnknownTimezoneError` (a `ValueError` subclass) if the time zone is unknown or invalid.
        """
        return load_timezone(self.timezone)


@dataclass(frozen=True, kw_only=True)
class OnceTrigger:
    """A one-shot wall-clock trigger at a local wall time in an IANA time zone.

    Does not validate on construction so time zone database updates never break stored records.
    """

    at: str
    """Local wall-clock time as `YYYY-MM-DDTHH:MM`, with no seconds or UTC offset."""

    timezone: str
    """IANA time zone name, such as `'Europe/Amsterdam'` or `'UTC'`."""

    kind: Literal['once'] = 'once'

    def resolve(self) -> _dt.datetime:
        """Return the aware `datetime` for this trigger (first occurrence on a fall-back repeated hour).

        May read time zone data from disk; call via `anyio.to_thread.run_sync` from async backends.

        Note (PEP 495): when comparing the returned `datetime` against another aware `datetime` that
        shares the same `ZoneInfo` instance, Python ignores `fold`. Convert both instants to UTC
        (`.astimezone(datetime.UTC)`) before ordering or comparing against a current clock.

        Raises `UnknownTimezoneError`, `NonExistentLocalTimeError`, `LocalTimeOverflowError`, or
        `ValueError` for a malformed `at` string or non-existent calendar date.
        """
        zone = load_timezone(self.timezone)
        return resolve_local_in_zone(self.at, zone, self.timezone)


ScheduleTrigger = Annotated[CronTrigger | OnceTrigger, pydantic.Discriminator('kind')]
"""Discriminated union of repeating (`CronTrigger`) and one-shot (`OnceTrigger`) schedule triggers."""


@dataclass(frozen=True, kw_only=True)
class ScheduleSpec:
    """Specification for creating a new schedule."""

    name: str
    """Short single-line human-readable name for the schedule."""

    prompt: str
    """Self-contained task prompt delivered when the schedule fires."""

    trigger: ScheduleTrigger
    """When the schedule runs: a `CronTrigger` or `OnceTrigger`."""

    metadata: Annotated[dict[str, JsonValue] | None, pydantic.Field(exclude_if=lambda v: v is None)] = field(
        default=None, hash=False
    )
    """Optional host-supplied JSON metadata (for example originating thread or run IDs); never a model tool argument."""


@dataclass(frozen=True, kw_only=True)
class SchedulePatch:
    """Partial update to an existing schedule; `None` leaves a field unchanged."""

    name: str | None = None
    prompt: str | None = None
    trigger: ScheduleTrigger | None = None
    paused: bool | None = None


@dataclass(frozen=True, kw_only=True)
class ScheduleRecord:
    """A persisted schedule record returned by a `ScheduleBackend`."""

    id: str
    """Backend-assigned schedule identifier."""

    name: str
    """Schedule name."""

    prompt: str
    """Task prompt delivered when the schedule fires."""

    trigger: ScheduleTrigger
    """Active trigger for the schedule."""

    paused: bool = False
    """Whether the schedule is paused."""

    next_run_at: _dt.datetime | None = None
    """Next scheduled firing instant (aware `datetime`), or `None` when paused, finished, or not computed."""

    metadata: Annotated[dict[str, JsonValue] | None, pydantic.Field(exclude_if=lambda v: v is None)] = field(
        default=None, hash=False
    )
    """Optional host-supplied JSON metadata persisted by the backend; stripped before records are returned to the model."""
