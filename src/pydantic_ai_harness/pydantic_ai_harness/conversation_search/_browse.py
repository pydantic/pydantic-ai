"""Time-range parsing, stateless browse cursors, turn grouping, and bounded rendering for `browse_conversation_history`."""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, timezone, tzinfo
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from pydantic_ai._history_data import render_relabeled_history_as_data
from pydantic_ai.framing import RegisteredTag
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai_harness.compaction._shared import describe_harness_data
from pydantic_ai_harness.conversation_search._read import PartFilter, SearchHit, encode_run_ref
from pydantic_ai_harness.conversation_search._source import delta_keys, inherited_count, part_hashes
from pydantic_ai_harness.step_persistence import RunRecord

MAX_CURSOR_CHARS = 1024
"""Maximum length of an encoded browse cursor (enforced on both minting and decoding)."""

BROWSE_MAX_CHARS = 8_000
"""Maximum rendered characters returned by one `browse_conversation_history` call."""

BROWSE_TOOL_NAME = 'browse_conversation_history'
"""Default tool name for `browse_conversation_history`."""

MAX_BROWSE_TURNS = 20
"""Maximum number of turns shown on one `browse_conversation_history` page."""

MAX_BROWSE_CONVERSATIONS = 200
"""Maximum conversations loaded for a single unindexed browse call."""

_MAX_USER_PREVIEW_CHARS = 120
_MAX_ASSISTANT_PREVIEW_CHARS = 200
_MAX_LABEL_CHARS = 120
_MAX_ECHO_BOUND_CHARS = 60
_MIN_YEAR = 2
_MAX_YEAR = 9998
# Safe UTC microsecond bounds ([0001-01-02 00:00:00Z, 9999-12-30 00:00:00Z]): strictly wider than [0002, 9998]
# exclusive ends/timezone offsets while still surviving any +-24h tz shift without OverflowError.
_MIN_TS_US = -62_135_510_400_000_000
_MAX_TS_US = 253_402_128_000_000_000

MALFORMED_CURSOR_MESSAGE = (
    'Malformed cursor. Pass the exact `cursor` string from a `browse_conversation_history` result.'
)

_ISO_BOUND_RE = re.compile(
    r'^(?P<year>\d{4})-(?P<month>\d{2})'
    r'(?:-(?P<day>\d{2})'
    r'(?:[Tt ](?P<hour>\d{2}):(?P<minute>\d{2})'
    r'(?::(?P<second>\d{2})(?:\.(?P<frac>\d{1,6}))?)?'
    r'(?P<tz>[Zz]|[+-]\d{2}:?\d{2})?)?)?$'
)


class InvalidTimeRangeError(ValueError):
    """Raised when `since` or `until` cannot be parsed or forms an empty/reversed range."""


class MalformedCursorError(ValueError):
    """Raised when a browse cursor string fails decoding or schema validation."""


@dataclass(frozen=True, kw_only=True)
class TimeWindow:
    """Resolved half-open UTC time interval `[since, until)`."""

    since: datetime | None
    until: datetime | None


@dataclass(frozen=True)
class TurnKey:
    """Unique pagination key for a browsed turn (ordered newest-first via `turn_sort_key` / `turn_comes_after_cursor`)."""

    started_at_us: int | None
    tie_id: str
    start_index: int


@dataclass(frozen=True, kw_only=True)
class HistoryTurn:
    """One compact chronological turn for `browse_conversation_history`."""

    key: TurnKey
    started_at: datetime | None
    last_at: datetime | None
    message_count: int
    conversation_id: str | None
    run_id: str | None
    title: str | None
    user_part: UserPromptPart | None
    assistant_part: TextPart | None
    ref: str | None


@dataclass(frozen=True, kw_only=True)
class BrowseResult:
    """Result of browsing turns across a history source."""

    turns: list[HistoryTurn]
    has_more: bool
    skipped_undated: int = 0
    partial: bool = False
    unindexed_partial: bool = False
    notice: str | None = None
    next_cursor_key: TurnKey | None = None


class TimelineBackend(Protocol):
    """Internal time-filtered search and chronological browse backend declared by built-in searchable sources."""

    async def search_hits_window(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
        window: TimeWindow,
    ) -> tuple[list[SearchHit], int | None, int | None, str | None]:
        """Return `(hits, searched_messages, total_messages, notice)` filtered to `window`."""
        ...  # pragma: no cover

    async def browse_turns(
        self,
        *,
        conversation_id: str | None,
        window: TimeWindow,
        before: TurnKey | None,
        limit: int,
        shown: PartFilter,
        mint_refs: bool,
    ) -> BrowseResult:
        """Return chronological turns overlapping `window` strictly after `before`, newest first."""
        ...  # pragma: no cover


class _SearchHitsWindowCallable(Protocol):
    def __call__(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
        window: TimeWindow,
    ) -> Awaitable[tuple[list[SearchHit], int | None, int | None, str | None]]: ...  # pragma: no cover


class _BrowseTurnsCallable(Protocol):
    def __call__(
        self,
        *,
        conversation_id: str | None,
        window: TimeWindow,
        before: TurnKey | None,
        limit: int,
        shown: PartFilter,
        mint_refs: bool,
    ) -> Awaitable[BrowseResult]: ...  # pragma: no cover


@dataclass(frozen=True, slots=True)
class BoundTimelineBackend:
    """Adapter binding a source's dated-search and turn-browse coroutines into a `TimelineBackend`."""

    _search_hits_window: _SearchHitsWindowCallable
    _browse_turns: _BrowseTurnsCallable

    async def search_hits_window(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
        window: TimeWindow,
    ) -> tuple[list[SearchHit], int | None, int | None, str | None]:
        return await self._search_hits_window(
            query,
            conversation_id=conversation_id,
            run_id=run_id,
            limit=limit,
            context_lines=context_lines,
            window=window,
        )

    async def browse_turns(
        self,
        *,
        conversation_id: str | None,
        window: TimeWindow,
        before: TurnKey | None,
        limit: int,
        shown: PartFilter,
        mint_refs: bool,
    ) -> BrowseResult:
        return await self._browse_turns(
            conversation_id=conversation_id,
            window=window,
            before=before,
            limit=limit,
            shown=shown,
            mint_refs=mint_refs,
        )


@runtime_checkable
class _ProvidesTimelineBackend(Protocol):
    def _timeline_backend(self) -> TimelineBackend | None: ...  # pragma: no cover


def timeline_backend_of(source: object) -> TimelineBackend | None:
    """Return `source`'s `TimelineBackend`, or `None` when it does not declare timeline support."""
    if isinstance(source, _ProvidesTimelineBackend):
        return source._timeline_backend()  # pyright: ignore[reportPrivateUsage]
    return None


class BrowseCursor(BaseModel):
    """Stateless pagination cursor encoding the resolved window and last rendered turn key."""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    v: Literal[1] = 1
    k: Literal['browse'] = 'browse'
    s: int | None = Field(default=None, ge=_MIN_TS_US, le=_MAX_TS_US)
    u: int | None = Field(default=None, ge=_MIN_TS_US, le=_MAX_TS_US)
    p_ts: int | None = Field(default=None, ge=_MIN_TS_US, le=_MAX_TS_US)
    p_id: str = Field(max_length=512, pattern=r'^[^\x00]*$')
    p_idx: int = Field(ge=0)


_CURSOR_ADAPTER: TypeAdapter[BrowseCursor] = TypeAdapter(BrowseCursor)


def datetime_to_us(dt: datetime) -> int:
    """Convert an aware `datetime` to integer UTC microseconds without float rounding loss."""
    utc = dt.astimezone(UTC)
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    delta = utc - epoch
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def us_to_datetime(us: int) -> datetime:
    """Convert integer UTC microseconds back to an aware UTC `datetime`."""
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=us)


def _parse_tz_suffix(raw: str | None, default_tz: tzinfo) -> tzinfo:
    if raw is None:
        return default_tz
    if raw in ('Z', 'z'):
        return UTC
    cleaned = raw.replace(':', '')
    sign = 1 if cleaned[0] == '+' else -1
    hours = int(cleaned[1:3])
    minutes = int(cleaned[3:5])
    if hours > 23 or minutes > 59:
        raise InvalidTimeRangeError(f'Invalid timezone offset {raw!r}.')
    return timezone(sign * timedelta(hours=hours, minutes=minutes))


def _next_month(year: int, month: int) -> date:
    return date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)


def _check_year_range(year: int) -> None:
    if not _MIN_YEAR <= year <= _MAX_YEAR:
        raise InvalidTimeRangeError(
            f'Year {year} is out of range. Use a year between {_MIN_YEAR:04d} and {_MAX_YEAR:04d}, '
            'or omit `since`/`until` for an open bound.'
        )


def _to_utc(dt: datetime) -> datetime:
    return dt.astimezone(UTC)


def _parse_date_only_bound(year: int, month: int, day: int | None, *, end: bool, tz: tzinfo) -> datetime:
    _check_year_range(year)
    try:
        start_date = date(year, month, 1 if day is None else day)
    except ValueError as exc:
        raise InvalidTimeRangeError(f'Invalid calendar date: {exc}.') from exc
    target_date = (
        start_date if not end else (_next_month(year, month) if day is None else start_date + timedelta(days=1))
    )
    # Always use `fold=0` at local midnight so skipped midnights (e.g. America/Santiago) do not step back into the
    # previous day and repeated midnights (e.g. America/Havana) end at the first occurrence of the next day.
    return _to_utc(datetime.combine(target_date, time.min, tzinfo=tz))


def _parse_datetime_bound(match: re.Match[str], *, end: bool, default_tz: tzinfo) -> datetime:
    tz_raw = match.group('tz')
    tz = _parse_tz_suffix(tz_raw, default_tz)
    year, month, day = int(match.group('year')), int(match.group('month')), int(match.group('day'))
    _check_year_range(year)
    hour, minute = int(match.group('hour')), int(match.group('minute'))
    sec_raw, frac_raw = match.group('second'), match.group('frac')
    second = int(sec_raw) if sec_raw is not None else 0
    microsecond = int(frac_raw.ljust(6, '0')) if frac_raw is not None else 0
    try:
        base0 = datetime(year, month, day, hour, minute, second, microsecond, tzinfo=tz, fold=0)
    except ValueError as exc:
        raise InvalidTimeRangeError(f'Invalid date/time: {exc}.') from exc
    if tz_raw is None:
        # Compare both PEP 495 folds so naive local bounds pick the earlier instant on `since` and the later instant
        # on `until`, handling both repeated (fall-back) and skipped (spring-forward) DST transitions accurately.
        utc0 = _to_utc(base0)
        utc1 = _to_utc(base0.replace(fold=1))
        utc_base = max(utc0, utc1) if end else min(utc0, utc1)
    else:
        utc_base = _to_utc(base0)
    if not end:
        return utc_base
    if sec_raw is None:
        return utc_base + timedelta(minutes=1)
    if frac_raw is None:
        return utc_base + timedelta(seconds=1)
    return utc_base + timedelta(microseconds=1)


def parse_time_bound(raw: str, *, end: bool, tz: tzinfo = UTC) -> datetime:
    """Parse an ISO-8601 date or datetime bound into an aware UTC `datetime`.

    `end=False` (`since`) resolves to the inclusive start of the named interval; `end=True` (`until`)
    resolves to the exclusive end at the precision written (`YYYY-MM`, `YYYY-MM-DD`, minute, second, or microsecond).
    """
    stripped = raw.strip()
    match = _ISO_BOUND_RE.fullmatch(stripped)
    if match is None:
        shown = raw if len(raw) <= _MAX_ECHO_BOUND_CHARS else raw[:_MAX_ECHO_BOUND_CHARS] + '...'
        raise InvalidTimeRangeError(
            f'Invalid timestamp {shown!r}. Use ISO-8601 like "2026-11", "2026-11-18", or "2026-11-18T14:30Z".'
        )
    if match.group('hour') is None:
        day_raw = match.group('day')
        return _parse_date_only_bound(
            int(match.group('year')),
            int(match.group('month')),
            int(day_raw) if day_raw is not None else None,
            end=end,
            tz=tz,
        )
    return _parse_datetime_bound(match, end=end, default_tz=tz)


def resolve_time_window(since: str | None, until: str | None, *, tz: tzinfo = UTC) -> TimeWindow:
    """Parse optional `since` and `until` strings into a validated `[since, until)` UTC window."""
    since_dt = parse_time_bound(since, end=False, tz=tz) if since is not None else None
    until_dt = parse_time_bound(until, end=True, tz=tz) if until is not None else None
    if since_dt is not None and until_dt is not None and since_dt >= until_dt:
        raise InvalidTimeRangeError(
            f'`since` ({format_timestamp(since_dt, tz=tz)}) must be earlier than `until` '
            f'({format_timestamp(until_dt, tz=tz)}).'
        )
    return TimeWindow(since=since_dt, until=until_dt)


def format_timestamp(dt: datetime, *, tz: tzinfo = UTC, with_weekday: bool = False) -> str:
    """Format an aware timestamp in `tz` (`YYYY-MM-DD HH:MM UTC` or `YYYY-MM-DD HH:MM +HH:MM`)."""
    local = dt.astimezone(tz)
    offset = local.utcoffset()
    if tz is UTC or (offset == timedelta(0) and (local.tzname() or '').upper() in ('UTC', 'UTC+00:00')):
        tz_label = 'UTC'
    elif offset is not None:
        total_min = int(offset.total_seconds() // 60)
        sign = '+' if total_min >= 0 else '-'
        h, m = divmod(abs(total_min), 60)
        tz_label = f'{sign}{h:02d}:{m:02d}'
    else:  # pragma: no cover
        tz_label = 'UTC'
    stamp = f'{local.strftime("%Y-%m-%d %H:%M")} {tz_label}'
    return f'{stamp} ({local.strftime("%A")})' if with_weekday else stamp


def format_window_label(window: TimeWindow, *, tz: tzinfo = UTC) -> str:
    """Human-readable description of a resolved `[since, until)` window."""
    if window.since is not None and window.until is not None:
        return f'{format_timestamp(window.since, tz=tz)} to {format_timestamp(window.until, tz=tz)}'
    if window.since is not None:
        return f'from {format_timestamp(window.since, tz=tz)}'
    if window.until is not None:
        return f'before {format_timestamp(window.until, tz=tz)}'
    return 'all history'


def encode_browse_cursor(window: TimeWindow, key: TurnKey) -> str | None:
    """Encode a stateless Base64 browse cursor, or `None` if invalid or over `MAX_CURSOR_CHARS`."""
    try:
        cursor = BrowseCursor(
            s=datetime_to_us(window.since) if window.since is not None else None,
            u=datetime_to_us(window.until) if window.until is not None else None,
            p_ts=key.started_at_us,
            p_id=key.tie_id,
            p_idx=key.start_index,
        )
    except ValidationError:
        return None
    token = base64.urlsafe_b64encode(cursor.model_dump_json().encode('utf-8')).decode('ascii').rstrip('=')
    return token if len(token) <= MAX_CURSOR_CHARS else None


def decode_browse_cursor(token: str) -> tuple[TimeWindow, TurnKey]:
    """Decode and strictly validate a browse cursor into its `(TimeWindow, TurnKey)`."""
    if not token or len(token) > MAX_CURSOR_CHARS:
        raise MalformedCursorError('cursor length out of bounds')
    padded = token + '=' * ((4 - len(token) % 4) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded.encode('ascii'))
    except (ValueError, binascii.Error) as exc:
        raise MalformedCursorError('invalid base64 cursor') from exc
    try:
        cursor = _CURSOR_ADAPTER.validate_json(raw)
    except ValidationError as exc:
        raise MalformedCursorError('invalid cursor schema') from exc
    window = TimeWindow(
        since=us_to_datetime(cursor.s) if cursor.s is not None else None,
        until=us_to_datetime(cursor.u) if cursor.u is not None else None,
    )
    if window.since is not None and window.until is not None and window.since >= window.until:
        raise MalformedCursorError('reversed cursor window')
    key = TurnKey(started_at_us=cursor.p_ts, tie_id=cursor.p_id, start_index=cursor.p_idx)
    return window, key


def resolve_browse_request(
    since: str | None,
    until: str | None,
    cursor: str | None,
    *,
    tz: tzinfo = UTC,
) -> tuple[TimeWindow, TurnKey | None]:
    """Resolve `(since, until, cursor)` for one browse call, catching window conflicts."""
    if cursor is None:
        return resolve_time_window(since, until, tz=tz), None
    cursor_window, before_key = decode_browse_cursor(cursor)
    if since is not None:
        parsed_since = parse_time_bound(since, end=False, tz=tz)
        if cursor_window.since is None or datetime_to_us(parsed_since) != datetime_to_us(cursor_window.since):
            raise InvalidTimeRangeError(
                f'This cursor belongs to window {format_window_label(cursor_window, tz=tz)}; '
                'omit `cursor` to start a new window.'
            )
    if until is not None:
        parsed_until = parse_time_bound(until, end=True, tz=tz)
        if cursor_window.until is None or datetime_to_us(parsed_until) != datetime_to_us(cursor_window.until):
            raise InvalidTimeRangeError(
                f'This cursor belongs to window {format_window_label(cursor_window, tz=tz)}; '
                'omit `cursor` to start a new window.'
            )
    return cursor_window, before_key


def message_timestamp(message: ModelMessage) -> datetime | None:
    """Return `message.timestamp` as an aware UTC `datetime`, or `None` when undated."""
    ts = message.timestamp
    if ts is None:
        return None
    return (ts if ts.tzinfo is not None else ts.replace(tzinfo=UTC)).astimezone(UTC)


def message_in_window(message: ModelMessage, window: TimeWindow) -> bool:
    """Whether `message` has a timestamp inside the half-open UTC `window`."""
    if window.since is None and window.until is None:
        return True
    ts = message_timestamp(message)
    if ts is None:
        return False
    if window.since is not None and ts < window.since:
        return False
    if window.until is not None and ts >= window.until:
        return False
    return True


def turn_overlaps_window(started_at: datetime | None, last_at: datetime | None, window: TimeWindow) -> bool:
    """Whether a turn spanning `[started_at, last_at]` overlaps `[window.since, window.until)`."""
    if window.since is None and window.until is None:
        return True
    assert started_at is not None and last_at is not None
    if window.since is not None and last_at < window.since:
        return False
    if window.until is not None and started_at >= window.until:
        return False
    return True


def turn_comes_after_cursor(key: TurnKey, before: TurnKey | None) -> bool:
    """Whether `key` appears strictly after `before` in newest-first browse order."""
    if before is None:
        return True
    if before.started_at_us is None:
        if key.started_at_us is not None:
            return False
        return (key.tie_id, key.start_index) < (before.tie_id, before.start_index)
    if key.started_at_us is None:
        return True
    return (key.started_at_us, key.tie_id, key.start_index) < (before.started_at_us, before.tie_id, before.start_index)


def turn_sort_key(turn: HistoryTurn) -> tuple[int, int, str, int]:
    """Newest-first sort key placing dated turns ahead of undated turns (sort with `reverse=True`)."""
    if turn.key.started_at_us is None:
        return (0, 0, turn.key.tie_id, turn.key.start_index)
    return (1, turn.key.started_at_us, turn.key.tie_id, turn.key.start_index)


def _clip_preview_excerpt(role: str, text: str) -> range | None:
    limit = _MAX_USER_PREVIEW_CHARS if role == 'user' else _MAX_ASSISTANT_PREVIEW_CHARS
    if len(text) <= limit:
        return None
    return range(0, limit)


def _is_turn_start(message: ModelMessage, *, prev_run_id: str | None, run_id: str | None) -> bool:
    if run_id is not None and prev_run_id is not None and run_id != prev_run_id:
        return True
    if not isinstance(message, ModelRequest):
        return False
    has_user = any(isinstance(p, UserPromptPart) for p in message.parts)
    has_tool_return = any(isinstance(p, ToolReturnPart) for p in message.parts)
    return has_user and not has_tool_return


def _first_user_part(
    messages: Sequence[ModelMessage],
    shown: PartFilter,
) -> UserPromptPart | None:
    for msg in messages:
        if not isinstance(msg, ModelRequest):
            continue
        for part in msg.parts:
            if isinstance(part, UserPromptPart) and shown(part):
                return part
    return None


def _last_assistant_part(
    messages: Sequence[ModelMessage],
    indices: Sequence[int],
    window: TimeWindow,
    shown: PartFilter,
) -> tuple[TextPart | None, int | None]:
    fallback: tuple[TextPart | None, int | None] = (None, None)
    for msg, idx in zip(reversed(messages), reversed(indices), strict=True):
        if not isinstance(msg, ModelResponse):
            continue
        text_part = next(
            (p for p in reversed(msg.parts) if isinstance(p, TextPart) and shown(p) and p.content.strip()),
            None,
        )
        if text_part is None:
            continue
        if message_in_window(msg, window):
            return text_part, idx
        if fallback[0] is None:
            fallback = (text_part, idx)
    return fallback


def _turn_bounds(messages: Sequence[ModelMessage]) -> tuple[datetime | None, datetime | None]:
    stamps = [ts for msg in messages if (ts := message_timestamp(msg)) is not None]
    if not stamps:
        return None, None
    return min(stamps), max(stamps)


def _group_visible_messages(
    visible: Sequence[tuple[int, ModelMessage, str | None]],
) -> list[list[tuple[int, ModelMessage, str | None]]]:
    groups: list[list[tuple[int, ModelMessage, str | None]]] = []
    prev_run_id: str | None = None
    for item in visible:
        _, msg, msg_run_id = item
        if not groups or _is_turn_start(msg, prev_run_id=prev_run_id, run_id=msg_run_id):
            groups.append([item])
        else:
            groups[-1].append(item)
        prev_run_id = msg_run_id
    return groups


def _turn_from_group(
    group: Sequence[tuple[int, ModelMessage, str | None]],
    *,
    tie_id: str,
    conversation_id: str | None,
    run_id: str | None,
    title: str | None,
    window: TimeWindow,
    shown: PartFilter,
    mint_ref: Callable[[int], str | None],
) -> tuple[HistoryTurn | None, bool]:
    indices = [item[0] for item in group]
    grp_msgs = [item[1] for item in group]
    grp_run_id = next((item[2] for item in group if item[2] is not None), run_id)
    started_at, last_at = _turn_bounds(grp_msgs)
    windowed = window.since is not None or window.until is not None
    if windowed and started_at is None:
        return None, True
    if not turn_overlaps_window(started_at, last_at, window):
        return None, False
    user_part = _first_user_part(grp_msgs, shown)
    asst_part, asst_idx = _last_assistant_part(grp_msgs, indices, window, shown)
    ref_idx = asst_idx if asst_idx is not None else indices[0]
    key = TurnKey(
        started_at_us=datetime_to_us(started_at) if started_at is not None else None,
        tie_id=tie_id,
        start_index=indices[0],
    )
    return (
        HistoryTurn(
            key=key,
            started_at=started_at,
            last_at=last_at,
            message_count=len(grp_msgs),
            conversation_id=conversation_id,
            run_id=grp_run_id,
            title=title,
            user_part=user_part,
            assistant_part=asst_part,
            ref=mint_ref(ref_idx),
        ),
        False,
    )


def extract_turns(
    messages: Sequence[ModelMessage],
    *,
    conversation_id: str | None,
    run_id: str | None,
    title: str | None,
    window: TimeWindow,
    shown: PartFilter,
    mint_ref: Callable[[int], str | None],
    index_offset: int = 0,
    run_ids: Sequence[str | None] | None = None,
) -> tuple[list[HistoryTurn], int]:
    """Group visible `messages` into compact chronological turns overlapping `window`.

    Returns `(turns, skipped_undated_count)`.
    """
    visible: list[tuple[int, ModelMessage, str | None]] = [
        (index_offset + pos, msg, run_ids[pos] if run_ids is not None else run_id)
        for pos, msg in enumerate(messages)
        if any(shown(part) for part in msg.parts)
    ]
    if not visible:
        return [], 0

    # Run-based sources key by `run_id` so multiple runs in one conversation never collide on `(ts, conv_id, 0)`.
    tie_id = run_id if run_id is not None else (conversation_id or '')
    turns: list[HistoryTurn] = []
    skipped_undated = 0
    for group in _group_visible_messages(visible):
        turn, skipped = _turn_from_group(
            group,
            tie_id=tie_id,
            conversation_id=conversation_id,
            run_id=run_id,
            title=title,
            window=window,
            shown=shown,
            mint_ref=mint_ref,
        )
        if skipped:
            skipped_undated += 1
        elif turn is not None:
            turns.append(turn)
    return turns, skipped_undated


def _sanitize_header_id(value: str) -> str:
    """Strip control/line-break characters and bound length so untrusted IDs cannot forge headers or blow budget."""
    cleaned = ''.join(
        ' ' if unicodedata.category(ch) in ('Cc', 'Cf', 'Zl', 'Zp') else ch for ch in value[: _MAX_LABEL_CHARS * 4]
    )
    collapsed = ' '.join(cleaned.split())
    if len(collapsed) <= _MAX_LABEL_CHARS:
        return collapsed
    return collapsed[: _MAX_LABEL_CHARS - 3].rstrip() + '...'


def _format_turn_block(
    turn: HistoryTurn,
    *,
    tag: RegisteredTag,
    tz: tzinfo,
    sanitize_title: Callable[[str | None], str | None],
) -> str:
    when = format_timestamp(turn.started_at, tz=tz) if turn.started_at is not None else 'undated'
    msg_word = 'message' if turn.message_count == 1 else 'messages'
    header_parts = [when, f'{turn.message_count} {msg_word}']
    if turn.conversation_id is not None:
        header_parts.append(f'conversation: {_sanitize_header_id(turn.conversation_id)}')
    else:
        assert turn.run_id is not None
        header_parts.append(f'run: {_sanitize_header_id(turn.run_id)}')
    if turn.ref is not None:
        header_parts.append(f'ref: {turn.ref}')
    if (safe_title := sanitize_title(turn.title)) is not None:
        header_parts.append(f'title: {safe_title}')

    preview_messages: list[ModelMessage] = []
    if turn.user_part is not None:
        preview_messages.append(ModelRequest(parts=[turn.user_part]))
    if turn.assistant_part is not None:
        preview_messages.append(ModelResponse(parts=[turn.assistant_part]))
    rendered = (
        render_relabeled_history_as_data(
            preview_messages,
            tag=tag,
            describe=describe_harness_data,
            include_system=False,
            excerpt=_clip_preview_excerpt,
        )
        if preview_messages
        else ''
    )
    body_lines: list[str] = []
    if turn.user_part is None:
        body_lines.append('(no user message)')
    if rendered:
        body_lines.append(rendered)
    if turn.assistant_part is None:
        body_lines.append('(no reply recorded)')
    return f'[{" | ".join(header_parts)}]\n' + '\n'.join(body_lines)


def _browse_footer(
    *,
    window: TimeWindow,
    cursor_key: TurnKey | None,
    has_more: bool,
    browse_tool: str,
    skipped_undated: int,
    partial: bool,
    unindexed_partial: bool,
) -> str:
    lines: list[str] = []
    if skipped_undated > 0:
        noun = 'turn' if skipped_undated == 1 else 'turns'
        lines.append(f'Note: {skipped_undated} undated {noun} omitted while filtering by date.')
    if partial:
        if unindexed_partial:
            lines.append(
                f'Note: scan stopped at the newest {MAX_BROWSE_CONVERSATIONS} conversations/runs; '
                'older history is not reachable without a full search index.'
            )
        else:
            lines.append(
                f'Note: scan reached the {MAX_BROWSE_CONVERSATIONS}-conversation limit; '
                'pass a narrower `since`/`until` window or paginate with `cursor` to see older activity.'
            )
    if has_more and cursor_key is not None:
        next_cursor = encode_browse_cursor(window, cursor_key)
        if next_cursor is not None:
            lines.append(f'More turns: {browse_tool}(cursor="{next_cursor}")')
        else:
            lines.append(
                'More turns exist beyond this page, but this item id is too long for a cursor; '
                'pass a narrower `since`/`until` window to view older activity.'
            )
    return '\n'.join(lines)


def _empty_browse_note(window: TimeWindow, *, partial: bool, has_more: bool, unindexed_partial: bool) -> str:
    if has_more:
        return 'No visible turns in this slice; paginate with `cursor` to continue scanning older history.'
    if partial:
        if unindexed_partial:
            return (
                f'No matching turns found in the newest {MAX_BROWSE_CONVERSATIONS} conversations/runs checked '
                '(older history is not scanned without a full search index).'
            )
        return (
            f'No matching turns found in the newest {MAX_BROWSE_CONVERSATIONS} conversations/runs checked for this '
            'window (older history was not scanned; pass a narrower `since`/`until` window).'
        )
    if window.since is not None or window.until is not None:
        return 'No dated history is recorded in this window.'
    return 'No persisted history turns found.'


def _join_within_budget(header: str, blocks: Sequence[str], footer: str, budget: int) -> str:
    pieces = [header, *blocks] + ([footer] if footer else [])
    joined = '\n\n'.join(pieces)
    if len(joined) <= budget:
        return joined
    # Preserve `header` and `footer` (including any pagination cursor) by clipping the body block first.
    overhead = len(header) + (len(footer) + 4 if footer else 2)
    body_budget = budget - overhead
    if body_budget >= 20:
        body = '\n\n'.join(blocks)
        clipped_body = body[: body_budget - 3].rstrip() + '...'
        return '\n\n'.join([header, clipped_body] + ([footer] if footer else []))
    return joined[: max(0, budget - 3)].rstrip() + '...'


def render_browse_page(
    result: BrowseResult,
    *,
    window: TimeWindow,
    tag: RegisteredTag,
    sanitize_title: Callable[[str | None], str | None],
    tz: tzinfo = UTC,
    browse_tool: str = 'browse_conversation_history',
    budget: int = BROWSE_MAX_CHARS,
) -> str:
    """Render browsed turns within `budget`, minting `cursor` from the last rendered turn."""
    header_lines: list[str] = []
    if result.notice:
        header_lines.append(result.notice)
    header_lines.append(f'Window: {format_window_label(window, tz=tz)}, newest first')
    header = '\n\n'.join(header_lines)

    if not result.turns:
        empty_note = _empty_browse_note(
            window, partial=result.partial, has_more=result.has_more, unindexed_partial=result.unindexed_partial
        )
        footer = _browse_footer(
            window=window,
            cursor_key=result.next_cursor_key if result.has_more else None,
            has_more=result.has_more,
            browse_tool=browse_tool,
            skipped_undated=result.skipped_undated,
            partial=result.partial,
            unindexed_partial=result.unindexed_partial,
        )
        return _join_within_budget(header, [empty_note], footer, budget)

    rendered_blocks: list[str] = []
    last_rendered: HistoryTurn | None = None
    truncated_by_budget = False
    for turn in result.turns[:MAX_BROWSE_TURNS]:
        block = _format_turn_block(turn, tag=tag, tz=tz, sanitize_title=sanitize_title)
        candidate_blocks = [*rendered_blocks, block]
        candidate_has_more = result.has_more or len(candidate_blocks) < len(result.turns)
        candidate_footer = _browse_footer(
            window=window,
            cursor_key=turn.key,
            has_more=candidate_has_more,
            browse_tool=browse_tool,
            skipped_undated=result.skipped_undated,
            partial=result.partial,
            unindexed_partial=result.unindexed_partial,
        )
        pieces = [header, *candidate_blocks] + ([candidate_footer] if candidate_footer else [])
        if len('\n\n'.join(pieces)) > budget and rendered_blocks:
            truncated_by_budget = True
            break
        rendered_blocks = candidate_blocks
        last_rendered = turn

    has_more = result.has_more or truncated_by_budget or len(rendered_blocks) < len(result.turns)
    # When all turns from `result` fit and `result.next_cursor_key` is provided (e.g. skipped trailing rows in Logfire),
    # advance past the scanned rows rather than repeating them.
    cursor_key = (
        result.next_cursor_key
        if not truncated_by_budget and len(rendered_blocks) == len(result.turns) and result.next_cursor_key is not None
        else (last_rendered.key if last_rendered is not None else None)
    )
    footer = _browse_footer(
        window=window,
        cursor_key=cursor_key,
        has_more=has_more,
        browse_tool=browse_tool,
        skipped_undated=result.skipped_undated,
        partial=result.partial,
        unindexed_partial=result.unindexed_partial,
    )
    return _join_within_budget(header, rendered_blocks, footer, budget)


def select_browse_runs(
    runs: Sequence[RunRecord], *, window: TimeWindow, before: TurnKey | None
) -> tuple[list[RunRecord], bool]:
    """Select up to `MAX_BROWSE_CONVERSATIONS` runs for browsing without dropping imported history on small corpora.

    When `len(runs) <= MAX_BROWSE_CONVERSATIONS`, keeps every run so imported `message_history` older than a run's
    `started_at` is never dropped. Above that cap, always retains each conversation's earliest run alongside runs
    starting on or before the active upper bound.
    """
    ordered = sorted(runs, key=lambda r: (r.started_at, r.run_id), reverse=True)
    if len(ordered) <= MAX_BROWSE_CONVERSATIONS:
        return ordered, False
    earliest_ids: set[str] = set()
    seen_convs: set[str | None] = set()
    for run in reversed(ordered):
        if run.conversation_id not in seen_convs:
            seen_convs.add(run.conversation_id)
            earliest_ids.add(run.run_id)
    before_dt = (
        us_to_datetime(before.started_at_us) if before is not None and before.started_at_us is not None else None
    )
    in_bounds = [
        r
        for r in ordered
        if (window.until is None or r.started_at < window.until) and (before_dt is None or r.started_at <= before_dt)
    ]
    in_bound_ids = {r.run_id for r in in_bounds}
    extra_earliest = [r for r in ordered if r.run_id in earliest_ids and r.run_id not in in_bound_ids]
    candidates = [*in_bounds, *extra_earliest]
    return candidates[:MAX_BROWSE_CONVERSATIONS], len(candidates) > MAX_BROWSE_CONVERSATIONS


def _no_ref(_idx: int) -> str | None:
    return None


def _run_ref_minter(run_id: str, raw: Sequence[ModelMessage]) -> Callable[[int], str | None]:
    def _mint(idx: int) -> str | None:
        return encode_run_ref(run_id, idx, raw[idx])

    return _mint


def build_run_browse_result(
    runs: Sequence[RunRecord],
    raw_histories: dict[str, list[ModelMessage]],
    kept_histories: dict[str, list[ModelMessage]],
    window: TimeWindow,
    before: TurnKey | None,
    limit: int,
    shown: PartFilter,
    mint_refs: bool,
    partial: bool,
) -> BrowseResult:
    """Group loaded run histories into chronological turns overlapping `window`, deduplicating inherited messages."""
    # Deduplicate inherited history in oldest-first order (matching search) so threaded runs never repeat turns.
    seen_per_conv: dict[str | None, set[str]] = {}
    inherited: dict[str, int] = {}
    for run in sorted(runs, key=lambda r: (r.started_at, r.run_id)):
        raw = raw_histories[run.run_id]
        keys = [[*part_hashes(msg), *delta_keys(msg)] for msg in raw]
        inherited[run.run_id] = inherited_count(keys, seen_per_conv.setdefault(run.conversation_id, set()))

    all_turns: list[HistoryTurn] = []
    skipped_undated = 0
    for run in runs:
        raw = raw_histories[run.run_id]
        offset = inherited[run.run_id]
        kept = kept_histories[run.run_id][offset:]
        if not kept:
            continue
        mint: Callable[[int], str | None] = _run_ref_minter(run.run_id, raw) if mint_refs else _no_ref
        turns, skipped = extract_turns(
            kept,
            conversation_id=run.conversation_id,
            run_id=run.run_id,
            title=None,
            window=window,
            shown=shown,
            mint_ref=mint,
            index_offset=offset,
        )
        all_turns.extend(turns)
        skipped_undated += skipped
    filtered = [turn for turn in all_turns if turn_comes_after_cursor(turn.key, before)]
    filtered.sort(key=turn_sort_key, reverse=True)
    return BrowseResult(
        turns=filtered[:limit],
        has_more=len(filtered) > limit,
        skipped_undated=skipped_undated,
        partial=partial,
        unindexed_partial=partial,
    )
