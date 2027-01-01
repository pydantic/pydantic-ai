"""Stateless read references and bounded page rendering for `read_conversation_history`."""

from __future__ import annotations

import base64
import binascii
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Annotated, Literal, Protocol, TypeAlias, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from pydantic_ai._history_data import render_relabeled_history_as_data
from pydantic_ai.framing import RegisteredTag
from pydantic_ai.messages import (
    BaseToolReturnPart,
    CapabilityPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponsePart,
    RetryFeedbackPart,
    SystemPromptPart,
    UserPromptPart,
)
from pydantic_ai_harness._history_bm25 import clip_window
from pydantic_ai_harness.compaction._shared import describe_harness_data
from pydantic_ai_harness.conversation_search._source import HistoryMatch, message_hash

ReadDirection = Literal['around', 'before', 'after']
"""Which way a read window expands from its target message."""

PartFilter: TypeAlias = Callable[[ModelRequestPart | ModelResponsePart], bool]
"""Predicate deciding whether a request or response part is shown in recalled excerpts and reads."""


class HeaderFormatter(Protocol):
    """Formatter matching `_excerpt_header`'s keyword signature for read page headers."""

    def __call__(
        self,
        *labels: str,
        timestamp: datetime | None = None,
        first: int | None,
        count: int,
        title: str | None = None,
    ) -> str: ...  # pragma: no cover


MAX_REF_CHARS = 1024
"""Maximum length of an encoded read reference (enforced on both minting and decoding)."""

READ_MAX_CHARS = 8_000
"""Maximum rendered characters returned by one `read_conversation_history` call."""

READ_TOOL_NAME = 'read_conversation_history'
"""Default tool name for `read_conversation_history`."""

_AROUND_OFFSETS: tuple[int, ...] = (-1, 1, -2, 2)
_BEFORE_OFFSETS: tuple[int, ...] = (-1, -2, -3, -4)
_AFTER_OFFSETS: tuple[int, ...] = (1, 2, 3, 4)
_MAX_JUMP_HINTS = 4
_MAX_DEEP_HINTS_PER_MATCH = 3
_DEEP_MATCH_THRESHOLD = 4_000
_MIN_PART_BUDGET = 250
_MAX_SECTION_LABEL_CHARS = 200

NOT_FOUND_MESSAGE = 'Entry not found or not accessible. Search again if the conversation was compacted or updated.'
MALFORMED_REF_MESSAGE = 'Malformed ref. Pass the exact `ref` string from a search or read result.'


class MalformedRefError(ValueError):
    """Raised when a model-supplied `ref` cannot be decoded or fails strict schema validation."""


class StoreRef(BaseModel):
    """Stateless reference to one entry inside a `ConversationStore` conversation."""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    v: Literal[1] = 1
    k: Literal['cs'] = 'cs'
    c: str = Field(min_length=1, pattern=r'^[^\x00]+$')
    e: str = Field(min_length=1, pattern=r'^[^\x00]+$')
    d: ReadDirection = 'around'


class RunRef(BaseModel):
    """Stateless reference to one message position inside a persisted run."""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    v: Literal[1] = 1
    k: Literal['run'] = 'run'
    r: str = Field(min_length=1, pattern=r'^[^\x00]+$')
    i: int = Field(ge=0)
    h: str = Field(min_length=16, max_length=16)
    d: ReadDirection = 'around'


HistoryRef = Annotated[StoreRef | RunRef, Field(discriminator='k')]
_REF_ADAPTER: TypeAdapter[HistoryRef] = TypeAdapter(HistoryRef)


@dataclass(frozen=True, kw_only=True)
class SearchHit:
    """Internal search result pairing a public `HistoryMatch` with its optional read metadata."""

    match: HistoryMatch
    ref: str | None = None
    match_offset: int = 0
    original_match_message: ModelMessage | None = None


@dataclass(frozen=True, kw_only=True)
class LocatedMessage:
    """One cleaned message in a located history, keeping stable pre-state-filter part positions."""

    original: ModelMessage
    kept: ModelMessage


@dataclass(frozen=True, kw_only=True)
class LocatedHistory:
    """Authorized history resolved for one `read_conversation_history` call."""

    messages: Sequence[LocatedMessage]
    target_index: int
    index_offset: int = 0
    direction: ReadDirection
    conversation_id: str | None
    run_id: str | None
    target_timestamp: datetime | None
    title: str | None
    boundary_label: Literal['conversation', 'run']
    mint_ref: Callable[[int, ReadDirection], str | None]


class ReadableBackend(Protocol):
    """Internal read-capable backend declared by searchable sources that support `read_conversation_history`."""

    async def search_hits(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> tuple[list[SearchHit], int | None, int | None]:
        """Return `(hits, searched_messages, total_messages)` with read refs attached."""
        ...  # pragma: no cover

    async def locate(
        self,
        ref: StoreRef | RunRef,
        *,
        conversation_id: str | None,
    ) -> LocatedHistory | None:
        """Authorize and resolve `ref` into its full message sequence."""
        ...  # pragma: no cover


class _SearchHitsCallable(Protocol):
    def __call__(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> Awaitable[tuple[list[SearchHit], int | None, int | None]]: ...  # pragma: no cover


@dataclass(frozen=True, slots=True)
class BoundReadBackend:
    """Adapter binding a source's hit-search and locate coroutines into a `ReadableBackend`."""

    _search_hits: _SearchHitsCallable
    _locate: Callable[[StoreRef | RunRef, str | None], Awaitable[LocatedHistory | None]]

    async def search_hits(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> tuple[list[SearchHit], int | None, int | None]:
        return await self._search_hits(
            query,
            conversation_id=conversation_id,
            run_id=run_id,
            limit=limit,
            context_lines=context_lines,
        )

    async def locate(self, ref: StoreRef | RunRef, *, conversation_id: str | None) -> LocatedHistory | None:
        return await self._locate(ref, conversation_id)


@runtime_checkable
class _ProvidesReadBackend(Protocol):
    def _read_backend(self) -> ReadableBackend | None: ...  # pragma: no cover


def read_backend_of(source: object) -> ReadableBackend | None:
    """Return `source`'s `ReadableBackend`, or `None` when it does not declare read support."""
    if isinstance(source, _ProvidesReadBackend):
        return source._read_backend()  # pyright: ignore[reportPrivateUsage]
    return None


def message_fingerprint(message: ModelMessage) -> str:
    """Short stable content fingerprint stored inside `RunRef` to catch shifted run indexes.

    Clears message- and part-level timestamps before hashing so sources that reconstruct messages on
    read (such as `LogfireHistorySource.otel_to_messages`, which stamps default `now_utc()` on rebuilt
    messages and parts) match reliably across calls.
    """
    epoch = datetime.min.replace(tzinfo=UTC)
    if isinstance(message, ModelRequest):
        req_parts: list[ModelRequestPart] = [
            replace(part, timestamp=epoch)
            if isinstance(
                part, BaseToolReturnPart | SystemPromptPart | UserPromptPart | RetryFeedbackPart | CapabilityPart
            )
            else part
            for part in message.parts
        ]
        message = replace(message, parts=req_parts, timestamp=None)
    else:
        resp_parts: list[ModelResponsePart] = [
            replace(part, timestamp=epoch) if isinstance(part, BaseToolReturnPart) else part for part in message.parts
        ]
        message = replace(message, parts=resp_parts, timestamp=epoch)
    return message_hash(message)[:16]


def encode_ref(ref: StoreRef | RunRef) -> str | None:
    """Encode `ref` as compact URL-safe Base64, or `None` if it exceeds `MAX_REF_CHARS`."""
    payload = ref.model_dump_json().encode('utf-8')
    token = base64.urlsafe_b64encode(payload).decode('ascii').rstrip('=')
    return token if len(token) <= MAX_REF_CHARS else None


def encode_store_ref(conversation_id: str, entry_id: str, direction: ReadDirection = 'around') -> str | None:
    """Mint a `StoreRef` token, returning `None` if inputs are invalid or the encoded ref exceeds `MAX_REF_CHARS`."""
    try:
        return encode_ref(StoreRef(c=conversation_id, e=entry_id, d=direction))
    except ValidationError:
        return None


def encode_run_ref(run_id: str, index: int, message: ModelMessage, direction: ReadDirection = 'around') -> str | None:
    """Mint a `RunRef` token, returning `None` if inputs are invalid or the encoded ref exceeds `MAX_REF_CHARS`."""
    try:
        return encode_ref(RunRef(r=run_id, i=index, h=message_fingerprint(message), d=direction))
    except ValidationError:
        return None


def decode_ref(token: str) -> StoreRef | RunRef:
    """Strictly decode and validate a model-supplied `ref` token, raising `MalformedRefError` on any error."""
    if not token or len(token) > MAX_REF_CHARS or len(token) % 4 == 1:
        raise MalformedRefError('invalid ref length')
    padded = token + '=' * ((4 - len(token) % 4) % 4)
    try:
        raw_bytes = base64.b64decode(padded.encode('ascii'), altchars=b'-_', validate=True)
        return _REF_ADAPTER.validate_json(raw_bytes)
    except (UnicodeError, binascii.Error, ValidationError) as exc:
        raise MalformedRefError('invalid ref payload') from exc


def _kept_index_by_orig_index(original: ModelMessage, kept: ModelMessage) -> dict[int, int]:
    """Map each surviving index in `original.parts` to its index in `kept.parts`.

    Matches parts in order by object identity or, for statements revived from `UnknownCapabilityPart` by
    `drop_rewritten_state`, by shared `record_id`.
    """
    if original is kept:
        return {idx: idx for idx in range(len(original.parts))}
    mapping: dict[int, int] = {}
    kept_parts = kept.parts
    ki = 0
    for orig_idx, orig_part in enumerate(original.parts):
        if ki >= len(kept_parts):
            break
        kept_part = kept_parts[ki]
        if kept_part is orig_part or (
            isinstance(orig_part, CapabilityPart)
            and isinstance(kept_part, CapabilityPart)
            and orig_part.record_id == kept_part.record_id
        ):
            mapping[orig_idx] = ki
            ki += 1
    return mapping


def _replaced_context_prompt_indices(message: ModelMessage) -> frozenset[int]:
    """Indices of persistent `SystemPromptPart`s superseded by a later one with the same `context_id` in `message`."""
    if not isinstance(message, ModelRequest):
        return frozenset()
    latest: dict[str, int] = {}
    replaced: set[int] = set()
    for idx, part in enumerate(message.parts):
        if isinstance(part, SystemPromptPart) and part.context_id is not None and part.scope != 'request':
            if (prev := latest.get(part.context_id)) is not None:
                replaced.add(prev)
            latest[part.context_id] = idx
    return frozenset(replaced)


def _single_part_message(message: ModelMessage, part_index: int) -> ModelMessage:
    # Branch on `ModelRequest` so Pyright narrows `message.parts` to the matching part sequence type.
    if isinstance(message, ModelRequest):
        return replace(message, parts=[message.parts[part_index]])
    return replace(message, parts=[message.parts[part_index]])


def _part_raw_text(
    message: ModelMessage,
    part_index: int,
    *,
    tag: RegisteredTag,
    shown: PartFilter,
) -> tuple[str, str] | None:
    """Return `(role, unescaped_text)` for `message.parts[part_index]` as `render_relabeled_history_as_data` sees it."""
    captured: list[tuple[str, str]] = []

    def _capture(role: str, text: str) -> range:
        captured.append((role, text))
        return range(0, 0)

    render_relabeled_history_as_data(
        [_single_part_message(message, part_index)],
        tag=tag,
        describe=describe_harness_data,
        include_system=True,
        include=shown,
        excerpt=_capture,
    )
    return captured[0] if captured else None


def _render_part_slice(
    message: ModelMessage,
    part_index: int,
    start: int,
    end: int,
    *,
    tag: RegisteredTag,
    shown: PartFilter,
) -> str:
    """Render `message.parts[part_index]` sliced to raw `[start:end]` through `render_relabeled_history_as_data`."""
    return render_relabeled_history_as_data(
        [_single_part_message(message, part_index)],
        tag=tag,
        describe=describe_harness_data,
        include_system=True,
        include=shown,
        excerpt=lambda _role, _text: range(start, end),
    )


def _fit_part_slice(
    message: ModelMessage,
    part_index: int,
    start: int,
    full_len: int,
    budget: int,
    *,
    tag: RegisteredTag,
    shown: PartFilter,
) -> tuple[str, int]:
    """Return `(rendered, emitted_end)` for the largest raw slice `[start:emitted_end]` fitting within `budget`.

    Bounds the probe window to `start + budget` so XML rendering never serializes more than one page of text at a time
    (note that `render_relabeled_history_as_data` still extracts the part's raw text before applying `excerpt`). If even
    a 1-character slice exceeds `budget` (for example due to oversized element attributes), returns a short placeholder
    within `budget` instead of overflowing.
    """
    hi = min(full_len, start + max(budget, 1))
    probe = _render_part_slice(message, part_index, start, hi, tag=tag, shown=shown)
    if len(probe) <= budget:
        return probe, hi
    lo = start + 1
    first = _render_part_slice(message, part_index, start, lo, tag=tag, shown=shown)
    if len(first) > budget:
        return (
            f'[part {part_index} omitted: element metadata exceeds the {READ_MAX_CHARS}-character read limit]',
            full_len,
        )
    best_end = lo
    best_rendered = first
    lo += 1
    hi -= 1
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = _render_part_slice(message, part_index, start, mid, tag=tag, shown=shown)
        if len(candidate) <= budget:
            best_end = mid
            best_rendered = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best_rendered, best_end


def deep_match_hints(
    original: ModelMessage,
    kept: ModelMessage,
    *,
    terms: frozenset[str],
    match_pos: int | None,
    hit_ref: str,
    read_tool: str,
    tag: RegisteredTag,
    shown: PartFilter,
    excerpt_chars: int,
    short_excerpt_chars: int,
    short_roles: tuple[str, ...],
) -> list[str]:
    """Hints pointing `read_conversation_history` straight at a matched term deep inside a long part."""
    hints: list[str] = []
    pos_desc = f'message {match_pos} ' if match_pos is not None else ''
    replaced_ctx = _replaced_context_prompt_indices(kept)
    for part_idx, kept_idx in _kept_index_by_orig_index(original, kept).items():
        if kept_idx in replaced_ctx:
            continue
        info = _part_raw_text(kept, kept_idx, tag=tag, shown=shown)
        if info is None:
            continue
        role, raw_text = info
        cap = short_excerpt_chars if role in short_roles else excerpt_chars
        window = clip_window(raw_text, cap, terms)
        if window is None or window.start < _DEEP_MATCH_THRESHOLD:
            continue
        jump_offset = max(0, window.start - excerpt_chars)
        hints.append(
            f'Deep match in {pos_desc}part {part_idx} ({len(raw_text)} chars): '
            f'call `{read_tool}(ref="{hit_ref}", part={part_idx}, offset={jump_offset})`'
        )
        if len(hints) == _MAX_DEEP_HINTS_PER_MATCH:
            break
    return hints


def _clip_section_label(label: str) -> str:
    """Bound a header's section label so an oversized run or conversation id cannot blow the read budget."""
    if len(label) <= _MAX_SECTION_LABEL_CHARS:
        return label
    return label[: _MAX_SECTION_LABEL_CHARS - 3] + '...'


def _jump_offsets(next_offset: int, full_len: int, page_size: int) -> list[int]:
    """Up to `_MAX_JUMP_HINTS` evenly spaced offsets after `next_offset`, spaced by the actual page size."""
    step_chars = max(page_size, 1)
    if full_len - next_offset <= step_chars:
        return []
    starts = range(next_offset + step_chars, full_len, step_chars)
    if len(starts) <= _MAX_JUMP_HINTS:
        return list(starts)
    stride = (len(starts) - 1) / (_MAX_JUMP_HINTS - 1)
    return [starts[round(idx * stride)] for idx in range(_MAX_JUMP_HINTS)]


def _part_nav_lines(
    *,
    part_index: int,
    offset: int,
    emitted_end: int,
    full_len: int,
    target_ref: str | None,
    read_tool: str | None,
) -> list[str]:
    nav_lines = [f'Part {part_index} (chars {offset}-{emitted_end} of {full_len}):']
    if target_ref is None or read_tool is None:
        return nav_lines
    if emitted_end < full_len:
        next_hint = f'Next: `{read_tool}(ref="{target_ref}", part={part_index}, offset={emitted_end})`'
        if jumps := _jump_offsets(emitted_end, full_len, emitted_end - offset):
            next_hint += f' (further offsets: {", ".join(str(j) for j in jumps)})'
        nav_lines.append(next_hint)
    if offset > 0:
        prev_offset = max(0, offset - max(emitted_end - offset, 1))
        nav_lines.append(f'Previous: `{read_tool}(ref="{target_ref}", part={part_index}, offset={prev_offset})`')
    nav_lines.append(f'Window: `{read_tool}(ref="{target_ref}")`')
    return nav_lines


def _format_part_page(
    located: LocatedHistory,
    *,
    part_index: int,
    offset: int,
    read_tool: str | None,
    tag: RegisteredTag,
    shown: PartFilter,
    format_header: HeaderFormatter,
    section_label: str,
    budget: int = READ_MAX_CHARS,
) -> str:
    """Render one character-offset page of `located.messages[target_index]` at original part index `part_index`."""
    entry = located.messages[located.target_index]
    kept_idx = _kept_index_by_orig_index(entry.original, entry.kept).get(part_index)
    if kept_idx is None or kept_idx in _replaced_context_prompt_indices(entry.kept):
        return NOT_FOUND_MESSAGE
    info = _part_raw_text(entry.kept, kept_idx, tag=tag, shown=shown)
    if info is None:
        return NOT_FOUND_MESSAGE
    _, raw_text = info
    full_len = len(raw_text)
    if offset >= full_len:
        return f'Offset {offset} is past the end of part {part_index} ({full_len} chars).'
    target_ref = located.mint_ref(located.target_index, 'around')
    header = format_header(
        section_label,
        timestamp=located.target_timestamp,
        first=located.index_offset + located.target_index,
        count=1,
        title=located.title,
    ).rstrip('\n')
    # Measure the worst-case navigation block (including capped jump offsets) so the page stays within READ_MAX_CHARS.
    worst_nav = _part_nav_lines(
        part_index=part_index,
        offset=offset,
        emitted_end=min(offset + 1, full_len),
        full_len=full_len,
        target_ref=target_ref,
        read_tool=read_tool,
    )
    jump_pad = len(' (further offsets: )') + _MAX_JUMP_HINTS * (len(str(full_len)) + 2)
    overhead = len(header) + sum(len(line) + 1 for line in worst_nav) + jump_pad + len(str(full_len)) * 2 + 2
    body_budget = max(1, budget - overhead)
    rendered, emitted_end = _fit_part_slice(entry.kept, kept_idx, offset, full_len, body_budget, tag=tag, shown=shown)
    nav_lines = _part_nav_lines(
        part_index=part_index,
        offset=offset,
        emitted_end=emitted_end,
        full_len=full_len,
        target_ref=target_ref,
        read_tool=read_tool,
    )
    return '\n'.join([header, *nav_lines, '', rendered])


def _render_messages_full(
    messages: Sequence[ModelMessage],
    *,
    tag: RegisteredTag,
    shown: PartFilter,
) -> str:
    return render_relabeled_history_as_data(
        messages,
        tag=tag,
        describe=describe_harness_data,
        include_system=True,
        include=shown,
    )


def _part_cut_hint(part_idx: int, emitted_end: int, full_len: int, target_ref: str, read_tool: str) -> str:
    hint = (
        f'Part {part_idx} cut at char {emitted_end} of {full_len}: '
        f'`{read_tool}(ref="{target_ref}", part={part_idx}, offset={emitted_end})`'
    )
    if jumps := _jump_offsets(emitted_end, full_len, emitted_end):
        hint += f' (further offsets: {", ".join(str(j) for j in jumps)})'
    return hint


def _visible_part_lengths(
    entry: LocatedMessage,
    *,
    tag: RegisteredTag,
    shown: PartFilter,
) -> list[tuple[int, int, int]]:
    """Return `(orig_idx, kept_idx, raw_len)` for each visible, non-superseded part of `entry`."""
    visible: list[tuple[int, int, int]] = []
    replaced_ctx = _replaced_context_prompt_indices(entry.kept)
    for orig_idx, kept_idx in _kept_index_by_orig_index(entry.original, entry.kept).items():
        if kept_idx in replaced_ctx:
            continue
        if (info := _part_raw_text(entry.kept, kept_idx, tag=tag, shown=shown)) is not None:
            visible.append((orig_idx, kept_idx, len(info[1])))
    return visible


def _max_part_cut_hint_len(part_idx: int, full_len: int, target_ref: str | None, read_tool: str | None) -> int:
    if target_ref is None or read_tool is None:
        return 0
    base = len(_part_cut_hint(part_idx, full_len, full_len, target_ref, read_tool))
    jump_pad = len(' (further offsets: )') + _MAX_JUMP_HINTS * (len(str(full_len)) + 2)
    return base + jump_pad + 1


def _render_target_within_budget(
    entry: LocatedMessage,
    *,
    target_ref: str | None,
    budget: int,
    read_tool: str | None,
    tag: RegisteredTag,
    shown: PartFilter,
) -> tuple[ModelMessage | str, list[str]]:
    """Return the target message (or a clipped string within `budget`) plus any part continuation hints."""
    visible_parts = _visible_part_lengths(entry, tag=tag, shown=shown)
    if not visible_parts:
        return '[no text content]', []
    if sum(length for _, _, length in visible_parts) <= budget:
        full = _render_messages_full([entry.kept], tag=tag, shown=shown)
        if len(full) <= budget:
            return entry.kept, []
    rendered_parts: list[str] = []
    hints: list[str] = []
    last_idx = visible_parts[-1][0]
    omit_reserve = (
        len(f'\n[parts {last_idx}-{last_idx} omitted: pass `part={last_idx}` to read]') if len(visible_parts) > 1 else 0
    )
    remaining = max(0, budget - omit_reserve)
    for pos_in_list, (part_idx, kept_idx, full_len) in enumerate(visible_parts):
        parts_left = len(visible_parts) - pos_in_list
        hint_reserve = _max_part_cut_hint_len(part_idx, full_len, target_ref, read_tool)
        if rendered_parts and remaining < _MIN_PART_BUDGET + hint_reserve:
            rendered_parts.append(f'[parts {part_idx}-{last_idx} omitted: pass `part={part_idx}` to read]')
            break
        part_budget = max(_MIN_PART_BUDGET, (remaining - hint_reserve) // parts_left)
        piece, emitted_end = _fit_part_slice(
            entry.kept,
            kept_idx,
            0,
            full_len,
            min(part_budget, max(1, remaining - hint_reserve)),
            tag=tag,
            shown=shown,
        )
        rendered_parts.append(piece)
        remaining = max(0, remaining - len(piece) - 1)
        if emitted_end < full_len and target_ref is not None and read_tool is not None:
            hint = _part_cut_hint(part_idx, emitted_end, full_len, target_ref, read_tool)
            hints.append(hint)
            remaining = max(0, remaining - len(hint) - 1)
    return '\n'.join(rendered_parts), hints


def _candidate_offsets(direction: ReadDirection) -> tuple[int, ...]:
    if direction == 'before':
        return _BEFORE_OFFSETS
    if direction == 'after':
        return _AFTER_OFFSETS
    return _AROUND_OFFSETS


def _neighbor_stub(pos: int, size: int, neighbor_ref: str | None, read_tool: str | None) -> str:
    if neighbor_ref is not None and read_tool is not None:
        return f'[message {pos} omitted ({size} chars): call `{read_tool}(ref="{neighbor_ref}")`]'
    return f'[message {pos} omitted ({size} chars)]'


def _window_navigation(
    located: LocatedHistory,
    win_start: int,
    win_end: int,
    read_tool: str | None,
    mint_ref: Callable[[int, ReadDirection], str | None],
) -> list[str]:
    lines: list[str] = []
    if win_start > 0:
        earlier_ref = mint_ref(win_start - 1, 'before') if read_tool is not None else None
        if earlier_ref is not None and read_tool is not None:
            lines.append(
                f'Earlier (before message {located.index_offset + win_start}): `{read_tool}(ref="{earlier_ref}")`'
            )
    else:
        lines.append(f'(start of this {located.boundary_label})')
    if win_end + 1 < len(located.messages):
        later_ref = mint_ref(win_end + 1, 'after') if read_tool is not None else None
        if later_ref is not None and read_tool is not None:
            lines.append(f'Later (after message {located.index_offset + win_end}): `{read_tool}(ref="{later_ref}")`')
    else:
        lines.append(f'(end of this {located.boundary_label})')
    return lines


def _render_window_body(
    items_by_idx: dict[int, ModelMessage | str],
    *,
    tag: RegisteredTag,
    shown: PartFilter,
) -> str:
    """Render contiguous `ModelMessage` runs in one call each so `step` and `context_id` replacement match search."""
    blocks: list[str] = []
    run_msgs: list[ModelMessage] = []
    for idx in sorted(items_by_idx):
        item = items_by_idx[idx]
        if isinstance(item, str):
            if run_msgs:
                blocks.append(_render_messages_full(run_msgs, tag=tag, shown=shown))
                run_msgs.clear()
            blocks.append(item)
        else:
            run_msgs.append(item)
    if run_msgs:
        blocks.append(_render_messages_full(run_msgs, tag=tag, shown=shown))
    return '\n'.join(block for block in blocks if block)


def _assemble_window_page(
    located: LocatedHistory,
    *,
    items_by_idx: dict[int, ModelMessage | str],
    part_hints: Sequence[str],
    read_tool: str | None,
    tag: RegisteredTag,
    shown: PartFilter,
    format_header: HeaderFormatter,
    section_label: str,
    mint_ref: Callable[[int, ReadDirection], str | None],
) -> str:
    ordered_indices = sorted(items_by_idx)
    win_start, win_end = ordered_indices[0], ordered_indices[-1]
    header = format_header(
        section_label,
        timestamp=located.target_timestamp,
        first=located.index_offset + win_start,
        count=win_end - win_start + 1,
        title=located.title,
    ).rstrip('\n')
    nav_lines = [*_window_navigation(located, win_start, win_end, read_tool, mint_ref), *part_hints]
    body = _render_window_body(items_by_idx, tag=tag, shown=shown)
    return '\n'.join([header, *nav_lines, '', body])


def _try_add_neighbor(
    located: LocatedHistory,
    *,
    idx: int,
    items_by_idx: dict[int, ModelMessage | str],
    part_hints: Sequence[str],
    read_tool: str | None,
    tag: RegisteredTag,
    shown: PartFilter,
    format_header: HeaderFormatter,
    section_label: str,
    mint_ref: Callable[[int, ReadDirection], str | None],
    budget: int = READ_MAX_CHARS,
) -> bool:
    """Try to add message `idx` (or its omitted stub) within `budget`; return `False` if neither fits."""
    entry = located.messages[idx]
    visible = _visible_part_lengths(entry, tag=tag, shown=shown)
    if not visible:
        return True
    raw_total = sum(length for _, _, length in visible)
    candidates: list[ModelMessage | str] = []
    if raw_total <= budget:
        candidates.append(entry.kept)
    candidates.append(_neighbor_stub(located.index_offset + idx, raw_total, mint_ref(idx, 'around'), read_tool))
    for candidate in candidates:
        items_by_idx[idx] = candidate
        page = _assemble_window_page(
            located,
            items_by_idx=items_by_idx,
            part_hints=part_hints,
            read_tool=read_tool,
            tag=tag,
            shown=shown,
            format_header=format_header,
            section_label=section_label,
            mint_ref=mint_ref,
        )
        if len(page) <= budget:
            return True
    del items_by_idx[idx]
    return False


def _expand_neighbors(
    located: LocatedHistory,
    *,
    items_by_idx: dict[int, ModelMessage | str],
    part_hints: Sequence[str],
    read_tool: str | None,
    tag: RegisteredTag,
    shown: PartFilter,
    format_header: HeaderFormatter,
    section_label: str,
    mint_ref: Callable[[int, ReadDirection], str | None],
    budget: int = READ_MAX_CHARS,
) -> None:
    """Expand outward from `target_index` while the full rendered page stays within `budget`."""
    stopped: dict[int, bool] = {-1: False, 1: False}
    for delta in _candidate_offsets(located.direction):
        side = -1 if delta < 0 else 1
        idx = located.target_index + delta
        if stopped[side] or idx < 0 or idx >= len(located.messages):
            continue
        if not _try_add_neighbor(
            located,
            idx=idx,
            items_by_idx=items_by_idx,
            part_hints=part_hints,
            read_tool=read_tool,
            tag=tag,
            shown=shown,
            format_header=format_header,
            section_label=section_label,
            mint_ref=mint_ref,
            budget=budget,
        ):
            stopped[side] = True


def _format_window_page(
    located: LocatedHistory,
    *,
    read_tool: str | None,
    tag: RegisteredTag,
    shown: PartFilter,
    format_header: HeaderFormatter,
    section_label: str,
    budget: int = READ_MAX_CHARS,
) -> str:
    """Render a message window around `located.target_index` within `budget`."""
    ref_cache: dict[tuple[int, ReadDirection], str | None] = {}

    def _cached_mint(idx: int, direction: ReadDirection) -> str | None:
        key = (idx, direction)
        if key not in ref_cache:
            ref_cache[key] = located.mint_ref(idx, direction)
        return ref_cache[key]

    target_idx = located.target_index
    target_entry = located.messages[target_idx]
    target_ref = _cached_mint(target_idx, 'around')
    base_header = format_header(
        section_label,
        timestamp=located.target_timestamp,
        first=located.index_offset + target_idx,
        count=1,
        title=located.title,
    ).rstrip('\n')
    base_nav = _window_navigation(located, target_idx, target_idx, read_tool, _cached_mint)
    base_overhead = len(base_header) + sum(len(line) + 1 for line in base_nav) + 2
    target_budget = max(1, budget - base_overhead)

    target_item, part_hints = _render_target_within_budget(
        target_entry,
        target_ref=target_ref,
        budget=target_budget,
        read_tool=read_tool,
        tag=tag,
        shown=shown,
    )
    items_by_idx: dict[int, ModelMessage | str] = {target_idx: target_item}
    _expand_neighbors(
        located,
        items_by_idx=items_by_idx,
        part_hints=part_hints,
        read_tool=read_tool,
        tag=tag,
        shown=shown,
        format_header=format_header,
        section_label=section_label,
        mint_ref=_cached_mint,
        budget=budget,
    )
    return _assemble_window_page(
        located,
        items_by_idx=items_by_idx,
        part_hints=part_hints,
        read_tool=read_tool,
        tag=tag,
        shown=shown,
        format_header=format_header,
        section_label=section_label,
        mint_ref=_cached_mint,
    )


def render_read_page(
    located: LocatedHistory,
    *,
    part: int | None,
    offset: int,
    read_tool: str | None,
    tag: RegisteredTag,
    shown: PartFilter,
    format_header: HeaderFormatter,
    section_label: str,
    budget: int = READ_MAX_CHARS,
) -> str:
    """Render either a single-part offset page or a directional message window within `budget`."""
    bounded_label = _clip_section_label(section_label)
    if part is not None:
        return _format_part_page(
            located,
            part_index=part,
            offset=offset,
            read_tool=read_tool,
            tag=tag,
            shown=shown,
            format_header=format_header,
            section_label=bounded_label,
            budget=budget,
        )
    return _format_window_page(
        located,
        read_tool=read_tool,
        tag=tag,
        shown=shown,
        format_header=format_header,
        section_label=bounded_label,
        budget=budget,
    )
