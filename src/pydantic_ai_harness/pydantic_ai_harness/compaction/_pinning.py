"""Pin contract: mark message content that every shipped compaction strategy must preserve.

A *pin* is a lightweight, harness-side convention: content marked with model-invisible
metadata (`TextContent.metadata` for user-channel text, `ToolCallPart.metadata` and
`ToolReturnPart.metadata` for a tool call and its result) that compaction treats as
load-bearing -- it is never summarized away, cleared, or dropped, and if a strategy would
have discarded it, the strategy re-injects it verbatim.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from itertools import groupby
from typing import Literal, TypeVar

from pydantic_ai._utils import is_str_dict
from pydantic_ai.framing import register_tag, wrap
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    SystemPromptPart,
    TextContent,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai_harness._provenance import harness_origin
from pydantic_ai_harness.compaction._summary import is_summary_part
from pydantic_ai_harness.compaction._tool_pairs import ToolPair, iter_tool_pairs

_PIN_METADATA = 'pydantic-ai-harness.compaction.pin.v1'
"""Model-invisible metadata identifying a pinned item.

Whole metadata of a `'user'` text pin, `origin` of a `'tool'`/`'model'` text pin, and a boolean
`True` key on both `ToolCallPart.metadata` and `ToolReturnPart.metadata` for a pinned tool pair.
"""

_PINNED_TAG = register_tag('pinned')

PinSource = Literal['user', 'tool', 'model']
"""Who wrote pinned content: the user, a tool, or the model."""

_ToolCallT = TypeVar('_ToolCallT', bound=ToolCallPart)
_ToolReturnT = TypeVar('_ToolReturnT', bound=ToolReturnPart)
_ItemT = TypeVar('_ItemT')


def pin(content: str, *, source: PinSource = 'user') -> UserPromptPart:
    """Mark *content* so every shipped compaction strategy preserves it.

    The returned `UserPromptPart` can be placed in a `ModelRequest` in the run's message
    history (e.g. by a capability or by the user); compaction keeps it verbatim. A `'user'` pin
    reaches the model as the user's own words. Any other *source* is framed as
    `<pinned source="...">` data, so the model doesn't read a tool's or its own text as the user's.
    """
    if source == 'user':
        return UserPromptPart(content=[TextContent(content, metadata=_PIN_METADATA)])
    text = wrap(_PINNED_TAG, content, source=source)
    metadata = {'origin': _PIN_METADATA, 'source': source}
    return UserPromptPart(content=[TextContent(text, metadata=metadata)])


def _with_pin_metadata(metadata: object, *, part_type: str) -> dict[str, object]:
    if metadata is None:
        return {_PIN_METADATA: True}
    if not is_str_dict(metadata):
        raise TypeError(f'Cannot pin a `{part_type}` whose `metadata` is neither `None` nor a `dict[str, Any]`.')
    return {**metadata, _PIN_METADATA: True}


def pin_tool_call(call: _ToolCallT, result: _ToolReturnT) -> tuple[_ToolCallT, _ToolReturnT]:
    """Mark a tool call and its result so every shipped compaction strategy keeps them as a pair.

    Returns copies of *call* and *result* with the pin marker added to both parts' `metadata`,
    leaving any existing metadata keys intact. Every shipped strategy preserves the pair verbatim
    and never splits the call from its result; in-place strategies (`ClearToolResults`,
    `DeduplicateFileReads`, `ClampOversizedMessages`, `PruneToolResults`) leave both parts alone.

    Raises:
        ValueError: If *call* and *result* do not share a non-empty `tool_call_id` and `tool_name`,
            or if *result* has `outcome='retried'`.
        TypeError: If either part carries non-dict `metadata`.
    """
    if not call.tool_call_id or call.tool_call_id != result.tool_call_id:
        raise ValueError(
            'Pinned tool call and result must share a non-empty `tool_call_id`, '
            f'got {call.tool_call_id!r} and {result.tool_call_id!r}.'
        )
    if call.tool_name != result.tool_name:
        raise ValueError(
            f'Pinned tool call and result must share `tool_name`, got {call.tool_name!r} and {result.tool_name!r}.'
        )
    if result.outcome == 'retried':
        raise ValueError("Cannot pin a tool result with `outcome='retried'`.")
    call_metadata = _with_pin_metadata(call.metadata, part_type='ToolCallPart')
    result_metadata = _with_pin_metadata(result.metadata, part_type='ToolReturnPart')
    return replace(call, metadata=call_metadata), replace(result, metadata=result_metadata)


def _has_pin_marker(metadata: object) -> bool:
    return is_str_dict(metadata) and metadata.get(_PIN_METADATA) is True


def is_pinned_user_part(part: object) -> bool:
    """Return True if *part* is a `UserPromptPart` carrying the pin metadata marker."""
    return (
        isinstance(part, UserPromptPart)
        and not isinstance(part.content, str)
        and any(
            isinstance(item, TextContent)
            and (item.metadata == _PIN_METADATA or harness_origin(item.metadata) == _PIN_METADATA)
            for item in part.content
        )
    )


def is_pinned(part: object) -> bool:
    """Return True if *part* carries the pin metadata marker."""
    if is_pinned_user_part(part):
        return True
    if isinstance(part, ToolCallPart | ToolReturnPart):
        return _has_pin_marker(part.metadata)
    return False


def is_pinned_pair(pair: ToolPair) -> bool:
    """Return True if both the call and return of *pair* carry the pin metadata marker."""
    return _has_pin_marker(pair.call_part.metadata) and _has_pin_marker(pair.return_part.metadata)


def collect_pinned(messages: Sequence[ModelMessage]) -> list[ModelRequestPart]:
    """Return every pinned user part found across *messages*, in order."""
    out: list[ModelRequestPart] = []
    for message in messages:
        if isinstance(message, ModelRequest):
            out.extend(part for part in message.parts if is_pinned_user_part(part))
    return out


def collect_pinned_pairs(messages: Sequence[ModelMessage]) -> list[ToolPair]:
    """Return every matched pinned tool call/return pair found across *messages*, in order."""
    return [pair for pair in iter_tool_pairs(messages) if is_pinned_pair(pair)]


def _missing_by_key(
    original: Sequence[_ItemT],
    surviving: Sequence[_ItemT],
    key: Callable[[_ItemT], object],
) -> list[_ItemT]:
    remaining = [key(item) for item in surviving]
    missing: list[_ItemT] = []
    for item in original:
        item_key = key(item)
        for index, candidate in enumerate(remaining):
            if item_key == candidate:
                del remaining[index]
                break
        else:
            missing.append(item)
    return missing


def _pair_messages(original: Sequence[ModelMessage], missing_pairs: Sequence[ToolPair]) -> list[ModelMessage]:
    """Reconstruct missing pinned pairs as `ModelResponse` -> `ModelRequest` exchanges.

    Consecutive missing pairs from the same original `ModelResponse` stay grouped in their
    original call order so parallel calls remain one response followed by their returns.
    """
    messages: list[ModelMessage] = []
    for response_index, group in groupby(missing_pairs, key=lambda pair: pair.call_position[0]):
        ordered = sorted(group, key=lambda pair: pair.call_position[1])
        source = original[response_index]
        assert isinstance(source, ModelResponse)
        messages.append(ModelResponse(parts=[pair.call_part for pair in ordered], timestamp=source.timestamp))
        messages.append(ModelRequest(parts=[pair.return_part for pair in ordered]))
    return messages


def _leading_context_len(messages: Sequence[ModelMessage]) -> int:
    """Count the leading run of requests made up only of system prompts and summaries."""
    count = 0
    for message in messages:
        if (
            isinstance(message, ModelRequest)
            and message.parts
            and all(isinstance(p, SystemPromptPart) or is_summary_part(p) for p in message.parts)
        ):
            count += 1
        else:
            break
    return count


def _pin_insert_index(
    compacted: Sequence[ModelMessage],
    *,
    has_pairs: bool,
    protected_tail: int,
    insert_at: int | None,
) -> int:
    limit = len(compacted) - protected_tail
    if insert_at is not None:
        return min(insert_at, limit)
    leading = _leading_context_len(compacted)
    if not has_pairs or not compacted:
        return min(leading, limit)
    leading_requests = 0
    last_summary = -1
    for index in range(limit):
        message = compacted[index]
        if not isinstance(message, ModelRequest):
            break
        leading_requests = index + 1
        if any(is_summary_part(part) for part in message.parts):
            last_summary = index
    if last_summary >= 0:
        return max(min(leading, limit), last_summary + 1)
    if leading_requests > leading:
        return max(leading, min(leading_requests, len(compacted) - 1))
    return min(leading, limit)


def reinject_pinned(
    original: Sequence[ModelMessage],
    compacted: list[ModelMessage],
    *,
    protected_tail: int = 0,
    insert_at: int | None = None,
) -> list[ModelMessage]:
    """Re-inject any pinned parts or tool pairs from *original* that *compacted* dropped.

    Pinned user parts and pinned tool call/return pairs already present in *compacted* are left
    where they are. Missing user pins are gathered into a single `ModelRequest`, and missing
    pinned tool pairs are reconstructed as `ModelResponse` -> `ModelRequest` exchanges (keeping
    parallel calls from the same original response together) placed right after leading context
    messages, so they sit near the top of the surviving history without splitting any pair. A
    no-op when *original* has no pins or all pins survived, so it is always safe to call.
    `protected_tail` bounds insertion to the prefix before that many unchanged trailing messages.
    `insert_at` places the recovered pins at that index instead, for a strategy whose leading
    messages must stay as they were.
    """
    pinned_parts = collect_pinned(original)
    pinned_pairs = collect_pinned_pairs(original)
    if not pinned_parts and not pinned_pairs:
        return compacted
    missing_parts = _missing_by_key(pinned_parts, collect_pinned(compacted), lambda part: part) if pinned_parts else []
    missing_pairs = (
        _missing_by_key(pinned_pairs, collect_pinned_pairs(compacted), lambda pair: (pair.call_part, pair.return_part))
        if pinned_pairs
        else []
    )
    if not missing_parts and not missing_pairs:
        return compacted
    reinjected: list[ModelMessage] = []
    if missing_parts:
        reinjected.append(ModelRequest(parts=missing_parts))
    if missing_pairs:
        reinjected.extend(_pair_messages(original, missing_pairs))
    index = _pin_insert_index(
        compacted,
        has_pairs=bool(missing_pairs),
        protected_tail=protected_tail,
        insert_at=insert_at,
    )
    return [*compacted[:index], *reinjected, *compacted[index:]]
