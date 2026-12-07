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

from pydantic_core import PydanticSerializationError, to_json

from pydantic_ai._utils import is_str_dict
from pydantic_ai.framing import register_tag, wrap
from pydantic_ai.messages import (
    CompactionPart,
    LoadCapabilityCallPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    SystemPromptPart,
    TextContent,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.usage import RequestUsage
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
    `DeduplicateFileReads`, `ClampOversizedMessages`, `PruneToolResults`, and
    `RelevanceCompaction` truncation) leave both parts alone.

    Raises:
        ValueError: If *call* and *result* do not share a non-empty `tool_call_id` and `tool_name`,
            if *result* has `outcome='retried'`, or if *call* loads a capability (`preserve_loaded_capabilities`
            decides whether a load survives compaction).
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
    if isinstance(call, LoadCapabilityCallPart):
        raise ValueError('Cannot pin a capability load; `preserve_loaded_capabilities` decides whether it is kept.')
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
    """Return True if *part* carries the pin metadata marker.

    A `ToolCallPart` or `ToolReturnPart` is only preserved by compaction when its matched
    counterpart in the history also carries the marker.
    """
    if is_pinned_user_part(part):
        return True
    if isinstance(part, ToolCallPart | ToolReturnPart):
        return _has_pin_marker(part.metadata)
    return False


def is_pinned_pair(pair: ToolPair) -> bool:
    """Return True if both the call and return of *pair* carry the pin metadata marker.

    A capability load never counts, so `preserve_loaded_capabilities` alone decides whether it is kept.
    """
    return (
        not isinstance(pair.call_part, LoadCapabilityCallPart)
        and _has_pin_marker(pair.call_part.metadata)
        and _has_pin_marker(pair.return_part.metadata)
    )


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


def _bucket_key(value: object) -> bytes | None:
    """Hashable serialization key for *value*, naming non-JSON data only by type; `None` if it still can't serialize."""
    try:
        return to_json(value, fallback=lambda item: type(item).__qualname__)
    except PydanticSerializationError:
        return None


def _consume_from_bucket(bucket: list[object], target: object) -> bool:
    for index in range(len(bucket) - 1, -1, -1):
        if bucket[index] == target:
            bucket.pop(index)
            return True
    return False


def _missing_by_key(
    original: Sequence[_ItemT],
    surviving: Sequence[_ItemT],
    key: Callable[[_ItemT], object],
) -> list[_ItemT]:
    buckets: dict[bytes | None, list[object]] = {}
    for item in surviving:
        item_key = key(item)
        buckets.setdefault(_bucket_key(item_key), []).append(item_key)
    missing: list[_ItemT] = []
    for item in original:
        item_key = key(item)
        bucket = buckets.get(_bucket_key(item_key))
        if bucket is None or not _consume_from_bucket(bucket, item_key):
            missing.append(item)
    return missing


def missing_pinned_pairs(original: Sequence[ModelMessage], compacted: Sequence[ModelMessage]) -> list[ToolPair]:
    """The pinned tool pairs of *original* that *compacted* dropped, which `reinject_pinned` restores."""
    pinned_pairs = collect_pinned_pairs(original)
    if not pinned_pairs:
        return []
    return _missing_by_key(
        pinned_pairs, collect_pinned_pairs(compacted), lambda pair: (pair.call_part, pair.return_part)
    )


def restored_response_count(missing_pairs: Sequence[ToolPair]) -> int:
    """How many `ModelResponse`s `reinject_pinned` adds to restore *missing_pairs*."""
    return sum(1 for _ in groupby(missing_pairs, key=lambda pair: pair.call_position[0]))


def _pair_messages(original: Sequence[ModelMessage], missing_pairs: Sequence[ToolPair]) -> list[ModelMessage]:
    """Reconstruct missing pinned pairs as `ModelResponse` -> `ModelRequest` exchanges.

    Consecutive missing pairs from the same original `ModelResponse` stay grouped in their
    original call order so parallel calls remain one response followed by their returns.
    """
    messages: list[ModelMessage] = []
    for response_index, group in groupby(missing_pairs, key=lambda pair: pair.call_position[0]):
        ordered = sorted(group, key=lambda pair: pair.call_position[1])
        response = original[response_index]
        request = original[ordered[0].return_position[0]]
        assert isinstance(response, ModelResponse) and isinstance(request, ModelRequest)
        # Keep the provider fields adapters check before sending the call back, but no conversation or container
        # handle (`provider_details`), metadata, workspace or continuation digest, which would revive dropped state.
        messages.append(
            replace(
                response,
                parts=_restored_response_parts(response, ordered),
                usage=RequestUsage(),
                provider_details=None,
                metadata=None,
                workspace_ref=None,
                history_digest=None,
            )
        )
        # Only the request's identity: its instructions and metadata belong to the dropped turn.
        messages.append(
            ModelRequest(
                parts=[pair.return_part for pair in ordered],
                timestamp=request.timestamp,
                run_id=request.run_id,
                conversation_id=request.conversation_id,
            )
        )
    return messages


def _restored_response_parts(response: ModelResponse, pairs: Sequence[ToolPair]) -> list[ModelResponsePart]:
    """The pinned calls, with the thinking that came before them: a provider may refuse a call without its reasoning."""
    calls = {pair.call_position[1] for pair in pairs}
    last = max(calls)
    # Thinking from before a provider compaction in the same response stays dropped, as the adapter would trim it.
    start = max((i + 1 for i, part in enumerate(response.parts[:last]) if isinstance(part, CompactionPart)), default=0)
    return [
        part
        for index, part in enumerate(response.parts)
        if index in calls or (start <= index < last and isinstance(part, ThinkingPart))
    ]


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


def _pair_insert_index(
    compacted: Sequence[ModelMessage],
    *,
    leading: int,
    limit: int,
    insert_at: int | None,
) -> int:
    """Where reconstructed pinned tool pairs (`ModelResponse` -> `ModelRequest`) are inserted in *compacted*.

    Unlike text pins (which sit in a `ModelRequest` and merge cleanly with adjacent requests), a
    reinjected pair starts with a `ModelResponse`, so three extra placement rules apply:

    1. An explicit *insert_at* (used by `ResetCompaction` and `RelevanceCompaction`) is honored,
       clamped to *limit* (`len(compacted) - protected_tail`).
    2. When a summary `CompactionPart` sits in the leading run of `ModelRequest`s (such as
       `SummarizingCompaction` with `preserve_first_user_message=True`, or a wrapper like
       `TieredCompaction` / `FallbackCompaction` / `CompactOnRequest`), pairs go after the last
       such summary (`last_summary + 1`). Putting a `ModelResponse` ahead of the summary would
       break the request run that opens `post_compaction_window`, leaving the call outside the
       window while its return sits inside it.
    3. Otherwise, when a preserved leading user request precedes later messages (such as
       `SlidingWindowCompaction` with `preserve_first_user_message=True`), pairs go after the
       leading request run (`leading_requests`), capped at `len(compacted) - 1` so the history
       still starts on the preserved user request and ends on the request being answered.
    """
    if insert_at is not None:
        return min(insert_at, limit)
    if not compacted:
        return 0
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
    where they are. Missing user pins are gathered into a single `ModelRequest` placed right after
    any leading system/summary messages. Missing pinned tool pairs are reconstructed as
    `ModelResponse` -> `ModelRequest` exchanges (keeping parallel calls from the same original
    response together) placed after any leading request run containing a summary or preserved
    first user message, so they stay inside `post_compaction_window` without splitting any pair.
    A no-op when *original* has no pins or all pins survived, so it is always safe to call.
    `protected_tail` bounds insertion to the prefix before that many unchanged trailing messages.
    `insert_at` places all recovered pins at that index instead, for a strategy whose leading
    messages must stay as they were.
    """
    pinned_parts = collect_pinned(original)
    missing_parts = _missing_by_key(pinned_parts, collect_pinned(compacted), lambda part: part) if pinned_parts else []
    missing_pairs = missing_pinned_pairs(original, compacted)
    if not missing_parts and not missing_pairs:
        return compacted
    leading = _leading_context_len(compacted)
    limit = len(compacted) - protected_tail
    text_index = min(leading if insert_at is None else insert_at, limit)
    pair_index = (
        _pair_insert_index(compacted, leading=leading, limit=limit, insert_at=insert_at) if missing_pairs else 0
    )
    result = list(compacted)
    if missing_parts:
        result.insert(text_index, ModelRequest(parts=missing_parts))
        pair_index += 1
    if missing_pairs:
        pair_index = _split_off_system_prompts(result, pair_index)
        result[pair_index:pair_index] = _pair_messages(original, missing_pairs)
    return result


def _split_off_system_prompts(messages: list[ModelMessage], index: int) -> int:
    """Split the standing system prompt off the request at *index*, so pairs inserted there follow it; the new index."""
    message = messages[index] if index < len(messages) else None
    if not isinstance(message, ModelRequest):
        return index
    # A request-scoped instruction governs the turn after it, so it stays with that turn.
    count = next(
        (
            i
            for i, part in enumerate(message.parts)
            if not isinstance(part, SystemPromptPart) or part.scope == 'request'
        ),
        0,
    )
    if count == 0:
        return index
    system = ModelRequest(
        parts=message.parts[:count],
        timestamp=message.timestamp,
        run_id=message.run_id,
        conversation_id=message.conversation_id,
    )
    messages[index : index + 1] = [system, replace(message, parts=message.parts[count:])]
    return index + 1
