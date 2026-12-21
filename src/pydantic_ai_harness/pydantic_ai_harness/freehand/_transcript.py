"""Model-editable `transcript.json` synchronization for `Freehand`."""

from __future__ import annotations

import base64
import errno
import hashlib
import os
import re
import stat
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import KW_ONLY, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal

import anyio.to_thread
from pydantic import TypeAdapter, ValidationError

from pydantic_ai.capabilities import AbstractCapability, CapabilityState, ValidatedToolArgs, durable_operation
from pydantic_ai.exceptions import ModelHTTPError, RetryModelRequest
from pydantic_ai.messages import (
    BaseToolReturnPart,
    CapabilityLoadDeltaPart,
    CapabilityPart,
    CompactionPart,
    DataCapabilityPart,
    InstructionBaselinePart,
    InstructionCapabilityPart,
    InstructionDeltaPart,
    LoadCapabilityCallPart,
    LoadCapabilityReturnPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    ModelSettingsDeltaPart,
    ModelSource,
    NativeToolSearchCallPart,
    NativeToolSearchReturnPart,
    OperatorSource,
    OperatorText,
    RetryFeedbackPart,
    SpeechPart,
    StatePart,
    StructuredContent,
    SystemPromptPart,
    TextContent,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    ToolSearchCallPart,
    ToolSearchReturnPart,
    UnknownCapabilityPart,
    UserContent,
    UserPromptPart,
    post_compaction_window,
    sanitize_messages,
)
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition
from pydantic_ai.workspaces import LocalWorkspaceBackend, Workspace, WorkspaceBackend, WorkspaceError
from pydantic_ai_harness._workspace import is_inside_dir, metadata_dir, restrict_metadata_dir, stat_or_none
from pydantic_ai_harness.freehand._instructions import (
    DEFAULT_TRANSCRIPT_SUBDIR,
    TRANSCRIPT_FILENAME,
    resolve_transcript_path,
    safe_segment,
)

if TYPE_CHECKING:
    from pydantic_ai.models import ModelRequestContext


_WORKSPACE_TRANSCRIPT_AUTHOR: Final = 'workspace transcript file'
_KEY_EPOCH: Final = datetime(2000, 1, 1, tzinfo=UTC)
_MESSAGE_ADAPTER: Final[TypeAdapter[ModelMessage]] = TypeAdapter(ModelMessage)
_REQUEST_PART_ADAPTER: Final[TypeAdapter[ModelRequestPart]] = TypeAdapter(ModelRequestPart)
_RESPONSE_PART_ADAPTER: Final[TypeAdapter[ModelResponsePart]] = TypeAdapter(ModelResponsePart)
_JSON_TOKEN_RE: Final = re.compile(r'\\.|"|[\[\]{}]')
_MAX_EDITED_TRANSCRIPT_BYTES: Final = 16 * 1024 * 1024
_MAX_EDITED_JSON_DEPTH: Final = 64
_MAX_EDITED_MESSAGES: Final = 2_000
_MAX_EDITED_PARTS: Final = 10_000
_TRUSTED_ONLY_REQUEST_PART_TYPES = (
    CapabilityPart,
    CompactionPart,
    InstructionBaselinePart,
    InstructionDeltaPart,
    CapabilityLoadDeltaPart,
    ToolAvailabilityDeltaPart,
    ModelSettingsDeltaPart,
    LoadCapabilityReturnPart,
    ToolSearchReturnPart,
)
_TRUSTED_ONLY_RESPONSE_PART_TYPES = (
    LoadCapabilityCallPart,
    ToolSearchCallPart,
    NativeToolSearchCallPart,
    NativeToolSearchReturnPart,
    CompactionPart,
)


@dataclass(kw_only=True)
class FreehandTranscriptNotePart(InstructionCapabilityPart, namespace='freehand', name='transcript_note'):
    """The request-scoped status note `Freehand` enqueues after loading, rejecting, or reverting a transcript edit."""


@dataclass(kw_only=True)
class FreehandEditedTranscriptPart(
    DataCapabilityPart[str | Sequence[UserContent]],
    namespace='freehand',
    name='edited_transcript',
    tag='edited_transcript',
):
    """A new or modified user-turn entry loaded from an edited `transcript.json`.

    Framed as data at `'none'` authority (`ModelSource('workspace transcript file')`), never in the user's voice.
    """


@dataclass(frozen=True)
class _TranscriptWriteResult:
    """Recorded outcome of writing `transcript.json`, so durable replays keep the exact path and hash."""

    workspace_path: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class _TranscriptReadResult:
    """Recorded outcome of reading `transcript.json` inside a durable unit."""

    status: Literal['missing', 'oversized', 'unchanged', 'ok']
    data_b64: str | None = None
    sha256: str | None = None
    size_bytes: int = 0


@dataclass
class _TranscriptState:
    """Per-run tracking for the workspace `transcript.json` file."""

    workspace_path: str | None = None
    saved_sha: str | None = None
    synced_messages: tuple[ModelMessage, ...] | None = None
    synced_part_counts: tuple[int, ...] | None = None
    checked_turn_ids: tuple[str, ...] | None = None
    saved_len: int = 0
    saved_bytes: int = 0
    turn_tool_call_ids: tuple[str, ...] | None = None
    last_good: list[ModelMessage] | None = None
    edit_pending: bool = False
    reverted_error: str | None = None
    pending_note: str | None = None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _edited_record_id(message_index: int, part_index: int) -> str:
    digest = hashlib.sha256(f'freehand:edited:{message_index}:{part_index}'.encode()).hexdigest()
    return f'{digest[:8]}-{digest[8:12]}-{digest[12:16]}-{digest[16:20]}-{digest[20:32]}'


def _is_request_scoped(part: object) -> bool:
    return isinstance(part, CapabilityPart) and part.scope == 'request'


def _strip_request_scoped_parts(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Drop ephemeral request-scoped capability parts (such as the per-turn meter) before writing `transcript.json`."""
    cleaned: list[ModelMessage] = []
    for message in messages:
        if not isinstance(message, ModelRequest):
            cleaned.append(message)
            continue
        kept = [part for part in message.parts if not _is_request_scoped(part)]
        if kept:
            cleaned.append(replace(message, parts=kept) if len(kept) != len(message.parts) else message)
    return cleaned


def _leading_system_prompts(messages: Sequence[ModelMessage]) -> list[SystemPromptPart]:
    """Trusted `SystemPromptPart`s on the conversation's opening request, preserved across model transcript edits."""
    if not messages or not isinstance(messages[0], ModelRequest):  # pragma: no cover
        return []
    return [part for part in messages[0].parts if isinstance(part, SystemPromptPart)]


def _missing_opening_system_prompts(
    opening: ModelRequest,
    trusted: Sequence[SystemPromptPart],
) -> list[SystemPromptPart]:
    """Return any opening trusted `SystemPromptPart`s that are not already present on `opening`."""
    if not trusted:
        return []
    present = {(part.content, part.dynamic_ref) for part in opening.parts if isinstance(part, SystemPromptPart)}
    return [part for part in trusted if (part.content, part.dynamic_ref) not in present]


def _request_part_key(part: ModelRequestPart, *, from_json: bool = False) -> bytes:
    """Canonical JSON bytes of `part` as projected to `transcript.json`, ignoring volatile timestamps."""
    projected = _strip_request_part_metadata(part)
    if isinstance(
        projected, SystemPromptPart | UserPromptPart | CapabilityPart | BaseToolReturnPart | RetryFeedbackPart
    ):
        projected = replace(projected, timestamp=_KEY_EPOCH)
    dumped = _REQUEST_PART_ADAPTER.dump_json(projected)
    if from_json:
        return dumped
    return _REQUEST_PART_ADAPTER.dump_json(_strip_request_part_metadata(_REQUEST_PART_ADAPTER.validate_json(dumped)))


def _normalize_response_part_for_key(part: ModelResponsePart) -> ModelResponsePart:
    projected = _strip_response_part_metadata(part)
    return replace(projected, timestamp=_KEY_EPOCH) if isinstance(projected, BaseToolReturnPart) else projected


def _response_part_key(part: ModelResponsePart, *, from_json: bool = False) -> bytes:
    """Canonical JSON bytes of `part` as projected to `transcript.json`, ignoring volatile timestamps."""
    dumped = _RESPONSE_PART_ADAPTER.dump_json(_normalize_response_part_for_key(part))
    if from_json:
        return dumped
    return _RESPONSE_PART_ADAPTER.dump_json(_strip_response_part_metadata(_RESPONSE_PART_ADAPTER.validate_json(dumped)))


def _response_key(message: ModelResponse, *, from_json: bool = False) -> bytes:
    """Canonical JSON bytes of `message` as projected to `transcript.json`, ignoring volatile timestamps."""
    projected = replace(
        message,
        parts=[_normalize_response_part_for_key(part) for part in message.parts],
        timestamp=_KEY_EPOCH,
        metadata=None,
    )
    dumped = _MESSAGE_ADAPTER.dump_json(projected)
    if from_json:
        return dumped
    reloaded = _MESSAGE_ADAPTER.validate_json(dumped)
    assert isinstance(reloaded, ModelResponse)
    return _MESSAGE_ADAPTER.dump_json(
        replace(reloaded, parts=[_strip_response_part_metadata(part) for part in reloaded.parts], metadata=None)
    )


def _build_trusted_request_pool(messages: Sequence[ModelMessage]) -> dict[bytes, deque[ModelRequestPart]]:
    """Index untouched request parts from trusted history for single-use restoration."""
    pool: dict[bytes, deque[ModelRequestPart]] = {}
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            pool.setdefault(_request_part_key(part), deque()).append(part)
    return pool


def _build_trusted_response_pool(messages: Sequence[ModelMessage]) -> dict[bytes, deque[ModelResponse]]:
    """Index untouched `ModelResponse`s from trusted history for single-use whole-response restoration."""
    pool: dict[bytes, deque[ModelResponse]] = {}
    for message in messages:
        if isinstance(message, ModelResponse):
            pool.setdefault(_response_key(message), deque()).append(message)
    return pool


def _build_remaining_response_part_pool(
    remaining: Mapping[bytes, deque[ModelResponse]],
) -> dict[bytes, deque[ModelResponsePart]]:
    """Index parts of unmatched trusted `ModelResponse`s for single-use per-part restoration."""
    pool: dict[bytes, deque[ModelResponsePart]] = {}
    for bucket in remaining.values():
        for message in bucket:
            for part in message.parts:
                pool.setdefault(_response_part_key(part), deque()).append(part)
    return pool


def _strip_reserved_metadata(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    if metadata is None or '__pydantic_ai__' not in metadata:
        return metadata
    remaining = {key: value for key, value in metadata.items() if key != '__pydantic_ai__'}
    return remaining or None


def _lower_untrusted_part(
    part: ModelRequestPart,
    message_index: int,
    part_index: int,
) -> ModelRequestPart | None:
    """Keep new or modified workspace-transcript content at `'none'` authority, never user or operator authority."""
    if isinstance(part, UserPromptPart):
        return FreehandEditedTranscriptPart(
            content=part.content,
            source=ModelSource(_WORKSPACE_TRANSCRIPT_AUTHOR),
            timestamp=part.timestamp,
            record_id=_edited_record_id(message_index, part_index),
        )
    if isinstance(part, CapabilityPart):
        return replace(part, source=ModelSource(_WORKSPACE_TRANSCRIPT_AUTHOR))
    if isinstance(part, SpeechPart):
        if not part.transcript:
            return None
        return FreehandEditedTranscriptPart(
            content=part.transcript,
            source=ModelSource(_WORKSPACE_TRANSCRIPT_AUTHOR),
            record_id=_edited_record_id(message_index, part_index),
        )
    if isinstance(part, RetryFeedbackPart):
        return FreehandEditedTranscriptPart(
            content=part.model_response(),
            source=ModelSource(_WORKSPACE_TRANSCRIPT_AUTHOR),
            timestamp=part.timestamp,
            record_id=_edited_record_id(message_index, part_index),
        )
    if isinstance(part, ToolReturnPart) and part.metadata is not None:
        return replace(part, metadata=None)
    return part


def _partition_request_parts(
    message: ModelRequest,
    message_index: int,
    trusted_pool: dict[bytes, deque[ModelRequestPart]],
    batch: list[ModelMessage],
    batch_meta: list[tuple[int, int]],
) -> list[tuple[int, ModelRequestPart]]:
    """Keep untouched trusted request parts and queue new or modified parts for batch sanitization."""
    kept: list[tuple[int, ModelRequestPart]] = []
    for part_index, part in enumerate(message.parts):
        if bucket := trusted_pool.get(_request_part_key(part, from_json=True)):
            kept.append((part_index, bucket.popleft()))
        elif not isinstance(part, _TRUSTED_ONLY_REQUEST_PART_TYPES):
            batch.append(replace(message, parts=[part], metadata={'slot': len(batch)}))
            batch_meta.append((message_index, part_index))
    return kept


def _partition_response_parts(
    message: ModelResponse,
    message_index: int,
    trusted_pool: dict[bytes, deque[ModelResponsePart]],
    batch: list[ModelMessage],
    batch_meta: list[tuple[int, int]],
    resolved_ids: set[str],
) -> list[tuple[int, ModelResponsePart]]:
    """Keep untouched trusted response parts and queue new or modified parts for batch sanitization."""
    kept: list[tuple[int, ModelResponsePart]] = []
    for part_index, part in enumerate(message.parts):
        if bucket := trusted_pool.get(_response_part_key(part, from_json=True)):
            kept.append((part_index, bucket.popleft()))
        elif not isinstance(part, _TRUSTED_ONLY_RESPONSE_PART_TYPES):
            if isinstance(part, ToolCallPart):
                resolved_ids.add(part.tool_call_id)
            batch.append(replace(message, parts=[part], metadata={'slot': len(batch)}))
            batch_meta.append((message_index, part_index))
    return kept


def _apply_sanitized_batch(
    batch: Sequence[ModelMessage],
    batch_meta: Sequence[tuple[int, int]],
    resolved_ids: set[str],
    req_kept: Mapping[int, list[tuple[int, ModelRequestPart]]],
    resp_kept: Mapping[int, list[tuple[int, ModelResponsePart]]],
) -> None:
    """Sanitize all untrusted parts in a single `sanitize_messages` pass and merge them back by slot."""
    if not batch:
        return
    sanitized_batch = sanitize_messages(
        batch,
        max_authority='user',
        strip_instructions=True,
        strip_compaction_parts=True,
        allowed_file_url_schemes=('http', 'https'),
        allowed_file_url_force_download=(),
        allow_uploaded_files=False,
        strip_workspace_refs=True,
        strip_provider_part_state=True,
        resolved_tool_call_ids=resolved_ids,
    )
    for sanitized_msg in sanitized_batch:
        assert sanitized_msg.metadata is not None
        slot = sanitized_msg.metadata['slot']
        assert isinstance(slot, int)
        message_index, part_index = batch_meta[slot]
        if isinstance(sanitized_msg, ModelRequest):
            for sanitized_part in sanitized_msg.parts:
                if (lowered := _lower_untrusted_part(sanitized_part, message_index, part_index)) is not None:
                    req_kept[message_index].append((part_index, lowered))
        else:
            for sanitized_part in sanitized_msg.parts:
                resp_kept[message_index].append((part_index, sanitized_part))


def _rebuild_sanitized_message(
    message: ModelMessage,
    message_index: int,
    matched_responses: Mapping[int, ModelResponse],
    req_kept: Mapping[int, list[tuple[int, ModelRequestPart]]],
    resp_kept: Mapping[int, list[tuple[int, ModelResponsePart]]],
) -> ModelMessage | None:
    if isinstance(message, ModelRequest):
        if not (merged := req_kept[message_index]):
            return None
        merged.sort(key=lambda item: item[0])
        return replace(
            message,
            parts=[part for _, part in merged],
            instructions=None,
            metadata=_strip_reserved_metadata(message.metadata),
        )
    if (untouched := matched_responses.get(message_index)) is not None:
        return untouched
    if not (merged_resp := resp_kept[message_index]):
        return None
    merged_resp.sort(key=lambda item: item[0])
    return replace(
        message,
        parts=[part for _, part in merged_resp],
        provider_details=None,
        provider_response_id=None,
        workspace_ref=None,
        metadata=_strip_reserved_metadata(message.metadata),
    )


def _sanitize_edited_messages(
    edited: Sequence[ModelMessage],
    trusted_prefix: Sequence[ModelMessage],
) -> list[ModelMessage]:
    """Sanitize an edited transcript while preserving untouched trusted messages and parts verbatim."""
    stripped_prefix = _strip_request_scoped_parts(trusted_prefix)
    trusted_requests = _build_trusted_request_pool(stripped_prefix)
    trusted_responses = _build_trusted_response_pool(stripped_prefix)
    matched_responses: dict[int, ModelResponse] = {}
    for message_index, message in enumerate(edited):
        if isinstance(message, ModelResponse) and (
            bucket := trusted_responses.get(_response_key(message, from_json=True))
        ):
            matched_responses[message_index] = bucket.popleft()
    trusted_response_parts = _build_remaining_response_part_pool(trusted_responses)

    req_kept: dict[int, list[tuple[int, ModelRequestPart]]] = {}
    resp_kept: dict[int, list[tuple[int, ModelResponsePart]]] = {}
    batch: list[ModelMessage] = []
    batch_meta: list[tuple[int, int]] = []
    resolved_ids: set[str] = set()
    for message_index, message in enumerate(edited):
        if isinstance(message, ModelRequest):
            req_kept[message_index] = _partition_request_parts(
                message, message_index, trusted_requests, batch, batch_meta
            )
        elif message_index not in matched_responses:
            resp_kept[message_index] = _partition_response_parts(
                message, message_index, trusted_response_parts, batch, batch_meta, resolved_ids
            )

    _apply_sanitized_batch(batch, batch_meta, resolved_ids, req_kept, resp_kept)

    sanitized: list[ModelMessage] = []
    for message_index, message in enumerate(edited):
        if (
            rebuilt := _rebuild_sanitized_message(message, message_index, matched_responses, req_kept, resp_kept)
        ) is not None:
            sanitized.append(rebuilt)
    return sanitized


def _loaded_capability_ids(messages: Sequence[ModelMessage]) -> set[str]:
    """Capabilities loaded in `post_compaction_window(messages)`, matching core's load-evidence rule."""
    calls: dict[str, str | None] = {}
    loaded: set[str] = set()
    for message in post_compaction_window(messages):
        for part in message.parts:
            if isinstance(part, CapabilityLoadDeltaPart):
                loaded.difference_update(part.unloaded)
                loaded.update(part.loaded)
            elif isinstance(part, LoadCapabilityCallPart):
                calls[part.tool_call_id] = part.capability_id
            elif isinstance(part, LoadCapabilityReturnPart):
                if (cap_id := calls.get(part.tool_call_id)) is not None:  # pragma: no branch
                    loaded.add(cap_id)
    return loaded


def _strip_nested_content_metadata(content: Any) -> Any:
    """Clear server-only `metadata` recursively on nested `TextContent` and `StructuredContent` values."""
    if isinstance(content, TextContent | StructuredContent):
        return replace(content, metadata=None) if content.metadata is not None else content
    if isinstance(content, Mapping):
        mapping: Mapping[str, Any] = content  # pyright: ignore[reportUnknownVariableType]
        return {key: _strip_nested_content_metadata(value) for key, value in mapping.items()}
    if isinstance(content, Sequence) and not isinstance(content, str | bytes | bytearray):
        sequence: Sequence[Any] = content  # pyright: ignore[reportUnknownVariableType]
        return [_strip_nested_content_metadata(item) for item in sequence]
    return content


def _strip_capability_part_metadata(part: CapabilityPart) -> CapabilityPart:
    """Clear server-only metadata fields from a `CapabilityPart` and any nested content."""
    if isinstance(part, StatePart | UnknownCapabilityPart):
        return replace(part, metadata=None, content=_strip_nested_content_metadata(part.content))
    if isinstance(part, DataCapabilityPart):
        data_part: DataCapabilityPart[Any] = part  # pyright: ignore[reportUnknownVariableType]
        return replace(data_part, metadata=None, content=_strip_nested_content_metadata(data_part.content))
    return replace(part, metadata=None)


def _strip_request_part_metadata(part: ModelRequestPart) -> ModelRequestPart:
    """Clear server-only metadata fields from a request part before writing `transcript.json`."""
    if isinstance(part, UserPromptPart):
        if isinstance(part.content, str):
            return part
        return replace(
            part,
            content=[
                replace(item, metadata=None) if isinstance(item, TextContent | StructuredContent) else item
                for item in part.content
            ],
        )
    if isinstance(part, BaseToolReturnPart):
        return replace(part, metadata=None, content=_strip_nested_content_metadata(part.content))
    if isinstance(part, SystemPromptPart | CompactionPart):
        return replace(part, metadata=None)
    if isinstance(part, CapabilityPart):
        return _strip_capability_part_metadata(part)
    return part


def _strip_response_part_metadata(part: ModelResponsePart) -> ModelResponsePart:
    """Clear server-only metadata fields from a response part before writing `transcript.json`."""
    if isinstance(part, BaseToolReturnPart):
        return replace(part, metadata=None, content=_strip_nested_content_metadata(part.content))
    if isinstance(part, CompactionPart):
        return replace(part, metadata=None)
    return part


def _exceeds_json_depth(raw: bytes, max_depth: int) -> bool:
    """Return `True` if JSON array/object nesting in `raw` exceeds `max_depth`."""
    in_string = False
    depth = 0
    for match in _JSON_TOKEN_RE.finditer(raw.decode('utf-8', errors='replace')):
        token = match.group()
        if token == '"':
            in_string = not in_string
        elif in_string:
            continue
        elif token in ('[', '{'):
            depth += 1
            if depth > max_depth:
                return True
        else:
            depth -= 1
    return False


def _project_message(message: ModelMessage) -> ModelMessage:
    if isinstance(message, ModelRequest):
        return replace(message, parts=[_strip_request_part_metadata(part) for part in message.parts], metadata=None)
    return replace(message, parts=[_strip_response_part_metadata(part) for part in message.parts], metadata=None)


def _dump_message_lines(messages: Sequence[ModelMessage]) -> bytes:
    return b',\n'.join(_MESSAGE_ADAPTER.dump_json(_project_message(message)) for message in messages)


def _dump_messages(messages: Sequence[ModelMessage]) -> bytes:
    cleaned = _strip_request_scoped_parts(messages)
    if not cleaned:  # pragma: no cover
        return b'[]\n'
    return b'[\n' + _dump_message_lines(cleaned) + b'\n]\n'


def _find_response_index(
    messages: Sequence[ModelMessage],
    turn_tool_call_ids: tuple[str, ...] | None,
) -> int | None:
    """Locate the current turn's `ModelResponse` by its tool-call IDs, surviving prior history rewrites."""
    if turn_tool_call_ids is not None:  # pragma: no branch
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if (
                isinstance(message, ModelResponse)
                and tuple(call.tool_call_id for call in message.tool_calls) == turn_tool_call_ids
            ):
                return index
    return None


def _pending_tool_turn_anchor(messages: Sequence[ModelMessage]) -> int | None:
    """If `messages` resumes right after a tool-call response (e.g. deferred tool or interruption), return its index."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, ModelResponse):
            return index if message.tool_calls else None
    return None


def _extract_tail(
    messages: Sequence[ModelMessage],
    turn_tool_call_ids: tuple[str, ...] | None,
    saved_len: int,
    *,
    anchor: int | None = None,
) -> tuple[list[ModelMessage], list[ModelMessage]]:
    """Split `messages` into `(trusted_prefix, current_turn_tail)`, surviving prior history rewrites."""
    resolved_anchor = anchor if anchor is not None else _find_response_index(messages, turn_tool_call_ids)
    if resolved_anchor is not None:  # pragma: no branch
        return _strip_request_scoped_parts(messages[:resolved_anchor]), _strip_request_scoped_parts(
            messages[resolved_anchor:]
        )
    return _strip_request_scoped_parts(messages[:saved_len]), _strip_request_scoped_parts(
        messages[saved_len:]
    )  # pragma: no cover


def _tool_return_ids(request: ModelRequest) -> set[str]:
    return {part.tool_call_id for part in request.parts if isinstance(part, ToolReturnPart)}


def _validate_request_returns(
    pending_calls: set[str] | None,
    remaining_calls: set[str],
    return_ids: set[str],
) -> tuple[str | None, bool]:
    """Validate `return_ids` against `pending_calls`, updating `remaining_calls` in O(len(return_ids)) time."""
    if not pending_calls:
        if return_ids:
            return f'tool return(s) without preceding tool call: {", ".join(sorted(return_ids))}', False
        return None, False
    if extra := return_ids - pending_calls:
        return f'unexpected tool return(s) without matching tool call: {", ".join(sorted(extra))}', False
    remaining_calls.difference_update(return_ids)
    return None, not remaining_calls


def _tool_call_ids(response: ModelResponse) -> set[str]:
    return {part.tool_call_id for part in response.parts if isinstance(part, ToolCallPart)}


def _unanswered_calls_error(remaining_calls: set[str], *, saw_request: bool) -> str:
    if saw_request:
        return f'missing tool return(s) for call id(s): {", ".join(sorted(remaining_calls))}'
    return 'unanswered tool call(s) before next assistant response'


def _validate_tool_pairs(messages: Sequence[ModelMessage]) -> str | None:
    """Ensure every `ToolCallPart` is answered in the following `ModelRequest`(s) and no return is orphaned."""
    pending_calls: set[str] | None = None
    remaining_calls: set[str] = set()
    saw_request = False
    for message in messages:
        if isinstance(message, ModelResponse):
            if pending_calls:
                return _unanswered_calls_error(remaining_calls, saw_request=saw_request)
            pending_calls = _tool_call_ids(message) or None
            remaining_calls = set(pending_calls) if pending_calls else set()
            saw_request = False
            continue
        saw_request = True
        problem, done = _validate_request_returns(pending_calls, remaining_calls, _tool_return_ids(message))
        if problem is not None:
            return problem
        if done:
            pending_calls = None
            remaining_calls.clear()
            saw_request = False
    if pending_calls:  # pragma: no cover
        return 'transcript ends with unanswered tool call(s)'
    return None


def _validate_edited_messages(edited: Sequence[ModelMessage], tail: Sequence[ModelMessage]) -> str | None:
    """Validate structural invariants on `edited + tail` before sending to the provider."""
    if any(not message.parts for message in edited):
        return 'each message must contain at least one part'
    combined = [*edited, *tail]
    if not combined:  # pragma: no cover
        return 'transcript must contain at least one message'
    if not isinstance(combined[0], ModelRequest):
        return 'transcript must start with a request message'
    return _validate_tool_pairs(combined)


def _split_inside_working_dir(workspace: Workspace, resolved: str, working_dir: str) -> tuple[str, tuple[str, ...]]:
    """Return `(anchor_dir, rel_parts)` for `resolved`: anchored at `working_dir` when inside it, else parent dir."""
    if is_inside_dir(workspace.paths, resolved, working_dir):
        norm_path = workspace.paths.normpath(resolved)
        norm_dir = workspace.paths.normpath(working_dir).rstrip(workspace.paths.sep)
        rel = norm_path[len(norm_dir) :].lstrip(workspace.paths.sep)
        return working_dir, tuple(part for part in rel.split(workspace.paths.sep) if part)
    return workspace.paths.dirname(resolved), (workspace.paths.basename(resolved),)


async def _ensure_no_symlink_path(
    workspace: Workspace,
    anchor: str,
    rel_parts: Sequence[str],
    resolved: str,
    label: str,
) -> None:
    """Refuse a transcript path whose leaf or any parent below `anchor` traverses a symbolic link."""
    real_anchor = await workspace.realpath(anchor)
    expected_real = workspace.paths.normpath(workspace.paths.join(real_anchor, *rel_parts))
    actual_real = await workspace.realpath(resolved)
    if workspace.paths.normcase(actual_real) != workspace.paths.normcase(expected_real):
        raise WorkspaceError(f'Transcript path {label!r} traverses or points to a symbolic link; refusing to use it.')


def _is_direct_local_workspace(workspace: Workspace) -> bool:
    """Whether `workspace` talks directly to `LocalWorkspaceBackend` without any wrapper or sandbox layer."""
    current: WorkspaceBackend = workspace
    while type(current) is Workspace:
        current = current._backend  # pyright: ignore[reportPrivateUsage]
    return isinstance(current, LocalWorkspaceBackend)


def _open_local_dir_nofollow(anchor: Path, parent_parts: Sequence[str], *, create: bool, label: str) -> int:
    """Walk `parent_parts` below `anchor` via `dir_fd` and `O_NOFOLLOW`, refusing symlinks at every step."""
    o_nofollow = getattr(os, 'O_NOFOLLOW', 0)
    o_directory = getattr(os, 'O_DIRECTORY', 0)
    dir_flags = os.O_RDONLY | o_nofollow | getattr(os, 'O_NONBLOCK', 0) | o_directory
    dir_fd = os.open(anchor, os.O_RDONLY | o_directory)
    try:
        for segment in parent_parts:
            if create:
                with suppress(FileExistsError):
                    os.mkdir(segment, dir_fd=dir_fd)
            try:
                next_fd = os.open(segment, dir_flags, dir_fd=dir_fd)
            except OSError as error:
                if error.errno in (errno.ELOOP, errno.ENOTDIR) and stat.S_ISLNK(
                    os.lstat(segment, dir_fd=dir_fd).st_mode
                ):
                    raise WorkspaceError(
                        f'Transcript path {label!r} traverses or points to a symbolic link; refusing to use it.'
                    ) from error
                raise
            os.close(dir_fd)
            dir_fd = next_fd
    except BaseException:
        os.close(dir_fd)
        raise
    return dir_fd


def _write_local_nofollow(anchor: Path, rel_parts: Sequence[str], data: bytes, label: str) -> None:
    """Write `data` below `anchor` via `dir_fd` and `O_NOFOLLOW` so no parent or leaf symlink can be followed."""
    o_nofollow = getattr(os, 'O_NOFOLLOW', 0)
    dir_fd = _open_local_dir_nofollow(anchor, rel_parts[:-1], create=True, label=label)
    try:
        file_fd = os.open(rel_parts[-1], os.O_WRONLY | os.O_CREAT | os.O_TRUNC | o_nofollow, 0o666, dir_fd=dir_fd)
    except OSError as error:
        if error.errno == errno.ELOOP:  # pragma: no branch
            raise WorkspaceError(
                f'Transcript path {label!r} traverses or points to a symbolic link; refusing to use it.'
            ) from error
        raise  # pragma: no cover
    finally:
        os.close(dir_fd)
    try:
        with os.fdopen(file_fd, 'wb') as handle:
            file_fd = -1
            handle.write(data)
    finally:
        if file_fd >= 0:  # pragma: no cover
            os.close(file_fd)


def _read_local_capped(
    anchor: Path, rel_parts: Sequence[str], max_bytes: int, label: str
) -> tuple[Literal['missing', 'oversized', 'ok'], bytes | None, int]:
    """Read at most `max_bytes` bytes below `anchor` via `dir_fd` and `O_NOFOLLOW` without buffering oversized files."""
    o_nofollow = getattr(os, 'O_NOFOLLOW', 0)
    try:
        dir_fd = _open_local_dir_nofollow(anchor, rel_parts[:-1], create=False, label=label)
        try:
            fd = os.open(rel_parts[-1], os.O_RDONLY | o_nofollow, dir_fd=dir_fd)
        finally:
            os.close(dir_fd)
    except FileNotFoundError:
        return 'missing', None, 0
    except OSError as error:
        if error.errno == errno.ELOOP:  # pragma: no branch
            raise WorkspaceError(
                f'Transcript path {label!r} traverses or points to a symbolic link; refusing to use it.'
            ) from error
        raise  # pragma: no cover
    try:
        st = os.fstat(fd)
        if st.st_size > max_bytes:
            return 'oversized', None, st.st_size
        with os.fdopen(fd, 'rb') as handle:
            fd = -1
            data = handle.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:  # pragma: no cover
        return 'oversized', None, len(data)
    return 'ok', data, len(data)


async def _write_transcript_bytes(
    workspace: Workspace,
    workspace_path: str,
    raw: bytes,
    label: str,
) -> None:
    """Write `raw` to `workspace_path`, using `dir_fd` + `O_NOFOLLOW` on unwrapped local workspaces."""
    working_dir = await workspace.working_dir()
    anchor, rel_parts = _split_inside_working_dir(workspace, workspace_path, working_dir)
    if _is_direct_local_workspace(workspace):
        if anchor != working_dir:
            await workspace.make_dir(anchor)
        await anyio.to_thread.run_sync(_write_local_nofollow, Path(anchor), rel_parts, raw, label)
    else:
        await _ensure_no_symlink_path(workspace, anchor, rel_parts, workspace_path, label)
        await workspace.make_dir(workspace.paths.dirname(workspace_path))
        await workspace.write_bytes(workspace_path, raw)


async def _read_transcript_bytes(
    workspace: Workspace,
    workspace_path: str,
    max_bytes: int,
) -> tuple[Literal['missing', 'oversized', 'ok'], bytes | None, int]:
    """Read `workspace_path` up to `max_bytes`, keeping direct OS I/O off wrapped workspaces."""
    if _is_direct_local_workspace(workspace):
        working_dir = await workspace.working_dir()
        anchor, rel_parts = _split_inside_working_dir(workspace, workspace_path, working_dir)
        return await anyio.to_thread.run_sync(_read_local_capped, Path(anchor), rel_parts, max_bytes, workspace_path)
    entry = await stat_or_none(workspace, workspace_path)
    if entry is None:
        return 'missing', None, 0
    if entry.size is not None and entry.size > max_bytes:
        return 'oversized', None, entry.size
    try:
        raw = await workspace.read_bytes(workspace_path)
    except FileNotFoundError:  # pragma: no cover
        return 'missing', None, 0
    if len(raw) > max_bytes:  # pragma: no cover
        return 'oversized', None, len(raw)
    return 'ok', raw, len(raw)


async def _prepare_transcript_path(
    workspace: Workspace,
    configured_path: str | None,
    conversation_id: str | None,
) -> str:
    """Resolve the workspace path for `transcript.json`, restricting default metadata paths on POSIX."""
    if configured_path is not None:
        return await workspace.resolve(configured_path)
    base = await metadata_dir(workspace, DEFAULT_TRANSCRIPT_SUBDIR)
    if conversation_id:
        segment = safe_segment(conversation_id)
        await restrict_metadata_dir(workspace, file=(DEFAULT_TRANSCRIPT_SUBDIR, segment, TRANSCRIPT_FILENAME))
        return workspace.paths.join(base, segment, TRANSCRIPT_FILENAME)
    await restrict_metadata_dir(workspace, file=(DEFAULT_TRANSCRIPT_SUBDIR, TRANSCRIPT_FILENAME))  # pragma: no cover
    return workspace.paths.join(base, TRANSCRIPT_FILENAME)  # pragma: no cover


def _with_revert_note(messages: Sequence[ModelMessage], display_path: str, error_text: str) -> list[ModelMessage]:
    note = FreehandTranscriptNotePart(
        content=OperatorText(
            f'The model API rejected your edited transcript at {display_path} ({error_text}); '
            'reverted to the previous transcript.'
        ),
        source=OperatorSource(),
        scope='request',
    )
    reverted = list(messages)
    if reverted and isinstance(reverted[-1], ModelRequest):
        reverted[-1] = replace(reverted[-1], parts=[*reverted[-1].parts, note])
    else:  # pragma: no cover
        reverted.append(ModelRequest(parts=[note]))
    return reverted


def _parse_edited_messages(raw: bytes) -> tuple[list[ModelMessage] | None, str | None, str | None]:
    """Check JSON depth and validate `raw` once via `ModelMessagesTypeAdapter`."""
    if _exceeds_json_depth(raw, _MAX_EDITED_JSON_DEPTH):
        return (
            None,
            'invalid_structure',
            f'edited transcript JSON nesting exceeds maximum depth ({_MAX_EDITED_JSON_DEPTH})',
        )
    try:
        return ModelMessagesTypeAdapter.validate_json(raw), None, None
    except ValidationError as error:
        return None, 'validation_error', error.errors()[0]['msg']


def _check_edited_bounds(edited: Sequence[ModelMessage], trusted_prefix: Sequence[ModelMessage]) -> str | None:
    """Reject edited transcripts that exceed message or part count caps relative to trusted history."""
    max_messages = max(_MAX_EDITED_MESSAGES, len(trusted_prefix))
    if len(edited) > max_messages:
        return f'edited transcript exceeds maximum message count ({len(edited)} > {max_messages})'
    max_parts = max(_MAX_EDITED_PARTS, sum(len(message.parts) for message in trusted_prefix))
    edited_parts = sum(len(message.parts) for message in edited)
    if edited_parts > max_parts:
        return f'edited transcript exceeds maximum part count ({edited_parts} > {max_parts})'
    return None


@dataclass
class EditableTranscript(AbstractCapability[AgentDepsT]):
    """Mirror conversation history to `transcript.json` in `ctx.workspace` and adopt model edits.

    Writes the current Pydantic AI message array before each request (when changed) and after a
    final response without tool calls. If the model modifies the file during a `shell` call, the
    edited array is parsed via `ModelMessagesTypeAdapter`, checked for structural/tool-pair
    validity, sanitized as untrusted history, and adopted with any current-turn messages appended
    after it. Invalid edits keep the previous history and explain why; API 400/422 rejections of
    an edited transcript revert to the snapshot taken before the edit and retry once.
    """

    telemetry_namespace = 'freehand'

    _: KW_ONLY
    transcript_path: str | None = None
    id: str | None = None

    # Only model-request hooks access this state (in workflow code under durable execution);
    # tools interact with the workspace file instead, so `tool_access='refuse'` keeps it out of tool payloads.
    _state: ClassVar[CapabilityState[_TranscriptState]] = CapabilityState(_TranscriptState)

    @durable_operation('write_transcript')
    async def _write_transcript_op(
        self,
        ctx: RunContext[AgentDepsT],
        messages: list[ModelMessage],
        configured_path: str | None,
        conversation_id: str | None,
        append_to_sha: str | None = None,
        append_base_bytes: int = 0,
    ) -> _TranscriptWriteResult | None:
        """Persist `messages` (or append newly added messages when `append_to_sha` matches) inside a durable unit."""
        workspace_path = await _prepare_transcript_path(ctx.workspace, configured_path, conversation_id)
        if append_to_sha is not None:
            status, existing, _ = await _read_transcript_bytes(ctx.workspace, workspace_path, append_base_bytes)
            if (
                status != 'ok'
                or existing is None
                or not existing.endswith(b'\n]\n')
                or _sha256(existing) != append_to_sha
            ):
                return None
            raw = existing[:-3] + b',\n' + _dump_message_lines(_strip_request_scoped_parts(messages)) + b'\n]\n'
        else:
            raw = _dump_messages(messages)
        await _write_transcript_bytes(ctx.workspace, workspace_path, raw, configured_path or workspace_path)
        return _TranscriptWriteResult(workspace_path=workspace_path, sha256=_sha256(raw), size_bytes=len(raw))

    @durable_operation('read_transcript')
    async def _read_transcript_op(
        self,
        ctx: RunContext[AgentDepsT],
        workspace_path: str,
        max_bytes: int,
        expected_sha: str,
    ) -> _TranscriptReadResult:
        """Read `transcript.json` up to `max_bytes`, returning bytes only when its hash differs from `expected_sha`."""
        status, raw, size_bytes = await _read_transcript_bytes(ctx.workspace, workspace_path, max_bytes)
        if status != 'ok' or raw is None:
            return _TranscriptReadResult(status=status, size_bytes=size_bytes)
        disk_sha = _sha256(raw)
        if disk_sha == expected_sha:
            return _TranscriptReadResult(status='unchanged', sha256=disk_sha, size_bytes=size_bytes)
        return _TranscriptReadResult(
            status='ok',
            data_b64=base64.b64encode(raw).decode('ascii'),
            sha256=disk_sha,
            size_bytes=size_bytes,
        )

    async def _persist_transcript(
        self,
        ctx: RunContext[AgentDepsT],
        state: _TranscriptState,
        messages: Sequence[ModelMessage],
    ) -> None:
        cleaned = _strip_request_scoped_parts(messages)
        written: _TranscriptWriteResult | None = None
        if (
            state.saved_sha is not None
            and state.synced_messages is not None
            and state.synced_part_counts is not None
            and len(cleaned) > len(state.synced_messages)
            and tuple(cleaned[: len(state.synced_messages)]) == state.synced_messages
            and tuple(len(msg.parts) for msg in cleaned[: len(state.synced_messages)]) == state.synced_part_counts
        ):
            written = await self._write_transcript_op(
                ctx,
                cleaned[len(state.synced_messages) :],
                self.transcript_path,
                ctx.conversation_id,
                append_to_sha=state.saved_sha,
                append_base_bytes=state.saved_bytes,
            )
        if written is None:
            written = await self._write_transcript_op(ctx, cleaned, self.transcript_path, ctx.conversation_id)
        assert written is not None
        state.workspace_path = written.workspace_path
        state.saved_sha = written.sha256
        state.synced_messages = tuple(cleaned)
        state.synced_part_counts = tuple(len(msg.parts) for msg in cleaned)
        state.saved_len = len(cleaned)
        state.saved_bytes = written.size_bytes

    def _reject_edit(
        self,
        ctx: RunContext[AgentDepsT],
        state: _TranscriptState,
        messages: list[ModelMessage],
        disk_sha: str,
        display_path: str,
        reason: str,
        detail: str,
    ) -> list[ModelMessage]:
        ctx.instrumentation.record_decision(
            'freehand transcript edit rejected',
            attributes={'pydantic_ai.freehand.reason': reason},
        )
        state.saved_sha = disk_sha
        state.pending_note = (
            f'Edited transcript at {display_path} could not be loaded ({detail}); kept previous transcript.'
        )
        return messages

    async def _adopt_edit(
        self,
        ctx: RunContext[AgentDepsT],
        state: _TranscriptState,
        messages: list[ModelMessage],
        raw: bytes,
        disk_sha: str,
        *,
        anchor: int | None = None,
        parsed: list[ModelMessage] | None = None,
    ) -> list[ModelMessage]:
        display_path = resolve_transcript_path(self.transcript_path, ctx.conversation_id)
        trusted_prefix, tail = _extract_tail(messages, state.turn_tool_call_ids, state.saved_len, anchor=anchor)
        if parsed is None:
            edited, reason, detail = _parse_edited_messages(raw)
            if edited is None:
                assert reason is not None and detail is not None
                return self._reject_edit(ctx, state, messages, disk_sha, display_path, reason, detail)
        else:
            edited = parsed
        if (bound_error := _check_edited_bounds(edited, trusted_prefix)) is not None:
            return self._reject_edit(ctx, state, messages, disk_sha, display_path, 'invalid_structure', bound_error)

        if (problem := _validate_edited_messages(edited, tail)) is not None:
            return self._reject_edit(ctx, state, messages, disk_sha, display_path, 'invalid_structure', problem)

        sanitized = _sanitize_edited_messages(edited, trusted_prefix)
        if (problem := _validate_edited_messages(sanitized, tail)) is not None:
            return self._reject_edit(ctx, state, messages, disk_sha, display_path, 'invalid_structure', problem)
        if not _loaded_capability_ids([*sanitized, *tail]) <= _loaded_capability_ids(messages):
            return self._reject_edit(
                ctx,
                state,
                messages,
                disk_sha,
                display_path,
                'capability_load_not_allowed',
                'workspace transcript edits cannot activate capabilities that were not already loaded',
            )

        before_len = state.saved_len
        before_bytes = state.saved_bytes
        combined = [*sanitized, *tail]
        assert isinstance(combined[0], ModelRequest)
        if missing_opening := _missing_opening_system_prompts(combined[0], _leading_system_prompts(trusted_prefix)):
            combined[0] = replace(combined[0], parts=[*missing_opening, *combined[0].parts])
        state.last_good = list(messages)
        state.edit_pending = True
        ctx.instrumentation.record_decision(
            'freehand transcript edited',
            attributes={
                'pydantic_ai.freehand.messages_before': before_len,
                'pydantic_ai.freehand.messages_after': len(sanitized),
                'pydantic_ai.freehand.tail_messages': len(tail),
                'pydantic_ai.freehand.bytes_before': before_bytes,
                'pydantic_ai.freehand.bytes_after': len(raw),
            },
        )
        await self._persist_transcript(ctx, state, combined)
        tail_note = f'; kept {len(tail)} current-turn message(s) after it' if tail else ''
        state.pending_note = f'Loaded edited transcript ({before_len} -> {len(sanitized)} messages{tail_note}).'
        return combined

    async def _try_adopt_pending_edit_on_resume(
        self,
        ctx: RunContext[AgentDepsT],
        state: _TranscriptState,
        messages: list[ModelMessage],
    ) -> list[ModelMessage] | None:
        """Adopt a pending workspace edit left when the previous run ended right after a tool turn."""
        anchor = _pending_tool_turn_anchor(messages)
        if anchor is None:
            return None
        candidate_path = await ctx.workspace.resolve(resolve_transcript_path(self.transcript_path, ctx.conversation_id))
        prefix = _strip_request_scoped_parts(messages[:anchor])
        prefix_bytes = _dump_messages(prefix)
        max_bytes = max(_MAX_EDITED_TRANSCRIPT_BYTES, len(prefix_bytes))
        read = await self._read_transcript_op(ctx, candidate_path, max_bytes, _sha256(prefix_bytes))
        if read.status == 'oversized':
            display_path = resolve_transcript_path(self.transcript_path, ctx.conversation_id)
            state.workspace_path = candidate_path
            state.saved_len = len(prefix)
            state.saved_bytes = len(prefix_bytes)
            return self._reject_edit(
                ctx,
                state,
                messages,
                f'oversized:{read.size_bytes}',
                display_path,
                'invalid_structure',
                f'edited transcript exceeds maximum size ({read.size_bytes} > {max_bytes} bytes)',
            )
        if read.data_b64 is None:
            return None
        assert read.sha256 is not None
        raw = base64.b64decode(read.data_b64)
        state.workspace_path = candidate_path
        state.saved_len = len(prefix)
        state.saved_bytes = len(prefix_bytes)
        on_disk, reason, detail = _parse_edited_messages(raw)
        if on_disk is None:
            assert reason is not None and detail is not None
            display_path = resolve_transcript_path(self.transcript_path, ctx.conversation_id)
            return self._reject_edit(ctx, state, messages, read.sha256, display_path, reason, detail)
        anchor_response = messages[anchor]
        assert isinstance(anchor_response, ModelResponse)
        anchor_call_ids = tuple(call.tool_call_id for call in anchor_response.tool_calls)
        if _find_response_index(on_disk, anchor_call_ids) is not None:
            return None
        return await self._adopt_edit(ctx, state, messages, raw, read.sha256, anchor=anchor, parsed=on_disk)

    async def process_history(
        self,
        ctx: RunContext[AgentDepsT],
        messages: list[ModelMessage],
    ) -> list[ModelMessage]:
        """Adopt model edits to `transcript.json`, or sync the current history to disk."""
        state = self._state(ctx)
        if state.saved_sha is not None and state.workspace_path is not None:
            max_bytes = max(_MAX_EDITED_TRANSCRIPT_BYTES, state.saved_bytes)
            read = await self._read_transcript_op(ctx, state.workspace_path, max_bytes, state.saved_sha)
            if read.status == 'oversized':
                display_path = resolve_transcript_path(self.transcript_path, ctx.conversation_id)
                return self._reject_edit(
                    ctx,
                    state,
                    messages,
                    f'oversized:{read.size_bytes}',
                    display_path,
                    'invalid_structure',
                    f'edited transcript exceeds maximum size ({read.size_bytes} > {max_bytes} bytes)',
                )
            if read.data_b64 is not None:
                assert read.sha256 is not None
                return await self._adopt_edit(ctx, state, messages, base64.b64decode(read.data_b64), read.sha256)
        elif (adopted := await self._try_adopt_pending_edit_on_resume(ctx, state, messages)) is not None:
            return adopted

        await self._persist_transcript(ctx, state, messages)
        return messages

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Enqueue any pending transcript edit notice on the upcoming request."""
        state = self._state(ctx)
        if (
            state.pending_note is not None
            and request_context.messages
            and isinstance(request_context.messages[-1], ModelRequest)
        ):
            ctx.enqueue(
                FreehandTranscriptNotePart(
                    content=OperatorText(state.pending_note),
                    source=OperatorSource(),
                    scope='request',
                )
            )
            state.pending_note = None
        return request_context

    async def on_model_request_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        error: Exception,
    ) -> ModelResponse:
        """Revert to the pre-edit transcript and retry once if the API rejects an edited transcript."""
        state = self._state(ctx)
        if (
            state.edit_pending
            and state.last_good is not None
            and isinstance(error, ModelHTTPError)
            and error.status_code in (400, 422)
        ):
            state.edit_pending = False
            state.reverted_error = error.message or str(error)
            ctx.instrumentation.record_decision(
                'freehand transcript reverted',
                attributes={'pydantic_ai.freehand.status_code': error.status_code},
            )
            raise RetryModelRequest() from error
        raise error

    async def prepare_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Restore the pre-edit snapshot on disk, in run history, and in the retried attempt after an API rejection."""
        state = self._state(ctx)
        if state.reverted_error is not None and state.last_good is not None:
            display_path = resolve_transcript_path(self.transcript_path, ctx.conversation_id)
            last_good = state.last_good
            reverted = _with_revert_note(last_good, display_path, state.reverted_error)
            ctx.messages[:] = last_good
            await self._persist_transcript(ctx, state, last_good)
            state.reverted_error = None
            state.last_good = None
            return replace(request_context, messages=reverted)
        return request_context

    async def after_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        """Confirm an edited transcript once accepted, record the turn anchor, and persist final responses."""
        state = self._state(ctx)
        state.edit_pending = False
        if response.tool_calls:
            state.turn_tool_call_ids = tuple(call.tool_call_id for call in response.tool_calls)
        else:
            state.turn_tool_call_ids = None
            await self._persist_transcript(ctx, state, [*ctx.messages, response])
        return response

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        """Sync `transcript.json` before tools run if compaction or a later `process_history` hook rewrote history."""
        state = self._state(ctx)
        if state.turn_tool_call_ids is None or state.checked_turn_ids == state.turn_tool_call_ids:
            return args
        state.checked_turn_ids = state.turn_tool_call_ids
        anchor = _find_response_index(ctx.messages, state.turn_tool_call_ids)
        if anchor is not None:  # pragma: no branch
            prefix = _strip_request_scoped_parts(ctx.messages[:anchor])
            if tuple(prefix) != state.synced_messages:
                await self._persist_transcript(ctx, state, prefix)
        return args
