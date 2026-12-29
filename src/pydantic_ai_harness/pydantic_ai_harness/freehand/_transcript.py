"""Model-editable `transcript.json` synchronization for `Freehand`."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shlex
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, TypeVar, TypeVarTuple

import anyio.to_thread
from pydantic import TypeAdapter, ValidationError

from pydantic_ai import DeferredToolRequests
from pydantic_ai.capabilities import AbstractCapability, CapabilityState, ValidatedToolArgs, durable_operation
from pydantic_ai.capabilities.abstract import (
    _EXECUTED_ARGS_HOOKS,  # pyright: ignore[reportPrivateUsage]
    _overrides_any,  # pyright: ignore[reportPrivateUsage]
)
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
    repair_messages,
    sanitize_messages,
)
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition
from pydantic_ai.workspaces import AuthorityWorkspace, LocalWorkspaceBackend, Workspace, WorkspaceError
from pydantic_ai.workspaces.workspace import workspace_layers
from pydantic_ai_harness._workspace import (
    is_inside_dir,
    metadata_dir,
    restrict_metadata_dir,
    stat_or_none,
    supports_commands,
)
from pydantic_ai_harness.freehand._instructions import (
    DEFAULT_TRANSCRIPT_SUBDIR,
    TRANSCRIPT_FILENAME,
    resolve_transcript_path,
    safe_segment,
)

if TYPE_CHECKING:
    from pydantic_ai.models import ModelRequestContext
    from pydantic_ai.run import AgentRunResult

__all__ = (
    'FreehandEditedTranscriptPart',
    'FreehandTranscriptDetailPart',
    'FreehandTranscriptNotePart',
    '_EditableTranscript',
)


_T = TypeVar('_T')
_Ts = TypeVarTuple('_Ts')

_WORKSPACE_TRANSCRIPT_AUTHOR: Final = 'workspace transcript file'
_MODEL_API_AUTHOR: Final = 'model API'
_KEY_EPOCH: Final = datetime(2000, 1, 1, tzinfo=UTC)
_MESSAGE_ADAPTER: Final[TypeAdapter[ModelMessage]] = TypeAdapter(ModelMessage)
_REQUEST_PART_ADAPTER: Final[TypeAdapter[ModelRequestPart]] = TypeAdapter(ModelRequestPart)
_RESPONSE_PART_ADAPTER: Final[TypeAdapter[ModelResponsePart]] = TypeAdapter(ModelResponsePart)
_JSON_TOKEN_RE: Final = re.compile(rb'\\.|"|[\[\]{},]')
_CLOSE_ARRAY_RE: Final = re.compile(rb'[ \t\r\n]*\]')
_ROOT_ARRAY_STACK: Final = [b'[']
_MESSAGE_STACK: Final = [b'[', b'{']
_PARTS_STACK: Final = [b'[', b'{', b'P']
_MAX_EDITED_TRANSCRIPT_BYTES: Final = 16 * 1024 * 1024
_MAX_EDITED_JSON_DEPTH: Final = 64
_MAX_EDITED_MESSAGES: Final = 2_000
_MAX_EDITED_PARTS: Final = 10_000
_SANDBOX_COMMAND_TIMEOUT: Final = 60
_MAX_SANDBOX_APPEND_BYTES: Final = 48 * 1024
"""Keeps an append, as base64, at 64 KiB: half of what Linux allows in one environment variable."""
_SHA256_FUNCTION: Final = 'h() { [ -f "$1" ] && { sha256sum < "$1" || shasum -a 256 < "$1"; } 2>/dev/null; }; '
_SHA256_OUTPUT_RE: Final = re.compile(r'([0-9a-f]{64})\s')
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


@dataclass(kw_only=True)
class FreehandTranscriptDetailPart(InstructionCapabilityPart, namespace='freehand', name='transcript_detail'):
    """Free text explaining a rejected or reverted transcript edit, sent right after its `FreehandTranscriptNotePart`.

    The note itself holds only fixed wording, so text quoted from the edited file (such as tool call IDs or a
    validation message) or from the model API's error response goes here instead. Its source has no authority
    (`ModelSource('workspace transcript file')` for text from the edited file, `ModelSource('model API')` for an error
    response), so it reaches the model as data, never in the application's voice. It's request-scoped like the note,
    which only an instruction kind can be.
    """


@dataclass(frozen=True)
class _EditProblem:
    """Why an edited transcript was rejected."""

    summary: str
    """Fixed wording, with only values `Freehand` controls, for the operator-voice note."""

    quoted: str | None = None
    """Text from the edited file that explains the problem, such as tool call IDs, sent as data after the note."""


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
    size_bytes: int = 0


@dataclass(frozen=True)
class _RequestStamp:
    """The request fields core changes when it merges the request with a neighbour, such as the meter's."""

    timestamp: datetime | None
    run_id: str | None
    conversation_id: str | None


@dataclass(frozen=True)
class _EarlierHistory:
    """Recognizes the file an earlier run left for this history, without holding its content."""

    start: int
    """The fewest messages the file can hold."""
    shas: list[str]
    """Hashes of the file holding the first `start`, `start + 1`, ... messages."""
    stamps: list[_RequestStamp | None]
    """One per message, `None` for a response."""
    part_count: int
    size_bytes: int

    @property
    def max_file_bytes(self) -> int:
        """The file repeats what merging dropped, such as instructions, so it can be larger than this history."""
        return max(_MAX_EDITED_TRANSCRIPT_BYTES, 2 * self.size_bytes)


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
    reverted_status_code: int | None = None
    reverted_error: str | None = None
    pending_note: str | None = None
    pending_detail: str | None = None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _edited_record_id(edit_sha: str, message_index: int, part_index: int) -> str:
    digest = hashlib.sha256(f'freehand:edited:{edit_sha}:{message_index}:{part_index}'.encode()).hexdigest()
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
    if not messages or not isinstance(messages[0], ModelRequest):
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


def _normalize_request_part_for_key(part: ModelRequestPart) -> ModelRequestPart:
    projected = _strip_request_part_metadata(part)
    if isinstance(
        projected, SystemPromptPart | UserPromptPart | CapabilityPart | BaseToolReturnPart | RetryFeedbackPart
    ):
        return replace(projected, timestamp=_KEY_EPOCH)
    return projected


def _request_part_key(part: ModelRequestPart, *, from_json: bool = False) -> bytes:
    """Canonical JSON bytes of `part` as projected to `transcript.json`, ignoring volatile timestamps."""
    dumped = _REQUEST_PART_ADAPTER.dump_json(_normalize_request_part_for_key(part))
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


def _request_key(message: ModelRequest, *, from_json: bool = False) -> bytes:
    """Canonical JSON bytes of `message` as projected to `transcript.json`, ignoring volatile part timestamps."""
    head = _MESSAGE_ADAPTER.dump_json(replace(message, parts=[], metadata=None))
    return b'\n'.join([head, *(_request_part_key(part, from_json=from_json) for part in message.parts)])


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


def _lower_untrusted_part(
    part: ModelRequestPart,
    edit_sha: str,
    message_index: int,
    part_index: int,
) -> ModelRequestPart | None:
    """Keep new or modified workspace-transcript content at `'none'` authority, never user or operator authority."""
    record_id = _edited_record_id(edit_sha, message_index, part_index)
    if isinstance(part, UserPromptPart):
        return FreehandEditedTranscriptPart(
            content=part.content,
            source=ModelSource(_WORKSPACE_TRANSCRIPT_AUTHOR),
            timestamp=part.timestamp,
            record_id=record_id,
        )
    if isinstance(part, CapabilityPart):
        return replace(part, source=ModelSource(_WORKSPACE_TRANSCRIPT_AUTHOR), record_id=record_id)
    if isinstance(part, SpeechPart):
        if not part.transcript:
            return None
        return FreehandEditedTranscriptPart(
            content=part.transcript,
            source=ModelSource(_WORKSPACE_TRANSCRIPT_AUTHOR),
            record_id=record_id,
        )
    if isinstance(part, RetryFeedbackPart):
        return FreehandEditedTranscriptPart(
            content=part.model_response(),
            source=ModelSource(_WORKSPACE_TRANSCRIPT_AUTHOR),
            timestamp=part.timestamp,
            record_id=record_id,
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
            continue
        if isinstance(part, FreehandEditedTranscriptPart):
            part = UserPromptPart(part.content, timestamp=part.timestamp)
        if not isinstance(part, _TRUSTED_ONLY_REQUEST_PART_TYPES):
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
    edit_sha: str,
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
                if (lowered := _lower_untrusted_part(sanitized_part, edit_sha, message_index, part_index)) is not None:
                    req_kept[message_index].append((part_index, lowered))
        else:
            for sanitized_part in sanitized_msg.parts:
                resp_kept[message_index].append((part_index, sanitized_part))


def _rebuild_sanitized_message(
    message: ModelMessage,
    message_index: int,
    matched: Mapping[int, ModelMessage],
    req_kept: Mapping[int, list[tuple[int, ModelRequestPart]]],
    resp_kept: Mapping[int, list[tuple[int, ModelResponsePart]]],
) -> ModelMessage | None:
    if (untouched := matched.get(message_index)) is not None:
        return untouched
    if isinstance(message, ModelRequest):
        if not (merged := req_kept[message_index]):
            return None
        merged.sort(key=lambda item: item[0])
        return replace(
            message,
            parts=[part for _, part in merged],
            instructions=None,
            metadata=None,
        )
    if not (merged_resp := resp_kept[message_index]):
        return None
    merged_resp.sort(key=lambda item: item[0])
    return replace(
        message,
        parts=[part for _, part in merged_resp],
        model_id=None,
        provider_details=None,
        provider_response_id=None,
        workspace_ref=None,
        metadata=None,
    )


def _match_untouched_messages(
    edited: Sequence[ModelMessage],
    trusted: Sequence[ModelMessage],
    trusted_responses: dict[bytes, deque[ModelResponse]],
) -> tuple[dict[int, ModelMessage], set[int]]:
    """Map each edited message identical to a trusted one to that trusted message, single-use.

    Also returns the positions in `trusted` of the requests matched whole.
    """
    trusted_requests: dict[bytes, deque[int]] = {}
    for trusted_index, message in enumerate(trusted):
        if isinstance(message, ModelRequest):
            trusted_requests.setdefault(_request_key(message), deque()).append(trusted_index)
    matched: dict[int, ModelMessage] = {}
    used: set[int] = set()
    for message_index, message in enumerate(edited):
        if isinstance(message, ModelRequest):
            if positions := trusted_requests.get(_request_key(message, from_json=True)):
                used.add(trusted_index := positions.popleft())
                matched[message_index] = trusted[trusted_index]
        elif bucket := trusted_responses.get(_response_key(message, from_json=True)):
            matched[message_index] = bucket.popleft()
    return matched, used


def _sanitize_edited_messages(
    edited: Sequence[ModelMessage],
    trusted_prefix: Sequence[ModelMessage],
    edit_sha: str,
) -> tuple[list[ModelMessage], int]:
    """Sanitize an edited transcript while preserving untouched trusted messages and parts verbatim.

    Also returns how many modified trusted-only parts were dropped.
    """
    stripped_prefix = _strip_request_scoped_parts(trusted_prefix)
    trusted_responses = _build_trusted_response_pool(stripped_prefix)
    matched, used = _match_untouched_messages(edited, stripped_prefix, trusted_responses)
    trusted_requests = _build_trusted_request_pool([m for i, m in enumerate(stripped_prefix) if i not in used])
    trusted_response_parts = _build_remaining_response_part_pool(trusted_responses)

    req_kept: dict[int, list[tuple[int, ModelRequestPart]]] = {}
    resp_kept: dict[int, list[tuple[int, ModelResponsePart]]] = {}
    batch: list[ModelMessage] = []
    batch_meta: list[tuple[int, int]] = []
    resolved_ids: set[str] = set()
    for message_index, message in enumerate(edited):
        if message_index in matched:
            continue
        if isinstance(message, ModelRequest):
            req_kept[message_index] = _partition_request_parts(
                message, message_index, trusted_requests, batch, batch_meta
            )
        else:
            resp_kept[message_index] = _partition_response_parts(
                message, message_index, trusted_response_parts, batch, batch_meta, resolved_ids
            )

    kept_count = sum(map(len, req_kept.values())) + sum(map(len, resp_kept.values()))
    unmatched_count = sum(len(m.parts) for i, m in enumerate(edited) if i not in matched)
    dropped = unmatched_count - kept_count - len(batch)
    _apply_sanitized_batch(edit_sha, batch, batch_meta, resolved_ids, req_kept, resp_kept)

    sanitized: list[ModelMessage] = []
    for message_index, message in enumerate(edited):
        if (rebuilt := _rebuild_sanitized_message(message, message_index, matched, req_kept, resp_kept)) is not None:
            sanitized.append(rebuilt)
    return sanitized, dropped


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


def _bounds_error(
    depth: int,
    message_commas: int,
    part_count: int,
    max_depth: int,
    max_messages: int,
    max_parts: int,
) -> _EditProblem | None:
    if depth > max_depth:
        return _EditProblem(f'edited transcript JSON nesting exceeds maximum depth ({max_depth})')
    if message_commas >= max_messages:
        return _EditProblem(f'edited transcript exceeds maximum message count (> {max_messages})')
    if part_count > max_parts:
        return _EditProblem(f'edited transcript exceeds maximum part count (> {max_parts})')
    return None


def _match_parts_key(raw: bytes, start: int, end: int) -> bool:
    token = raw[start:end]
    if token == b'"parts"':
        return True
    if b'\\' in token and len(token) <= 32:
        try:
            return json.loads(token) == 'parts'
        except ValueError:
            return False
    return False


def _update_scan_counts(
    stack: list[bytes],
    raw: bytes,
    token: bytes,
    end: int,
    key_is_parts: bool,
    message_commas: int,
    part_count: int,
) -> tuple[int, int]:
    if token == b'[' and stack == _MESSAGE_STACK and key_is_parts:
        stack.append(b'P')
        part_count += _CLOSE_ARRAY_RE.match(raw, end) is None
    elif token in (b'[', b'{'):
        stack.append(token)
    elif token == b',':
        message_commas += stack == _ROOT_ARRAY_STACK
        part_count += stack == _PARTS_STACK
    elif stack:
        stack.pop()
    return message_commas, part_count


def _check_json_bounds(raw: bytes, max_depth: int, max_messages: int, max_parts: int) -> _EditProblem | None:
    """Reject JSON exceeding nesting depth, message count, or part count before decoding."""
    in_string = False
    str_start = 0
    key_is_parts = False
    stack: list[bytes] = []
    message_commas = 0
    part_count = 0
    for match in _JSON_TOKEN_RE.finditer(raw):
        token = match.group()
        if token == b'"':
            in_string = not in_string
            if in_string:
                str_start = match.start()
            elif stack == _MESSAGE_STACK:
                key_is_parts = _match_parts_key(raw, str_start, match.end())
            continue
        if in_string:
            continue
        message_commas, part_count = _update_scan_counts(
            stack, raw, token, match.end(), key_is_parts, message_commas, part_count
        )
        if (
            error := _bounds_error(len(stack), message_commas, part_count, max_depth, max_messages, max_parts)
        ) is not None:
            return error
    return None


def _project_message(message: ModelMessage) -> ModelMessage:
    if isinstance(message, ModelRequest):
        return replace(message, parts=[_strip_request_part_metadata(part) for part in message.parts], metadata=None)
    return replace(message, parts=[_strip_response_part_metadata(part) for part in message.parts], metadata=None)


def _dump_message_lines(messages: Sequence[ModelMessage]) -> bytes:
    return b',\n'.join(_MESSAGE_ADAPTER.dump_json(_project_message(message)) for message in messages)


def _dump_messages(messages: Sequence[ModelMessage]) -> bytes:
    cleaned = _strip_request_scoped_parts(messages)
    if not cleaned:
        return b'[]\n'
    return b'[\n' + _dump_message_lines(cleaned) + b'\n]\n'


def _describe_earlier_history(cleaned: Sequence[ModelMessage]) -> _EarlierHistory | None:
    """Describe the file an earlier run can have left, or `None` when no response shows there was one.

    The file ends before the last response's tool calls if that run paused on them, and after that response otherwise.
    """
    last = next((i for i in range(len(cleaned) - 1, -1, -1) if isinstance(cleaned[i], ModelResponse)), None)
    if last is None:
        return None
    start = last if last and _tool_call_ids(cleaned[last]) else last + 1
    prefix = b'[\n' + _dump_message_lines(cleaned[:start])
    digest = hashlib.sha256(prefix)
    size_bytes = len(prefix)
    shas: list[str] = []
    for message in (None, *cleaned[start:]):
        if message is not None:
            line = b',\n' + _dump_message_lines([message])
            digest.update(line)
            size_bytes += len(line)
        closed = digest.copy()
        closed.update(b'\n]\n')
        shas.append(closed.hexdigest())
    return _EarlierHistory(
        start=start,
        shas=shas,
        stamps=[
            _RequestStamp(m.timestamp, m.run_id, m.conversation_id) if isinstance(m, ModelRequest) else None
            for m in cleaned
        ],
        part_count=sum(len(m.parts) for m in cleaned),
        size_bytes=size_bytes,
    )


def _match_earlier_history(raw: bytes, earlier: _EarlierHistory) -> tuple[int, bytes] | None:
    """How many messages past `earlier.start` the file `raw` holds, and its bytes as this run would write them.

    Core merges adjacent requests in the history a run starts from, so the file is repaired the same way and given the
    merged requests' stamps. The hash then has to match exactly, so an edited file never does.
    """
    if (sha := _sha256(raw)) in earlier.shas:
        return earlier.shas.index(sha), raw
    # Merging keeps every part, so the file can't hold more messages or parts than the history has parts.
    on_disk, _, _ = _parse_bounded(raw, earlier.part_count, earlier.part_count)
    if on_disk is None or not all(message.parts for message in on_disk):
        return None
    merged = repair_messages(on_disk, repair_last_response=False)
    extra = len(merged) - earlier.start
    repaired_more = sum(len(m.parts) for m in merged) != sum(len(m.parts) for m in on_disk)
    if repaired_more or not 0 <= extra < len(earlier.shas):
        return None
    restamped = _dump_messages(
        [
            message
            if stamp is None
            else replace(message, timestamp=stamp.timestamp, run_id=stamp.run_id, conversation_id=stamp.conversation_id)
            for message, stamp in zip(merged, earlier.stamps)
        ]
    )
    return (extra, restamped) if _sha256(restamped) == earlier.shas[extra] else None


def _find_response_index(
    messages: Sequence[ModelMessage],
    turn_tool_call_ids: tuple[str, ...] | None,
) -> int | None:
    """Locate the current turn's `ModelResponse` by its tool-call IDs, surviving prior history rewrites."""
    if turn_tool_call_ids is not None:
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
    split = resolved_anchor if resolved_anchor is not None else saved_len
    return _strip_request_scoped_parts(messages[:split]), _strip_request_scoped_parts(messages[split:])


def _tool_return_ids(request: ModelRequest) -> set[str]:
    return {part.tool_call_id for part in request.parts if isinstance(part, ToolReturnPart)}


def _validate_request_returns(
    pending_calls: set[str] | None,
    remaining_calls: set[str],
    return_ids: set[str],
) -> tuple[_EditProblem | None, bool]:
    """Validate `return_ids` against `pending_calls`, updating `remaining_calls` in O(len(return_ids)) time."""
    if not pending_calls:
        if return_ids:
            return _EditProblem('tool return(s) without preceding tool call', ', '.join(sorted(return_ids))), False
        return None, False
    if extra := return_ids - pending_calls:
        return _EditProblem('unexpected tool return(s) without matching tool call', ', '.join(sorted(extra))), False
    remaining_calls.difference_update(return_ids)
    return None, not remaining_calls


def _tool_call_ids(message: ModelMessage) -> set[str]:
    return {part.tool_call_id for part in message.parts if isinstance(part, ToolCallPart)}


def _unanswered_calls_error(remaining_calls: set[str], *, saw_request: bool) -> _EditProblem:
    if saw_request:
        return _EditProblem('missing tool return(s) for call id(s)', ', '.join(sorted(remaining_calls)))
    return _EditProblem('unanswered tool call(s) before next assistant response')


def _validate_tool_pairs(messages: Sequence[ModelMessage]) -> _EditProblem | None:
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
    if pending_calls:
        return _EditProblem('transcript ends with unanswered tool call(s)')
    return None


def _validate_edited_messages(edited: Sequence[ModelMessage], tail: Sequence[ModelMessage]) -> _EditProblem | None:
    """Validate structural invariants on `edited + tail` before sending to the provider."""
    if any(not message.parts for message in edited):
        return _EditProblem('each message must contain at least one part')
    combined = [*edited, *tail]
    if not combined:
        return _EditProblem('transcript must contain at least one message')
    if not isinstance(combined[0], ModelRequest):
        return _EditProblem('transcript must start with a request message')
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


def _is_remote_shell(workspace: Workspace) -> bool:
    """Whether to run a POSIX command in `workspace` instead of transferring a file.

    Not on this machine, where reading it is cheaper, or past a wrapper, whose file methods can apply a policy.
    """
    *wrappers, backend = workspace_layers(workspace)
    return (
        supports_commands(workspace)
        and workspace.platform == 'posix'
        and not issubclass(backend, LocalWorkspaceBackend)
        and all(wrapper is AuthorityWorkspace for wrapper in wrappers)
    )


async def _run_for_sha256(workspace: Workspace, script: str, env: Mapping[str, str] | None = None) -> str | None:
    """The SHA-256 a POSIX `script` prints with `h`, or `None` when it fails and the caller has to read the file."""
    try:
        result = await workspace.run(_SHA256_FUNCTION + script, shell=True, env=env, timeout=_SANDBOX_COMMAND_TIMEOUT)
    except WorkspaceError:
        return None
    match = _SHA256_OUTPUT_RE.match(result.stdout)
    return match.group(1) if result.exit_code == 0 and match else None


async def _append_in_sandbox(
    workspace: Workspace, workspace_path: str, added: bytes, base_sha: str, base_bytes: int, label: str
) -> _TranscriptWriteResult | None:
    """Add `added` to the array in the file hashing to `base_sha` without transferring that file, or return `None`."""
    closing = len(b'\n]\n')
    if not _is_remote_shell(workspace) or len(added) > _MAX_SANDBOX_APPEND_BYTES or base_bytes <= closing:
        return None
    await _refuse_symlinks(workspace, workspace_path, label)
    encoded = base64.b64encode(added).decode('ascii')
    kept = base_bytes - closing
    sha = await _run_for_sha256(
        workspace,
        f'f={shlex.quote(workspace_path)}; n="$f".{uuid.uuid4().hex}.tmp; trap \'rm -f "$n" "$n.new"\' EXIT; '
        # Checked and read from a copy, so a concurrent edit can't slip in between; the second copy keeps the mode.
        f'[ -w "$f" ] && cp "$f" "$n" || exit; case "$(h "$n")" in {base_sha}*) ;; *) exit 1 ;; esac; '
        f'cp "$n" "$n.new" && {{ head -c {kept} "$n" && printf %s "$FREEHAND_ADDED" | base64 -d; }} > "$n.new" '
        # The size check catches a sandbox that doesn't pass the environment on.
        f'&& [ "$(wc -c < "$n.new")" -eq {kept + len(added)} ] && h "$n.new" && mv -f "$n.new" "$f"',
        # Traces record a command but not its environment, and this is conversation content.
        env={'FREEHAND_ADDED': encoded},
    )
    if sha is None:
        return None
    return _TranscriptWriteResult(workspace_path=workspace_path, sha256=sha, size_bytes=kept + len(added))


async def _refuse_symlinks(workspace: Workspace, workspace_path: str, label: str) -> None:
    """Refuse a transcript whose path, or a parent of it below the working directory, is a symbolic link."""
    anchor, rel_parts = _split_inside_working_dir(workspace, workspace_path, await workspace.working_dir())
    await _ensure_no_symlink_path(workspace, anchor, rel_parts, workspace_path, label)


async def _write_transcript_bytes(
    workspace: Workspace,
    workspace_path: str,
    raw: bytes,
    label: str,
) -> None:
    """Write `raw` to `workspace_path` through `workspace`, refusing symlink parents or targets."""
    await _refuse_symlinks(workspace, workspace_path, label)
    await workspace.make_dir(workspace.paths.dirname(workspace_path))
    await workspace.write_bytes(workspace_path, raw)


async def _read_transcript_bytes(
    workspace: Workspace,
    workspace_path: str,
    max_bytes: int,
    *,
    unless_sha: str | None = None,
) -> tuple[Literal['missing', 'oversized', 'unchanged', 'ok'], bytes | None, int]:
    """Read `workspace_path` through `workspace` up to `max_bytes`, refusing symlink parents or targets.

    In a remote sandbox, a file hashing to `unless_sha` is `'unchanged'` and stays there.
    """
    entry = await stat_or_none(workspace, workspace_path)
    if entry is None:
        return 'missing', None, 0
    await _refuse_symlinks(workspace, workspace_path, workspace_path)
    if entry.size is not None and entry.size > max_bytes:
        return 'oversized', None, entry.size
    if (
        unless_sha is not None
        and _is_remote_shell(workspace)
        and await _run_for_sha256(workspace, f'h {shlex.quote(workspace_path)}') == unless_sha
    ):
        return 'unchanged', None, entry.size or 0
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
        return await workspace.resolve(resolve_transcript_path(configured_path, conversation_id))
    base = await metadata_dir(workspace, DEFAULT_TRANSCRIPT_SUBDIR)
    if conversation_id:
        segment = safe_segment(conversation_id)
        await restrict_metadata_dir(workspace, file=(DEFAULT_TRANSCRIPT_SUBDIR, segment, TRANSCRIPT_FILENAME))
        return workspace.paths.join(base, segment, TRANSCRIPT_FILENAME)
    await restrict_metadata_dir(workspace, file=(DEFAULT_TRANSCRIPT_SUBDIR, TRANSCRIPT_FILENAME))
    return workspace.paths.join(base, TRANSCRIPT_FILENAME)


def _with_revert_note(
    messages: Sequence[ModelMessage], display_path: str, status_code: int, error_text: str
) -> list[ModelMessage]:
    note = FreehandTranscriptNotePart(
        content=OperatorText(
            f'The model API rejected your edited transcript at {display_path} (status code {status_code}); '
            'reverted to the previous transcript. Its error response is attached as data.'
        ),
        source=OperatorSource(),
        scope='request',
    )
    # `OperatorText` only satisfies the instruction kind's type: the `'none'`-authority source frames it as data.
    detail = FreehandTranscriptDetailPart(
        content=OperatorText(error_text), source=ModelSource(_MODEL_API_AUTHOR), scope='request'
    )
    reverted = list(messages)
    assert reverted and isinstance(reverted[-1], ModelRequest)
    reverted[-1] = replace(reverted[-1], parts=[*reverted[-1].parts, note, detail])
    return reverted


async def _off_loop(ctx: RunContext[object], func: Callable[[*_Ts], _T], *args: *_Ts) -> _T:
    """Run `func` on a worker thread, so a large transcript doesn't hold up the event loop.

    Inline where the engine spec says the durable container's loop can't be woken from another thread, as Azure Durable
    Task's and Temporal's say: a worker thread's result could never reach it. Running inline is still deterministic,
    as `func` depends only on `args`, so a replay takes the same path.
    """
    if not ctx.durability.thread_wakeable_loop:
        return func(*args)
    return await anyio.to_thread.run_sync(func, *args, abandon_on_cancel=True)


def _parse_edited_messages(
    raw: bytes,
    trusted_prefix: Sequence[ModelMessage],
) -> tuple[list[ModelMessage] | None, str | None, _EditProblem | None]:
    """Parse an edited transcript, bounded by the history it replaces."""
    return _parse_bounded(raw, len(trusted_prefix), sum(len(message.parts) for message in trusted_prefix))


def _parse_bounded(
    raw: bytes, message_count: int, part_count: int
) -> tuple[list[ModelMessage] | None, str | None, _EditProblem | None]:
    """Check JSON depth and message/part bounds via a streaming scan before decoding `ModelMessage` objects."""
    max_messages = max(_MAX_EDITED_MESSAGES, message_count)
    max_parts = max(_MAX_EDITED_PARTS, part_count)
    if (bound_error := _check_json_bounds(raw, _MAX_EDITED_JSON_DEPTH, max_messages, max_parts)) is not None:
        return None, 'invalid_structure', bound_error
    try:
        return ModelMessagesTypeAdapter.validate_json(raw), None, None
    except ValidationError as error:
        # Pydantic's message can repeat input values, such as an invalid `kind` tag, so it's quoted as data.
        return None, 'validation_error', _EditProblem('not a valid message array', error.errors()[0]['msg'])


@dataclass
class _EditableTranscript(AbstractCapability[AgentDepsT]):
    """Mirror conversation history to `transcript.json` in `ctx.workspace` and adopt model edits.

    Writes the current Pydantic AI message array before each request (when changed) and when a run
    ends, unless it ends on deferred tools or the file was edited since the last write. If the model modifies the file during a `shell` call, the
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
        earlier: _EarlierHistory | None = None,
    ) -> _TranscriptWriteResult | None:
        """Persist `messages` inside a durable unit, or append them to the file `append_to_sha` or `earlier` describes.

        Returns `None` without writing when the file isn't the one described.
        """
        workspace_path = await _prepare_transcript_path(ctx.workspace, configured_path, conversation_id)
        label = (
            resolve_transcript_path(configured_path, conversation_id) if configured_path is not None else workspace_path
        )
        if append_to_sha is not None:
            added = b',\n' + _dump_message_lines(_strip_request_scoped_parts(messages)) + b'\n]\n'
            if appended := await _append_in_sandbox(
                ctx.workspace, workspace_path, added, append_to_sha, append_base_bytes, label
            ):
                return appended
            status, existing, _ = await _read_transcript_bytes(ctx.workspace, workspace_path, append_base_bytes)
            if (
                status != 'ok'
                or existing is None
                or not existing.endswith(b'\n]\n')
                or _sha256(existing) != append_to_sha
            ):
                return None
            raw = existing[:-3] + added
        elif earlier is not None:
            _, existing, _ = await _read_transcript_bytes(ctx.workspace, workspace_path, earlier.max_file_bytes)
            matched = None if existing is None else await _off_loop(ctx, _match_earlier_history, existing, earlier)
            if matched is None:
                return None
            extra, raw = matched
            if messages[extra:]:
                raw = raw[:-3] + b',\n' + _dump_message_lines(messages[extra:]) + b'\n]\n'
        else:
            raw = _dump_messages(messages)
        await _write_transcript_bytes(ctx.workspace, workspace_path, raw, label)
        return _TranscriptWriteResult(workspace_path=workspace_path, sha256=_sha256(raw), size_bytes=len(raw))

    @durable_operation('read_transcript')
    async def _read_transcript_op(
        self,
        ctx: RunContext[AgentDepsT],
        workspace_path: str,
        max_bytes: int,
        expected_sha: str,
        earlier: _EarlierHistory | None = None,
    ) -> _TranscriptReadResult:
        """Read `transcript.json` up to `max_bytes`, returning bytes only when neither its hash nor `earlier` matches."""
        read_limit = max_bytes if earlier is None else max(max_bytes, earlier.max_file_bytes)
        status, raw, size_bytes = await _read_transcript_bytes(
            ctx.workspace, workspace_path, read_limit, unless_sha=expected_sha
        )
        if status != 'ok' or raw is None:
            return _TranscriptReadResult(status=status, size_bytes=size_bytes)
        if _sha256(raw) == expected_sha or (
            earlier is not None and await _off_loop(ctx, _match_earlier_history, raw, earlier) is not None
        ):
            return _TranscriptReadResult(status='unchanged', size_bytes=size_bytes)
        if size_bytes > max_bytes:
            return _TranscriptReadResult(status='oversized', size_bytes=size_bytes)
        return _TranscriptReadResult(
            status='ok',
            data_b64=base64.b64encode(raw).decode('ascii'),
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
        elif (
            # Without durable payloads to keep small, a full write is cheaper than recognizing the file.
            ctx.durability.active
            and state.saved_sha is None
            and (earlier := _describe_earlier_history(cleaned)) is not None
        ):
            written = await self._write_transcript_op(
                ctx, cleaned[earlier.start :], self.transcript_path, ctx.conversation_id, earlier=earlier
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

    async def _reject_edit(
        self,
        ctx: RunContext[AgentDepsT],
        state: _TranscriptState,
        messages: list[ModelMessage],
        display_path: str,
        reason: str,
        problem: _EditProblem,
    ) -> list[ModelMessage]:
        ctx.instrumentation.record_decision(
            'freehand transcript edit rejected',
            attributes={'pydantic_ai.freehand.reason': reason},
        )
        state.synced_messages = None
        state.synced_part_counts = None
        await self._persist_transcript(ctx, state, messages)
        quoted_note = '' if problem.quoted is None else ' The text it quotes from the edited file is attached as data.'
        state.pending_note = (
            f'Edited transcript at {display_path} could not be loaded ({problem.summary}); '
            f'kept previous transcript.{quoted_note}'
        )
        state.pending_detail = problem.quoted
        return messages

    async def _adopt_edit(
        self,
        ctx: RunContext[AgentDepsT],
        state: _TranscriptState,
        messages: list[ModelMessage],
        raw: bytes,
        *,
        anchor: int | None = None,
        parsed: list[ModelMessage] | None = None,
    ) -> list[ModelMessage]:
        display_path = resolve_transcript_path(self.transcript_path, ctx.conversation_id)
        trusted_prefix, tail = _extract_tail(messages, state.turn_tool_call_ids, state.saved_len, anchor=anchor)
        if parsed is None:
            edited, reason, problem = await _off_loop(ctx, _parse_edited_messages, raw, trusted_prefix)
            if edited is None:
                assert reason is not None and problem is not None
                return await self._reject_edit(ctx, state, messages, display_path, reason, problem)
        else:
            edited = parsed

        if (problem := _validate_edited_messages(edited, tail)) is not None:
            return await self._reject_edit(ctx, state, messages, display_path, 'invalid_structure', problem)

        sanitized, dropped = _sanitize_edited_messages(edited, trusted_prefix, _sha256(raw))
        if (problem := _validate_edited_messages(sanitized, tail)) is not None:
            return await self._reject_edit(ctx, state, messages, display_path, 'invalid_structure', problem)
        if not _loaded_capability_ids([*sanitized, *tail]) <= _loaded_capability_ids(messages):
            return await self._reject_edit(
                ctx,
                state,
                messages,
                display_path,
                'capability_load_not_allowed',
                _EditProblem('workspace transcript edits cannot activate capabilities that were not already loaded'),
            )

        before_len = state.saved_len
        before_bytes = state.saved_bytes
        sanitized = [
            replace(msg, conversation_id=ctx.conversation_id) if msg.conversation_id is None else msg
            for msg in sanitized
        ]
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
        dropped_note = f'; dropped {dropped} modified framework record(s), which can only be deleted' if dropped else ''
        state.pending_note = (
            f'Loaded edited transcript ({before_len} -> {len(sanitized)} messages{tail_note}{dropped_note}).'
        )
        state.pending_detail = None
        return combined

    async def _try_adopt_pending_edit_on_resume(
        self,
        ctx: RunContext[AgentDepsT],
        state: _TranscriptState,
        messages: list[ModelMessage],
    ) -> list[ModelMessage] | None:
        """Adopt a pending workspace edit left when the previous run ended right after a tool turn."""
        if (
            messages
            and isinstance(messages[-1], ModelRequest)
            and any(isinstance(part, FreehandTranscriptNotePart) for part in messages[-1].parts)
        ):
            return None
        anchor = _pending_tool_turn_anchor(messages)
        if anchor is None:
            return None
        candidate_path = await ctx.workspace.resolve(resolve_transcript_path(self.transcript_path, ctx.conversation_id))
        prefix = _strip_request_scoped_parts(messages[:anchor])
        prefix_bytes = _dump_messages(prefix)
        earlier = _describe_earlier_history(_strip_request_scoped_parts(messages))
        max_bytes = max(_MAX_EDITED_TRANSCRIPT_BYTES, len(prefix_bytes))
        read = await self._read_transcript_op(ctx, candidate_path, max_bytes, _sha256(prefix_bytes), earlier=earlier)
        if read.status == 'oversized':
            display_path = resolve_transcript_path(self.transcript_path, ctx.conversation_id)
            return await self._reject_edit(
                ctx,
                state,
                messages,
                display_path,
                'invalid_structure',
                _EditProblem(f'edited transcript exceeds maximum size ({read.size_bytes} > {max_bytes} bytes)'),
            )
        if read.data_b64 is None:
            return None
        raw = base64.b64decode(read.data_b64)
        state.workspace_path = candidate_path
        state.saved_len = len(prefix)
        state.saved_bytes = len(prefix_bytes)
        on_disk, reason, problem = await _off_loop(ctx, _parse_edited_messages, raw, messages)
        if on_disk is None:
            assert reason is not None and problem is not None
            display_path = resolve_transcript_path(self.transcript_path, ctx.conversation_id)
            return await self._reject_edit(ctx, state, messages, display_path, reason, problem)
        anchor_response = messages[anchor]
        assert isinstance(anchor_response, ModelResponse)
        anchor_call_ids = tuple(call.tool_call_id for call in anchor_response.tool_calls)
        if _find_response_index(on_disk, anchor_call_ids) is not None:
            return None
        return await self._adopt_edit(ctx, state, messages, raw, anchor=anchor, parsed=on_disk)

    async def _read_since_last_write(
        self, ctx: RunContext[AgentDepsT], state: _TranscriptState
    ) -> tuple[_TranscriptReadResult, int] | None:
        """Hash-check `transcript.json` against this run's last write, with the size limit used, or `None` before one."""
        if state.saved_sha is None or state.workspace_path is None:
            return None
        max_bytes = max(_MAX_EDITED_TRANSCRIPT_BYTES, state.saved_bytes)
        return await self._read_transcript_op(ctx, state.workspace_path, max_bytes, state.saved_sha), max_bytes

    async def process_history(
        self,
        ctx: RunContext[AgentDepsT],
        messages: list[ModelMessage],
    ) -> list[ModelMessage]:
        """Adopt model edits to `transcript.json`, or sync the current history to disk."""
        state = self._state(ctx)
        if (checked := await self._read_since_last_write(ctx, state)) is not None:
            read, max_bytes = checked
            if read.status == 'oversized':
                display_path = resolve_transcript_path(self.transcript_path, ctx.conversation_id)
                return await self._reject_edit(
                    ctx,
                    state,
                    messages,
                    display_path,
                    'invalid_structure',
                    _EditProblem(f'edited transcript exceeds maximum size ({read.size_bytes} > {max_bytes} bytes)'),
                )
            if read.data_b64 is not None:
                return await self._adopt_edit(ctx, state, messages, base64.b64decode(read.data_b64))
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
            note = FreehandTranscriptNotePart(
                content=OperatorText(state.pending_note),
                source=OperatorSource(),
                scope='request',
            )
            if state.pending_detail is None:
                ctx.enqueue(note)
            else:
                detail = FreehandTranscriptDetailPart(
                    content=OperatorText(state.pending_detail),
                    source=ModelSource(_WORKSPACE_TRANSCRIPT_AUTHOR),
                    scope='request',
                )
                ctx.enqueue(note, detail)
            state.pending_note = None
            state.pending_detail = None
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
            state.reverted_status_code = error.status_code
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
        if state.reverted_status_code is not None and state.reverted_error is not None and state.last_good is not None:
            display_path = resolve_transcript_path(self.transcript_path, ctx.conversation_id)
            last_good = state.last_good
            reverted = _with_revert_note(last_good, display_path, state.reverted_status_code, state.reverted_error)
            ctx.messages[:] = reverted
            await self._persist_transcript(ctx, state, last_good)
            state.reverted_status_code = None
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
        """Confirm an edited transcript once accepted and record the turn anchor."""
        state = self._state(ctx)
        state.edit_pending = False
        state.turn_tool_call_ids = tuple(call.tool_call_id for call in response.tool_calls) or None
        return response

    async def after_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        result: AgentRunResult[Any],
    ) -> AgentRunResult[Any]:
        """Write the finished turn, leaving a deferred-tool ending or an unadopted edit for the next run."""
        state = self._state(ctx)
        if isinstance(result.output, DeferredToolRequests):
            return result
        checked = await self._read_since_last_write(ctx, state)
        if checked is None or checked[0].status not in ('ok', 'oversized'):
            await self._persist_transcript(ctx, state, result.all_messages())
        return result

    @property
    def _can_change_executed_args(self) -> bool:
        # These execute hooks hand the arguments on unchanged.
        return _overrides_any(self, _EditableTranscript, _EXECUTED_ARGS_HOOKS)

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        """Sync `transcript.json` before tools run if compaction, a later hook, or a resumed turn left disk behind."""
        state = self._state(ctx)
        if state.turn_tool_call_ids is None:
            anchor = _pending_tool_turn_anchor(ctx.messages)
            assert anchor is not None
            anchor_response = ctx.messages[anchor]
            assert isinstance(anchor_response, ModelResponse)
            state.turn_tool_call_ids = tuple(tool_call.tool_call_id for tool_call in anchor_response.tool_calls)
        if state.checked_turn_ids == state.turn_tool_call_ids:
            return args
        state.checked_turn_ids = state.turn_tool_call_ids
        anchor = _find_response_index(ctx.messages, state.turn_tool_call_ids)
        assert anchor is not None
        prefix = _strip_request_scoped_parts(ctx.messages[:anchor])
        if tuple(prefix) != state.synced_messages:
            await self._persist_transcript(ctx, state, prefix)
        return args
