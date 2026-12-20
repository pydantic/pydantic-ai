"""Model-editable `transcript.json` synchronization for `Freehand`."""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import ValidationError

from pydantic_ai.capabilities import AbstractCapability, CapabilityState, ValidatedToolArgs, durable_operation
from pydantic_ai.exceptions import ModelHTTPError, RetryModelRequest
from pydantic_ai.messages import (
    BaseToolReturnPart,
    CapabilityPart,
    CompactionPart,
    DataCapabilityPart,
    InstructionCapabilityPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    OperatorSource,
    OperatorText,
    StatePart,
    StructuredContent,
    SystemPromptPart,
    TextContent,
    ToolCallPart,
    ToolReturnPart,
    UnknownCapabilityPart,
    UserPromptPart,
    sanitize_messages,
)
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition
from pydantic_ai.workspaces import Workspace
from pydantic_ai_harness._workspace import metadata_dir, restrict_metadata_dir
from pydantic_ai_harness.freehand._instructions import (
    DEFAULT_TRANSCRIPT_SUBDIR,
    TRANSCRIPT_FILENAME,
    resolve_transcript_path,
    safe_segment,
)

if TYPE_CHECKING:
    from pydantic_ai.models import ModelRequestContext


@dataclass(kw_only=True)
class FreehandTranscriptNotePart(InstructionCapabilityPart, namespace='freehand', name='transcript_note'):
    """The request-scoped status note `Freehand` enqueues after loading, rejecting, or reverting a transcript edit."""


@dataclass(frozen=True)
class _TranscriptWriteResult:
    """Recorded outcome of writing `transcript.json`, so durable replays keep the exact path and hash."""

    workspace_path: str
    sha256: str
    size_bytes: int


@dataclass
class _TranscriptState:
    """Per-run tracking for the workspace `transcript.json` file."""

    workspace_path: str | None = None
    saved_sha: str | None = None
    synced_sha: str | None = None
    saved_len: int = 0
    saved_bytes: int = 0
    turn_tool_call_ids: tuple[str, ...] | None = None
    last_good: list[ModelMessage] | None = None
    edit_pending: bool = False
    reverted_error: str | None = None
    pending_note: str | None = None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def _strip_trusted_system_prompts(
    edited: list[ModelMessage],
    trusted: Sequence[SystemPromptPart],
) -> tuple[list[ModelMessage], bool]:
    """Remove exact copies of the run's trusted opening `SystemPromptPart`s before untrusted sanitization.

    Unchanged server-authored system prompts are restored from trusted history after `sanitize_messages`, so
    removing their exact copies avoids lowering them into duplicate user-level data while still letting
    `sanitize_messages` lower any forged or modified `SystemPromptPart`. Returns `(to_sanitize, opening_only_trusted)`
    where `opening_only_trusted` is `True` when removing the trusted copies emptied `edited[0]`.
    """
    if not trusted or not edited or not isinstance(edited[0], ModelRequest):
        return edited, False
    trusted_keys = {(part.content, part.dynamic_ref) for part in trusted}
    remaining = [
        part
        for part in edited[0].parts
        if not (isinstance(part, SystemPromptPart) and (part.content, part.dynamic_ref) in trusted_keys)
    ]
    if len(remaining) == len(edited[0].parts):
        return edited, False
    if not remaining:
        return edited[1:], True
    return [replace(edited[0], parts=remaining), *edited[1:]], False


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


def _dump_messages(messages: Sequence[ModelMessage]) -> bytes:
    projected: list[ModelMessage] = []
    for message in _strip_request_scoped_parts(messages):
        if isinstance(message, ModelRequest):
            projected.append(
                replace(message, parts=[_strip_request_part_metadata(part) for part in message.parts], metadata=None)
            )
        else:
            projected.append(
                replace(message, parts=[_strip_response_part_metadata(part) for part in message.parts], metadata=None)
            )
    return ModelMessagesTypeAdapter.dump_json(projected, indent=2) + b'\n'


def _find_response_index(
    messages: Sequence[ModelMessage],
    turn_tool_call_ids: tuple[str, ...] | None,
) -> int | None:
    """Locate the current turn's `ModelResponse` by its tool-call IDs, surviving prior history rewrites."""
    if turn_tool_call_ids is not None:  # pragma: no branch
        for index in range(len(messages) - 1, -1, -1):  # pragma: no branch
            message = messages[index]
            if (
                isinstance(message, ModelResponse)
                and tuple(call.tool_call_id for call in message.tool_calls) == turn_tool_call_ids
            ):
                return index
    return None  # pragma: no cover


def _extract_tail(
    messages: Sequence[ModelMessage],
    turn_tool_call_ids: tuple[str, ...] | None,
    saved_len: int,
) -> list[ModelMessage]:
    """Extract the current-turn messages after the last persisted prefix, surviving history rewrites."""
    anchor = _find_response_index(messages, turn_tool_call_ids)
    if anchor is not None:  # pragma: no branch
        return _strip_request_scoped_parts(messages[anchor:])
    return _strip_request_scoped_parts(messages[saved_len:])  # pragma: no cover


def _tool_return_ids(request: ModelRequest) -> set[str]:
    return {part.tool_call_id for part in request.parts if isinstance(part, ToolReturnPart)}


def _validate_request_returns(pending_calls: set[str] | None, return_ids: set[str]) -> str | None:
    if pending_calls:
        if missing := pending_calls - return_ids:
            return f'missing tool return(s) for call id(s): {", ".join(sorted(missing))}'
        if extra := return_ids - pending_calls:
            return f'unexpected tool return(s) without matching tool call: {", ".join(sorted(extra))}'
        return None
    if return_ids:
        return f'tool return(s) without preceding tool call: {", ".join(sorted(return_ids))}'
    return None


def _validate_tool_pairs(messages: Sequence[ModelMessage]) -> str | None:
    """Ensure every `ToolCallPart` is answered in the immediately following `ModelRequest` and no return is orphaned."""
    pending_calls: set[str] | None = None
    for message in messages:
        if isinstance(message, ModelResponse):
            if pending_calls:
                return 'unanswered tool call(s) before next assistant response'
            call_ids = {part.tool_call_id for part in message.parts if isinstance(part, ToolCallPart)}
            pending_calls = call_ids or None
            continue
        if problem := _validate_request_returns(pending_calls, _tool_return_ids(message)):
            return problem
        pending_calls = None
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


async def _prepare_transcript_path(
    workspace: Workspace,
    configured_path: str | None,
    conversation_id: str | None,
) -> str:
    """Resolve and prepare the directory holding `transcript.json`, restricting default paths on POSIX."""
    if configured_path is not None:
        resolved = await workspace.resolve(configured_path)
        await workspace.make_dir(workspace.paths.dirname(resolved))
        return resolved
    base = await metadata_dir(workspace, DEFAULT_TRANSCRIPT_SUBDIR)
    if conversation_id:
        segment = safe_segment(conversation_id)
        await restrict_metadata_dir(workspace, file=(DEFAULT_TRANSCRIPT_SUBDIR, segment, TRANSCRIPT_FILENAME))
        directory = workspace.paths.join(base, segment)
        await workspace.make_dir(directory)
        return workspace.paths.join(directory, TRANSCRIPT_FILENAME)
    await restrict_metadata_dir(workspace, file=(DEFAULT_TRANSCRIPT_SUBDIR, TRANSCRIPT_FILENAME))  # pragma: no cover
    return workspace.paths.join(base, TRANSCRIPT_FILENAME)  # pragma: no cover


async def _read_bytes_or_none(workspace: Workspace, path: str) -> bytes | None:
    try:
        return await workspace.read_bytes(path)
    except FileNotFoundError:
        return None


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
    ) -> _TranscriptWriteResult:
        """Persist `messages` to `transcript.json` inside a durable unit so replays reuse the exact hash."""
        workspace_path = await _prepare_transcript_path(ctx.workspace, configured_path, conversation_id)
        raw = _dump_messages(messages)
        await ctx.workspace.write_bytes(workspace_path, raw)
        return _TranscriptWriteResult(workspace_path=workspace_path, sha256=_sha256(raw), size_bytes=len(raw))

    @durable_operation('read_transcript')
    async def _read_transcript_op(self, ctx: RunContext[AgentDepsT], workspace_path: str) -> str | None:
        """Read `transcript.json` as base64 inside a durable unit so replays observe the same file bytes."""
        raw = await _read_bytes_or_none(ctx.workspace, workspace_path)
        return None if raw is None else base64.b64encode(raw).decode('ascii')

    async def _persist_transcript(
        self,
        ctx: RunContext[AgentDepsT],
        state: _TranscriptState,
        messages: Sequence[ModelMessage],
    ) -> None:
        cleaned = _strip_request_scoped_parts(messages)
        written = await self._write_transcript_op(ctx, cleaned, self.transcript_path, ctx.conversation_id)
        state.workspace_path = written.workspace_path
        state.saved_sha = written.sha256
        state.synced_sha = _sha256(_dump_messages(cleaned))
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
    ) -> list[ModelMessage]:
        display_path = resolve_transcript_path(self.transcript_path, ctx.conversation_id)
        tail = _extract_tail(messages, state.turn_tool_call_ids, state.saved_len)
        try:
            edited = ModelMessagesTypeAdapter.validate_json(raw)
        except ValidationError as error:
            return self._reject_edit(
                ctx, state, messages, disk_sha, display_path, 'validation_error', error.errors()[0]['msg']
            )

        if (problem := _validate_edited_messages(edited, tail)) is not None:
            return self._reject_edit(ctx, state, messages, disk_sha, display_path, 'invalid_structure', problem)

        trusted_system_prompts = _leading_system_prompts(messages)
        to_sanitize, opening_only_trusted = _strip_trusted_system_prompts(edited, trusted_system_prompts)
        sanitized = sanitize_messages(
            to_sanitize,
            max_authority='user',
            strip_instructions=True,
            strip_compaction_parts=False,
            allowed_file_url_schemes=('http', 'https'),
            allowed_file_url_force_download=(),
            allow_uploaded_files=False,
            strip_workspace_refs=True,
            strip_provider_part_state=True,
        )
        sanitized = [
            replace(message, provider_details=None, provider_response_id=None)
            if isinstance(message, ModelResponse)
            else message
            for message in sanitized
        ]
        if opening_only_trusted:
            sanitized = [ModelRequest(parts=list(trusted_system_prompts)), *sanitized]
        if (problem := _validate_edited_messages(sanitized, tail)) is not None:
            return self._reject_edit(ctx, state, messages, disk_sha, display_path, 'invalid_structure', problem)

        before_len = state.saved_len
        before_bytes = state.saved_bytes
        combined = [*sanitized, *tail]
        if trusted_system_prompts and not opening_only_trusted:
            assert isinstance(combined[0], ModelRequest)
            combined[0] = replace(combined[0], parts=[*trusted_system_prompts, *combined[0].parts])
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

    async def process_history(
        self,
        ctx: RunContext[AgentDepsT],
        messages: list[ModelMessage],
    ) -> list[ModelMessage]:
        """Adopt model edits to `transcript.json`, or sync the current history to disk."""
        state = self._state(ctx)
        if state.saved_sha is not None and state.workspace_path is not None:
            encoded = await self._read_transcript_op(ctx, state.workspace_path)
            if encoded is not None:
                raw = base64.b64decode(encoded)
                disk_sha = _sha256(raw)
                if disk_sha != state.saved_sha:
                    return await self._adopt_edit(ctx, state, messages, raw, disk_sha)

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
        anchor = _find_response_index(ctx.messages, state.turn_tool_call_ids)
        if anchor is not None:  # pragma: no branch
            prefix = ctx.messages[:anchor]
            if _sha256(_dump_messages(prefix)) != state.synced_sha:
                await self._persist_transcript(ctx, state, prefix)
        return args
