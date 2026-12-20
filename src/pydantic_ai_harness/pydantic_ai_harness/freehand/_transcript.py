"""Model-editable `transcript.json` synchronization for `Freehand`."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, replace
from typing import TYPE_CHECKING, ClassVar

from pydantic import ValidationError

from pydantic_ai.capabilities import AbstractCapability, CapabilityState
from pydantic_ai.exceptions import ModelHTTPError, RetryModelRequest
from pydantic_ai.messages import (
    CapabilityPart,
    InstructionCapabilityPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    OperatorSource,
    OperatorText,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.workspaces import Workspace
from pydantic_ai_harness._workspace import metadata_dir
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


@dataclass
class _TranscriptState:
    """Per-run tracking for the workspace `transcript.json` file."""

    workspace_path: str | None = None
    saved_sha: str | None = None
    saved_len: int = 0
    saved_bytes: int = 0
    last_good: list[ModelMessage] | None = None
    edit_pending: bool = False
    reverted_error: str | None = None
    reverted_prefix_len: int | None = None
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
        if kept:  # pragma: no branch
            cleaned.append(replace(message, parts=kept) if len(kept) != len(message.parts) else message)
    return cleaned


def _dump_messages(messages: Sequence[ModelMessage]) -> bytes:
    return ModelMessagesTypeAdapter.dump_json(_strip_request_scoped_parts(messages), indent=2) + b'\n'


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


async def _ensure_transcript_path(
    workspace: Workspace,
    configured_path: str | None,
    conversation_id: str | None,
) -> str:
    """Resolve and prepare the workspace directory holding `transcript.json`, using workspace I/O only."""
    if configured_path is not None:
        resolved = await workspace.resolve(configured_path)
        await workspace.make_dir(workspace.paths.dirname(resolved))
        return resolved
    base = await metadata_dir(workspace, DEFAULT_TRANSCRIPT_SUBDIR)
    if conversation_id:
        directory = workspace.paths.join(base, safe_segment(conversation_id))
        await workspace.make_dir(directory)
        return workspace.paths.join(directory, TRANSCRIPT_FILENAME)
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
    validity, and adopted with any current-turn messages appended after it. Invalid edits keep
    the previous history and explain why; API 400/422 rejections of an edited transcript revert
    to the snapshot taken before the edit and retry once.
    """

    telemetry_namespace = 'freehand'

    _: KW_ONLY
    transcript_path: str | None = None

    # Only model-request hooks access this state (in workflow code under durable execution);
    # tools interact with the workspace file instead, so `tool_access='refuse'` keeps it out of tool payloads.
    _state: ClassVar[CapabilityState[_TranscriptState]] = CapabilityState(_TranscriptState)

    async def _write_transcript(
        self,
        ctx: RunContext[AgentDepsT],
        state: _TranscriptState,
        messages: Sequence[ModelMessage],
    ) -> None:
        if state.workspace_path is None:
            state.workspace_path = await _ensure_transcript_path(
                ctx.workspace, self.transcript_path, ctx.conversation_id
            )
        raw = _dump_messages(messages)
        await ctx.workspace.write_bytes(state.workspace_path, raw)
        state.saved_sha = _sha256(raw)
        state.saved_len = len(messages)
        state.saved_bytes = len(raw)

    async def _adopt_edit(
        self,
        ctx: RunContext[AgentDepsT],
        state: _TranscriptState,
        messages: list[ModelMessage],
        raw: bytes,
        disk_sha: str,
    ) -> list[ModelMessage]:
        display_path = resolve_transcript_path(self.transcript_path, ctx.conversation_id)
        tail = messages[state.saved_len :]
        try:
            edited = ModelMessagesTypeAdapter.validate_json(raw)
        except ValidationError as error:
            first_error = error.errors()[0]['msg']
            ctx.instrumentation.record_decision(
                'freehand transcript edit rejected',
                attributes={'pydantic_ai.freehand.reason': 'validation_error'},
            )
            state.saved_sha = disk_sha
            state.pending_note = (
                f'Edited transcript at {display_path} could not be loaded ({first_error}); kept previous transcript.'
            )
            return messages

        if (problem := _validate_edited_messages(edited, tail)) is not None:
            ctx.instrumentation.record_decision(
                'freehand transcript edit rejected',
                attributes={'pydantic_ai.freehand.reason': 'invalid_structure'},
            )
            state.saved_sha = disk_sha
            state.pending_note = (
                f'Edited transcript at {display_path} could not be loaded ({problem}); kept previous transcript.'
            )
            return messages

        before_len = state.saved_len
        before_bytes = state.saved_bytes
        combined = [*edited, *tail]
        state.last_good = list(messages)
        state.edit_pending = True
        state.reverted_prefix_len = None
        ctx.instrumentation.record_decision(
            'freehand transcript edited',
            attributes={
                'pydantic_ai.freehand.messages_before': before_len,
                'pydantic_ai.freehand.messages_after': len(edited),
                'pydantic_ai.freehand.tail_messages': len(tail),
                'pydantic_ai.freehand.bytes_before': before_bytes,
                'pydantic_ai.freehand.bytes_after': len(raw),
            },
        )
        await self._write_transcript(ctx, state, combined)
        tail_note = f'; kept {len(tail)} current-turn message(s) after it' if tail else ''
        state.pending_note = f'Loaded edited transcript ({before_len} -> {len(edited)} messages{tail_note}).'
        return combined

    async def process_history(
        self,
        ctx: RunContext[AgentDepsT],
        messages: list[ModelMessage],
    ) -> list[ModelMessage]:
        """Adopt model edits to `transcript.json`, or sync the current history to disk."""
        state = self._state(ctx)
        if state.reverted_prefix_len is not None and state.last_good is not None:
            messages = [*state.last_good, *messages[state.reverted_prefix_len :]]
            state.reverted_prefix_len = None
            state.last_good = None

        if state.saved_sha is not None and state.workspace_path is not None:
            raw = await _read_bytes_or_none(ctx.workspace, state.workspace_path)
            if raw is not None:
                disk_sha = _sha256(raw)
                if disk_sha != state.saved_sha:
                    return await self._adopt_edit(ctx, state, messages, raw, disk_sha)

        await self._write_transcript(ctx, state, messages)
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
            state.reverted_prefix_len = len(request_context.messages)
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
        """Restore the pre-edit snapshot on disk and in the retried attempt after an API rejection."""
        state = self._state(ctx)
        if state.reverted_error is not None and state.last_good is not None:
            display_path = resolve_transcript_path(self.transcript_path, ctx.conversation_id)
            reverted = _with_revert_note(state.last_good, display_path, state.reverted_error)
            await self._write_transcript(ctx, state, state.last_good)
            state.reverted_error = None
            return replace(request_context, messages=reverted)
        return request_context

    async def after_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        """Confirm an edited transcript once accepted, and persist final responses without tool calls."""
        state = self._state(ctx)
        state.edit_pending = False
        if not response.tool_calls:
            await self._write_transcript(ctx, state, [*ctx.messages, response])
        return response
