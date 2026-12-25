"""Vercel AI event stream implementation."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Literal

from pydantic_core import to_json

from ...exceptions import ContentFilterError, RunCancelled, RunTimedOut
from ...messages import (
    ERROR_OUTCOMES,
    CapabilityLoadDeltaEvent,
    CompactionPart,
    CustomEvent,
    EnqueuedMessagesEvent,
    FilePart,
    FinishReason as PydanticFinishReason,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelResponseRejectedEvent,
    ModelSettingsDeltaEvent,
    NativeToolCallPart,
    NativeToolReturnPart,
    OutputToolCallEvent,
    OutputToolResultEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolAvailabilityDeltaEvent,
    ToolCallEvent,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturnPart,
)
from ...output import OutputDataT
from ...run import AgentRunResultEvent
from ...tools import AgentDepsT, DeferredToolRequests
from .. import UIEventStream
from .._adapter import (
    capability_load_delta_payload,
    compaction_payload,
    enqueued_messages_for_client,
    model_response_rejected_payload,
    model_settings_delta_payload,
    tool_availability_delta_payload,
)
from .._utils import TOOL_INTERRUPTED_BY_ERROR, client_error_text, client_tool_return, return_ui_visibility
from ._utils import (
    CAPABILITY_LOAD_DELTA_DATA_TYPE,
    COMPACTION_DATA_TYPE,
    ENQUEUED_MESSAGES_DATA_TYPE,
    MODEL_RESPONSE_REJECTED_DATA_TYPE,
    MODEL_SETTINGS_DELTA_DATA_TYPE,
    TOOL_AVAILABILITY_DELTA_DATA_TYPE,
    DataCarryingChunk,
    dump_message_metadata,
    dump_provider_metadata,
    dump_text_metadata,
    iter_citation_source_chunks,
    iter_metadata_chunks,
    merged_text_citations,
    tool_return_output,
)
from .request_types import RequestData
from .response_types import (
    AbortChunk,
    BaseChunk,
    DataChunk,
    DoneChunk,
    ErrorChunk,
    FileChunk,
    FinishChunk,
    FinishReason,
    FinishStepChunk,
    MessageMetadataChunk,
    ReasoningDeltaChunk,
    ReasoningEndChunk,
    ReasoningStartChunk,
    StartChunk,
    StartStepChunk,
    TextDeltaChunk,
    TextEndChunk,
    TextStartChunk,
    ToolApprovalRequestChunk,
    ToolInputAvailableChunk,
    ToolInputDeltaChunk,
    ToolInputErrorChunk,
    ToolInputStartChunk,
    ToolOutputAvailableChunk,
    ToolOutputDeniedChunk,
    ToolOutputErrorChunk,
)

# Map Pydantic AI finish reasons to Vercel AI format
_FINISH_REASON_MAP: dict[PydanticFinishReason, FinishReason] = {
    'stop': 'stop',
    'length': 'length',
    'content_filter': 'content-filter',
    'tool_call': 'tool-calls',
    'error': 'error',
}

__all__ = ['VercelAIEventStream']

# See https://ai-sdk.dev/docs/ai-sdk-ui/stream-protocol#data-stream-protocol
VERCEL_AI_DSP_HEADERS = {'x-vercel-ai-ui-message-stream': 'v1'}


def _json_dumps(obj: Any) -> str:
    """Dump an object to JSON string."""
    return to_json(obj).decode('utf-8')


@dataclass
class VercelAIEventStream(UIEventStream[RequestData, BaseChunk, AgentDepsT, OutputDataT]):
    """UI event stream transformer for the Vercel AI protocol."""

    _: KW_ONLY
    sdk_version: Literal[5, 6, 7] = 5
    """Vercel AI SDK version to target. Setting to 6 enables tool approval streaming; 7 emits the
    same wire as 6 (v7's data-stream protocol equals v6's)."""
    server_message_id: str | None = None
    """Optional server-generated message ID to include in the `StartChunk`."""
    manage_system_prompt: Literal['server', 'client'] = 'server'
    """Who owns the system prompt, as [`UIAdapter.manage_system_prompt`][pydantic_ai.ui.UIAdapter.manage_system_prompt].

    With `'server'`, `SystemPromptPart`s delivered by [`ctx.enqueue()`][pydantic_ai.tools.RunContext.enqueue]
    are left out of the enqueued messages sent to the frontend.
    """

    _step_started: bool = False
    _finish_reason: FinishReason = None
    _invalidated_tool_calls: dict[str, ToolCallPart] = field(default_factory=dict[str, ToolCallPart])
    """Calls whose `tool-input-available` chunk was suppressed because validation failed.

    Keyed by tool call ID; the part carries the raw args and provider metadata that the
    later `tool-input-error` chunk needs to mirror what the suppressed `tool-input-available`
    would have shown. The entry is popped by `_handle_tool_result` when the matching retry
    result arrives, so `tool-input-error` is emitted there instead of `tool-output-error`.
    """
    _streamed_call_parts: dict[str, ToolCallPart] = field(default_factory=dict[str, ToolCallPart])
    """Tool call parts seen at `PartEndEvent` time, kept until `_handle_tool_call` takes over.

    Used by `_handle_tool_result` to backfill `tool-input-available` if the agent raises
    before the call event fires (e.g. output-tool `UnexpectedModelBehavior` with no prior
    `final_result`, where `_agent_graph.py` raises without yielding `OutputToolCallEvent`).
    Without the backfill, both v5 and v6 frontends would transition `input-streaming` ->
    `output-error` with no input announcement in between.
    """

    _text_parts: list[TextPart] = field(default_factory=list[TextPart])
    """Text parts streamed so far into the current UI text part."""
    _source_urls: set[str] = field(default_factory=set[str])
    """Web source URLs already emitted as `source-url` chunks, so each source is listed once per message."""

    @property
    def response_headers(self) -> Mapping[str, str] | None:
        return VERCEL_AI_DSP_HEADERS

    def encode_event(self, event: BaseChunk) -> str:
        return f'data: {event.encode(self.sdk_version)}\n\n'

    async def before_stream(self) -> AsyncIterator[BaseChunk]:
        yield StartChunk(message_id=self.server_message_id)

    async def before_response(self) -> AsyncIterator[BaseChunk]:
        if self._step_started:
            yield FinishStepChunk()

        self._step_started = True
        yield StartStepChunk()

    async def after_stream(self) -> AsyncIterator[BaseChunk]:
        yield FinishStepChunk()

        if self.cancelled is None:
            yield FinishChunk(finish_reason=self._finish_reason)
        yield DoneChunk()

    async def handle_run_result(self, event: AgentRunResultEvent) -> AsyncIterator[BaseChunk]:
        pydantic_reason = event.result.response.finish_reason
        if pydantic_reason:
            self._finish_reason = _FINISH_REASON_MAP.get(pydantic_reason, 'other')

        # The AI SDK *merges* `messageMetadata` into `message.metadata` rather than replacing it.
        # Emitting exactly one metadata chunk per run (and none at `start`) keeps merge equivalent
        # to assignment; adding a `start`-time or mid-stream chunk would need the merge revisited.
        # Request-side messages have no analogous chunk — frontends that rebuild history purely
        # from streamed chunks see timestamps only on assistant responses, whereas `dump_messages`
        # populates both sides.
        yield MessageMetadataChunk(message_metadata=dump_message_metadata(event.result.response))

        # Emit tool approval requests for deferred approvals (only when sdk_version >= 6)
        output = event.result.output
        if self.sdk_version >= 6 and isinstance(output, DeferredToolRequests):
            for tool_call in output.approvals:
                yield ToolApprovalRequestChunk(
                    approval_id=tool_call.tool_call_id,
                    tool_call_id=tool_call.tool_call_id,
                )
            return
        return
        yield

    async def on_error(self, error: Exception) -> AsyncIterator[BaseChunk]:
        # Announce any tool call whose args were streamed but never made available: `tool-input-available`
        # normally fires at the call/result event, but a mid-stream error aborts the run before either,
        # leaving the client stuck in `input-streaming`. The base class synthesizes the open part's
        # `PartEndEvent` on error, which `handle_tool_call_end` stashes here, so flush whatever remains.
        # On SDK v6+ the call is closed with `tool-input-error` instead, as the run discarded it:
        # `tool-input-available` would have the client run it through `onToolCall`. Its error text is
        # the synthetic closeout result, under the same visibility as the base class's closeout: nothing
        # is sent when that result is hidden, e.g. a `'private'` call took over the call's id.
        # A cancelled run whose `on_cancel` raised stopped these calls rather than failing them, so they're left as
        # `on_cancelled` leaves them.
        for part in () if self._on_cancel_failed else self._streamed_call_parts.values():
            if self.sdk_version < 6:
                yield self._tool_input_available_chunk(part)
                continue
            closeout = ToolReturnPart(
                tool_name=part.tool_name,
                content=TOOL_INTERRUPTED_BY_ERROR,
                tool_call_id=part.tool_call_id,
                outcome='failed',
            )
            visibility = return_ui_visibility(closeout, self._call_ui_visibilities, self.default_ui_visibility)
            client_closeout = client_tool_return(closeout, visibility)
            if client_closeout is not closeout:
                # As the base class's closeout does: the client holding the history is warned once.
                self._closeout_hid_tools = True
            if client_closeout is not None:
                yield self._tool_input_error_chunk(part, client_closeout)
        self._streamed_call_parts.clear()

        if isinstance(error, ContentFilterError):
            # A refusal that ends the run in an exception, whichever way it was raised: the agent loop for a
            # response with no text, `RaiseContentFilterError`, or application code. It is reported as
            # `handle_run_result` reports a refusal with text. No `ErrorChunk`: its text would carry the
            # serialized response.
            self._finish_reason = 'content-filter'
            return

        # No `MessageMetadataChunk` here: an errored run has no `AgentRunResultEvent` to source
        # `timestamp` from, so any partial assistant message rendered on the client is persisted
        # without one. A future opt-in that broadens the roundtrip should revisit this path.
        self._finish_reason = 'error'
        yield ErrorChunk(error_text=str(error))

    async def on_cancelled(self, cancelled: RunCancelled) -> AsyncIterator[BaseChunk]:
        if isinstance(cancelled, RunTimedOut):
            yield AbortChunk(reason='The agent run timed out.')
        else:
            yield AbortChunk(reason='The agent run was cancelled.')

    async def handle_text_start(self, part: TextPart, follows_text: bool = False) -> AsyncIterator[BaseChunk]:
        provider_metadata = dump_provider_metadata(
            id=part.id,
            provider_name=part.provider_name,
            provider_details=part.provider_details,
            canonical_system=self._canonical_system_for(part.provider_name),
        )
        if follows_text:
            message_id = self.message_id
        else:
            message_id = self.new_message_id()
            self._text_parts = []
            yield TextStartChunk(id=message_id, provider_metadata=provider_metadata)

        if part.content:
            yield TextDeltaChunk(id=message_id, delta=part.content, provider_metadata=provider_metadata)

    async def handle_text_delta(self, delta: TextPartDelta) -> AsyncIterator[BaseChunk]:
        if delta.content_delta:  # pragma: no branch
            provider_metadata = dump_provider_metadata(
                provider_name=delta.provider_name, provider_details=delta.provider_details
            )
            yield TextDeltaChunk(id=self.message_id, delta=delta.content_delta, provider_metadata=provider_metadata)

    async def handle_text_end(self, part: TextPart, followed_by_text: bool = False) -> AsyncIterator[BaseChunk]:
        # Consecutive text parts stream into one UI text part, whose metadata is sent on its `text-end` chunk.
        self._text_parts.append(part)
        if not followed_by_text:
            yield TextEndChunk(
                id=self.message_id,
                provider_metadata=dump_text_metadata(self._text_parts, canonical_system_for=self._canonical_system_for),
            )
            for chunk in iter_citation_source_chunks(merged_text_citations(self._text_parts), self._source_urls):
                yield chunk

    async def handle_thinking_start(
        self, part: ThinkingPart, follows_thinking: bool = False
    ) -> AsyncIterator[BaseChunk]:
        message_id = self.new_message_id()
        provider_metadata = dump_provider_metadata(
            id=part.id,
            signature=part.signature,
            provider_name=part.provider_name,
            provider_details=part.provider_details,
            canonical_system=self._canonical_system_for(part.provider_name),
        )
        yield ReasoningStartChunk(id=message_id, provider_metadata=provider_metadata)
        if part.content:
            yield ReasoningDeltaChunk(id=message_id, delta=part.content, provider_metadata=provider_metadata)

    async def handle_thinking_delta(self, delta: ThinkingPartDelta) -> AsyncIterator[BaseChunk]:
        if delta.content_delta:  # pragma: no branch
            provider_metadata = dump_provider_metadata(
                provider_name=delta.provider_name,
                signature=delta.signature_delta,
                provider_details=delta.provider_details,
            )
            yield ReasoningDeltaChunk(
                id=self.message_id, delta=delta.content_delta, provider_metadata=provider_metadata
            )

    async def handle_thinking_end(
        self, part: ThinkingPart, followed_by_thinking: bool = False
    ) -> AsyncIterator[BaseChunk]:
        provider_metadata = dump_provider_metadata(
            id=part.id,
            signature=part.signature,
            provider_name=part.provider_name,
            provider_details=part.provider_details,
            canonical_system=self._canonical_system_for(part.provider_name),
        )
        yield ReasoningEndChunk(id=self.message_id, provider_metadata=provider_metadata)

    def handle_tool_call_start(self, part: ToolCallPart | NativeToolCallPart) -> AsyncIterator[BaseChunk]:
        return self._handle_tool_call_start(part)

    def handle_builtin_tool_call_start(self, part: NativeToolCallPart) -> AsyncIterator[BaseChunk]:
        return self._handle_tool_call_start(part, provider_executed=True)

    async def _handle_tool_call_start(
        self,
        part: ToolCallPart | NativeToolCallPart,
        tool_call_id: str | None = None,
        provider_executed: bool | None = None,
    ) -> AsyncIterator[BaseChunk]:
        tool_call_id = tool_call_id or part.tool_call_id
        yield ToolInputStartChunk(
            tool_call_id=tool_call_id,
            tool_name=part.tool_name,
            provider_executed=provider_executed,
            provider_metadata=dump_provider_metadata(
                id=part.id,
                tool_kind=part.tool_kind,
                provider_name=part.provider_name,
                provider_details=part.provider_details,
                canonical_system=self._canonical_system_for(part.provider_name),
            ),
        )
        if part.args:
            # A `str` is emitted raw: the args this first chunk carries can be a partial JSON fragment
            # that only becomes valid once the following deltas are concatenated, and
            # `args_as_json_str()` would degrade it to the `INVALID_JSON` wrapper. `dict` args always
            # arrive complete, so the helper is still the right encoder for them.
            yield ToolInputDeltaChunk(
                tool_call_id=tool_call_id,
                input_text_delta=part.args if isinstance(part.args, str) else part.args_as_json_str(),
            )

    async def handle_tool_call_delta(self, delta: ToolCallPartDelta) -> AsyncIterator[BaseChunk]:
        tool_call_id = delta.tool_call_id or ''
        assert tool_call_id, '`ToolCallPartDelta.tool_call_id` must be set'
        if delta.args_delta is None:
            # ID-only update: nothing to append to the argument text, so no argument event is
            # emitted. Identity check, not truthiness: a genuine `'null'` fragment must pass through.
            return
        yield ToolInputDeltaChunk(
            tool_call_id=tool_call_id,
            input_text_delta=delta.args_delta if isinstance(delta.args_delta, str) else _json_dumps(delta.args_delta),
        )

    async def handle_tool_call_end(self, part: ToolCallPart) -> AsyncIterator[BaseChunk]:
        # Stash the streamed part. `_handle_tool_call` (post-validation) takes over emission
        # in the normal flow and pops the stash. If the agent raises before the call event
        # fires (e.g. output-tool `UnexpectedModelBehavior` with no `final_result`, or a
        # mid-stream error while the call is still streaming), the stash survives and
        # `_handle_tool_result` or, for an interrupted run with no result event, `on_error` closes
        # it: with `tool-input-error` on SDK v6+, so the client doesn't run a discarded call
        # through `onToolCall`, and with a backfilled `tool-input-available` on v5.
        self._streamed_call_parts[part.tool_call_id] = part
        return
        # Marks this an async generator.
        yield  # pragma: no cover

    def _tool_input_available_chunk(self, part: ToolCallPart) -> ToolInputAvailableChunk:
        """Build the `tool-input-available` chunk announcing a streamed tool call's input."""
        return ToolInputAvailableChunk(
            tool_call_id=part.tool_call_id,
            tool_name=part.tool_name,
            input=part.args_as_dict(),
            provider_metadata=dump_provider_metadata(
                id=part.id,
                provider_name=part.provider_name,
                provider_details=part.provider_details,
                canonical_system=self._canonical_system_for(part.provider_name),
                tool_kind=part.tool_kind,
            ),
        )

    def _tool_input_error_chunk(self, part: ToolCallPart, result: ToolReturnPart) -> ToolInputErrorChunk:
        """Build the `tool-input-error` chunk closing a tool call that didn't run, in place of `tool-input-available`.

        The client keeps the call in `output-error`, which reloads as a `'failed'` return. A discarded call's
        closeout can be a `'skipped'` stub ("Tool not executed …") or `'interrupted'`, so that outcome rides the
        metadata channel as the claim `load_messages` restores, as `dump_messages` does for an outcome the part
        state can't represent.
        """
        return ToolInputErrorChunk(
            tool_call_id=part.tool_call_id,
            tool_name=part.tool_name,
            input=part.args_as_dict(),
            provider_metadata=dump_provider_metadata(
                id=part.id,
                provider_name=part.provider_name,
                provider_details=part.provider_details,
                canonical_system=self._canonical_system_for(part.provider_name),
                tool_kind=part.tool_kind,
                outcome=result.outcome if result.outcome in ('success', 'interrupted', 'skipped') else None,
            ),
            error_text=client_error_text(result),
        )

    async def handle_function_tool_call(self, event: FunctionToolCallEvent) -> AsyncIterator[BaseChunk]:
        async for chunk in self._handle_tool_call(event):
            yield chunk

    async def handle_output_tool_call(self, event: OutputToolCallEvent) -> AsyncIterator[BaseChunk]:
        async for chunk in self._handle_tool_call(event):
            yield chunk

    async def _handle_tool_call(self, event: ToolCallEvent) -> AsyncIterator[BaseChunk]:
        part = event.part
        # `args_valid is None`: the call wasn't validated because it won't run here. On resume of
        # a non-`ToolApproved` deferred result (`ToolDenied`, `ModelRetry`, direct return), the
        # original `tool-input-available` already fired on the first agent run, so nothing is
        # emitted. For a call skipped because a final result was already processed, the input
        # streamed in this run: keep the stash so `_handle_tool_result` backfills the chunk.
        if event.args_valid is None:
            return

        # We own the input-chunk lifecycle from here. Drop the stash so `_handle_tool_result`
        # doesn't double-emit a backfill chunk.
        self._streamed_call_parts.pop(part.tool_call_id, None)

        # SDK v6+ supports `tool-input-error`, so we suppress `tool-input-available` on
        # validation failure and let `_handle_tool_result` emit the dedicated error chunk
        # when the matching retry result arrives. v5 does not have `tool-input-error`;
        # for v5 we keep the pre-PR behavior of emitting `tool-input-available` regardless
        # of validity (with `tool-output-error` later from the result handler) so the tool
        # call lifecycle stays observable for v5 frontends.
        if event.args_valid is False and self.sdk_version >= 6:
            self._invalidated_tool_calls[part.tool_call_id] = part
            return

        yield self._tool_input_available_chunk(part)

    async def handle_builtin_tool_call_end(self, part: NativeToolCallPart) -> AsyncIterator[BaseChunk]:
        yield ToolInputAvailableChunk(
            tool_call_id=part.tool_call_id,
            tool_name=part.tool_name,
            input=part.args_as_dict(),
            provider_executed=True,
            provider_metadata=dump_provider_metadata(
                id=part.id,
                provider_name=part.provider_name,
                provider_details=part.provider_details,
                canonical_system=self._canonical_system_for(part.provider_name),
                tool_kind=part.tool_kind,
            ),
        )

    async def handle_builtin_tool_return(self, part: NativeToolReturnPart) -> AsyncIterator[BaseChunk]:
        if self.sdk_version >= 6 and part.outcome == 'denied':
            yield ToolOutputDeniedChunk(tool_call_id=part.tool_call_id)
        elif part.outcome in ERROR_OUTCOMES:
            yield ToolOutputErrorChunk(tool_call_id=part.tool_call_id, error_text=client_error_text(part))
        else:
            # `'success'` and `'interrupted'` both render as neutral tool output. Only the error
            # outcomes are errors; `'interrupted'` (a call cut off before it produced a result)
            # must never be.
            yield ToolOutputAvailableChunk(
                tool_call_id=part.tool_call_id,
                output=tool_return_output(part),
                provider_executed=True,
            )

    async def handle_file(self, part: FilePart) -> AsyncIterator[BaseChunk]:
        file = part.content
        yield FileChunk(url=file.data_uri, media_type=file.media_type)

    async def handle_compaction(self, part: CompactionPart) -> AsyncIterator[BaseChunk]:
        yield DataChunk(
            type=COMPACTION_DATA_TYPE,
            data=compaction_payload(part, canonical_system=self._canonical_system_for(part.provider_name)),
        )

    async def handle_function_tool_result(self, event: FunctionToolResultEvent) -> AsyncIterator[BaseChunk]:
        async for chunk in self._handle_tool_result(event.part):
            yield chunk

    async def _answer_response_tool_calls(
        self, *, cancelled: bool, content: str | None = None
    ) -> AsyncGenerator[BaseChunk, None]:
        if self.sdk_version < 6:
            # SDK v5 has no `tool-input-error`, so a result for a call that was never made available needs a
            # backfilled `tool-input-available` first, and that has the client run the call through `onToolCall`.
            # These are the calls the run won't execute, so they stay unannounced here; the error closeout of a run
            # that then fails still announces them (#16482).
            self._response_tool_calls = {}
            return
        async for chunk in super()._answer_response_tool_calls(cancelled=cancelled, content=content):
            yield chunk

    async def handle_model_response_rejected(self, event: ModelResponseRejectedEvent) -> AsyncIterator[BaseChunk]:
        # In the step that streamed the rejected response, which ends here: the next response gets a step of its own.
        yield DataChunk(type=MODEL_RESPONSE_REJECTED_DATA_TYPE, data=model_response_rejected_payload(event))

    async def handle_capability_load_delta(self, event: CapabilityLoadDeltaEvent) -> AsyncIterator[BaseChunk]:
        yield DataChunk(type=CAPABILITY_LOAD_DELTA_DATA_TYPE, data=capability_load_delta_payload(event.part))

    async def handle_model_settings_delta(self, event: ModelSettingsDeltaEvent) -> AsyncIterator[BaseChunk]:
        yield DataChunk(type=MODEL_SETTINGS_DELTA_DATA_TYPE, data=model_settings_delta_payload(event.part))

    async def handle_tool_availability_delta(self, event: ToolAvailabilityDeltaEvent) -> AsyncIterator[BaseChunk]:
        part = event.part
        yield DataChunk(
            type=TOOL_AVAILABILITY_DELTA_DATA_TYPE,
            data=tool_availability_delta_payload(part),
        )

    async def handle_enqueued_messages(self, event: EnqueuedMessagesEvent) -> AsyncIterator[BaseChunk]:
        # The adapter module imports this one to build its stream.
        from ._adapter import VercelAIAdapter

        # A data part rather than chat messages: the AI SDK keeps it on the assistant message, so a
        # client that rebuilds history from the stream sends the messages back without rendering them.
        # Keyed on the enqueue call: run-scoped default IDs would repeat across deliveries in one run.
        messages = enqueued_messages_for_client(event.messages, manage_system_prompt=self.manage_system_prompt)
        if not messages:
            return
        ui_messages = VercelAIAdapter.dump_messages(
            messages,
            sdk_version=self.sdk_version,
            generate_message_id=lambda _message, role, index: f'{event.enqueue_id}-{role}-{index}',
            default_ui_visibility=self.default_ui_visibility,
        )
        yield DataChunk(
            type=ENQUEUED_MESSAGES_DATA_TYPE,
            id=event.enqueue_id,
            data={
                'messages': [
                    message.model_dump(mode='json', by_alias=True, exclude_none=True) for message in ui_messages
                ]
            },
        )

    async def handle_output_tool_result(self, event: OutputToolResultEvent) -> AsyncIterator[BaseChunk]:
        async for chunk in self._handle_tool_result(event.part):
            yield chunk

    async def handle_custom_event(self, event: CustomEvent) -> AsyncIterator[BaseChunk]:
        # A data-carrying chunk payload (`DataChunk`, `SourceUrlChunk`, etc.) is passed through verbatim,
        # mirroring the tool-return metadata passthrough.
        payload = event.to_payload()
        if isinstance(payload, DataCarryingChunk):
            yield payload
        else:
            # The data is always the bare payload, whether or not the event is tool-scoped: a
            # frontend written against one shape must not break when the same event class is later
            # emitted from inside a tool. An event that wants its attribution on the wire includes
            # it by overriding `to_payload`.
            yield DataChunk(type=f'data-{event.name}', data=payload)

    async def _handle_tool_result(self, part: ToolReturnPart) -> AsyncIterator[BaseChunk]:
        tool_call_id = part.tool_call_id

        invalidated_part = self._invalidated_tool_calls.pop(tool_call_id, None)
        streamed_part = self._streamed_call_parts.pop(tool_call_id, None)
        # The call closes with `tool-input-error` on SDK v6+ when its args failed validation, or when it
        # was streamed but never made available: the run discarded it, by skipping it after the final
        # result or by erroring or being cancelled before it ran. Backfilling `tool-input-available`
        # would have the client run it through `onToolCall`.
        input_error_part = invalidated_part
        if (
            input_error_part is None
            and streamed_part is not None
            and self.sdk_version >= 6
            and part.outcome != 'denied'
        ):
            input_error_part = streamed_part

        # On SDK v5, backfill `tool-input-available` if `_handle_tool_call` didn't emit it for
        # this streamed call (on v6+ only a denied call still gets the backfill; the others close
        # with `tool-input-error` above). Two cases:
        # - The call was skipped because a final result was already processed: its call
        #   event is unvalidated (`args_valid is None`), so `_handle_tool_call` kept the
        #   stash, and the stub return arrives here.
        # - The agent raised before yielding the call event (e.g. output-tool
        #   `UnexpectedModelBehavior` with no prior `final_result`). The base class then
        #   synthesizes a `ToolReturnPart(outcome='failed')` for the pending call, which
        #   arrives here.
        # Without the backfill, a v5 frontend, or a v6 one for a denied call, would move the call
        # out of `input-streaming` with no input announcement in between.
        # `input_error_part is not None` means the chunk is deliberately suppressed on v6, for an
        # invalidated or discarded call — don't backfill in that case.
        if streamed_part is not None and input_error_part is None:
            yield self._tool_input_available_chunk(streamed_part)

        if self.sdk_version >= 6 and part.outcome == 'denied':
            yield ToolOutputDeniedChunk(tool_call_id=tool_call_id)
        elif input_error_part is not None:
            # The original `tool-input-available` was suppressed because `args_valid=False`, or
            # never sent for a call the run discarded. Complete the v6 lifecycle by emitting
            # `tool-input-error` instead of letting the result chunk (success/output-error) fire —
            # the call never actually executed. `error_text` comes from
            # `ToolReturnPart.model_response_str()` — the retry feedback itself, the synthetic
            # interruption message, or the status part on the exhaustive output-strategy skip path
            # (which says e.g. "Output tool not used …").
            yield self._tool_input_error_chunk(input_error_part, part)
        elif part.outcome in ERROR_OUTCOMES:
            # A retry takes the error channel like a failure does, and its `error_text` is the
            # feedback itself — unwrapped, and with none of the instruction framing the retry part
            # it replaces rendered (https://github.com/pydantic/pydantic-ai/pull/4869).
            yield ToolOutputErrorChunk(tool_call_id=tool_call_id, error_text=client_error_text(part))
        else:
            # `'success'`, `'interrupted'` and `'skipped'` all render as neutral tool output. Only the error
            # outcomes are errors; a synthesized `'interrupted'` return (from message-history repair)
            # must never be surfaced as one — its content string carries the interruption message as
            # the output.
            yield ToolOutputAvailableChunk(tool_call_id=tool_call_id, output=tool_return_output(part))

        # ToolOutputAvailableChunk/ToolOutputErrorChunk.output may hold user parts
        # (e.g. text, images) that Vercel AI does not currently have chunk types for.

        # Check for data-carrying Vercel AI chunks returned by tool calls via metadata.
        # Only data-carrying chunks (DataChunk, SourceUrlChunk, etc.) are yielded;
        # protocol-control chunks are filtered out by iter_metadata_chunks.
        for chunk in iter_metadata_chunks(part):
            yield chunk
