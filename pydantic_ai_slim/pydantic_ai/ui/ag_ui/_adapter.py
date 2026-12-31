"""AG-UI adapter for handling requests."""

from __future__ import annotations

import json
import uuid
import warnings
from base64 import b64decode
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from functools import cached_property
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    assert_never,
    cast,
)

from pydantic import TypeAdapter, ValidationError

from ... import ExternalToolset, ToolDefinition
from ..._mcp_apps import get_mcp_app_tool_result
from ..._utils import is_str_dict
from ...computer_use import COMPUTER_KIND
from ...conversation_store import ConversationEntry, ConversationStore
from ...exceptions import UserError
from ...messages import (
    ERROR_OUTCOMES,
    AudioUrl,
    BinaryContent,
    CachePoint,
    CapabilityLoadDeltaPart,
    CapabilityPart,
    CompactionPart,
    DocumentUrl,
    FilePart,
    ForceDownloadMode,
    ImageUrl,
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
    ModelSettingsDeltaPart,
    NativeToolCallPart,
    NativeToolReturnPart,
    RetryFeedbackPart,
    RetryPromptPart,  # pyright: ignore[reportDeprecated]  # TODO(v3): remove RetryPromptPart
    SpeechPart,
    StructuredContent,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolPartKind,
    ToolReturnContent,
    ToolReturnPart,
    ToolUIVisibility,
    UploadedFile,
    UserContent,
    UserPromptPart,
    VideoUrl,
    _retry_feedback_speaks_for_the_harness,  # pyright: ignore[reportPrivateUsage]
    _translate_legacy_retry_part,  # pyright: ignore[reportPrivateUsage]
    narrow_message_parts,
    tool_return_content_ta,
)
from ...output import OutputDataT
from ...tools import (
    AgentDepsT,
    DeferredToolApprovalResult,
    DeferredToolResults,
)
from ...toolsets import AbstractToolset
from .._adapter import (
    DEFAULT_ALLOWED_CONTENT_TYPES,
    answered_tool_call_ids,
    capability_load_delta_from_payload,
    capability_load_delta_payload,
    compaction_part_from_payload,
    compaction_payload,
    model_settings_delta_from_payload,
    model_settings_delta_payload,
    part_canonical_system,
    pending_tool_calls,
    restore_canonical_system,
    structured_content_from_payload,
    structured_content_payload,
    system_prompt_from_payload,
    system_prompt_identity_payload,
    tool_availability_delta_from_payload,
    tool_availability_delta_payload,
    warn_dropped_tool_results,
)
from .._event_stream import DEFAULT_KEEPALIVE_INTERVAL
from .._utils import (
    MCP_APPS_UI_TYPE,
    client_error_text,
    client_file_error,
    client_view,
    get_ui_message_id,
    load_provider_details,
    mcp_app_ui_payload,
    set_ui_message_id,
)

try:
    from ag_ui.core import (
        ActivityMessage,
        AssistantMessage,
        BaseEvent,
        CustomEvent as AGUICustomEvent,
        DeveloperMessage,
        FunctionCall,
        InputContent,
        Message,
        RunAgentInput,
        SystemMessage,
        TextInputContent,
        Tool as AGUITool,
        ToolCall,
        ToolMessage,
        UserMessage,
    )

    from .. import MessagesBuilder, UIAdapter, UIEventStream
    from ._event_stream import AGUIEventStream
    from ._forward_compat import HAS_BINARY_INPUT_PART, adapt_unsupported_items
    from ._interrupt import (
        HAS_INTERRUPTS,
        ResumeEntry,
        interrupt_id_to_tool_call_id,
        resume_entry_to_approval,
    )
    from ._utils import (
        BUILTIN_TOOL_CALL_ID_PREFIX,
        CAPABILITY_LOAD_DELTA_ACTIVITY_TYPE,
        COMPACTION_ACTIVITY_TYPE,
        CONVERSATION_SAVED_EVENT_NAME,
        DEFAULT_AG_UI_VERSION,
        ENCRYPTED_VALUE_VERSION,
        ENQUEUED_MESSAGES_ACTIVITY_TYPE,
        FILE_ACTIVITY_TYPE,
        MODEL_SETTINGS_DELTA_ACTIVITY_TYPE,
        MULTIMODAL_VERSION,
        REASONING_VERSION,
        TOOL_AVAILABILITY_DELTA_ACTIVITY_TYPE,
        UPLOADED_FILE_ACTIVITY_TYPE,
        PartProviderMetadata,
        dump_tool_return_content,
        parse_ag_ui_version,
        parse_builtin_tool_call_id,
        parse_encrypted_outcome,
        parse_encrypted_retry_feedback,
        parse_encrypted_structured_content,
        parse_encrypted_system_prompt,
        parse_encrypted_text_provider_metadata,
        parse_encrypted_tool_call_provider_metadata,
        parse_encrypted_tool_kind,
        parse_encrypted_tool_retry,
        part_provider_metadata,
        rehydrate_tool_return_content,
        retry_feedback_encrypted_value_kwargs,
        structured_content_encrypted_value_kwargs,
        system_prompt_encrypted_value_kwargs,
        text_provider_encrypted_value_kwargs,
        thinking_encrypted_metadata,
        tool_kind_encrypted_value_kwargs,
        warn_encrypted_value_not_persisted,
    )
except ImportError as e:
    raise ImportError(
        'Please install the `ag-ui-protocol` package to use AG-UI integration, '
        'you can use the `ag-ui` optional group — `pip install "pydantic-ai-slim[ag-ui]"`'
    ) from e

if TYPE_CHECKING:
    from ag_ui.core import (
        AudioInputContent,
        BinaryInputContent,
        DocumentInputContent,
        ImageInputContent,
        ReasoningMessage,
        VideoInputContent,
    )
    from starlette.requests import Request

    from ...agent import AbstractAgent
else:
    try:
        from ag_ui.core import BinaryInputContent
    except ImportError:  # pragma: lax no cover

        class BinaryInputContent:
            """Stub for an ag-ui-protocol that no longer ships the `binary` part 1.0 retired."""

    try:
        from ag_ui.core import ReasoningMessage
    except ImportError:

        class ReasoningMessage:
            """Stub for ag-ui-protocol < 0.1.11 — no instances exist, so pattern matching is a no-op."""

    try:
        from ag_ui.core import AudioInputContent, DocumentInputContent, ImageInputContent, VideoInputContent
    except ImportError:

        class ImageInputContent:
            """Stub for ag-ui-protocol < 0.1.15."""

        class AudioInputContent:
            """Stub for ag-ui-protocol < 0.1.15."""

        class VideoInputContent:
            """Stub for ag-ui-protocol < 0.1.15."""

        class DocumentInputContent:
            """Stub for ag-ui-protocol < 0.1.15."""


__all__ = ['AGUIAdapter']


# Frontend toolset


class _AGUIFrontendToolset(ExternalToolset[AgentDepsT]):
    """Toolset for AG-UI frontend tools."""

    def __init__(self, tools: list[AGUITool]):
        """Initialize the toolset with AG-UI tools.

        Args:
            tools: List of AG-UI tool definitions.
        """
        super().__init__(
            [
                ToolDefinition(
                    name=tool.name,
                    description=tool.description,
                    parameters_json_schema=tool.parameters or {},
                )
                for tool in tools
            ]
        )

    @property
    def label(self) -> str:
        """Return the label for this toolset."""
        return 'the AG-UI frontend tools'  # pragma: no cover


def _new_message_id() -> str:
    """Generate a new unique message ID."""
    return str(uuid.uuid4())


def _input_content_to_user_content(
    content: Sequence[InputContent], structured: Mapping[str, Any] | None = None
) -> list[UserContent]:
    """Convert a message's typed content parts to Pydantic AI content.

    `structured` holds `StructuredContent` payloads keyed by the position of their text part, as
    `parse_encrypted_structured_content` reads them. A part the installed `ag-ui-protocol` accepts but
    Pydantic AI cannot use, such as a `file` source with no known provider, is dropped with a warning.
    """
    structured = structured or {}
    converted: list[UserContent] = []
    for index, part in enumerate(content):
        match part:
            case TextInputContent(text=text):
                payload = structured.get(str(index))
                converted.append(text if payload is None else structured_content_from_payload(payload, text))
            case _ if isinstance(part, BinaryInputContent):
                # A guard, not a class pattern: AG-UI 1.0 retired the part from the content union,
                # but an install below 1.0 still sends it.
                converted.append(_binary_input_to_user_content(part))
            case ImageInputContent() | AudioInputContent() | VideoInputContent() | DocumentInputContent():
                from ._multimodal import multimodal_input_to_content

                if (media := multimodal_input_to_content(part)) is not None:
                    converted.append(media)
            case _:
                assert_never(part)
    return converted


def _binary_input_to_user_content(
    part: BinaryInputContent,
) -> BinaryContent | ImageUrl | VideoUrl | AudioUrl | DocumentUrl:
    """The content a retired `binary` input part carries: its data URI or `data` inlined, or else its URL."""
    if part.url:
        try:
            return BinaryContent.from_data_uri(part.url)
        except ValueError:
            media_type_constructors: dict[str, type[ImageUrl | VideoUrl | AudioUrl]] = {
                'image': ImageUrl,
                'video': VideoUrl,
                'audio': AudioUrl,
            }
            constructor = media_type_constructors.get(part.mime_type.split('/', 1)[0], DocumentUrl)
            return constructor(url=part.url, media_type=part.mime_type)
    if part.data:
        try:
            data = b64decode(part.data)
        except ValueError as e:
            raise client_file_error(f'`BinaryInputContent` data must be base64-encoded: {e}', part.data) from e
        return BinaryContent.narrow_type(BinaryContent(data=data, media_type=part.mime_type))
    raise ValueError('BinaryInputContent must have either a `url` or `data` field.')


_messages_ta: TypeAdapter[list[Message]] = TypeAdapter(list[Message])


def _enqueued_messages(content: dict[str, Any]) -> list[Message]:
    """The AG-UI messages in a `pydantic_ai_enqueued_messages` activity, or none when the client sent something malformed.

    Enqueued-message activities nested inside are dropped: the content is the client's to send, and
    honoring them would let it recurse `load_messages` as deeply as it liked.
    """
    try:
        messages = _messages_ta.validate_python(content.get('messages'))
    except ValidationError:
        return []
    return [
        message
        for message in messages
        if not (isinstance(message, ActivityMessage) and message.activity_type == ENQUEUED_MESSAGES_ACTIVITY_TYPE)
    ]


def _orphaned_tool_call_ids(messages: Sequence[Message]) -> set[str]:
    """The tool call ids of the `ToolMessage`s in `messages` that answer a call no `AssistantMessage` there makes."""
    called = {call.id for m in messages if isinstance(m, AssistantMessage) for call in m.tool_calls or ()}
    return {m.tool_call_id for m in messages if isinstance(m, ToolMessage) and m.tool_call_id not in called}


def _user_content_to_input(
    item: str | TextContent | ImageUrl | VideoUrl | AudioUrl | DocumentUrl | BinaryContent | UploadedFile | CachePoint,
    *,
    use_multimodal: bool = False,
) -> InputContent | None:
    """Convert a user content item to AG-UI input content.

    When `use_multimodal` is True (ag-ui >= 0.1.15), media URLs are emitted as typed
    multimodal input content (e.g. `ImageInputContent`) instead of generic `BinaryInputContent`.
    """
    if isinstance(item, str):
        return TextInputContent(type='text', text=item)
    elif isinstance(item, TextContent):
        return TextInputContent(type='text', text=item.content)
    elif isinstance(item, (ImageUrl, VideoUrl, AudioUrl, DocumentUrl)):
        if use_multimodal:
            from ._multimodal import media_url_to_multimodal

            return media_url_to_multimodal(item)
        try:
            mime_type = item.media_type
        except ValueError:
            mime_type = ''  # reloads as no media type
        # Cast for 1.0, where the retired class is outside the `InputContent` union; only reached below 1.0.
        return cast(InputContent, BinaryInputContent(type='binary', url=item.url, mime_type=mime_type))
    elif isinstance(item, BinaryContent):
        if use_multimodal:
            from ._multimodal import binary_to_multimodal

            return binary_to_multimodal(item)
        return cast(InputContent, BinaryInputContent(type='binary', data=item.base64, mime_type=item.media_type))
    elif isinstance(item, UploadedFile):
        # UploadedFile holds an opaque provider file_id (e.g. 'file-abc123'), not a URL or
        # binary data, so it can't be mapped to AG-UI input content. Skipped like CachePoint.
        return None
    elif isinstance(item, CachePoint):
        return None
    else:
        assert_never(item)


@dataclass
class AGUIAdapter(UIAdapter[RunAgentInput, Message, BaseEvent, AgentDepsT, OutputDataT]):
    """UI adapter for the Agent-User Interaction (AG-UI) protocol."""

    _: KW_ONLY
    ag_ui_version: str = DEFAULT_AG_UI_VERSION
    """AG-UI protocol version controlling behavior thresholds.

    Accepts any version string (e.g. `'0.1.11'`). Defaults to the version detected from
    the installed `ag-ui-protocol` package.

    Known thresholds:

    - `< 0.1.11`: emits `THINKING_*` events during streaming, drops `ThinkingPart`
      from `dump_messages` output.
    - `>= 0.1.11`: emits `REASONING_*` events with encrypted metadata during streaming, and
      includes `ThinkingPart` as `ReasoningMessage` in `dump_messages` output for full round-trip
      fidelity of thinking signatures and provider metadata.
    - `>= 0.1.15`: emits `ImageInputContent`, `AudioInputContent`, `VideoInputContent` and
      `DocumentInputContent` instead of `BinaryInputContent`. With `ag-ui-protocol >= 1.0` installed this
      applies at any setting, since 1.0 removed `BinaryInputContent`.
    - `>= 0.1.19`: emits `ACTIVITY_SNAPSHOT` events for tool availability, compaction, enqueued
      messages and [MCP Apps](../mcp/client.md#mcp-apps) during streaming.
    - `>= 1.0`: sends `protocolVersion` on `RUN_STARTED`, token usage on `RUN_FINISHED` with
      `include_usage`, and the `cancelled` outcome and `pendingToolCallIds` to clients that declare 1.0
      (see the [AG-UI docs](../ui/ag-ui.md#protocol-version-compatibility)).

    `load_messages` accepts reasoning and multimodal content regardless of this setting. `build_run_input`
    skips inbound content your installed `ag-ui-protocol` doesn't support, with a warning, and on 1.0
    converts the removed `binary` part to typed content.
    """

    preserve_file_data: bool = False
    """Whether to round-trip `FilePart` and `UploadedFile` through reserved `pydantic_ai_*`
    [activity messages](https://docs.ag-ui.com/concepts/messages).

    Defaults to `False`. AG-UI has no native representation for agent-generated files
    ([`FilePart`][pydantic_ai.messages.FilePart]), and `dump_messages` doesn't write
    [`UploadedFile`][pydantic_ai.messages.UploadedFile] references as AG-UI file parts,
    so when this is `True` they are serialized as sidecar activity messages on `dump_messages` and
    reconstructed on `load_messages`. A frontend only completes the round-trip if it sends these activity
    messages back on the next request, which `@ag-ui/client` doesn't do; see
    [Records carried as activity messages](../ui/ag-ui.md#activity-records).

    This is a representation setting, not a security one: honoring a reconstructed inbound
    `UploadedFile` still requires
    [`allow_uploaded_files`][pydantic_ai.ui.UIAdapter.allow_uploaded_files], which the shared
    `sanitize_messages` step enforces regardless of this flag. Multimodal tool-return files are
    unaffected — they ride inline in `ToolMessage.content`.
    """

    include_usage: bool = False
    """Whether `RUN_FINISHED` reports the run's token usage per provider and model (`ag-ui-protocol >= 1.0`).

    Off by default because it tells the client which provider and model your server uses. Has no
    effect with `ag-ui-protocol` below 1.0.
    """

    @classmethod
    def build_run_input(cls, body: bytes) -> RunAgentInput:
        """Build an AG-UI run input object from the request body.

        A message `role`, input content `type` or media `source` type introduced by a protocol version
        newer than the installed `ag-ui-protocol` is skipped with a warning rather than failing the whole request,
        per the backwards-compatibility policy in `pydantic_ai/ui/AGENTS.md`. Only items the
        installed models cannot dispatch at all are skipped: a body that is invalid for any other
        reason still raises, so a client bug isn't converted into silent misbehavior.

        With `ag-ui-protocol >= 1.0`, a `binary` input part (removed in 1.0) is converted to image, audio,
        video or document content; one with no MIME type or payload still raises.
        """
        try:
            return RunAgentInput.model_validate_json(body)
        except ValidationError:
            if (adapted := adapt_unsupported_items(body)) is None:
                raise
            payload, skipped = adapted

        # Validated outside the `except` block so a body that is *also* malformed reports the
        # remaining errors on their own rather than chained behind the unknown-tag failure.
        run_input = RunAgentInput.model_validate(payload)
        if skipped:
            warnings.warn(
                f'AG-UI content the installed ag-ui-protocol {DEFAULT_AG_UI_VERSION} does not support '
                f'({", ".join(sorted(skipped))}) was skipped; upgrade `ag-ui-protocol` to accept it.',
                UserWarning,
                stacklevel=2,
            )
        return run_input

    def build_event_stream(self) -> UIEventStream[RunAgentInput, BaseEvent, AgentDepsT, OutputDataT]:
        """Build an AG-UI event stream transformer."""
        return AGUIEventStream(
            self.run_input,
            accept=self.accept,
            ag_ui_version=self.ag_ui_version,
            include_usage=self.include_usage,
            manage_system_prompt=self.manage_system_prompt,
            preserve_file_data=self.preserve_file_data,
        )

    @classmethod
    async def from_request(
        cls,
        request: Request,
        *,
        agent: AbstractAgent[AgentDepsT, OutputDataT],
        ag_ui_version: str = DEFAULT_AG_UI_VERSION,
        preserve_file_data: bool = False,
        manage_system_prompt: Literal['server', 'client'] = 'server',
        manage_message_history: Literal['client', 'server'] = 'client',
        default_ui_visibility: ToolUIVisibility = 'public',
        conversation_store: ConversationStore | None = None,
        conversation_scope: str | None = None,
        allowed_file_url_schemes: frozenset[str] = frozenset({'http', 'https'}),
        allowed_file_url_force_download: frozenset[ForceDownloadMode] = frozenset(),
        allow_uploaded_files: bool = False,
        allowed_content_types: frozenset[str] | None = DEFAULT_ALLOWED_CONTENT_TYPES,
        keepalive_interval: float | None = DEFAULT_KEEPALIVE_INTERVAL,
        include_usage: bool = False,
        **kwargs: Any,
    ) -> AGUIAdapter[AgentDepsT, OutputDataT]:
        """Extends [`from_request`][pydantic_ai.ui.UIAdapter.from_request] with AG-UI-specific parameters."""
        return await super().from_request(
            request,
            agent=agent,
            ag_ui_version=ag_ui_version,
            preserve_file_data=preserve_file_data,
            manage_system_prompt=manage_system_prompt,
            manage_message_history=manage_message_history,
            default_ui_visibility=default_ui_visibility,
            conversation_store=conversation_store,
            conversation_scope=conversation_scope,
            allowed_file_url_schemes=allowed_file_url_schemes,
            allowed_file_url_force_download=allowed_file_url_force_download,
            allow_uploaded_files=allow_uploaded_files,
            allowed_content_types=allowed_content_types,
            keepalive_interval=keepalive_interval,
            include_usage=include_usage,
            **kwargs,
        )

    @cached_property
    def messages(self) -> list[ModelMessage]:
        """Pydantic AI messages from the AG-UI run input."""
        return self.load_messages(self.run_input.messages, preserve_file_data=self.preserve_file_data)

    def _conversation_saved_events(self, conversation_id: str, entries: Sequence[ConversationEntry]) -> list[BaseEvent]:
        """A `pydantic_ai_conversation_saved` custom event with the stored entries' ids."""
        return [
            AGUICustomEvent(
                name=CONVERSATION_SAVED_EVENT_NAME,
                value={'conversation_id': conversation_id, 'entry_ids': [entry.id for entry in entries]},
            )
        ]

    def _server_held_client_messages(self, message_history: Sequence[ModelMessage]) -> list[ModelMessage]:
        """Load a tool result the client sends without its call against the call `message_history` is waiting on.

        A `ToolMessage` carries no tool name, so it only loads after the `AssistantMessage` that made the
        call, which a client sending only its new messages leaves out. The stored history's pending call
        stands in for it, so nothing the client sends decides which call it answers. A result for a call
        that isn't pending is dropped with a warning, as `manage_message_history='server'` drops it anyway. The
        exception is a call of the stored history's last response that the history already answers: a plain
        continuation echoes the stored history back and so resends that result, which drops without a warning.
        """
        messages = self.run_input.messages
        orphaned = _orphaned_tool_call_ids(messages)
        if not orphaned:
            return self.messages
        pending = [call for call in pending_tool_calls(message_history) if call.tool_call_id in orphaned]
        pending_ids = {call.tool_call_id for call in pending}
        if dropped := len(orphaned - pending_ids - answered_tool_call_ids(message_history)):
            warn_dropped_tool_results(dropped, stacklevel=5)
        dropped_ids = orphaned - pending_ids
        kept = [m for m in messages if not isinstance(m, ToolMessage) or m.tool_call_id not in dropped_ids]
        if pending:
            calls = [
                ToolCall(
                    id=call.tool_call_id, function=FunctionCall(name=call.tool_name, arguments=call.args_as_json_str())
                )
                for call in pending
            ]
            kept = [AssistantMessage(id='pydantic_ai-pending-tool-calls', tool_calls=calls), *kept]
        return self.load_messages(kept, preserve_file_data=self.preserve_file_data)

    @cached_property
    def toolset(self) -> AbstractToolset[AgentDepsT] | None:
        """Toolset representing frontend tools from the AG-UI run input."""
        if self.run_input.tools:
            return _AGUIFrontendToolset[AgentDepsT](self.run_input.tools)
        return None

    @cached_property
    def state(self) -> dict[str, Any] | None:
        """Frontend state from the AG-UI run input."""
        state = self.run_input.state
        if is_str_dict(state) and state:
            return state

        return None

    @cached_property
    def conversation_id(self) -> str | None:
        """Conversation ID from the AG-UI `RunAgentInput.threadId`."""
        return self.run_input.thread_id

    @cached_property
    def conversation_entry_id(self) -> str | None:
        """The `pydanticAiEntryId` key of the AG-UI `RunAgentInput.forwardedProps`: the last stored entry the client was told about.

        See [`UIAdapter.conversation_entry_id`][pydantic_ai.ui.UIAdapter.conversation_entry_id].
        """
        forwarded_props = self.run_input.forwarded_props
        entry_id = forwarded_props.get('pydanticAiEntryId') if is_str_dict(forwarded_props) else None
        return entry_id if isinstance(entry_id, str) else None

    @property
    def _resume_entries(self) -> list[ResumeEntry] | None:
        """The request's `resume[]` entries, or `None` when there are none or interrupts are unavailable."""
        if not HAS_INTERRUPTS:
            return None
        return getattr(self.run_input, 'resume', None) or None

    def sanitize_messages(
        self,
        messages: Sequence[ModelMessage],
        *,
        deferred_tool_results: DeferredToolResults | None = None,
    ) -> list[ModelMessage]:
        """Strip untrusted client parts, refusing a `resume` that leaves a pending tool call without a result.

        For the parts stripped from every adapter's client-submitted messages, see
        [`UIAdapter.sanitize_messages`][pydantic_ai.ui.UIAdapter.sanitize_messages]. With a client-held
        history and a non-empty `resume`, a pending tool call that no result answers
        is a `UserError` (a `RUN_ERROR` on the stream) rather than a stripped dangling tail: the AG-UI
        spec requires a `resume` to address every open interrupt, and this adapter applies the same rule
        to a deferred call still awaiting its result. The check runs here because
        this is where the run's final `deferred_tool_results` are known, alongside the messages: an
        application-supplied result answers its call, a tool message answers its call by making it no
        longer pending, and a frontend tool's call (answered by a tool message, not an interrupt) stays
        excluded. Server-held histories keep the agent's own rejection of a partial answer.
        """
        if self.conversation_store is None and self.manage_message_history == 'client' and self._resume_entries:
            resolved: set[str] = (
                {*deferred_tool_results.approvals, *deferred_tool_results.calls} if deferred_tool_results else set()
            )
            frontend_tools = {tool.name for tool in self.run_input.tools or ()}
            if unanswered := [
                call.tool_call_id
                for call in pending_tool_calls(messages)
                if call.tool_call_id not in resolved and call.tool_name not in frontend_tools
            ]:
                raise UserError(
                    f'`resume` leaves {len(unanswered)} pending tool call(s) without a result: '
                    f'{", ".join(repr(tool_call_id) for tool_call_id in unanswered)}. Answer every pending approval '
                    'in `resume` and send a tool message for any other pending call; partial resumes are not supported.'
                )
        return super().sanitize_messages(messages, deferred_tool_results=deferred_tool_results)

    @cached_property
    def deferred_tool_results(self) -> DeferredToolResults | None:
        """Translate AG-UI `RunAgentInput.resume[]` into Pydantic AI `DeferredToolResults`.

        See [docs.ag-ui.com/concepts/interrupts](https://docs.ag-ui.com/concepts/interrupts).

        Each `ResumeEntry` is mapped to an approval keyed by the original `tool_call_id`.
        The payload is validated against the same Pydantic model whose JSON schema is
        advertised on `Interrupt.response_schema`, and the mapping is **deny-by-default**:
        approval requires a payload that validates with `approved=True`, so a malformed
        client response cannot accidentally execute a tool that requires human approval.
        (Approval guards against the *model* acting without human sign-off; it is not an
        authorization boundary against the client — see
        [Trust model for client-submitted messages](../../ui/overview.md#trust-model-for-client-submitted-messages).)

        The full mapping, including which payloads raise instead of denying, is documented under
        [Tool approval (interrupts)](../../ui/ag-ui.md#tool-approval-interrupts).

        An `interrupt_id` that appears more than once is accepted when every entry maps to the same
        approval, so a client that repeats an answer still resumes the run.

        Raises `UserError` for a payload that fails validation, for a `ResumeEntry.interrupt_id`
        that carries no recognizable prefix, and for an `interrupt_id` whose entries map to
        different approvals, since no single answer can be taken from them. All three are resolved
        inside the run stream (see
        [`run_stream_native`][pydantic_ai.ui.UIAdapter.run_stream_native]), so they reach the client
        as a `RunErrorEvent` rather than escaping the streaming response.

        Returns `None` when `resume` is missing or empty, or when the installed
        ag-ui-protocol predates the interrupt lifecycle.
        """
        if not (resume := self._resume_entries):
            return None
        approvals: dict[str, DeferredToolApprovalResult | bool] = {}
        for entry in resume:
            tool_call_id = interrupt_id_to_tool_call_id(entry.interrupt_id)
            approval = resume_entry_to_approval(entry)
            if approvals.setdefault(tool_call_id, approval) != approval:
                raise UserError(
                    f'ResumeEntry.interrupt_id {entry.interrupt_id!r} appears more than once in `resume` with '
                    'different answers; each interrupt takes one answer.'
                )
        return DeferredToolResults(approvals=approvals)

    @classmethod
    def load_messages(cls, messages: Sequence[Message], *, preserve_file_data: bool = False) -> list[ModelMessage]:
        """Transform AG-UI messages into Pydantic AI messages."""
        builder = MessagesBuilder()
        context = _LoadMessagesContext(
            builder=builder,
            # `ToolCall`/`ToolMessage.encrypted_value` only exists on the installed model from 0.1.11
            # onward; older versions drop the client's claim, so the field is only read when present.
            use_encrypted_value=parse_ag_ui_version(DEFAULT_AG_UI_VERSION) >= ENCRYPTED_VALUE_VERSION,
            preserve_file_data=preserve_file_data,
        )
        chat_message_target: ModelMessage | None = None
        for msg in messages:
            checkpoint = builder.checkpoint()
            match msg:
                case UserMessage():
                    _load_user_message(msg, context)
                case SystemMessage() | DeveloperMessage():
                    _load_system_message(msg, context)
                case AssistantMessage():
                    _load_assistant_message(msg, context)
                case ToolMessage():
                    _load_tool_message(msg, context)
                case ReasoningMessage():
                    _load_reasoning_message(msg, builder)
                case ActivityMessage() if msg.activity_type == ENQUEUED_MESSAGES_ACTIVITY_TYPE:
                    # Whole messages, not parts: each delivery is its own `ModelRequest` in history.
                    # They carry their own message ids, so the activity's id isn't kept on them.
                    # `_append_whole` is private on purpose, so custom adapters don't depend on it yet.
                    builder._append_whole(  # pyright: ignore[reportPrivateUsage]
                        cls.load_messages(_enqueued_messages(msg.content), preserve_file_data=preserve_file_data)
                    )
                    continue
                case ActivityMessage():
                    _load_activity_message(msg, context)
                case _:
                    if TYPE_CHECKING:
                        assert_never(msg)
                    warnings.warn(
                        f'AG-UI message type {type(msg).__name__} is not yet implemented; skipping.',
                        UserWarning,
                        stacklevel=2,
                    )

            # Keep the AG-UI message id for `dump_messages`. `ModelRequest`/`ModelResponse` have no id
            # field, so it goes in the metadata of the message the parts above landed in. That may be a new
            # message or the previous one extended, and some AG-UI messages add no parts at all, so ask the
            # builder rather than assume the tail. An AG-UI message lands in a request or a response, never
            # both (an `ActivityMessage` can be either), so whichever lookup answers is the one.
            # An `ActivityMessage` never replaces the id a chat message kept on the same message, the rule
            # `dump_messages` follows when it puts the id back.
            target = builder.last_modified(checkpoint, of_type=ModelRequest) or builder.last_modified(
                checkpoint, of_type=ModelResponse
            )
            if target is None or (isinstance(msg, ActivityMessage) and target is chat_message_target):
                continue
            set_ui_message_id(target, msg.id)
            if not isinstance(msg, ActivityMessage):
                chat_message_target = target

        for message in builder.messages:
            if isinstance(message, ModelResponse):
                message.parts = _native_returns_before_function_calls(message.parts)

        # Parts above are built as base `ToolCallPart`/`ToolReturnPart`/`NativeTool*Part` carrying a
        # `tool_kind` claim; promote them to their typed subclasses in one best-effort pass.
        return narrow_message_parts(builder.messages)

    @staticmethod
    def _dump_request_parts(
        msg: ModelRequest,
        *,
        ag_ui_version: str = DEFAULT_AG_UI_VERSION,
        preserve_file_data: bool = False,
    ) -> list[Message]:
        """Convert a `ModelRequest` into AG-UI messages.

        Uses a flush pattern to preserve part ordering: buffered user content is flushed before
        each tool message, so a `ToolReturnPart` that precedes a `UserPromptPart` in the original
        request keeps its position instead of being reordered after the user prompt. A run of
        consecutive system prompts becomes one `SystemMessage` in the same way, so a system prompt
        enqueued after a tool result reloads after it, not at the head of the request.
        """
        context = _DumpRequestContext(
            # An SDK without the retired `binary` part can't build a message holding it, so it writes typed media.
            use_multimodal=parse_ag_ui_version(ag_ui_version) >= MULTIMODAL_VERSION or not HAS_BINARY_INPUT_PART,
            # `ToolMessage.encrypted_value` (the `tool_kind` carrier here) and `UserMessage.encrypted_value`
            # (the `StructuredContent` carrier) landed in 0.1.11 — see `tool_kind_encrypted_value`.
            use_encrypted_value=parse_ag_ui_version(ag_ui_version) >= ENCRYPTED_VALUE_VERSION,
            preserve_file_data=preserve_file_data,
        )
        for part in msg.parts:
            if isinstance(part, SystemPromptPart):
                # A request-scoped prompt is for the model's current request only; loaded back, it would
                # come back as a lasting system prompt.
                if part.scope != 'request':
                    _flush_user_content(context)
                    _dump_system_prompt_part(part, context)
                continue
            if not isinstance(part, (InstructionDeltaPart, InstructionBaselinePart, SpeechPart)):
                # Parts that dump to nothing don't end the run of system prompts.
                _flush_system_content(context)
            match part:
                case UserPromptPart():
                    _dump_user_prompt_part(part, context)
                case ToolReturnPart():
                    _dump_tool_return_part(part, context)
                case InstructionDeltaPart() | InstructionBaselinePart() | CapabilityPart():
                    # Operator instruction state stays in trusted server-side history, and so do capability parts until
                    # they have a carrier whose trust a client can't change (#11029).
                    pass
                case ModelSettingsDeltaPart():
                    _dump_request_activity(
                        context, MODEL_SETTINGS_DELTA_ACTIVITY_TYPE, model_settings_delta_payload(part)
                    )
                case ToolAvailabilityDeltaPart():
                    _dump_request_activity(
                        context, TOOL_AVAILABILITY_DELTA_ACTIVITY_TYPE, tool_availability_delta_payload(part)
                    )
                case CapabilityLoadDeltaPart():
                    _dump_request_activity(
                        context, CAPABILITY_LOAD_DELTA_ACTIVITY_TYPE, capability_load_delta_payload(part)
                    )
                # TODO(v3): remove `RetryPromptPart`
                case RetryPromptPart() | RetryFeedbackPart():  # pyright: ignore[reportDeprecated]
                    _dump_retry_part(part, context)
                case CompactionPart():
                    _dump_request_activity(context, COMPACTION_ACTIVITY_TYPE, compaction_payload(part))
                case SpeechPart():  # pragma: no cover
                    pass  # Realtime audio parts are not rendered in AG-UI
                case _:
                    assert_never(part)

        _flush_system_content(context)
        _flush_user_content(context)
        return context.result

    @staticmethod
    def _dump_response_parts(
        msg: ModelResponse, *, ag_ui_version: str = DEFAULT_AG_UI_VERSION, preserve_file_data: bool = False
    ) -> list[Message]:
        """Convert a `ModelResponse` into AG-UI messages.

        Uses a flush pattern to preserve part ordering: text that appears after tool calls
        gets its own AssistantMessage, and ThinkingPart/FilePart boundaries trigger a flush
        so content on either side doesn't get merged.
        """
        version = parse_ag_ui_version(ag_ui_version)
        context = _DumpResponseContext(
            msg=msg,
            # `ReasoningMessage` and the `tool_kind` carrier `ToolCall`/`ToolMessage.encrypted_value`
            # both landed in 0.1.11, so these two thresholds coincide — see `tool_kind_encrypted_value`.
            use_reasoning=version >= REASONING_VERSION,
            use_encrypted_value=version >= ENCRYPTED_VALUE_VERSION,
            preserve_file_data=preserve_file_data,
            builtin_returns={part.tool_call_id: part for part in msg.parts if isinstance(part, NativeToolReturnPart)},
        )
        for index, part in enumerate(msg.parts):
            match part:
                case TextPart():
                    _dump_text_part(part, index, context)
                case ThinkingPart():
                    _dump_thinking_part(part, context)
                case ToolCallPart():
                    _dump_tool_call_part(part, context)
                case NativeToolCallPart():
                    _dump_native_tool_call_part(part, context)
                case NativeToolReturnPart():
                    # Emitted when matching NativeToolCallPart is processed above.
                    pass
                case FilePart():
                    _dump_file_part(part, context)
                case CompactionPart():
                    _dump_response_compaction_part(part, context)
                case SpeechPart():  # pragma: no cover
                    pass  # Realtime audio parts are not rendered in AG-UI
                case _:
                    assert_never(part)

        _flush_assistant_content(context)
        return context.result

    @classmethod
    def dump_messages(
        cls,
        messages: Sequence[ModelMessage],
        *,
        ag_ui_version: str = DEFAULT_AG_UI_VERSION,
        preserve_file_data: bool = False,
        default_ui_visibility: ToolUIVisibility = 'public',
    ) -> list[Message]:
        """Transform Pydantic AI messages into AG-UI messages, as the client is to be sent them.

        A tool's calls and returns are dumped by their `ui_visibility` stamp: neither for a `'private'` tool, and a
        `'redacted'` tool's calls with a placeholder instead of each result. See
        [Tool visibility](../../ui/overview.md#tool-visibility).

        Note: The round-trip `dump_messages` -> `load_messages` is not fully lossless:

        - `ModelRequest.metadata` and top-level `ModelResponse.provider_details` are lost. AG-UI has
          no trusted message-level carrier for framework or provider state; general client-controlled
          metadata must not be restored as server-side state. The one thing `load_messages` keeps in
          the reserved `__pydantic_ai__` namespace is the AG-UI message id, which comes back on the
          last chat message dumped from each `ModelMessage`. An activity message dumped beside a chat
          message never takes it; a message that dumps to activity messages alone puts it on the last of them.
        - A response's [`canonical_system`][pydantic_ai.messages.ModelResponse.canonical_system] comes back,
          with its `provider_name`, only from a part that carries the response's `provider_name`: a
          `ThinkingPart`, a `CompactionPart`, a `FilePart` with `preserve_file_data=True`, or, from
          `ag_ui_version='0.1.11'`, a `TextPart` or `ToolCallPart`. Its other provider fields, such as
          `provider_url`, are lost.
        - `TextPart.id` and `.citations` are lost, and so are `.provider_name` and `.provider_details`
          when `ag_ui_version < '0.1.11'`. From 0.1.11 those two ride the `AssistantMessage`'s
          `encrypted_value`, so Gemini's thought signatures come back. Only the `provider_details` that
          [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] keeps for a client-held history ride
          along; the rest, such as a text's citations, are lost.
        - Text parts dumped into one `AssistantMessage` reload as one `TextPart`. It keeps the
          `.provider_name` and `.provider_details` the parts that have either agree on, and none when
          they differ. Parts that have neither don't count, nor does a part with no kept key beside one
          that has some, so the merged text can carry fields that only some of its parts had.
        - The `.provider_name` and `.provider_details` of an empty `TextPart` beside tool calls are lost,
          and so is the part: a load only decorates the parts it builds without the carrier, so a signed
          empty text that Gemini put beside a function call isn't restored. The function call's own
          signature is.
        - `ToolCallPart.id` is lost, and so are `.provider_name` and `.provider_details` when
          `ag_ui_version < '0.1.11'`. From 0.1.11 those two ride the `ToolCall`'s `encrypted_value`,
          except on a computer call, which reloads without them and goes back as a plain call, since
          its provider's own call is replayed from them and a flagged Gemini call needs the result's
          `metadata`, which is lost.
        - `ToolCallPart.args` and `NativeToolCallPart.args` that don't parse as a JSON object are
          rewritten to `'{"INVALID_JSON":"<raw args>"}'` (see
          [`args_as_json_str`][pydantic_ai.messages.BaseToolCallPart.args_as_json_str]), so the raw
          string is no longer recoverable as args on reload. Unlike the live event stream, which emits
          them verbatim so streamed fragments stay concatenable, history has to hold a sendable value.
          Args that do parse are dumped as compact JSON, the form the model adapters send, so whitespace
          in the model's raw string doesn't survive.
        - `NativeToolCallPart.id`, `.provider_details` are lost (only `.provider_name` survives
          via the prefixed tool call ID).
        - `NativeToolReturnPart.provider_details` is lost.
        - `tool_kind` is lost when `ag_ui_version < '0.1.11'` (before its `encrypted_value` carrier
          existed), so typed tool parts reload as their base classes.
        - A failed, denied, interrupted or skipped (native) tool return keeps its `tool_kind`, but reloads as a
          plain `ToolReturnPart` / `NativeToolReturnPart`: only successful returns are promoted to typed parts.
        - A non-`'success'` `outcome` on a (native) tool return survives via the `encrypted_value`
          carrier from 0.1.11 (`ToolMessage` has no outcome slot). Below that, `'failed'` survives
          via `ToolMessage.error`, `'denied'` and `'retried'` reload as `'failed'`, and
          `'interrupted'` and `'skipped'` reload as `'success'`.
        - `RetryFeedbackPart` dumps as a message in the voice the model is shown it in — a
          `UserMessage` for a `'validation_error'` or `'model_retry'`, a `SystemMessage` for
          `'no_output'` feedback in the framework's own words — with the part
          itself in that message's `encrypted_value`; it reloads as a `RetryFeedbackPart` only from
          there, so a message the client wrote stays a plain prompt part. Below 0.1.11 the carrier
          doesn't exist, so it reloads as that plain part holding the rendered text, and the dump
          warns.
        - `RetryPromptPart` is dumped as the part it always meant, so a tool-bound one becomes a
          `ToolMessage` and reloads as a `ToolReturnPart` with `outcome='retried'`, and a tool-less
          one takes the `RetryFeedbackPart` path above.
        - A `SystemPromptPart` with a `context_id` or `dynamic_ref` is dumped as its own `SystemMessage`, with
          both in its `encrypted_value`, from `ag_ui_version='0.1.11'`. Below that it's merged into the
          shared `SystemMessage` and reloads without them.
        - Each `UserPromptPart` is dumped as its own `UserMessage`, so a request's prompts reload as the
          same separate parts rather than merged into one.
        - A `NativeToolReturnPart` is always emitted directly after its `NativeToolCallPart`, so any
          part that originally sat between them — e.g. a `CompactionPart` — reloads after the pair
          instead. Provider adapters emit compaction parts outside call/return pairs, so this only
          affects hand-constructed histories.
        - `CachePoint` and `UploadedFile` content items are dropped (unless `preserve_file_data=True`).
        - `FileUrl.force_download` and a custom `identifier` on a `FileUrl` or `BinaryContent` are dropped
          when `ag_ui_version < '0.1.15'` (before typed multimodal content gained a metadata carrier) on an
          installed `ag-ui-protocol < 1.0`; the file then reloads with its computed identifier.
        - `ThinkingPart` is dropped when `ag_ui_version='0.1.10'`.
        - `FilePart` is silently dropped unless `preserve_file_data=True`.
        - `UploadedFile` in a multi-item `UserPromptPart` is split into a separate activity message
          when `preserve_file_data=True`, which reloads as a separate `UserPromptPart`.
        - `StructuredContent` is dumped as a text item, with its value in the `UserMessage`'s
          `encrypted_value` from `ag_ui_version='0.1.11'`, and reloads without its `metadata`. Below
          that it's dumped, and reloads, as plain text.
        - `MultiModalContent` items in `ToolReturnPart`/`NativeToolReturnPart.content` always round-trip,
          regardless of `preserve_file_data`: the full content (files as base64/URL dicts) is serialized
          inline into the JSON `ToolMessage.content` and rehydrated on reload through the `ToolReturnContent`
          union. The same serialization is used for both history (`dump_messages`) and the live
          event stream (`ToolCallResultEvent.content`), so files survive either round-trip.
        - An MCP Apps record in `ToolReturnPart.metadata` is dumped as an `mcp-apps` activity message
          after the tool result, which `load_messages` ignores, so the record is not restored.
        - Part ordering within a `ModelResponse` may change when text follows tool calls.

        Args:
            messages: A sequence of ModelMessage objects to convert.
            ag_ui_version: AG-UI protocol version controlling `ThinkingPart` emission.
            preserve_file_data: Whether to include `FilePart` and `UploadedFile` items as `ActivityMessage`s.
                (Multimodal tool-return files always ride inline in `ToolMessage.content` and are unaffected.)
            default_ui_visibility: What the client is sent for a tool part with no `ui_visibility` stamp, as
                [`UIAdapter.default_ui_visibility`][pydantic_ai.ui.UIAdapter.default_ui_visibility]. A stamped
                part is dumped by its stamp, so this only reaches history without stamps, such as one from an
                earlier version or a run that didn't set a default.

        Returns:
            A list of AG-UI Message objects.
        """
        messages = client_view(messages, default_ui_visibility)
        result: list[Message] = []

        if parse_ag_ui_version(ag_ui_version) < ENCRYPTED_VALUE_VERSION and any(
            isinstance(part, RetryFeedbackPart)
            # TODO(v3): remove `RetryPromptPart`. A tool-less one is translated into the feedback
            # part it always meant and rides the same marker channel, so it is lost below the floor
            # the same way. A tool-bound one becomes a `tool_kind`-less return, which falls into the
            # outcome gap described below.
            or (isinstance(part, RetryPromptPart) and part.tool_name is None)  # pyright: ignore[reportDeprecated]
            or (
                isinstance(part, (ToolCallPart, ToolReturnPart, NativeToolCallPart, NativeToolReturnPart))
                # A non-`'success'` `outcome` on a `tool_kind`-less return also degrades below the
                # floor and also goes unwarned. That gap predates this part and stays as it was —
                # arming the warning for it would start warning users who never hit retry feedback.
                and part.tool_kind is not None
            )
            for msg in messages
            for part in msg.parts
        ):
            warn_encrypted_value_not_persisted(ag_ui_version)

        for msg in messages:
            if isinstance(msg, ModelRequest):
                dumped = cls._dump_request_parts(
                    msg, ag_ui_version=ag_ui_version, preserve_file_data=preserve_file_data
                )
            elif isinstance(msg, ModelResponse):
                dumped = cls._dump_response_parts(
                    msg, ag_ui_version=ag_ui_version, preserve_file_data=preserve_file_data
                )
            else:
                assert_never(msg)
            # `load_messages` kept the id of the last AG-UI message merged into `msg`, so it goes back on the
            # last chat message dumped from it. The others keep their fresh ids: several tool results in one
            # request become several `ToolMessage`s, and those need distinct ids. An `ActivityMessage` is
            # skipped: it carries a framework record the run added after the client's message, such as the
            # settings change behind a user prompt, and `@ag-ui/client` never sends it back, so the id has
            # to stay on the message the client will resend for a regenerate or edit to find the stored turn
            # (https://github.com/pydantic/pydantic-ai/issues/12691). A message that dumps to activities
            # alone keeps the id on the last of them.
            if dumped and (ui_message_id := get_ui_message_id(msg)) is not None:
                target = next((m for m in reversed(dumped) if not isinstance(m, ActivityMessage)), dumped[-1])
                target.id = ui_message_id
            result.extend(dumped)

        return result


@dataclass
class _LoadMessagesContext:
    """What `AGUIAdapter.load_messages` carries from one AG-UI message to the next."""

    builder: MessagesBuilder
    use_encrypted_value: bool
    preserve_file_data: bool
    tool_calls: dict[str, str] = field(default_factory=dict[str, str])
    """Tool call ID to tool name mapping."""
    tool_kinds: dict[str, ToolPartKind] = field(default_factory=dict[str, ToolPartKind])
    """Tool call ID to `tool_kind` claim mapping."""


def _load_user_message(user_msg: UserMessage, context: _LoadMessagesContext) -> None:
    # A user message only reloads as harness retry feedback when it carries the
    # `encrypted_value` marker this adapter dumped it with; one a person wrote has no
    # such claim and stays a `UserPromptPart`. See `retry_feedback_from_payload`.
    user_feedback = parse_encrypted_retry_feedback(user_msg.encrypted_value) if context.use_encrypted_value else None
    # Otherwise the same carrier may hold the values of its `StructuredContent` text items.
    structured = parse_encrypted_structured_content(user_msg.encrypted_value) if context.use_encrypted_value else {}
    content = user_msg.content
    if user_feedback is not None:
        context.builder.add(user_feedback)
    elif isinstance(content, str):
        loaded = structured_content_from_payload(structured['0'], content) if '0' in structured else content
        context.builder.add(UserPromptPart(content=loaded if isinstance(loaded, str) else [loaded]))
    elif user_prompt_content := _input_content_to_user_content(content, structured):
        content_to_add = (
            user_prompt_content[0]
            if len(user_prompt_content) == 1 and isinstance(user_prompt_content[0], str)
            else user_prompt_content
        )
        context.builder.add(UserPromptPart(content=content_to_add))


def _load_system_message(system_msg: SystemMessage | DeveloperMessage, context: _LoadMessagesContext) -> None:
    # A system message only reloads as harness retry feedback when it carries the
    # `encrypted_value` marker this adapter dumped it with; one the client wrote has
    # no such claim and stays a plain `SystemPromptPart`, so it can never gain
    # harness provenance. See `retry_feedback_from_payload`.
    encrypted_value = system_msg.encrypted_value if context.use_encrypted_value else None
    feedback = parse_encrypted_retry_feedback(encrypted_value)
    context.builder.add(
        feedback
        if feedback is not None
        else system_prompt_from_payload(system_msg.content, parse_encrypted_system_prompt(encrypted_value))
    )


def _load_assistant_message(assistant_msg: AssistantMessage, context: _LoadMessagesContext) -> None:
    builder = context.builder
    content = assistant_msg.content
    tool_calls_list = assistant_msg.tool_calls
    # An empty answer only marks a response boundary, so content that follows it in the same
    # response replaces it rather than joining it.
    last = builder.messages[-1] if builder.messages else None
    if (
        (content or tool_calls_list)
        and isinstance(last, ModelResponse)
        and len(last.parts) == 1
        and isinstance(last.parts[0], TextPart)
        and last.parts[0].content == ''
    ):
        builder.messages.pop()
    provider = parse_encrypted_text_provider_metadata(
        assistant_msg.encrypted_value if context.use_encrypted_value else None
    )
    # An empty answer still keeps its place as a response, so the request after it doesn't
    # merge into the one before it.
    if content or (content == '' and not tool_calls_list):
        builder.add(
            TextPart(
                content=content,
                provider_name=provider.get('provider_name'),
                provider_details=provider.get('provider_details'),
            )
        )
        restore_canonical_system(builder, provider.get('provider_name'), provider.get('canonical_system'))
    if tool_calls_list:
        for tool_call in tool_calls_list:
            _load_tool_call(tool_call, context)


def _load_tool_call(tool_call: ToolCall, context: _LoadMessagesContext) -> None:
    tool_call_id = tool_call.id
    tool_name = tool_call.function.name
    context.tool_calls[tool_call_id] = tool_name

    # The claim is client-supplied, so it's set on the base part and promoted
    # best-effort by the final `narrow_message_parts` pass. A claim whose data
    # doesn't validate leaves a base part; only core's kinds are then stripped.
    tool_kind = parse_encrypted_tool_kind(tool_call.encrypted_value) if context.use_encrypted_value else None
    if tool_kind is not None:
        context.tool_kinds[tool_call_id] = tool_kind

    builtin_id = parse_builtin_tool_call_id(tool_call_id)
    if builtin_id is not None:
        provider_name, original_id = builtin_id
        context.builder.add(
            NativeToolCallPart(
                tool_name=tool_name,
                args=tool_call.function.arguments,
                tool_call_id=original_id,
                provider_name=provider_name,
                tool_kind=tool_kind,
            )
        )
    else:
        # A computer call never takes provider fields, as `_dump_tool_call_part` leaves them off, so a client that
        # adds them can't bring back the request that exemption avoids.
        provider: PartProviderMetadata = (
            parse_encrypted_tool_call_provider_metadata(tool_call.encrypted_value)
            if context.use_encrypted_value and tool_kind != COMPUTER_KIND.id
            else {}
        )
        context.builder.add(
            ToolCallPart(
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                args=tool_call.function.arguments,
                tool_kind=tool_kind,
                provider_name=provider.get('provider_name'),
                provider_details=provider.get('provider_details'),
            )
        )
        restore_canonical_system(context.builder, provider.get('provider_name'), provider.get('canonical_system'))


def _load_tool_message(tool_msg: ToolMessage, context: _LoadMessagesContext) -> None:
    tool_call_id = tool_msg.tool_call_id
    tool_name = context.tool_calls.get(tool_call_id)
    if tool_name is None:  # pragma: no cover
        raise ValueError(f'Tool call with ID {tool_call_id} not found in the history.')

    if isinstance(tool_msg.content, list):
        # 1.0 tool content parts: a lone text part is the string form, so it rehydrates like one;
        # anything else validates as a tool return. No parts left keeps the result, with no content.
        content = _tool_return_content_from_parts(_input_content_to_user_content(tool_msg.content))
    else:
        # Rehydrate here (not in a later `ModelMessagesTypeAdapter` pass) so structured and
        # multimodal content comes back as real types; see `rehydrate_tool_return_content`.
        content = rehydrate_tool_return_content(tool_msg.content)

    # Fall back to the paired call's claim: `ToolCallResultEvent` has no metadata
    # slot, so client-built ToolMessages usually carry no `encrypted_value`. A
    # non-success return keeps its kind too: it is never promoted to a typed return
    # part, so the kind can't pass it off as a success. A non-success outcome claim
    # keeps the return from reloading as `'success'`, which would change how it
    # serializes to the provider.
    encrypted_tool_kind = parse_encrypted_tool_kind(tool_msg.encrypted_value) if context.use_encrypted_value else None
    tool_kind = encrypted_tool_kind or context.tool_kinds.get(tool_call_id)
    outcome: Literal['success', 'failed', 'denied', 'interrupted', 'retried', 'skipped'] = 'success'
    encrypted_outcome = parse_encrypted_outcome(tool_msg.encrypted_value) if context.use_encrypted_value else None
    retry = None
    if encrypted_outcome is not None:
        outcome = encrypted_outcome
        if outcome == 'retried':
            retry = parse_encrypted_tool_retry(tool_msg.encrypted_value)
    elif tool_msg.error is not None:
        outcome = 'failed'

    builtin_id = parse_builtin_tool_call_id(tool_call_id)
    if builtin_id is not None:
        provider_name, original_id = builtin_id
        context.builder.add(
            NativeToolReturnPart(
                tool_name=tool_name,
                content=content,
                tool_call_id=original_id,
                provider_name=provider_name,
                tool_kind=tool_kind,
                outcome=outcome,
            )
        )
    else:
        # The final `narrow_message_parts` pass parses the rehydrated content into a typed
        # return subclass when the return succeeded and the `tool_kind` claim validates,
        # and otherwise leaves the base `ToolReturnPart` (which keeps the claim, unless
        # it is one of core's kinds).
        context.builder.add(
            ToolReturnPart(
                tool_name=tool_name,
                content=content,
                tool_call_id=tool_call_id,
                tool_kind=tool_kind,
                outcome=outcome,
                retry=retry,
            )
        )


def _native_returns_before_function_calls(parts: Sequence[ModelResponsePart]) -> list[ModelResponsePart]:
    """`parts` with each `NativeToolReturnPart` moved ahead of the function `ToolCallPart`s directly before it.

    An `AssistantMessage` lists all of a response's tool calls before the `ToolMessage`s that answer
    them, so a native tool return otherwise loads after a function call that followed its native call.
    A function call ends the model's turn, and Anthropic rejects a server tool result after a `tool_use`.
    """
    ordered: list[ModelResponsePart] = []
    function_calls: list[ModelResponsePart] = []
    for part in parts:
        if isinstance(part, ToolCallPart):
            function_calls.append(part)
        else:
            if not isinstance(part, NativeToolReturnPart):
                ordered.extend(function_calls)
                function_calls.clear()
            ordered.append(part)
    ordered.extend(function_calls)
    return ordered


def _tool_return_content_from_parts(parts: list[UserContent]) -> ToolReturnContent:
    if len(parts) == 1 and isinstance(parts[0], str):
        return rehydrate_tool_return_content(parts[0])
    if parts:
        return tool_return_content_ta.validate_python(parts[0] if len(parts) == 1 else parts)
    return None


def _load_reasoning_message(reasoning_msg: ReasoningMessage, builder: MessagesBuilder) -> None:
    try:
        metadata: dict[str, Any] = json.loads(reasoning_msg.encrypted_value) if reasoning_msg.encrypted_value else {}
        if not isinstance(metadata, dict):
            metadata = {}
    except (ValueError, RecursionError):  # also integers past the digit limit, and deeply nested JSON
        metadata = {}
    builder.add(
        ThinkingPart(
            content=reasoning_msg.content,
            id=metadata.get('id'),
            signature=metadata.get('signature'),
            provider_name=metadata.get('provider_name'),
            provider_details=load_provider_details(metadata.get('provider_details')),
        )
    )
    restore_canonical_system(builder, metadata.get('provider_name'), metadata.get('canonical_system'))


def _load_activity_message(activity_msg: ActivityMessage, context: _LoadMessagesContext) -> None:
    builder = context.builder
    if activity_msg.activity_type == TOOL_AVAILABILITY_DELTA_ACTIVITY_TYPE:
        builder.add(tool_availability_delta_from_payload(activity_msg.content))
    elif activity_msg.activity_type == CAPABILITY_LOAD_DELTA_ACTIVITY_TYPE:
        if (load_part := capability_load_delta_from_payload(activity_msg.content)) is not None:
            builder.add(load_part)
    elif activity_msg.activity_type == MODEL_SETTINGS_DELTA_ACTIVITY_TYPE:
        if (effort_part := model_settings_delta_from_payload(activity_msg.content)) is not None:
            builder.add(effort_part)
    elif activity_msg.activity_type == COMPACTION_ACTIVITY_TYPE:
        if (compaction_part := compaction_part_from_payload(activity_msg.content)) is not None:
            builder.add(compaction_part)
            restore_canonical_system(
                builder, compaction_part.provider_name, activity_msg.content.get('canonical_system')
            )
    elif activity_msg.activity_type == FILE_ACTIVITY_TYPE and context.preserve_file_data:
        _load_file_activity(activity_msg, builder)
    elif activity_msg.activity_type == UPLOADED_FILE_ACTIVITY_TYPE and context.preserve_file_data:
        _load_uploaded_file_activity(activity_msg, builder)


def _load_file_activity(activity_msg: ActivityMessage, builder: MessagesBuilder) -> None:
    activity_content = activity_msg.content
    url = activity_content.get('url', '')
    if not url:
        raise client_file_error(
            f'`ActivityMessage` with activity_type={FILE_ACTIVITY_TYPE!r} must have a non-empty url.', url
        )
    try:
        binary_content = BinaryContent.from_data_uri(url)
    except ValueError as e:
        raise client_file_error(str(e), url) from e
    vendor_metadata = activity_content.get('vendor_metadata')
    # `vendor_metadata` is client-supplied and typed `Any`; assignment on the
    # (non-`validate_assignment`) `BinaryContent` dataclass bypasses validation,
    # so ignore anything that isn't a dict rather than let it reach the provider.
    if is_str_dict(vendor_metadata):
        binary_content.vendor_metadata = vendor_metadata
    builder.add(
        FilePart(
            content=binary_content,
            id=activity_content.get('id'),
            provider_name=activity_content.get('provider_name'),
            provider_details=load_provider_details(activity_content.get('provider_details')),
        )
    )
    restore_canonical_system(builder, activity_content.get('provider_name'), activity_content.get('canonical_system'))


def _load_uploaded_file_activity(activity_msg: ActivityMessage, builder: MessagesBuilder) -> None:
    activity_content = activity_msg.content
    file_id = activity_content.get('file_id', '')
    provider_name = activity_content.get('provider_name', '')
    if not file_id or not provider_name:
        raise ValueError(
            f'ActivityMessage with activity_type={UPLOADED_FILE_ACTIVITY_TYPE!r}'
            ' must have non-empty file_id and provider_name.'
        )
    builder.add(
        UserPromptPart(
            content=[
                UploadedFile(
                    file_id=file_id,
                    provider_name=provider_name,
                    vendor_metadata=activity_content.get('vendor_metadata'),
                    media_type=activity_content.get('media_type'),
                    identifier=activity_content.get('identifier'),
                )
            ]
        )
    )


@dataclass
class _DumpRequestContext:
    """What `AGUIAdapter._dump_request_parts` carries from one part of a `ModelRequest` to the next."""

    use_multimodal: bool
    use_encrypted_value: bool
    preserve_file_data: bool
    result: list[Message] = field(default_factory=list[Message])
    system_content: list[str] = field(default_factory=list[str])
    user_content: list[InputContent] = field(default_factory=list[InputContent])
    structured_payloads: dict[int, dict[str, object]] = field(default_factory=dict[int, dict[str, object]])
    """Positions in `user_content` of the text items that are `StructuredContent`, with what text can't carry."""


def _flush_user_content(context: _DumpRequestContext) -> None:
    user_content = context.user_content
    if not user_content:
        return
    context.result.append(
        UserMessage(
            id=_new_message_id(),
            # Simplify to plain string if only a single text item.
            content=user_content[0].text
            if len(user_content) == 1 and isinstance(user_content[0], TextInputContent)
            else user_content,
            **structured_content_encrypted_value_kwargs(context.structured_payloads),
        )
    )
    context.user_content = []
    context.structured_payloads = {}


def _dump_system_prompt_part(part: SystemPromptPart, context: _DumpRequestContext) -> None:
    # Prompts without an identity share one `SystemMessage`. One with an identity gets its own, whose
    # `encrypted_value` carries it, so it loads back as its own part, still linked to its function.
    identity = system_prompt_identity_payload(part)
    if identity is None or not context.use_encrypted_value:
        context.system_content.append(part.content)
        return
    _flush_system_content(context)
    context.result.append(
        SystemMessage(id=_new_message_id(), content=part.content, **system_prompt_encrypted_value_kwargs(identity))
    )


def _flush_system_content(context: _DumpRequestContext) -> None:
    if context.system_content:
        context.result.append(SystemMessage(id=_new_message_id(), content='\n'.join(context.system_content)))
        context.system_content = []


def _dump_request_activity(context: _DumpRequestContext, activity_type: str, content: dict[str, object]) -> None:
    _flush_user_content(context)
    context.result.append(ActivityMessage(id=_new_message_id(), activity_type=activity_type, content=content))


def _dump_user_prompt_part(part: UserPromptPart, context: _DumpRequestContext) -> None:
    # Each prompt gets its own `UserMessage`, which loads back as its own `UserPromptPart`. Merged
    # into one, a request's prompts would come back as one, which providers like OpenAI Chat send
    # as one user message instead of one per prompt.
    _flush_user_content(context)
    if isinstance(part.content, str):
        context.user_content.append(TextInputContent(type='text', text=part.content))
    else:
        for item in part.content:
            _dump_user_content_item(item, context)


def _dump_user_content_item(item: UserContent, context: _DumpRequestContext) -> None:
    if isinstance(item, StructuredContent):
        # AG-UI has no structured user input, so the item is text the frontend shows,
        # and its value rides the message's `encrypted_value`. Before 0.1.11 it's text only, with
        # no warning (unlike a lost `tool_kind`): the text the user and model see is unchanged.
        if context.use_encrypted_value:
            context.structured_payloads[len(context.user_content)] = structured_content_payload(item)
        context.user_content.append(TextInputContent(type='text', text=item.content))
    elif isinstance(item, UploadedFile) and context.preserve_file_data:
        # AG-UI has no native uploaded-file message type. We repurpose
        # ActivityMessage with a reserved `pydantic_ai_*` activity_type
        # for round-trip fidelity. See UploadedFileActivityContent.
        uploaded_content: dict[str, object] = {
            'file_id': item.file_id,
            'provider_name': item.provider_name,
            'media_type': item.media_type,
            'identifier': item.identifier,
        }
        if item.vendor_metadata is not None:
            uploaded_content['vendor_metadata'] = item.vendor_metadata
        _dump_request_activity(context, UPLOADED_FILE_ACTIVITY_TYPE, uploaded_content)
    else:
        converted = _user_content_to_input(item, use_multimodal=context.use_multimodal)
        if converted is not None:
            context.user_content.append(converted)


def _dump_tool_return_part(part: ToolReturnPart, context: _DumpRequestContext) -> None:
    _flush_user_content(context)
    # Tool-return files ride inline in `ToolMessage.content` (see `dump_tool_return_content`).
    # A non-success outcome rides the `encrypted_value` carrier alongside `tool_kind`,
    # since a `ToolMessage` has no outcome slot. `error` is the return's own content, so a
    # retry's feedback reaches the frontend as the feedback itself, without the
    # instruction framing a `RetryPromptPart` renders
    # (https://github.com/pydantic/pydantic-ai/pull/4869).
    context.result.append(
        ToolMessage(
            id=_new_message_id(),
            content=dump_tool_return_content(part.content),
            tool_call_id=part.tool_call_id,
            error=client_error_text(part) if part.outcome in ERROR_OUTCOMES or part.outcome == 'denied' else None,
            **tool_kind_encrypted_value_kwargs(
                part.tool_kind, outcome=part.outcome, retry=part.retry, supported=context.use_encrypted_value
            ),
        )
    )
    if (app := get_mcp_app_tool_result(part.metadata)) is not None:
        context.result.append(
            ActivityMessage(id=_new_message_id(), activity_type=MCP_APPS_UI_TYPE, content=mcp_app_ui_payload(app))
        )


# TODO(v3): remove `RetryPromptPart`
def _dump_retry_part(
    part: RetryPromptPart | RetryFeedbackPart,  # pyright: ignore[reportDeprecated]
    context: _DumpRequestContext,
) -> None:
    # Harness feedback dumps in the voice the model is shown it in, not as text a person
    # appears to have written (https://github.com/pydantic/pydantic-ai/issues/6404), and
    # carries the part itself so the reload can rebuild it. Flushing first keeps it in
    # the position it was authored in, instead of joining the standing prompt at the head
    # of the request; `VercelAIAdapter` keeps the authored order the same way.
    _flush_user_content(context)
    translated = (
        _translate_legacy_retry_part(part)
        if isinstance(part, RetryPromptPart)  # pyright: ignore[reportDeprecated]
        else part
    )
    if isinstance(translated, ToolReturnPart):
        context.result.append(
            ToolMessage(
                id=_new_message_id(),
                content=dump_tool_return_content(translated.content),
                tool_call_id=translated.tool_call_id,
                error=client_error_text(translated),
                **tool_kind_encrypted_value_kwargs(
                    translated.tool_kind,
                    outcome=translated.outcome,
                    retry=translated.retry,
                    supported=context.use_encrypted_value,
                ),
            )
        )
    elif _retry_feedback_speaks_for_the_harness(translated):
        context.result.append(
            SystemMessage(
                id=_new_message_id(),
                content=translated.model_response(),
                **retry_feedback_encrypted_value_kwargs(translated, supported=context.use_encrypted_value),
            )
        )
    else:
        context.result.append(
            UserMessage(
                id=_new_message_id(),
                content=translated.model_response(),
                **retry_feedback_encrypted_value_kwargs(translated, supported=context.use_encrypted_value),
            )
        )


@dataclass
class _DumpResponseContext:
    """What `AGUIAdapter._dump_response_parts` carries from one part of a `ModelResponse` to the next."""

    msg: ModelResponse
    use_reasoning: bool
    use_encrypted_value: bool
    preserve_file_data: bool
    builtin_returns: dict[str, NativeToolReturnPart]
    result: list[Message] = field(default_factory=list[Message])
    text_content: list[str] = field(default_factory=list[str])
    text_providers: list[PartProviderMetadata] = field(default_factory=list[PartProviderMetadata])
    """The provider fields of each `TextPart` in `text_content` that has any."""
    tool_calls_list: list[ToolCall] = field(default_factory=list[ToolCall])
    tool_messages: list[ToolMessage] = field(default_factory=list[ToolMessage])


def _flush_assistant_content(context: _DumpResponseContext) -> None:
    if not context.text_content and not context.tool_calls_list:
        return
    # The message's text reloads as one `TextPart`, so it keeps provider fields only when every part that has any
    # agrees on them. Combining different ones would send one part's data as another's: a `'commentary'` phase on a
    # final answer, or two Gemini signatures merged into one, which Google says not to do (see
    # `_thought_signature_details` in `models/google.py`). Parts without fields don't count, so a signature Gemini
    # put on the last part of a text still comes back. Google also says not to merge a signed part with an unsigned
    # one; the text reloads as one part anyway, and keeping the signature is the chosen trade-off.
    # A part left with no kept key doesn't count beside one that has some, as a part without provider fields doesn't.
    providers = [provider for provider in context.text_providers if 'provider_details' in provider] or (
        context.text_providers
    )
    text_provider: PartProviderMetadata = (
        providers[0] if providers and all(provider == providers[0] for provider in providers) else {}
    )
    context.result.append(
        AssistantMessage(
            id=_new_message_id(),
            content='\n'.join(context.text_content) if context.text_content else None,
            tool_calls=context.tool_calls_list if context.tool_calls_list else None,
            **text_provider_encrypted_value_kwargs(text_provider, supported=context.use_encrypted_value),
        )
    )
    context.result.extend(context.tool_messages)
    context.text_content = []
    context.text_providers = []
    context.tool_calls_list = []
    context.tool_messages = []


def _dump_text_part(part: TextPart, index: int, context: _DumpResponseContext) -> None:
    if context.tool_calls_list:
        _flush_assistant_content(context)
    # Check adjacency in the original parts, not the buffer: a part dropped from the dump still separates text.
    if index > 0 and isinstance(context.msg.parts[index - 1], TextPart):
        context.text_content[-1] += part.content
    else:
        context.text_content.append(part.content)
    if provider := part_provider_metadata(
        part,
        canonical_system=part_canonical_system(context.msg, part.provider_name),
        as_client_held=True,
    ):
        context.text_providers.append(provider)


def _dump_thinking_part(part: ThinkingPart, context: _DumpResponseContext) -> None:
    if not context.use_reasoning:
        return
    from ag_ui.core import ReasoningMessage

    _flush_assistant_content(context)
    encrypted = thinking_encrypted_metadata(
        part, canonical_system=part_canonical_system(context.msg, part.provider_name)
    )
    context.result.append(
        ReasoningMessage(
            id=_new_message_id(),
            content=part.content,
            encrypted_value=json.dumps(encrypted) if encrypted else None,
        )
    )


def _dump_tool_call_part(part: ToolCallPart, context: _DumpResponseContext) -> None:
    # A model sends a computer call back as the item or block its provider issued when `provider_details` hold it,
    # and Gemini's reply to a flagged call needs the result's `metadata`, which AG-UI doesn't carry. A load only
    # decorates the parts it builds without the carrier, so a computer call reloads without these fields and goes
    # back as the plain call and result it would without them.
    provider: PartProviderMetadata = (
        {}
        if part.tool_kind == COMPUTER_KIND.id
        else part_provider_metadata(
            part,
            canonical_system=part_canonical_system(context.msg, part.provider_name),
            as_client_held=True,
        )
    )
    context.tool_calls_list.append(
        ToolCall(
            id=part.tool_call_id,
            function=FunctionCall(name=part.tool_name, arguments=part.args_as_json_str()),
            **tool_kind_encrypted_value_kwargs(
                part.tool_kind, supported=context.use_encrypted_value, provider=provider
            ),
        )
    )


def _dump_native_tool_call_part(part: NativeToolCallPart, context: _DumpResponseContext) -> None:
    prefixed_id = '|'.join([BUILTIN_TOOL_CALL_ID_PREFIX, part.provider_name or '', part.tool_call_id])
    context.tool_calls_list.append(
        ToolCall(
            id=prefixed_id,
            function=FunctionCall(name=part.tool_name, arguments=part.args_as_json_str()),
            **tool_kind_encrypted_value_kwargs(part.tool_kind, supported=context.use_encrypted_value),
        )
    )
    if builtin_return := context.builtin_returns.get(part.tool_call_id):
        # Built-in tool-return files also ride inline in `ToolMessage.content` (see above).
        context.tool_messages.append(
            ToolMessage(
                id=_new_message_id(),
                content=dump_tool_return_content(builtin_return.content),
                tool_call_id=prefixed_id,
                error=client_error_text(builtin_return)
                if builtin_return.outcome in ERROR_OUTCOMES or builtin_return.outcome == 'denied'
                else None,
                **tool_kind_encrypted_value_kwargs(
                    builtin_return.tool_kind, outcome=builtin_return.outcome, supported=context.use_encrypted_value
                ),
            )
        )


def _dump_file_part(part: FilePart, context: _DumpResponseContext) -> None:
    if not context.preserve_file_data:
        return
    # AG-UI has no native file message type. We repurpose ActivityMessage
    # with a reserved `pydantic_ai_*` activity_type for round-trip fidelity.
    # See FileActivityContent.
    _flush_assistant_content(context)
    file_content: dict[str, object] = {
        'url': part.content.data_uri,
        'media_type': part.content.media_type,
    }
    if part.id is not None:
        file_content['id'] = part.id
    if part.provider_name is not None:
        file_content['provider_name'] = part.provider_name
    if part.provider_details is not None:
        file_content['provider_details'] = part.provider_details
    if (canonical_system := part_canonical_system(context.msg, part.provider_name)) is not None:
        file_content['canonical_system'] = canonical_system
    if part.content.vendor_metadata is not None:
        file_content['vendor_metadata'] = part.content.vendor_metadata
    context.result.append(
        ActivityMessage(
            id=_new_message_id(),
            activity_type=FILE_ACTIVITY_TYPE,
            content=file_content,
        )
    )


def _dump_response_compaction_part(part: CompactionPart, context: _DumpResponseContext) -> None:
    _flush_assistant_content(context)
    context.result.append(
        ActivityMessage(
            id=_new_message_id(),
            activity_type=COMPACTION_ACTIVITY_TYPE,
            content=compaction_payload(part, canonical_system=part_canonical_system(context.msg, part.provider_name)),
        )
    )
