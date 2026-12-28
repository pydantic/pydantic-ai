"""Vercel AI request types (UI messages).

Converted to Python from:
https://github.com/vercel/ai/blob/ai%406.0.57/packages/ai/src/ui/ui-messages.ts

Tool approval types (`ToolApprovalRequested`, `ToolApprovalResponded`) require AI SDK v6 or later.
"""

from abc import ABC
from typing import TYPE_CHECKING, Annotated, Any, Literal, Union, get_args

from pydantic import (
    Discriminator,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    StrictBool,
    Tag,
    model_serializer,
)

from ..._utils import is_str_dict
from ._models import CamelBaseModel

# Technically this is recursive union of JSON types; for simplicity, we call it Any
JSONValue = Any
ProviderMetadata = dict[str, dict[str, JSONValue]]
"""Provider metadata."""


class BaseUIPart(CamelBaseModel, ABC):
    """Abstract base class for all UI parts."""

    # The AI SDK types optional part fields as `field?: T`, so `validateUIMessages` rejects `null` for them.
    # `input`, `output` and `data` are typed `unknown`, so `null` is a real value there. `rawInput` is too,
    # but Pydantic AI never sets it and AI SDK 7 deprecates it, warning on any value that is present.
    # Only JSON output goes to the AI SDK, so Python-mode dumps keep their `None` fields.
    # No return annotation: one would replace the part's serialization JSON schema with a bare `object`.
    @model_serializer(mode='wrap')
    def _omit_unset_optional_fields(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo):
        data = handler(self)
        if not info.mode_is_json():
            return data
        return {key: value for key, value in data.items() if value is not None or key in ('input', 'output', 'data')}


class TextUIPart(BaseUIPart):
    """A text part of a message."""

    type: Literal['text'] = 'text'

    text: str
    """The text content."""

    state: Literal['streaming', 'done'] | None = None
    """The state of the text part."""

    provider_metadata: ProviderMetadata | None = None
    """The provider metadata."""


class ReasoningUIPart(BaseUIPart):
    """A reasoning part of a message."""

    type: Literal['reasoning'] = 'reasoning'

    id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    """UI part ID from the AI SDK client; not mapped to `ThinkingPart.id`."""

    text: str
    """The reasoning text."""

    state: Literal['streaming', 'done'] | None = None
    """The state of the reasoning part."""

    provider_metadata: ProviderMetadata | None = None
    """The provider metadata."""


class SourceUrlUIPart(BaseUIPart):
    """A source part of a message."""

    type: Literal['source-url'] = 'source-url'
    source_id: str
    url: str
    title: str | None = None
    provider_metadata: ProviderMetadata | None = None


class SourceDocumentUIPart(BaseUIPart):
    """A document source part of a message."""

    type: Literal['source-document'] = 'source-document'
    source_id: str
    media_type: str
    title: str
    filename: str | None = None
    provider_metadata: ProviderMetadata | None = None


class FileUIPart(BaseUIPart):
    """A file part of a message."""

    type: Literal['file'] = 'file'

    media_type: str
    """
    IANA media type of the file.
    @see https://www.iana.org/assignments/media-types/media-types.xhtml
    """

    filename: str | None = None
    """Optional filename of the file."""

    url: str
    """
    The URL of the file.
    It can either be a URL to a hosted file or a [Data URL](https://developer.mozilla.org/en-US/docs/Web/HTTP/Basics_of_HTTP/Data_URLs).
    """

    provider_metadata: ProviderMetadata | None = None
    """The provider metadata."""


class StepStartUIPart(BaseUIPart):
    """A step boundary part of a message."""

    type: Literal['step-start'] = 'step-start'


class DataUIPart(BaseUIPart):
    """Data part with dynamic type based on data name."""

    type: Annotated[str, Field(pattern=r'^data-')]
    id: str | None = None
    data: Any


class ToolApprovalRequested(CamelBaseModel):
    """Tool approval in requested state (awaiting user response)."""

    id: str
    """The approval request ID."""


class ToolApprovalResponded(CamelBaseModel):
    """Tool approval in responded state (user has approved or denied)."""

    id: str
    """The approval request ID."""

    approved: StrictBool
    """Whether the user approved the tool call.

    Deliberately strict: in Pydantic's default lax mode `{'approved': 1}` or `{'approved': 'true'}`
    would coerce to an approval, and this field is the client-controlled gate on tools declared
    `requires_approval=True`. A non-boolean value fails validation — and so rejects the whole
    request — instead of silently executing the call
    ([#6922](https://github.com/pydantic/pydantic-ai/issues/6922)).

    `ToolApproval` is an undiscriminated union, so rejecting here only denies because
    `CamelBaseModel`'s `extra='forbid'` stops the part re-matching `ToolApprovalRequested`
    (which upstream declares `approved?: never`). Relaxing either would reopen the gate.
    """

    reason: str | None = None
    """Optional reason for the approval or denial."""

    # The AI SDK types `reason` as optional, so JSON output omits it rather than sending `null`.
    # No return annotation: one would replace the serialization JSON schema with a bare `object`.
    @model_serializer(mode='wrap')
    def _omit_unset_reason(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo):
        data = handler(self)
        if info.mode_is_json() and self.reason is None:
            data.pop('reason', None)
        return data


ToolApproval = ToolApprovalRequested | ToolApprovalResponded
"""Union of tool approval states."""


# Tool part states as separate models
class ToolInputStreamingPart(BaseUIPart):
    """Tool part in input-streaming state."""

    type: Annotated[str, Field(pattern=r'^tool-')]
    tool_call_id: str
    title: str | None = None
    state: Literal['input-streaming'] = 'input-streaming'
    input: Any | None = None
    raw_input: str | None = None
    """The AI SDK's `rawInput` (added in `ai` 6.0.297): the argument text received so far.

    Not loaded: `input` already holds the partial arguments, and `dump_messages` never writes an
    `input-streaming` part.
    """
    input_encoding: Literal['json', 'text'] | None = None
    """The AI SDK's `inputEncoding` (added in `ai` 6.0.308): whether `raw_input` is JSON or plain text."""
    provider_executed: bool | None = None
    call_provider_metadata: ProviderMetadata | None = None
    approval: ToolApproval | None = None


class ToolInputAvailablePart(BaseUIPart):
    """Tool part in input-available state."""

    type: Annotated[str, Field(pattern=r'^tool-')]
    tool_call_id: str
    title: str | None = None
    state: Literal['input-available'] = 'input-available'
    input: Any | None = None
    provider_executed: bool | None = None
    call_provider_metadata: ProviderMetadata | None = None
    approval: ToolApproval | None = None


class ToolOutputAvailablePart(BaseUIPart):
    """Tool part in output-available state."""

    type: Annotated[str, Field(pattern=r'^tool-')]
    tool_call_id: str
    title: str | None = None
    state: Literal['output-available'] = 'output-available'
    input: Any | None = None
    output: Any | None = None
    provider_executed: bool | None = None
    call_provider_metadata: ProviderMetadata | None = None
    result_provider_metadata: ProviderMetadata | None = None
    """The AI SDK's `resultProviderMetadata` (added in `ai` 6.0.120).

    The `providerMetadata` of the chunk that gave the part its output.
    """
    preliminary: bool | None = None
    approval: ToolApproval | None = None


class ToolOutputErrorPart(BaseUIPart):
    """Tool part in output-error state."""

    type: Annotated[str, Field(pattern=r'^tool-')]
    tool_call_id: str
    title: str | None = None
    state: Literal['output-error'] = 'output-error'
    input: Any | None = None
    raw_input: Any | None = None
    error_text: str
    provider_executed: bool | None = None
    call_provider_metadata: ProviderMetadata | None = None
    result_provider_metadata: ProviderMetadata | None = None
    """The AI SDK's `resultProviderMetadata` (added in `ai` 6.0.120).

    The `providerMetadata` of the chunk that gave the part its error, such as a `tool-input-error` closeout.
    """
    approval: ToolApproval | None = None


class ToolApprovalRequestedPart(BaseUIPart):
    """Tool part in approval-requested state (awaiting user decision)."""

    type: Annotated[str, Field(pattern=r'^tool-')]
    tool_call_id: str
    title: str | None = None
    state: Literal['approval-requested'] = 'approval-requested'
    input: Any | None = None
    provider_executed: bool | None = None
    call_provider_metadata: ProviderMetadata | None = None
    approval: ToolApproval | None = None


class ToolApprovalRespondedPart(BaseUIPart):
    """Tool part in approval-responded state (user approved/denied, execution pending)."""

    type: Annotated[str, Field(pattern=r'^tool-')]
    tool_call_id: str
    title: str | None = None
    state: Literal['approval-responded'] = 'approval-responded'
    input: Any | None = None
    provider_executed: bool | None = None
    call_provider_metadata: ProviderMetadata | None = None
    approval: ToolApproval | None = None


class ToolOutputDeniedPart(BaseUIPart):
    """Tool part in output-denied state (tool was denied, terminal state)."""

    type: Annotated[str, Field(pattern=r'^tool-')]
    tool_call_id: str
    title: str | None = None
    state: Literal['output-denied'] = 'output-denied'
    input: Any | None = None
    provider_executed: bool | None = None
    call_provider_metadata: ProviderMetadata | None = None
    approval: ToolApproval | None = None


ToolUIPart = (
    ToolInputStreamingPart
    | ToolInputAvailablePart
    | ToolOutputAvailablePart
    | ToolOutputErrorPart
    | ToolApprovalRequestedPart
    | ToolApprovalRespondedPart
    | ToolOutputDeniedPart
)
"""Union of all tool part types."""


# Dynamic tool part states as separate models
class DynamicToolInputStreamingPart(BaseUIPart):
    """Dynamic tool part in input-streaming state."""

    type: Literal['dynamic-tool'] = 'dynamic-tool'
    tool_name: str
    tool_call_id: str
    title: str | None = None
    state: Literal['input-streaming'] = 'input-streaming'
    input: Any | None = None
    raw_input: str | None = None
    """The AI SDK's `rawInput` (added in `ai` 6.0.297): the argument text received so far.

    Not loaded: `input` already holds the partial arguments, and `dump_messages` never writes an
    `input-streaming` part.
    """
    input_encoding: Literal['json', 'text'] | None = None
    """The AI SDK's `inputEncoding` (added in `ai` 6.0.308): whether `raw_input` is JSON or plain text."""
    provider_executed: bool | None = None
    call_provider_metadata: ProviderMetadata | None = None
    approval: ToolApproval | None = None


class DynamicToolInputAvailablePart(BaseUIPart):
    """Dynamic tool part in input-available state."""

    type: Literal['dynamic-tool'] = 'dynamic-tool'
    tool_name: str
    tool_call_id: str
    title: str | None = None
    state: Literal['input-available'] = 'input-available'
    input: Any
    provider_executed: bool | None = None
    call_provider_metadata: ProviderMetadata | None = None
    approval: ToolApproval | None = None


class DynamicToolOutputAvailablePart(BaseUIPart):
    """Dynamic tool part in output-available state."""

    type: Literal['dynamic-tool'] = 'dynamic-tool'
    tool_name: str
    tool_call_id: str
    title: str | None = None
    state: Literal['output-available'] = 'output-available'
    input: Any
    output: Any
    provider_executed: bool | None = None
    call_provider_metadata: ProviderMetadata | None = None
    result_provider_metadata: ProviderMetadata | None = None
    """The AI SDK's `resultProviderMetadata` (added in `ai` 6.0.120).

    The `providerMetadata` of the chunk that gave the part its output.
    """
    preliminary: bool | None = None
    approval: ToolApproval | None = None


class DynamicToolOutputErrorPart(BaseUIPart):
    """Dynamic tool part in output-error state."""

    type: Literal['dynamic-tool'] = 'dynamic-tool'
    tool_name: str
    tool_call_id: str
    title: str | None = None
    state: Literal['output-error'] = 'output-error'
    input: Any
    error_text: str
    provider_executed: bool | None = None
    call_provider_metadata: ProviderMetadata | None = None
    result_provider_metadata: ProviderMetadata | None = None
    """The AI SDK's `resultProviderMetadata` (added in `ai` 6.0.120).

    The `providerMetadata` of the chunk that gave the part its error, such as a `tool-input-error` closeout.
    """
    approval: ToolApproval | None = None


class DynamicToolApprovalRequestedPart(BaseUIPart):
    """Dynamic tool part in approval-requested state (awaiting user decision)."""

    type: Literal['dynamic-tool'] = 'dynamic-tool'
    tool_name: str
    tool_call_id: str
    title: str | None = None
    state: Literal['approval-requested'] = 'approval-requested'
    input: Any
    provider_executed: bool | None = None
    call_provider_metadata: ProviderMetadata | None = None
    approval: ToolApproval | None = None


class DynamicToolApprovalRespondedPart(BaseUIPart):
    """Dynamic tool part in approval-responded state (user approved/denied, execution pending)."""

    type: Literal['dynamic-tool'] = 'dynamic-tool'
    tool_name: str
    tool_call_id: str
    title: str | None = None
    state: Literal['approval-responded'] = 'approval-responded'
    input: Any
    provider_executed: bool | None = None
    call_provider_metadata: ProviderMetadata | None = None
    approval: ToolApproval | None = None


class DynamicToolOutputDeniedPart(BaseUIPart):
    """Dynamic tool part in output-denied state (tool was denied, terminal state)."""

    type: Literal['dynamic-tool'] = 'dynamic-tool'
    tool_name: str
    tool_call_id: str
    title: str | None = None
    state: Literal['output-denied'] = 'output-denied'
    input: Any
    provider_executed: bool | None = None
    call_provider_metadata: ProviderMetadata | None = None
    approval: ToolApproval | None = None


DynamicToolUIPart = (
    DynamicToolInputStreamingPart
    | DynamicToolInputAvailablePart
    | DynamicToolOutputAvailablePart
    | DynamicToolOutputErrorPart
    | DynamicToolApprovalRequestedPart
    | DynamicToolApprovalRespondedPart
    | DynamicToolOutputDeniedPart
)
"""Union of all dynamic tool part types."""


UIMessagePart = (
    TextUIPart
    | ReasoningUIPart
    | ToolUIPart
    | DynamicToolUIPart
    | SourceUrlUIPart
    | SourceDocumentUIPart
    | FileUIPart
    | DataUIPart
    | StepStartUIPart
)
"""Union of all message part types."""


def _implied_tool_state(part: dict[str, object]) -> str:
    """The state of a tool part that leaves `state` out, which its other fields decide."""
    if 'errorText' in part or 'error_text' in part:
        return 'output-error'
    if not part.keys().isdisjoint(('output', 'preliminary', 'resultProviderMetadata', 'result_provider_metadata')):
        return 'output-available'
    return 'input-streaming'


def _part_tag(value: object) -> str | None:
    """Pick the one `UIMessagePart` model a part is validated against.

    An undiscriminated union reports every member's errors for each invalid part.
    """
    kind: object
    state: object
    if is_str_dict(value):
        kind = value.get('type')
        state = value['state'] if 'state' in value else _implied_tool_state(value)
    else:
        kind, state = getattr(value, 'type', None), getattr(value, 'state', None)
    if not isinstance(kind, str):
        return None
    if kind.startswith('data-'):
        return 'data'
    if kind == 'dynamic-tool' or kind.startswith('tool-'):
        family = 'dynamic-tool' if kind == 'dynamic-tool' else 'tool'
        return f'{family}:{state}' if isinstance(state, str) else family
    return kind


def _member_tag(model: type[BaseUIPart]) -> str:
    if model is DataUIPart:
        return 'data'
    if 'tool_call_id' in model.model_fields:
        family = 'dynamic-tool' if 'tool_name' in model.model_fields else 'tool'
        return f'{family}:{model.model_fields["state"].default}'
    return f'{model.model_fields["type"].default}'


if TYPE_CHECKING:
    _TaggedUIMessagePart = UIMessagePart
else:
    _TaggedUIMessagePart = Annotated[
        Union[tuple(Annotated[model, Tag(_member_tag(model))] for model in get_args(UIMessagePart))],  # noqa: UP007
        Discriminator(_part_tag),
    ]


class UIMessage(CamelBaseModel):
    """A message as displayed in the UI by Vercel AI Elements."""

    id: str
    """A unique identifier for the message."""

    role: Literal['system', 'user', 'assistant']
    """The role of the message."""

    metadata: Any | None = None
    """The metadata of the message."""

    parts: Annotated[list[_TaggedUIMessagePart], Field(fail_fast=True)]
    """
    The parts of the message. Use this for rendering the message in the UI.
    System messages should be avoided (set the system prompt on the server instead).
    They can have text parts.
    User messages can have text parts and file parts.
    Assistant messages can have text, reasoning, tool invocation, and file parts.
    """

    # The AI SDK types `metadata` as optional, so JSON output omits unset metadata rather than sending `null`.
    # An explicit `null` is kept: an app's `metadataSchema` may be nullable rather than optional.
    # No return annotation: one would replace the message's serialization JSON schema with a bare `object`.
    @model_serializer(mode='wrap')
    def _omit_unset_metadata(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo):
        data = handler(self)
        if info.mode_is_json() and self.metadata is None and 'metadata' not in self.model_fields_set:
            data.pop('metadata', None)
        return data


class SubmitMessage(CamelBaseModel, extra='allow'):
    """Submit message request."""

    trigger: Literal['submit-message'] = 'submit-message'
    id: str
    messages: Annotated[list[UIMessage], Field(fail_fast=True)]
    pydantic_ai_entry_id: str | None = None
    """Sent as `pydanticAiEntryId`: the last stored entry the client was told about, when the server stores the conversation.

    See [`UIAdapter.conversation_entry_id`][pydantic_ai.ui.UIAdapter.conversation_entry_id]. Not part of the AI SDK.
    """


class RegenerateMessage(CamelBaseModel, extra='allow'):
    """Ask the agent to regenerate a message."""

    trigger: Literal['regenerate-message']
    id: str
    messages: Annotated[list[UIMessage], Field(fail_fast=True)]
    message_id: str | None = None
    pydantic_ai_entry_id: str | None = None
    """Sent as `pydanticAiEntryId`; see [`SubmitMessage.pydantic_ai_entry_id`][pydantic_ai.ui.vercel_ai.request_types.SubmitMessage.pydantic_ai_entry_id]."""


RequestData = Annotated[SubmitMessage | RegenerateMessage, Discriminator('trigger')]
"""Union of all request data types."""
