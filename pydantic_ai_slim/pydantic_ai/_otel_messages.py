"""Type definitions of OpenTelemetry GenAI spec message parts.

Based on https://github.com/lmolkova/semantic-conventions/blob/eccd1f806e426a32c98271c3ce77585492d26de2/docs/gen-ai/non-normative/models.ipynb
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NotRequired, TypeAlias

from pydantic import JsonValue
from typing_extensions import TypedDict

if TYPE_CHECKING:
    from .messages import Authority


class CapabilityPartIdentity(TypedDict):
    """Who a capability part came from and the authority it reached the model with, recorded without content.

    Not part of the OpenTelemetry GenAI spec: set under `pydantic_ai.part` on each part a `CapabilityPart` renders to.
    """

    part_kind: Literal['capability']
    kind: str
    capability_id: str | None
    source: dict[str, str]
    authority: Authority


_IdentifiedPart = TypedDict('_IdentifiedPart', {'pydantic_ai.part': NotRequired[CapabilityPartIdentity]})
"""The key every message part may carry; declared this way because it isn't a Python identifier."""


class TextPart(_IdentifiedPart):
    type: Literal['text']
    content: NotRequired[str]
    # Not (currently?) part of the spec: `False` on a request-scoped system prompt an earlier request was
    # sent with, which the model doesn't see on this one
    visible: NotRequired[bool]
    capability_id: NotRequired[str]
    capability_kind: NotRequired[str]
    state_statement: NotRequired[Literal['baseline', 'delta', 'withdrawal']]
    # Not (currently?) part of the spec: set on text that records a state change the model doesn't see as written.
    # Its value is the recording part's `part_kind` (e.g. `'model-settings-delta'`), so a viewer can show it as an
    # event rather than a message.
    kind: NotRequired[Literal['model-settings-delta', 'capability-load-delta', 'tool-availability-delta']]


def text_part(content: str, *, include_content: bool) -> TextPart:
    """A text part, with its `content` only when content is included."""
    return TextPart(type='text', content=content) if include_content else TextPart(type='text')


class ToolCallPartOtelMetadata(TypedDict, total=False):
    """Typed metadata stored on `messages.BaseToolCallPart.otel_metadata` to inform OTel event rendering.

    Used by Logfire for rendering hints (e.g. syntax highlighting of code arguments).
    Not sent directly as part of OTel events; individual fields are extracted in `otel_message_parts()`.
    """

    code_arg_name: str
    code_arg_language: str


class ToolCallPart(_IdentifiedPart):
    type: Literal['tool_call']
    id: str
    name: str
    arguments: NotRequired[JsonValue]
    builtin: NotRequired[bool]  # Not (currently?) part of the spec, used by Logfire
    code_arg_name: NotRequired[str]  # Not (currently?) part of the spec, used by Logfire
    code_arg_language: NotRequired[str]  # Not (currently?) part of the spec, used by Logfire


class ToolCallResponsePart(_IdentifiedPart):
    type: Literal['tool_call_response']
    id: str
    name: str
    result: NotRequired[JsonValue]
    builtin: NotRequired[bool]  # Not (currently?) part of the spec, used by Logfire


class MediaUrlPart(_IdentifiedPart):
    type: Literal['image-url', 'audio-url', 'video-url', 'document-url']
    url: NotRequired[str]


class UriPart(_IdentifiedPart):
    """Part type for URIs following OpenTelemetry GenAI semantic conventions.

    Used in instrumentation version 4+ to align with the GenAI spec:
    https://opentelemetry.io/docs/specs/semconv/gen-ai/non-normative/examples-llm-calls/#multimodal-inputs-example

    The modality field is present for supported types (ImageUrl, AudioUrl, VideoUrl) but omitted for
    unsupported types (DocumentUrl) since the spec only defines image, audio, and video modalities.
    """

    type: Literal['uri']
    modality: NotRequired[Literal['image', 'audio', 'video']]
    uri: NotRequired[str]
    mime_type: NotRequired[str]


class FilePart(_IdentifiedPart):
    """Represents an external referenced file sent to the model by file id (OTel GenAI spec)."""

    type: Literal['file']
    modality: str
    file_id: NotRequired[str]
    mime_type: NotRequired[str]


class BinaryDataPart(_IdentifiedPart):
    type: Literal['binary']
    media_type: str
    content: NotRequired[str]


class BlobPart(_IdentifiedPart):
    """Part type for inline binary data following OpenTelemetry GenAI semantic conventions.

    Used in instrumentation version 4+ to align with the GenAI spec:
    https://opentelemetry.io/docs/specs/semconv/gen-ai/non-normative/examples-llm-calls/#multimodal-inputs-example

    The modality field is optional since it's inferred from media_type, which may fail for unknown MIME types.
    Only image, audio, and video modalities are included per the spec.
    """

    type: Literal['blob']
    modality: NotRequired[Literal['image', 'audio', 'video']]
    mime_type: NotRequired[str]
    content: NotRequired[str]


class ThinkingPart(_IdentifiedPart):
    type: Literal['thinking']
    content: NotRequired[str]


def thinking_part(content: str, *, include_content: bool) -> ThinkingPart:
    """A thinking part, with its `content` only when content is included."""
    return ThinkingPart(type='thinking', content=content) if include_content else ThinkingPart(type='thinking')


MessagePart: TypeAlias = 'TextPart | ToolCallPart | ToolCallResponsePart | MediaUrlPart | UriPart | FilePart | BinaryDataPart | BlobPart | ThinkingPart'


Role = Literal['system', 'user', 'assistant', 'tool']


class ChatMessage(TypedDict):
    role: Role
    parts: list[MessagePart]


InputMessages: TypeAlias = list[ChatMessage]


class OutputMessage(ChatMessage):
    finish_reason: NotRequired[str]


OutputMessages: TypeAlias = list[OutputMessage]
