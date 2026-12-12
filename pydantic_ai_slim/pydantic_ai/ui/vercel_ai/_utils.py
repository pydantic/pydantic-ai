"""Utilities for handling Pydantic AI and Vercel data streams."""

import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any, TypeAlias, cast, get_args

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from pydantic_ai._mcp_apps import get_mcp_app_tool_result
from pydantic_ai._utils import is_str_dict
from pydantic_ai.messages import (
    BaseToolReturnPart,
    Citation,
    ForceDownloadMode,
    ModelMessage,
    ModelResponse,
    ProviderDetailsDelta,
    TextPart,
    ToolReturnPart,
    WebCitationSource,
    tool_return_ta,
)
from pydantic_ai.ui._utils import (
    INTERNAL_METADATA_KEY,
    MCP_APPS_UI_TYPE,
    load_provider_details,
    mcp_app_ui_payload,
    without_internal_text_metadata,
)
from pydantic_ai.ui.vercel_ai.request_types import (
    DynamicToolApprovalRequestedPart,
    DynamicToolApprovalRespondedPart,
    DynamicToolInputAvailablePart,
    DynamicToolInputStreamingPart,
    DynamicToolOutputAvailablePart,
    DynamicToolOutputDeniedPart,
    DynamicToolOutputErrorPart,
    ToolApprovalRequestedPart,
    ToolApprovalResponded,
    ToolApprovalRespondedPart,
    ToolInputAvailablePart,
    ToolInputStreamingPart,
    ToolOutputAvailablePart,
    ToolOutputDeniedPart,
    ToolOutputErrorPart,
    UIMessage,
    UIMessagePart,
)
from pydantic_ai.ui.vercel_ai.response_types import (
    BaseChunk,
    DataChunk,
    FileChunk,
    ProviderMetadata,
    SourceDocumentChunk,
    SourceUrlChunk,
)
from pydantic_ai.usage import RunUsage

__all__ = []

TOOL_AVAILABILITY_DELTA_DATA_TYPE = 'data-tool-availability-delta'
"""Data chunk type for tool availability changes."""

CAPABILITY_LOAD_DELTA_DATA_TYPE = 'data-capability-load-delta'
"""Data chunk type for capabilities loaded from code."""

MODEL_SETTINGS_DELTA_DATA_TYPE = 'data-model-settings-delta'
"""Data chunk type for changes to the thinking effort in effect."""

COMPACTION_DATA_TYPE = 'data-compaction'
"""Data chunk type for compaction parts."""

MODEL_RESPONSE_REJECTED_DATA_TYPE = 'data-model-response-rejected'
"""Data chunk type for a streamed response that was rejected, closing the step that streamed it."""

ENQUEUED_MESSAGES_DATA_TYPE = 'data-enqueued-messages'
"""Data chunk type for messages delivered into the run by `RunContext.enqueue`, encoded as `UIMessage`s."""

MCP_APPS_DATA_TYPE = f'data-{MCP_APPS_UI_TYPE}'
"""Data chunk type for the MCP Apps data of a tool call, keyed by its tool call ID."""

CONVERSATION_SAVED_DATA_TYPE = 'data-conversation-saved'
"""Transient data chunk type for the entries a `conversation_store` save stored, sent after the run."""

PROVIDER_METADATA_KEY = 'pydantic_ai'


class _PydanticAIMessageMetadata(BaseModel):
    """Schema for the `pydantic_ai` key in `UIMessage.metadata`.

    Internal protocol contract for round-tripping framework-side `ModelMessage` fields
    through Vercel AI `UIMessage.metadata`. Adding a field here extends the wire format;
    field changes need a deprecation cycle.

    Only `timestamp` is carried. `UIMessage.metadata` is client-controlled, so dumping
    server fields can leak infrastructure details (e.g. `provider_url`) and loading them
    trusts client input (e.g. a forged `provider_response_id` chaining into another user's
    conversation via OpenAI's `previous_response_id='auto'`). Exposing more fields needs an
    explicit, user-controlled opt-in -- see https://github.com/pydantic/pydantic-ai/issues/5174.

    `include_usage` is one: the adapter then also writes `run_usage` under this key (see
    `_RunUsageReport`). It is never read back, so it isn't a field here, and `extra='ignore'`
    drops the copy the client sends back. Making it a field would load a client claim, which
    the trust rules in `ui/AGENTS.md` decide, and a malformed copy would then fail this model
    and drop the timestamp beside it.
    """

    model_config = ConfigDict(extra='ignore')

    timestamp: datetime | None = None


class _RunUsageReport(BaseModel):
    """One entry of the `run_usage` that `include_usage` adds under the `pydantic_ai` key of `UIMessage.metadata`.

    The token counts the message's model calls from one run reported, summed, and the number of those calls.
    `run_usage` keys each entry by a UUID derived from the run's id, so the report adds no run id of its own. A zero
    count is left out, as it is on AG-UI's `RUN_FINISHED` usage. Adding a field here extends the wire format.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_reasoning_tokens: int = 0
    requests: int = 0


def dump_run_usage(run_id: str | None, responses: Sequence[ModelResponse]) -> dict[str, dict[str, Any]]:
    """The `run_usage` entry for the model calls in `responses`, made by the run `run_id`.

    It is in the shape `dump_message_metadata` takes. Empty when the run has no id to key its entry by,
    or when the responses report neither input nor output tokens: a frontend can then tell usage that
    wasn't reported from usage that was zero.
    """
    if run_id is None:
        return {}
    usage = RunUsage()
    for response in responses:
        usage.incr(response.usage)  # usage-attribution: a sum reported to the client, not a run's usage
    if not (usage.input_tokens or usage.output_tokens):
        return {}
    report = _RunUsageReport(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        output_reasoning_tokens=usage.output_reasoning_tokens,
        requests=len(responses),
    )
    return {str(uuid.uuid5(uuid.NAMESPACE_OID, run_id)): report.model_dump(exclude_defaults=True)}


def tool_return_output(part: BaseToolReturnPart) -> Any:
    """Serialize a tool return's full content for `ToolOutputAvailablePart.output`.

    Vercel's `output` field is `Any`, so the full return — file data included — is always dumped inline
    and rehydrated on load through the `ToolReturnContent` union (`_validate_tool_output`). No gating.
    The same function serializes both the `dump_messages` history path and the live event stream
    (`tool-output-available`), so files survive either round-trip. The reserved `__pydantic_ai__` namespace of
    `TextContent` metadata stays server-side.
    """
    return tool_return_ta.dump_python(without_internal_text_metadata(part.content), mode='json')


def load_provider_metadata(provider_metadata: ProviderMetadata | None) -> dict[str, Any]:
    """Load the Pydantic AI metadata from the provider metadata."""
    return provider_metadata.get(PROVIDER_METADATA_KEY, {}) if provider_metadata else {}


def dump_provider_metadata(
    wrapper_key: str | None = PROVIDER_METADATA_KEY,
    **kwargs: ProviderDetailsDelta | ForceDownloadMode | str | list[Any] | None,
) -> dict[str, Any] | None:
    """Dump provider metadata from keyword arguments.

    Args:
        wrapper_key: The key to wrap the metadata in. Defaults to 'pydantic_ai'.
        **kwargs: The keyword arguments to dump.

    Returns:
        The dumped provider metadata.

    Examples:
        >>> dump_provider_metadata(id='test_id', provider_name='test_provider', provider_details={'test_detail': 1})
        {'pydantic_ai': {'id': 'test_id', 'provider_name': 'test_provider', 'provider_details': {'test_detail': 1}}}

        >>> dump_provider_metadata(wrapper_key='test', id='test_id', provider_name='test_provider', provider_details={'test_detail': 1})
        {'test': {'id': 'test_id', 'provider_name': 'test_provider', 'provider_details': {'test_detail': 1}}}

        >>> dump_provider_metadata(wrapper_key=None, id='test_id', provider_name='test_provider', provider_details={'test_detail': 1})
        {'id': 'test_id', 'provider_name': 'test_provider', 'provider_details': {'test_detail': 1}}
    """
    filtered = {k: v for k, v in kwargs.items() if v is not None}
    if wrapper_key:
        return {wrapper_key: filtered} if filtered else None
    else:
        return filtered if filtered else None


_citations_ta: TypeAdapter[list[Citation]] = TypeAdapter(list[Citation])
_citation_ta: TypeAdapter[Citation] = TypeAdapter(Citation)


def dump_citations(citations: Sequence[Citation] | None) -> list[dict[str, Any]] | None:
    """Dump citations to JSON-compatible data for a text part's provider metadata."""
    return _citations_ta.dump_python(list(citations), mode='json') if citations else None


def load_citations(data: object, text: str) -> list[Citation] | None:
    """Load citations from a text part's provider metadata.

    Provider metadata is client-controlled, so each citation that doesn't validate, or whose anchor doesn't fit in
    `text`, is dropped instead of failing the request. The text and the other citations still load.
    """
    if not isinstance(data, list):
        return None
    citations: list[Citation] = []
    for item in cast(list[object], data):
        try:
            citation = _citation_ta.validate_python(item)
        except ValidationError:
            continue
        if not citation.anchor or citation.anchor.end <= len(text):
            citations.append(citation)
    return citations or None


def _offset_citations(citations: Sequence[Citation], offset: int) -> list[Citation]:
    return [
        replace(
            citation,
            anchor=replace(citation.anchor, start=citation.anchor.start + offset, end=citation.anchor.end + offset),
        )
        if citation.anchor and offset
        else citation
        for citation in citations
    ]


def merged_text_citations(parts: Sequence[TextPart]) -> list[Citation]:
    """Citations of text parts merged into one UI text part, with anchors shifted onto the merged text."""
    citations: list[Citation] = []
    offset = 0
    for part in parts:
        citations.extend(_offset_citations(part.citations or [], offset))
        offset += len(part.content)
    return citations


def _offset_raw_citation(citation: object, offset: int) -> object:
    """Shift a provider citation's positions in the answer text, which only OpenAI Responses annotations hold.

    Other providers' raw citations either hold positions in the cited document, which merging doesn't move, or
    aren't sent back to the provider, so they're left as they are.
    """
    if not offset or not is_str_dict(citation):
        return citation
    if (
        citation.get('type') == 'url_citation'
        and isinstance(start := citation.get('start_index'), int)
        and isinstance(end := citation.get('end_index'), int)
    ):
        return {**citation, 'start_index': start + offset, 'end_index': end + offset}
    if citation.get('type') == 'file_citation' and isinstance(index := citation.get('index'), int):
        return {**citation, 'index': index + offset}
    return citation


def dump_text_metadata(
    parts: Sequence[TextPart], *, canonical_system_for: Callable[[str | None], str | None] | None = None
) -> dict[str, Any] | None:
    """Dump provider metadata for a UI text part holding one or more consecutive text parts.

    The UI text part loads back as one text part, so it keeps the first part's fields, as merged text always has, with
    every part's citations: ours with their anchors moved onto the merged text, and the provider's, which replay
    sends back, joined under `provider_details['citations']`. The provider name comes from a part with citations
    when the first part has none, since replay only sends back citations from the provider that produced them.
    `canonical_system_for` gives the `canonical_system` of the response the parts are in that applies to that provider.
    """
    first = parts[0]
    provider_name = first.provider_name or next((part.provider_name for part in parts if part.citations), None)
    provider_details = first.provider_details
    if len(parts) > 1:
        raw_citations: list[object] = []
        offset = 0
        for part in parts:
            citations = (part.provider_details or {}).get('citations')
            if part.provider_name == provider_name and isinstance(citations, list):
                raw_citations.extend(
                    _offset_raw_citation(citation, offset) for citation in cast(list[object], citations)
                )
            offset += len(part.content)
        if raw_citations:
            provider_details = {**(provider_details or {}), 'citations': raw_citations}
    return dump_provider_metadata(
        id=first.id,
        provider_name=provider_name,
        provider_details=provider_details,
        canonical_system=canonical_system_for(provider_name) if canonical_system_for is not None else None,
        citations=dump_citations(merged_text_citations(parts)),
    )


def load_text_part(text: str, provider_meta: dict[str, Any]) -> TextPart:
    """Load the text part a UI text part holds, from its text and provider metadata."""
    return TextPart(
        content=text,
        id=provider_meta.get('id'),
        provider_name=provider_meta.get('provider_name'),
        provider_details=load_provider_details(provider_meta.get('provider_details')),
        citations=load_citations(provider_meta.get('citations'), text),
    )


def iter_citation_source_chunks(citations: Iterable[Citation], seen_urls: set[str]) -> Iterator[SourceUrlChunk]:
    """Yield a `source-url` chunk for each web source URL not in `seen_urls`, adding it.

    Document sources have no chunk: Vercel AI's `source-document` requires a media type and title,
    which provider document citations don't reliably carry. They still round-trip with the text part.
    """
    for citation in citations:
        for source in citation.sources:
            if isinstance(source, WebCitationSource) and source.url not in seen_urls:
                seen_urls.add(source.url)
                yield SourceUrlChunk(source_id=source.url, url=source.url, title=source.title)


def dump_message_metadata(
    message: ModelMessage, *, run_usage: dict[str, dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Dump application metadata plus framework message fields into `UIMessage.metadata`.

    May return an empty dict for a `ModelRequest` with no application metadata, since
    `ModelRequest.timestamp` is optional. For a `ModelResponse` the result always contains
    at least `{'pydantic_ai': {'timestamp': ...}}` since `ModelResponse.timestamp` is set.
    A non-empty `run_usage`, from `dump_run_usage`, goes beside the timestamp.

    `UIMessage.metadata` is typed as `unknown` since AI SDK v5, so older frontends will
    silently ignore the field rather than reject the message.
    """
    metadata = (
        {key: value for key, value in message.metadata.items() if key != INTERNAL_METADATA_KEY}
        if message.metadata
        else {}
    )

    pydantic_metadata = _PydanticAIMessageMetadata(timestamp=message.timestamp)
    pydantic_metadata_dump = pydantic_metadata.model_dump(mode='json', exclude_defaults=True)
    if run_usage:
        pydantic_metadata_dump['run_usage'] = run_usage
    if pydantic_metadata_dump:
        metadata[PROVIDER_METADATA_KEY] = pydantic_metadata_dump
    return metadata


def apply_message_metadata(message: ModelMessage, metadata: object) -> None:
    """Load `UIMessage.metadata` back onto a Pydantic AI message.

    Only `timestamp` is restored from the `pydantic_ai` key; see `_PydanticAIMessageMetadata`
    for why other fields are excluded. Application metadata (non-`pydantic_ai` keys) is
    restored as-is onto `message.metadata`; an empty/missing app-side dict leaves any
    previously-attached `message.metadata` untouched, which matters when consecutive
    `UIMessage`s merge into the same `ModelRequest` and only one carries application fields.
    """
    if not is_str_dict(metadata):
        return

    raw_pydantic_metadata = metadata.get(PROVIDER_METADATA_KEY)
    if application_metadata := {
        key: value for key, value in metadata.items() if key not in (PROVIDER_METADATA_KEY, INTERNAL_METADATA_KEY)
    }:
        message.metadata = application_metadata

    if not is_str_dict(raw_pydantic_metadata):
        return

    try:
        pydantic_metadata = _PydanticAIMessageMetadata.model_validate(raw_pydantic_metadata)
    except ValidationError:
        return

    if pydantic_metadata.timestamp is not None:
        message.timestamp = pydantic_metadata.timestamp


# Data-carrying chunk types that have a direct UIMessagePart counterpart in the
# Vercel AI SDK (as of ai@6.0.57).  Protocol-control chunks (StartChunk,
# FinishChunk, StartStepChunk, ToolInputStartChunk, etc.) are excluded because
# they could corrupt the SSE stream state if injected from tool metadata.
# See: https://github.com/vercel/ai/blob/ai%406.0.57/packages/ai/src/ui/ui-messages.ts#L75
#
# If the Vercel AI SDK introduces new data-carrying UIMessagePart variants,
# the corresponding chunk type should be added here.
DataCarryingChunk: TypeAlias = DataChunk | SourceUrlChunk | SourceDocumentChunk | FileChunk
# The same types as a tuple, for `isinstance` callers outside this package such as Pydantic AI Harness.
DATA_CHUNK_TYPES: tuple[type[BaseChunk], ...] = get_args(DataCarryingChunk)
_data_carrying_chunk_ta: TypeAdapter[DataCarryingChunk] = TypeAdapter(DataCarryingChunk)


def iter_metadata_chunks(tool_result: ToolReturnPart) -> Iterator[DataCarryingChunk]:
    """Yield data-carrying chunks from `tool_result.metadata` (or `.content`).

    Used by both the streaming and dump paths. Only `DataCarryingChunk`s are
    yielded; protocol-control chunks are filtered out. MCP Apps data that
    `MCPToolset` attached becomes a single `data-mcp-apps` chunk.

    A JSON round trip (persisted message history, a durable tool result) turns a
    metadata chunk into a dict, so a metadata dict with a `type` key is validated
    back into a chunk. The `type` key keeps an unrelated dict like
    `{'url': ..., 'media_type': ...}` from matching `FileChunk`, whose `type` has a
    default. Tool content is model-facing output, so it is never rebuilt.
    """
    if (app := get_mcp_app_tool_result(tool_result.metadata)) is not None:
        yield DataChunk(type=MCP_APPS_DATA_TYPE, id=tool_result.tool_call_id, data=mcp_app_ui_payload(app))
        return

    possible = tool_result.metadata or tool_result.content
    from_metadata = bool(tool_result.metadata)

    def as_chunk(value: object) -> DataCarryingChunk | None:
        if isinstance(value, DataCarryingChunk):
            return value
        if from_metadata and is_str_dict(value) and 'type' in value:
            try:
                return _data_carrying_chunk_ta.validate_python(value)
            except ValidationError:
                pass
        return None

    if chunk := as_chunk(possible):
        yield chunk
    elif isinstance(possible, (str, bytes)):  # pragma: no branch
        # Avoid iterable check for strings and bytes.
        pass
    elif isinstance(possible, Iterable):  # pragma: no branch
        yield from filter(None, map(as_chunk, possible))  # pyright: ignore[reportUnknownArgumentType]


_TOOL_PART_TYPES = (
    ToolInputStreamingPart,
    ToolInputAvailablePart,
    ToolOutputAvailablePart,
    ToolOutputErrorPart,
    ToolApprovalRequestedPart,
    ToolApprovalRespondedPart,
    ToolOutputDeniedPart,
    DynamicToolInputStreamingPart,
    DynamicToolInputAvailablePart,
    DynamicToolOutputAvailablePart,
    DynamicToolOutputErrorPart,
    DynamicToolApprovalRequestedPart,
    DynamicToolApprovalRespondedPart,
    DynamicToolOutputDeniedPart,
)


_APPROVAL_RESPONDED_TYPES = (
    ToolApprovalRespondedPart,
    DynamicToolApprovalRespondedPart,
)


TOOL_OUTPUT_PART_TYPES = (
    ToolOutputAvailablePart,
    ToolOutputErrorPart,
    ToolOutputDeniedPart,
    DynamicToolOutputAvailablePart,
    DynamicToolOutputErrorPart,
    DynamicToolOutputDeniedPart,
)


def without_superseded_approvals(parts: list[UIMessagePart]) -> list[UIMessagePart]:
    """The parts of an assistant message, less each `approval-responded` part whose call also has an output part in it.

    `useChat` replaces a tool part in place as its call moves on, so a message holds one part per call. A conversation
    restored from a snapshot taken while an approved call ran can hold both parts for the same `toolCallId`: the output
    part is the call's current state, and the approval it answered is spent.
    """
    has_output = {part.tool_call_id for part in parts if isinstance(part, TOOL_OUTPUT_PART_TYPES)}
    return [
        part for part in parts if not (isinstance(part, _APPROVAL_RESPONDED_TYPES) and part.tool_call_id in has_output)
    ]


def iter_tool_approval_responses(
    messages: list[UIMessage],
) -> Iterator[tuple[str, ToolApprovalResponded]]:
    """Yield `(tool_call_id, approval)` for each responded tool approval in assistant messages.

    Only `approval-responded` parts are matched. `output-denied` parts have
    already been materialized into the message history by `load_messages()` and
    must not be re-processed as deferred results, and neither is an
    `approval-responded` part beside its call's output (see `without_superseded_approvals`).
    """
    for msg in messages:
        if msg.role == 'assistant':
            for part in without_superseded_approvals(msg.parts):
                if isinstance(part, _APPROVAL_RESPONDED_TYPES) and isinstance(part.approval, ToolApprovalResponded):
                    yield part.tool_call_id, part.approval
