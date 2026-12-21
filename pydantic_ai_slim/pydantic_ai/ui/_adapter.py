from __future__ import annotations

import inspect
import re
import warnings
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import aclosing
from copy import deepcopy
from dataclasses import KW_ONLY, Field, dataclass, field, replace
from functools import cached_property
from http import HTTPStatus
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    Literal,
    NoReturn,
    Protocol,
    Self,
    TypeAlias,
    cast,
    runtime_checkable,
)

from opentelemetry.trace import get_current_span
from pydantic import BaseModel, TypeAdapter, ValidationError
from pydantic_core import to_json, to_jsonable_python
from typing_extensions import TypeVar

from pydantic_ai import CancellationToken, DeferredToolRequests, DeferredToolResults, _instructions
from pydantic_ai._capability_loads import keep_capability_revocations
from pydantic_ai._conversation_marks import mark_stored
from pydantic_ai._deferred_capabilities import (
    code_unloaded_capability_ids,
    filter_revoked_loads,
    requires_load_approval,
    without_tool_removals,
)
from pydantic_ai._instrumentation import record_exception
from pydantic_ai._utils import copy_dataclass_fields, is_str_dict
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.agent.abstract import AgentMetadata
from pydantic_ai.capabilities import AbstractCapability, DurableTraits, ReinjectSystemPrompt
from pydantic_ai.capabilities._post_resolution import _PostResolutionGuard  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.conversation import Conversation
from pydantic_ai.conversation_store import ConversationConflict, ConversationEntry, ConversationStore
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    CapabilityLoadDeltaPart,
    CapabilityPart,
    CompactionPart,
    ForceDownloadMode,
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponseRejectedEvent,
    ModelSettingsDeltaPart,
    NativeToolCallPart,
    NativeToolReturnPart,
    RetryFeedbackPart,
    RetryInfo,
    StructuredContent,
    SystemPromptPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolRetryCause,
    ToolReturnPart,
    ToolUIVisibility,
    UserPromptPart,
    _dangling_tool_calls_by_response,  # pyright: ignore[reportPrivateUsage]
    _drop_compaction_parts,  # pyright: ignore[reportPrivateUsage]
    _is_request_compaction_part,  # pyright: ignore[reportPrivateUsage]
    _is_tool_result_part,  # pyright: ignore[reportPrivateUsage]
    _sanitize_messages,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.models import (
    KnownModelName,
    Model,
    ModelRequestContext,
    _standing_system_prompt_count,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.output import OutputDataT, OutputSpec
from pydantic_ai.run import AgentRunResult, AgentRunResultEvent
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.toolsets._deferred_capability_loader import LOAD_CAPABILITY_TOOL_NAME
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef

from ._event_stream import (
    DEFAULT_KEEPALIVE_INTERVAL,
    NativeEvent,
    OnCancelFunc,
    OnCompleteFunc,
    UIEventStream,
    dispatch_callback,
)
from ._messages_builder import MessagesBuilder
from ._utils import (
    get_ui_message_id,
    record_tool_ui_visibility,
    set_ui_message_id,
    tool_ui_visibilities,
    warn_client_held_history_with_hidden_tools,
    without_ui_message_id,
)

if TYPE_CHECKING:
    from types import FrameType

    from starlette.requests import Request
    from starlette.responses import Response, StreamingResponse


__all__ = [
    'UIAdapter',
    'StateHandler',
    'StateDeps',
    'DEFAULT_ALLOWED_CONTENT_TYPES',
]

RunInputT = TypeVar('RunInputT')
"""Type variable for protocol-specific run input types."""

MessageT = TypeVar('MessageT')
"""Type variable for protocol-specific message types."""

EventT = TypeVar('EventT')
"""Type variable for protocol-specific event types."""

StateT = TypeVar('StateT', bound=BaseModel)
"""Type variable for the state type, which must be a subclass of `BaseModel`."""

DispatchDepsT = TypeVar('DispatchDepsT')
"""TypeVar for deps to avoid awkwardness with unbound classvar deps."""

DispatchOutputDataT = TypeVar('DispatchOutputDataT')
"""TypeVar for output data to avoid awkwardness with unbound classvar output data."""

_TOOL_NAME_PATTERN = re.compile(r'[a-zA-Z0-9_-]{1,64}')
"""The tool-name shape accepted by the strictest supported model providers."""
_TOOL_AVAILABILITY_DELTA_PART_ADAPTER = TypeAdapter(ToolAvailabilityDeltaPart)
_CAPABILITY_LOAD_DELTA_PART_ADAPTER = TypeAdapter(CapabilityLoadDeltaPart)
_MODEL_SETTINGS_DELTA_PART_ADAPTER = TypeAdapter(ModelSettingsDeltaPart)
_RETRY_FEEDBACK_PART_ADAPTER = TypeAdapter(RetryFeedbackPart)


DEFAULT_ALLOWED_CONTENT_TYPES = frozenset({'application/json'})
"""Request media types [`UIAdapter.from_request()`][pydantic_ai.ui.UIAdapter.from_request] accepts by default.

This is a CSRF control, not content negotiation. A browser can send the three CORS-safelisted
content types (`text/plain`, `multipart/form-data`, `application/x-www-form-urlencoded`) — or no
content type at all — cross-origin with no preflight, and every one of them can carry a JSON body.
An endpoint that parses the body regardless of the header can therefore be driven by any page the
caller happens to have open, using whatever ambient credentials the browser attaches. Authenticating
the endpoint does not prevent that; that is what makes CSRF a distinct concern from the client-trust
boundary described in the [UI adapter trust model](https://pydantic.dev/docs/ai/ui/overview/#trust-model-for-client-submitted-messages).

`application/json` is not safelisted, so requiring it forces a preflight, which a cross-origin page
can only pass if the application's own CORS policy grants it. Legitimate frontends are unaffected:
both the AG-UI and Vercel AI SDK default transports send `application/json`, so a genuinely
cross-origin frontend is preflighted and admitted by the CORS middleware the application already runs.

This is an allowlist rather than a denylist of the safelisted types, because a denylist would miss
the no-content-type case and would silently stop covering anything added to the safelist later.
"""


def _check_content_type(request: Request, allowed_content_types: frozenset[str] | None) -> None:
    """Reject a request whose media type is not allowed, before its body is read.

    Raises a Starlette `HTTPException` with status 415, which Starlette and FastAPI render as a
    response on their own — unlike the `ValidationError` from body parsing, which
    [`dispatch_request`][pydantic_ai.ui.UIAdapter.dispatch_request] has to convert itself.

    Does nothing when `allowed_content_types` is `None`.
    """
    if allowed_content_types is None:
        return

    # Media types are case-insensitive, so normalize the configured entries too, not just the
    # request's. Comparing a lowercased request value against a raw allowlist rejects a valid
    # request whenever the caller wrote `APPLICATION/JSON`, and the 415 then names the very media
    # type the request already sent. Normalizing here also keeps that message honest, since it is
    # built from the same set the comparison uses.
    allowed = {allowed_type.strip().lower() for allowed_type in allowed_content_types}

    media_type = request.headers.get('content-type', '').split(';')[0].strip().lower()
    if media_type in allowed:
        return

    from starlette.exceptions import HTTPException

    expected = ', '.join(sorted(allowed))
    raise HTTPException(
        status_code=HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
        detail=f'Expected `Content-Type: {expected}`, got {media_type or "no content type"}',
    )


def validation_error_response(e: ValidationError) -> Response:
    """Build the 422 response returned when a UI request body fails validation."""
    from starlette.responses import Response

    try:
        content = e.json()
    except ValueError:
        # A body that isn't valid UTF-8 leaves the raw bytes on `input_value`, which
        # `e.json()` can't serialize — drop the echoed input so the client still gets its
        # 422 rather than a 500.
        content = e.json(include_input=False)
    return Response(
        content=content,
        media_type='application/json',
        status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
    )


def conversation_not_found_response() -> Response:
    """Build the 404 response returned when the request names a conversation `conversation_scope` can't reach."""
    from starlette.responses import Response

    return Response(
        content='{"detail":"Conversation not found."}',
        media_type='application/json',
        status_code=HTTPStatus.NOT_FOUND,
    )


def conversation_load_failed_response(e: UserError) -> Response:
    """Build the 500 response returned when a `conversation_store` fails before a run starts."""
    from starlette.responses import Response

    return Response(
        content=to_json({'detail': str(e)}),
        media_type='application/json',
        status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
    )


# TODO(v3): remove this helper along with the Vercel AI adapter's deprecated `preserve_file_data` alias (AG-UI's `preserve_file_data` is a separate, non-deprecated setting)
def resolve_allow_uploaded_files(
    allow_uploaded_files: bool, preserve_file_data: bool | None, *, stacklevel: int = 3
) -> bool:
    """Map the deprecated `preserve_file_data` argument onto `allow_uploaded_files`.

    Returns `allow_uploaded_files` unchanged when `preserve_file_data` is omitted (`None`).
    When `preserve_file_data` is passed, emits a [`PydanticAIDeprecationWarning`][pydantic_ai.exceptions.PydanticAIDeprecationWarning]
    and returns its value. Used by adapters that exposed the old `preserve_file_data` argument for
    honoring client-submitted uploaded files (now `allow_uploaded_files`).

    `stacklevel` selects the frame the warning points at. The default `3` is right for the
    `from_request`/`dispatch_request` classmethod paths (user → method → helper → `warn`). The
    constructor path (`__post_init__`) has an extra generated-`__init__` frame in between
    (user → `__init__` → `__post_init__` → helper → `warn`), so it passes `stacklevel=4`.
    """
    if preserve_file_data is None:
        return allow_uploaded_files
    warnings.warn(
        '`preserve_file_data` is deprecated; use `allow_uploaded_files` to honor client-submitted '
        'uploaded file references.',
        PydanticAIDeprecationWarning,
        stacklevel=stacklevel,
    )
    return preserve_file_data


_COMPACTION_PART_ADAPTER = TypeAdapter(CompactionPart)


def enqueued_messages_for_client(
    messages: Sequence[ModelMessage], *, manage_system_prompt: Literal['server', 'client']
) -> list[ModelMessage]:
    """The enqueued messages to stream to the frontend.

    When the server owns the system prompt, enqueued `SystemPromptPart`s stay on the server: the
    frontend's copy would come back lowered to user-level text next to the server's own, so sending it would only
    disclose it.
    Request-scoped ones stay on the server either way, as in `dump_messages`: they're for the model's
    current request only, and loaded back they'd become lasting system prompts. So do instruction changes
    and baselines, which are server-side operator state, and capability parts, which `dump_messages` keeps on
    the server too.
    """
    kept: list[ModelMessage] = []
    for message in messages:
        if not isinstance(message, ModelRequest):
            kept.append(message)
            continue
        parts = [
            part
            for part in message.parts
            if not isinstance(part, (InstructionDeltaPart, InstructionBaselinePart, CapabilityPart))
            and (
                not isinstance(part, SystemPromptPart) or (manage_system_prompt == 'client' and part.scope != 'request')
            )
        ]
        if not parts:
            continue
        if len(parts) != len(message.parts):
            message = replace(message, parts=parts)
        kept.append(message)
    return kept


def compaction_payload(part: CompactionPart, *, canonical_system: str | None = None) -> dict[str, Any]:
    """Serialize a compaction part as a UI payload, omitting fields whose value is `None`.

    The payload is faithful — `provider_details` travels verbatim, provenance stamp included.
    Trust is enforced on the load side: client-submitted messages pass through
    [`sanitize_messages`][pydantic_ai.messages.sanitize_messages], which strips the stamp.
    `canonical_system` is the response's, from `part_canonical_system`. `encrypted_content` travels in
    `provider_details`, which mirrors it, and loads back into the field.
    """
    # TODO(v3): add `encrypted_content` when `provider_details` stops mirroring it.
    return {
        key: value
        for key, value in {
            'content': part.content,
            'kind': part.kind,
            'id': part.id,
            'provider_name': part.provider_name,
            'provider_details': part.provider_details,
            'canonical_system': canonical_system,
            'metadata': part.metadata,
        }.items()
        if value is not None
    }


def part_canonical_system(response: ModelResponse, provider_name: str | None) -> str | None:
    """The response's `canonical_system` to carry beside a part from `provider_name`, if it applies to that part.

    [`ModelResponse.canonical_system`][pydantic_ai.messages.ModelResponse.canonical_system] applies to the parts
    whose `provider_name` is the response's. UI protocols have no channel for the response's own provider
    identity, so it rides with each part's `provider_name` instead, and `restore_canonical_system` puts it
    back on load.
    """
    if provider_name is not None and provider_name == response.provider_name:
        return response.canonical_system
    return None


def restore_canonical_system(builder: MessagesBuilder, provider_name: object, canonical_system: object) -> None:
    """Restore the `canonical_system` a part just added to `builder` carried onto the response that holds it.

    The response also gets that part's `provider_name`, which is what makes the stamp apply to the part. The claim
    is client-echoed, like the part's own `provider_name`, `signature` and `provider_details` it sits beside: it
    only decides which of the client's parts are sent to which system, never what they hold. Parts from two
    responses can load into one; a part from another provider than the first claim's keeps being judged by
    its name, and a conflicting claim for the same provider clears the stamp so its parts are too.
    """
    if not isinstance(provider_name, str) or not isinstance(canonical_system, str):
        return
    response = builder.messages[-1]
    # A part with a `provider_name` always goes to a response.
    assert isinstance(response, ModelResponse)
    if response.provider_name is None:
        response.provider_name = provider_name
        response.canonical_system = canonical_system
    elif response.provider_name == provider_name and response.canonical_system != canonical_system:
        response.canonical_system = None


def compaction_part_from_payload(payload: Mapping[str, Any]) -> CompactionPart | None:
    """Build a [`CompactionPart`][pydantic_ai.messages.CompactionPart] from a UI payload.

    Like `tool_availability_delta_from_payload`, validation here is shape hygiene at the UI
    boundary, not a security gate: malformed data returns `None` and the part is skipped, rather
    than raising out of `load_messages` and taking the whole request with it. Skipping — instead of
    degrading to an empty part — is deliberate: even an empty `CompactionPart` acts as a visibility
    boundary for [`post_compaction_window`][pydantic_ai.messages.post_compaction_window] (which
    ignores `provider_name`), resetting derived state like tool discovery, so it would not be
    inert. The cost is that a corrupted-in-transit valid boundary un-compacts the conversation —
    acceptable, since the protocol history still holds the plaintext messages and the window merely
    re-inflates until the next compaction.
    """
    try:
        return _COMPACTION_PART_ADAPTER.validate_python(payload)
    except ValidationError:
        return None


_STRUCTURED_CONTENT_ADAPTER: TypeAdapter[StructuredContent] = TypeAdapter(StructuredContent)


def structured_content_payload(item: StructuredContent) -> dict[str, Any]:
    """The part of a structured content item a UI protocol has no field for, to carry beside its text.

    The item is sent as an ordinary text part holding its `content`, so a frontend shows it like any other user
    text; this payload rides along in that part's metadata. The value is dumped as JSON-compatible data, and
    `tag` and `description` are omitted when unset. Like `TextContent.metadata`, `metadata` does not travel.
    """
    payload: dict[str, Any] = {'value': to_jsonable_python(item.value)}
    if item.tag is not None:
        payload['tag'] = item.tag
    if item.description is not None:
        payload['description'] = item.description
    return payload


def structured_content_from_payload(payload: object, text: str) -> StructuredContent | str:
    """Rebuild a [`StructuredContent`][pydantic_ai.messages.StructuredContent] from a text part and its payload.

    The text part's own text is the item's `content`, so what the frontend showed is what the model is sent.
    Like `compaction_part_from_payload`, validation here is shape hygiene at the UI boundary, not a security gate:
    the item is user content, which the client could send as text anyway. A malformed payload leaves the plain
    text, rather than raising out of `load_messages` and taking the whole request with it.
    """
    if not is_str_dict(payload):
        return text
    fields = {key: payload[key] for key in ('value', 'tag', 'description') if key in payload}
    try:
        return _STRUCTURED_CONTENT_ADAPTER.validate_python({**fields, 'content': text})
    except ValidationError:
        return text


def is_request_compaction_part(part: CompactionPart) -> bool:
    """Whether *part* can sit in a `ModelRequest`: a summary no provider produced, with no provider data."""
    return _is_request_compaction_part(part)


def tool_availability_delta_payload(part: ToolAvailabilityDeltaPart) -> dict[str, Any]:
    """Serialize a [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart] for a UI data channel.

    `tools_removed` stays on the server: it names the tools of a capability the application unloaded, which is
    server-side policy, and `sanitize_messages` resets it on every part a client sends back anyway.
    """
    return {'added': part.tools_added, 'tool_call_id': part.tool_call_id}


def tool_availability_delta_from_payload(payload: Mapping[str, Any]) -> ToolAvailabilityDeltaPart:
    """Build a [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart] from a UI payload.

    Client-driven tool availability is intentional. Validation here is shape hygiene at the UI
    boundary, not a security gate: malformed data renders an empty change rather than raising out of
    `load_messages` and taking the whole request with it.
    """
    try:
        part = _TOOL_AVAILABILITY_DELTA_PART_ADAPTER.validate_python(payload)
    except ValidationError:
        return ToolAvailabilityDeltaPart()
    part.tools_added = [name for name in part.tools_added if _TOOL_NAME_PATTERN.fullmatch(name)]
    # A removal is the server's record of an unload, which it never sends: one a client sends is ignored.
    part.tools_removed = []
    if part.tool_call_id is not None and not part.tool_call_id.strip():
        part.tool_call_id = None
    return part


RejectedResponseOutcome: TypeAlias = Literal['retried', 'replaced']
"""What followed a rejected response, as a UI rejection payload's `outcome` reports it: `'retried'` when the model was
asked again, or `'replaced'` when a capability or another attempt at the request answered instead."""


def model_response_rejected_payload(event: ModelResponseRejectedEvent) -> dict[str, Any]:
    """Serialize a [`ModelResponseRejectedEvent`][pydantic_ai.messages.ModelResponseRejectedEvent] for a UI data channel.

    The payload says which response was rejected and how, so a frontend can set its output apart from what follows:
    its `outcome`, with the retry's `cause` when the model was asked again. The feedback the model is asked again
    with is left out: it's addressed to the model, and can say what an output validator checks for.
    """
    reason = event.reason
    payload: dict[str, Any] = {'run_step': event.run_step, 'attempt': event.attempt}
    outcome: RejectedResponseOutcome
    if isinstance(reason, RetryFeedbackPart):
        outcome = 'retried'
        payload.update(outcome=outcome, cause=reason.retry.cause)
    else:
        outcome = 'replaced'
        payload.update(outcome=outcome)
    return payload


def capability_load_delta_payload(part: CapabilityLoadDeltaPart) -> dict[str, Any]:
    """Serialize a [`CapabilityLoadDeltaPart`][pydantic_ai.messages.CapabilityLoadDeltaPart] for a UI data channel.

    The part rides through the client like a `ToolAvailabilityDeltaPart`, because it's what keeps a capability
    loaded from code loaded: leaving it out would unload the capability on the request after a round trip. An unload
    rides along too, as `unloaded` when there is one, for the client to show; `sanitize_messages` never takes one back
    from a client, as unloads are enforced from the history the server holds. Whether the model can load it again,
    `reloadable`, stays on the server: it's the application's policy, and a client couldn't send it back either.
    """
    payload: dict[str, Any] = {'loaded': part.loaded, 'tool_call_id': part.tool_call_id}
    if part.unloaded:
        payload['unloaded'] = part.unloaded
    return payload


def capability_load_delta_from_payload(payload: Mapping[str, Any]) -> CapabilityLoadDeltaPart | None:
    """Build a [`CapabilityLoadDeltaPart`][pydantic_ai.messages.CapabilityLoadDeltaPart] from a UI payload, or `None` if it changes nothing.

    Client-driven like `tool_availability_delta_from_payload`, and no more than a client could already do by
    sending a `load_capability` call and its return: a capability ID isn't sent to the model, and one the run
    doesn't register as an on-demand capability loads nothing. An unload is less than a client could do by leaving
    out a load's records.
    """
    try:
        part = _CAPABILITY_LOAD_DELTA_PART_ADAPTER.validate_python(
            {
                'loaded': payload.get('loaded'),
                'unloaded': payload.get('unloaded') or [],
                # `reloadable` is the server's policy, which it never sends: one a client sends is ignored.
                'tool_call_id': payload.get('tool_call_id'),
            }
        )
    except ValidationError:
        return None
    part.loaded = [capability_id for capability_id in part.loaded if capability_id]
    part.unloaded = [capability_id for capability_id in part.unloaded if capability_id]
    if not part.loaded and not part.unloaded:
        return None
    if part.tool_call_id is not None and not part.tool_call_id.strip():
        part.tool_call_id = None
    return part


def model_settings_delta_payload(part: ModelSettingsDeltaPart) -> dict[str, Any]:
    """Serialize a [`ModelSettingsDeltaPart`][pydantic_ai.messages.ModelSettingsDeltaPart] for a UI data channel.

    The part rides through the client like a `ToolAvailabilityDeltaPart`, because the request after a round trip
    has to send the settings changes, and the request-level settings, that the earlier requests were sent with:
    leaving it out would change the prompt cache prefix.
    """
    return {'settings': dict(part.settings), 'top_level': part.top_level}


def model_settings_delta_from_payload(payload: Mapping[str, Any]) -> ModelSettingsDeltaPart | None:
    """Build a [`ModelSettingsDeltaPart`][pydantic_ai.messages.ModelSettingsDeltaPart] from a UI payload, or `None` if it's malformed.

    Client-driven like `tool_availability_delta_from_payload`, and bounded: each setting is validated against
    `RecordedModelSettings` (an effort against the effort levels; unknown keys are dropped), and a forged change
    is superseded by the one the next request records for the settings the server actually resolves.
    """
    try:
        part = _MODEL_SETTINGS_DELTA_PART_ADAPTER.validate_python(
            {'settings': payload.get('settings'), 'top_level': payload.get('top_level', False)}
        )
    except ValidationError:
        return None
    # A change records at least one setting, and only a window's opening part goes back to no effort level.
    if not part.settings or ('thinking' in part.settings and part.settings['thinking'] is None and not part.top_level):
        return None
    return part


def retry_feedback_payload(part: RetryFeedbackPart) -> dict[str, Any]:
    """Serialize a [`RetryFeedbackPart`][pydantic_ai.messages.RetryFeedbackPart] for a metadata channel.

    Both protocols dump harness retry feedback as a plain message, whose text is lossy — it says
    nothing about the `retry.cause` that chose its voice — and indistinguishable from a message the client
    wrote. So the part itself rides alongside it under a `retry_feedback` key in the metadata channel
    each protocol already uses for Pydantic AI continuity claims (Vercel AI's `providerMetadata`,
    AG-UI's `encrypted_value`), and that is what `load_messages` reconstructs from.

    Each error's `ctx` is dropped, so this channel discloses no more than the text beside it: `ctx`
    can hold whatever a `field_validator` was given as context, the rendered feedback never carries
    it, and the client reads and echoes this channel. Nothing reads it back — the part is
    reconstructed only to be rendered.
    """
    return _RETRY_FEEDBACK_PART_ADAPTER.dump_python(part, mode='json', exclude={'content': {'__all__': {'ctx'}}})


_TOOL_RETRY_INFO_ADAPTER: TypeAdapter[RetryInfo[ToolRetryCause]] = TypeAdapter(RetryInfo[ToolRetryCause])


def tool_retry_payload(retry: RetryInfo[ToolRetryCause]) -> dict[str, Any]:
    """Serialize a retried tool return's [`retry`][pydantic_ai.messages.ToolReturnPart.retry] for a metadata channel."""
    return _TOOL_RETRY_INFO_ADAPTER.dump_python(retry, mode='json', exclude_none=True)


def parse_tool_retry(value: object) -> RetryInfo[ToolRetryCause] | None:
    """Read a retried tool return's `retry` claim from a client-echoed metadata channel.

    The claim is untrusted coming back in, so anything that doesn't validate, such as an unknown
    cause, reads as `None`. It's metadata for the application only and never reaches the model, so a
    forged one can mislead an audit but not the run.
    """
    try:
        return _TOOL_RETRY_INFO_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def retry_feedback_from_payload(payload: object) -> RetryFeedbackPart | None:
    """Rebuild the `RetryFeedbackPart` a dumped message claims to have been made from, or `None`.

    `None` for anything that doesn't validate — including the absent payload of a system message the
    client wrote — so only a message carrying the adapter's own marker can load as harness feedback.

    Like every claim in that channel the marker is client-echoed, so it proves origin no more than a
    `tool_kind` claim does: it separates our own dumped feedback from ordinary client system text, and
    [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] is what keeps a forged one from
    reaching the model when the server owns the system prompt.
    """
    try:
        return _RETRY_FEEDBACK_PART_ADAPTER.validate_python(payload)
    except ValidationError:
        return None


def _warn_on_repeated_client_messages(
    message_history: Sequence[ModelMessage], client_messages: Sequence[ModelMessage]
) -> None:
    """Warn under `manage_message_history='client'` when client messages repeat ones `message_history` has, by UI id.

    Only a history that went through an adapter carries UI message ids, so one built any other way,
    such as by hand or from `agent.run()`, never warns: nothing tells its messages apart from the client's.
    """
    stored_ids = {get_ui_message_id(message) for message in message_history} - {None}
    if repeated := sum(get_ui_message_id(message) in stored_ids for message in client_messages):
        warnings.warn(
            f'{repeated} client-submitted message(s) already appear in `message_history`, so the model sees '
            f"them twice. If `message_history` holds the whole conversation, set `manage_message_history='server'` "
            f"to use only the client's new turn.",
            UserWarning,
            stacklevel=4,
        )


@dataclass
class _ServerHeldTurn:
    """What a run under `manage_message_history='server'` continues from, and what the client adds to it."""

    history: list[ModelMessage]
    """The stored history the run continues: all of it, or the part before a resubmission's cut.

    After a cut, it ends with a request holding the tool results the cut request carried, if it had any.
    """
    new_turn: list[ModelMessage]
    """The client's new turn, without tool results for calls that aren't pending, compaction parts, or capability loads.

    Not yet sanitized: `UIAdapter.sanitize_messages` still has to run on it.
    """
    cut_at: int | None = None
    """The index of the stored request a resubmitted message replaces, or `None` when the new turn is appended.

    `history[:cut_at]` is the part of the stored history the run keeps as it is.
    """
    pending: set[str] = field(default_factory=set[str])
    """The ids of the tool calls `history` is waiting on that the new turn leaves unanswered.

    Only these can be approved, denied or answered by `deferred_tool_results`.
    """


def _revoked_capability_ids(messages: Sequence[ModelMessage]) -> set[str]:
    """The capabilities the application unloaded for good in `messages`, which neither the model nor a client can load."""
    return {id_ for id_, reloadable in code_unloaded_capability_ids(messages).items() if not reloadable}


def _drop_revoked_capability_loads(
    messages: Sequence[ModelMessage], revoked: set[str], trusted_history: Sequence[ModelMessage] = ()
) -> list[ModelMessage]:
    """Drop the loads of the `revoked` capabilities from client-supplied messages: `CapabilityLoadDeltaPart`s and `load_capability` exchanges.

    A capability the application unloaded for good can't be loaded again by the model, so a client-supplied record
    of a load, which would end the unload, mustn't either. The exchanges dropped are those of the calls that name a
    revoked capability, whether the client supplied the call or `trusted_history` holds it, so a client can't answer a
    trusted load call with a return of its own. A part left with no loads and no unloads is dropped, and so is a
    message left with no parts.
    """
    if not revoked:
        return list(messages)
    return filter_revoked_loads((*trusted_history, *messages), revoked, client_start=len(trusted_history))


def _take_new_turn(
    message_history: Sequence[ModelMessage],
    client_messages: Sequence[ModelMessage],
    *,
    regenerate: bool = False,
    waiting_on: DeferredToolRequests | None = None,
) -> _ServerHeldTurn:
    """Take the client's new turn under `manage_message_history='server'`, and the stored history it continues.

    The new turn is the client's requests after its last response. When its first message has the UI
    message id of a stored request with a user prompt, the client resubmitted that message, as a
    regenerate, an edit or a retried submit does, and the stored history is cut just before it, so the
    run replaces that turn. Only a user prompt can be resubmitted: a client can't cut the history at any
    other request whose id it knows. The tool results the cut request carries stay, as the server
    recorded them: a run merges the results of the calls before it into the client's next request.

    `regenerate` says the request asks to regenerate an answer, which is only possible for a message
    the stored history holds. When it doesn't, a `UserError` says so rather than adding a turn: the
    server never stored that message, as when its run failed or was stopped and the client retries it,
    or the client holds a different conversation than the server, as a client in a stale tab does.
    Without the client's assistant ids, the two can't be told apart.

    Tool results in the new turn are kept only for calls the stored history's last response is still
    waiting on, and a kept `ToolReturnPart` is rebuilt from the stored call it answers, so it takes that call's tool
    name, not the one the client sent. A deprecated `RetryPromptPart`, which no built-in adapter loads, is kept as
    sent. Two kinds of result are dropped without a warning, because an honest client sends them: copies of the
    results kept from the cut request, and results for calls of the last response that the history already
    answers, which a plain continuation sends when it echoes the stored history back. Other results drop with
    one. Compaction parts are never kept, as
    the client doesn't own the history they would cut off. See `_drop_compaction_parts`. Nor are
    `CapabilityLoadDeltaPart`s: the stored history has the loads the server recorded, and a client-supplied one would
    load a capability no part of the run loaded, as a client-made `load_capability` exchange would if it weren't
    dropped with the response it's in. For the same reason, a result for a pending `load_capability` call is dropped
    with a warning: only the server's loader completes a load, after its checks, such as the user's approval for a
    capability with `defer_loading='require_approval'`. The call stays pending, so the run executes or pauses it again.
    A client's return for a stored `load_capability` call naming a capability the application unloaded for good is
    dropped too, so the call stays pending: see `_drop_revoked_capability_loads`.

    An unload the application made for good (`reloadable=False`) that the cut drops is recorded again at the end of
    the kept history, after the last load of its capability, as a compaction does: only the application can end it,
    and a client resubmitting an earlier message mustn't. A reloadable unload the cut drops stays dropped, as it
    would for an application that runs from an earlier point of the history itself.

    `waiting_on` is the stored conversation's deferred tool requests, when a conversation store says what
    each pending call is waiting for: a tool result is then kept only for a call waiting on one, not for a
    call waiting on an approval.
    """
    last_response = max((i for i, m in enumerate(client_messages) if isinstance(m, ModelResponse)), default=-1)
    new_turn = client_messages[last_response + 1 :]

    history = list(message_history)
    # Read from the whole stored history: a resubmission must not end an unload the application made for good.
    revoked = _revoked_capability_ids(history)
    resubmitted_results: set[str] = set()
    ui_message_id = get_ui_message_id(new_turn[0]) if new_turn else None
    cut_at = _resubmitted_request_index(history, ui_message_id)
    if cut_at is not None:
        history, resubmitted_results = _cut_history(history, cut_at)
        history = keep_capability_revocations(message_history, history, index=len(history), deferred_ids=None)
    elif regenerate:
        raise UserError(
            f'The message to regenerate ({ui_message_id!r}) is not in the stored conversation. Either the server never '
            f'stored it, as when the run that answered it failed or was stopped, or the client holds a different '
            f'conversation than the server, as a client in a stale tab does. Send the message again as a new one, '
            f'or reload the conversation from the server.'
        )

    new_turn = _drop_revoked_capability_loads(new_turn, revoked, history)
    calls = {call.tool_call_id: call for call in pending_tool_calls(history)}
    pending = set(calls)
    answerable = _waiting_for_results(pending, waiting_on)
    quiet_call_ids = resubmitted_results | answered_tool_call_ids(history)
    kept: list[ModelMessage] = []
    dropped = 0
    for message in new_turn:
        assert isinstance(message, ModelRequest)
        parts, message_dropped = _answering_parts(message, calls, answerable, pending, quiet_call_ids)
        dropped += message_dropped
        if parts == message.parts:
            kept.append(message)
        elif parts:
            kept.append(replace(message, parts=parts))
    if dropped:
        warn_dropped_tool_results(dropped, stacklevel=5)
    return _ServerHeldTurn(history, _drop_compaction_parts(kept), cut_at, pending)


def _resubmitted_request_index(history: Sequence[ModelMessage], ui_message_id: str | None) -> int | None:
    """The index of the stored request with a user prompt that the message with `ui_message_id` resubmits, if any."""
    if ui_message_id is None:
        return None
    return next(
        (
            i
            for i, m in enumerate(history)
            if isinstance(m, ModelRequest)
            and get_ui_message_id(m) == ui_message_id
            and any(isinstance(part, UserPromptPart) for part in m.parts)
        ),
        None,
    )


def _cut_history(history: list[ModelMessage], cut_at: int) -> tuple[list[ModelMessage], set[str]]:
    """`history` cut before the resubmitted request at `cut_at`, and the call ids of the tool results it keeps from it.

    The tool results the cut request carries, if any, stay as a request of their own at the end.
    """
    cut, history = history[cut_at], history[:cut_at]
    if results := [part for part in cut.parts if _is_tool_result_part(part)]:
        history.append(ModelRequest(parts=results))
        return history, {part.tool_call_id for part in results}
    return history, set()


def _answering_parts(
    message: ModelRequest,
    calls: Mapping[str, ToolCallPart],
    answerable: set[str],
    pending: set[str],
    quiet_call_ids: set[str],
) -> tuple[list[ModelRequestPart], int]:
    """The parts of a new-turn `message` that `_take_new_turn` keeps, and how many tool results it drops with a warning.

    Each kept tool result answers its call, so the call is discarded from `answerable` and `pending`. A kept
    `ToolReturnPart` that doesn't match that call, found by its id in `calls`, is rebuilt from it, so it takes the
    stored call's tool name.
    A result whose call is in `quiet_call_ids` drops without a warning: the calls of the cut request's
    results, and the calls of the stored history's last response that the history already answers.
    """
    parts: list[ModelRequestPart] = []
    dropped = 0
    for part in message.parts:
        if isinstance(part, CapabilityLoadDeltaPart):
            continue
        part = without_tool_removals(part)
        if _is_tool_result_part(part):
            if part.tool_call_id not in answerable:
                dropped += part.tool_call_id not in quiet_call_ids
                continue
            answerable.discard(part.tool_call_id)
            pending.discard(part.tool_call_id)
            call = calls[part.tool_call_id]
            # TODO(v3): drop the `ToolReturnPart` check along with `RetryPromptPart`, which no built-in adapter loads.
            if isinstance(part, ToolReturnPart) and (part.tool_name, part.tool_kind) != (
                call.tool_name,
                call.tool_kind,
            ):
                # `replace` would keep the class the client's part was loaded as.
                part = copy_dataclass_fields(part, ToolReturnPart, tool_name=call.tool_name, tool_kind=call.tool_kind)
        parts.append(part)
    return parts, dropped


def _waiting_for_results(pending: set[str], waiting_on: DeferredToolRequests | None) -> set[str]:
    """The `pending` calls a tool result may answer: all of them, or with `waiting_on`, those waiting on a result.

    Without `waiting_on` it's `pending` itself, so answering a call discards it from both.
    """
    return pending if waiting_on is None else pending & {call.tool_call_id for call in waiting_on.calls}


def _raise_answers_for_calls_not_pending(not_pending: Sequence[str]) -> NoReturn:
    raise UserError(
        f'The request answers {len(not_pending)} tool call(s) that the stored conversation is not waiting on: '
        f'{", ".join(repr(tool_call_id) for tool_call_id in not_pending)}. An approval, denial or deferred tool '
        f'result can only answer a tool call that is still waiting for that kind of answer at the end of the '
        f'stored conversation. If the conversation changed since the client loaded it, reload it from the server.'
    )


def _reject_answers_for_calls_not_pending(
    turn: _ServerHeldTurn,
    deferred_tool_results: DeferredToolResults,
    *,
    waiting_on: DeferredToolRequests | None = None,
) -> None:
    """Raise a `UserError` when `deferred_tool_results` answers a tool call `turn` isn't waiting on.

    Under `manage_message_history='server'`, an approval, a denial or a result can only answer a tool call
    the stored history is waiting on, so a tool call the model didn't make, or one that's already answered,
    is never run. The whole request is rejected rather than the answer dropped: without the answer, the run
    would have nothing to continue with.

    `waiting_on` is the stored conversation's deferred tool requests, when a conversation store says what
    each pending call is waiting for: an approval or denial then has to answer a call waiting on one, and
    a result a call waiting on a result.
    """
    approvable = answerable = turn.pending
    if waiting_on is not None:
        approvable = turn.pending & {call.tool_call_id for call in waiting_on.approvals}
        answerable = turn.pending & {call.tool_call_id for call in waiting_on.calls}
    if not_pending := [
        *(tool_call_id for tool_call_id in deferred_tool_results.approvals if tool_call_id not in approvable),
        *(tool_call_id for tool_call_id in deferred_tool_results.calls if tool_call_id not in answerable),
    ]:
        _raise_answers_for_calls_not_pending(not_pending)


_CONVERSATION_CHANGED = (
    'The conversation was changed by another request while this one ran, so this turn was not saved. '
    'Reload the conversation from the server and try again.'
)
_CONVERSATION_CHANGED_WHILE_LOADING = (
    'The conversation was changed by another request while it was being loaded, so this request did not run. '
    'Reload the conversation from the server and try again.'
)
_CONVERSATION_MOVED_ON = (
    'The stored conversation has changed since the client last saw it, say on another branch or in another tab, '
    'so this request did not run. Reload the conversation from the server and try again.'
)
_CONVERSATION_LOAD_FAILED = 'The conversation could not be loaded, so this request did not run. Try again later.'
_CONVERSATION_SAVE_FAILED = 'The conversation could not be saved, so this turn was not saved. Try again later.'


def _report_store_failure(action: str, error: Exception) -> None:
    """Tell the server's operator about a `conversation_store` failure the client only gets a fixed message for.

    The warning holds the exception's text, which stays on the server. The current span, if one is
    recording, gets only its type, since a store's message can quote the messages it was storing and the
    adapter doesn't know the agent's `include_content`.
    """
    record_exception(get_current_span(), error, include_content=False, escaped=False)
    # Whatever raises here would reach the client as the stream's error, with the store's text if it's
    # this warning under `-W error`, so it can't be allowed to replace the fixed message.
    try:
        warnings.warn(
            f'{action} the `conversation_store` failed: {type(error).__name__}: {error}', UserWarning, stacklevel=3
        )
    except Exception:
        pass


@dataclass
class _ServerSystemPromptReinjector(ReinjectSystemPrompt[AgentDepsT]):
    """The reinjector `manage_system_prompt='server'` adds, which keeps the server's own system prompts in the history.

    The adapter lowers every system prompt of the client's messages, so the ones still in the history a run starts
    with came from the trusted `message_history` or `conversation_store`. Of those, it replaces the standing prompt
    that opens the history, which can be a stale copy of the agent's own, and every rendering of a dynamic system
    prompt, which the agent renders again. The base class also replaces any of the rest that repeats the agent's
    configured prompt, and the lowered copy of it that a client sent back. A server-authored part in that standing
    prompt, like context right after the agent's prompt, is replaced with it: nothing tells it apart from a stale
    prompt. The rest of the server's system prompts are kept, not lowered.
    """

    def _split_history_parts(
        self, parts: list[SystemPromptPart]
    ) -> tuple[list[SystemPromptPart], list[SystemPromptPart]]:
        # What's left of the history after the spared server prompts is the standing prompt and the dynamic renderings,
        # which are all replaced; the client's system prompts were lowered before they got here, so none is foreign.
        return parts, []

    def _spared_history_parts(self, messages: Sequence[ModelMessage]) -> list[SystemPromptPart]:
        first_request = next((message for message in messages if isinstance(message, ModelRequest)), None)
        standing: Sequence[ModelRequestPart] = (
            first_request.parts[: _standing_system_prompt_count(first_request)] if first_request else []
        )
        return [
            part
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, SystemPromptPart)
            and part.dynamic_ref is None
            and not any(part is standing_part for standing_part in standing)
        ]


def pending_tool_calls(message_history: Sequence[ModelMessage]) -> list[ToolCallPart]:
    """The tool calls of `message_history`'s last response that no request after it answers."""
    history = list(message_history)
    last_response = max((i for i, m in enumerate(history) if isinstance(m, ModelResponse)), default=-1)
    return _dangling_tool_calls_by_response(history).get(last_response, [])


def answered_tool_call_ids(message_history: Sequence[ModelMessage]) -> set[str]:
    """The ids of the tool calls of `message_history`'s last response that a request after it answers."""
    history = list(message_history)
    last_response = [m for m in history if isinstance(m, ModelResponse)][-1:]
    called = {
        part.tool_call_id for response in last_response for part in response.parts if isinstance(part, ToolCallPart)
    }
    return called - {call.tool_call_id for call in pending_tool_calls(history)}


def warn_dropped_tool_results(dropped: int, *, stacklevel: int) -> None:
    """Warn that a server-held history dropped client tool results for calls that aren't waiting on one.

    `stacklevel` counts from the caller, as `warnings.warn` does.
    """
    warnings.warn(
        f'{dropped} client-submitted tool result(s) were dropped because they answer no tool call the stored '
        f'conversation is waiting on a result for. The client can only return results for the tool calls at the '
        f'end of the stored conversation, and not for a call that is waiting on an approval.',
        UserWarning,
        stacklevel=stacklevel,
    )


@dataclass
class _RejectLoadApprovalsOnClientHeldHistory(_PostResolutionGuard, AbstractCapability[AgentDepsT]):
    """Refuses to start a run on client-held history when a capability's load needs the user's approval.

    A client holding the history could send a `load_capability` exchange the server never ran, which loads the
    capability without the approval. Checked right after `for_run` resolves capabilities, so a capability added
    for the run, or nested in another, counts too, before active state or lifecycle hooks run.
    """

    # It adds no toolsets or durable operations, so a durable workflow has nothing to register for it.
    _safe_at_runtime: ClassVar[bool] = True

    def check_resolved(
        self,
        capabilities: Mapping[str, AbstractCapability[Any]],
        messages: list[ModelMessage],
    ) -> bool:
        # Adapters stream the error's text to the client, so it names no capability: their IDs are server config.
        if any(requires_load_approval(capability) for capability in capabilities.values()):
            raise UserError(
                "A capability with `defer_loading='require_approval'` needs the conversation history held on the "
                'server, but the client holds it here, so it could send a `load_capability` result that loads the '
                "capability without the user's approval. "
                "Use a `conversation_store` or `manage_message_history='server'`."
            )
        return False


@dataclass(frozen=True)
class _PendingServerLoadCheck:
    """Pending `load_capability` calls in stored history, checked once the run's capabilities resolve."""

    pending_loads: Mapping[str, object]
    new_turn_start: int
    deferred_load_call_ids: tuple[str, ...]


def _pending_server_load_check(
    turn: _ServerHeldTurn,
    deferred_tool_results: DeferredToolResults | None,
) -> _PendingServerLoadCheck | None:
    """Record pending `load_capability` calls in `turn.history` to guard once `ctx.capabilities` resolves."""
    pending_loads = {
        call.tool_call_id: call.args_as_dict().get('id')
        for call in pending_tool_calls(turn.history)
        if call.tool_name == LOAD_CAPABILITY_TOOL_NAME
    }
    if not pending_loads:
        return None
    deferred_ids = tuple(
        cid
        for cid in (deferred_tool_results.calls if deferred_tool_results is not None else ())
        if cid in pending_loads
    )
    return _PendingServerLoadCheck(
        pending_loads=pending_loads,
        new_turn_start=len(turn.history),
        deferred_load_call_ids=deferred_ids,
    )


def _strip_blocked_tool_results(messages: list[ModelMessage], *, start: int, blocked: set[str]) -> int:
    """Drop client-submitted tool results in `messages[start:]` whose `tool_call_id` is in `blocked`."""
    dropped = 0
    kept: list[ModelMessage] = []
    for message in messages[start:]:
        assert isinstance(message, ModelRequest)
        parts = [part for part in message.parts if not (_is_tool_result_part(part) and part.tool_call_id in blocked)]
        dropped += len(message.parts) - len(parts)
        if parts:
            kept.append(message if len(parts) == len(message.parts) else replace(message, parts=parts))
    if dropped:
        messages[start:] = kept
    return dropped


@dataclass
class _GuardServerHeldLoadApprovals(_PostResolutionGuard, AbstractCapability[AgentDepsT]):
    """Enforces `'require_approval'` on client-submitted `load_capability` results once capabilities resolve.

    Checked right after `for_run` resolves all capabilities, before `loaded_capability_ids` is seeded or any
    lifecycle hook (`wrap_run`, `before_run`) runs: runs with no `'require_approval'` capability keep every
    client result for pending loads, while any run that has one drops client-submitted results and rejects
    `DeferredToolResults.calls` entries for loads other than plainly deferred (`defer_loading=True`) capabilities.
    """

    # It adds no toolsets or durable operations, so a durable workflow has nothing to register for it.
    _safe_at_runtime: ClassVar[bool] = True

    check: _PendingServerLoadCheck

    def check_resolved(
        self,
        capabilities: Mapping[str, AbstractCapability[Any]],
        messages: list[ModelMessage],
    ) -> bool:
        if not any(requires_load_approval(capability) for capability in capabilities.values()):
            return False
        plain = frozenset(cid for cid, cap in capabilities.items() if cap.defer_loading is True)
        blocked = {tool_call_id for tool_call_id, cap_id in self.check.pending_loads.items() if cap_id not in plain}
        if not blocked:
            return False
        if bad_deferred := [cid for cid in self.check.deferred_load_call_ids if cid in blocked]:
            _raise_answers_for_calls_not_pending(bad_deferred)
        dropped = _strip_blocked_tool_results(messages, start=self.check.new_turn_start, blocked=blocked)
        if dropped:
            # `run_stream_events` runs in a background task, so the caller's frame isn't on this stack;
            # `stacklevel=2` points at this guard in `ui/_adapter.py`.
            warn_dropped_tool_results(dropped, stacklevel=2)
            return True
        return False


@dataclass
class _DefaultUIVisibility(AbstractCapability[AgentDepsT]):
    """Writes an adapter's non-public `default_ui_visibility` onto the tools and tool parts that have no `ui_visibility`.

    The parts are then stamped with the default itself, so a reload that dumps them without it is sent what the
    stream sent.
    """

    visibility: ToolUIVisibility

    # It adds no toolsets or durable operations, so a durable workflow has nothing to register for it.
    def durable_traits(self) -> DurableTraits:
        return DurableTraits(safe_at_runtime=True)

    async def prepare_tools(self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        return [
            replace(tool_def, ui_visibility=self.visibility) if tool_def.ui_visibility is None else tool_def
            for tool_def in tool_defs
        ]

    async def prepare_output_tools(
        self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        # An output tool's arguments are the run's answer.
        return [
            replace(tool_def, ui_visibility='public') if tool_def.ui_visibility is None else tool_def
            for tool_def in tool_defs
        ]

    async def after_model_request(
        self, ctx: RunContext[AgentDepsT], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        # A call to a tool the run doesn't know, and a native tool's parts, have no definition to take the default
        # from. The stream already sent them by its own default, which is this one.
        parts = [
            replace(part, ui_visibility=self.visibility)
            if isinstance(part, (ToolCallPart, NativeToolCallPart, NativeToolReturnPart)) and part.ui_visibility is None
            else part
            for part in response.parts
        ]
        if all(new is old for new, old in zip(parts, response.parts)):
            return response
        return replace(response, parts=parts)


@dataclass
class _RecordToolUIVisibility(AbstractCapability[AgentDepsT]):
    """Records each tool's `ui_visibility` as the run offers it, so the stream knows a `'private'` tool by name.

    A tool availability record can name a tool before any call to it is stamped, as a reveal does.
    """

    # It adds no toolsets or durable operations, so a durable workflow has nothing to register for it.
    _safe_at_runtime: ClassVar[bool] = True

    visibilities: dict[str, ToolUIVisibility]

    async def prepare_tools(self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        for tool_def in tool_defs:
            record_tool_ui_visibility(self.visibilities, tool_def.name, tool_def.ui_visibility)
        return tool_defs


@runtime_checkable
class StateHandler(Protocol):
    """Protocol for state handlers in agent runs. Requires the class to be a dataclass with a `state` field."""

    # Has to be a dataclass so we can use `replace` to update the state.
    # From https://github.com/python/typeshed/blob/9ab7fde0a0cd24ed7a72837fcb21093b811b80d8/stdlib/_typeshed/__init__.pyi#L352
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]

    @property
    def state(self) -> Any:
        """Get the current state of the agent run."""
        ...

    @state.setter
    def state(self, state: Any) -> None:
        """Set the state of the agent run.

        This method is called to update the state of the agent run with the
        provided state.

        Args:
            state: The run state.
        """
        ...


@dataclass
class StateDeps(Generic[StateT]):
    """Dependency type that holds state.

    This class is used to manage the state of an agent run. It allows setting
    the state of the agent run with a specific type of state model, which must
    be a subclass of `BaseModel`.

    The state is set using the `state` setter by the `Adapter` when the run starts.

    Implements the `StateHandler` protocol.
    """

    state: StateT


@dataclass
class UIAdapter(ABC, Generic[RunInputT, MessageT, EventT, AgentDepsT, OutputDataT]):
    """Base class for UI adapters.

    This class is responsible for transforming agent run input received from the frontend into arguments for [`Agent.run_stream_events()`][pydantic_ai.agent.Agent.run_stream_events], running the agent, and then transforming Pydantic AI events into protocol-specific events.

    The event stream transformation is handled by a protocol-specific [`UIEventStream`][pydantic_ai.ui.UIEventStream] subclass.
    """

    agent: AbstractAgent[AgentDepsT, OutputDataT]
    """The Pydantic AI agent to run."""

    run_input: RunInputT
    """The protocol-specific run input object."""

    _: KW_ONLY

    accept: str | None = None
    """The `Accept` header value of the request, used to determine how to encode the protocol-specific events for the streaming response."""

    keepalive_interval: float | None = DEFAULT_KEEPALIVE_INTERVAL
    """Seconds without an event after which the SSE stream sends a `: keepalive` comment, or `None` to send none.

    [`encode_stream()`][pydantic_ai.ui.UIAdapter.encode_stream] and
    [`streaming_response()`][pydantic_ai.ui.UIAdapter.streaming_response] set it on the event stream that
    [`build_event_stream()`][pydantic_ai.ui.UIAdapter.build_event_stream] returns, replacing any value set there. See
    [`UIEventStream.keepalive_interval`][pydantic_ai.ui.UIEventStream.keepalive_interval].
    """

    manage_system_prompt: Literal['server', 'client'] = 'server'
    """Who owns the system prompt and request-level instructions in client-submitted messages.

    The agent's own [`instructions`][pydantic_ai.agent.Agent.instructions] are always
    injected on every request regardless of this setting.

    `'server'` (default): the agent's configured `system_prompt` is authoritative.
    A `SystemPromptPart` sent by the frontend is lowered to the user's authority with a warning: it reaches the
    model as framed user-level text, which the client could have typed anyway, never as a system message (a
    malicious client could otherwise inject arbitrary instructions via crafted API
    requests). The agent's own system prompt is reinjected at the head of the
    first request via the
    [`ReinjectSystemPrompt`][pydantic_ai.capabilities.ReinjectSystemPrompt] capability, which also replaces the
    copies of it the frontend sent back, so they aren't repeated as text.
    When the history comes from the server (a `message_history` passed to a run method, or the
    conversation loaded from the
    [`conversation_store`][pydantic_ai.ui.UIAdapter.conversation_store]), the reinjector replaces
    the system prompt that history opens with, which can be a stale copy of the agent's own, plus
    any other copy or dynamic rendering of the agent's prompt. It keeps the history's other system
    prompts, such as one an earlier run enqueued. A system prompt the server put right after the
    agent's, in the opening request, is replaced along with it.
    Request-level [`instructions`][pydantic_ai.messages.ModelRequest.instructions] on
    frontend messages are reset to `None` as well.

    `'client'`: the frontend owns the system prompt. Frontend `SystemPromptPart`s
    are preserved as-is, as `sanitize_messages(max_authority='operator')` leaves them, since you chose to trust the
    frontend with the system prompt. Request-level `instructions` are preserved as-is, and the agent's configured
    `system_prompt` is not injected — the caller is fully responsible for sending it
    on every turn if desired. To opt into the same fallback-to-configured behavior as
    server mode, add the
    [`ReinjectSystemPrompt`][pydantic_ai.capabilities.ReinjectSystemPrompt] capability
    to your agent.
    """

    manage_message_history: Literal['client', 'server'] = 'client'
    """Who owns the conversation history: the client's messages, or the `message_history` passed to a run method.

    With a [`conversation_store`][pydantic_ai.ui.UIAdapter.conversation_store], the history is always
    held on the server, and this is ignored.

    `'client'` (default): the client's messages are the conversation. A `message_history` passed to a
    run method is prepended to them unchanged, which suits server-only context such as a pinned
    preamble. If a client message's UI message id already appears in `message_history`, the adapter
    warns, because the model sees that message twice. Only a history that went through an adapter
    carries those ids, so for one built any other way the adapter can't tell: passing it while the
    client sends its whole conversation sends that conversation to the model twice, without a warning.

    `'server'`: `message_history` is the conversation, persisted by you, typically from
    [`AgentRunResult.all_messages()`][pydantic_ai.agent.AgentRunResult.all_messages] in `on_complete`.
    Only the client's new turn is used: its messages after the last assistant response. This works
    whether the client sends its whole history or only its new messages.

    - If the new turn starts with a user message whose UI message id is already in `message_history`,
      as on a regenerate, an edit or a retried submit, `message_history` is cut just before that
      message, so the run replaces that turn instead of adding a copy. Tool results stored alongside
      that message stay. Otherwise the new turn is appended, except that a regenerate of a message
      `message_history` doesn't hold is rejected with a protocol error event: the server never stored
      that message (its run failed or was stopped), or the client holds a different conversation than
      the server. Only a history an adapter run produced carries the UI message ids this matches on;
      for one persisted another way, a regenerate is always rejected and an edit is appended.
    - A client tool result is kept only if it answers a tool call that is still unanswered at the end
      of `message_history`. Others are dropped with a warning. A kept result is rebuilt from the stored
      call it answers, so it takes that call's tool name, whatever tool the client's own messages name.
    - A tool approval or denial from the request has to answer a tool call that is still unanswered at
      the end of `message_history`. A request with one that doesn't, such as for a tool call the model
      didn't make or one that was already answered, is rejected with a protocol error event, and no tool
      runs.
    - The new turn is sanitized as usual.

    See [Keeping the history on the server](https://pydantic.dev/docs/ai/integrations/ui/overview/#keeping-the-history-on-the-server).
    """

    default_ui_visibility: ToolUIVisibility = 'public'
    """What the client is sent for a tool with no [`ui_visibility`][pydantic_ai.tools.ToolDefinition.ui_visibility] of its own.

    `'public'` (default) sends every call and result. `'redacted'` sends the calls and a placeholder instead of
    each result, and `'private'` sends neither. A run writes this onto the tools without a setting, so their call
    and return parts are stamped with it and a conversation reloaded from the stored history with `dump_messages`
    is sent the way it was streamed. The protocols don't carry the stamps, so a history the client sends back has
    none. External (frontend) tools and output tools are always `'public'`, and native tools and calls to tools
    the run doesn't know take this default. The stored history always keeps the full results.

    A non-public tool needs the history held on the server, with
    [`manage_message_history='server'`][pydantic_ai.ui.UIAdapter.manage_message_history] or a
    [`conversation_store`][pydantic_ai.ui.UIAdapter.conversation_store]: a client holding the history would send
    back the placeholder as the result. Under client-held history, a run warns.

    See [Tool visibility](../../ui/overview.md#tool-visibility).
    """

    conversation_store: ConversationStore | None = None
    """A [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore] to load and save the conversation with.

    Passing a store means the history is held on the server:
    [`manage_message_history`][pydantic_ai.ui.UIAdapter.manage_message_history] is ignored, and the
    adapter follows the `'server'` rules for the client's new turn.
    A run method then loads the conversation the request names
    ([`conversation_id`][pydantic_ai.ui.UIAdapter.conversation_id], or the one passed to it) instead of
    taking `message_history` or `usage`, runs the agent on it and the client's new turn, and saves what the run
    added. A regenerate or edit keeps the turn it replaces as a branch of the stored conversation,
    which only changes once the run completes. An approval, denial or tool result from the client has to answer a call the stored
    conversation's deferred tool requests are waiting on with that kind of answer.

    After the save, the stream sends the stored entries' ids to the client, as a Vercel AI
    `data-conversation-saved` part or an AG-UI `pydantic_ai_conversation_saved` custom event. If the
    conversation was saved by another request while this one ran, nothing is saved and the stream ends
    with a protocol error event asking the client to reload. A run that fails or is stopped isn't saved.

    See [Saving to a conversation store](https://pydantic.dev/docs/ai/integrations/ui/overview/#saving-to-a-conversation-store).
    """

    conversation_scope: str | None = None
    """The [`scope`][pydantic_ai.conversation_store.ConversationRecord.scope] to load and save the conversation with, such as the authenticated user.

    Always pass the authenticated user or tenant. A conversation saved with another scope, or with any
    scope when this is `None`, is treated as not found: the run is rejected with a
    `UserError`, which reaches the client as a protocol error event, and
    [`dispatch_request`][pydantic_ai.ui.UIAdapter.dispatch_request] answers `404` before running anything.
    Only used with a [`conversation_store`][pydantic_ai.ui.UIAdapter.conversation_store].

    A store keys conversations by ID alone, and the ID comes from the client, so in a multi-tenant app
    conversation IDs must be unguessable or prefixed per scope. Otherwise, a tenant who creates an ID first
    holds it and its owner gets that not-found. A client can also tell from that not-found that an ID it
    holds exists under another scope, but no tenant reaches another's messages. A [`delete`][pydantic_ai.conversation_store.ConversationStore.delete] that names the owner's
    scope leaves the conversation as it is, so freeing the ID takes one from your app without a scope.
    """

    allowed_file_url_schemes: frozenset[str] = frozenset({'http', 'https'})
    """URL schemes that are allowed for [`FileUrl`][pydantic_ai.messages.FileUrl] parts
    ([`ImageUrl`][pydantic_ai.messages.ImageUrl], [`DocumentUrl`][pydantic_ai.messages.DocumentUrl],
    [`VideoUrl`][pydantic_ai.messages.VideoUrl], [`AudioUrl`][pydantic_ai.messages.AudioUrl])
    in client-submitted messages.

    Defaults to `{'http', 'https'}`. Parts whose URL scheme is not in this set are
    dropped with a warning before the messages are passed to the agent. This applies
    both to file URLs in user content and to those nested in tool return parts.

    Non-HTTP schemes like `s3://` (Bedrock) or `gs://` (Google Cloud) cause the model
    provider to fetch the object using the server-side IAM role or service account,
    so a client that can supply arbitrary URLs can read anything that identity can
    reach. HTTPS URLs are safe to forward because the provider fetches them with
    its own public credentials, and the library's own [`download_item`][pydantic_ai.models.download_item]
    path applies SSRF protection when it has to download them itself.

    For uploads initiated in the browser, prefer pre-signed `https://` URLs over
    cloud-storage schemes. To opt into a cloud-storage scheme after auditing your
    frontend, add it to this set, e.g. `frozenset({'http', 'https', 's3'})`.
    """

    allowed_file_url_force_download: frozenset[ForceDownloadMode] = frozenset()
    """Additional [`FileUrl.force_download`][pydantic_ai.messages.FileUrl.force_download] values
    allowed on [`FileUrl`][pydantic_ai.messages.FileUrl] parts in client-submitted messages.

    `False` (the safe default that the sanitizer resets to) is always permitted regardless of
    whether it appears in this set. Values listed here are the *additional* `force_download`
    values that are trusted from the client. Defaults to `frozenset()`, so by default both
    `True` and `'allow-local'` are reset to `False` with a warning before the messages are
    passed to the agent. This applies both to file URLs in user content and to those nested in
    tool return parts.

    `force_download=True` makes the server download the file itself instead of letting the
    model provider fetch it. `force_download='allow-local'` additionally opts the URL out of
    the SSRF private-IP block in [`download_item`][pydantic_ai.models.download_item], which
    lets a client probe internal services. Neither is safe to honor from untrusted client
    input by default.

    To opt into a value after auditing your frontend, add it to this set, e.g.
    `frozenset({True})` or `frozenset({True, 'allow-local'})`.
    """

    allow_uploaded_files: bool = False
    """Whether to honor [`UploadedFile`][pydantic_ai.messages.UploadedFile] references from
    client-submitted messages.

    Defaults to `False`. By default, `UploadedFile` items in client-submitted messages are
    dropped with a warning before the messages are passed to the agent, mirroring how
    [`allowed_file_url_schemes`][pydantic_ai.ui.UIAdapter.allowed_file_url_schemes] filters
    [`FileUrl`][pydantic_ai.messages.FileUrl] parts. This applies both to uploaded files in
    user content and to those nested in tool return parts.

    The same goes for a `FileUrl` that names a file some model passes on for its provider to resolve
    with the application's credentials rather than fetching publicly: Gemini Files API URLs in any
    form, including a bare `files/<id>` name, Cloud Storage URLs on `storage.googleapis.com`, YouTube
    URLs (which `GoogleModel` sends for Google to fetch, on Google Cloud with the application's
    credentials), and any URL without a scheme. Other public `http(s)` URLs are kept.

    Like a non-HTTP `FileUrl`, an `UploadedFile` references an object that the model provider
    fetches using the server-side IAM role or service account, so a client that can supply
    arbitrary file references can read anything that identity can reach. Uploaded files should
    therefore only be accepted from trusted frontends.

    Set to `True` to honor client-submitted uploaded files after auditing your frontend.

    This is a purely inbound, security-oriented setting. It does not affect what the adapter
    sends *to* the client: file content the agent produces is always serialized on the way out.
    """

    strip_workspace_refs: bool = True
    """Whether to reset [`ModelResponse.workspace_ref`][pydantic_ai.messages.ModelResponse.workspace_ref]
    to `None` on client-submitted messages.

    Defaults to `True`. The most recent reference in history is offered to a capability's
    [`get_workspace`][pydantic_ai.capabilities.AbstractCapability.get_workspace], so a client that
    can set it could point a reconnecting capability at an environment it attaches to using
    server-side provider credentials. Reconnect explicitly by passing an authorized `workspace=` to
    the run method instead.

    The Vercel AI and AG-UI protocols do not carry workspace references. Setting this to `False`
    only affects `sanitize_messages` and custom adapters; it does not round-trip a reference through
    those protocols. Persist the ref server-side and pass an authorized `workspace=` instead.
    """

    _tool_ui_visibilities: dict[str, ToolUIVisibility] = field(
        default_factory=dict[str, ToolUIVisibility], init=False, repr=False
    )
    """The `ui_visibility` stamps the run's message history holds for each tool, by name, which the event stream starts from."""

    _resubmitted_turn: _ServerHeldTurn | None = field(default=None, init=False, repr=False)
    """The turn the run's result replaces a stored one with, when the client resubmitted a message."""

    _pending_server_load_check: _PendingServerLoadCheck | None = field(default=None, init=False, repr=False)
    """Pending `load_capability` calls under server-held history, checked right after `for_run` resolves capabilities in `Agent._prepare_run`."""

    _saved_run: tuple[AgentRunResult[Any], list[ConversationEntry]] | None = field(default=None, init=False, repr=False)
    """The result the last `conversation_store` save stored, with its entries, for `_announce_saved_entries`."""

    @classmethod
    async def from_request(
        cls,
        request: Request,
        *,
        agent: AbstractAgent[AgentDepsT, OutputDataT],
        manage_system_prompt: Literal['server', 'client'] = 'server',
        manage_message_history: Literal['client', 'server'] = 'client',
        default_ui_visibility: ToolUIVisibility = 'public',
        conversation_store: ConversationStore | None = None,
        conversation_scope: str | None = None,
        allowed_file_url_schemes: frozenset[str] = frozenset({'http', 'https'}),
        allowed_file_url_force_download: frozenset[ForceDownloadMode] = frozenset(),
        allow_uploaded_files: bool = False,
        strip_workspace_refs: bool = True,
        allowed_content_types: frozenset[str] | None = DEFAULT_ALLOWED_CONTENT_TYPES,
        keepalive_interval: float | None = DEFAULT_KEEPALIVE_INTERVAL,
        **kwargs: Any,
    ) -> Self:
        """Create an adapter from a request.

        Extra keyword arguments are forwarded to the adapter constructor, allowing subclasses
        to accept additional adapter-specific parameters.

        Args:
            request: The incoming Starlette/FastAPI request.
            agent: The agent the adapter will run.
            manage_system_prompt: Who owns the system prompt. See
                [`UIAdapter.manage_system_prompt`][pydantic_ai.ui.UIAdapter.manage_system_prompt].
            manage_message_history: Who owns the conversation history. Ignored with a `conversation_store`,
                which always holds it on the server. See
                [`UIAdapter.manage_message_history`][pydantic_ai.ui.UIAdapter.manage_message_history].
            default_ui_visibility: What the client is sent for a tool with no `ui_visibility` of its own. See
                [`UIAdapter.default_ui_visibility`][pydantic_ai.ui.UIAdapter.default_ui_visibility].
            conversation_store: A store to load and save the conversation with. See
                [`UIAdapter.conversation_store`][pydantic_ai.ui.UIAdapter.conversation_store].
            conversation_scope: The scope to load and save the conversation with, such as the authenticated user. See
                [`UIAdapter.conversation_scope`][pydantic_ai.ui.UIAdapter.conversation_scope].
            allowed_file_url_schemes: URL schemes allowed for file URL parts from the client. See
                [`UIAdapter.allowed_file_url_schemes`][pydantic_ai.ui.UIAdapter.allowed_file_url_schemes].
            allowed_file_url_force_download: Additional `FileUrl.force_download` values allowed on file URL parts
                from the client. See
                [`UIAdapter.allowed_file_url_force_download`][pydantic_ai.ui.UIAdapter.allowed_file_url_force_download].
            allow_uploaded_files: Whether to honor `UploadedFile` references from client-submitted messages. See
                [`UIAdapter.allow_uploaded_files`][pydantic_ai.ui.UIAdapter.allow_uploaded_files].
            strip_workspace_refs: Whether to reset `ModelResponse.workspace_ref` on client-submitted messages. See
                [`UIAdapter.strip_workspace_refs`][pydantic_ai.ui.UIAdapter.strip_workspace_refs].
            allowed_content_types: Request media types to accept, as a CSRF control. Defaults to
                [`DEFAULT_ALLOWED_CONTENT_TYPES`][pydantic_ai.ui.DEFAULT_ALLOWED_CONTENT_TYPES]
                (`application/json`); anything else is rejected with a `415` before the body is read.
                Pass a wider set to admit another media type your frontend sends, or `None` to skip the
                check entirely when the route is already covered by CSRF protection of your own.
            keepalive_interval: Seconds without an event after which the SSE stream sends a `: keepalive` comment, or
                `None` to send none. See [`UIAdapter.keepalive_interval`][pydantic_ai.ui.UIAdapter.keepalive_interval].
            **kwargs: Additional keyword arguments forwarded to the adapter constructor.
        """
        _check_content_type(request, allowed_content_types)

        return cls(
            agent=agent,
            run_input=cls.build_run_input(await request.body()),
            accept=request.headers.get('accept'),
            manage_system_prompt=manage_system_prompt,
            manage_message_history=manage_message_history,
            default_ui_visibility=default_ui_visibility,
            conversation_store=conversation_store,
            conversation_scope=conversation_scope,
            allowed_file_url_schemes=allowed_file_url_schemes,
            allowed_file_url_force_download=allowed_file_url_force_download,
            allow_uploaded_files=allow_uploaded_files,
            strip_workspace_refs=strip_workspace_refs,
            keepalive_interval=keepalive_interval,
            **kwargs,
        )

    @classmethod
    @abstractmethod
    def build_run_input(cls, body: bytes) -> RunInputT:
        """Build a protocol-specific run input object from the request body."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load_messages(cls, messages: Sequence[MessageT]) -> list[ModelMessage]:
        """Transform protocol-specific messages into Pydantic AI messages."""
        raise NotImplementedError

    @classmethod
    def dump_messages(cls, messages: Sequence[ModelMessage]) -> list[MessageT]:
        """Transform Pydantic AI messages into protocol-specific messages."""
        raise NotImplementedError

    @abstractmethod
    def build_event_stream(self) -> UIEventStream[RunInputT, EventT, AgentDepsT, OutputDataT]:
        """Build a protocol-specific event stream transformer."""
        raise NotImplementedError

    @cached_property
    @abstractmethod
    def messages(self) -> list[ModelMessage]:
        """Pydantic AI messages from the protocol-specific run input."""
        raise NotImplementedError

    @cached_property
    def toolset(self) -> AbstractToolset[AgentDepsT] | None:
        """Toolset representing frontend tools from the protocol-specific run input."""
        return None

    @cached_property
    def state(self) -> dict[str, Any] | None:
        """Frontend state from the protocol-specific run input."""
        return None

    @cached_property
    def deferred_tool_results(self) -> DeferredToolResults | None:
        """Deferred tool results extracted from the request, used for tool approval workflows.

        An implementation may raise `UserError` to reject a malformed request: it is resolved inside
        the stream returned by [`run_stream_native`][pydantic_ai.ui.UIAdapter.run_stream_native]
        rather than when it is called, so the error reaches the client as a protocol error event
        instead of escaping the streaming response. Any other exception escapes as it normally
        would, so a bug in an implementation still surfaces as a server error.
        """
        return None

    @cached_property
    def conversation_id(self) -> str | None:
        """Conversation ID extracted from the protocol-specific run input.

        Used to correlate multiple agent runs that share message history. Returned as
        the `gen_ai.conversation.id` OpenTelemetry span attribute on each run.

        Subclasses for protocols that carry a conversation/thread/chat ID should override this
        (e.g. AG-UI's `RunAgentInput.threadId`, Vercel AI's top-level chat `id`).
        """
        return None

    @cached_property
    def conversation_entry_id(self) -> str | None:
        """The id of the last stored entry the client was told about, if the request says.

        That's the last of the `entry_ids` sent after the client's latest save, or the stored conversation's
        last entry id when the client loaded it. An edit or a regenerate sends that same id, not the id
        of the message it resubmits.

        With a [`conversation_store`][pydantic_ai.ui.UIAdapter.conversation_store], a request whose
        entry isn't the stored conversation's last one is rejected before the run: the client shows a
        history the stored conversation has moved on from, as a tab on another branch does, so its turn
        would follow messages it doesn't show. A request that doesn't say is appended to the stored
        conversation as it is.

        The client gets the entry ids from the `data-conversation-saved` part or `pydantic_ai_conversation_saved`
        event sent after each save, and from the app when it loads the conversation, say as the
        [`ConversationRecord.head_id`][pydantic_ai.conversation_store.ConversationRecord.head_id].
        Subclasses for protocols that carry it should override this.
        """
        return None

    def sanitize_messages(
        self,
        messages: Sequence[ModelMessage],
        *,
        deferred_tool_results: DeferredToolResults | None = None,
    ) -> list[ModelMessage]:
        """Strip parts of client-submitted messages that aren't trusted from the client.

        Called on the messages produced from the protocol-specific run input before
        they're passed to the agent. Caller-supplied `message_history` is not passed
        through this method — it is trusted as coming from server-side persistence. Use
        [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] before
        passing `message_history` that came from an untrusted client.

        Delegates to
        [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] — see its
        docstring for the full list of what's stripped — with these adapter-specific settings:

        - [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart]s are lowered to `max_authority='user'` when
          [`manage_system_prompt`][pydantic_ai.ui.UIAdapter.manage_system_prompt] is `'server'`, and kept as they
          are, at `max_authority='operator'`, when it is `'client'`. In `'server'` mode
          the agent's configured `system_prompt` is reinjected by
          [`ReinjectSystemPrompt`][pydantic_ai.capabilities.ReinjectSystemPrompt] on the next model
          request, which replaces the copies of it the client sent back.
        - Request-level [`instructions`][pydantic_ai.messages.ModelRequest.instructions] are stripped only
          when `manage_system_prompt` is `'server'`.
        - File URL schemes and `force_download` values are checked against
          [`allowed_file_url_schemes`][pydantic_ai.ui.UIAdapter.allowed_file_url_schemes] and
          [`allowed_file_url_force_download`][pydantic_ai.ui.UIAdapter.allowed_file_url_force_download],
          and [`UploadedFile`][pydantic_ai.messages.UploadedFile]s are kept only when
          [`allow_uploaded_files`][pydantic_ai.ui.UIAdapter.allow_uploaded_files] is `True`.
        - [`ModelResponse.workspace_ref`][pydantic_ai.messages.ModelResponse.workspace_ref] is reset
          unless [`strip_workspace_refs`][pydantic_ai.ui.UIAdapter.strip_workspace_refs] is `False`.
        - Native tool parts, part-level provider ids and `provider_details` keys outside a short list of labels
          and signatures are dropped (`strip_provider_part_state=True`), so a later request doesn't continue
          provider state from the client's copy of an earlier response. Native tool search parts are kept with only
          their queries and the names of the tools found, so a tool they revealed can still be approved. Keep the
          history on the server with
          [`manage_message_history='server'`][pydantic_ai.ui.UIAdapter.manage_message_history] or a
          [`conversation_store`][pydantic_ai.ui.UIAdapter.conversation_store] to keep that state.
        - Tool calls at the end of the history are kept when they correspond to a resolution in
          `deferred_tool_results`, so human-in-the-loop resumption continues to work.
        - The UI message id that [`load_messages`][pydantic_ai.ui.UIAdapter.load_messages] keeps on each
          message survives, so [`dump_messages`][pydantic_ai.ui.UIAdapter.dump_messages] can still give it
          back. It's the client's own id, and the adapters read nothing else from that reserved namespace.
        """
        resolved_tool_call_ids: set[str] = set()
        if deferred_tool_results is not None:
            resolved_tool_call_ids.update(deferred_tool_results.approvals)
            resolved_tool_call_ids.update(deferred_tool_results.calls)

        # The reserved namespace is dropped from client messages, but the UI message id in it is the one
        # `load_messages` wrote itself, so it's set aside here and put back on whatever message survives.
        ui_message_ids = [get_ui_message_id(message) for message in messages]
        sanitized, sources = _sanitize_messages(
            [without_ui_message_id(message) for message in messages],
            # In `'client'` mode the operator chose to trust the client with the system prompt, so it keeps it.
            max_authority='user' if self.manage_system_prompt == 'server' else 'operator',
            strip_system_prompts=None,
            strip_instructions=self.manage_system_prompt == 'server',
            allowed_file_url_schemes=self.allowed_file_url_schemes,
            allowed_file_url_force_download=self.allowed_file_url_force_download,
            allow_uploaded_files=self.allow_uploaded_files,
            strip_workspace_refs=self.strip_workspace_refs,
            strip_provider_part_state=True,
            resolved_tool_call_ids=resolved_tool_call_ids,
        )
        for message, source in zip(sanitized, sources):
            if (ui_message_id := ui_message_ids[source]) is not None:
                set_ui_message_id(message, ui_message_id)
        return sanitized

    def _regenerates(self) -> bool:
        """Whether the request asks to regenerate an answer, for protocols that say so.

        Under `manage_message_history='server'`, the message to regenerate has to be in `message_history`.
        """
        return False

    def _server_held_client_messages(self, message_history: Sequence[ModelMessage]) -> list[ModelMessage]:
        """The client's messages under `manage_message_history='server'`, loaded against the stored history.

        A protocol whose messages only load in the context of earlier ones, as an AG-UI tool result needs
        the call it answers, can fill that context in from `message_history` for a client that sends only
        its new messages.
        """
        return self.messages

    def _run_message_history(
        self,
        message_history: Sequence[ModelMessage] | None,
        deferred_tool_results: DeferredToolResults | None,
    ) -> list[ModelMessage] | None:
        """The history to run on: `message_history` and the client's messages, per `manage_message_history`.

        `None` with a `conversation_store`: `_load_conversation` takes the client's messages instead.
        """
        if self.conversation_store is not None:
            return None
        if self.manage_message_history == 'server':
            stored = message_history or []
            client_messages = self._server_held_client_messages(stored)
            turn = _take_new_turn(stored, client_messages, regenerate=self._regenerates())
            if deferred_tool_results is not None:
                _reject_answers_for_calls_not_pending(turn, deferred_tool_results)
            self._pending_server_load_check = _pending_server_load_check(turn, deferred_tool_results)
            message_history, frontend_messages = turn.history, turn.new_turn
        else:
            frontend_messages = self.messages
            if message_history:
                _warn_on_repeated_client_messages(message_history, frontend_messages)
                # A client-supplied compaction part would trim the trusted server-side history off the
                # wire, so only the server's own boundaries are honored. See `_drop_compaction_parts`.
                frontend_messages = _drop_compaction_parts(frontend_messages)
                # A client-supplied unload is never taken: `sanitize_messages` below resets it. Its loads stay, except
                # those of a capability the application unloaded for good, which the model can't undo either: a
                # client can already load a capability it was offered.
                frontend_messages = _drop_revoked_capability_loads(
                    frontend_messages, _revoked_capability_ids(message_history), message_history
                )
        # `sanitize_messages` must be the last step that drops or merges client messages. Its final step
        # strips unresolved tool calls from the end of the history, and a run without a new prompt
        # executes the tool calls of whatever response ends up last. Dropping or merging a message after
        # this call can move an earlier, unchecked response to the end. Do any such change before it.
        frontend_messages = self.sanitize_messages(frontend_messages, deferred_tool_results=deferred_tool_results)
        return [*(message_history or []), *frontend_messages]

    def _check_conversation_store_run(
        self, message_history: Sequence[ModelMessage] | None, conversation_id: str | None, usage: RunUsage | None
    ) -> None:
        """Raise a `UserError` for a run that can't use `conversation_store` as it was called."""
        if self.conversation_store is None:
            return
        if message_history is not None:
            raise UserError('Pass either `message_history` or a `conversation_store`, not both.')
        if usage is not None:
            raise UserError(
                'Pass either `usage` or a `conversation_store`, not both: the run adds to the usage of the stored '
                'conversation, which `usage_limits` then limit as a whole.'
            )
        if conversation_id is None or conversation_id == 'new':
            raise UserError(
                'A `conversation_store` needs the ID of the conversation to load: the request carries none, '
                'so pass `conversation_id`.'
            )

    async def _saving_conversation(self, events: AsyncIterator[NativeEvent]) -> AsyncIterator[NativeEvent]:
        """Pass `events` on, saving the run to `conversation_store` before its result."""
        async for event in events:
            if isinstance(event, AgentRunResultEvent):
                await self._save_conversation(event.result)
            yield event

    async def _load_conversation(
        self,
        conversation_id: str | None,
        deferred_tool_results: DeferredToolResults | None,
    ) -> Conversation | None:
        """Load the stored conversation and add the client's new turn to it, as `manage_message_history='server'` takes it.

        `None` without a `conversation_store`.
        """
        if (store := self.conversation_store) is None:
            return None
        assert conversation_id is not None
        loaded = await self._load_in_scope(store, conversation_id)
        stored = loaded.messages if loaded is not None else []
        # A conversation the store doesn't have is waiting on nothing.
        waiting_on = (loaded.deferred_tool_requests if loaded is not None else None) or DeferredToolRequests()
        turn = _take_new_turn(
            stored,
            self._server_held_client_messages(stored),
            regenerate=self._regenerates(),
            waiting_on=waiting_on,
        )
        if deferred_tool_results is not None:
            _reject_answers_for_calls_not_pending(turn, deferred_tool_results, waiting_on=waiting_on)
        self._pending_server_load_check = _pending_server_load_check(turn, deferred_tool_results)
        new_turn = self.sanitize_messages(turn.new_turn, deferred_tool_results=deferred_tool_results)
        # A copy of the kept history, since a capability can change the run's messages in place, and the save
        # compares it with the stored one.
        self._resubmitted_turn = (
            replace(turn, history=deepcopy(turn.history), new_turn=new_turn) if turn.cut_at is not None else None
        )
        if loaded is None:
            return Conversation(messages=new_turn, conversation_id=conversation_id)
        if turn.cut_at is not None:
            # A resubmitted message replaces its turn, which the save keeps as a branch, so the stored
            # conversation only changes if the run completes. The mark makes the result say which of its
            # messages follow the kept history, for `_save_resubmitted_turn`.
            conversation = Conversation(
                messages=[*turn.history, *new_turn],
                usage=loaded.usage,
                conversation_id=conversation_id,
                revision=loaded.revision,
            )
            mark_stored(conversation, turn.history)
            return conversation
        loaded.messages.extend(new_turn)
        return loaded

    async def _conversation_found(self, conversation_id: str | None) -> bool:
        """Whether `dispatch_request` can run: without a store, or for a conversation saved with `conversation_scope` or one the store doesn't have yet.

        A conversation saved with another scope is reported as not found, as it would be if the store
        didn't have it, rather than as a conflict that suggests reloading it. Without a `conversation_scope`,
        only a conversation saved without one is found: unlike the store's own `scope=None`, which reaches
        every scope, an adapter that names no scope can't reach a scoped conversation by its client-supplied ID.

        Without a conversation ID, the run itself reports the missing ID. A client naming the conversation
        `'new'` isn't missing one, though: it names a conversation no store can hold.
        """
        if (store := self.conversation_store) is None:
            return True
        if conversation_id is None and self.conversation_id == 'new':
            return False
        conversation_id = conversation_id or self.conversation_id
        if conversation_id is None or conversation_id == 'new':
            return True
        try:
            record = await store.read_record(conversation_id)
        except UserError:
            raise
        except Exception as e:
            _report_store_failure(f'Checking conversation {conversation_id!r} in', e)
            raise UserError(_CONVERSATION_LOAD_FAILED) from e
        return record is None or record.scope == self.conversation_scope

    async def _load_in_scope(self, store: ConversationStore, conversation_id: str) -> Conversation | None:
        """Load the conversation if it was saved with `conversation_scope`, or `None` if the store doesn't have it.

        The scope is checked on the record read after the load, tied to the loaded conversation by its
        revision, so a conversation saved with another scope in between can't slip through: the store's own
        `scope=None` would load it whatever its scope.
        """
        try:
            loaded = await store.load(conversation_id, scope=self.conversation_scope)
            record = await store.read_record(conversation_id)
        except UserError:
            raise
        except Exception as e:
            # The stream sends an exception's text to the client, and a store's can hold queries or hosts.
            _report_store_failure(f'Loading conversation {conversation_id!r} from', e)
            raise UserError(_CONVERSATION_LOAD_FAILED) from e
        if record is not None and record.scope != self.conversation_scope:
            raise UserError(f'Conversation {conversation_id!r} was not found.')
        if loaded is not None and (record is None or record.revision != loaded.revision):
            raise UserError(_CONVERSATION_CHANGED_WHILE_LOADING)
        if (entry_id := self.conversation_entry_id) is not None and entry_id != (
            record.head_id if record is not None else None
        ):
            raise UserError(_CONVERSATION_MOVED_ON)
        return loaded

    async def _save_conversation(self, result: AgentRunResult[Any]) -> None:
        """Save what the run added to the stored conversation, keeping the stored entries for the client."""
        if (store := self.conversation_store) is None:
            return
        try:
            entries = (
                await store.save(result, scope=self.conversation_scope)
                if self._resubmitted_turn is None
                else await self._save_resubmitted_turn(store, self._resubmitted_turn, result)
            )
            self._saved_run = result, entries
        except ConversationConflict as e:
            raise UserError(_CONVERSATION_CHANGED) from e
        except UserError:
            raise
        except Exception as e:
            # The stream sends an exception's text to the client, and a store's can hold queries or hosts.
            _report_store_failure(f'Saving conversation {result.conversation_id!r} to', e)
            raise UserError(_CONVERSATION_SAVE_FAILED) from e

    async def _save_resubmitted_turn(
        self, store: ConversationStore, turn: _ServerHeldTurn, result: AgentRunResult[Any]
    ) -> list[ConversationEntry]:
        """Save the kept stored history, the resubmitted turn and what the run added, branching off the turn it replaces.

        Not the result's own messages: a capability may have trimmed or rewritten the history the run was
        sent, which `store.save` would take for a rewrite of the stored history from its first difference.
        """
        conversation = result.conversation
        index = conversation.new_message_index
        # Without an index, a capability rewrote the turn itself, so the result can't say where it starts.
        added = conversation.messages[index:] if index is not None else [*turn.new_turn, *result.new_messages()]
        saved = replace(conversation, messages=[*turn.history, *added], new_message_index=None)
        entries = await store.save(saved, scope=self.conversation_scope)
        assert saved.revision is not None
        result._conversation_saved(saved.revision)  # pyright: ignore[reportPrivateUsage]
        return entries

    def _conversation_saved_events(self, conversation_id: str, entries: Sequence[ConversationEntry]) -> list[EventT]:
        """The protocol events that tell the client which entries a [`conversation_store`][pydantic_ai.ui.UIAdapter.conversation_store] save stored.

        Sent after the run's own events, before the stream ends. None by default.
        """
        return []

    def transform_stream(
        self,
        stream: AsyncIterator[NativeEvent],
        on_complete: OnCompleteFunc[EventT] | None = None,
        on_cancel: OnCancelFunc[EventT] | None = None,
    ) -> AsyncIterator[EventT]:
        """Transform a stream of Pydantic AI events into protocol-specific events.

        Args:
            stream: The stream of Pydantic AI events to transform.
            on_complete: Optional callback function called when the agent run completes successfully.
                The callback receives the completed [`AgentRunResult`][pydantic_ai.agent.AgentRunResult] and can optionally yield additional protocol-specific events.
            on_cancel: Optional callback function called when the agent run ends in first-party cancellation.
                The callback receives the [`RunCancelled`][pydantic_ai.exceptions.RunCancelled] and can optionally yield additional protocol-specific events.
        """
        if self.conversation_store is not None:
            on_complete = self._announce_saved_entries(on_complete)
        event_stream = self.build_event_stream()
        event_stream.default_ui_visibility = self.default_ui_visibility
        # Shared, as the run fills it in from its history once the stream starts: see `_seed_tool_ui_visibilities`.
        event_stream._tool_ui_visibilities = self._tool_ui_visibilities  # pyright: ignore[reportPrivateUsage]
        # A run with a non-public default warns when it starts. Events this adapter didn't run, such as those of a
        # durable run in another process, are encoded like a stream used on its own: they don't warn.
        event_stream._warns_on_hidden_tools = (  # pyright: ignore[reportPrivateUsage]
            self._client_holds_history and self.default_ui_visibility == 'public'
        )
        return event_stream.transform_stream(stream, on_complete=on_complete, on_cancel=on_cancel)

    @property
    def _client_holds_history(self) -> bool:
        return self.conversation_store is None and self.manage_message_history == 'client'

    def _announce_saved_entries(self, on_complete: OnCompleteFunc[EventT] | None) -> OnCompleteFunc[EventT]:
        """Wrap `on_complete` so the stored entries reach the client before whatever it sends."""

        async def announce(result: AgentRunResult[Any]) -> AsyncIterator[EventT]:
            # Only for the run that was saved: any stream can go through this adapter's `transform_stream`.
            if self._saved_run is not None and self._saved_run[0] is result:
                for event in self._conversation_saved_events(result.conversation.conversation_id, self._saved_run[1]):
                    yield event
            if on_complete is not None:
                async with aclosing(dispatch_callback(on_complete, result)) as events:
                    async for event in events:
                        yield event

        return announce

    def encode_stream(self, stream: AsyncIterator[EventT]) -> AsyncGenerator[str, None]:
        """Encode a stream of protocol-specific events as strings according to the `Accept` header value.

        Args:
            stream: The stream of protocol-specific events to encode.
        """
        event_stream = self.build_event_stream()
        event_stream.keepalive_interval = self.keepalive_interval
        return event_stream.encode_stream(stream)

    def streaming_response(self, stream: AsyncIterator[EventT]) -> StreamingResponse:
        """Generate a streaming response from a stream of protocol-specific events.

        Args:
            stream: The stream of protocol-specific events to encode.
        """
        event_stream = self.build_event_stream()
        event_stream.keepalive_interval = self.keepalive_interval
        return event_stream.streaming_response(stream)

    def run_stream_native(
        self,
        *,
        output_type: OutputSpec[Any] | None = None,
        message_history: Sequence[ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        user_id: str | None = None,
        run_id: str | None = None,
        model: Model | KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: ModelSettings | None = None,
        usage_limits: UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        capabilities: Sequence[AbstractCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
    ) -> AsyncIterator[NativeEvent]:
        """Run the agent with the protocol-specific run input and stream Pydantic AI events.

        A `UserError` from [`deferred_tool_results`][pydantic_ai.ui.UIAdapter.deferred_tool_results],
        or one [`manage_message_history='server'`][pydantic_ai.ui.UIAdapter.manage_message_history]
        raises for a regenerate of a message `message_history` doesn't hold or for an approval of a tool
        call it isn't waiting on, is re-raised on the first iteration of the returned stream rather than
        at the call site, so a request rejected this way surfaces as a protocol error event on the stream.
        Any other exception still raises at the call site, and nothing else about the run input is
        deferred.

        With a [`conversation_store`][pydantic_ai.ui.UIAdapter.conversation_store], the `UserError` for
        passing `message_history` or `usage` as well or for having no conversation ID to load also raises at the call
        site, but the conversation is loaded on the first iteration of the returned stream, so a `UserError`
        for a conversation that wasn't found surfaces there. So does one for a store that failed to load
        it, which holds the store's own exception as its `__cause__` and leaves its text out of the stream.
        By then, the run's setup has happened, such as writing the client's state to `deps.state`.

        Args:
            output_type: Custom output type to use for this run, `output_type` may only be used if the agent has no
                output validators since output validators would expect an argument that matches the agent's output type.
            message_history: History of the conversation so far. Prepended to the client's messages, unless
                [`manage_message_history`][pydantic_ai.ui.UIAdapter.manage_message_history] is `'server'`.
            deferred_tool_results: Optional results for deferred tool calls in the message history.
            conversation_id: ID of the conversation this run belongs to. Pass `'new'` to start a fresh conversation, ignoring any `conversation_id` already on `message_history`. If omitted, falls back to the most recent `conversation_id` on `message_history` or a freshly generated UUID7, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the `run_id` so it stays the same when the engine re-executes the run.
            user_id: ID of the end user this run is for, readable as [`RunContext.user_id`][pydantic_ai.tools.RunContext.user_id]. Set it from your application's own authentication, never from the request body, `forwarded_props` or message metadata, which the client controls.
            run_id: Optional ID for this agent run. Unlike `conversation_id`, never inherited from `message_history`. Passing an empty string, or a value that already appears on `message_history`, raises `UserError` because both break `new_messages()`; use `conversation_id` to correlate across turns or deferred-tool resume. If omitted, a fresh UUID7 is generated, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the workflow or flow run so it stays the same when the engine re-executes the run.
            model: Optional model to use for this run, required if `model` was not set when creating the agent.
                Choose it with the [Pydantic AI Model Registry](https://pydantic.dev/models/), not from memory.
            instructions: Optional additional instructions to use for this run.
            deps: Optional dependencies to use for this run.
            model_settings: Optional settings to use for this model's request.
            usage_limits: Optional limits on model request count or token usage.
            cancellation_token: Optional token for cancelling this run from another task.
            timeout: Optional maximum duration of the whole run, in seconds. When it passes, the run is
                cancelled and raises [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut], keeping what it completed.
                See [Bounding a whole run](../../timeouts.md#bounding-a-whole-run).
            usage: Optional usage to start with, useful for resuming a conversation or agents used in tools.
            metadata: Optional metadata to attach to this run. Accepts a dictionary or a callable taking
                [`RunContext`][pydantic_ai.tools.RunContext]; merged with the agent's configured metadata.
            infer_name: Whether to try to infer the agent name from the call frame if it's not set.
                An override that calls `super()` is skipped, so the name comes from the override's caller.
            toolsets: Optional additional toolsets for this run.
            capabilities: Optional additional [capabilities](https://pydantic.dev/docs/ai/capabilities/overview/) for this run, merged with the agent's configured capabilities.
                Use `capabilities=[NativeTool(...)]` to add provider-side native tools per request.
            workspace: Optional [workspace](../../workspace.md) for this run: a backend or `Workspace` to use as is, a `WorkspaceRef` to continue in, or `'new'` for a fresh one instead of the one in `message_history`.
        """
        self._infer_agent_name(infer_name, inspect.currentframe())
        if conversation_id is None:
            conversation_id = self.conversation_id
        self._check_conversation_store_run(message_history, conversation_id, usage)

        # A `UserError` rejecting the request is handed back as a failing stream so it reaches
        # `transform_stream`'s error handling; the early return keeps the run setup below, like
        # writing `deps.state`, from running for a request that never starts. A `conversation_store`
        # is only loaded in `stream_events`, so a request it rejects has been through that setup.
        self._pending_server_load_check = None
        try:
            if deferred_tool_results is None:
                deferred_tool_results = self.deferred_tool_results
            message_history = self._run_message_history(message_history, deferred_tool_results)
        except UserError as e:
            # Rebound because Python clears the `except ... as` name when the block exits, leaving
            # the generator below with an unresolvable free variable.
            error = e

            async def rejected_stream() -> AsyncIterator[NativeEvent]:
                raise error
                yield  # pragma: no cover

            return rejected_stream()

        toolset = self.toolset
        if toolset:
            output_type = [output_type or self.agent.output_type, DeferredToolRequests]
            toolsets = [*(toolsets or []), toolset]

        if isinstance(deps, StateHandler):
            raw_state = self.state or {}
            if isinstance(deps.state, BaseModel):
                state = type(deps.state).model_validate(raw_state)
            else:
                state = raw_state

            deps.state = state
        elif self.state:
            warnings.warn(
                f'State was provided but `deps` of type `{type(deps).__name__}` does not implement the `StateHandler` protocol, so the state was ignored. Use `StateDeps[...]` or implement `StateHandler` to receive AG-UI state.',
                UserWarning,
                stacklevel=2,
            )

        run_capabilities: list[AbstractCapability[AgentDepsT]] = []
        if self.manage_system_prompt == 'server':
            # `id=None` opts this adapter-owned instance out of the fixed default `id`, so it never
            # occupies the `reinject_system_prompt` slot a user's own reinjector may hold. Keeping the
            # default here would make a user reinjector supplied for this run a hard duplicate-id
            # error, and silently supersede an agent-level one. Server mode stays authoritative
            # either way: this instance always runs, deriving a distinct id when it has to. It replaces
            # the history's standing prompt and any other copy or rendering of the agent's own, and
            # keeps the server's other system prompts, since `sanitize_messages` already stripped the
            # client's.
            run_capabilities.append(_ServerSystemPromptReinjector(replace_existing=True, id=None))
        run_capabilities.extend(self._ui_visibility_capabilities())

        async def stream_events() -> AsyncIterator[NativeEvent]:
            conversation = await self._load_conversation(conversation_id, deferred_tool_results)
            self._seed_tool_ui_visibilities(conversation, message_history)
            effective_capabilities = [
                *run_capabilities,
                *self._load_approval_capabilities(),
                *(capabilities or ()),
            ]
            async with self.agent.run_stream_events(
                output_type=output_type,
                conversation=conversation,
                message_history=message_history,
                deferred_tool_results=deferred_tool_results,
                conversation_id=None if conversation is not None else conversation_id,
                user_id=user_id,
                run_id=run_id,
                cancellation_token=cancellation_token,
                timeout=timeout,
                model=model,
                deps=deps,
                model_settings=model_settings,
                instructions=instructions,
                usage_limits=usage_limits,
                usage=usage,
                metadata=metadata,
                infer_name=False,
                toolsets=toolsets,
                capabilities=effective_capabilities,
                workspace=workspace,
            ) as events:
                async for event in self._saving_conversation(events):
                    yield event

        return stream_events()

    def _load_approval_capabilities(self) -> list[AbstractCapability[AgentDepsT]]:
        """The run capabilities enforcing `defer_loading='require_approval'` once the run's capabilities resolve."""
        if self._client_holds_history:
            return [_RejectLoadApprovalsOnClientHeldHistory()]
        if self._pending_server_load_check is not None:
            return [_GuardServerHeldLoadApprovals(self._pending_server_load_check)]
        return []

    def _seed_tool_ui_visibilities(
        self, conversation: Conversation | None, message_history: Sequence[ModelMessage] | None
    ) -> None:
        """Record the `ui_visibility` stamps in the run's history, so a `'private'` tool an earlier run had stays out of the tool availability records the stream sends."""
        messages = conversation.messages if conversation is not None else message_history or []
        for name, visibility in tool_ui_visibilities(messages).items():
            record_tool_ui_visibility(self._tool_ui_visibilities, name, visibility)

    def _ui_visibility_capabilities(self) -> list[AbstractCapability[AgentDepsT]]:
        """The run capabilities that record each tool's `ui_visibility` for the stream, and write a non-public `default_ui_visibility` onto the tools without a setting.

        Warns when the client holds the history and the default isn't `'public'`.
        """
        recorder = _RecordToolUIVisibility[AgentDepsT](self._tool_ui_visibilities)
        if self.default_ui_visibility == 'public':
            return [recorder]
        if self._client_holds_history:
            warn_client_held_history_with_hidden_tools(stacklevel=4)
        # The default goes on first, so the recorder records it.
        return [_DefaultUIVisibility(self.default_ui_visibility), recorder]

    def _infer_agent_name(self, infer_name: bool, entry_frame: FrameType | None) -> None:
        """Infer the agent's name from the caller of this adapter, given the frame of the method inferring it.

        The caller is the first frame outside the adapter: a method of this adapter, like a subclass's `run_stream`
        that calls `super().run_stream()`, or a classmethod of its class, like `dispatch_request`, holds the agent
        as its own local or parameter and would name it after that.
        """
        if not infer_name or self.agent.name is not None:
            return
        frame = entry_frame
        while frame is not None and (caller := frame.f_back) is not None and caller.f_code.co_argcount:
            receiver_name = caller.f_code.co_varnames[0]
            receiver = caller.f_locals.get(receiver_name)
            if receiver_name == 'self' and receiver is self:
                frame = caller
            elif receiver_name == 'cls' and isinstance(receiver, type) and isinstance(self, receiver):
                frame = caller
            else:
                break
        self.agent._infer_name(frame)  # pyright: ignore[reportPrivateUsage]

    def run_stream(
        self,
        *,
        output_type: OutputSpec[Any] | None = None,
        message_history: Sequence[ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        user_id: str | None = None,
        run_id: str | None = None,
        model: Model | KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: ModelSettings | None = None,
        usage_limits: UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        capabilities: Sequence[AbstractCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        on_complete: OnCompleteFunc[EventT] | None = None,
        on_cancel: OnCancelFunc[EventT] | None = None,
    ) -> AsyncIterator[EventT]:
        """Run the agent with the protocol-specific run input and stream protocol-specific events.

        Args:
            output_type: Custom output type to use for this run, `output_type` may only be used if the agent has no
                output validators since output validators would expect an argument that matches the agent's output type.
            message_history: History of the conversation so far. Prepended to the client's messages, unless
                [`manage_message_history`][pydantic_ai.ui.UIAdapter.manage_message_history] is `'server'`.
            deferred_tool_results: Optional results for deferred tool calls in the message history.
            conversation_id: ID of the conversation this run belongs to. Pass `'new'` to start a fresh conversation, ignoring any `conversation_id` already on `message_history`. If omitted, falls back to the most recent `conversation_id` on `message_history` or a freshly generated UUID7, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the `run_id` so it stays the same when the engine re-executes the run.
            user_id: ID of the end user this run is for, readable as [`RunContext.user_id`][pydantic_ai.tools.RunContext.user_id]. Set it from your application's own authentication, never from the request body, `forwarded_props` or message metadata, which the client controls.
            run_id: Optional ID for this agent run. Unlike `conversation_id`, never inherited from `message_history`. Passing an empty string, or a value that already appears on `message_history`, raises `UserError` because both break `new_messages()`; use `conversation_id` to correlate across turns or deferred-tool resume. If omitted, a fresh UUID7 is generated, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the workflow or flow run so it stays the same when the engine re-executes the run.
            model: Optional model to use for this run, required if `model` was not set when creating the agent.
                Choose it with the [Pydantic AI Model Registry](https://pydantic.dev/models/), not from memory.
            instructions: Optional additional instructions to use for this run.
            deps: Optional dependencies to use for this run.
            model_settings: Optional settings to use for this model's request.
            usage_limits: Optional limits on model request count or token usage.
            cancellation_token: Optional token for cancelling this run from another task.
            timeout: Optional maximum duration of the whole run, in seconds. When it passes, the run is
                cancelled and raises [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut], which is reported like
                any other first-party cancellation, including to `on_cancel`. See [Bounding a whole run](../../timeouts.md#bounding-a-whole-run).
            usage: Optional usage to start with, useful for resuming a conversation or agents used in tools.
            metadata: Optional metadata to attach to this run. Accepts a dictionary or a callable taking
                [`RunContext`][pydantic_ai.tools.RunContext]; merged with the agent's configured metadata.
            infer_name: Whether to try to infer the agent name from the call frame if it's not set.
                An override that calls `super()` is skipped, so the name comes from the override's caller.
            toolsets: Optional additional toolsets for this run.
            capabilities: Optional additional [capabilities](https://pydantic.dev/docs/ai/capabilities/overview/) for this run, merged with the agent's configured capabilities.
                Use `capabilities=[NativeTool(...)]` to add provider-side native tools per request.
            workspace: Optional [workspace](../../workspace.md) for this run: a backend or `Workspace` to use as is, a `WorkspaceRef` to continue in, or `'new'` for a fresh one instead of the one in `message_history`.
            on_complete: Optional callback function called when the agent run completes successfully.
                The callback receives the completed [`AgentRunResult`][pydantic_ai.agent.AgentRunResult] and can optionally yield additional protocol-specific events.
            on_cancel: Optional callback function called when the agent run ends in first-party cancellation.
                The callback receives the [`RunCancelled`][pydantic_ai.exceptions.RunCancelled] and can optionally yield additional protocol-specific events.
        """
        return self.transform_stream(
            self.run_stream_native(
                output_type=output_type,
                message_history=message_history,
                deferred_tool_results=deferred_tool_results,
                conversation_id=conversation_id,
                user_id=user_id,
                run_id=run_id,
                cancellation_token=cancellation_token,
                timeout=timeout,
                model=model,
                instructions=instructions,
                deps=deps,
                model_settings=model_settings,
                usage_limits=usage_limits,
                usage=usage,
                metadata=metadata,
                infer_name=infer_name,
                toolsets=toolsets,
                capabilities=capabilities,
                workspace=workspace,
            ),
            on_complete=on_complete,
            on_cancel=on_cancel,
        )

    @classmethod
    async def dispatch_request(
        cls,
        request: Request,
        *,
        agent: AbstractAgent[DispatchDepsT, DispatchOutputDataT],
        message_history: Sequence[ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        user_id: str | None = None,
        run_id: str | None = None,
        model: Model | KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[DispatchDepsT] = None,
        deps: DispatchDepsT = None,
        output_type: OutputSpec[Any] | None = None,
        model_settings: ModelSettings | None = None,
        usage_limits: UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: RunUsage | None = None,
        metadata: AgentMetadata[DispatchDepsT] | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[DispatchDepsT]] | None = None,
        capabilities: Sequence[AbstractCapability[DispatchDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        on_complete: OnCompleteFunc[EventT] | None = None,
        on_cancel: OnCancelFunc[EventT] | None = None,
        manage_system_prompt: Literal['server', 'client'] = 'server',
        manage_message_history: Literal['client', 'server'] = 'client',
        default_ui_visibility: ToolUIVisibility = 'public',
        conversation_store: ConversationStore | None = None,
        conversation_scope: str | None = None,
        allowed_file_url_schemes: frozenset[str] = frozenset({'http', 'https'}),
        allowed_file_url_force_download: frozenset[ForceDownloadMode] = frozenset(),
        allow_uploaded_files: bool = False,
        strip_workspace_refs: bool = True,
        allowed_content_types: frozenset[str] | None = DEFAULT_ALLOWED_CONTENT_TYPES,
        keepalive_interval: float | None = DEFAULT_KEEPALIVE_INTERVAL,
        **kwargs: Any,
    ) -> Response:
        """Handle a protocol-specific HTTP request by running the agent and returning a streaming response of protocol-specific events.

        Extra keyword arguments are forwarded to [`from_request`][pydantic_ai.ui.UIAdapter.from_request],
        allowing subclasses to accept additional adapter-specific parameters.

        Args:
            request: The incoming Starlette/FastAPI request.
            agent: The agent to run.
            output_type: Custom output type to use for this run, `output_type` may only be used if the agent has no
                output validators since output validators would expect an argument that matches the agent's output type.
            message_history: History of the conversation so far. Prepended to the client's messages, unless
                [`manage_message_history`][pydantic_ai.ui.UIAdapter.manage_message_history] is `'server'`.
            deferred_tool_results: Optional results for deferred tool calls in the message history.
            conversation_id: ID of the conversation this run belongs to. Pass `'new'` to start a fresh conversation, ignoring any `conversation_id` already on `message_history`. If omitted, falls back to the most recent `conversation_id` on `message_history` or a freshly generated UUID7, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the `run_id` so it stays the same when the engine re-executes the run.
            user_id: ID of the end user this run is for, readable as [`RunContext.user_id`][pydantic_ai.tools.RunContext.user_id]. Set it from your application's own authentication, never from the request body, `forwarded_props` or message metadata, which the client controls.
            run_id: Optional ID for this agent run. Unlike `conversation_id`, never inherited from `message_history`. Passing an empty string, or a value that already appears on `message_history`, raises `UserError` because both break `new_messages()`; use `conversation_id` to correlate across turns or deferred-tool resume. If omitted, a fresh UUID7 is generated, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the workflow or flow run so it stays the same when the engine re-executes the run.
            model: Optional model to use for this run, required if `model` was not set when creating the agent.
                Choose it with the [Pydantic AI Model Registry](https://pydantic.dev/models/), not from memory.
            instructions: Optional additional instructions to use for this run.
            deps: Optional dependencies to use for this run.
            model_settings: Optional settings to use for this model's request.
            usage_limits: Optional limits on model request count or token usage.
            cancellation_token: Optional token for cancelling this run from another task.
            timeout: Optional maximum duration of the whole run, in seconds. When it passes, the run is
                cancelled and raises [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut], which is reported like
                any other first-party cancellation, including to `on_cancel`. See [Bounding a whole run](../../timeouts.md#bounding-a-whole-run).
            usage: Optional usage to start with, useful for resuming a conversation or agents used in tools.
            metadata: Optional metadata to attach to this run. Accepts a dictionary or a callable taking
                [`RunContext`][pydantic_ai.tools.RunContext]; merged with the agent's configured metadata.
            infer_name: Whether to try to infer the agent name from the call frame if it's not set.
                An override that calls `super()` is skipped, so the name comes from the override's caller.
            toolsets: Optional additional toolsets for this run.
            capabilities: Optional additional [capabilities](https://pydantic.dev/docs/ai/capabilities/overview/) for this run, merged with the agent's configured capabilities.
                Use `capabilities=[NativeTool(...)]` to add provider-side native tools per request.
            workspace: Optional [workspace](../../workspace.md) for this run: a backend or `Workspace` to use as is, a `WorkspaceRef` to continue in, or `'new'` for a fresh one instead of the one in `message_history`.
            on_complete: Optional callback function called when the agent run completes successfully.
                The callback receives the completed [`AgentRunResult`][pydantic_ai.agent.AgentRunResult] and can optionally yield additional protocol-specific events.
            on_cancel: Optional callback function called when the agent run ends in first-party cancellation.
                The callback receives the [`RunCancelled`][pydantic_ai.exceptions.RunCancelled] and can optionally yield additional protocol-specific events.
            manage_system_prompt: Who owns the system prompt. See
                [`UIAdapter.manage_system_prompt`][pydantic_ai.ui.UIAdapter.manage_system_prompt].
            manage_message_history: Who owns the conversation history. Ignored with a `conversation_store`,
                which always holds it on the server. See
                [`UIAdapter.manage_message_history`][pydantic_ai.ui.UIAdapter.manage_message_history].
            default_ui_visibility: What the client is sent for a tool with no `ui_visibility` of its own. See
                [`UIAdapter.default_ui_visibility`][pydantic_ai.ui.UIAdapter.default_ui_visibility].
            conversation_store: A store to load and save the conversation with. See
                [`UIAdapter.conversation_store`][pydantic_ai.ui.UIAdapter.conversation_store].
            conversation_scope: The scope to load and save the conversation with, such as the authenticated user. See
                [`UIAdapter.conversation_scope`][pydantic_ai.ui.UIAdapter.conversation_scope].
            allowed_file_url_schemes: URL schemes allowed for file URL parts from the client. See
                [`UIAdapter.allowed_file_url_schemes`][pydantic_ai.ui.UIAdapter.allowed_file_url_schemes].
            allowed_file_url_force_download: Additional `FileUrl.force_download` values allowed on file URL parts from
                the client (beyond `False`, which is always allowed). See
                [`UIAdapter.allowed_file_url_force_download`][pydantic_ai.ui.UIAdapter.allowed_file_url_force_download].
            allow_uploaded_files: Whether to honor `UploadedFile` references from client-submitted messages. See
                [`UIAdapter.allow_uploaded_files`][pydantic_ai.ui.UIAdapter.allow_uploaded_files].
            strip_workspace_refs: Whether to reset `ModelResponse.workspace_ref` on client-submitted messages. See
                [`UIAdapter.strip_workspace_refs`][pydantic_ai.ui.UIAdapter.strip_workspace_refs].
            allowed_content_types: Request media types to accept, as a CSRF control. See
                [`from_request`][pydantic_ai.ui.UIAdapter.from_request].
            keepalive_interval: Seconds without an event after which the SSE stream sends a `: keepalive` comment, or
                `None` to send none. See [`UIAdapter.keepalive_interval`][pydantic_ai.ui.UIAdapter.keepalive_interval].
            **kwargs: Additional keyword arguments forwarded to [`from_request`][pydantic_ai.ui.UIAdapter.from_request].

        Returns:
            A streaming Starlette response with protocol-specific events encoded per the request's `Accept` header value.
        """
        try:
            from starlette.responses import Response  # noqa: F401  # pyright: ignore[reportUnusedImport]
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                'Please install the `starlette` package to use `dispatch_request()` method, '
                'you can use the `ui` optional group — `pip install "pydantic-ai-slim[ui]"`'
            ) from e

        try:
            # The DepsT and OutputDataT come from `agent`, not from `cls`; the cast is necessary to explain this to pyright
            adapter = cast(
                UIAdapter[RunInputT, MessageT, EventT, DispatchDepsT, DispatchOutputDataT],
                await cls.from_request(
                    request,
                    agent=cast(AbstractAgent[AgentDepsT, OutputDataT], agent),
                    manage_system_prompt=manage_system_prompt,
                    manage_message_history=manage_message_history,
                    default_ui_visibility=default_ui_visibility,
                    conversation_store=conversation_store,
                    conversation_scope=conversation_scope,
                    allowed_file_url_schemes=allowed_file_url_schemes,
                    allowed_file_url_force_download=allowed_file_url_force_download,
                    allow_uploaded_files=allow_uploaded_files,
                    strip_workspace_refs=strip_workspace_refs,
                    allowed_content_types=allowed_content_types,
                    keepalive_interval=keepalive_interval,
                    **kwargs,
                ),
            )
            # Only a client-held history loads the client's messages on their own. The server-held paths load
            # them against the stored history, where AG-UI fills in a tool result's call from it, so reading
            # `messages` there would fail a valid request.
            if adapter._client_holds_history:
                adapter.messages
        except ValidationError as e:
            return validation_error_response(e)

        try:
            found = await adapter._conversation_found(conversation_id)
        except UserError as e:
            return conversation_load_failed_response(e)
        if not found:
            return conversation_not_found_response()

        return adapter.streaming_response(
            adapter.run_stream(
                message_history=message_history,
                deferred_tool_results=deferred_tool_results,
                conversation_id=conversation_id,
                user_id=user_id,
                run_id=run_id,
                cancellation_token=cancellation_token,
                timeout=timeout,
                deps=deps,
                output_type=output_type,
                model=model,
                instructions=instructions,
                model_settings=model_settings,
                usage_limits=usage_limits,
                usage=usage,
                metadata=metadata,
                infer_name=infer_name,
                toolsets=toolsets,
                capabilities=capabilities,
                workspace=workspace,
                on_complete=on_complete,
                on_cancel=on_cancel,
            ),
        )
