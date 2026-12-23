"""Shared utilities for the AG-UI protocol integration."""

from __future__ import annotations

import importlib.metadata
import json
import re
import warnings
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Final, Literal, Required

import pydantic_core
from typing_extensions import TypedDict

from ..._utils import is_str_dict
from ...messages import (
    RetryFeedbackPart,
    RetryInfo,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolPartKind,
    ToolRetryCause,
    _part_without_provider_state,  # pyright: ignore[reportPrivateUsage]
    _replayed_provider_details,  # pyright: ignore[reportPrivateUsage]
    _tool_return_text,  # pyright: ignore[reportPrivateUsage]
    parse_tool_kind,
    tool_return_content_ta,
)
from .._adapter import parse_tool_retry, retry_feedback_from_payload, retry_feedback_payload, tool_retry_payload
from .._utils import without_internal_text_metadata

ENCRYPTED_VALUE_VERSION = (0, 1, 11)
"""AG-UI version that added the `encrypted_value` field to `ToolCall` and to `BaseMessage` (so to
`ToolMessage`, `SystemMessage` and `UserMessage` alike).

Gates the field-based `tool_kind`, tool-result `outcome`, retry-feedback and `StructuredContent` round-trips
in `dump_messages`/`load_messages`. The streaming carrier (`ReasoningEncryptedValueEvent`) is a separate
`REASONING_*` event gated on `REASONING_VERSION` — see `tool_kind_encrypted_value`.
"""

REASONING_VERSION = (0, 1, 11)
"""AG-UI version at and above which we emit `REASONING_*` events rather than `THINKING_*`.

0.1.11 is where the whole reasoning surface landed: the `REASONING_*` events, `ReasoningMessage`,
and `ReasoningEncryptedValueEvent`. So this also gates whether a `ThinkingPart` survives
`dump_messages`, and whether thinking signatures, `tool_kind` and a non-`'success'` `outcome` have
a streaming carrier at all. `THINKING_*` carries none of them, and is deprecated upstream in favor
of `REASONING_*` ([ag-ui#1050](https://github.com/ag-ui-protocol/ag-ui/pull/1050)).

Equal to `ENCRYPTED_VALUE_VERSION` because `encrypted_value` shipped in that same release. They
stay separate constants because they gate different surfaces — the event family here, the
`ToolCall`/`ToolMessage` field there — and nothing guarantees they move together again.
"""

REASONING_MESSAGE_ROLE_VERSION = (0, 1, 14)
"""AG-UI version that changed `ReasoningMessageStartEvent.role` from `'assistant'` to `'reasoning'`.

The field is a `Literal`, so the value we emit has to match the *installed* model exactly or
constructing the event raises — see `REASONING_MESSAGE_ROLE`.
"""

MULTIMODAL_VERSION = (0, 1, 15)
"""AG-UI version that introduced typed multimodal input content (Image/Audio/Video/Document)."""

ACTIVITY_EVENTS_VERSION = (0, 1, 19)
"""AG-UI version that introduced activity snapshot and delta events."""

INTERRUPTS_VERSION = (0, 1, 19)
"""AG-UI version that introduced the interrupt-aware run lifecycle.

`RunFinishedEvent.outcome` (`RunFinishedSuccessOutcome` | `RunFinishedInterruptOutcome`),
`Interrupt`, `ResumeEntry`, and `RunAgentInput.resume` were added in
[ag-ui-protocol#1569](https://github.com/ag-ui-protocol/ag-ui/pull/1569).
"""

LIFECYCLE_1_0_VERSION = (1, 0)
"""AG-UI version that added `RUN_STARTED.protocolVersion`, the `cancelled` outcome, `pendingToolCallIds` and `usage`."""

BUILTIN_TOOL_CALL_ID_PREFIX: Final[str] = 'pyd_ai_builtin'

INTERRUPT_ID_PREFIX: Final[str] = 'int-'
"""Prefix used to derive an `Interrupt.id` from a `ToolCallPart.tool_call_id`.

The same prefix is stripped on resume to map `ResumeEntry.interrupt_id` back to a `tool_call_id`.
Keep this string stable — clients may persist `Interrupt.id` across page reloads.
"""

FILE_ACTIVITY_TYPE: Final[str] = 'pydantic_ai_file'
"""Activity type for agent-generated files stored as AG-UI ActivityMessages."""

COMPACTION_ACTIVITY_TYPE: Final[str] = 'pydantic_ai_compaction'
"""Activity type for compaction parts stored as AG-UI ActivityMessages."""

UPLOADED_FILE_ACTIVITY_TYPE: Final[str] = 'pydantic_ai_uploaded_file'
"""Activity type for uploaded files stored as AG-UI ActivityMessages."""

TOOL_AVAILABILITY_DELTA_ACTIVITY_TYPE: Final[str] = 'pydantic_ai_tool_availability_delta'
"""Activity type for tool availability changes stored as AG-UI ActivityMessages."""

CAPABILITY_LOAD_DELTA_ACTIVITY_TYPE: Final[str] = 'pydantic_ai_capability_load_delta'
"""Activity type for capabilities loaded from code stored as AG-UI ActivityMessages."""

CONVERSATION_SAVED_EVENT_NAME: Final[str] = 'pydantic_ai_conversation_saved'
"""Custom event name for the entries a `conversation_store` save stored, sent after the run."""

MODEL_SETTINGS_DELTA_ACTIVITY_TYPE: Final[str] = 'pydantic_ai_model_settings_delta'
"""Activity type for changes to the thinking effort in effect stored as AG-UI ActivityMessages."""

MODEL_RESPONSE_REJECTED_EVENT_NAME: Final[str] = 'pydantic_ai_model_response_rejected'
"""`CustomEvent` name for a streamed response that was rejected, naming the assistant message that streamed it."""

ENQUEUED_MESSAGES_ACTIVITY_TYPE: Final[str] = 'pydantic_ai_enqueued_messages'
"""Activity type for messages delivered into the run by `RunContext.enqueue`, stored as AG-UI ActivityMessages."""


class FileActivityContent(TypedDict, total=False):
    """Content schema for `ActivityMessage` with `activity_type=pydantic_ai_file`."""

    url: Required[str]
    media_type: str
    id: str
    provider_name: str
    provider_details: dict[str, Any]
    canonical_system: str
    vendor_metadata: dict[str, Any]


class UploadedFileActivityContent(TypedDict, total=False):
    """Content schema for `ActivityMessage` with `activity_type=pydantic_ai_uploaded_file`."""

    file_id: Required[str]
    provider_name: Required[str]
    media_type: str
    identifier: str
    vendor_metadata: dict[str, Any]


_AG_UI_VERSION_RE = re.compile(r'(\d+(?:\.\d+)*)')


def parse_ag_ui_version(version: str) -> tuple[int, ...]:
    """Parse an AG-UI version string (e.g. `'0.1.13'`) into a comparable tuple.

    Pre-release suffixes like `a1`, `b2`, `rc1`, `.dev0` are stripped before parsing.
    """
    from ...exceptions import UserError

    match = _AG_UI_VERSION_RE.match(version)
    if not match:
        raise UserError(f"Invalid AG-UI version {version!r}: expected a dotted numeric version like '0.1.13'")
    return tuple(int(x) for x in match.group(1).split('.'))


def detect_ag_ui_version() -> str:
    """Detect the installed ag-ui-protocol version string.

    Returns the raw installed version (e.g. `'0.1.13'`), or `'0.1.10'` as fallback.
    """
    try:
        return importlib.metadata.version('ag-ui-protocol')
    except Exception:
        return '0.1.10'


DEFAULT_AG_UI_VERSION: str = detect_ag_ui_version()
"""The default AG-UI version, auto-detected from the installed `ag-ui-protocol` package."""

REASONING_MESSAGE_ROLE: str = (
    'reasoning' if parse_ag_ui_version(DEFAULT_AG_UI_VERSION) >= REASONING_MESSAGE_ROLE_VERSION else 'assistant'
)
"""The correct `role` value for `ReasoningMessageStartEvent`, based on the installed SDK version."""


def thinking_encrypted_metadata(part: ThinkingPart, *, canonical_system: str | None = None) -> dict[str, Any]:
    """Collect non-None metadata fields from a ThinkingPart for AG-UI encrypted_value.

    `canonical_system` is the response's, when it applies to the part (see `part_canonical_system`).
    """
    encrypted: dict[str, Any] = {}
    if part.id is not None:
        encrypted['id'] = part.id
    if part.signature is not None:
        encrypted['signature'] = part.signature
    replayed = replace(part, provider_details=_replayed_provider_details(part.part_kind, part.provider_details))
    encrypted.update(part_provider_metadata(replayed, canonical_system=canonical_system))
    return encrypted


_ENCRYPTED_VALUE_NAMESPACE: Final = 'pydantic_ai'
"""Top-level key our payload is nested under inside an AG-UI `encrypted_value` blob, so a genuine
provider blob in the same slot is never mistaken for our data."""


def _namespaced_encrypted_value(payload: Mapping[str, object]) -> str:
    """Pack a payload into an AG-UI `encrypted_value` blob under the `pydantic_ai` namespace."""
    return json.dumps({_ENCRYPTED_VALUE_NAMESPACE: payload})


class PartProviderMetadata(TypedDict, total=False):
    """A `TextPart`'s or `ToolCallPart`'s provider fields, as an AG-UI `encrypted_value` carries them.

    `canonical_system` is the response's, when it applies to the part (see `part_canonical_system`).
    """

    provider_name: str
    provider_details: dict[str, Any]
    canonical_system: str


def part_provider_metadata(
    part: TextPart | ThinkingPart | ToolCallPart,
    *,
    canonical_system: str | None,
    as_client_held: bool = False,
) -> PartProviderMetadata:
    """Collect the provider fields of `part` that are set, for its `encrypted_value` carrier.

    They're what a model needs to send its own part data back, such as a Gemini thought signature: the data in
    `provider_details`, and the `provider_name` and `canonical_system` that say it goes back to the system that
    issued it. With `as_client_held`, only the `provider_details` that `sanitize_messages` keeps for a client-held history are.
    """
    metadata: PartProviderMetadata = {}
    if part.provider_name is not None:
        metadata['provider_name'] = part.provider_name
    details = _part_without_provider_state(part).provider_details if as_client_held else part.provider_details
    if details is not None:
        metadata['provider_details'] = details
    if canonical_system is not None:
        metadata['canonical_system'] = canonical_system
    return metadata


def parse_part_provider_metadata(payload: object) -> PartProviderMetadata:
    """Read a part's provider fields from client-supplied `encrypted_value` data.

    A field of the wrong type reads as absent, so malformed data degrades to a part without provider fields.
    """
    metadata: PartProviderMetadata = {}
    if not is_str_dict(payload):
        return metadata
    if isinstance(provider_name := payload.get('provider_name'), str):
        metadata['provider_name'] = provider_name
    if is_str_dict(provider_details := payload.get('provider_details')):
        metadata['provider_details'] = provider_details
    if isinstance(canonical_system := payload.get('canonical_system'), str):
        metadata['canonical_system'] = canonical_system
    return metadata


def tool_kind_encrypted_value(
    tool_kind: ToolPartKind | None,
    outcome: Literal['success', 'failed', 'denied', 'interrupted', 'retried', 'skipped'] | None = None,
    retry: RetryInfo[ToolRetryCause] | None = None,
    provider: PartProviderMetadata | None = None,
) -> str | None:
    """Pack a part's `tool_kind` into an AG-UI `encrypted_value` blob, namespaced under `pydantic_ai`.

    AG-UI documents `encrypted_value` for opaque, client-echoed reasoning continuity, and its
    standard reducer can attach it to a message or tool call. AG-UI has no generic per-tool metadata
    event, so we also use that reducer-compatible carrier for Pydantic AI continuity claims. This is
    a namespaced compatibility mechanism, not a claim that the payload is encrypted reasoning. Our
    payload is nested under a `pydantic_ai` key so a genuine provider blob in the same slot (e.g.
    Google's encrypted thinking on a tool call) is never read as our data. The claim is untrusted
    coming back in: `parse_encrypted_tool_kind` returns it only when the key is present, and it
    degrades to a plain part if it doesn't validate.

    A non-`'success'` result outcome rides the same payload: a `ToolMessage` has no outcome slot,
    so without the claim a dump/load round-trip would upgrade a failed/denied/interrupted return to
    `'success'` — and since `outcome` can affect how a return is serialized to a provider (e.g. a
    native error channel), that would silently change the request bytes and break the prompt-cache
    prefix stability the repaired history is designed to keep. A retried return's `retry` rides along
    too, so an application auditing rejected calls still sees it after a round-trip. A tool call's
    `provider` fields ride along as well (see `part_provider_metadata`).
    """
    payload: dict[str, object] = {}
    if tool_kind is not None:
        payload['tool_kind'] = tool_kind
    if outcome is not None and outcome != 'success':
        payload['outcome'] = outcome
    if retry is not None:
        payload['retry'] = tool_retry_payload(retry)
    if provider:
        payload.update(provider)
    if not payload:
        return None
    return _namespaced_encrypted_value(payload)


class _EncryptedValueKwargs(TypedDict, total=False):
    """`encrypted_value` kwarg for a `ToolCall`/`ToolMessage`/`UserMessage`, absent when there's nothing to carry."""

    encrypted_value: str


def tool_kind_encrypted_value_kwargs(
    tool_kind: ToolPartKind | None,
    *,
    supported: bool,
    outcome: Literal['success', 'failed', 'denied', 'interrupted', 'retried', 'skipped'] | None = None,
    retry: RetryInfo[ToolRetryCause] | None = None,
    provider: PartProviderMetadata | None = None,
) -> _EncryptedValueKwargs:
    """`ToolCall`/`ToolMessage` kwargs carrying claims as an `encrypted_value`, or empty to omit it.

    Carries `tool_kind`, a non-`'success'` result outcome and a tool call's provider fields (see
    `tool_kind_encrypted_value`).
    Empty when the target version predates the `encrypted_value` field (`supported=False`) or the part
    has nothing to carry, so — like the streaming carrier — the field is only ever set when there's a
    claim to carry, never written as a bare `null` a pre-0.1.11 client wouldn't expect.
    """
    value = tool_kind_encrypted_value(tool_kind, outcome, retry, provider) if supported else None
    return {'encrypted_value': value} if value is not None else {}


def retry_feedback_encrypted_value_kwargs(part: RetryFeedbackPart, *, supported: bool) -> _EncryptedValueKwargs:
    """Message kwargs carrying the `RetryFeedbackPart` the message's text was rendered from.

    The same namespaced `encrypted_value` carrier as `tool_kind_encrypted_value`, used here because
    neither a `SystemMessage` nor a `UserMessage` has another metadata slot. It is what tells our own
    rendered feedback apart from a message the client wrote, and what restores the part's `cause` and
    raw content — neither of which the rendered text alone can give back.

    Empty when the target version predates the field (`supported=False`), in which case the message
    reloads as a plain prompt part and `dump_messages` warns via
    `warn_encrypted_value_not_persisted`.
    """
    if not supported:
        return {}
    return {'encrypted_value': _namespaced_encrypted_value({'retry_feedback': retry_feedback_payload(part)})}


def system_prompt_encrypted_value_kwargs(identity: dict[str, str]) -> _EncryptedValueKwargs:
    """`SystemMessage` kwargs carrying a system prompt's identity: see `system_prompt_identity_payload`."""
    return {'encrypted_value': _namespaced_encrypted_value({'system_prompt': identity})}


def warn_encrypted_value_not_persisted(ag_ui_version: str) -> None:
    """Warn that the claims riding on `encrypted_value` are lost when dumping below `ENCRYPTED_VALUE_VERSION`.

    The carrier only exists from 0.1.11, so on older versions features like lazy capabilities and tool
    search silently forget their state across a round-trip, and harness retry feedback reloads as an
    operator-authored system prompt or a user prompt, depending on the voice it was dumped in;
    upgrading the client fixes both. A system prompt's identity (`context_id` and `dynamic_ref`) also
    rides there, so it's lost too, but doesn't arm this warning on its own: that loss predates the carrier.
    """
    warnings.warn(
        f'ag-ui-protocol {ag_ui_version} predates the `encrypted_value` field (added in 0.1.11), so '
        'the claims Pydantic AI carries there cannot survive a dump/load round-trip: the `tool_kind` '
        'of typed tool parts (e.g. lazy capabilities, tool search) is dropped and those parts reload '
        'as their base classes, and a `RetryFeedbackPart` reloads as a plain `SystemPromptPart` or '
        '`UserPromptPart`. A system prompt also loses the `context_id` and `dynamic_ref` that link it to '
        'its `@agent.system_prompt` function. '
        'Upgrade the client to ag-ui-protocol >= 0.1.11 to preserve them.',
        UserWarning,
        stacklevel=3,
    )


def _parse_encrypted_namespace(encrypted_value: str | None) -> dict[str, Any] | None:
    """Extract the `pydantic_ai` namespace from an AG-UI `encrypted_value` blob, or `None`.

    Client-supplied and untrusted: anything that isn't a JSON object with a `pydantic_ai` object
    inside reads as `None`, so a genuine provider encrypted blob in the same slot is never read
    as our data.
    """
    if not encrypted_value:
        return None
    try:
        data = json.loads(encrypted_value)
    except (ValueError, RecursionError):  # also integers past the digit limit, and deeply nested JSON
        return None
    if not is_str_dict(data):
        return None
    namespaced = data.get(_ENCRYPTED_VALUE_NAMESPACE)
    return namespaced if is_str_dict(namespaced) else None


def structured_content_encrypted_value_kwargs(payloads: dict[int, dict[str, Any]]) -> _EncryptedValueKwargs:
    """`UserMessage` kwargs carrying the structured content payloads of its text items, or empty to omit it.

    AG-UI has no structured user input, so a `StructuredContent` is sent as a text item the frontend shows, and
    what text can't carry, keyed by the item's position in the message content, rides the message's
    `encrypted_value` (from 0.1.11), namespaced as in `tool_kind_encrypted_value`. Empty when there's nothing to
    carry, so the field is never written as a bare `null`.
    """
    if not payloads:
        return {}
    entries = {str(index): payload for index, payload in payloads.items()}
    return {'encrypted_value': _namespaced_encrypted_value({'structured_content': entries})}


def text_provider_encrypted_value_kwargs(provider: PartProviderMetadata, *, supported: bool) -> _EncryptedValueKwargs:
    """`AssistantMessage` kwargs carrying the provider fields of its text, or empty to omit it.

    Keyed by the text's position in the message content, as `structured_content_encrypted_value_kwargs` keys a
    `UserMessage`'s text items: an `AssistantMessage`'s content is one string, so that's position 0. Empty when
    the target version predates the `encrypted_value` field (`supported=False`) or there's nothing to carry.
    """
    if not supported or not provider:
        return {}
    return {'encrypted_value': _namespaced_encrypted_value({'text': {'0': provider}})}


def parse_encrypted_text_provider_metadata(encrypted_value: str | None) -> PartProviderMetadata:
    """Read the provider fields of an `AssistantMessage`'s text from its `encrypted_value`.

    Client-supplied and untrusted: a forged or malformed namespace reads as no fields.
    """
    namespaced = _parse_encrypted_namespace(encrypted_value)
    entries = namespaced.get('text') if namespaced is not None else None
    return parse_part_provider_metadata(entries.get('0') if is_str_dict(entries) else None)


def parse_encrypted_structured_content(encrypted_value: str | None) -> dict[str, Any]:
    """Read the structured content payloads, keyed by content position, from a `UserMessage`'s `encrypted_value`.

    Client-supplied and untrusted: anything malformed reads as no payload, so the text loads as plain text. The
    keys are looked up by the positions of the message's text items, never parsed, so no key can raise.
    """
    namespaced = _parse_encrypted_namespace(encrypted_value)
    entries = namespaced.get('structured_content') if namespaced is not None else None
    return entries if is_str_dict(entries) else {}


def parse_encrypted_tool_kind(encrypted_value: str | None) -> ToolPartKind | None:
    """Read a `tool_kind` claim from the `pydantic_ai` namespace of an AG-UI `encrypted_value` blob.

    A forged or unknown claim reads as `None`, so it degrades to a plain part.
    """
    namespaced = _parse_encrypted_namespace(encrypted_value)
    if namespaced is None:
        return None
    tool_kind = namespaced.get('tool_kind')
    return parse_tool_kind(tool_kind) if isinstance(tool_kind, str) else None


def parse_encrypted_tool_call_provider_metadata(encrypted_value: str | None) -> PartProviderMetadata:
    """Read a tool call's provider fields from the `pydantic_ai` namespace of an AG-UI `encrypted_value` blob.

    Client-supplied and untrusted: a forged or malformed namespace reads as no fields.
    """
    return parse_part_provider_metadata(_parse_encrypted_namespace(encrypted_value))


def parse_encrypted_outcome(
    encrypted_value: str | None,
) -> Literal['failed', 'denied', 'interrupted', 'retried', 'skipped'] | None:
    """Read an outcome claim from the `pydantic_ai` namespace of an AG-UI `encrypted_value` blob.

    Only non-`'success'` outcomes are ever carried (`'success'` is the default), so an absent or
    unrecognized client-supplied value reads as `None` and the result loads as a regular
    successful return.
    """
    namespaced = _parse_encrypted_namespace(encrypted_value)
    if namespaced is None:
        return None
    outcome = namespaced.get('outcome')
    if outcome in ('failed', 'denied', 'interrupted', 'retried', 'skipped'):
        return outcome
    return None


def parse_encrypted_tool_retry(
    encrypted_value: str | None,
) -> RetryInfo[ToolRetryCause] | None:
    """Read a retried tool return's `retry` claim from the `pydantic_ai` namespace of an `encrypted_value` blob."""
    namespaced = _parse_encrypted_namespace(encrypted_value)
    return None if namespaced is None else parse_tool_retry(namespaced.get('retry'))


def parse_encrypted_system_prompt(encrypted_value: str | None) -> object:
    """Read a system prompt's identity claim, unvalidated, from the `pydantic_ai` namespace of an `encrypted_value`."""
    namespaced = _parse_encrypted_namespace(encrypted_value)
    return None if namespaced is None else namespaced.get('system_prompt')


def parse_encrypted_retry_feedback(encrypted_value: str | None) -> RetryFeedbackPart | None:
    """Read a `RetryFeedbackPart` claim from the `pydantic_ai` namespace of an `encrypted_value` blob.

    An absent, forged or malformed claim reads as `None`, so the message it rode on stays a plain
    prompt part — see `retry_feedback_from_payload` for why the marker separates provenance rather
    than proving it.
    """
    namespaced = _parse_encrypted_namespace(encrypted_value)
    if namespaced is None:
        return None
    return retry_feedback_from_payload(namespaced.get('retry_feedback'))


def parse_builtin_tool_call_id(tool_call_id: str) -> tuple[str, str] | None:
    """Split a builtin tool-call id into its `(provider_name, original_id)`.

    Inverse of the `'|'.join([prefix, provider_name, original_id])` encoding. Returns
    `None` when `tool_call_id` is not a well-formed builtin id, so a malformed
    client-supplied id degrades to the plain tool-call path instead of raising on unpack.
    """
    if not tool_call_id.startswith(BUILTIN_TOOL_CALL_ID_PREFIX):
        return None
    parts = tool_call_id.split('|', 2)
    if len(parts) != 3:
        return None
    return parts[1], parts[2]


def dump_tool_return_content(content: Any) -> str:
    """Serialize a tool-return `content` value into an AG-UI `ToolMessage.content` / `ToolCallResultEvent.content` string.

    Inverse of [`rehydrate_tool_return_content`][pydantic_ai.ui.ag_ui._utils.rehydrate_tool_return_content],
    kept symmetric with it so a `ToolReturnPart` round-trips faithfully. `.content` is the source of truth
    (`.files` is derived from it), so dumping the full content — multimodal files included — and validating
    it back reconstructs the part. Used for both history serialization (`dump_messages`) and the live event
    stream, so a file a tool returns survives the round-trip through a streaming frontend and can be sent
    back to the model on the next step.

    - A plain string is emitted verbatim, not JSON-wrapped, so the loader hands the original string back.
    - A mapping or sequence — structured returns and anything carrying files at any depth — is dumped
      through `tool_return_content_ta`, so nested `BinaryContent`/`ImageUrl`/... become base64/URL dicts
      that the loader restores to their subclasses. Nested raw `bytes` use UTF-8, so they can change the
      model-facing text after a round trip; use `BinaryContent` for binary data.
      The reserved `__pydantic_ai__` namespace of `TextContent` metadata in it stays server-side.
    - A scalar is JSON-dumped too, but reloads as its string form because AG-UI content is text-only. A
      scalar whose JSON form is a string (a `datetime`, say) is emitted as the same unquoted text the model
      sees, so the reloaded `str` renders to the model exactly as the original value did.
    """
    if isinstance(content, str):
        return content
    if content is None:
        return ''
    dumped = tool_return_content_ta.dump_json(without_internal_text_metadata(content))
    if dumped.startswith(b'"'):
        # The model's adapter uses base64 for bytes; this adapter defaults to UTF-8.
        return _tool_return_text(content)
    return dumped.decode()


def rehydrate_tool_return_content(content: Any) -> Any:
    """Rehydrate an AG-UI tool-return `content` value into `ToolReturnContent`, restoring multimodal subclasses.

    Inverse of [`dump_tool_return_content`][pydantic_ai.ui.ag_ui._utils.dump_tool_return_content].
    Content is a string on the wire; for structured and file-bearing returns it's our own JSON dump, parsed
    back through `tool_return_content_ta` so multimodal items nested in a mapping or list (`BinaryContent`,
    `ImageUrl`, `UploadedFile`, ...) come back as their subclasses. Image `BinaryContent` is narrowed to
    `BinaryImage`.

    Only a parsed mapping or sequence is run back through the union, since nested multimodal items can
    only live inside those. A non-JSON string (plain-text return) and a parsed JSON scalar (`'123'`,
    `'true'`) are returned as the original string: content is text-only, so a scalar is indistinguishable
    from a string on the wire and rehydrating it would silently turn `'123'` into `123`. JSON nested past
    the depth limit of `pydantic_core.from_json` is returned as the original string too, the same limit
    `RunAgentInput.model_validate_json` applies to the request body. An already-structured (non-string)
    `content` is validated directly.
    """
    if isinstance(content, str):
        try:
            parsed = pydantic_core.from_json(content)
        except (ValueError, TypeError):  # `TypeError` on a str holding a lone surrogate
            return content
        if not isinstance(parsed, (dict, list)):
            return content
        return tool_return_content_ta.validate_python(parsed)
    if isinstance(content, (dict, list)):
        return tool_return_content_ta.validate_python(content)
    return content
