from __future__ import annotations

import functools
import socket
import threading
import typing
import warnings
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
    Set as AbstractSet,
)
from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from itertools import chain, count
from threading import Lock
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar, assert_never, cast, overload
from urllib.parse import parse_qs, urlparse

import anyio.to_thread
from pydantic_core import to_json
from typing_extensions import ParamSpec, TypedDict

try:
    import botocore
    from botocore.client import BaseClient
    from botocore.eventstream import ParserError as EventStreamParserError
    from botocore.exceptions import (
        BotoCoreError,
        ClientError,
        ConnectionError as BotocoreConnectionError,
        ConnectTimeoutError,
        HTTPClientError,
        ReadTimeoutError,
    )
    from botocore.model import StructureShape
    from botocore.response import StreamingBody
    from urllib3.exceptions import HTTPError as Urllib3HTTPError, TimeoutError as Urllib3TimeoutError
except ImportError as _import_error:
    raise ImportError(
        'Please install `boto3` to use the Bedrock model, '
        'you can use the `bedrock` optional group — `pip install "pydantic-ai-slim[bedrock]"`'
    ) from _import_error

from pydantic_ai import (
    AudioUrl,
    BinaryContent,
    CachePoint,
    Citation,
    CompactionPart,
    ContentCitationAnchor,
    DocumentCitationSource,
    DocumentUrl,
    FilePart,
    FinishReason,
    ImageUrl,
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelMessage,
    ModelProfileSpec,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
    ModelResponseStreamEvent,
    MultiModalContent,
    NativeToolCallPart,
    NativeToolReturnPart,
    SpeechPart,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
    VideoUrl,
    WebCitationSource,
    _model_errors,
    _utils,
    usage,
)
from pydantic_ai._file_input import (
    KNOWN_DOCUMENT_MEDIA_TYPES,
    KNOWN_IMAGE_MEDIA_TYPES,
    KNOWN_VIDEO_MEDIA_TYPES,
    file_input_feature,
)
from pydantic_ai._gateway_cost import fill_gateway_header_cost, gateway_reported_cost
from pydantic_ai._instrumentation import add_input_transformations_event
from pydantic_ai._run_context import RunContext
from pydantic_ai._thinking_part import REDACTED_THINKING_PART_IDS, render_replayed_thinking
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelHTTPError,
    ModelNotFoundError,
    ModelSchemaTooComplexError,
    ModelServerError,
    UserError,
    _FeatureUnsupportedNotImplementedError,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.messages import (
    _PYDANTIC_AI_METADATA_KEY,  # pyright: ignore[reportPrivateUsage]
    ERROR_OUTCOMES,
    RETURN_VALUE_KEY,
    InstructionPart,
    _document_format,  # pyright: ignore[reportPrivateUsage]
    _tool_result_provenance_tags,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.models import (
    Model,
    ModelRequestParameters,
    StreamedResponse,
    _download_item,  # pyright: ignore[reportPrivateUsage]
    _request_scoped_suffix_start,  # pyright: ignore[reportPrivateUsage]
    _request_scoped_tail_texts,  # pyright: ignore[reportPrivateUsage]
    _sendable_request_parts,  # pyright: ignore[reportPrivateUsage]
    _suggest_known_model_id_from_provider_error,  # pyright: ignore[reportPrivateUsage]
    _unconverted_speech_part_error,  # pyright: ignore[reportPrivateUsage]
    _unprepared_part_error,  # pyright: ignore[reportPrivateUsage]
    _UnpreparedPart,  # pyright: ignore[reportPrivateUsage]
    _unprojected_instruction_delta_error,  # pyright: ignore[reportPrivateUsage]
    check_allow_model_requests,
)
from pydantic_ai.models._anthropic_max_tokens import cap_max_tokens
from pydantic_ai.models._anthropic_sampling import drop_conflicting_sampling_settings
from pydantic_ai.models._anthropic_schema_limits import (
    SCHEMA_TOO_COMPLEX_HINT,
    default_output_mode_within_limits,
    is_schema_too_complex_error,
    limit_exceeded_error,
    model_exceeded_limit,
)
from pydantic_ai.models._prompt_cache import (
    excess_cache_points,
    instruction_cache_boundaries,
    previous_tail_needing_breakpoint,
    raise_earlier_cache_ttls,
    split_cache_setting,
    split_instruction_cache_points,
)
from pydantic_ai.models._thinking_binding import (
    STALE_THINKING_BLOCK_MARKER,
    THINKING_BINDING_BETA,
    AnthropicStaleThinkingBlockWarning,
    can_add_drop_block,
    drop_stale_thinking_blocks,
)
from pydantic_ai.models._tool_choice import (
    FORCING_UNSUPPORTED_REASON,
    resolve_tool_choice,
    support_tool_forcing,
    tool_forcing_unavailable_reason,
)
from pydantic_ai.models._transport_errors import redact_echoed_header_value, transport_error_message
from pydantic_ai.native_tools import AbstractNativeTool, CodeExecutionTool
from pydantic_ai.output import DEFAULT_OUTPUT_TOOL_NAME, StructuredOutputMode
from pydantic_ai.profiles import ModelProfile, merge_profile
from pydantic_ai.profiles.anthropic import (
    ANTHROPIC_SAMPLING_PARAMS,
    ANTHROPIC_THINKING_BUDGET_MAP,
    AnthropicThinkingDisplay,
    resolve_anthropic_effort,
    resolve_anthropic_thinking_display,
)
from pydantic_ai.profiles.openai import OPENAI_REASONING_EFFORT_MAP
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.providers.bedrock import BedrockModelProfile, remove_bedrock_geo_prefix
from pydantic_ai.settings import (
    CacheConfig,
    CacheRetention,
    CacheSetting,
    ModelSettings,
    ThinkingLevel,
    merge_model_settings,
)
from pydantic_ai.tools import ToolDefinition

if TYPE_CHECKING:
    from botocore.eventstream import EventStream
    from mypy_boto3_bedrock_runtime import BedrockRuntimeClient
    from mypy_boto3_bedrock_runtime.literals import (
        StopReasonType,
    )
    from mypy_boto3_bedrock_runtime.type_defs import (
        CachePointBlockTypeDef,
        CitationOutputTypeDef,
        CitationsContentBlockOutputTypeDef,
        CitationsDeltaTypeDef,
        ContentBlockDeltaEventTypeDef,
        ContentBlockOutputTypeDef,
        ContentBlockStartEventTypeDef,
        ContentBlockStopEventTypeDef,
        ContentBlockUnionTypeDef,
        ConverseRequestTypeDef,
        ConverseResponseTypeDef,
        ConverseStreamOutputTypeDef,
        ConverseStreamResponseTypeDef,
        ConverseTokensRequestTypeDef,
        CountTokensRequestTypeDef,
        DocumentBlockTypeDef,
        DocumentSourceTypeDef,
        GuardrailConfigurationTypeDef,
        InferenceConfigurationTypeDef,
        JsonSchemaDefinitionTypeDef,
        MessageUnionTypeDef,
        OutputConfigTypeDef,
        PerformanceConfigurationTypeDef,
        PromptVariableValuesTypeDef,
        ReasoningContentBlockDeltaTypeDef,
        ReasoningContentBlockOutputTypeDef,
        S3LocationTypeDef,
        ServiceTierTypeDef,
        SystemContentBlockTypeDef,
        TokenUsageTypeDef,
        ToolChoiceTypeDef,
        ToolConfigurationTypeDef,
        ToolResultBlockOutputTypeDef,
        ToolResultContentBlockOutputTypeDef,
        ToolSpecificationTypeDef,
        ToolTypeDef,
        ToolUseBlockOutputTypeDef,
    )


# botocore parses a 200 body that's empty, not JSON, or JSON without the operation's fields to a response lacking them,
# instead of raising.
_MISSING_RESPONSE_FIELD = 'Response has no {field!r} field'
_DATA_RETENTION_HINT = (
    "Bedrock rejected this model under the account's data retention mode for this Region. Models that require human "
    "review, such as Claude Fable 5 and 5.1, need the account's data retention mode set to `aws_review` (or the legacy "
    "`provider_data_share`) with the Bedrock control plane's `PutAccountDataRetention` API, as it can't be set per "
    'request. See https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html'
)


@contextmanager
def _map_api_errors(
    model_name: str,
    model_id_namespace: str = 'bedrock',
    *,
    strict_schema_limits: bool = False,
    tool_defs: Mapping[str, ToolDefinition] | None = None,
    url_derived_toolset_ids: AbstractSet[str] | None = None,
) -> Generator[None]:
    """Map Bedrock errors to Pydantic AI exceptions.

    `strict_schema_limits` says whether the model compiles strict schemas with Anthropic's limits, so that a 400 for
    schemas too complex to compile gets a hint.
    """
    try:
        yield
    except ClientError as e:
        raise _map_client_error(
            e,
            model_name,
            model_id_namespace,
            strict_schema_limits=strict_schema_limits,
            tool_defs=tool_defs,
            url_derived_toolset_ids=url_derived_toolset_ids,
        ) from e
    except (HTTPClientError, BotocoreConnectionError) as e:
        # botocore raises transport failures (timeouts, connection errors) as `BotoCoreError`, not `ClientError`.
        timeout = isinstance(e, (ReadTimeoutError, ConnectTimeoutError))
        raise _model_errors.connection_error(model_name, redact_echoed_header_value(str(e)), e, timeout=timeout) from e
    except _model_errors.aws_credential_retrieval_errors() as e:
        raise _model_errors.bedrock_credential_error(model_name, e) from e
    except Urllib3HTTPError as e:
        # botocore reads an event stream straight from the urllib3 response, so a connection that breaks off or
        # times out mid-stream raises the raw urllib3 error rather than a botocore one.
        timeout = isinstance(e, Urllib3TimeoutError)
        raise _model_errors.connection_error(model_name, transport_error_message(e), e, timeout=timeout) from e
    except EventStreamParserError as e:
        # botocore's event stream parser raises its own `ParserError`, not a `BotoCoreError`, for a streamed 200 whose
        # body isn't an event stream, e.g. keep-alive whitespace before an upstream failure.
        raise ModelAPIError(model_name=model_name, message=f'Failed to decode response as an event stream: {e}') from e


def _model_error_category(e: ClientError, message: str | None) -> _model_errors.HTTPErrorCategory:
    """A 424 `ModelErrorException` is the model failing; the model's own status, when present, says more than the 424."""
    original_status_code = e.response.get('originalStatusCode')
    category = (
        _model_errors.http_status_category(original_status_code, message)
        if isinstance(original_status_code, int)
        else None
    )
    return category or ModelServerError


def _map_client_error(
    e: ClientError,
    model_name: str,
    model_id_namespace: str,
    *,
    strict_schema_limits: bool,
    tool_defs: Mapping[str, ToolDefinition] | None = None,
    url_derived_toolset_ids: AbstractSet[str] | None = None,
) -> ModelAPIError:
    metadata = e.response.get('ResponseMetadata', {})
    status_code = metadata.get('HTTPStatusCode')
    error = e.response.get('Error', {})
    code, message = error.get('Code'), error.get('Message')
    provider_error_code = code if isinstance(code, str) else None
    category = _model_errors.bedrock_code_category(provider_error_code, message)
    if provider_error_code == 'ModelErrorException':
        category = _model_error_category(e, message)
    # An exception event inside a `ConverseStream` response carries no status code; it gets the status the same
    # exception has before the stream opens.
    in_stream = not isinstance(status_code, int)
    if in_stream:
        status_code = _model_errors.BEDROCK_STREAM_EXCEPTION_STATUS_CODES.get((provider_error_code or '').lower())
    if isinstance(status_code, int):
        suggested_model_id = None
        if message == 'The provided model identifier is invalid.':
            # Bedrock sends an unknown model ID as a 400 `ValidationException`, identifiable only by its message.
            category = ModelNotFoundError
            suggested_model_id = _suggest_known_model_id_from_provider_error(model_id_namespace, model_name)
        hint = _DATA_RETENTION_HINT if isinstance(message, str) and 'data retention mode' in message.lower() else None
        if strict_schema_limits and status_code == 400 and is_schema_too_complex_error(message):
            category, hint = ModelSchemaTooComplexError, SCHEMA_TOO_COMPLEX_HINT
        elif hint is None:
            hint = _model_errors.invalid_tool_name_hint(status_code, message, tool_defs, url_derived_toolset_ids)
        return ModelHTTPError.for_category(
            category or _model_errors.http_status_category(status_code, message),
            status_code=status_code,
            model_name=model_name,
            body=e.response,
            headers=metadata.get('HTTPHeaders'),
            suggested_model_id=suggested_model_id,
            hint=hint,
            provider_error_code=provider_error_code,
            in_stream=in_stream,
        )
    # An exception event with no known status.
    return (category or ModelAPIError)(
        model_name=model_name,
        message=str(e),
        body=e.response,
        provider_error_code=provider_error_code,
        in_stream=in_stream,
    )


class _BotocoreRequestParams(TypedDict):
    headers: dict[str, str]


@dataclass
class _BedrockCallState:
    client_id: int
    headers: dict[str, str]
    abandoned: threading.Event
    claimed: bool = False


class _RequestAbandoned(Exception):
    """Ends botocore's retry loop in a thread whose request was given up on."""


_CALL_HANDLERS_REGISTRATION_LOCK = Lock()
_EXTRA_HEADERS_CONTEXT_KEY = 'pydantic_ai_extra_headers'
_BEDROCK_CALL_OPERATIONS = ('Converse', 'ConverseStream', 'CountTokens', 'InvokeModel')
_bedrock_call_var: ContextVar[_BedrockCallState | None] = ContextVar('_bedrock_call_var', default=None)
_BedrockCallResult = TypeVar('_BedrockCallResult', bound=Mapping[str, object])


def _claim_extra_headers(client_id: int, context: dict[str, Any], **_: Any) -> None:
    if (active := _bedrock_call_var.get()) and active.client_id == client_id and not active.claimed:
        active.claimed = True
        context[_EXTRA_HEADERS_CONTEXT_KEY] = active.headers


def _inject_extra_headers(params: _BotocoreRequestParams, context: dict[str, Any], **_: Any) -> None:
    extra_headers: dict[str, str] = context.pop(_EXTRA_HEADERS_CONTEXT_KEY, {})
    headers = params['headers']
    for key, value in extra_headers.items():
        for existing_key in tuple(headers):
            if existing_key.lower() == key.lower():
                del headers[existing_key]
        headers[key] = value


def _stop_abandoned_request(client_id: int, **_: object) -> None:
    # botocore creates each attempt's request right before sending it, retries included, so raising here sends no
    # attempt once the request was given up on. A `needs-retry` handler would check too early: botocore decides on a
    # retry, then sleeps before sending it, and the request can be given up on during that sleep.
    if (active := _bedrock_call_var.get()) and active.client_id == client_id and active.abandoned.is_set():
        raise _RequestAbandoned


def _register_call_handlers(client: BedrockRuntimeClient) -> None:
    """Register request-scoped handlers once per client."""
    # botocore's first registration mutates an unsynchronized handler trie and lookup cache; serialize it so a
    # concurrent pydantic-ai request can't emit against a half-updated cache.
    with _CALL_HANDLERS_REGISTRATION_LOCK:
        for operation in _BEDROCK_CALL_OPERATIONS:
            client.meta.events.register_first(
                f'request-created.bedrock-runtime.{operation}',
                functools.partial(_stop_abandoned_request, id(client)),
                unique_id=f'pydantic-ai-stop-abandoned-request-{operation}',
            )
            client.meta.events.register_first(
                f'provide-client-params.bedrock-runtime.{operation}',
                functools.partial(_claim_extra_headers, id(client)),
                unique_id=f'pydantic-ai-extra-headers-claim-{operation}',
            )
            client.meta.events.register_first(
                f'before-call.bedrock-runtime.{operation}',
                _inject_extra_headers,
                unique_id=f'pydantic-ai-extra-headers-inject-{operation}',
            )


# Models that bind thinking blocks to the prefix that produced them reject a replay once it changes, e.g. when the
# framing announcement joins the system prompt on a retry. This is the same recovery `AnthropicModel` has, via the
# `additionalModelRequestFields` Converse forwards to the model; see `anthropic/_thinking_binding.py`.
# What a response reports in `provider_details['input_transformations']` once its request had to drop a thinking
# block, or asked for the drop up front while replaying one (Converse doesn't say which blocks it dropped), in the
# shape `AnthropicModel` reports. This is only the report: `sanitize_messages` keeps it on client history, so it is
# never read back. Later requests read the mark below, which sanitization strips.
_THINKING_DROPPED: dict[str, str] = {'type': 'thinking_dropped', 'reason': 'prefix_binding_mismatch'}
_BEDROCK_DROPPED_STALE_THINKING_BLOCKS_METADATA_KEY = 'bedrock_dropped_stale_thinking_blocks'


def _is_stale_thinking_block_error(profile: ModelProfile, error: ModelHTTPError) -> bool:
    """Whether Bedrock rejected a replayed thinking block, from a model that binds them, as bound to another prefix."""
    body = error.body
    return (
        error.status_code == 400
        and profile.get('anthropic_binds_thinking_blocks', False)
        and _utils.is_str_dict(body)
        and _utils.is_str_dict(details := body.get('Error'))
        and isinstance(message := details.get('Message'), str)
        and STALE_THINKING_BLOCK_MARKER in message
    )


def _with_drop_block(params: ConverseRequestTypeDef) -> ConverseRequestTypeDef | None:
    """The request asking Bedrock to drop a replayed thinking block that no longer matches its prefix.

    `None` when the caller set a `block_binding` of their own, since an explicit `'error'` is a caller asking to fail,
    or a thinking type other than `adaptive`, since Anthropic accepts `block_binding` only alongside adaptive thinking.
    """
    fields: dict[str, Any] = dict(params.get('additionalModelRequestFields') or {})
    thinking: dict[str, Any] = dict(fields.get('thinking') or {})
    if not can_add_drop_block(thinking):
        return None
    fields['anthropic_beta'] = list(dict.fromkeys([*(fields.get('anthropic_beta') or []), THINKING_BINDING_BETA]))
    fields['thinking'] = drop_stale_thinking_blocks(thinking)
    return {**params, 'additionalModelRequestFields': fields}


def _replays_thinking_block(messages: Sequence[MessageUnionTypeDef]) -> bool:
    """Whether the request replays a thinking block, which is what `drop_block` may drop."""
    return any('reasoningContent' in block for message in messages for block in message['content'])


def _warn_stale_thinking_block_recovery(model_name: str) -> None:
    warnings.warn(
        f'{model_name!r} rejected a replayed thinking block: Claude binds each thinking block to the conversation '
        'prefix that produced it, and that prefix changed between requests. Pydantic AI retried with '
        "`prefix_mismatch_behavior='drop_block'`, so the run continued without that turn's reasoning, and later "
        'requests ask for the drop up front. The cause is something earlier in the request that is not byte-stable '
        'between turns, such as instructions carrying a per-request value, or a tool added, removed or reordered '
        'mid-conversation. That same instability invalidates the prompt cache. Making the prefix stable is the real '
        'fix; to skip the rejected request instead, ask for the drop yourself: '
        "`bedrock_additional_model_requests_fields={'anthropic_beta': ['thinking-binding-controls-2026-08-01'], "
        "'thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}}`. To keep the retry and silence this warning: "
        "`warnings.simplefilter('ignore', AnthropicStaleThinkingBlockWarning)`. See "
        'https://pydantic.dev/docs/ai/models/bedrock/#thinking-block-binding',
        AnthropicStaleThinkingBlockWarning,
        stacklevel=3,
    )


def _history_dropped_stale_thinking_blocks(messages: Sequence[ModelMessage]) -> bool:
    """Whether Bedrock already told us this conversation needs the drop on later requests.

    Reads the mark Pydantic AI set in the response's reserved metadata, never `provider_details`, which
    `sanitize_messages` keeps on client history that must not choose to drop blocks on a first request.
    """
    return any(
        isinstance(message, ModelResponse)
        and _utils.is_str_dict(namespace := (message.metadata or {}).get(_PYDANTIC_AI_METADATA_KEY))
        and namespace.get(_BEDROCK_DROPPED_STALE_THINKING_BLOCKS_METADATA_KEY) is True
        for message in messages
    )


def _mark_dropped_stale_thinking_blocks(response: ModelResponse | StreamedResponse) -> None:
    """Record in the response's reserved metadata that Bedrock dropped a stale thinking block from its request."""
    metadata = response.metadata or {}
    metadata.setdefault(_PYDANTIC_AI_METADATA_KEY, {})[_BEDROCK_DROPPED_STALE_THINKING_BLOCKS_METADATA_KEY] = True
    response.metadata = metadata


async def _call_bedrock(
    client: BedrockRuntimeClient,
    method: Callable[..., _BedrockCallResult],
    params: Mapping[str, Any],
    extra_headers: dict[str, str] | None,
) -> _BedrockCallResult:
    _register_call_handlers(client)
    headers = dict(extra_headers or {})

    # botocore blocks its thread until the provider answers or its `read_timeout` passes, so a request that's
    # cancelled, like one its `request_timeout` ran out on, gives up on the thread rather than wait for it. The thread
    # then sends no further attempt (`_stop_abandoned_request`), and what it gets, like a `ConverseStream` response's
    # open event stream or an `InvokeModel` response's unread body, is closed rather than left open: by the thread when
    # it sees the request was given up on, or by the request when the thread had already finished. Both may close it,
    # which is harmless; neither can miss it.
    abandoned = threading.Event()
    results: list[_BedrockCallResult] = []

    def close_abandoned_result(result: Mapping[str, object]) -> None:
        if (stream := result.get('stream')) is not None:
            cast('EventStream[Any]', stream).close()
        if isinstance(body := result.get('body'), StreamingBody):
            body.close()

    def call() -> _BedrockCallResult:
        context_token = _bedrock_call_var.set(_BedrockCallState(id(client), headers, abandoned))
        try:
            result = method(**params)
        finally:
            _bedrock_call_var.reset(context_token)
        results.append(result)
        if abandoned.is_set():
            close_abandoned_result(result)
        return result

    try:
        return await anyio.to_thread.run_sync(call, abandon_on_cancel=True)
    except anyio.get_cancelled_exc_class():
        abandoned.set()
        # Only when the thread finished just as the request was cancelled, which a test can't arrange reliably.
        for result in results:  # pragma: lax no cover
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(close_abandoned_result, result)
        raise


_SUPPORTED_IMAGE_FORMATS = ('jpeg', 'png', 'gif', 'webp')
_SUPPORTED_VIDEO_FORMATS = ('mkv', 'mov', 'mp4', 'webm', 'flv', 'mpeg', 'mpg', 'wmv', 'three_gp')
_SUPPORTED_DOCUMENT_FORMATS = ('pdf', 'txt', 'csv', 'doc', 'docx', 'xls', 'xlsx', 'html', 'md')
_ADAPTIVE_THINKING_SETTING = "bedrock_additional_model_requests_fields={'thinking': {'type': 'adaptive'}}"

_GPT_OSS_REASONING_EFFORT_MAP: dict[ThinkingLevel, str] = {
    **OPENAI_REASONING_EFFORT_MAP,
    # gpt-oss on Converse accepts only `low`, `medium`, and `high`: it rejects `minimal` and `xhigh` as invalid
    # values and `none` as unsupported, so `thinking=False` reasons as little as it can.
    False: 'low',
    'minimal': 'low',
    'xhigh': 'high',
    'max': 'high',
}
"""Maps unified thinking values to the `reasoning_effort` that gpt-oss accepts on Converse."""

_QWEN_REASONING_CONFIG_MAP: dict[ThinkingLevel, str] = {
    False: 'none',
    True: 'high',
    'minimal': 'low',
    'low': 'low',
    'medium': 'high',
    'high': 'high',
    'xhigh': 'high',
    'max': 'high',
}
"""Maps unified thinking values to Qwen's `reasoning_config` on Converse.

Converse accepts `none`, `low`, `medium`, and `high`, but only `high` produced reasoning in live checks, so `medium`
folds up to it rather than sending a level that doesn't reason.
"""

_HIGH_ONLY_REASONING_EFFORT_MAP: dict[ThinkingLevel, str] = {
    False: 'none',
    True: 'high',
    'minimal': 'high',
    'low': 'high',
    'medium': 'high',
    'high': 'high',
    'xhigh': 'high',
    'max': 'high',
}
"""Maps unified thinking values to `reasoning_effort` for models where only `high` reasons on Converse.

Used for Z.AI GLM-4.7/GLM-4.7-flash/GLM-5 and DeepSeek V3.2: Converse accepts `none`, `low`, `medium`, and `high`,
but in live checks only `high` produced reasoning, so every enabled level folds up to it.
"""

_GLM_EFFORT_REASONING_EFFORT_MAP: dict[ThinkingLevel, str] = {
    # GLM-5.3 always reasons on Converse and accepts `low`/`medium`/`high`/`xhigh`/`max`, rejecting `none` and
    # `minimal`, so `thinking=False` and `minimal` reason as little as it can. `True` sends `max`, the level the
    # model uses when the field is left out (per the AWS model card).
    False: 'low',
    True: 'max',
    'minimal': 'low',
    'low': 'low',
    'medium': 'medium',
    'high': 'high',
    'xhigh': 'xhigh',
    'max': 'max',
}
"""Maps unified thinking values to `reasoning_effort` for Z.AI GLM models with effort levels on Converse (GLM-5.3)."""

_REASONING_EFFORT_MAPS: dict[str, dict[ThinkingLevel, str]] = {
    'openai': _GPT_OSS_REASONING_EFFORT_MAP,
    'deepseek': _HIGH_ONLY_REASONING_EFFORT_MAP,
    'zai': _HIGH_ONLY_REASONING_EFFORT_MAP,
    'zai_effort': _GLM_EFFORT_REASONING_EFFORT_MAP,
}
"""The `reasoning_effort` table for each thinking variant that takes that field on Converse."""

_GROK_REASONING_EFFORT_MAP: dict[ThinkingLevel, str] = {
    # Grok always reasons on Converse and accepts `low`/`medium`/`high`/`xhigh`, so `thinking=False` and `minimal`
    # reason as little as it can and `max` folds to `xhigh`. `True` picks `medium` like the other always-on
    # effort-based variants.
    False: 'low',
    True: 'medium',
    'minimal': 'low',
    'low': 'low',
    'medium': 'medium',
    'high': 'high',
    'xhigh': 'xhigh',
    'max': 'xhigh',
}
"""Maps unified thinking values to Grok's `reasoning.effort` on Converse."""

_BEDROCK_USAGE_FIELDS = frozenset(
    {'inputTokens', 'outputTokens', 'totalTokens', 'cacheReadInputTokens', 'cacheWriteInputTokens'}
)


def _make_image_block(format: str, source: DocumentSourceTypeDef) -> ContentBlockUnionTypeDef:
    if format not in _SUPPORTED_IMAGE_FORMATS:
        raise UserError(f'Unsupported image format: {format}')
    return {'image': {'format': format, 'source': source}}


def _make_video_block(format: str, source: DocumentSourceTypeDef) -> ContentBlockUnionTypeDef:
    if format not in _SUPPORTED_VIDEO_FORMATS:
        raise UserError(f'Unsupported video format: {format}')
    return {'video': {'format': format, 'source': source}}


def _make_document_block(
    name: str, format: str, source: DocumentSourceTypeDef, *, include_citations: bool
) -> ContentBlockUnionTypeDef:
    if format not in _SUPPORTED_DOCUMENT_FORMATS:
        raise UserError(f'Unsupported document format: {format}')
    document: DocumentBlockTypeDef = {'name': name, 'format': format, 'source': source}
    # Bedrock rejects citations on a document read from S3.
    if include_citations and format in {'txt', 'pdf'} and 's3Location' not in source:
        document['citations'] = {'enabled': True}
    return {'document': document}


def _make_document_source(data: bytes, media_type: str, *, include_citations: bool) -> DocumentSourceTypeDef:
    if include_citations and media_type == 'text/plain':
        try:
            return {'text': data.decode()}
        except UnicodeDecodeError as e:
            raise UserError('Bedrock citations require UTF-8 text documents') from e
    return {'bytes': data}


# Content-block kinds that may appear in a user message alongside a `toolResult` block. Used as the
# permissive default for `bedrock_tool_result_colocatable_content` (no model restriction).
_ALL_TOOL_RESULT_COLOCATABLE_CONTENT: frozenset[Literal['text', 'image', 'document', 'video']] = frozenset(
    {'text', 'image', 'document', 'video'}
)


__all__ = (
    'AnthropicStaleThinkingBlockWarning',
    'BedrockConverseModel',
    'BedrockModelName',
    'BedrockModelSettings',
    'BedrockStreamedResponse',
    'LatestBedrockModelNames',
)

LatestBedrockModelNames = Literal[
    # Anthropic
    'global.anthropic.claude-fable-5-2',
    'global.anthropic.claude-opus-5-6',
    'global.anthropic.claude-opus-5-5',
    'global.anthropic.claude-sonnet-5-6',
    'global.anthropic.claude-sonnet-5-5',
    'global.anthropic.claude-haiku-5-5',
    'global.anthropic.claude-opus-4-8',
    'global.anthropic.claude-sonnet-4-6',
    'global.anthropic.claude-haiku-4-5-20251001-v1:0',
    # OpenAI
    'global.openai.gpt-6.3-astra',
    'global.openai.gpt-6.2-sol',
    'global.openai.gpt-6.2-astra',
    'global.openai.gpt-6.1-sol',
    'global.openai.gpt-6.1-terra',
    'global.openai.gpt-6-luna',
    'global.openai.gpt-6-astra',
    'global.openai.gpt-5.6-sol',
    'global.openai.gpt-5.6-terra',
    'global.openai.gpt-5.6-luna',
    'openai.gpt-oss-120b-1:0',
    'openai.gpt-oss-20b-1:0',
    # xAI
    'global.xai.grok-4.7',
    # Moonshot AI
    'global.moonshotai.kimi-k3.1',
    'global.moonshotai.kimi-k3',
    'moonshotai.kimi-k2.5',
    # Z.AI
    'global.zai.glm-5.3',
    'zai.glm-4.7',
    # Amazon
    'global.amazon.ergo-1.0',
    'global.amazon.nova-2-lite-v1:0',
    'us.amazon.nova-premier-v1:0',
    'us.amazon.nova-pro-v1:0',
    'us.amazon.nova-lite-v1:0',
    'us.amazon.nova-micro-v1:0',
    # Meta
    'us.meta.llama4-maverick-17b-instruct-v1:0',
    'us.meta.llama4-scout-17b-instruct-v1:0',
    'us.meta.llama3-3-70b-instruct-v1:0',
    # Mistral
    'mistral.mistral-large-3-675b-instruct',
    'mistral.devstral-2-123b',
    'mistral.magistral-small-2509',
    'mistral.ministral-3-14b-instruct',
    'us.mistral.pixtral-large-2502-v1:0',
    # DeepSeek
    'deepseek.v3.2',
    'us.deepseek.r1-v1:0',
    # Qwen
    'qwen.qwen3-coder-next',
    'qwen.qwen3-next-80b-a3b',
    'qwen.qwen3-vl-235b-a22b',
    # MiniMax
    'minimax.minimax-m2.5',
    # NVIDIA
    'nvidia.nemotron-super-3-120b',
    'nvidia.nemotron-nano-3-30b',
    # Google
    'google.gemma-3-27b-it',
    # Writer
    'us.writer.palmyra-x5-v1:0',
]
"""Latest Bedrock models."""

BedrockModelName = str | LatestBedrockModelNames
"""Possible Bedrock model names.

Since Bedrock supports a variety of date-stamped models, we explicitly list the latest models but allow any name in the type hints.
See [the Bedrock docs](https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html) for a full list.
"""

P = ParamSpec('P')
T = typing.TypeVar('T')

_FINISH_REASON_MAP: dict[StopReasonType, FinishReason] = {
    'content_filtered': 'content_filter',
    'end_turn': 'stop',
    'guardrail_intervened': 'content_filter',
    'max_tokens': 'length',
    'model_context_window_exceeded': 'length',
    'stop_sequence': 'stop',
    'malformed_model_output': 'error',
    'malformed_tool_use': 'error',
    'tool_use': 'tool_call',
}


def _map_citation_source(
    citation: CitationOutputTypeDef | CitationsDeltaTypeDef,
) -> WebCitationSource | DocumentCitationSource | None:
    title = citation.get('title')
    excerpts = [text for content in citation.get('sourceContent', []) if (text := content.get('text'))]
    if url := citation.get('location', {}).get('web', {}).get('url'):
        return WebCitationSource(url=url, title=title, excerpts=excerpts)
    if not (title or excerpts):
        return None
    # The location in the document stays in the raw citation data.
    return DocumentCitationSource(title=title, excerpts=excerpts)


def _map_citations(
    citations: Sequence[CitationOutputTypeDef | CitationsDeltaTypeDef], text: str
) -> list[Citation] | None:
    sources = [source for citation in citations if (source := _map_citation_source(citation))]
    if not sources:
        return None
    # Bedrock cites whole blocks of text, so the citation covers the whole part.
    return [Citation(sources=sources, anchor=ContentCitationAnchor(start=0, end=len(text)) if text else None)]


def _citations_provider_details(citations: Sequence[CitationOutputTypeDef | CitationsDeltaTypeDef]) -> dict[str, Any]:
    return {'citations': [dict(citation) for citation in citations]}


def _exposed_additional_model_response_fields(fields: object) -> object | None:
    """The `additionalModelResponseFields` to expose in `provider_details`, or `None` when there is nothing to expose.

    The gateway reports a stream's cost inside this dict (see `gateway_reported_cost`); those blocks are the
    gateway's, not the model's, so they stay out, and a response carrying only them exposes nothing.
    """
    if _utils.is_str_dict(fields):
        exposed = {k: v for k, v in fields.items() if k not in ('logfire_ai_gateway', 'pydantic_ai_gateway')}
        return exposed or None
    return fields


def _parse_s3_source(url: str) -> DocumentSourceTypeDef:
    """Parse an S3 URL into a Bedrock DocumentSourceTypeDef."""
    parsed = urlparse(url)
    s3_location: S3LocationTypeDef = {'uri': f'{parsed.scheme}://{parsed.netloc}{parsed.path}'}
    if bucket_owner := parse_qs(parsed.query).get('bucketOwner', [None])[0]:
        s3_location['bucketOwner'] = bucket_owner
    return {'s3Location': s3_location}


def _insert_cache_point_before_trailing_documents(
    content: list[Any],
    cache_point: ContentBlockUnionTypeDef,
    *,
    raise_if_cannot_insert: bool = False,
    replace_existing: bool = False,
) -> bool:
    """Insert a cache point before trailing document/video content.

    AWS rejects cache points that directly follow documents and videos (but not images).
    This function finds the start of the trailing contiguous group of documents/videos
    and inserts a cache point before it.

    Args:
        content: The content list to modify in place.
        cache_point: The cache point block to insert.
        raise_if_cannot_insert: If True, raises UserError when cache point cannot be inserted
            (e.g., when the message contains only documents/videos). If False, silently skips.
        replace_existing: If True, an existing cache point at the insertion position is
            replaced (the latest marker wins). If False, it is kept and the new one skipped.

    Returns:
        True if a cache point was inserted, False otherwise.

    Raises:
        UserError: If raise_if_cannot_insert is True and the cache point cannot be placed.
    """
    multimodal_keys = ['document', 'video']
    # Find where the trailing contiguous group of documents/videos starts
    trailing_start: int | None = None
    for i in range(len(content) - 1, -1, -1):
        if not any(key in content[i] for key in multimodal_keys):
            break
        trailing_start = i

    if trailing_start is None:
        # No trailing document/video content, append cache point at the end
        content.append(cache_point)
        return True
    if trailing_start == 0:
        # Can't insert at the start
        if raise_if_cannot_insert:
            raise UserError(
                'CachePoint cannot be placed when the user message contains only a document or video, '
                'due to Bedrock API restrictions. '
                'Add text content before or after your document or video to enable caching.'
            )
        return False
    prev_block = content[trailing_start - 1]
    if isinstance(prev_block, dict) and 'cachePoint' in prev_block:
        if replace_existing:
            content[trailing_start - 1] = cache_point
            return True
        return False
    content.insert(trailing_start, cache_point)
    return True


def _has_cited_document(value: object) -> bool:
    """Whether Bedrock messages hold a document block with citations turned on, including in tool results."""
    if isinstance(value, list):
        return any(_has_cited_document(item) for item in cast(list[object], value))
    if _utils.is_str_dict(value):
        document = value.get('document')
        if _utils.is_str_dict(document) and 'citations' in document:
            return True
        return any(_has_cited_document(item) for item in value.values())
    return False


def _stays_in_place(block: Any) -> bool:
    """Whether Bedrock keeps this document where it is, and accepts a `cachePoint` after it, on Anthropic models."""
    document = block.get('document', {})
    return document.get('format') == 'pdf' or 'citations' in document


def _add_automatic_cache_point(
    content: list[Any],
    cache_point: ContentBlockUnionTypeDef,
    variant: Literal['anthropic'] | None,
) -> None:
    """Add a `bedrock_cache_messages` cache point at the end of `content`, or as close to it as Bedrock accepts.

    A later request doesn't send this cache point again, so it can only read the cache when the prompt renders the
    same without it. See `bedrock_document_cache_point_variant`.
    """
    if variant == 'anthropic':
        if _stays_in_place(content[-1]):
            content.append(cache_point)
            return
        start = len(content)
        while start > 0 and 'document' in content[start - 1] and not _stays_in_place(content[start - 1]):
            start -= 1
        if (
            0 < start < len(content)
            and not _stays_in_place(content[start - 1])
            and not any('cachePoint' in block for block in content)
        ):
            # Bedrock moves these documents to the front of the message either way, so moving them ahead of the
            # block before them leaves the prompt as it was, and the cache point can go last.
            content[start - 1 :] = [*content[start:], content[start - 1], cache_point]
            return
    _insert_cache_point_before_trailing_documents(content, cache_point)


class BedrockModelSettings(ModelSettings, total=False):
    """Settings for Bedrock models.

    See [the Bedrock Converse API docs](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html#API_runtime_Converse_RequestSyntax) for a full list.
    See [the boto3 implementation](https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/bedrock-runtime/client/converse.html) of the Bedrock Converse API.

    `extra_headers` are injected before the request is signed, so under SigV4 authentication they are covered by the
    signature (except the few headers botocore never signs, e.g. `X-Amzn-Trace-Id`). Headers the AWS SDK computes
    itself (e.g. `Authorization`, `User-Agent`, `X-Amz-Date`) are overwritten by botocore afterwards.
    """

    # ALL FIELDS MUST BE `bedrock_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    bedrock_guardrail_config: GuardrailConfigurationTypeDef
    """Content moderation and safety settings for Bedrock API requests.

    See more about it on <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_GuardrailConfiguration.html>.
    """

    bedrock_performance_configuration: PerformanceConfigurationTypeDef
    """Performance optimization settings for model inference.

    See more about it on <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_PerformanceConfiguration.html>.
    """

    bedrock_request_metadata: dict[str, str]
    """Additional metadata to attach to Bedrock API requests.

    See more about it on <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html#API_runtime_Converse_RequestSyntax>.
    """

    bedrock_additional_model_response_fields_paths: list[str]
    """JSON paths to extract additional fields from model responses.

    Bedrock returns the extracted values in `additionalModelResponseFields`, which is stored as received under
    `additional_model_response_fields` in [`ModelResponse.provider_details`][pydantic_ai.messages.ModelResponse.provider_details]
    on both the `Converse` and `ConverseStream` paths — for example, requesting `/stop_sequence` with
    [`stop_sequences`][pydantic_ai.settings.ModelSettings.stop_sequences] makes the stop sequence that fired available as
    `provider_details['additional_model_response_fields']['stop_sequence']`. The Pydantic AI Gateway's own cost blocks in
    that dict are not included.

    See more about it on <https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters.html>.
    """

    bedrock_prompt_variables: Mapping[str, PromptVariableValuesTypeDef]
    """Variables for substitution into prompt templates.

    See more about it on <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_PromptVariableValues.html>.
    """

    bedrock_additional_model_requests_fields: Mapping[str, Any]
    """Additional model-specific parameters to include in requests.

    See more about it on <https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters.html>.
    """

    bedrock_thinking_display: AnthropicThinkingDisplay
    """Whether to receive a summary of a Claude model's thinking or only thinking signatures.

    Takes precedence over the unified [`thinking_summary`][pydantic_ai.settings.ModelSettings.thinking_summary]
    setting, which covers the same choice portably and is what most code should set. Honored only for Claude
    models (the Anthropic thinking variant), and applied to the thinking block built from the unified
    `thinking` setting (or, on models that think without one, to an explicit adaptive block); ignored when a
    raw `thinking` dict is supplied via `bedrock_additional_model_requests_fields` (the raw dict wins).

    The model still thinks (and is billed for) the same number of tokens either way.

    See [the Anthropic docs](https://platform.claude.com/docs/en/build-with-claude/extended-thinking#summarized-thinking) for more information.
    """

    bedrock_cache_tool_definitions: bool | Literal['5m', '1h']
    """Whether to add a cache point after the last tool definition.

    When enabled, the last tool in the `tools` array will include a `cachePoint`, allowing Bedrock to cache tool
    definitions and reduce costs for compatible models.

    Set to `True` or `'5m'` for a 5-minute TTL (the default), or `'1h'` for a 1-hour TTL.
    See https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html for more information.
    """

    bedrock_cache_instructions: bool | Literal['5m', '1h']
    """Whether to add a cache point after the system prompt blocks.

    When enabled, an extra `cachePoint` is appended to the system prompt so Bedrock can cache system instructions.

    Set to `True` for the provider's default TTL (5 minutes for Claude and Nova, 30 minutes for Ergo), `'5m'` for a
    5-minute TTL, or `'1h'` for a 1-hour TTL. On Ergo, `'5m'` and `'1h'` send no `ttl`: Bedrock rejects an explicit
    `ttl` there, so the provider's 30-minute default applies.
    See https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html for more information.
    """

    bedrock_cache_messages: bool | Literal['5m', '1h']
    """Convenience setting to enable caching for the last user message.

    When enabled, this automatically adds a cache point to the last content block
    in the final user message, which is useful for caching conversation history
    or context in multi-turn conversations.

    Set to `True` or `'5m'` for a 5-minute TTL (the default), or `'1h'` for a 1-hour TTL.

    Note: Uses 1 of Bedrock's 4 available cache points per request. Any additional CachePoint
    markers in messages will be automatically limited to respect the 4-cache-point maximum.
    See https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html for more information.
    """

    bedrock_service_tier: ServiceTierTypeDef
    """Setting for optimizing performance and cost.

    Accepts `{'type': 'default' | 'flex' | 'priority' | 'reserved'}`. Takes precedence over the
    top-level [`service_tier`][pydantic_ai.settings.ModelSettings.service_tier], and is the only
    way to request `'reserved'` (which requires a pre-purchased capacity reservation).

    See more about it on <https://docs.aws.amazon.com/bedrock/latest/userguide/service-tiers-inference.html>.
    """

    bedrock_inference_profile: str
    """An [inference profile](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles.html) ARN to use as the `modelId` in API requests.

    When set, this value is used as the `modelId` in `converse` and `converse_stream` API calls instead of the
    base `model_name`. This allows you to pass the base model name (e.g. `'anthropic.claude-sonnet-4-5-20250929-v1:0'`)
    as `model_name` for detecting model capabilities and token counting, while routing requests through an inference profile
    for cost tracking or cross-region inference.
    """


_CACHE_SETTINGS_KEYS = (
    'bedrock_cache_instructions',
    'bedrock_cache_tool_definitions',
    'bedrock_cache_messages',
)


@dataclass(init=False)
class BedrockConverseModel(Model[BaseClient]):
    """A model that uses the Bedrock Converse API."""

    # The Converse API has no audio content block, and names each image's and video's format, which only the media
    # types core knows have.
    _unsupported_file_inputs = frozenset({'audio'})
    _supported_media_types = {
        'image': KNOWN_IMAGE_MEDIA_TYPES,
        'video': KNOWN_VIDEO_MEDIA_TYPES,
        # The documents `_make_document_block` sends: Converse's `DocumentBlock.format` has no `pptx`
        # (`DocumentFormatType` in `mypy_boto3_bedrock_runtime.literals`), and the file-format probe in
        # `tests/models/test_file_format_support.py` recorded the refusal. Derived from the adapter's own formats, so a
        # new `DocumentMediaType` member isn't claimed until Converse takes it.
        'document': frozenset(
            media_type
            for media_type in KNOWN_DOCUMENT_MEDIA_TYPES
            if _document_format(media_type) in _SUPPORTED_DOCUMENT_FORMATS
        ),
    }
    # A tool's files that a tool result can't carry here go on the user channel, framed.
    _relocates_tool_files = True
    # Only Nova's own code interpreter goes back as a server tool block, so another provider's native tool parts go as
    # function tool calls.
    _replays_foreign_native_tool_parts = False
    # Converse rejects `toolUse` and `toolResult` blocks without a `toolConfig`, so each request goes through
    # `Model._with_history_tool_stubs`, which on a request without tools declares a stub for each tool its history
    # calls, such as another provider's native tools. Claude also gets a native `tool_choice: {'type': 'none'}`
    # (`_build_additional_model_request_fields`).

    unsupported_settings = frozenset(
        {
            'extra_body',
            'frequency_penalty',
            'logit_bias',
            'max_retries',
            'parallel_tool_calls',
            'presence_penalty',
            'seed',
            'timeout',
        }
    )

    _model_name: BedrockModelName = field(repr=False)
    _provider: Provider[BaseClient] = field(repr=False)
    _client: BaseClient | None = field(default=None, repr=False)

    def __init__(
        self,
        model_name: BedrockModelName,
        *,
        provider: Literal['bedrock', 'gateway'] | Provider[BaseClient] = 'bedrock',
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ):
        """Initialize a Bedrock model.

        Args:
            model_name: The name of the model to use.
            model_name: The name of the Bedrock model to use. List of model names available
                [here](https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html).
            provider: The provider to use for authentication and API access. Can be either the string
                'bedrock' or an instance of `Provider[BaseClient]`. If not provided, a new provider will be
                created using the other parameters.
            profile: The model profile to use. Defaults to a profile picked by the provider based on the model name.
            settings: Model-specific settings that will be used as defaults for this model.
        """
        self._model_name = model_name
        self._client = None

        if isinstance(provider, str):
            provider = infer_provider('gateway/bedrock' if provider == 'gateway' else provider)
        self._provider = provider

        super().__init__(settings=settings, profile=profile)

        if self.profile.get('bedrock_supported_on_converse', True) is False:
            raise UserError(
                f'Model {model_name!r} is not served by the Bedrock Converse API. Use `BedrockMantleProvider` '
                "(the `bedrock-mantle:` prefix) to access it through Bedrock Mantle's OpenAI-compatible API."
            )

    @property
    def client(self) -> BedrockRuntimeClient:
        """The boto3 client used to make requests to the Bedrock Converse API.

        Defaults to the client from the [`Provider`][pydantic_ai.providers.Provider]. It can be reassigned, e.g. to
        rotate short-lived credentials in a long-running service, but prefer assigning to
        [`BedrockProvider.client`][pydantic_ai.providers.bedrock.BedrockProvider.client] so all models sharing the
        provider pick up the new client. Once you've assigned a client here, you're responsible for keeping it valid;
        the provider's client is no longer consulted.
        """
        return cast('BedrockRuntimeClient', self._client or self._provider.client)

    @client.setter
    def client(self, client: BedrockRuntimeClient) -> None:
        # Kept for backward compatibility (this used to be a plain attribute); `BedrockProvider.client` is the cleaner
        # place to swap the client, as it's shared by all models using the provider.
        self._client = client

    @property
    def base_url(self) -> str:
        return str(self.client.meta.endpoint_url)

    @property
    def model_name(self) -> str:
        """The model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The model provider."""
        return self._provider.name

    @functools.cached_property
    def profile(self) -> ModelProfile:
        """The model profile.

        `supports_json_schema_output` is narrowed when the installed `botocore` can't send `outputConfig`, so that a
        structured `output_type` that doesn't pick an output mode uses the mode it would for a model without Native
        Output, rather than failing before the request is sent.
        """
        _profile = super().profile
        if _profile.get('supports_json_schema_output', False) and not self._botocore_supports_output_config:
            _profile = merge_profile(_profile, ModelProfile(supports_json_schema_output=False))
        return _profile

    @property
    def canonical_system(self) -> str:
        """`'anthropic'` for Claude models, whose thinking signatures the Anthropic API verifies too, otherwise the provider's.

        A model is taken to be Claude when its profile's `bedrock_thinking_variant` is `'anthropic'`, which you can
        set in `profile=` for a model the name doesn't identify, such as an application inference profile ARN.
        """
        if self.profile.get('bedrock_thinking_variant') == 'anthropic':
            return 'anthropic'
        return super().canonical_system

    def _classifies_schema_too_complex(self) -> bool:
        # Only a model that compiles strict schemas with Anthropic's limits, i.e. Claude, gets its 400 for a schema
        # that's too complex classified as `ModelSchemaTooComplexError`.
        return self.profile.get('anthropic_enforces_strict_schema_limits', False)

    @property
    def _canonical_system_stamp(self) -> str | None:
        """Also stamp `'bedrock'` on responses from models with the `openai_responses` thinking variant.

        Their encrypted reasoning would otherwise be accepted by name by a Claude model on Bedrock, which can't
        verify it. Other responses are stamped only when their canonical system differs from `system`, so one from a
        model the name doesn't identify, which may be Claude, stays acceptable to Claude models by name.
        """
        if self.profile.get('bedrock_thinking_variant') == 'openai_responses':
            return self.canonical_system
        return super()._canonical_system_stamp

    def _has_provider_cache_settings(self, merged_settings: ModelSettings) -> bool:
        return any(key in merged_settings for key in _CACHE_SETTINGS_KEYS)

    def _effective_cache_settings(self, merged_settings: ModelSettings) -> tuple[CacheSetting | None, ...]:
        # Mirrors `prepare_request` precedence: when any explicit `bedrock_cache_*` setting is present, the
        # unified value contributes nothing, since it also adds nothing to the request. Each setting only takes
        # effect where the profile supports it.
        if self._has_provider_cache_settings(merged_settings):
            settings = cast(BedrockModelSettings, merged_settings)
            supports_prompt_caching = self.profile.get('bedrock_supports_prompt_caching', False)
            effective: tuple[CacheSetting | None, ...] = (
                self._effective_cache_instructions(settings),
                settings.get('bedrock_cache_messages') if supports_prompt_caching else None,
                settings.get('bedrock_cache_tool_definitions')
                if self.profile.get('bedrock_supports_tool_caching', False)
                else None,
            )
        else:
            effective = super()._effective_cache_settings(merged_settings)
        if self.profile.get('default_cache_retention') == timedelta(minutes=30):
            # Models whose provider default is 30 minutes (Ergo) send no `ttl` for a `True` setting, so report
            # the provider default rather than the generic 5 minutes `_max_cache_retention` assumes for `True`.
            effective = tuple('30m' if setting is True else setting for setting in effective)
        return effective

    def _effective_cache_instructions(self, settings: BedrockModelSettings) -> CacheSetting | None:
        instructions = settings.get('bedrock_cache_instructions') if self._supports_instruction_caching else None
        if self._omits_instruction_cache_ttl and instructions:
            # No `ttl` reaches the wire for these models, so report the provider default instead.
            return '30m'
        return instructions

    @property
    def _omits_instruction_cache_ttl(self) -> bool:
        # Ergo today: instruction-only caching under a 30-minute provider default. Bedrock rejects an explicit
        # `ttl` there (verified live 2026-12-21), so `True`, `'5m'` and `'1h'` all send a bare cache point.
        # Claude and Nova also accept message-turn checkpoints and keep their explicit TTLs.
        return (
            self.profile.get('default_cache_retention') == timedelta(minutes=30)
            and self._supports_instruction_caching
            and not self.profile.get('bedrock_supports_prompt_caching', False)
        )

    @property
    def _supports_instruction_caching(self) -> bool:
        # Instruction checkpoints are gated independently of `bedrock_supports_prompt_caching` (message-turn
        # checkpoints and user `CachePoint` markers); tool definitions are gated separately by
        # `bedrock_supports_tool_caching`. A model that caches system prompts but not whole message turns sets
        # `bedrock_supports_instruction_caching` without `bedrock_supports_prompt_caching`.
        return self.profile.get(
            'bedrock_supports_instruction_caching',
            self.profile.get('bedrock_supports_prompt_caching', False),
        )

    def _caching_not_enabled(self, model_settings: ModelSettings | None) -> bool:
        # Instruction-only profiles (Ergo) cache implicitly on Bedrock — AWS lists implicit prompt caching as
        # supported for Ergo (https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html) —
        # so unconfigured isn't uncached there.
        if self._supports_instruction_caching and not self.profile.get('bedrock_supports_prompt_caching', False):
            return False
        return super()._caching_not_enabled(model_settings)

    @classmethod
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        """The set of builtin tool types this model can handle."""
        return frozenset({CodeExecutionTool})

    def _request_thinks(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> bool:
        profile = cast(BedrockModelProfile, self.profile)
        return _effective_thinking_type(model_settings, model_request_parameters, profile) is not None

    def _settings_overriding_thinking(self, model_settings: Mapping[str, object]) -> tuple[str, ...]:
        # `_build_additional_model_request_fields` leaves alone the fields the user set: the variant's thinking
        # field, and on adaptive Claude models the `output_config` an effort-level `thinking` maps its effort to.
        fields = model_settings.get('bedrock_additional_model_requests_fields')
        if not isinstance(fields, Mapping):
            return ()
        profile = self.profile
        variant = profile.get('bedrock_thinking_variant', None)
        effort_replaced = (
            'output_config' in fields
            and isinstance(model_settings.get('thinking'), str)
            and profile.get('bedrock_supports_adaptive_thinking', False)
            and profile.get('bedrock_supports_effort', False)
        )
        if (
            (variant == 'anthropic' and ('thinking' in fields or effort_replaced))
            or (variant in _REASONING_EFFORT_MAPS and 'reasoning_effort' in fields)
            or (variant == 'openai_responses' and 'reasoning' in fields)
            or (variant == 'qwen' and 'reasoning_config' in fields)
            or (variant == 'xai' and 'reasoning' in fields)
        ):
            return ('bedrock_additional_model_requests_fields',)
        return ()

    def _settings_overriding_thinking_summary(self, model_settings: Mapping[str, object]) -> tuple[str, ...]:
        # `_add_thinking_fields` leaves alone the fields the user set, and `bedrock_thinking_display` wins over the
        # unified setting on Claude models.
        variant = self.profile.get('bedrock_thinking_variant', None)
        overriding: list[str] = []
        if variant == 'anthropic' and model_settings.get('bedrock_thinking_display'):
            overriding.append('bedrock_thinking_display')
        fields = model_settings.get('bedrock_additional_model_requests_fields')
        thinking_summary = model_settings.get('thinking_summary')
        # gpt-oss only takes `False` (as `include_reasoning`), and GPT-5.6 and GPT-6 only take `True` (as
        # `reasoning.summary`).
        if isinstance(fields, Mapping) and (
            (variant == 'anthropic' and 'thinking' in fields)
            or (variant == 'openai' and thinking_summary is False and 'include_reasoning' in fields)
            or (variant == 'openai_responses' and thinking_summary is True and 'reasoning' in fields)
        ):
            overriding.append('bedrock_additional_model_requests_fields')
        return tuple(overriding)

    def _default_structured_output_mode(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> StructuredOutputMode:
        profile = cast(BedrockModelProfile, self.profile)
        if model_request_parameters.output_tools and _thinking_rejects_tool_forcing(
            _effective_thinking_type(model_settings, model_request_parameters, profile), profile
        ):
            mode: StructuredOutputMode = 'native' if profile.get('supports_json_schema_output', False) else 'prompted'
        else:
            mode = super()._default_structured_output_mode(model_settings, model_request_parameters)
        return default_output_mode_within_limits(
            self, mode, model_settings, model_request_parameters, self._strict_schema_limit_exceeded
        )

    def _strict_schema_limit_exceeded(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> str | None:
        """The limit the request's strict schemas exceed, for a Claude model, where Converse enforces Anthropic's limits."""
        return model_exceeded_limit(
            self,
            model_settings,
            model_request_parameters,
            supports_strict_tools=lambda: (
                self.profile.get('bedrock_supports_strict_tool_definition', False)
                and self._botocore_supports_strict_tool_param
            ),
            sent_tools=self._sent_tool_defs,
        )

    def _sent_tool_defs(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> Iterable[ToolDefinition]:
        """The tools sent with prepared request parameters, leaving out those of `tool_choice='none'`.

        Converse only gets those once the history has tool blocks, which isn't known before the messages are mapped.
        """
        declarations = self._tool_choice_declarations(
            cast(BedrockModelSettings | None, model_settings), model_request_parameters
        )
        return declarations[0].values() if declarations is not None else ()

    def prepare_request(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> tuple[ModelSettings | None, ModelRequestParameters]:
        settings = merge_model_settings(self.settings, model_settings)
        # Resolve 'auto' here so the strict-forcing check below also applies when native mode is reached
        # via the default rather than an explicit `NativeOutput(...)`; `super().prepare_request()` would
        # otherwise only resolve it after `customize_request_parameters()` has already transformed the schema.
        model_request_parameters = model_request_parameters.with_default_output_mode(
            self._default_structured_output_mode(settings, model_request_parameters)
        )
        self._check_output_mode(settings, model_request_parameters)

        if (
            self.profile.get('supports_json_schema_output', False)
            and model_request_parameters.output_mode == 'native'
            and model_request_parameters.output_object is not None
        ):
            # Bedrock's structured-output API requires `strict: true` on the output object — see
            # https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html
            # so we force it regardless of the caller's setting. Mirrors Anthropic's behavior.
            model_request_parameters = replace(
                model_request_parameters, output_object=replace(model_request_parameters.output_object, strict=True)
            )
        # Pass unmerged model_settings; base class does its own merge
        prepared_settings, model_request_parameters = super().prepare_request(model_settings, model_request_parameters)
        if exceeded := self._strict_schema_limit_exceeded(prepared_settings, model_request_parameters):
            raise limit_exceeded_error(exceeded, self.model_name)
        prepared_settings = cap_max_tokens(prepared_settings, self.profile.get('anthropic_max_output_tokens'))
        if prepared_settings:
            prepared_settings = self._drop_rejected_sampling_settings(prepared_settings, model_request_parameters)
        if prepared_settings and 'stop_sequences' in self._unsupported_settings():
            # `super().prepare_request()` has already warned that it's ignored.
            without_stop_sequences: ModelSettings = {**prepared_settings}
            without_stop_sequences.pop('stop_sequences', None)
            prepared_settings = without_stop_sequences or None
        # Explicit `bedrock_cache_*` settings take precedence over the unified `cache` setting.
        if (cache := model_request_parameters.cache) and not self._has_provider_cache_settings(prepared_settings or {}):
            prepared_settings = self._translate_cache(cast(BedrockModelSettings, prepared_settings or {}), cache)
        return prepared_settings, model_request_parameters

    def _drop_rejected_sampling_settings(
        self, model_settings: ModelSettings, model_request_parameters: ModelRequestParameters
    ) -> ModelSettings | None:
        """Drop the sampling settings the model rejects alone or with the rest of the request, like `AnthropicModel`."""
        profile = cast(BedrockModelProfile, self.profile)
        if profile.get('anthropic_disallows_sampling_settings', False) or profile.get(
            'bedrock_disallows_sampling_settings', False
        ):
            filtered: ModelSettings = {**model_settings}
            self._drop_unsupported_sampling_settings(filtered)
            return filtered or None
        thinking = _effective_thinking_type(model_settings, model_request_parameters, profile) is not None
        return drop_conflicting_sampling_settings(model_settings, profile, thinking=thinking) or None

    def _check_output_mode(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> None:
        """Raise if the request's output mode can't be sent.

        That's Native Output with a `botocore` that predates it, and output tools with thinking that rejects the forced
        tool choice they rely on.
        """
        profile = cast(BedrockModelProfile, self.profile)
        if model_request_parameters.output_mode == 'native' and not self._botocore_supports_output_config:
            raise UserError(
                f'The installed `botocore` ({botocore.__version__}) is too old to send Native Output to Bedrock, as it '
                "predates Converse's `outputConfig`. Upgrade `boto3`/`botocore`; on AWS Lambda, the runtime's bundled "
                '`botocore` may be shadowing a newer one from your layer.'
            )
        if (
            model_request_parameters.output_mode == 'tool'
            and not model_request_parameters.allow_text_output
            and _thinking_rejects_output_tools(
                _effective_thinking_type(model_settings, model_request_parameters, profile), profile
            )
        ):
            # This would result in `toolChoice: any`, which isn't available here.
            suggested_output_type = (
                'NativeOutput' if self.profile.get('supports_json_schema_output', False) else 'PromptedOutput'
            )
            raise UserError(
                'Bedrock does not support thinking and output tools at the same time. '
                f'Use `output_type={suggested_output_type}(...)` instead.'
            )

    def _unsupported_settings(self) -> frozenset[str]:
        unsupported = self.unsupported_settings
        if not self.profile.get('bedrock_supports_stop_sequences', True):
            unsupported |= {'stop_sequences'}
        if not self.profile.get('bedrock_supports_citations', False):
            unsupported |= {'citations'}
        return unsupported

    def _drop_unsupported_sampling_settings(self, model_settings: ModelSettings) -> None:
        """Drop the sampling settings a flagged model rejects, warning like `AnthropicModel` does.

        `temperature` and `top_p` would reach `inferenceConfig` and unified `top_k` would reach
        `additionalModelRequestFields`; all three are rejected with a 400 by the models that set
        `anthropic_disallows_sampling_settings` or `bedrock_disallows_sampling_settings`. A user's own
        `bedrock_additional_model_requests_fields` is deliberately left alone: it is the raw
        escape hatch, so a value placed there is addressed to Bedrock directly.
        """
        dropped = [setting for setting in ANTHROPIC_SAMPLING_PARAMS if setting in model_settings]
        for setting in dropped:
            model_settings.pop(setting, None)

        if dropped:
            warnings.warn(
                f'Sampling parameters {dropped} are not supported by {self.model_name!r}. These settings will be ignored.',
                UserWarning,
                stacklevel=2,
            )

    def _translate_cache(
        self, model_settings: BedrockModelSettings, cache: Literal[True] | CacheRetention | CacheConfig
    ) -> BedrockModelSettings:
        """Map the unified `cache` setting onto Bedrock cache settings.

        Only called when no explicit `bedrock_cache_*` setting is present (those take precedence
        in `prepare_request`). The Converse API has no automatic caching mode, so the library
        places breakpoints at the end of the tool definitions, the static instructions and the
        conversation (unless only the stable prefix is cached, with `messages=False`); the per-boundary
        profile gates still apply when the settings are consumed.
        """
        retention, messages = split_cache_setting(cache)
        # `True` stays `True` so no explicit `ttl` reaches the wire, matching what
        # `bedrock_cache_instructions=True` sends; only a requested retention is forwarded.
        value: Literal[True, '5m', '1h'] = retention if retention in ('5m', '1h') else True
        translated = model_settings.copy()
        translated['bedrock_cache_instructions'] = value
        translated['bedrock_cache_tool_definitions'] = value
        if messages:
            translated['bedrock_cache_messages'] = value
        return translated

    @property
    def _botocore_supports_strict_tool_param(self) -> bool:
        """Whether the installed `botocore` knows the `strict` field on `toolSpec`.

        `botocore` validates request params against its own bundled service model, so a
        `botocore` older than the one that introduced strict tool calls rejects `strict`
        with a `ParamValidationError` regardless of what the Bedrock model itself supports.
        This notably happens on AWS Lambda, where the runtime's bundled `botocore` can
        shadow a newer one provided via a layer.
        """
        tool_spec_shape = self.client.meta.service_model.shape_for('ToolSpecification')
        return isinstance(tool_spec_shape, StructureShape) and 'strict' in tool_spec_shape.members

    @property
    def _botocore_supports_output_config(self) -> bool:
        """Whether the installed `botocore` knows Converse's `outputConfig`, which carries Native Output.

        Like `strict` on tools, `botocore` rejects it with a `ParamValidationError` when its bundled service model
        predates it.
        """
        request_shape = self.client.meta.service_model.shape_for('ConverseRequest')
        return not isinstance(request_shape, StructureShape) or 'outputConfig' in request_shape.members

    def _map_tool_definition(self, f: ToolDefinition) -> ToolTypeDef:
        tool_spec: ToolSpecificationTypeDef = {'name': f.name, 'inputSchema': {'json': f.parameters_json_schema}}

        if f.description:  # pragma: no branch
            tool_spec['description'] = f.description

        if f.strict and self.profile.get('bedrock_supports_strict_tool_definition', False):
            if self._botocore_supports_strict_tool_param:
                tool_spec['strict'] = f.strict
            else:
                warnings.warn(
                    'The installed `botocore` is too old to send `strict` tool definitions to Bedrock, '
                    'so the request is sent without `strict`. Upgrade `boto3`/`botocore` to enable strict '
                    "tool calls; on AWS Lambda, the runtime's bundled `botocore` may be shadowing a newer "
                    'one from your layer.',
                    UserWarning,
                )

        return {'toolSpec': tool_spec}

    @staticmethod
    def _native_output_format(
        model_request_parameters: ModelRequestParameters,
    ) -> OutputConfigTypeDef | None:
        """Build the `outputConfig` block for native structured output.

        See [Bedrock structured output](https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html).
        """
        if model_request_parameters.output_mode != 'native' or model_request_parameters.output_object is None:
            return None
        output_object = model_request_parameters.output_object

        json_schema_config: JsonSchemaDefinitionTypeDef = {
            'name': output_object.name or DEFAULT_OUTPUT_TOOL_NAME,
            'schema': to_json(output_object.json_schema).decode(),
        }
        if output_object.description:
            json_schema_config['description'] = output_object.description

        return {'textFormat': {'type': 'json_schema', 'structure': {'jsonSchema': json_schema_config}}}

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        check_allow_model_requests()
        model_settings, model_request_parameters = self.prepare_request(
            model_settings,
            model_request_parameters,
        )
        model_settings, model_request_parameters = self._with_history_tool_stubs(
            messages, model_settings, model_request_parameters
        )
        settings = cast(BedrockModelSettings, model_settings or {})
        if self._default_max_tokens(settings) is None:
            response, dropped = await self._messages_create(messages, False, settings, model_request_parameters)
            return await self._process_response(response, dropped_thinking=dropped)
        # The default `maxTokens` is the model's maximum output, which can take longer to generate than the client's read
        # timeout, and botocore retries a timed-out `Converse` request, generating the response again each time. So the
        # request is streamed behind the scenes, and the read timeout then limits the wait between chunks.
        async with self._open_stream(messages, settings, model_request_parameters) as streamed_response:
            async for _ in streamed_response:
                pass
        return streamed_response.get()

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> usage.RequestUsage:
        """Count the number of tokens, works with limited models.

        Check the actual supported models on <https://docs.aws.amazon.com/bedrock/latest/userguide/count-tokens.html>
        """
        check_allow_model_requests()
        model_settings, model_request_parameters = self.prepare_request(model_settings, model_request_parameters)
        model_settings, model_request_parameters = self._with_history_tool_stubs(
            messages, model_settings, model_request_parameters
        )
        settings = cast(BedrockModelSettings, model_settings or {})
        system_prompt, bedrock_messages = await self._map_messages(messages, model_request_parameters, settings)
        converse: ConverseTokensRequestTypeDef = {
            'messages': bedrock_messages,
            'system': system_prompt,
        }
        # No native-tool strip is needed here (unlike Anthropic's count_tokens, which drops the native tools its
        # count endpoints reject or aren't verified to accept):
        # count-tokens-capable models (Claude) don't support native tools, and native-tool-capable models
        # (Nova-2) don't support count_tokens, so a `systemTool` can never reach this request.
        tool_config = self._map_tool_config(model_request_parameters, settings, bedrock_messages)
        if tool_config:
            converse['toolConfig'] = tool_config
        tools: list[ToolTypeDef] = list(tool_config['tools']) if tool_config else []
        self._limit_cache_points(system_prompt, bedrock_messages, tools)
        _raise_earlier_cache_ttls(system_prompt, bedrock_messages, tools)
        if additional_model_requests_fields := self._build_additional_model_request_fields(
            settings, model_request_parameters, bedrock_messages
        ):
            converse['additionalModelRequestFields'] = additional_model_requests_fields
        params: CountTokensRequestTypeDef = {
            'modelId': remove_bedrock_geo_prefix(self.model_name),
            'input': {'converse': converse},
        }
        # One client object for both registration and the call, in case the property is reassigned mid-request.
        client = self.client
        with _map_api_errors(self.model_name, self._provider.model_id_namespace):
            response = await _call_bedrock(client, client.count_tokens, params, settings.get('extra_headers'))
        if 'inputTokens' not in response:
            raise ModelAPIError(model_name=self.model_name, message=_MISSING_RESPONSE_FIELD.format(field='inputTokens'))
        return usage.RequestUsage(input_tokens=response['inputTokens'])

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        check_allow_model_requests()
        model_settings, model_request_parameters = self.prepare_request(
            model_settings,
            model_request_parameters,
        )
        model_settings, model_request_parameters = self._with_history_tool_stubs(
            messages, model_settings, model_request_parameters
        )
        settings = cast(BedrockModelSettings, model_settings or {})
        async with self._open_stream(messages, settings, model_request_parameters) as streamed_response:
            yield streamed_response

    @asynccontextmanager
    async def _open_stream(
        self,
        messages: list[ModelMessage],
        settings: BedrockModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> AsyncGenerator[BedrockStreamedResponse]:
        """Send a `ConverseStream` request, and close its event stream on exit."""
        response, dropped = await self._messages_create(messages, True, settings, model_request_parameters)
        streamed_response = BedrockStreamedResponse(
            model_request_parameters=model_request_parameters,
            _model_name=self.model_name,
            _model_profile=cast(BedrockModelProfile, self.profile),
            _event_stream=response['stream'],
            _provider_name=self._provider.name,
            _model_id_namespace=self._provider.model_id_namespace,
            _provider_url=self.base_url,
            _provider_response_id=response.get('ResponseMetadata', {}).get('RequestId', None),
        )
        if dropped:
            streamed_response.provider_details = {'input_transformations': [_THINKING_DROPPED.copy()]}
            _mark_dropped_stale_thinking_blocks(streamed_response)
        streamed_response.canonical_system = self._canonical_system_stamp
        try:
            yield streamed_response
        finally:
            # Shielded, so a cancelled request still closes the stream rather than leave Bedrock generating.
            with anyio.CancelScope(shield=True):
                await streamed_response.close_stream()

    def _default_max_tokens(self, model_settings: BedrockModelSettings) -> int | None:
        """The `maxTokens` to send when the request doesn't set `max_tokens`.

        That's the model's maximum output for Claude models whose maximum is known, so responses are only cut off at the
        model's limit, like on `AnthropicModel`. Bedrock's own default for Claude Opus 5.5 is 4096, which thinking
        counts toward. Other models get Bedrock's default.
        """
        if model_settings.get('max_tokens'):
            return None
        return self.profile.get('anthropic_max_output_tokens')

    async def _process_response(
        self, response: ConverseResponseTypeDef, *, dropped_thinking: bool = False
    ) -> ModelResponse:
        items: list[ModelResponsePart] = []
        if message := response['output'].get('message'):  # pragma: no branch
            for item in message['content']:
                if reasoning_content := item.get('reasoningContent'):
                    items.extend(self._map_reasoning_block(reasoning_content))
                if text := item.get('text'):
                    items.append(TextPart(content=text))
                elif citations_content := item.get('citationsContent'):
                    items.extend(self._map_citations_block(citations_content))
                elif tool_use := item.get('toolUse'):
                    items.extend(self._map_tool_use_block(tool_use))
                elif tool_result := item.get('toolResult'):
                    items.extend(self._map_tool_result_block(tool_result))

        u = _map_usage(response['usage'], self._provider.name, self.base_url, self.model_name)
        response_id = response.get('ResponseMetadata', {}).get('RequestId', None)
        raw_finish_reason = response['stopReason']
        provider_details = self._provider_details(response, dropped_thinking=dropped_thinking)
        finish_reason = _FINISH_REASON_MAP.get(raw_finish_reason)

        model_response = ModelResponse(
            parts=items,
            usage=u,
            model_name=self.model_name,
            provider_response_id=response_id,
            provider_name=self._provider.name,
            provider_url=self.base_url,
            canonical_system=self._canonical_system_stamp,
            finish_reason=finish_reason,
            provider_details=provider_details,
        )
        # boto3 drops the Pydantic AI Gateway's cost from `usage`, but keeps its response header.
        fill_gateway_header_cost(model_response, response.get('ResponseMetadata', {}).get('HTTPHeaders'))
        if dropped_thinking:
            _mark_dropped_stale_thinking_blocks(model_response)
        return model_response

    def _provider_details(self, response: ConverseResponseTypeDef, *, dropped_thinking: bool) -> dict[str, Any]:
        provider_details: dict[str, Any] = {'finish_reason': response['stopReason']}
        if 'trace' in response:
            provider_details['trace'] = response['trace']
        if dropped_thinking:
            provider_details['input_transformations'] = [_THINKING_DROPPED.copy()]
        if (
            fields := _exposed_additional_model_response_fields(response.get('additionalModelResponseFields'))
        ) is not None:
            provider_details['additional_model_response_fields'] = fields
        return provider_details

    def _map_reasoning_block(self, reasoning_content: ReasoningContentBlockOutputTypeDef) -> Iterator[ThinkingPart]:
        if redacted_content := reasoning_content.get('redactedContent'):
            yield ThinkingPart(
                id='redacted_content',
                content='',
                signature=redacted_content.decode('utf-8'),
                provider_name=self.system,
            )
        elif reasoning_text := reasoning_content.get('reasoningText'):  # pragma: no branch
            signature = reasoning_text.get('signature')
            yield ThinkingPart(
                content=reasoning_text['text'],
                signature=signature,
                provider_name=self.system if signature else None,
            )

    def _map_citations_block(self, citations_content: CitationsContentBlockOutputTypeDef) -> Iterator[TextPart]:
        text = ''.join(content.get('text', '') for content in citations_content.get('content', []))
        block_citations = citations_content.get('citations', [])
        citations = _map_citations(block_citations, text)
        # Like a stream, a block without text makes no part: there's nothing to cite, and Bedrock would
        # reject the empty text when the history is sent back.
        if text:
            yield TextPart(
                content=text,
                provider_name=self.system if citations else None,
                provider_details=_citations_provider_details(block_citations) if citations else None,
                citations=citations,
            )

    def _map_tool_use_block(self, tool_use: ToolUseBlockOutputTypeDef) -> Iterator[ToolCallPart | NativeToolCallPart]:
        if tool_use.get('type') == 'server_tool_use':
            if tool_use['name'] == 'nova_code_interpreter':  # pragma: no branch
                call_part = NativeToolCallPart(
                    provider_name=self.system,
                    tool_name=CodeExecutionTool.kind,
                    args=tool_use['input'],
                    tool_call_id=tool_use['toolUseId'],
                )
                call_part.otel_metadata = {'code_arg_name': 'snippet', 'code_arg_language': 'python'}
                yield call_part
        else:
            yield ToolCallPart(
                tool_name=tool_use['name'],
                args=tool_use['input'],
                tool_call_id=tool_use['toolUseId'],
            )

    def _map_tool_result_block(self, tool_result: ToolResultBlockOutputTypeDef) -> Iterator[NativeToolReturnPart]:
        if tool_result.get('type') == 'nova_code_interpreter_result':  # pragma: no branch
            # Nova's code interpreter returns one `json` block holding its standard schema
            # (https://docs.aws.amazon.com/nova/latest/nova2-userguide/using-tools.html), code errors
            # included, so `content` is normalized to that object, as decided in
            # https://github.com/pydantic/pydantic-ai/pull/3892#discussion_r2688437212.
            # A sandbox timeout returns `status: 'error'` with empty `content`, parsed as `None`; sending
            # it back as `[{'json': None}]` is deliberate, as Bedrock rejects an empty `content` list.
            yield NativeToolReturnPart(
                provider_name=self.system,
                tool_name=CodeExecutionTool.kind,
                content=tool_result['content'][0].get('json') if tool_result['content'] else None,
                tool_call_id=tool_result.get('toolUseId'),
                provider_details={'status': tool_result['status']} if 'status' in tool_result else {},
            )

    def _build_additional_model_request_fields(
        self,
        model_settings: BedrockModelSettings,
        model_request_parameters: ModelRequestParameters,
        bedrock_messages: Sequence[MessageUnionTypeDef],
    ) -> dict[str, Any] | None:
        """Build `additionalModelRequestFields` from user-supplied fields plus unified `top_k`, `thinking` and `'none'`."""
        existing = dict(model_settings.get('bedrock_additional_model_requests_fields') or {})
        profile = self.profile

        # Bedrock's `inferenceConfig` has no `topK`, so unified `top_k` rides in the model-specific
        # `additionalModelRequestFields` (shape varies per family). A user-supplied key wins.
        if (top_k := model_settings.get('top_k')) is not None:
            _add_top_k_field(existing, top_k, profile)

        if (
            profile.get('bedrock_tool_choice_none_variant') == 'anthropic'
            and 'tool_choice' not in existing
            and model_request_parameters.declared_tool_defs
            and resolve_tool_choice(model_settings, model_request_parameters) == 'none'
            and _has_tool_blocks(bedrock_messages)
        ):
            # Converse has no `toolChoice.none`, and `_map_tool_config` has to keep the tools once history has tool
            # blocks; Claude honors its native field when the Converse one is omitted.
            existing['tool_choice'] = {'type': 'none'}

        _add_thinking_fields(existing, model_settings, model_request_parameters.thinking, profile)

        return existing or None

    @overload
    async def _messages_create(
        self,
        messages: list[ModelMessage],
        stream: Literal[True],
        model_settings: BedrockModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[ConverseStreamResponseTypeDef, bool]:
        pass

    @overload
    async def _messages_create(
        self,
        messages: list[ModelMessage],
        stream: Literal[False],
        model_settings: BedrockModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[ConverseResponseTypeDef, bool]:
        pass

    async def _messages_create(
        self,
        messages: list[ModelMessage],
        stream: bool,
        model_settings: BedrockModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[ConverseResponseTypeDef | ConverseStreamResponseTypeDef, bool]:
        settings = model_settings or BedrockModelSettings()
        system_prompt, bedrock_messages = await self._map_messages(messages, model_request_parameters, settings)
        inference_config = self._map_inference_config(settings)
        if (default_max_tokens := self._default_max_tokens(settings)) is not None:
            inference_config['maxTokens'] = default_max_tokens

        params: ConverseRequestTypeDef = {
            'modelId': settings.get('bedrock_inference_profile') or self.model_name,
            'messages': bedrock_messages,
            'system': system_prompt,
            'inferenceConfig': inference_config,
        }

        tool_config = self._map_tool_config(model_request_parameters, settings, bedrock_messages)
        if tool_config:
            params['toolConfig'] = tool_config

        tools: list[ToolTypeDef] = list(tool_config['tools']) if tool_config else []
        self._limit_cache_points(system_prompt, bedrock_messages, tools)
        _raise_earlier_cache_ttls(system_prompt, bedrock_messages, tools)

        if output_config := self._native_output_format(model_request_parameters):
            params['outputConfig'] = output_config

        if model_settings:
            self._add_settings_params(params, model_settings)

        if additional_model_requests_fields := self._build_additional_model_request_fields(
            settings, model_request_parameters, bedrock_messages
        ):
            params['additionalModelRequestFields'] = additional_model_requests_fields

        # A response in the history told us this conversation needs the drop, so ask for it up front.
        sent_params = self._with_remembered_drop(params, messages)
        # Converse does not report which blocks `drop_block` dropped, so a response to a request that asked for it up
        # front and replayed a thinking block is recorded as having dropped one.
        asked_up_front = sent_params is not params and _replays_thinking_block(bedrock_messages)
        params = sent_params
        # One client object for both registration and the call, in case the property is reassigned mid-request.
        client = self.client
        try:
            response = await self._send_converse(client, params, stream, settings)
            if asked_up_front:
                add_input_transformations_event('bedrock', [_THINKING_DROPPED])
            return response, asked_up_front
        except ModelHTTPError as e:
            retry_params = _with_drop_block(params) if _is_stale_thinking_block_error(self.profile, e) else None
            if retry_params is None:
                raise
        retried = await self._send_converse(client, retry_params, stream, settings)
        # Only a retry that went through recovered the run; a failed one must not claim it continued.
        _warn_stale_thinking_block_recovery(self.model_name)
        add_input_transformations_event('bedrock', [_THINKING_DROPPED])
        return retried, True

    def _with_remembered_drop(
        self, params: ConverseRequestTypeDef, messages: list[ModelMessage]
    ) -> ConverseRequestTypeDef:
        """The request, asking for the drop up front when a response in the history recorded one."""
        if self.profile.get('anthropic_binds_thinking_blocks', False) and _history_dropped_stale_thinking_blocks(
            messages
        ):
            return _with_drop_block(params) or params
        return params

    async def _send_converse(
        self,
        client: BedrockRuntimeClient,
        params: ConverseRequestTypeDef,
        stream: bool,
        settings: BedrockModelSettings,
    ) -> ConverseResponseTypeDef | ConverseStreamResponseTypeDef:
        with _map_api_errors(
            self.model_name,
            self._provider.model_id_namespace,
            strict_schema_limits=self._classifies_schema_too_complex(),
            tool_defs=model_request_parameters.tool_defs,
            url_derived_toolset_ids=model_request_parameters._telemetry_mcp_url_toolset_ids,  # pyright: ignore[reportPrivateUsage]
        ):
            if stream:
                return await _call_bedrock(client, client.converse_stream, params, settings.get('extra_headers'))
            model_response = await _call_bedrock(client, client.converse, params, settings.get('extra_headers'))
            if 'output' not in model_response:
                raise ModelAPIError(model_name=self.model_name, message=_MISSING_RESPONSE_FIELD.format(field='output'))
            return model_response

    @staticmethod
    def _add_settings_params(params: ConverseRequestTypeDef, model_settings: BedrockModelSettings) -> None:
        """Add the request parameters Bedrock supports a specific setting for."""
        if guardrail_config := model_settings.get('bedrock_guardrail_config', None):
            params['guardrailConfig'] = guardrail_config
        if performance_configuration := model_settings.get('bedrock_performance_configuration', None):
            params['performanceConfig'] = performance_configuration
        if request_metadata := model_settings.get('bedrock_request_metadata', None):
            params['requestMetadata'] = request_metadata
        if additional_model_response_fields_paths := model_settings.get(
            'bedrock_additional_model_response_fields_paths', None
        ):
            params['additionalModelResponseFieldPaths'] = additional_model_response_fields_paths
        if prompt_variables := model_settings.get('bedrock_prompt_variables', None):
            params['promptVariables'] = prompt_variables
        if service_tier := model_settings.get('bedrock_service_tier'):
            params['serviceTier'] = service_tier
        elif (unified_tier := model_settings.get('service_tier')) and unified_tier != 'auto':
            params['serviceTier'] = {'type': unified_tier}

    @staticmethod
    def _map_inference_config(
        model_settings: ModelSettings | None,
    ) -> InferenceConfigurationTypeDef:
        model_settings = model_settings or {}
        inference_config: InferenceConfigurationTypeDef = {}

        if max_tokens := model_settings.get('max_tokens'):
            inference_config['maxTokens'] = max_tokens
        if (temperature := model_settings.get('temperature')) is not None:
            inference_config['temperature'] = temperature
        if (top_p := model_settings.get('top_p')) is not None:
            inference_config['topP'] = top_p
        if stop_sequences := model_settings.get('stop_sequences'):
            inference_config['stopSequences'] = stop_sequences

        return inference_config

    def _map_tool_config(
        self,
        model_request_parameters: ModelRequestParameters,
        model_settings: BedrockModelSettings | None,
        bedrock_messages: Sequence[MessageUnionTypeDef],
    ) -> ToolConfigurationTypeDef | None:
        profile = cast(BedrockModelProfile, self.profile)
        if (declarations := self._tool_choice_declarations(model_settings, model_request_parameters)) is not None:
            tool_defs, tool_choice = declarations
        else:
            # Converse's `toolChoice` has no 'none' mode
            # (https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ToolChoice.html), so the tools are
            # dropped. Converse rejects `toolUse`/`toolResult` blocks without a `toolConfig`, though, so once history has
            # a tool call the tools stay: Anthropic models then get a native `none` via `additionalModelRequestFields`
            # (see `_build_additional_model_request_fields`), while other models aren't prevented from calling them.
            if not _has_tool_blocks(bedrock_messages):
                return None
            # TODO(#10435): enforce `'none'` in core for models without a native `none`, which can still call these.
            tool_defs, tool_choice = model_request_parameters.declared_tool_defs, None

        tools: list[ToolTypeDef] = [self._map_tool_definition(t) for t in tool_defs.values()]
        for tool in model_request_parameters.native_tools:
            if tool.kind == CodeExecutionTool.kind:
                tools.append({'systemTool': {'name': 'nova_code_interpreter'}})
            else:
                raise NotImplementedError(
                    f"Native tool '{tool.kind}' is not supported yet. If it should be, please file an issue."
                )

        if not tools:
            return None

        if cache_tool_definitions := (model_settings or {}).get('bedrock_cache_tool_definitions'):
            if profile.get('bedrock_supports_tool_caching', False):
                tools.append(cast('ToolTypeDef', self._get_cache_point(cache_tool_definitions)))

        tool_config: ToolConfigurationTypeDef = {'tools': tools}
        if tool_choice and profile.get('bedrock_supports_tool_choice', False):
            tool_config['toolChoice'] = tool_choice

        return tool_config

    def _tool_choice_declarations(
        self, model_settings: BedrockModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> tuple[dict[str, ToolDefinition], ToolChoiceTypeDef | None] | None:
        """The tool definitions to declare, after any `tool_choice` restriction, and the `toolChoice` value.

        `None` for `tool_choice='none'`, whose tools are only sent once the history has tool blocks.
        """
        resolved_tool_choice = resolve_tool_choice(model_settings, model_request_parameters)
        tool_defs = model_request_parameters.declared_tool_defs

        profile = cast(BedrockModelProfile, self.profile)
        supports = _support_tool_forcing(self.model_name, profile, model_settings, model_request_parameters)

        tool_choice: ToolChoiceTypeDef | None
        match resolved_tool_choice:
            case 'auto':
                tool_choice = {'auto': {}}
            case 'required':
                tool_choice = {'any': {}} if supports else {'auto': {}}
            case 'none':
                return None
            case ('required', tool_names) if len(tool_names) == 1 and supports:
                tool_choice = {'tool': {'name': next(iter(tool_names))}}
            case (tool_choice_mode, tool_names):
                # Breaks caching, but Bedrock's toolChoice only supports a single tool name, and native
                # `toolChoice.tool` is unavailable here for a single one when forcing isn't (unsupported profile or
                # thinking enabled)
                tool_defs = {k: v for k, v in tool_defs.items() if k in tool_names}
                tool_choice = {'auto': {}} if tool_choice_mode == 'auto' or not supports else {'any': {}}
            case _:
                assert_never(resolved_tool_choice)
        return tool_defs, tool_choice

    async def _map_messages(
        self,
        messages: Sequence[ModelMessage],
        model_request_parameters: ModelRequestParameters,
        model_settings: BedrockModelSettings | None,
    ) -> tuple[list[SystemContentBlockTypeDef], list[MessageUnionTypeDef]]:
        """Maps a `pydantic_ai.Message` to the Bedrock `MessageUnionTypeDef`.

        Groups consecutive ToolReturnPart objects into a single user message as required by Bedrock Claude/Nova models.
        """
        settings = model_settings or BedrockModelSettings()
        profile = self.profile
        # Already done by `Model.prepare_messages`, unless the request skipped it, as a resumed one does.
        messages = self._without_carried_thinking(list(messages))
        ctx = _MapMessagesContext(
            # Anthropic models write their `<cite>` markup into tool and prompted output, so citations are only turned
            # on for text output, and into a forced tool call's arguments, so that combination is an error (checked
            # below).
            include_citations=(
                settings.get('citations', False)
                and profile.get('bedrock_supports_citations', False)
                and model_request_parameters.output_mode == 'text'
            ),
            supports_prompt_caching=profile.get('bedrock_supports_prompt_caching', False),
            # Most families accept a `status` field on `toolResult` blocks; Writer Palmyra rejects it.
            supports_tool_result_status=profile.get('bedrock_supports_tool_result_status', True),
            tool_result_content_mode='str'
            if profile.get('bedrock_tool_result_format', 'text') == 'text'
            else 'jsonable',
            # Content-block kinds that may share a user turn with a `toolResult` block for this model.
            colocatable_content=profile.get(
                'bedrock_tool_result_colocatable_content', _ALL_TOOL_RESULT_COLOCATABLE_CONTENT
            ),
        )

        for message in messages:
            if isinstance(message, ModelRequest):
                await self._map_model_request(message, ctx)
            elif isinstance(message, ModelResponse):
                _flush_deferred_media(ctx)
                self._map_model_response(message, ctx)
            else:
                assert_never(message)

        # Flush any tool-return media that trails the conversation (the common case: history ends with
        # tool returns and no following assistant turn).
        _flush_deferred_media(ctx)
        system_prompt = ctx.system_prompt
        processed_messages = _merge_consecutive_user_messages(ctx.bedrock_messages, ctx.colocatable_content)

        if instruction_parts := self._get_instruction_parts(messages, model_request_parameters):
            for part in instruction_parts:
                system_prompt.append({'text': part.content})
        self._add_instruction_cache_points(system_prompt, instruction_parts, settings)
        self._add_message_cache_points(processed_messages, messages, settings)

        # Bedrock's Converse API requires at least one message, so an empty conversation (only a
        # system prompt/instructions) always needs a synthetic user turn. Beyond that, most model
        # families also reject a conversation that starts with an assistant turn (e.g. a
        # `message_history` that begins with a `ModelResponse`) with "A conversation must start with
        # a user message...", so we synthesize a leading user turn for them too. Models with
        # `bedrock_supports_leading_assistant_message` (e.g. Anthropic and Qwen) accept a leading
        # assistant turn, so we leave their history untouched.
        # Note: several models reject whitespace-only text, so we use a period.
        if not processed_messages or (
            processed_messages[0]['role'] != 'user'
            and not profile.get('bedrock_supports_leading_assistant_message', False)
        ):
            processed_messages.insert(0, {'role': 'user', 'content': [{'text': '.'}]})

        if ctx.include_citations and _has_cited_document(processed_messages):
            _check_citations_tool_choice(settings, model_request_parameters)

        return system_prompt, processed_messages

    async def _map_model_request(self, message: ModelRequest, ctx: _MapMessagesContext) -> None:
        for part in _sendable_request_parts(message.parts):
            if isinstance(part, SystemPromptPart):
                if part.content:  # pragma: no branch
                    ctx.system_prompt.append({'text': part.content})
            elif isinstance(part, UserPromptPart):
                _flush_deferred_media(ctx)
                ctx.bedrock_messages.extend(
                    await self._map_user_prompt(
                        part,
                        ctx.document_count,
                        include_citations=ctx.include_citations,
                        supports_prompt_caching=ctx.supports_prompt_caching,
                        prior_messages=ctx.bedrock_messages,
                    )
                )
            elif isinstance(part, ToolReturnPart):
                await self._map_tool_return(part, ctx)
            elif isinstance(part, (InstructionBaselinePart, InstructionDeltaPart)):
                raise _unprojected_instruction_delta_error()
            elif isinstance(part, _UnpreparedPart):  # pragma: no cover
                raise _unprepared_part_error(part)
            elif isinstance(part, SpeechPart):  # pragma: no cover
                # Unconverted realtime speech; `prepare_messages` turns these into `UserPromptPart`s in `Model.prepare_messages`.
                raise _unconverted_speech_part_error()
            else:
                assert_never(part)

    def _tool_files_named_by_identifier(self, part: ToolReturnPart) -> Sequence[MultiModalContent]:
        """The files `_map_tool_return_file` can't put in a `toolResult`, judged by the kind of block each maps to."""
        supported = self.profile.get('bedrock_supported_media_kinds_in_tool_returns', frozenset({'image'}))
        named: list[MultiModalContent] = []
        for file in part.files:
            match file:
                case ImageUrl() | BinaryContent(is_image=True):
                    kind = 'image'
                case DocumentUrl() | BinaryContent(is_document=True):
                    kind = 'document'
                case VideoUrl() | BinaryContent(is_video=True):
                    kind = 'video'
                case _:
                    continue
            if kind not in supported:
                named.append(file)
        return named

    async def _map_tool_return(self, part: ToolReturnPart, ctx: _MapMessagesContext) -> None:
        assert part.tool_call_id is not None
        colocated_media_content: list[ContentBlockUnionTypeDef] = []
        tool_result: ToolResultBlockOutputTypeDef = {
            'toolUseId': part.tool_call_id,
            'content': await self._map_tool_return_content(part, ctx, colocated_media_content),
        }
        if ctx.supports_tool_result_status:
            tool_result['status'] = 'error' if part.outcome in ERROR_OUTCOMES else 'success'
        ctx.bedrock_messages.append(
            {
                'role': 'user',
                'content': [{'toolResult': tool_result}, *colocated_media_content],
            }
        )

    async def _map_tool_return_content(
        self,
        part: ToolReturnPart,
        ctx: _MapMessagesContext,
        colocated_media_content: list[ContentBlockUnionTypeDef],
    ) -> list[Any]:
        """The `toolResult` block's content; files that can't go in it are added to the user turns that carry them."""
        tool_result_content: list[Any] = []

        # Two mutually exclusive ways to render an errored return, picked here so the loop
        # below stays free of per-item failure guards:
        # - No native error status: fold the failure into one wrapped `{'error': ...}` text
        #   block, then iterate only the files. Each file still gets its "See file X."
        #   reference below so the model can cross-reference the media with the result.
        # - Otherwise (success, or errored with `status='error'` set in `_map_tool_return`): send every
        #   content item verbatim; the status field carries the failure signal unwrapped.
        items: Sequence[Any]
        if part.outcome in ERROR_OUTCOMES and not ctx.supports_tool_result_status:
            tool_result_content.append({'text': part.model_response_str()})
            items = part.files
        else:
            items = part.content_items(mode=ctx.tool_result_content_mode, wrap_if_error=False)

        for item in items:
            match item:
                case UploadedFile():
                    tool_result_content.append(
                        self._map_uploaded_file(item, ctx.document_count, include_citations=ctx.include_citations)
                    )
                case AudioUrl():
                    raise _FeatureUnsupportedNotImplementedError(
                        self.model_name, 'audio_input', 'AudioUrl is not supported in Bedrock tool returns'
                    )
                case ImageUrl() | DocumentUrl() | VideoUrl() | BinaryContent():
                    tool_result_content.append(
                        await self._map_tool_return_file(item, part, ctx, colocated_media_content)
                    )
                case _:
                    tool_result_content.append(
                        {'text': item} if isinstance(item, str) else self._tool_result_json_block(item)
                    )
        if not tool_result_content:
            tool_result_content.append(
                {'text': str(part.content)}
                if ctx.tool_result_content_mode == 'str'
                else self._tool_result_json_block(part.content)
            )
        return tool_result_content

    @staticmethod
    def _tool_result_json_block(value: Any) -> dict[str, Any]:
        """A `toolResult` `json` content block holding `value`.

        The API reference types the field as a "JSON value"
        (https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ToolResultContentBlock.html).
        A probe on `mistral.mistral-large-3-675b-instruct` returned 200 for an object and `null`, and a 400
        `ValidationException` ("Provide a json object for the field") for an array, an empty array, a number, a
        string and a bool. So a non-object is wrapped as `ToolReturnPart.model_response_object` does. Only Mistral
        models send `json` blocks, and the wrap is safe for any family, as an object is never rejected. The cassettes
        of `test_bedrock_mistral_tool_returning_list` and `test_bedrock_mistral_output_validation_retry` record the fix.
        """
        return {'json': value if value is None or _utils.is_str_dict(value) else {RETURN_VALUE_KEY: value}}

    async def _map_tool_return_file(
        self,
        item: ImageUrl | DocumentUrl | VideoUrl | BinaryContent,
        part: ToolReturnPart,
        ctx: _MapMessagesContext,
        colocated_media_content: list[ContentBlockUnionTypeDef],
    ) -> ContentBlockUnionTypeDef:
        """The `toolResult` block for a file a tool returned, or a reference to it where it can't go in a `toolResult`.

        Media returned from a tool that can't live inside a `toolResult` block (see
        `bedrock_supported_media_kinds_in_tool_returns`) is emitted as a sibling block. Models like
        Mistral and Llama require every `toolResult` for a tool-use turn to sit together in the message
        immediately following it, with nothing else sharing that turn, so such sibling media can't be
        placed there. When the media kind can't co-locate with a `toolResult` for this model, it's collected
        across the whole consecutive tool-return group and flushed as a separate user message after
        the grouped tool results; `_merge_consecutive_user_messages` then separates it with a synthetic assistant turn.
        Media that this model does allow alongside a `toolResult` stays co-located in the same turn.
        """
        file_block = await self._map_file_to_content_block(
            item, ctx.document_count, include_citations=ctx.include_citations, model_name=self.model_name
        )
        kind = next((k for k in ('image', 'document', 'video') if k in file_block), None)
        if kind in self.profile.get('bedrock_supported_media_kinds_in_tool_returns', frozenset({'image'})):
            return file_block
        # This media lands on a user turn, so it is framed with the call it
        # came from — see `_tool_result_provenance_tags`.
        open_tag, close_tag = _tool_result_provenance_tags(part.tool_name, part.tool_call_id, item.identifier)
        framed_media: list[ContentBlockUnionTypeDef] = [
            {'text': open_tag},
            file_block,
            {'text': close_tag},
        ]
        if kind in ctx.colocatable_content:
            # This model allows the media alongside the `toolResult`; keep it in the same turn.
            colocated_media_content.extend(framed_media)
        else:
            # The media can't share the `toolResult`'s turn; defer it to a later user turn.
            ctx.deferred_media_content.extend(framed_media)
        return {'text': f'See file {item.identifier}.'}

    def _map_model_response(self, message: ModelResponse, ctx: _MapMessagesContext) -> None:
        content: list[ContentBlockOutputTypeDef] = []
        carried_thinking: list[ContentBlockUnionTypeDef] = []
        for part in message.parts:
            match part:
                case TextPart():
                    content.append({'text': part.content})
                case ThinkingPart():
                    self._map_thinking_part(part, message, content, carried_thinking)
                case NativeToolCallPart():
                    content.extend(self._map_native_tool_call(part))
                case NativeToolReturnPart():
                    content.extend(self._map_native_tool_return(part))
                case CompactionPart() | FilePart():
                    # Compaction and file parts are not sent back to models that don't support them.
                    pass  # pragma: no cover
                case SpeechPart():
                    # Unconverted realtime speech; `prepare_messages` turns these into `TextPart`s in `Model.prepare_messages`.
                    raise _unconverted_speech_part_error()
                case ToolCallPart():
                    content.append(self._map_tool_call(part))
                case _:
                    assert_never(part)
        if carried_thinking:
            # See `ModelProfile.mimics_assistant_message_formatting`: reasoning replayed in an
            # assistant turn teaches the model to write `<thinking>` tags into its visible
            # answers. Appended as a plain user turn rather than merged here, so
            # `_merge_consecutive_user_messages` applies `bedrock_tool_result_colocatable_content` to it like any other
            # user content — for Claude that set contains `text`, so it does end up sharing the turn
            # with preceding tool results.
            #
            # The exception that pass can't handle is a `CachePoint` the user put at the end of
            # that turn. Merged behind the marker, the carried text becomes the turn's last
            # block, and `bedrock_cache_messages` then appends an automatic cache point that
            # `_get_last_user_message_content` had been suppressing. The extra point costs the
            # user their *oldest* explicit one, since `_limit_cache_points` keeps the newest
            # four. Slotting the carried text in ahead of the marker leaves both the point
            # count and the marker's position exactly as authored.
            bedrock_messages = ctx.bedrock_messages
            previous_content: Sequence[ContentBlockUnionTypeDef] = (
                bedrock_messages[-1]['content'] if bedrock_messages and bedrock_messages[-1]['role'] == 'user' else []
            )
            if previous_content and 'cachePoint' in previous_content[-1]:
                bedrock_messages[-1] = {
                    'role': 'user',
                    'content': [*previous_content[:-1], *carried_thinking, previous_content[-1]],
                }
            else:
                bedrock_messages.append({'role': 'user', 'content': carried_thinking})
        if content:
            ctx.bedrock_messages.append({'role': 'assistant', 'content': content})

    def _map_thinking_part(
        self,
        part: ThinkingPart,
        message: ModelResponse,
        content: list[ContentBlockOutputTypeDef],
        carried_thinking: list[ContentBlockUnionTypeDef],
    ) -> None:
        """Add a thinking part to the assistant turn, or to the thinking a user turn carries after it."""
        profile = self.profile
        if (
            part.signature
            and profile.get('bedrock_send_back_thinking_parts', False)
            and self.accepts_stateless_artifacts(message, part)
        ):
            reasoning_content: ReasoningContentBlockOutputTypeDef
            # `AnthropicModel` records redacted thinking as `redacted_thinking`, with the same data.
            if part.id in REDACTED_THINKING_PART_IDS:
                reasoning_content = {
                    'redactedContent': part.signature.encode('utf-8'),
                }
            else:
                reasoning_content = {
                    'reasoningText': {
                        'text': part.content,
                        'signature': part.signature,
                    }
                }
            content.append({'reasoningContent': reasoning_content})
        else:
            thinking_text, carry_in_user_turn = render_replayed_thinking(part.content, profile)
            if not carry_in_user_turn and part.content:
                content.append({'text': thinking_text})
            elif part.content:
                # A redacted block arrives with its reasoning stripped (`content=''`), and
                # an empty wrapper in the user turn tells the model the assistant thought
                # nothing. Dropping it matches `AnthropicModel`, which guards the same arm.
                carried_thinking.append({'text': thinking_text})

    def _map_native_tool_call(self, part: NativeToolCallPart) -> list[ContentBlockOutputTypeDef]:
        if part.provider_name != self.system or part.tool_name != CodeExecutionTool.kind:
            return []
        server_tool_use_block_param: ToolUseBlockOutputTypeDef = {
            'toolUseId': _utils.guard_tool_call_id(t=part),
            'name': 'nova_code_interpreter',
            'input': part.args_as_dict(),
            'type': 'server_tool_use',
        }
        return [{'toolUse': server_tool_use_block_param}]

    def _map_native_tool_return(self, part: NativeToolReturnPart) -> list[ContentBlockOutputTypeDef]:
        if part.provider_name != self.system or part.tool_name != CodeExecutionTool.kind:
            return []
        result_content: list[ToolResultContentBlockOutputTypeDef] = [{'json': cast(dict[str, Any], part.content)}]
        tool_result: ToolResultBlockOutputTypeDef = {
            'toolUseId': _utils.guard_tool_call_id(t=part),
            'content': result_content,
            'type': 'nova_code_interpreter_result',
        }
        if part.provider_details and 'status' in part.provider_details:
            tool_result['status'] = part.provider_details['status']
        return [{'toolResult': tool_result}]

    def _add_instruction_cache_points(
        self,
        system_prompt: list[SystemContentBlockTypeDef],
        instruction_parts: list[InstructionPart] | None,
        settings: BedrockModelSettings,
    ) -> None:
        if (
            system_prompt
            and (cache_instructions := settings.get('bedrock_cache_instructions'))
            and self._supports_instruction_caching
        ):
            # After the literal instructions (or the system prompt when there are none), and after the append
            # blocks; see `instruction_cache_boundaries`. `_limit_cache_points` drops the second first.
            parts = instruction_parts or []
            num_pre_instruction_blocks = len(system_prompt) - len(parts)
            static_parts, stable_parts = instruction_cache_boundaries(parts)
            static_idx = num_pre_instruction_blocks + static_parts
            stable_idx = num_pre_instruction_blocks + stable_parts
            # Models that reject an explicit `ttl` (Ergo) send the bare cache point `True` sends.
            cache_point_setting: bool | Literal['5m', '1h'] = (
                True if self._omits_instruction_cache_ttl else cache_instructions
            )
            # Inserted back to front, so the earlier index still points at the same block.
            if stable_idx > static_idx:
                system_prompt.insert(
                    stable_idx, cast('SystemContentBlockTypeDef', self._get_cache_point(cache_point_setting))
                )
            if static_idx > 0:
                system_prompt.insert(
                    static_idx, cast('SystemContentBlockTypeDef', self._get_cache_point(cache_point_setting))
                )

    def _add_message_cache_points(
        self,
        processed_messages: list[MessageUnionTypeDef],
        messages: Sequence[ModelMessage],
        settings: BedrockModelSettings,
    ) -> None:
        if not processed_messages or not (cache_messages := settings.get('bedrock_cache_messages')):
            return
        if not self.profile.get('bedrock_supports_prompt_caching', False):
            return
        last_user_content = self._get_last_user_message_content(processed_messages)
        if last_user_content is None:
            return
        document_cache_point_variant = self.profile.get('bedrock_document_cache_point_variant')
        # Bedrock's lookback for the previous request's cache entry spans only about 20 content
        # blocks, so after a wide turn the end of the previous request gets a breakpoint too.
        previous_tail = previous_tail_needing_breakpoint(
            [message['role'] for message in processed_messages],
            [len(message['content']) for message in processed_messages],
        )
        if previous_tail is not None:
            previous_content = cast(list[Any], processed_messages[previous_tail]['content'])
            if 'cachePoint' not in previous_content[-1]:
                _add_automatic_cache_point(
                    previous_content, self._get_cache_point(cache_messages), document_cache_point_variant
                )
        # A request-scoped prompt ends the request when it's rendered as text (see
        # `_request_scoped_tail_texts`), and the next request won't send it, so the breakpoint goes
        # before it. One with nothing ahead of it in the message gets no breakpoint.
        end, _ = _request_scoped_suffix_start(
            last_user_content, _request_scoped_tail_texts(messages), lambda block: block.get('text')
        )
        lasting_content = last_user_content[:end]
        if lasting_content and 'cachePoint' not in lasting_content[-1]:
            _add_automatic_cache_point(
                lasting_content, self._get_cache_point(cache_messages), document_cache_point_variant
            )
            last_user_content[:end] = lasting_content

    @staticmethod
    def _get_last_user_message_content(messages: list[MessageUnionTypeDef]) -> list[Any] | None:
        """Get the content list from the last user message that can receive a cache point.

        Returns the content list if:
        - A user message exists
        - It has a non-empty content list
        - The last content block doesn't already have a cache point

        Returns None otherwise.
        """
        user_messages = [msg for msg in messages if msg.get('role') == 'user']
        if not user_messages:
            return None

        content = user_messages[-1].get('content')  # Last user message
        if not content or not isinstance(content, list) or len(content) == 0:
            return None

        last_block = content[-1]
        if not isinstance(last_block, dict):
            return None
        if 'cachePoint' in last_block:  # Skip if already has a cache point
            return None
        return content

    @staticmethod
    def _attach_cache_point_to_last_user_message(
        messages: list[MessageUnionTypeDef], cache_point: ContentBlockUnionTypeDef
    ) -> None:
        """Attach a cache point to the end of the last user message in `messages`.

        Used when a `CachePoint` is the first item of a part: everything the marker is
        meant to cache lives in the messages already built, so the marker goes there.
        If that message already ends with a cache point, the newest one replaces it,
        matching the Anthropic mapper.

        Raises:
            UserError: If there is no prior user message to attach the cache point to.
        """
        content: list[Any] | None = next(
            (
                message['content']
                for message in reversed(messages)
                if message['role'] == 'user' and isinstance(message['content'], list) and message['content']
            ),
            None,
        )
        if content is None:
            raise UserError(
                'CachePoint cannot be the first content in a user message - there must be previous content to cache when using Bedrock. '
                'To cache system instructions or tool definitions, use the `bedrock_cache_instructions` or `bedrock_cache_tool_definitions` settings instead.'
            )
        last_block = content[-1]
        if isinstance(last_block, dict) and 'cachePoint' in last_block:
            content[-1] = cache_point
        else:
            _insert_cache_point_before_trailing_documents(content, cache_point, replace_existing=True)

    @staticmethod
    async def _map_file_to_content_block(
        file: ImageUrl | DocumentUrl | VideoUrl | BinaryContent,
        document_count: Iterator[int],
        *,
        include_citations: bool = False,
        model_name: str,
    ) -> ContentBlockUnionTypeDef:
        """Map a multimodal file directly to a Bedrock content block."""
        source: DocumentSourceTypeDef

        if isinstance(file, BinaryContent):
            if file.is_image:
                return _make_image_block(file.format, {'bytes': file.data})
            elif file.is_document:
                return _make_document_block(
                    f'Document {next(document_count)}',
                    file.format,
                    _make_document_source(file.data, file.media_type, include_citations=include_citations),
                    include_citations=include_citations,
                )
            elif file.is_video:
                return _make_video_block(file.format, {'bytes': file.data})
            else:
                raise _FeatureUnsupportedNotImplementedError(
                    model_name,
                    file_input_feature(file),
                    f'Unsupported binary content type for Bedrock: {file.media_type}',
                )

        if file.url.startswith('s3://'):
            source = _parse_s3_source(file.url)
        else:
            downloaded = await _download_item(file, data_format='bytes', type_format='extension')
            source = (
                _make_document_source(downloaded['data'], file.media_type, include_citations=include_citations)
                if isinstance(file, DocumentUrl)
                else {'bytes': downloaded['data']}
            )

        try:
            format = file.format
        except ValueError:
            format = file.media_type.split('/', 1)[1]

        if isinstance(file, ImageUrl):
            return _make_image_block(format, source)
        elif isinstance(file, DocumentUrl):
            return _make_document_block(
                f'Document {next(document_count)}', format, source, include_citations=include_citations
            )
        else:
            return _make_video_block(format, source)

    async def _map_user_prompt(
        self,
        part: UserPromptPart,
        document_count: Iterator[int],
        *,
        include_citations: bool = False,
        supports_prompt_caching: bool,
        prior_messages: list[MessageUnionTypeDef],
    ) -> list[MessageUnionTypeDef]:
        content: list[ContentBlockUnionTypeDef] = []
        if isinstance(part.content, str):
            content.append({'text': part.content})
        else:
            for item in part.content:
                match item:
                    case str():
                        content.append({'text': item})
                    case TextContent():
                        content.append({'text': item.content})
                    case BinaryContent() | ImageUrl() | DocumentUrl() | VideoUrl():
                        content.append(
                            await BedrockConverseModel._map_file_to_content_block(
                                item, document_count, include_citations=include_citations, model_name=self.model_name
                            )
                        )
                    case AudioUrl():
                        raise _FeatureUnsupportedNotImplementedError(
                            self.model_name, 'audio_input', 'AudioUrl is not supported in Bedrock user prompts'
                        )
                    case UploadedFile():
                        content.append(
                            self._map_uploaded_file(item, document_count, include_citations=include_citations)
                        )
                    case CachePoint():
                        self._map_cache_point(
                            item,
                            content,
                            supports_prompt_caching=supports_prompt_caching,
                            prior_messages=prior_messages,
                        )
                    case _:
                        assert_never(item)
        # https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Message.html
        # "If you include a ContentBlock with a document field, you must also include a ContentBlock with a text field."
        has_document = any('document' in block for block in content)
        has_text = any('text' in block for block in content)
        if has_document and not has_text:
            content.insert(0, {'text': 'See attached document(s).'})
        # A part that contained only a CachePoint has nothing left to send: emit no message.
        return [{'role': 'user', 'content': content}] if content else []

    def _map_uploaded_file(
        self, item: UploadedFile, document_count: Iterator[int], *, include_citations: bool
    ) -> ContentBlockUnionTypeDef:
        self._validate_uploaded_file_provider(item)
        if not item.file_id.startswith('s3://'):
            raise UserError(f'UploadedFile for Bedrock must use an S3 URL (s3://bucket/key), got: {item.file_id}')
        source: DocumentSourceTypeDef = _parse_s3_source(item.file_id)

        try:
            format = item.format
        except ValueError as e:
            raise UserError(f'Unsupported media type for Bedrock UploadedFile: {item.media_type}') from e

        if item.media_type.startswith('image/'):
            return _make_image_block(format, source)
        elif item.media_type.startswith('video/'):
            return _make_video_block(format, source)
        elif item.media_type.startswith('audio/'):
            raise UserError('Audio files are not supported for Bedrock UploadedFile')
        else:
            return _make_document_block(
                f'Document {next(document_count)}', format, source, include_citations=include_citations
            )

    def _map_cache_point(
        self,
        item: CachePoint,
        content: list[ContentBlockUnionTypeDef],
        *,
        supports_prompt_caching: bool,
        prior_messages: list[MessageUnionTypeDef],
    ) -> None:
        if not supports_prompt_caching:
            # Silently skip CachePoint for models that don't support prompt caching
            return
        if not content:
            # A CachePoint means "cache everything before this point". This part has no
            # content yet, so everything before this point is the messages already built:
            # put the marker at the end of the last user message instead of raising.
            # See https://github.com/pydantic/pydantic-ai/issues/7004.
            self._attach_cache_point_to_last_user_message(prior_messages, self._get_cache_point(item.ttl))
            return
        if 'cachePoint' in content[-1]:
            raise UserError(
                'CachePoint cannot be preceded by another CachePoint - there must be content between cache points when using Bedrock.'
            )
        cache_point = BedrockConverseModel._get_cache_point(item.ttl)
        if self.profile.get('bedrock_document_cache_point_variant') == 'anthropic' and _stays_in_place(content[-1]):
            content.append(cache_point)
        else:
            _insert_cache_point_before_trailing_documents(content, cache_point, raise_if_cannot_insert=True)

    @staticmethod
    def _map_tool_call(t: ToolCallPart) -> ContentBlockOutputTypeDef:
        return {
            'toolUse': {
                'toolUseId': _utils.guard_tool_call_id(t=t),
                'name': _utils.sanitize_tool_name(t.tool_name),
                'input': t.args_as_dict(),
            }
        }

    @staticmethod
    def _get_cache_point(cache_setting: bool | Literal['5m', '1h']) -> ContentBlockUnionTypeDef:
        cache_point: CachePointBlockTypeDef = {'type': 'default'}
        if isinstance(cache_setting, str):
            cache_point['ttl'] = cache_setting
        return cast('ContentBlockUnionTypeDef', {'cachePoint': cache_point})

    @staticmethod
    def _limit_cache_points(
        system_prompt: list[SystemContentBlockTypeDef],
        bedrock_messages: list[MessageUnionTypeDef],
        tools: list[ToolTypeDef],
    ) -> None:
        """Limit the number of cache points in the request to Bedrock's maximum.

        Tool definition cache points and the first instruction cache point always take priority; excess
        message cache points are removed oldest-first, after the instruction cache point behind the
        `on_change='append'` blocks (see `split_instruction_cache_points`). A Bedrock cache point is a
        standalone `cachePoint` content block, so excess blocks are dropped from their content lists.

        Raises:
            UserError: If system_prompt and tools combined already exceed the budget.
                      This indicates a configuration error that cannot be auto-fixed.
        """
        reserved, optional_points = split_instruction_cache_points(
            [block for block in system_prompt if 'cachePoint' in block]
        )
        reserved += sum(1 for tool in tools if 'cachePoint' in tool)

        message_contents = [
            content for message in reversed(bedrock_messages) if isinstance(content := message.get('content'), list)
        ]
        excess = excess_cache_points(
            chain((block for content in message_contents for block in reversed(content)), optional_points),
            # Bedrock enforces a maximum of 4 cache points per request.
            max_points=4,
            reserved=reserved,
            is_cache_point=lambda block: isinstance(block, dict) and 'cachePoint' in block,
            description='Bedrock request',
        )
        if not excess:
            return
        excess_ids = {id(block) for block in excess}
        for content in [*message_contents, system_prompt]:
            content[:] = [block for block in cast('list[Any]', content) if id(block) not in excess_ids]


@dataclass
class _MapMessagesContext:
    """The request-wide facts `BedrockConverseModel._map_messages` maps each part against, and what it builds."""

    include_citations: bool
    supports_prompt_caching: bool
    supports_tool_result_status: bool
    tool_result_content_mode: Literal['str', 'jsonable']
    colocatable_content: frozenset[Literal['text', 'image', 'document', 'video']]
    document_count: Iterator[int] = field(default_factory=lambda: count(1))
    system_prompt: list[SystemContentBlockTypeDef] = field(default_factory=list['SystemContentBlockTypeDef'])
    bedrock_messages: list[MessageUnionTypeDef] = field(default_factory=list['MessageUnionTypeDef'])
    deferred_media_content: list[ContentBlockUnionTypeDef] = field(default_factory=list['ContentBlockUnionTypeDef'])
    """Tool-return media that can't share the `toolResult`'s turn, held for the user turn after the tool returns."""


def _flush_deferred_media(ctx: _MapMessagesContext) -> None:
    if ctx.deferred_media_content:
        ctx.bedrock_messages.append({'role': 'user', 'content': [*ctx.deferred_media_content]})
        ctx.deferred_media_content.clear()


def _merge_consecutive_user_messages(
    bedrock_messages: list[MessageUnionTypeDef],
    colocatable_content: frozenset[Literal['text', 'image', 'document', 'video']],
) -> list[MessageUnionTypeDef]:
    """Merge together sequential user messages.

    Some models reject a user message that co-locates a `toolResult` block with other content: Anthropic rejects
    documents and video next to it, while Llama and Pixtral Large reject anything sharing the turn (the `toolResult`
    must be alone). When the combined content isn't co-locatable (per `colocatable_content`), split the turns instead of
    merging. See https://github.com/pydantic/pydantic-ai/issues/6081 and `bedrock_tool_result_colocatable_content`.
    `cachePoint` blocks are cache markers, not content, so they never force a split.
    """
    processed_messages: list[MessageUnionTypeDef] = []
    last_message: dict[str, Any] | None = None
    for current_message in bedrock_messages:
        if (
            last_message is not None
            and current_message['role'] == last_message['role']
            and current_message['role'] == 'user'
        ):
            merged_content = [*last_message['content'], *current_message['content']]
            if _tool_result_cannot_share_turn(merged_content, colocatable_content):
                # The `toolResult` can't share this model's turn with the other content. Bedrock
                # re-merges consecutive same-role turns, so a bare split isn't enough; separate the
                # two user turns with a synthetic assistant turn. Several models reject whitespace-only
                # text, so use a period.
                processed_messages.append({'role': 'assistant', 'content': [{'text': '.'}]})
            else:
                # Add the new user content onto the existing user message.
                last_content = list(last_message['content'])
                last_content.extend(current_message['content'])
                last_message['content'] = last_content
                continue

        # Add the entire message to the list of messages.
        processed_messages.append(current_message)
        last_message = cast(dict[str, Any], current_message)
    return processed_messages


def _tool_result_cannot_share_turn(
    content: list[Any], colocatable_content: frozenset[Literal['text', 'image', 'document', 'video']]
) -> bool:
    """Whether `content` holds a `toolResult` block and content the model doesn't accept in the same turn as one."""
    has_tool_result = any('toolResult' in block for block in content)
    has_non_colocatable = any(
        'toolResult' not in block and 'cachePoint' not in block and next(iter(block)) not in colocatable_content
        for block in content
    )
    return has_tool_result and has_non_colocatable


def _check_citations_tool_choice(
    model_settings: BedrockModelSettings, model_request_parameters: ModelRequestParameters
) -> None:
    """Raise if a request whose documents have citations turned on forces a tool call.

    Anthropic models write their citation markup into a forced tool call's arguments.
    """
    tool_choice = resolve_tool_choice(model_settings, model_request_parameters)
    if tool_choice == 'required' or (isinstance(tool_choice, tuple) and tool_choice[0] == 'required'):
        raise UserError(
            "`Citations()` can't be used with a `tool_choice` that forces a tool call on Anthropic models: "
            "the model writes its citation markup into the tool's arguments. "
            'Remove `Citations()`, or let the model choose whether to call the tool.'
        )


@dataclass
class BedrockStreamedResponse(StreamedResponse):
    """Implementation of `StreamedResponse` for Bedrock models."""

    _model_name: BedrockModelName
    _model_profile: BedrockModelProfile
    _event_stream: EventStream[ConverseStreamOutputTypeDef]
    _provider_name: str
    _model_id_namespace: str
    _provider_url: str
    _timestamp: datetime = field(default_factory=_utils.now_utc)
    _provider_response_id: str | None = None
    _usage_received: bool | None = field(default=False, init=False)
    _tool_ids: dict[int, str] = field(default_factory=dict[int, str], init=False)
    # Bedrock streams native tool returns as deltas, which the parts manager doesn't support, so each is built up here
    # and emitted whole once its content block ends.
    _native_tool_returns: dict[int, NativeToolReturnPart] = field(
        default_factory=dict[int, NativeToolReturnPart], init=False
    )
    _citations: dict[int, list[CitationsDeltaTypeDef]] = field(
        default_factory=dict[int, list['CitationsDeltaTypeDef']], init=False
    )

    def get_stream_cancel_errors(self) -> tuple[type[BaseException], ...]:
        # botocore reads the event stream straight from the urllib3 response, so tearing it down mid-read can raise a
        # raw urllib3 error too.
        return (BotoCoreError, ClientError, Urllib3HTTPError)

    async def close_stream(self) -> None:
        # A read a cancellation gave up on keeps its thread blocked until botocore's `read_timeout` passes, and holds
        # the response's lock meanwhile, so closing the stream would wait for it too. Shutting down the socket first
        # wakes it. Best effort, and a no-op for a stream that isn't botocore's (`TypeError`, `KeyError`), one whose
        # connection was already released once it was read through (`AttributeError`), or one whose socket is already
        # closed (`OSError`).
        with suppress(TypeError, KeyError, AttributeError, OSError):
            raw_stream: Any = vars(self._event_stream)['_raw_stream']
            raw_stream.connection.sock.shutdown(socket.SHUT_RDWR)
        await anyio.to_thread.run_sync(self._event_stream.close)

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        with _map_api_errors(self._model_name, self._model_id_namespace):
            if self._provider_response_id is not None:
                self.provider_response_id = self._provider_response_id

            chunk: ConverseStreamOutputTypeDef
            async for chunk in _AsyncIteratorWrapper(self._event_stream):
                for event in self._map_chunk(chunk):
                    yield event

    def _map_chunk(self, chunk: ConverseStreamOutputTypeDef) -> Iterator[ModelResponseStreamEvent]:
        match chunk:
            case {'messageStart': _}:
                pass
            case {'messageStop': message_stop}:
                raw_finish_reason = message_stop['stopReason']
                self.provider_details = {**(self.provider_details or {}), 'finish_reason': raw_finish_reason}
                self.finish_reason = _FINISH_REASON_MAP.get(raw_finish_reason)
                # The gateway reports the stream's cost here. The `metadata` event's usage, which usually comes after,
                # carries no cost, so adding it keeps this one.
                response_fields = message_stop.get('additionalModelResponseFields')
                if (cost := gateway_reported_cost({'usage': response_fields})) is not None:
                    self._usage.cost = cost
                if (fields := _exposed_additional_model_response_fields(response_fields)) is not None:
                    self.provider_details = {
                        **(self.provider_details or {}),
                        'additional_model_response_fields': fields,
                    }
            case {'metadata': metadata}:
                if 'usage' in metadata:  # pragma: no branch
                    self._add_usage(
                        _map_usage(metadata['usage'], self._provider_name, self._provider_url, self._model_name),
                        reported=True,
                    )
                if 'trace' in metadata:
                    # `messageStop` usually precedes `metadata`, but AWS documents no strict event
                    # ordering, so merge rather than overwrite the finish reason.
                    self.provider_details = {**(self.provider_details or {}), 'trace': metadata['trace']}
            case {'contentBlockStart': content_block_start}:
                yield from self._map_content_block_start(content_block_start)
            case {'contentBlockDelta': content_block_delta}:
                yield from self._map_content_block_delta(content_block_delta)
            case {'contentBlockStop': content_block_stop}:
                yield from self._map_content_block_stop(content_block_stop)
            case _:  # pragma: no cover
                pass  # pyright wants match statements to be exhaustive

    def _map_content_block_start(
        self, content_block_start: ContentBlockStartEventTypeDef
    ) -> Iterator[ModelResponseStreamEvent]:
        index = content_block_start['contentBlockIndex']
        start = content_block_start['start']
        if 'toolUse' in start:
            tool_use_start = start['toolUse']
            tool_id = tool_use_start['toolUseId']
            self._tool_ids[index] = tool_id
            tool_name = tool_use_start['name']
            if tool_use_start.get('type') != 'server_tool_use':
                yield from self._parts_manager.handle_tool_call_delta_events(
                    vendor_part_id=index,
                    tool_name=tool_name,
                    args=None,
                    tool_call_id=tool_id,
                )
            elif tool_name == 'nova_code_interpreter':  # pragma: no branch
                part = NativeToolCallPart(
                    tool_name=CodeExecutionTool.kind,
                    tool_call_id=tool_id,
                    provider_name=self.provider_name,
                )
                part.otel_metadata = {'code_arg_name': 'snippet', 'code_arg_language': 'python'}
                yield self._parts_manager.handle_part(vendor_part_id=index, part=part)
        elif 'toolResult' in start:  # pragma: no branch
            tool_result_start = start['toolResult']
            tool_id = tool_result_start['toolUseId']

            if tool_result_start.get('type') == 'nova_code_interpreter_result':  # pragma: no branch
                return_part = NativeToolReturnPart(
                    provider_name=self.provider_name,
                    tool_name=CodeExecutionTool.kind,
                    content=None,
                    tool_call_id=tool_id,
                    provider_details={'status': tool_result_start['status']} if 'status' in tool_result_start else {},
                )
                self._native_tool_returns[index] = return_part
                # Don't yield anything yet - we wait for content block end

    def _map_content_block_delta(
        self, content_block_delta: ContentBlockDeltaEventTypeDef
    ) -> Iterator[ModelResponseStreamEvent]:
        index = content_block_delta['contentBlockIndex']
        delta = content_block_delta['delta']
        if 'reasoningContent' in delta:
            yield from self._map_reasoning_delta(index, delta['reasoningContent'])
        if text := delta.get('text'):
            yield from self._parts_manager.handle_text_delta(
                vendor_part_id=index,
                content=text,
                ignore_leading_whitespace=self._model_profile.get('ignore_streamed_leading_whitespace', False),
            )
        if citation := delta.get('citation'):
            self._citations.setdefault(index, []).append(citation)
        if 'toolUse' in delta:
            tool_use = delta['toolUse']
            yield from self._parts_manager.handle_tool_call_delta_events(
                vendor_part_id=index,
                tool_name=tool_use.get('name'),
                args=tool_use.get('input'),
                tool_call_id=self._tool_ids[index],
            )
        if 'toolResult' in delta:  # pragma: no branch
            if (
                return_part := self._native_tool_returns.get(index)
            ) and return_part.tool_name == CodeExecutionTool.kind:  # pragma: no branch
                # For now, only process `contentBlockDelta.toolResult` for Code Exe tool.

                if tr_content := delta['toolResult']:  # pragma: no branch
                    # Same contract as in `BedrockConverseModel._process_response`. On a sandbox
                    # timeout this delta holds a `text` item instead, which is the first token of
                    # the model's reply leaked by Bedrock rather than tool output, so `content`
                    # stays `None` and the token is missing from the reply's text part.
                    return_part.content = tr_content[0].get('json')

                # Don't yield anything yet - we wait for content block end

    def _map_reasoning_delta(
        self, index: int, reasoning_content: ReasoningContentBlockDeltaTypeDef
    ) -> Iterator[ModelResponseStreamEvent]:
        if redacted_content := reasoning_content.get('redactedContent'):
            yield from self._parts_manager.handle_thinking_delta(
                vendor_part_id=index,
                id='redacted_content',
                signature=redacted_content.decode('utf-8'),
                provider_name=self.provider_name,
            )
        else:
            signature = reasoning_content.get('signature')
            yield from self._parts_manager.handle_thinking_delta(
                vendor_part_id=index,
                content=reasoning_content.get('text'),
                signature=signature,
                provider_name=self.provider_name if signature else None,
            )

    def _map_content_block_stop(
        self, content_block_stop: ContentBlockStopEventTypeDef
    ) -> Iterator[ModelResponseStreamEvent]:
        index = content_block_stop['contentBlockIndex']
        block_citations = self._citations.pop(index, [])
        part = self._parts_manager.get_part_by_vendor_id(index)
        text = part.content if isinstance(part, TextPart) else ''
        if text and (block_text_citations := _map_citations(block_citations, text)):
            yield from self._parts_manager.handle_text_delta(
                vendor_part_id=index,
                content='',
                provider_name=self.provider_name,
                provider_details=_citations_provider_details(block_citations),
                citations=block_text_citations,
            )
        if return_part := self._native_tool_returns.get(index):
            # Emit the complete native tool return only once when the block closes.
            yield self._parts_manager.handle_part(vendor_part_id=index, part=return_part)
        self._tool_ids.pop(index, None)
        self._native_tool_returns.pop(index, None)

    @property
    def model_name(self) -> str:
        """Get the model name of the response."""
        return self._model_name

    @property
    def provider_name(self) -> str:
        """Get the provider name."""
        return self._provider_name

    @property
    def provider_url(self) -> str:
        """Get the provider base URL."""
        return self._provider_url

    @property
    def timestamp(self) -> datetime:
        return self._timestamp


def _map_usage(usage_data: TokenUsageTypeDef, provider: str, provider_url: str, model: str) -> usage.RequestUsage:
    details: dict[str, int] = {
        k: v for k, v in usage_data.items() if k not in _BEDROCK_USAGE_FIELDS if isinstance(v, int)
    }
    return usage.RequestUsage.extract(
        dict(model=remove_bedrock_geo_prefix(model), usage=usage_data),
        provider=provider,
        provider_url=provider_url,
        provider_fallback='bedrock',
        details=details or None,
    )


class _AsyncIteratorWrapper(Generic[T]):
    """Wrap a synchronous iterator in an async iterator."""

    def __init__(self, sync_iterator: Iterable[T]):
        self.sync_iterator = iter(sync_iterator)

    def __aiter__(self):
        return self

    async def __anext__(self) -> T:
        try:
            # Given up on when the read is cancelled, rather than waited for until botocore's `read_timeout` passes;
            # closing the stream, as `BedrockStreamedResponse.close_stream` does on the way out, ends the read.
            return await anyio.to_thread.run_sync(next, self.sync_iterator, abandon_on_cancel=True)
        except RuntimeError as e:
            if type(e.__cause__) is StopIteration:
                raise StopAsyncIteration
            else:
                raise e  # pragma: lax no cover


def _add_anthropic_thinking_fields(
    existing: dict[str, Any],
    thinking: ThinkingLevel,
    profile: ModelProfile,
    display: AnthropicThinkingDisplay | None,
) -> None:
    """Translate unified `thinking` into the Anthropic `thinking` (and `output_config.effort`) request fields.

    `display` is the one the settings ask for, if any; enabled thinking asks for summaries unless told otherwise, as
    on the direct Anthropic API.
    """
    if not profile.get('bedrock_supports_adaptive_thinking', False):
        if thinking is False:
            existing['thinking'] = {'type': 'disabled'}
        else:
            existing['thinking'] = {
                'type': 'enabled',
                'budget_tokens': ANTHROPIC_THINKING_BUDGET_MAP[thinking],
                'display': display or 'summarized',
            }
    elif thinking is not False:
        existing['thinking'] = {'type': 'adaptive', 'display': display or 'summarized'}
        # Bedrock puts effort in output_config (a sibling of thinking), matching the direct Anthropic API shape.
        # The merged profile carries the Anthropic xhigh flag, so `xhigh` passes through on the same
        # models as the direct API. Bedrock rejects it on the other models, where it maps to `max`.
        if (
            profile.get('bedrock_supports_effort', False)
            and isinstance(thinking, str)
            and 'output_config' not in existing
        ):
            effort = resolve_anthropic_effort(
                thinking,
                supports_xhigh=profile.get('anthropic_supports_xhigh_effort', False),
                supports_max=profile.get('anthropic_supports_max_effort', True),
            )
            existing['output_config'] = {'effort': effort}
    elif profile.get('thinking_always_enabled', False):
        _add_anthropic_minimal_thinking_fields(existing, profile, display)
    # `display` is rejected on the `between_tools` and `disabled` blocks.
    elif profile.get('anthropic_disables_thinking_with_between_tools', False):
        existing['thinking'] = {'type': 'between_tools'}
    elif profile.get('thinking_enabled_by_default', False):
        # Omitting `thinking` leaves it on for models that think by default.
        existing['thinking'] = {'type': 'disabled'}


def _add_top_k_field(existing: dict[str, Any], top_k: int, profile: ModelProfile) -> None:
    """Translate unified `top_k` into the model family's `additionalModelRequestFields`, unless the user set it there."""
    if profile.get('bedrock_top_k_variant', None) == 'anthropic' and 'top_k' not in existing:
        existing['top_k'] = top_k
    elif profile.get('bedrock_top_k_variant', None) == 'nova':
        # Nova nests `topK` under `inferenceConfig`, so check that specific key (not the parent)
        # and merge into a fresh dict to preserve any other user-supplied `inferenceConfig` fields
        # without mutating the user's settings in place. A user-supplied `topK` wins.
        inference_config: Mapping[str, Any] = existing.get('inferenceConfig') or {}
        if isinstance(inference_config, dict) and 'topK' not in inference_config:
            existing['inferenceConfig'] = {**inference_config, 'topK': top_k}


def _add_thinking_fields(
    existing: dict[str, Any],
    model_settings: BedrockModelSettings,
    thinking: ThinkingLevel | None,
    profile: ModelProfile,
) -> None:
    """Translate unified `thinking` and `thinking_summary` into the thinking variant's request fields.

    A field the caller already set in `bedrock_additional_model_requests_fields` wins.
    """
    thinking_summary = model_settings.get('thinking_summary')
    variant = profile.get('bedrock_thinking_variant', None)
    match variant:
        case 'anthropic':
            if 'thinking' not in existing:
                display = resolve_anthropic_thinking_display(
                    model_settings.get('bedrock_thinking_display'), thinking_summary
                )
                _add_anthropic_thinking_or_display_fields(existing, thinking, profile, display)
        case str() if (effort_map := _REASONING_EFFORT_MAPS.get(variant)) is not None:
            _add_reasoning_effort_fields(
                existing, effort_map, thinking, hide_reasoning=thinking_summary is False and variant == 'openai'
            )
        case 'openai_responses':
            if 'reasoning' not in existing and (
                reasoning := _openai_responses_reasoning(thinking, thinking_summary, profile)
            ):
                existing['reasoning'] = reasoning
        case 'qwen':
            if thinking is not None and 'reasoning_config' not in existing:
                existing['reasoning_config'] = _QWEN_REASONING_CONFIG_MAP[thinking]
        case 'xai':
            if thinking is not None and 'reasoning' not in existing:
                _add_grok_reasoning_fields(existing, thinking, profile)
        case _:
            # No thinking variant, or one set in `profile=` that this adapter doesn't know: no thinking fields.
            pass


def _add_anthropic_minimal_thinking_fields(
    existing: dict[str, Any], profile: ModelProfile, display: AnthropicThinkingDisplay | None
) -> None:
    """Make a Claude model that can't turn thinking off think as little as it can, for `thinking=False`.

    It thinks adaptively at the lowest effort; a model without an effort setting is left at its default. Summaries are
    only asked for here when requested, since `thinking=False` asked for no thinking.
    """
    if display is not None:
        existing['thinking'] = {'type': 'adaptive', 'display': display}
    elif profile.get('bedrock_supports_effort', False):
        existing['thinking'] = {'type': 'adaptive'}
    if profile.get('bedrock_supports_effort', False):
        existing.setdefault('output_config', {'effort': 'low'})


def _add_anthropic_thinking_or_display_fields(
    existing: dict[str, Any],
    thinking: ThinkingLevel | None,
    profile: ModelProfile,
    display: AnthropicThinkingDisplay | None,
) -> None:
    """Translate unified `thinking`, or on its own the `display` the settings ask for, into a Claude `thinking` field."""
    if thinking is not None:
        _add_anthropic_thinking_fields(existing, thinking, profile, display)
    elif display is not None and profile.get('thinking_enabled_by_default', False):
        # These models think without a `thinking` field, so choosing what they return takes the adaptive block
        # they'd use anyway, as on the direct Anthropic API.
        existing['thinking'] = {'type': 'adaptive', 'display': display}


def _add_reasoning_effort_fields(
    existing: dict[str, Any],
    effort_map: dict[ThinkingLevel, str],
    thinking: ThinkingLevel | None,
    *,
    hide_reasoning: bool,
) -> None:
    """Translate unified `thinking` into `reasoning_effort`, and hide gpt-oss's reasoning when asked."""
    if thinking is not None and 'reasoning_effort' not in existing:
        existing['reasoning_effort'] = effort_map[thinking]
    # Any `include_reasoning` value drops the reasoning block from gpt-oss's response (`True` included),
    # so only `False` is sent.
    if hide_reasoning and 'include_reasoning' not in existing:
        existing['include_reasoning'] = False


def _add_grok_reasoning_fields(existing: dict[str, Any], thinking: ThinkingLevel, profile: ModelProfile) -> None:
    # `True` leaves the effort out where the profile records that the model's own default applies then
    # (Grok 4.7: `high`).
    if not (thinking is True and profile.get('grok_default_effort_omitted', False)):
        existing['reasoning'] = {'effort': _GROK_REASONING_EFFORT_MAP[thinking]}


def _openai_responses_reasoning(
    thinking: ThinkingLevel | None, thinking_summary: bool | None, profile: ModelProfile
) -> dict[str, str]:
    """Build the Responses API `reasoning` object GPT-5.6 and GPT-6 take on Converse."""
    reasoning: dict[str, str] = {}
    reasons_anyway = profile.get('thinking_always_enabled', False)
    if thinking is False and reasons_anyway:
        # GPT-6 Astra and GPT-6.1 Sol reject `effort='none'`, so they reason as little as they can.
        reasoning['effort'] = 'low'
    elif thinking == 'minimal':
        # GPT-5.6 and GPT-6 reject `effort='minimal'`, so it maps to the closest level they accept.
        reasoning['effort'] = 'low'
    elif thinking is not None:
        reasoning['effort'] = OPENAI_REASONING_EFFORT_MAP[thinking]
    if thinking_summary and (thinking is not False or reasons_anyway):
        # Converse returns the summary as `reasoningText`.
        reasoning['summary'] = 'auto'
    return reasoning


def _effective_thinking_type(
    model_settings: ModelSettings | None,
    model_request_parameters: ModelRequestParameters | None,
    profile: BedrockModelProfile,
) -> Literal['adaptive', 'enabled'] | None:
    """Resolve the thinking type used by the output-tool and tool-forcing guards.

    Explicit `bedrock_additional_model_requests_fields` take precedence over unified thinking,
    matching `_build_additional_model_request_fields`.
    """
    if model_settings and profile.get('bedrock_thinking_variant') == 'anthropic':
        additional_fields = model_settings.get('bedrock_additional_model_requests_fields')
        if additional_fields is not None and 'thinking' in additional_fields:
            thinking_config = additional_fields['thinking']
            if _utils.is_str_dict(thinking_config):
                thinking_type = thinking_config.get('type')
                if thinking_type in ('adaptive', 'enabled'):
                    return thinking_type
            return None

    if model_settings is not None and 'thinking' in model_settings:
        return _unified_thinking_type(model_settings['thinking'], profile)
    return _unified_thinking_type(
        model_request_parameters.thinking if model_request_parameters is not None else None, profile
    )


def _unified_thinking_type(
    unified_thinking: ThinkingLevel | None, profile: BedrockModelProfile
) -> Literal['adaptive', 'enabled'] | None:
    """The thinking type the unified `thinking` setting resolves to, or that a Claude model thinks with by default."""
    is_anthropic = profile.get('bedrock_thinking_variant') == 'anthropic'
    if unified_thinking:
        return 'adaptive' if is_anthropic and profile.get('bedrock_supports_adaptive_thinking', False) else 'enabled'
    # Claude models that think by default keep thinking without a setting, and those that can't turn it off
    # still think at their lowest effort with `thinking=False`, as on the direct Anthropic API.
    if (
        is_anthropic
        and (unified_thinking is None or profile.get('thinking_always_enabled', False))
        and profile.get('thinking_enabled_by_default', False)
    ):
        return 'adaptive'
    return None


def _thinking_rejects_tool_forcing(
    thinking_type: Literal['adaptive', 'enabled'] | None, profile: BedrockModelProfile
) -> bool:
    """Whether this request's thinking rejects the forced tool choice Tool Output relies on.

    Extended thinking and thinking on the non-Anthropic variants do, except two. xAI Grok always reasons, and Converse
    accepts a forced `toolChoice` with Grok 4.6 while it reasons (Grok 4.7 is assumed to match). OpenAI GPT-5.6, GPT-6,
    GPT-6.1 and GPT-6.2 accept output tools while they think, forced where their profile enables forcing. Z.AI GLM is
    not exempt: Converse accepts a forced `toolChoice` while it reasons, but GLM often answers in text instead.
    """
    return thinking_type == 'enabled' and profile.get('bedrock_thinking_variant') not in ('xai', 'openai_responses')


def _thinking_rejects_output_tools(
    thinking_type: Literal['adaptive', 'enabled'] | None, profile: BedrockModelProfile
) -> bool:
    """Whether this request's thinking rules out an explicit Tool Output on a non-Anthropic variant.

    Z.AI GLM is the exception: Converse accepts its output tools while it reasons, so only its default output mode
    falls back. An explicit `ToolOutput` is offered with `toolChoice: auto`, as forcing is off while thinking, and
    relies on output retries when GLM answers in text instead.
    """
    if profile.get('bedrock_thinking_variant') in (None, 'anthropic', 'zai', 'zai_effort'):
        return False
    return _thinking_rejects_tool_forcing(thinking_type, profile)


def _support_tool_forcing(
    model_name: str,
    profile: BedrockModelProfile,
    model_settings: BedrockModelSettings | None,
    model_request_parameters: ModelRequestParameters,
) -> bool:
    """Whether to send a forced `toolChoice`, raising `UserError` if explicitly requested but unavailable.

    On top of the profile's forcing flags, extended thinking rejects a forced tool choice, and adaptive thinking
    accepts it but answers without thinking, so only an explicit forcing `tool_choice` is sent then.
    """
    thinking_type = _effective_thinking_type(model_settings, model_request_parameters, profile)
    if profile.get('bedrock_supports_tool_choice', False):
        unavailable_reason = tool_forcing_unavailable_reason(
            profile, thinking=thinking_type is not None, thinking_remedy='Disable thinking with `thinking=False`'
        )
    else:
        unavailable_reason = FORCING_UNSUPPORTED_REASON
    if unavailable_reason is None and _thinking_rejects_tool_forcing(thinking_type, profile):
        if profile.get('bedrock_thinking_variant') != 'anthropic':
            unavailable_reason = (
                "Bedrock doesn't support forcing tool use with thinking enabled for this model. "
                "Disable thinking or use `tool_choice='auto'`."
            )
        else:
            unavailable_reason = (
                "Extended thinking doesn't support forcing tool use. Disable thinking or use `tool_choice='auto'`."
            )
            if profile.get('bedrock_supports_adaptive_thinking', False):
                unavailable_reason += f' Alternatively, `{_ADAPTIVE_THINKING_SETTING}` supports forcing.'
    return support_tool_forcing(
        model_name,
        model_settings,
        unavailable_reason,
        disables_thinking=thinking_type == 'adaptive' and profile.get('forced_tool_choice_disables_thinking', False),
    )


def _has_tool_blocks(bedrock_messages: Sequence[MessageUnionTypeDef]) -> bool:
    """Whether any message has a `toolUse` or `toolResult` block, which Converse only accepts with a `toolConfig`."""
    return any(
        'toolUse' in block or 'toolResult' in block for message in bedrock_messages for block in message['content']
    )


def _raise_earlier_cache_ttls(
    system_prompt: list[SystemContentBlockTypeDef],
    bedrock_messages: list[MessageUnionTypeDef],
    tools: list[ToolTypeDef],
) -> None:
    """Raise each cache point's TTL to the longest TTL of a cache point after it, as Bedrock requires.

    Bedrock processes cache points in `tools`, then `system`, then `messages` order: "Cache entries with longer TTL must
    appear before shorter TTLs" (https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html).
    """
    blocks: list[object] = [*tools, *system_prompt]
    for message in bedrock_messages:
        blocks.extend(message.get('content', []))
    carriers = [block for block in blocks if _utils.is_str_dict(block) and 'cachePoint' in block]
    ttls: list[Literal['5m', '1h']] = [carrier['cachePoint'].get('ttl', '5m') for carrier in carriers]
    for carrier, ttl, raised_ttl in zip(carriers, ttls, raise_earlier_cache_ttls(ttls), strict=True):
        if raised_ttl != ttl:
            carrier['cachePoint'] = {**carrier['cachePoint'], 'ttl': raised_ttl}
