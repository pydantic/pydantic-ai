from __future__ import annotations as _annotations

import base64
import json
import re
import warnings
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Generator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, assert_never, cast, get_args, overload
from uuid import UUID, uuid4

import httpx2

from .. import UnexpectedModelBehavior, _model_errors, _utils, usage
from .._context_size import mark_context_input_tokens
from .._file_input import files_outside_media_types
from .._gateway_cost import fill_gateway_header_cost, gateway_reported_cost
from .._run_context import RunContext
from ..computer_use import COMPUTER_KIND, ComputerCallPart
from ..exceptions import (
    ModelAPIError,
    ModelEmptyResponseError,
    ModelHTTPError,
    UserError,
)
from ..messages import (
    ERROR_OUTCOMES,
    BinaryContent,
    CachePoint,
    Citation,
    CitationSource,
    CompactionPart,
    ContentCitationAnchor,
    DocumentCitationSource,
    FilePart,
    FileUrl,
    FinishReason,
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelMessage,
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
    _StatelessArtifactPredicate,  # pyright: ignore[reportPrivateUsage]
    _tool_result_provenance_tags,  # pyright: ignore[reportPrivateUsage]
)
from ..native_tools import (
    SUPPORTED_NATIVE_TOOLS,
    AbstractNativeTool,
    CodeExecutionTool,
    ComputerTool,
    FileSearchTool,
    ImageGenerationTool,
    MCPServerTool,
    WebFetchTool,
    WebSearchTool,
)
from ..output import OutputObjectDefinition
from ..profiles import ModelProfile, ModelProfileSpec, merge_profile
from ..profiles.google import (
    GoogleModelProfile,
    _with_google_cloud_media_types,  # pyright: ignore[reportPrivateUsage]
)
from ..providers import Provider, infer_provider
from ..settings import ModelSettings, ServiceTier, ThinkingEffort, ToolChoiceScalar
from ..tools import ToolDefinition
from . import (
    Model,
    ModelRequestParameters,
    StreamedResponse,
    _download_item,  # pyright: ignore[reportPrivateUsage]
    _google_common,
    _sendable_request_parts,  # pyright: ignore[reportPrivateUsage]
    _suggest_known_model_id_from_provider_error,  # pyright: ignore[reportPrivateUsage]
    _unconverted_speech_part_error,  # pyright: ignore[reportPrivateUsage]
    _unprepared_part_error,  # pyright: ignore[reportPrivateUsage]
    _UnpreparedPart,  # pyright: ignore[reportPrivateUsage]
    _unprojected_instruction_delta_error,  # pyright: ignore[reportPrivateUsage]
    check_allow_model_requests,
    get_user_agent,
)
from ._decode_errors import MapStreamDecodeErrors, map_decode_errors
from ._tool_choice import ResolvedToolChoice, resolve_tool_choice
from ._transport_errors import transport_error_message

try:
    from google.genai import Client, errors
    from google.genai.types import (
        Blob,
        BlobDict,
        Candidate,
        CodeExecutionResult,
        CodeExecutionResultDict,
        ContentDict,
        ContentUnionDict,
        CountTokensConfigDict,
        ExecutableCode,
        ExecutableCodeDict,
        FileDataDict,
        FileSearchDict,
        FinishReason as GoogleFinishReason,
        FunctionCall,
        FunctionCallDict,
        FunctionCallingConfigDict,
        FunctionCallingConfigMode,
        FunctionDeclarationDict,
        FunctionResponseBlobDict,
        FunctionResponseDict,
        FunctionResponseFileDataDict,
        FunctionResponsePartDict,
        GenerateContentConfigDict,
        GenerateContentResponse,
        GenerationConfigDict,
        GoogleSearchDict,
        GroundingChunk,
        GroundingMetadata,
        GroundingSupport,
        HttpOptionsDict,
        HttpRetryOptions,
        ImageConfigDict,
        MediaResolution,
        Modality,
        ModalityTokenCount,
        ModelArmorConfigDict,
        Part,
        PartDict,
        PartialArg,
        SafetySettingDict,
        Segment,
        ServiceTier as _GoogleSDKServiceTier,
        ThinkingConfigDict,
        ToolCall,
        ToolCodeExecutionDict,
        ToolConfigDict,
        ToolDict,
        ToolListUnionDict,
        ToolResponse,
        ToolType,
        UrlContextDict,
        UrlContextMetadata,
        VideoMetadataDict,
    )
except ImportError as _import_error:
    raise ImportError(
        'Please install `google-genai` to use the Google model, '
        'you can use the `google` optional group — `pip install "pydantic-ai-slim[google]"`'
    ) from _import_error

from . import _google_computer

if TYPE_CHECKING:
    from .batch import Batch, BatchRequest, BatchResult, BatchResultStatus, EncodedBatchRequest


_FILE_SEARCH_QUERY_PATTERN = re.compile(r'file_search\.query\(query=(["\'])((?:\\.|(?!\1)[^\\])*)\1\)')

_MEDIA_PROCESSING_TOOL_NAME = 'media_processing'
_TOOL_TYPE_TO_NATIVE_TOOL_NAME: dict[ToolType, str] = {
    ToolType.GOOGLE_SEARCH_WEB: WebSearchTool.kind,
    ToolType.URL_CONTEXT: WebFetchTool.kind,
    ToolType.FILE_SEARCH: FileSearchTool.kind,
}

_NATIVE_TOOL_NAME_TO_TOOL_TYPE: dict[str, ToolType] = {v: k for k, v in _TOOL_TYPE_TO_NATIVE_TOOL_NAME.items()}

LatestGoogleModelNames = Literal[
    'gemini-4-carbon',
    'gemini-4-argon',
    'gemini-4-hydrogen',
    'gemini-4-neon',
    'gemini-3.1-pro-preview',
    'gemini-3.8-flash',
    'gemini-3.5-flash-lite',
    'gemini-3.1-flash-lite',
    'gemini-3-pro-image',
    'gemini-3.1-flash-image',
    'gemini-3.1-flash-lite-image',
    'gemini-nano-banana-2.1',
    'gemini-nano-banana-3',
]
"""Latest Gemini models: per line, the newest model of the newest generation and of the previous one."""

GoogleModelName = str | LatestGoogleModelNames
"""Possible Gemini model names.

The `Literal` lists the models to pick from, for autocomplete. Any other model id the API accepts works too,
as a `str`.
See [the Gemini API docs](https://ai.google.dev/gemini-api/docs/models/gemini#model-variations) for a full list.
"""

# Keyed by enum value rather than member: `google.genai`'s `FinishReason` grows members dynamically
# at parse time for values its installed version doesn't know statically (e.g. `MODEL_ARMOR`),
# so member-keyed lookups silently miss them.
_FINISH_REASON_MAP: dict[str, FinishReason | None] = {
    GoogleFinishReason.FINISH_REASON_UNSPECIFIED.value: None,
    GoogleFinishReason.STOP.value: 'stop',
    GoogleFinishReason.MAX_TOKENS.value: 'length',
    # Long decode: the per-request output cap was reached with budget left. google-genai continues such a response in
    # another request, so this only shows when it couldn't (no continuation token).
    GoogleFinishReason.CONTINUATION.value: 'length',
    GoogleFinishReason.SAFETY.value: 'content_filter',
    GoogleFinishReason.RECITATION.value: 'content_filter',
    GoogleFinishReason.LANGUAGE.value: 'error',
    GoogleFinishReason.OTHER.value: None,
    GoogleFinishReason.BLOCKLIST.value: 'content_filter',
    GoogleFinishReason.PROHIBITED_CONTENT.value: 'content_filter',
    GoogleFinishReason.SPII.value: 'content_filter',
    GoogleFinishReason.MALFORMED_FUNCTION_CALL.value: 'error',
    GoogleFinishReason.IMAGE_SAFETY.value: 'content_filter',
    GoogleFinishReason.UNEXPECTED_TOOL_CALL.value: 'error',
    GoogleFinishReason.TOO_MANY_TOOL_CALLS.value: 'error',
    GoogleFinishReason.IMAGE_PROHIBITED_CONTENT.value: 'content_filter',
    GoogleFinishReason.NO_IMAGE.value: 'error',
    GoogleFinishReason.IMAGE_RECITATION.value: 'content_filter',
    GoogleFinishReason.IMAGE_OTHER.value: None,
    # Keyed by string: google-genai lists `MALFORMED_RESPONSE` from 3.0 and the rest from 3.3. Per the SDK, only Google
    # Cloud sends `MODEL_ARMOR`, and only the Gemini API the last three.
    'MODEL_ARMOR': 'content_filter',
    'MALFORMED_RESPONSE': 'error',
    'MISSING_THOUGHT_SIGNATURE': 'error',
    'ESCALATION': 'content_filter',
    'PUP_LIMITED_DISABLED': 'content_filter',
}

_GOOGLE_IMAGE_SIZE = Literal['512', '1K', '2K', '4K', '8K']
_GOOGLE_IMAGE_SIZES: tuple[_GOOGLE_IMAGE_SIZE, ...] = get_args(_GOOGLE_IMAGE_SIZE)

_GOOGLE_IMAGE_OUTPUT_FORMAT = Literal['png', 'jpeg', 'webp']
_GOOGLE_IMAGE_OUTPUT_FORMATS: tuple[_GOOGLE_IMAGE_OUTPUT_FORMAT, ...] = get_args(_GOOGLE_IMAGE_OUTPUT_FORMAT)


# Accept both the current name (`google-cloud` / `google`) and the pre-v2 names
# (`google-vertex` / `google-gla`) so history captured against the old provider name
# still routes correctly through the new model class.
_GOOGLE_CLOUD_PROVIDER_NAMES: frozenset[str] = frozenset({'google-cloud', 'google-vertex'})
_GEMINI_API_PROVIDER_NAMES: frozenset[str] = frozenset({'google', 'google-gla'})


GoogleCloudServiceTier = Literal[
    'pt_then_on_demand',
    'pt_only',
    'pt_then_flex',
    'pt_then_priority',
    'on_demand',
    'flex_only',
    'priority_only',
]
"""Values for the `google_cloud_service_tier` field on [`GoogleModelSettings`][pydantic_ai.models.google.GoogleModelSettings].

Controls Google Cloud HTTP headers for [Provisioned Throughput](https://cloud.google.com/vertex-ai/generative-ai/docs/provisioned-throughput/use-provisioned-throughput)
(PT), [Flex PayGo](https://cloud.google.com/vertex-ai/generative-ai/docs/flex-paygo), and [Priority PayGo](https://cloud.google.com/vertex-ai/generative-ai/docs/priority-paygo).

- `'pt_then_on_demand'` (**default**): PT when quota allows, then standard on-demand spillover. No headers sent.
- `'pt_only'`: PT only (`X-Vertex-AI-LLM-Request-Type: dedicated`). No on-demand spillover; returns 429 when over quota.
- `'pt_then_flex'`: PT when quota allows, then [Flex PayGo](https://cloud.google.com/vertex-ai/generative-ai/docs/flex-paygo) spillover (`X-Vertex-AI-LLM-Shared-Request-Type: flex`).
- `'pt_then_priority'`: PT when quota allows, then [Priority PayGo](https://cloud.google.com/vertex-ai/generative-ai/docs/priority-paygo) spillover (`X-Vertex-AI-LLM-Shared-Request-Type: priority`).
- `'on_demand'`: Standard on-demand only (`X-Vertex-AI-LLM-Request-Type: shared`). Bypasses PT for this request.
- `'flex_only'`: [Flex PayGo](https://cloud.google.com/vertex-ai/generative-ai/docs/flex-paygo) only (`X-Vertex-AI-LLM-Request-Type: shared` and `X-Vertex-AI-LLM-Shared-Request-Type: flex`). Bypasses PT.
- `'priority_only'`: [Priority PayGo](https://cloud.google.com/vertex-ai/generative-ai/docs/priority-paygo) only (`X-Vertex-AI-LLM-Request-Type: shared` and `X-Vertex-AI-LLM-Shared-Request-Type: priority`). Bypasses PT.

Not every model or region supports every value; see the linked Google docs.
"""


class GoogleModelSettings(ModelSettings, total=False):
    """Settings used for a Gemini model request."""

    # ALL FIELDS MUST BE `google_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    google_safety_settings: list[SafetySettingDict]
    """The safety settings to use for the model.

    See <https://ai.google.dev/gemini-api/docs/safety-settings> for more information.
    """

    google_thinking_config: ThinkingConfigDict
    """The thinking configuration to use for the model.

    See <https://ai.google.dev/gemini-api/docs/thinking> for more information.
    """

    google_labels: dict[str, str]
    """User-defined metadata attached to the request.

    On Vertex AI, labels break down billed charges; see the [Vertex AI docs](https://cloud.google.com/vertex-ai/generative-ai/docs/multimodal/add-labels-to-api-calls).
    The Gemini API accepts them from `google-genai` 2.26.0; earlier versions raise `ValueError` before sending the request.
    See the [Gemini API reference](https://ai.google.dev/api/generate-content) for label requirements.
    """

    google_video_resolution: MediaResolution
    """The video resolution to use for the model.

    See <https://ai.google.dev/api/generate-content#MediaResolution> for more information.
    """

    google_cached_content: str
    """The name of the cached content to use for the model.

    When set, `system_instruction`, `tools`, and `tool_config` are omitted from
    the outgoing request — the cached content resource owns those fields, and
    both the Gemini API and Vertex AI reject requests that supply them
    alongside `cached_content` (`400 INVALID_ARGUMENT`: "Tool config, tools and
    system instruction should not be set in the request when using cached
    content."). Any tools registered on the agent and any system prompt are
    therefore ignored on requests that go through the cache; a `UserWarning`
    is emitted whenever stripping actually drops a field so the mismatch is
    discoverable.

    See <https://ai.google.dev/gemini-api/docs/caching> for more information.
    """

    google_logprobs: bool
    """Include log probabilities in the response.

    See <https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/content-generation-parameters#log-probabilities-output-tokens> for more information.

    Note: Only supported for Vertex AI and non-streaming requests.

    These will be included in `ModelResponse.provider_details['logprobs']`.
    """

    google_top_logprobs: int
    """Include log probabilities of the top n tokens in the response.

    See <https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/content-generation-parameters#log-probabilities-output-tokens> for more information.

    Note: Only supported for Vertex AI and non-streaming requests.

    These will be included in `ModelResponse.provider_details['logprobs']`.
    """

    google_cloud_service_tier: GoogleCloudServiceTier
    """The service tier to use for the model request when using Google Cloud.

    Controls routing for Provisioned Throughput, Flex PayGo, and Priority PayGo
    (e.g., `'pt_only'`, `'flex_only'`, `'priority_only'`).

    See [`GoogleCloudServiceTier`][pydantic_ai.models.google.GoogleCloudServiceTier] for all values,
    headers sent, and links to Google docs.
    """

    google_model_armor_config: ModelArmorConfigDict
    """Model Armor configuration for screening prompts and responses. Only supported by the Vertex AI API.

    Specifies the Model Armor templates to use for sanitizing user prompts and model responses.
    Both fields are optional — omit either to skip screening for that direction.

    Mutually exclusive with `google_safety_settings`: Vertex AI rejects a request that sets both,
    since Model Armor replaces the built-in safety filters for that request.

    Note: Model Armor screening — both prompt and response — is only applied for non-streaming
    requests. Google's API ignores `modelArmorConfig` for streaming requests (`streamGenerateContent`).

    See the [Model Armor docs](https://cloud.google.com/security-command-center/docs/model-armor-overview) for use cases and limitations.
    """


def _warn_on_cached_content_strips(
    cached_content: str | None,
    system_instruction: ContentDict | None,
    tools: list[ToolDict] | None,
) -> None:
    """Emit a `UserWarning` when `google_cached_content` would strip a field that the caller populated."""
    if not cached_content:
        return
    dropped: list[str] = []
    if system_instruction is not None:
        dropped.append('system_instruction')
    if tools is not None:
        dropped.extend(('tools', 'tool_config'))
    if dropped:
        names = ', '.join(f'`{n}`' for n in dropped)
        warnings.warn(
            f'`google_cached_content` is set; the cached content resource owns '
            f'{names}, so these fields are stripped from the outgoing request '
            f'and any agent instructions or registered tools are ignored. '
            f'See https://ai.google.dev/gemini-api/docs/caching.',
            UserWarning,
            stacklevel=3,
        )


_GlaServiceTier = Literal['standard', 'flex', 'priority']
_TOP_LEVEL_TO_GLA_SERVICE_TIER: dict[ServiceTier, _GlaServiceTier] = {
    'default': 'standard',
    'flex': 'flex',
    'priority': 'priority',
}


def _resolve_gla_service_tier(model_settings: GoogleModelSettings) -> _GlaServiceTier | None:
    """Resolve the value to send as `service_tier` on a Gemini API (GLA) request.

    Maps the top-level `service_tier` (`'default'` → `'standard'`, `'flex'`/`'priority'`
    pass through, `'auto'` is dropped so the server picks the default).
    """
    if unified := model_settings.get('service_tier'):
        return _TOP_LEVEL_TO_GLA_SERVICE_TIER.get(unified)
    return None


# Mapping from cross-provider `ServiceTier` to the safe Google Cloud equivalent, used when the top-level
# `service_tier` is the only signal available. `'flex'` / `'priority'` always pick the PT-with-spillover
# variant (never `*_only`) so PT customers keep using their reserved capacity first; users who want to
# bypass PT must set `google_cloud_service_tier` explicitly.
_TOP_LEVEL_TO_GOOGLE_CLOUD_SERVICE_TIER: dict[ServiceTier, GoogleCloudServiceTier] = {
    'auto': 'pt_then_on_demand',
    'default': 'pt_then_on_demand',
    'flex': 'pt_then_flex',
    'priority': 'pt_then_priority',
}


def _resolve_google_cloud_service_tier(model_settings: GoogleModelSettings) -> GoogleCloudServiceTier:
    """Resolve the Google Cloud tier to use for this request.

    Per-provider `google_cloud_service_tier` wins, then the top-level `service_tier` mapped via
    [`_TOP_LEVEL_TO_GOOGLE_CLOUD_SERVICE_TIER`][]. Defaults to `'pt_then_on_demand'` so Google
    Cloud's built-in PT-with-spillover behavior is the baseline.
    """
    if tier := model_settings.get('google_cloud_service_tier'):
        return tier
    if top_level := model_settings.get('service_tier'):
        return _TOP_LEVEL_TO_GOOGLE_CLOUD_SERVICE_TIER[top_level]
    return 'pt_then_on_demand'


def _map_api_error(
    e: errors.APIError | httpx2.TransportError | httpx2.HTTPStatusError,
    model_name: str,
    model_id_namespace: str = 'google',
) -> ModelAPIError:
    """Map a `google.genai` API error or a transport failure to the pydantic-ai exception to raise in its place."""
    if isinstance(e, httpx2.HTTPStatusError):
        # A retrying transport raises this for a status it gave up on, and `google.genai` lets it through unwrapped.
        body, status, message = _model_errors.google_transport_error_fields(e.response)
        return _http_error(
            model_name,
            model_id_namespace,
            status_code=e.response.status_code,
            status=status,
            message=message,
            body=body,
            headers=dict(e.response.headers),
        )
    if isinstance(e, httpx2.TransportError):
        # `google.genai` doesn't wrap connection errors and timeouts in its own exceptions.
        timeout = isinstance(e, httpx2.TimeoutException)
        return _model_errors.connection_error(model_name, transport_error_message(e), e, timeout=timeout)
    if (status_code := e.code) >= 400:
        headers = dict(e.response.headers) if e.response is not None else None  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
        # An error chunk inside a stream comes with the stream's own 200 response; its `code` is the error's status.
        response_status = getattr(e.response, 'status_code', None)  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
        return _http_error(
            model_name,
            model_id_namespace,
            status_code=status_code,
            status=e.status if isinstance(e.status, str) else None,
            message=e.message,
            body=cast(Any, e.details),  # pyright: ignore[reportUnknownMemberType]
            headers=headers,
            in_stream=isinstance(response_status, int) and response_status < 400,
        )
    return ModelAPIError(model_name=model_name, message=str(e))


def _http_error(
    model_name: str,
    model_id_namespace: str,
    *,
    status_code: int,
    status: str | None,
    message: str | None,
    body: object,
    headers: dict[str, str] | None = None,
    in_stream: bool = False,
) -> ModelHTTPError:
    """The error for a Gemini API error response with `body`, which a batch also reports for a failed request."""
    suggested_model_id = None
    if status == 'NOT_FOUND' and isinstance(message, str) and message.startswith(f'models/{model_name} is not found '):
        suggested_model_id = _suggest_known_model_id_from_provider_error(model_id_namespace, model_name)
    hint = None
    # The Gemini API rejects a model it serves only through Interactions, like `gemini-omni-1.1-flash`, with
    # `400 INVALID_ARGUMENT`: "This model only supports Interactions API." (verified live 2026-11-26).
    if (
        status == 'INVALID_ARGUMENT'
        and isinstance(message, str)
        and 'only supports interactions api' in message.lower()
    ):
        # No `google-interactions:` prefix: it uses the Gemini API, and this function can't tell the client's transport.
        hint = 'Use `GoogleInteractionsModel` for this model.'
    return _model_errors.google_status_error(
        model_name,
        status_code=status_code,
        status=status,
        message=message,
        body=body,
        headers=headers,
        suggested_model_id=suggested_model_id,
        hint=hint,
        in_stream=in_stream,
    )


@contextmanager
def _map_api_errors(model_name: str, model_id_namespace: str) -> Generator[None]:
    try:
        yield
    except (errors.APIError, httpx2.TransportError, httpx2.HTTPStatusError) as e:
        raise _map_api_error(e, model_name, model_id_namespace) from e


def _google_cloud_service_tier_headers(service_tier: GoogleCloudServiceTier) -> dict[str, str]:
    """HTTP headers for Google Cloud Provisioned Throughput, Flex PayGo, and Priority PayGo routing."""
    if service_tier == 'pt_then_on_demand':
        return {}
    if service_tier == 'pt_only':
        return {'X-Vertex-AI-LLM-Request-Type': 'dedicated'}
    if service_tier == 'on_demand':
        return {'X-Vertex-AI-LLM-Request-Type': 'shared'}
    if service_tier == 'pt_then_flex':
        return {'X-Vertex-AI-LLM-Shared-Request-Type': 'flex'}
    if service_tier == 'pt_then_priority':
        return {'X-Vertex-AI-LLM-Shared-Request-Type': 'priority'}
    if service_tier == 'flex_only':
        return {
            'X-Vertex-AI-LLM-Request-Type': 'shared',
            'X-Vertex-AI-LLM-Shared-Request-Type': 'flex',
        }
    if service_tier == 'priority_only':
        return {
            'X-Vertex-AI-LLM-Request-Type': 'shared',
            'X-Vertex-AI-LLM-Shared-Request-Type': 'priority',
        }
    assert_never(service_tier)  # pragma: no cover


def _move_caller_user_agent(headers: dict[str, str], client_headers: Mapping[str, str]) -> bool:
    """Move a user-agent the caller set in `headers`, in any spelling, to where it replaces the client's.

    The SDK merges per-request headers into the client's by exact name, and adds its label only to a lowercase
    `user-agent`. So the caller's value, with several spellings joined into one, goes under `user-agent`, the one
    line on a client that has no other spelling, and under each other spelling the client has (only before
    google-genai 3.4, which folds every spelling into `user-agent`). aiohttp folds those into the last one, the SDK's
    `user-agent`.

    The value is stripped because h11 rejects surrounding whitespace, and only the `user-agent` line gets the SDK's
    label in front of it. An empty value sends the client's `user-agent` without our label instead, because the SDK
    would prefix its label to it and leave a trailing space.

    Returns whether the caller set one.
    """
    caller_user_agents = [headers.pop(name) for name in [*headers] if name.lower() == 'user-agent']
    if not caller_user_agents:
        return False
    user_agent = ' '.join(filter(None, caller_user_agents)).strip()
    client_names = [name for name in client_headers if name != 'user-agent' and name.lower() == 'user-agent']
    headers.update(dict.fromkeys(client_names, user_agent))
    headers['user-agent'] = user_agent or client_headers.get('user-agent', '').removesuffix(f' {get_user_agent()}')
    return True


def _request_http_options(client: Client, model_settings: ModelSettings, headers: dict[str, str]) -> HttpOptionsDict:
    """The per-request HTTP options for `client`: headers, plus the `timeout` and `max_retries` settings."""
    # The SDK sends the client's timeout, which the provider pins to the HTTP client's read timeout, as
    # `X-Server-Timeout`, and leaves a header already set in this exact spelling alone.
    _google_common.set_server_timeout(headers, client._api_client._http_options.timeout)  # pyright: ignore[reportPrivateUsage]
    # With no user-agent from the caller, our per-request `user-agent` replaces the client's own, so carry over
    # a value the user set on a client they built, and add ours unless the client has it.
    client_headers = client._api_client._http_options.headers or {}  # pyright: ignore[reportPrivateUsage]
    client_user_agent = client_headers.get('user-agent', '')
    if not _move_caller_user_agent(headers, client_headers) and get_user_agent() not in client_user_agent:
        headers['user-agent'] = f'{client_user_agent} {get_user_agent()}'.strip()
    http_options: HttpOptionsDict = {'headers': headers}
    if (api_version := _google_common.caller_api_version(client)) is not None:
        http_options['api_version'] = api_version
    if (timeout := model_settings.get('timeout')) is not None:
        if isinstance(timeout, int | float):
            http_options['timeout'] = int(1000 * timeout)
        else:
            raise UserError('Google does not support setting ModelSettings.timeout to a httpx.Timeout')
    if (max_retries := model_settings.get('max_retries')) is not None:
        # Per-request `retry_options` replace the client's outright, so carry over everything but the count.
        client_retry_options = (
            client._api_client._http_options.retry_options  # pyright: ignore[reportPrivateUsage]
            or HttpRetryOptions()
        )
        http_options['retry_options'] = {
            'attempts': max_retries + 1,
            'initial_delay': client_retry_options.initial_delay,
            'max_delay': client_retry_options.max_delay,
            'exp_base': client_retry_options.exp_base,
            'jitter': client_retry_options.jitter,
            'http_status_codes': client_retry_options.http_status_codes,
        }
    return http_options


_GEMINI_2_5_PRO_MIN_THINKING_BUDGET = 128
"""The smallest `thinking_budget` Gemini 2.5 Pro accepts, as it can't turn thinking off.

See https://ai.google.dev/gemini-api/docs/thinking#set-budget.
"""


def _still_thinking(config: ThinkingConfigDict, thinking_summary: bool | None) -> ThinkingConfigDict:
    """A `thinking=False` config that leaves the model thinking, with thoughts only when `thinking_summary` asks."""
    if thinking_summary:
        config['include_thoughts'] = True
    return config


def _thinking_off_config(profile: GoogleModelProfile, thinking_summary: bool | None) -> ThinkingConfigDict:
    """The thinking config for unified `thinking=False`."""
    if not profile.get('google_supports_thinking_level', True):
        # Older model behaviour (e.g. Gemini 2.5) uses thinking_budget=0, which Gemini 2.5 Pro rejects
        # ("Budget 0 is invalid. This model only works in thinking mode."), so it gets its minimum budget.
        if profile.get('thinking_always_enabled', False):
            return _still_thinking(
                ThinkingConfigDict(thinking_budget=_GEMINI_2_5_PRO_MIN_THINKING_BUDGET), thinking_summary
            )
        return ThinkingConfigDict(thinking_budget=0)
    if profile.get('google_disables_thinking_with_zero_budget', False):
        return ThinkingConfigDict(thinking_budget=0)
    # Default Gemini 3+ behaviour represents `thinking=False` as its lowest supported thinking level.
    return _still_thinking(
        ThinkingConfigDict(thinking_level=cast(Any, _google_common.resolve_google_thinking_level('minimal', profile))),
        thinking_summary,
    )


def _batch_module():
    """The batch module, imported on first use.

    It relies on private `google-genai` converters, so an SDK release that moves one breaks only batch calls, not
    `GoogleModel` as a whole.
    """
    from . import _google_batch

    return _google_batch


@dataclass(init=False)
class GoogleModel(Model[Client]):
    """A model that uses Gemini via `generativelanguage.googleapis.com` API.

    This is implemented from scratch rather than using a dedicated SDK, good API documentation is
    available [here](https://ai.google.dev/api).

    Apart from `__init__`, all methods are private or match those of the base class.
    """

    unsupported_settings = frozenset({'extra_body', 'logit_bias', 'parallel_tool_calls'})
    # A tool's files that a tool result can't carry here go on the user channel, framed.
    _relocates_tool_files = True
    # The API takes a lookalike note ahead of a request's tool results.
    _lookalike_notes_precede_tool_results = True

    _model_name: GoogleModelName = field(repr=False)
    _provider: Provider[Client] = field(repr=False)

    def __init__(
        self,
        model_name: GoogleModelName,
        *,
        provider: Literal['google', 'google-cloud', 'gateway'] | Provider[Client] = 'google',
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ):
        """Initialize a Gemini model.

        Args:
            model_name: The name of the model to use.
            provider: The provider to use for authentication and API access. Can be either the string
                'google' (Gemini API) or 'google-cloud' (Google Cloud, formerly known as Vertex AI),
                or an instance of `Provider[google.genai.AsyncClient]`. Defaults to 'google'.
            profile: The model profile to use. Defaults to a profile picked by the provider based on the model name.
            settings: The model settings to use. Defaults to None.
        """
        self._model_name = model_name

        if isinstance(provider, str):
            provider = infer_provider('gateway/google-cloud' if provider == 'gateway' else provider)
        self._provider = provider

        super().__init__(settings=settings, profile=profile)

    @property
    def client(self) -> Client:
        return self._provider.client

    @property
    def base_url(self) -> str:
        return self._provider.base_url

    @property
    def model_name(self) -> GoogleModelName:
        """The model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The model provider."""
        return self._provider.name

    @property
    def _is_google_cloud(self) -> bool:
        """Whether requests go to Google Cloud (Vertex) rather than the Gemini Developer API.

        Derived from the client's transport rather than the provider name, because either provider
        accepts a pre-built `client=` and stores it as-is, so the two can disagree in both
        directions: a Vertex-backed client in `GoogleProvider` keeps `name` `'google'`, and a
        Gemini-API client in `GoogleCloudProvider` keeps `name` `'google-cloud'`. The name cannot be
        reconciled against the client instead — it is persisted in `ModelMessage.provider_name` and
        checked when replaying history, so changing it breaks replay of anything captured under the
        old name. `AnthropicModel` reads its transport off the client for the same reason.
        """
        return bool(self.client.vertexai)

    @property
    def _matching_provider_names(self) -> frozenset[str]:
        # The `UploadedFile.provider_name`s `_validate_uploaded_file` accepts. Files are stateful, so this stays a
        # name set rather than going through `accepts_stateless_artifacts`, which decides which thought signatures
        # and native tool parts are replayed.
        # Keyed on the transport, because the pre-v2 names this set exists to accept were themselves
        # transport-derived: `GoogleProvider.name` used to return `google-vertex`/`google-gla` off the
        # client. The union with `self.system` is load-bearing, not cosmetic — a Vertex-backed
        # `GoogleProvider` stamps `provider_name='google'`, which the Google Cloud set does not contain,
        # so without it this model would reject its own files.
        if self.system in _GOOGLE_CLOUD_PROVIDER_NAMES or self.system in _GEMINI_API_PROVIDER_NAMES:
            names = _GOOGLE_CLOUD_PROVIDER_NAMES if self._is_google_cloud else _GEMINI_API_PROVIDER_NAMES
            return names | {self.system}
        # A provider outside both families has no pre-v2 alias to accept, so it only matches itself.
        return frozenset({self.system})

    def _instance_profile_defaults(self, profile: ModelProfile) -> ModelProfile:
        """Set the profile defaults that follow the client's transport, before the user's `profile=` applies.

        Batch Mode is the Gemini API's: Google Cloud runs batch prediction jobs from Cloud Storage or BigQuery instead.

        `google_supports_computer_use` is turned off on Google Cloud, where Google's computer use tool is unverified. A
        user who has checked it there can turn it back on with `profile=`.

        The Gemini API rejects `presence_penalty` and `frequency_penalty` for every model (verified live 2026-11-04),
        while Google Cloud accepts them for the models `google_model_profile` says do. Google Cloud also reads more
        image and document media types than the Gemini API.
        On the Gemini API, `gemini-2.5-flash-lite` also gets `google_minimal_thinking_budget=512`, and `gemini-2.5-flash`
        gets `thinking_always_enabled`, so `thinking=False` sends the minimum `thinking_budget` that its reroute target
        accepts instead of 0.

        `deprecation` comes from the Gemini API's or Google Cloud's deprecation schedule, which date the same model
        differently.
        """
        profile = _google_common.with_deprecation(self._model_name, profile, google_cloud=self._is_google_cloud)
        if self._is_google_cloud:
            profile = merge_profile(
                profile, GoogleModelProfile(google_supports_batch_api=False, google_supports_computer_use=False)
            )
            return _with_google_cloud_media_types(profile)
        profile = merge_profile(
            profile, GoogleModelProfile(google_supports_batch_api=True, google_supports_penalties=False)
        )
        # Verified live 2026-11-23 against the Gemini API: `gemini-2.5-flash-lite` rejects a `thinking_budget` below 512
        # with `Please choose a value between 512 and 24576`, while `gemini-2.5-flash` accepts 128. Vertex documents the
        # same minimum but is not probed, so it keeps 128: https://github.com/pydantic/pydantic-ai/issues/14206
        if self._model_name == 'gemini-2.5-flash-lite':
            profile = merge_profile(profile, GoogleModelProfile(google_minimal_thinking_budget=512))
        # From 2026-12-01 the Gemini API routes `gemini-2.5-flash` to `gemini-3.5-flash-lite`
        # (https://aistudio.google.com/docs/deprecations), which rejects `thinking_budget=0` with `Request contains an
        # invalid argument` and accepts 128 (verified live 2026-11-24; `gemini-2.5-flash` accepts both). So, like
        # Gemini 2.5 Pro, `thinking=False` sends the minimum budget. Vertex AI isn't named in the reroute and keeps 0:
        # https://github.com/pydantic/pydantic-ai/issues/14032
        if self._model_name == 'gemini-2.5-flash':
            profile = merge_profile(profile, ModelProfile(thinking_always_enabled=True))
        return profile

    def _unsupported_settings(self) -> frozenset[str]:
        if self.profile.get('google_supports_penalties', True):
            return self.unsupported_settings
        return self.unsupported_settings | {'frequency_penalty', 'presence_penalty'}

    @cached_property
    def profile(self) -> GoogleModelProfile:
        """The model profile.

        When the client talks to the Gemini API, `gemini-3.1-flash-image` models default to
        `google_thinking_levels` of `MINIMAL` and `HIGH`, and `gemini-nano-banana-2.1` to `MINIMAL`, `MEDIUM` and
        `HIGH`; on Vertex AI they keep the default levels. `gemini-nano-banana-3` takes `MINIMAL`, `MEDIUM` and `HIGH`
        on both. A `google_thinking_levels` set by the provider or the `profile=` argument takes precedence.

        On Vertex AI, `gemini-3.1-pro-preview` can turn thinking off with `thinking_budget=0`, so it isn't
        marked always-on there and gets `google_disables_thinking_with_zero_budget`, unless the provider or
        the `profile=` argument already set that flag.

        `ImageGenerationTool` is only supported when `supports_image_output` is true, so a text model
        falls back to the local tool an `ImageGeneration` capability provides. Likewise, `ComputerTool` is only
        supported when `google_supports_computer_use` is true, so other models get a function tool.
        """
        profile: GoogleModelProfile = cast(GoogleModelProfile, super().profile)
        if not profile.get('supports_image_output', False):
            native_tools = profile.get('supported_native_tools', SUPPORTED_NATIVE_TOOLS) - {ImageGenerationTool}
            profile = {**profile, 'supported_native_tools': native_tools}
        if not profile.get('google_supports_computer_use', False):
            native_tools = profile.get('supported_native_tools', SUPPORTED_NATIVE_TOOLS) - {ComputerTool}
            profile = {**profile, 'supported_native_tools': native_tools}
        if profile.get('google_stream_function_call_arguments') and not self._is_google_cloud:
            # Vertex-only; the Gemini API rejects the option.
            profile = {**profile, 'google_stream_function_call_arguments': False}
        if not self._is_google_cloud:
            profile = _google_common.with_gemini_api_thinking_levels(self._model_name, profile)
        # Google documents Gemini 3 Pro as unable to turn thinking off, and the Gemini API 400s
        # `thinking_budget=0` for it, but Vertex (`global`) accepts it and returns no thoughts: verified live
        # 2026-10-23 on `gemini-3.1-pro-preview` and its `-customtools` variant, 8 of 8 reasoning prompts.
        if (
            self._model_name.startswith('gemini-3.1-pro-preview')
            and 'google_disables_thinking_with_zero_budget' not in profile
            and self._is_google_cloud
        ):
            return {**profile, 'google_disables_thinking_with_zero_budget': True, 'thinking_always_enabled': False}
        return profile

    @classmethod
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        """Return the set of native tool types this model can handle."""
        return frozenset(
            {WebSearchTool, CodeExecutionTool, FileSearchTool, WebFetchTool, ImageGenerationTool, ComputerTool}
        )

    def unsupported_native_tool_settings(self, native_tool: AbstractNativeTool) -> frozenset[str]:
        """Return all of `native_tool`'s restricting settings, as Gemini's native tools apply none of them."""
        return native_tool.restricting_settings

    def prepare_request(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> tuple[ModelSettings | None, ModelRequestParameters]:
        # Check before base validation so a text model points at an image model, not the generic error.
        if (
            not self.profile.get('supports_image_output', False)
            and any(
                isinstance(t, ImageGenerationTool) and not t.optional for t in model_request_parameters.native_tools
            )
            and not any(t.unless_native == 'image_generation' for t in model_request_parameters.function_tools)
        ):
            raise UserError(
                f'`ImageGenerationTool` is not supported by model {self.model_name!r}. '
                "Use a model with 'image' in the name, or `ImageGeneration(local=...)` for a local fallback."
            )
        self._reject_mcp_server_tools(model_request_parameters)
        # Count only native tools this model supports, including the settings set on them.
        # `Model.prepare_request` swaps an unsupported one for its local fallback, drops it when
        # optional, or rejects it, so it never reaches the wire beside output tools. A supported one
        # is sent even when optional.
        supported_native_tools = tuple(self.profile.get('supported_native_tools', SUPPORTED_NATIVE_TOOLS))
        sent_native_tools = [
            t
            for t in model_request_parameters.native_tools
            if isinstance(t, supported_native_tools) and not self.unsupported_native_tool_settings(t)
        ]
        if (
            sent_native_tools
            and model_request_parameters.output_tools
            and not self.profile.get('google_supports_tool_combination', False)
        ):
            # Pre-Gemini-3 models reject `output_tools + native_tools` together. Force prompted
            # output (the only mode that doesn't add a tool to the request); raise if the caller
            # explicitly asked for tool/native output.
            model_request_parameters = model_request_parameters.with_default_output_mode('prompted')
            if model_request_parameters.output_mode != 'prompted':
                raise UserError(
                    'This model does not support output tools and built-in tools at the same time. '
                    'Use `output_type=PromptedOutput(...)` instead.'
                )
        return super().prepare_request(model_settings, model_request_parameters)

    def _reject_mcp_server_tools(self, params: ModelRequestParameters) -> None:
        """Point a remote MCP server at the Interactions API, which serves it, before base validation rejects it."""
        if _google_common.rejects_native_tool(self, params, MCPServerTool):
            # The `google-interactions:` prefix uses the Gemini API, so a Google Cloud model isn't pointed at it.
            prefix = '' if self._is_google_cloud else ', with the `google-interactions:` prefix,'
            raise UserError(
                f'`MCPServerTool` is not supported by `GoogleModel`. Use `GoogleInteractionsModel`{prefix} '
                'or `MCP(local=True)` for a local fallback.'
            )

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
        model_settings = cast(GoogleModelSettings, model_settings or {})
        response = await self._generate_content(messages, False, model_settings, model_request_parameters)
        return self._process_response(response, model_request_parameters, messages)

    @property
    def batch_max_requests(self) -> int | None:
        return _batch_module().MAX_BATCH_REQUESTS if self.profile.get('google_supports_batch_api', False) else None

    @property
    def batch_max_bytes(self) -> int | None:
        return None if self.batch_max_requests is None else _batch_module().MAX_BATCH_BYTES

    def _no_batch_api_message(self) -> str:
        if not self._is_google_cloud:
            return super()._no_batch_api_message()
        return (
            f'`GoogleModel` {self.model_name!r} has no batch API on Google Cloud, whose batch prediction jobs read '
            'from Cloud Storage or BigQuery: batch it through the Gemini API, with the `google:` provider.'
        )

    def batch_request_size(self, request: EncodedBatchRequest) -> int:
        return _batch_module().request_size(request)

    def _batch_credential(self) -> str:
        return _batch_module().batch_credential(self)

    def _batch_unlisted_status(self, batch: Batch) -> BatchResultStatus | None:
        return _batch_module().unlisted_status(batch)

    async def batch_encode(self, request: BatchRequest) -> EncodedBatchRequest:
        return await _batch_module().batch_encode(self, request)

    async def batch_create(self, requests: Sequence[EncodedBatchRequest]) -> Batch:
        with _map_api_errors(self.model_name, self._provider.model_id_namespace):
            return await _batch_module().batch_create(self, requests)

    async def batch_status(self, batch: Batch) -> Batch:
        with _map_api_errors(self.model_name, self._provider.model_id_namespace):
            return await _batch_module().batch_status(self, batch)

    async def batch_results(self, batch: Batch) -> list[BatchResult]:
        with _map_api_errors(self.model_name, self._provider.model_id_namespace):
            return await _batch_module().batch_results(self, batch)

    async def batch_cancel(self, batch: Batch) -> Batch:
        with _map_api_errors(self.model_name, self._provider.model_id_namespace):
            return await _batch_module().batch_cancel(self, batch)

    def batch_decode(self, result: BatchResult, request: BatchRequest) -> ModelResponse:
        return _batch_module().batch_decode(self, result, request)

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> usage.RequestUsage:
        check_allow_model_requests()
        model_settings, model_request_parameters = self.prepare_request(
            model_settings,
            model_request_parameters,
        )
        model_settings = cast(GoogleModelSettings, model_settings or {})
        contents, generation_config = await self._build_content_and_config(
            messages, model_settings, model_request_parameters
        )

        # Annoyingly, the type of `GenerateContentConfigDict.get` is "partially `Unknown`" because `response_schema` includes `typing._UnionGenericAlias`,
        # so without this we'd need `pyright: ignore[reportUnknownMemberType]` on every line and wouldn't get type checking anyway.
        generation_config = cast(dict[str, Any], generation_config)

        config = CountTokensConfigDict(
            http_options=generation_config.get('http_options'),
        )
        if self._is_google_cloud:
            # The fields are not supported by the Gemini API per https://github.com/googleapis/python-genai/blob/7e4ec284dc6e521949626f3ed54028163ef9121d/google/genai/models.py#L1195-L1214
            # The Vertex `countTokens` endpoint accepts native/server-side tools (e.g. Google Search grounding), so we
            # forward `tools` as-is to mirror the real request for an accurate count. This intentionally differs from
            # `AnthropicModel.count_tokens`, which strips the native tools Anthropic's count endpoints reject or aren't verified to accept (https://github.com/pydantic/pydantic-ai/issues/5704);
            # don't copy that strip here.
            config.update(
                system_instruction=generation_config.get('system_instruction'),
                tools=cast(list[ToolDict], generation_config.get('tools')),
                # Annoyingly, GenerationConfigDict has fewer fields than GenerateContentConfigDict, and no extra fields are allowed.
                generation_config=GenerationConfigDict(
                    temperature=generation_config.get('temperature'),
                    top_p=generation_config.get('top_p'),
                    top_k=generation_config.get('top_k'),
                    max_output_tokens=generation_config.get('max_output_tokens'),
                    stop_sequences=generation_config.get('stop_sequences'),
                    presence_penalty=generation_config.get('presence_penalty'),
                    frequency_penalty=generation_config.get('frequency_penalty'),
                    seed=generation_config.get('seed'),
                    thinking_config=generation_config.get('thinking_config'),
                    media_resolution=generation_config.get('media_resolution'),
                    response_mime_type=generation_config.get('response_mime_type'),
                    response_json_schema=generation_config.get('response_json_schema'),
                ),
            )

        try:
            with map_decode_errors(self._model_name, errors.UnknownApiResponseError):
                response = await self.client.aio.models.count_tokens(
                    model=self._model_name,
                    contents=contents,
                    config=config,
                )
        except (errors.APIError, httpx2.TransportError, httpx2.HTTPStatusError) as e:
            raise _map_api_error(e, self._model_name, self._provider.model_id_namespace) from e
        if response.total_tokens is None:
            raise UnexpectedModelBehavior(  # pragma: no cover
                'Total tokens missing from Gemini response', str(response)
            )
        return usage.RequestUsage(
            input_tokens=response.total_tokens,
        )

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
        model_settings = cast(GoogleModelSettings, model_settings or {})
        response = await self._generate_content(messages, True, model_settings, model_request_parameters)
        try:
            yield await self._process_streamed_response(response, model_request_parameters, messages)  # pyright: ignore[reportArgumentType]
        finally:
            aclose = getattr(response, 'aclose', None)
            if aclose is not None:  # pragma: no branch
                await aclose()

    def _build_image_config(self, tool: ImageGenerationTool) -> ImageConfigDict:
        """Build ImageConfigDict from ImageGenerationTool with validation."""
        image_config = ImageConfigDict()

        if tool.aspect_ratio is not None:
            image_config['aspect_ratio'] = tool.aspect_ratio

        if tool.size is not None:
            if tool.size not in _GOOGLE_IMAGE_SIZES:
                raise UserError(
                    f'Google image generation only supports `size` values: {_GOOGLE_IMAGE_SIZES}. '
                    f'Got: {tool.size!r}. Omit `size` to use the default (1K).'
                )
            image_config['image_size'] = tool.size

        if not self._is_google_cloud:
            return image_config

        if tool.output_format is not None:
            if tool.output_format not in _GOOGLE_IMAGE_OUTPUT_FORMATS:
                raise UserError(
                    f'Google image generation only supports `output_format` values: {_GOOGLE_IMAGE_OUTPUT_FORMATS}. '
                    f'Got: {tool.output_format!r}.'
                )
            image_config['output_mime_type'] = f'image/{tool.output_format}'

        output_compression = tool.output_compression
        if output_compression is not None:
            if not (0 <= output_compression <= 100):
                raise UserError(
                    f'Google image generation `output_compression` must be between 0 and 100. '
                    f'Got: {output_compression}.'
                )
            if tool.output_format not in (None, 'jpeg'):
                raise UserError(
                    f'Google image generation `output_compression` is only supported for JPEG format. '
                    f'Got format: {tool.output_format!r}. Either set `output_format="jpeg"` or remove `output_compression`.'
                )
            image_config['output_compression_quality'] = output_compression
            if tool.output_format is None:
                image_config['output_mime_type'] = 'image/jpeg'

        return image_config

    def _get_native_tools(
        self, model_request_parameters: ModelRequestParameters
    ) -> tuple[list[ToolDict], ImageConfigDict | None]:
        """Get Google-specific native tools (web search, code execution, etc.).

        Returns:
            A tuple of (native_tools, image_config).
        """
        tools: list[ToolDict] = []
        image_config: ImageConfigDict | None = None
        # Google's computer use tool is sent with the function tools, in place of the `computer` tool.
        other_native_tools = [t for t in model_request_parameters.native_tools if not isinstance(t, ComputerTool)]
        if not other_native_tools:
            return tools, image_config
        if model_request_parameters.function_tools and not self.profile.get('google_supports_tool_combination', False):
            raise UserError('This model does not support function tools and built-in tools at the same time.')

        for tool in other_native_tools:
            if isinstance(tool, WebSearchTool):
                tools.append(ToolDict(google_search=GoogleSearchDict()))
            elif isinstance(tool, WebFetchTool):
                tools.append(ToolDict(url_context=UrlContextDict()))
            elif isinstance(tool, CodeExecutionTool):
                tools.append(ToolDict(code_execution=ToolCodeExecutionDict()))
            elif isinstance(tool, FileSearchTool):
                file_search_config = FileSearchDict(file_search_store_names=list(tool.file_store_ids))
                tools.append(ToolDict(file_search=file_search_config))
            elif isinstance(tool, ImageGenerationTool):  # pragma: no branch
                image_config = self._build_image_config(tool)
            else:  # pragma: no cover
                raise UserError(
                    f'`{tool.__class__.__name__}` is not supported by `GoogleModel`. If it should be, please file an issue.'
                )

        return tools, image_config

    def _get_tool_config(
        self,
        model_request_parameters: ModelRequestParameters,
        model_settings: GoogleModelSettings,
        stream: bool = False,
    ) -> tuple[list[ToolDict] | None, ToolConfigDict | None, ImageConfigDict | None]:
        """Determine which tools to send and the API tool config.

        Returns:
            A tuple of (filtered_tools, tool_config, image_config).
        """
        native_tools, image_config = self._get_native_tools(model_request_parameters)

        tool_defs, tool_choice_mode, allowed_function_names = _apply_tool_choice(
            model_request_parameters.declared_tool_defs, resolve_tool_choice(model_settings, model_request_parameters)
        )
        computer = _sent_native_computer(model_request_parameters, tool_defs, tool_choice_mode, allowed_function_names)
        if computer is not None:
            tool_defs, allowed_function_names = _without_the_computer(computer.name, tool_defs, allowed_function_names)

        tool_config = ToolConfigDict()
        # A `function_calling_config` only governs function tools. Gemini rejects one that has no
        # `function_declarations` to apply to ('Function calling config is set without function_declarations'),
        # which happens when only native tools (e.g. web search) are configured, so only set it when there
        # are function tools. Google's computer use tool counts as function tools for `ANY`.
        if tool_defs:
            tool_config['function_calling_config'] = self._function_calling_config(
                tool_defs, tool_choice_mode, allowed_function_names, stream
            )
        elif computer is not None and tool_choice_mode == 'required':
            tool_config['function_calling_config'] = {'mode': FunctionCallingConfigMode.ANY}

        # `include_server_side_tool_invocations` is required on Gemini 3+ when any built-in (server-side)
        # tool is combined with function calling; pre-Gemini-3 models reject the field ('Tool call context
        # circulation is not enabled'). ImageGenerationTool runs through `image_config` and is excluded.
        # Google Cloud (Vertex) doesn't support the field on any model: its API ignores it and keeps
        # reporting server-side tool use only through grounding metadata, and the google-genai SDK's Vertex
        # converter (`_ToolConfig_to_vertex`) raises `ValueError` when it is present, so it's skipped there.
        emits_tool_call_invocations = any(
            isinstance(t, (WebSearchTool, WebFetchTool, FileSearchTool, CodeExecutionTool))
            for t in model_request_parameters.native_tools
        )
        if (
            emits_tool_call_invocations
            and self.profile.get('google_supports_server_side_tool_invocations', False)
            and not self._is_google_cloud
        ):
            tool_config['include_server_side_tool_invocations'] = True

        tools: list[ToolDict] = [
            ToolDict(function_declarations=[_function_declaration_from_tool(t)]) for t in tool_defs.values()
        ]
        if computer is not None:
            tools.append(computer.tool_dict())

        tools.extend(native_tools)

        if not tools:
            return None, None, image_config

        return tools, tool_config or None, image_config

    def _function_calling_config(
        self,
        tool_defs: dict[str, ToolDefinition],
        tool_choice_mode: ToolChoiceScalar,
        allowed_function_names: list[str],
        stream: bool = False,
    ) -> FunctionCallingConfigDict:
        function_calling_config_modes: dict[ToolChoiceScalar, FunctionCallingConfigMode] = {
            'auto': FunctionCallingConfigMode.AUTO,
            'none': FunctionCallingConfigMode.NONE,
            'required': FunctionCallingConfigMode.ANY,
        }
        mode = function_calling_config_modes[tool_choice_mode]
        # `VALIDATED` is `AUTO` with API-side schema enforcement (see
        # https://github.com/pydantic/pydantic-ai/issues/5366); it needs no schema rewrites,
        # so we default supported models to it as a safe silent improvement. A caller opts out per tool with
        # `strict=False` (`tool_defs` spans function and output tools). Only `AUTO` is upgraded; `ANY`/`NONE`
        # have different semantics.
        if (
            mode == FunctionCallingConfigMode.AUTO
            and self.profile.get('google_supports_strict_tool_definition', False)
            and not any(tool_def.strict is False for tool_def in tool_defs.values())
        ):
            mode = FunctionCallingConfigMode.VALIDATED
        function_calling_config: FunctionCallingConfigDict = {'mode': mode}
        if stream and self.profile.get('google_stream_function_call_arguments', False):
            # Vertex-only and streaming-only: emit function-call arguments as `partial_args` fragments.
            function_calling_config['stream_function_call_arguments'] = True
        if allowed_function_names:
            function_calling_config['allowed_function_names'] = allowed_function_names
        return function_calling_config

    @overload
    async def _generate_content(
        self,
        messages: list[ModelMessage],
        stream: Literal[False],
        model_settings: GoogleModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> GenerateContentResponse: ...

    @overload
    async def _generate_content(
        self,
        messages: list[ModelMessage],
        stream: Literal[True],
        model_settings: GoogleModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> Awaitable[AsyncIterator[GenerateContentResponse]]: ...

    async def _generate_content(
        self,
        messages: list[ModelMessage],
        stream: bool,
        model_settings: GoogleModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> GenerateContentResponse | Awaitable[AsyncIterator[GenerateContentResponse]]:
        contents, config = await self._build_content_and_config(
            messages,
            model_settings,
            model_request_parameters,
            stream,
        )
        func = self.client.aio.models.generate_content_stream if stream else self.client.aio.models.generate_content
        try:
            with map_decode_errors(self._model_name, errors.UnknownApiResponseError):
                return await func(model=self._model_name, contents=contents, config=config)  # pyright: ignore[reportReturnType]
        except (errors.APIError, httpx2.TransportError, httpx2.HTTPStatusError) as e:
            raise _map_api_error(e, self._model_name, self._provider.model_id_namespace) from e

    def _settings_overriding_thinking(self, model_settings: Mapping[str, object]) -> tuple[str, ...]:
        # An explicit thinking config replaces the unified one in `_translate_thinking`.
        return ('google_thinking_config',) if model_settings.get('google_thinking_config') else ()

    def _settings_overriding_thinking_summary(self, model_settings: Mapping[str, object]) -> tuple[str, ...]:
        # An explicit thinking config replaces the unified one in `_translate_thinking`, `include_thoughts` included.
        return ('google_thinking_config',) if model_settings.get('google_thinking_config') else ()

    def _translate_thinking(
        self,
        model_settings: GoogleModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> ThinkingConfigDict | None:
        """Get thinking config, falling back to unified thinking when provider-specific setting is not set."""
        if config := model_settings.get('google_thinking_config'):
            return config
        thinking = model_request_parameters.thinking
        thinking_summary = model_settings.get('thinking_summary')
        if thinking is None:
            # Thoughts are left out unless asked for, so only `True` changes anything, and only on a model that thinks.
            if thinking_summary and self._request_thinks(model_settings, model_request_parameters):
                return ThinkingConfigDict(include_thoughts=True)
            return None
        include_thoughts = thinking_summary is not False
        profile = self.profile
        supports_thinking_level = profile.get('google_supports_thinking_level', True)
        if thinking is False:
            return _thinking_off_config(profile, thinking_summary)

        if not supports_thinking_level:
            # Older model behaviour (e.g. Gemini 2.5) uses thinking_budget
            if thinking is True:
                return ThinkingConfigDict(include_thoughts=include_thoughts)
            budget_map: dict[ThinkingEffort, int] = {
                'minimal': profile.get('google_minimal_thinking_budget', _GEMINI_2_5_PRO_MIN_THINKING_BUDGET),
                'low': 2048,
                'medium': 8192,
                'high': 24576,
                'xhigh': 24576,  # max for Flash; Pro goes to 32768 but we use a safe common max
                'max': 24576,
            }
            return ThinkingConfigDict(include_thoughts=include_thoughts, thinking_budget=budget_map[thinking])

        # Default Gemini 3+ behaviour uses thinking_level
        if thinking is True:
            return ThinkingConfigDict(include_thoughts=include_thoughts)
        return ThinkingConfigDict(
            include_thoughts=include_thoughts,
            thinking_level=cast(Any, _google_common.resolve_google_thinking_level(thinking, profile)),
        )

    async def _build_content_and_config(
        self,
        messages: list[ModelMessage],
        model_settings: GoogleModelSettings,
        model_request_parameters: ModelRequestParameters,
        stream: bool = False,
    ) -> tuple[list[ContentUnionDict], GenerateContentConfigDict]:
        tools, tool_config, image_config = self._get_tool_config(model_request_parameters, model_settings, stream)
        if model_request_parameters.function_tools and not self.profile.get('supports_tools', True):
            raise UserError('Tools are not supported by this model.')

        # `google_cached_content` will strip `tools` (and `tool_config` / `system_instruction`)
        # below — resolve it up front so `prompted` output-mode sees the post-strip tool set
        # and still enables JSON mode when the cache effectively leaves the request tool-less.
        cached_content = model_settings.get('google_cached_content')
        effective_tools = None if cached_content else tools

        response_mime_type, response_schema = self._response_format(model_request_parameters, effective_tools)
        system_instruction, contents = await self._map_messages(messages, model_request_parameters)

        modalities: list[str] = [Modality.TEXT.value]
        if self.profile.get('supports_image_output', False):
            modalities.append(Modality.IMAGE.value)
            if not model_request_parameters.allow_text_output:
                modalities.remove(Modality.TEXT.value)

        headers: dict[str, str] = {'Content-Type': 'application/json'}
        if extra_headers := model_settings.get('extra_headers'):
            headers.update(extra_headers)

        gla_service_tier: _GlaServiceTier | None = None
        if self._is_google_cloud:
            headers.update(_google_cloud_service_tier_headers(_resolve_google_cloud_service_tier(model_settings)))
        else:
            gla_service_tier = _resolve_gla_service_tier(model_settings)

        http_options = _request_http_options(self.client, model_settings, headers)
        supports_penalties = 'presence_penalty' not in self._unsupported_settings()

        # See `GoogleModelSettings.google_cached_content` for why these three fields are stripped.
        _warn_on_cached_content_strips(cached_content, system_instruction, tools)

        config = GenerateContentConfigDict(
            http_options=http_options,
            system_instruction=None if cached_content else system_instruction,
            temperature=model_settings.get('temperature'),
            top_p=model_settings.get('top_p'),
            top_k=model_settings.get('top_k'),
            max_output_tokens=model_settings.get('max_tokens'),
            stop_sequences=model_settings.get('stop_sequences'),
            presence_penalty=model_settings.get('presence_penalty') if supports_penalties else None,
            frequency_penalty=model_settings.get('frequency_penalty') if supports_penalties else None,
            seed=model_settings.get('seed'),
            safety_settings=model_settings.get('google_safety_settings'),
            thinking_config=self._translate_thinking(model_settings, model_request_parameters),
            labels=model_settings.get('google_labels'),
            media_resolution=model_settings.get('google_video_resolution'),
            cached_content=cached_content,
            tools=cast(ToolListUnionDict, effective_tools) if effective_tools is not None else None,
            tool_config=None if cached_content else tool_config,
            response_mime_type=response_mime_type,
            response_json_schema=response_schema,
            response_modalities=modalities,
            image_config=image_config,
            model_armor_config=model_settings.get('google_model_armor_config'),
        )

        if gla_service_tier is not None:
            config['service_tier'] = cast(_GoogleSDKServiceTier, gla_service_tier)

        # Validate logprobs settings
        logprobs_requested = model_settings.get('google_logprobs')
        if logprobs_requested:
            config['response_logprobs'] = True

            if 'google_top_logprobs' in model_settings:
                config['logprobs'] = model_settings.get('google_top_logprobs')

        return contents, config

    def _response_format(
        self, model_request_parameters: ModelRequestParameters, effective_tools: list[ToolDict] | None
    ) -> tuple[str | None, dict[str, Any] | None]:
        """Return the response MIME type and JSON schema the output mode asks for."""
        if model_request_parameters.output_mode == 'native':
            if model_request_parameters.function_tools and not self.profile.get(
                'google_supports_tool_combination', False
            ):
                raise UserError(
                    'This model does not support `NativeOutput` and function tools at the same time. Use `output_type=ToolOutput(...)` instead.'
                )
            output_object = model_request_parameters.output_object
            assert output_object is not None
            return 'application/json', self._map_response_schema(output_object)
        if model_request_parameters.output_mode == 'prompted' and not effective_tools:
            if not self.profile.get('supports_json_object_output', False):
                raise UserError('JSON output is not supported by this model.')
            return 'application/json', None
        return None, None

    def _process_response(
        self,
        response: GenerateContentResponse,
        model_request_parameters: ModelRequestParameters,
        messages: Sequence[ModelMessage] = (),
    ) -> ModelResponse:
        candidate = response.candidates[0] if response.candidates else None

        provider_response_id = response.response_id
        finish_reason, provider_details = _response_provider_details(response, candidate)

        if candidate is None or candidate.content is None or candidate.content.parts is None:
            parts = []
        else:
            parts = candidate.content.parts or []

        usage = _metadata_as_usage(response, provider=self._provider.name, provider_url=self._provider.base_url)
        web_search_queries, returned_web_source = _grounding_searches(response)
        _set_web_search_usage(
            usage,
            web_search_queries,
            returned_web_source,
            billed_per_prompt=self.profile.get('google_web_search_billed_per_prompt', False),
        )
        grounding_metadata = candidate.grounding_metadata if candidate else None
        url_context_metadata = candidate.url_context_metadata if candidate else None

        model_response = _process_response_from_parts(
            parts,
            grounding_metadata,
            response.model_version or self._model_name,
            self._provider.name,
            self._provider.base_url,
            usage,
            provider_response_id=provider_response_id,
            provider_details=provider_details or None,
            finish_reason=finish_reason,
            url_context_metadata=url_context_metadata,
            file_search_enabled=_file_search_enabled(model_request_parameters),
            computer=_requested_native_computer(model_request_parameters, messages),
        )
        model_response.canonical_system = self._canonical_system_stamp
        if (initial_input_tokens := _initial_input_tokens(response)) is not None:
            mark_context_input_tokens(model_response, initial_input_tokens)
        # google-genai drops the Pydantic AI Gateway's cost from `usage_metadata`, but keeps its response header.
        if response.sdk_http_response:
            fill_gateway_header_cost(model_response, response.sdk_http_response.headers)
        return model_response

    async def _process_streamed_response(
        self,
        response: AsyncIterator[GenerateContentResponse],
        model_request_parameters: ModelRequestParameters,
        messages: Sequence[ModelMessage] = (),
    ) -> StreamedResponse:
        """Process a streamed response, and prepare a streaming response to return."""
        peekable_response: _utils.PeekableAsyncStream[
            GenerateContentResponse, AsyncIterator[GenerateContentResponse]
        ] = _utils.PeekableAsyncStream(response)
        # `generate_content_stream` doesn't issue the HTTP request until the response
        # iterator is first advanced, so API errors surface here rather than in
        # `_generate_content`'s try/except and need the same mapping.
        try:
            with map_decode_errors(self._model_name, errors.UnknownApiResponseError):
                first_chunk = await peekable_response.peek()
        except (errors.APIError, httpx2.TransportError, httpx2.HTTPStatusError) as e:
            raise _map_api_error(e, self._model_name, self._provider.model_id_namespace) from e
        if isinstance(first_chunk, _utils.Unset):
            raise ModelEmptyResponseError(self.model_name, 'Streamed response ended without content or tool calls')

        streamed_response = GeminiStreamedResponse(
            model_request_parameters=model_request_parameters,
            _model_name=first_chunk.model_version or self._model_name,
            _response=peekable_response,
            _provider_name=self._provider.name,
            _model_id_namespace=self._provider.model_id_namespace,
            _provider_url=self._provider.base_url,
            _provider_timestamp=first_chunk.create_time,
            _web_search_billed_per_prompt=self.profile.get('google_web_search_billed_per_prompt', False),
            _computer=_requested_native_computer(model_request_parameters, messages),
        )
        streamed_response.canonical_system = self._canonical_system_stamp
        return streamed_response

    async def _map_messages(
        self,
        messages: list[ModelMessage],
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[ContentDict | None, list[ContentUnionDict]]:
        # Google Cloud (Vertex) has no `tool_call`/`tool_response` parts (the SDK raises on them), so native tool
        # parts from Gemini API history are dropped there, like they are on models without tool combination.
        supports_tool_combination = self.profile.get('google_supports_tool_combination', False) and not (
            self._is_google_cloud
        )
        contents: list[ContentDict] = []
        system_parts: list[PartDict] = []
        computer = _requested_native_computer(model_request_parameters)
        # Gemini's original computer use calls, by tool call ID, to send back with their results.
        gemini_calls_by_id: dict[str, _google_computer.GeminiFunctionCall] = {}

        for m in messages:
            match m:
                case ModelRequest():
                    contents.extend(await self._map_model_request(m, system_parts, gemini_calls_by_id))
                case ModelResponse():
                    replayed = self._replayed_computer_calls(m, computer)
                    gemini_calls_by_id.update(replayed)
                    maybe_content = _content_model_response(
                        m,
                        self.accepts_stateless_artifacts,
                        supports_tool_combination=supports_tool_combination,
                        gemini_calls_by_id=replayed,
                    )
                    if maybe_content:
                        contents.append(maybe_content)
                case _:
                    assert_never(m)

        if _needs_leading_user_turn(contents):
            contents.insert(0, {'role': 'user', 'parts': [{'text': ''}]})

        if instruction_parts := self._get_instruction_parts(messages, model_request_parameters):
            for part in instruction_parts:
                system_parts.append({'text': part.content})
        system_instruction = ContentDict(role='user', parts=system_parts) if system_parts else None

        return system_instruction, list[ContentUnionDict](contents)

    def _replayed_computer_calls(
        self, m: ModelResponse, computer: _google_computer.NativeComputer | None
    ) -> dict[str, _google_computer.GeminiFunctionCall]:
        """Gemini's original computer use calls behind the `computer` calls of `m` that go back unchanged."""
        if computer is None:
            return {}
        return {
            part.tool_call_id: call
            for part in m.parts
            if isinstance(part, ToolCallPart)
            and self.accepts_stateless_artifacts(m, part)
            and (call := computer.stored_computer_call(part)) is not None
        }

    async def _map_model_request(
        self,
        m: ModelRequest,
        system_parts: list[PartDict],
        gemini_calls_by_id: Mapping[str, _google_computer.GeminiFunctionCall],
    ) -> list[ContentDict]:
        """Map a request to user contents, and add its system prompts to `system_parts`."""
        message_parts: list[PartDict] = []
        # Held back so the split below can't leave framed tool media sharing a `Content` with
        # a `function_response`, which Gemini reads as model-authored (#4210) — the opposite
        # of the attribution the framing exists to give it.
        tool_return_media: list[PartDict] = []

        for part in _sendable_request_parts(m.parts):
            if isinstance(part, SystemPromptPart):
                system_parts.append({'text': part.content})
            elif isinstance(part, UserPromptPart):
                message_parts.extend(await self._map_user_prompt(part))
            elif isinstance(part, ToolReturnPart):
                function_response_part, framed_media = await self._map_tool_return(
                    part, gemini_calls_by_id.get(part.tool_call_id)
                )
                message_parts.append(function_response_part)
                tool_return_media.extend(framed_media)
            elif isinstance(part, (InstructionBaselinePart, InstructionDeltaPart)):
                raise _unprojected_instruction_delta_error()
            elif isinstance(part, _UnpreparedPart):
                raise _unprepared_part_error(part)
            elif isinstance(part, SpeechPart):  # pragma: no cover
                # Unconverted realtime speech; `prepare_messages` turns these into `UserPromptPart`s in `Model.prepare_messages`.
                raise _unconverted_speech_part_error()
            else:
                assert_never(part)

        if tool_return_media:
            # After the last `function_response`, not after every part: a `ToolReturn.content`
            # user part trails the tool returns in the same request, and appending to the end
            # would put the developer's message between a call and the file it produced.
            # Anywhere earlier and the split below would leave media sharing a `Content` with
            # a later `function_response`.
            after_last_response = max(i for i, p in enumerate(message_parts) if 'function_response' in p) + 1
            message_parts[after_last_response:after_last_response] = tool_return_media

        return _split_function_responses(message_parts)

    def _tool_files_named_by_identifier(self, part: ToolReturnPart) -> Sequence[MultiModalContent]:
        return files_outside_media_types(
            part.files, self.profile.get('google_supported_mime_types_in_tool_returns', ())
        )

    async def _map_tool_return(
        self, part: ToolReturnPart, computer_call: _google_computer.GeminiFunctionCall | None = None
    ) -> tuple[PartDict, list[PartDict]]:
        """Map a `ToolReturnPart` to Google API format, handling multimodal content.

        Returns the `function_response` part and, separately, any files this model can't carry
        inside it. For Gemini 3+ models with supported MIME types, files are sent inside
        `function_response.parts` for efficiency and the second element is empty. Unsupported types
        fall back to ordinary parts, each framed by `_tool_result_provenance_tags`; the caller emits
        those after every `function_response` in the request, which is why they carry the framing
        rather than relying on sitting next to the call they belong to.
        See: https://ai.google.dev/gemini-api/docs/function-calling?example=meeting#multimodal

        A result of Gemini's computer use call goes back under that call's function name, with the
        `safety_acknowledgement` Gemini asked for, if any.
        """
        supported_mime_types = self.profile.get('google_supported_mime_types_in_tool_returns', ())

        function_response_parts: list[FunctionResponsePartDict] = []
        fallback_parts: list[PartDict] = []
        fallback_refs: list[str] = []

        for file in part.files:
            if file.media_type in supported_mime_types:
                fr_part = await self._map_file_to_function_response_part(file)
                function_response_parts.append(fr_part)
            else:
                fallback_refs.append(f'See file {file.identifier}.')
                open_tag, close_tag = _tool_result_provenance_tags(part.tool_name, part.tool_call_id, file.identifier)
                file_part = await self._map_file_to_part(file)
                fallback_parts.extend([{'text': open_tag}, file_part, {'text': close_tag}])

        if part.outcome in ERROR_OUTCOMES:
            # Google's function-response schema prescribes an `error` key (mirroring the `output` key
            # used for success) for reporting a failed tool call, so this is Gemini's native error
            # channel, not the generic `{"error": ...}` wrapper other providers fall back to — hence
            # `wrap_if_error=False` and the hand-built dict. Gemini surfaces the value as the failure
            # message, so it stays a plain string: file references are sent as the file parts below
            # rather than folded into the error text (the success branch nests them under `output`).
            response = {'error': part.model_response_str(wrap_if_error=False)}
        else:
            response = part.model_response_object(wrap_if_error=False)
            if _utils.contains_ref(response):
                # Gemini reads a `$ref` key anywhere in `response` as a reference to a named part of the function
                # response, and rejects the request when none matches. A return value that carries `$ref` as data,
                # like a JSON Schema or an OpenAPI document, is sent as its JSON text instead.
                response = {'output': part.model_response_str(wrap_if_error=False)}
            if fallback_refs:
                response = {'output': [response, *fallback_refs]}

        name = part.tool_name
        if computer_call is not None:
            name = computer_call['name']
            response = _google_computer.map_computer_result(response, computer_call, part)
        function_response_dict: FunctionResponseDict = {
            'name': name,
            'response': response,
            'id': part.tool_call_id,
        }
        if function_response_parts:
            function_response_dict['parts'] = function_response_parts

        return {'function_response': function_response_dict}, fallback_parts

    def _validate_uploaded_file(self, file: UploadedFile) -> tuple[str, str]:
        """Validate an `UploadedFile` and return (`file_uri`, `mime_type`).

        The Gemini API uses the Files API (https:// URIs). Google Cloud uses GCS
        (gs:// URIs). The Files API is not available on Google Cloud.
        """
        if file.provider_name not in self._matching_provider_names:
            raise UserError(
                f'UploadedFile with `provider_name={file.provider_name!r}` cannot be used with GoogleModel. '
                f'Expected `provider_name` to be one of {sorted(self._matching_provider_names)!r}.'
            )
        if self._is_google_cloud:
            if not file.file_id.startswith('gs://'):
                raise UserError(
                    f'UploadedFile for GoogleModel (Google Cloud) must use a GCS URI (gs://bucket/path), got: {file.file_id}'
                )
        elif not file.file_id.startswith('https://'):
            raise UserError(
                f'UploadedFile for GoogleModel (Gemini API) must use a file URI from the Google Files API '
                f'(https://generativelanguage.googleapis.com/...), got: {file.file_id}'
            )
        return file.file_id, file.media_type

    async def _resolve_file(
        self, file: FileUrl | BinaryContent | UploadedFile
    ) -> tuple[Literal['inline'], bytes, str] | tuple[Literal['file'], str, str]:
        """Resolve a file to either inline data `('inline', data, mime_type)` or a file reference `('file', uri, mime_type)`.

        Shared resolution logic for both `_map_file_to_part` and `_map_file_to_function_response_part`.
        """
        if isinstance(file, BinaryContent):
            return ('inline', file.data, file.media_type)
        elif isinstance(file, UploadedFile):
            file_uri, mime_type = self._validate_uploaded_file(file)
            return ('file', file_uri, mime_type)
        elif isinstance(file, VideoUrl) and (
            file.is_youtube or (file.url.startswith('gs://') and self._is_google_cloud)
        ):
            return ('file', file.url, file.media_type)
        elif isinstance(file, FileUrl):
            if file.force_download or (not self._is_google_cloud and not _utils.is_google_files_api_url(file.url)):
                downloaded_item = await _download_item(file, data_format='bytes')
                return ('inline', downloaded_item['data'], downloaded_item['data_type'])
            else:
                return ('file', file.url, file.media_type)  # pragma: lax no cover
        else:
            assert_never(file)

    async def _map_file_to_part(self, file: FileUrl | BinaryContent | UploadedFile) -> PartDict:
        """Map a multimodal file directly to a Google API `PartDict`."""
        resolved = await self._resolve_file(file)
        part_dict: PartDict
        if resolved[0] == 'inline':
            part_dict = {'inline_data': BlobDict(data=resolved[1], mime_type=resolved[2])}
        else:
            part_dict = {'file_data': FileDataDict(file_uri=resolved[1], mime_type=resolved[2])}
        if file.vendor_metadata:
            # `media_resolution` is a per-Part field (not part of `video_metadata`) that applies to
            # any file type; only per-part resolution supports `MEDIA_RESOLUTION_ULTRA_HIGH`
            # (Gemini 3), see https://ai.google.dev/gemini-api/docs/media-resolution
            vendor_metadata = dict(file.vendor_metadata)  # copy to avoid mutating user dict
            if 'media_resolution' in vendor_metadata:
                part_dict['media_resolution'] = vendor_metadata.pop('media_resolution')
            if 'media_processing' in vendor_metadata:
                # Processing mode is independent of the source, including YouTube's native URI route.
                part_dict['media_processing'] = vendor_metadata.pop('media_processing')
            # The remaining keys map to `video_metadata`, which only applies to video parts.
            # An unknown media type (e.g. a Google file URI passed without `media_type`) may be a video.
            is_video = isinstance(file, VideoUrl) or (
                isinstance(file, (BinaryContent, UploadedFile))
                and (file.media_type.startswith('video/') or file.media_type == 'application/octet-stream')
            )
            if vendor_metadata and is_video:
                part_dict['video_metadata'] = VideoMetadataDict(**vendor_metadata)
        return part_dict

    async def _map_file_to_function_response_part(
        self, file: FileUrl | BinaryContent | UploadedFile
    ) -> FunctionResponsePartDict:
        """Map a multimodal file to `FunctionResponsePartDict` for Gemini 3+ native tool returns.

        Note: `FunctionResponseBlobDict`/`FunctionResponseFileDataDict` declare `display_name` but
        the google-genai SDK's `_live_converters.py` rejects it at runtime. We omit it until the
        SDK supports it, at which point we could also add `$ref` identifiers in the response dict.
        """
        resolved = await self._resolve_file(file)
        if resolved[0] == 'inline':
            blob_dict: FunctionResponseBlobDict = {'data': resolved[1], 'mime_type': resolved[2]}
            return FunctionResponsePartDict(inline_data=blob_dict)
        else:
            file_data_dict: FunctionResponseFileDataDict = {'file_uri': resolved[1], 'mime_type': resolved[2]}
            return FunctionResponsePartDict(file_data=file_data_dict)

    async def _map_user_prompt(self, part: UserPromptPart) -> list[PartDict]:
        if isinstance(part.content, str):
            return [{'text': part.content}]
        else:
            content: list[PartDict] = []
            for item in part.content:
                if isinstance(item, str | TextContent):
                    text = item if isinstance(item, str) else item.content
                    content.append({'text': text})
                elif isinstance(item, (BinaryContent, FileUrl, UploadedFile)):
                    file_part = await self._map_file_to_part(item)
                    content.append(file_part)
                elif isinstance(item, CachePoint):
                    # Google doesn't support inline CachePoint markers. Google's caching requires
                    # pre-creating cache objects via the API, then referencing them by name using
                    # `GoogleModelSettings.google_cached_content`. See https://ai.google.dev/gemini-api/docs/caching
                    pass
                else:
                    assert_never(item)
        return content

    def _map_response_schema(self, o: OutputObjectDefinition) -> dict[str, Any]:
        response_schema = o.json_schema.copy()
        if o.name:
            response_schema['title'] = o.name
        if o.description:
            response_schema['description'] = o.description

        return response_schema


@dataclass
class _GoogleStreamTextRun:
    part_id: UUID
    content: str = ''


@dataclass
class _GoogleStreamedFunctionCall:
    """One streamed function call and its decoded Vertex `partial_args` fragments.

    Each fragment carries a JSONPath (RFC 9535, e.g. `$.meta.author` or `$.tags[0]`) plus one typed value:
    `string_value` slices of the decoded string, `number_value`, `bool_value` or `null_value`. Paths arrive
    in order and each completes before the next; a bare `$.tags[]` path closes the array. Fragments are
    decoded to incremental JSON text, and `close` yields the delimiters that complete it when the call ends.
    """

    vendor_part_id: UUID = field(default_factory=uuid4)

    # Containers currently open in the emitted JSON text, plus per level whether an entry was already
    # emitted (length always len(_open) + 1: level 0 is the root object).
    _open: list[str | int] = field(default_factory=list[str | int], init=False)
    # The closing delimiter (`}` or `]`) of each container in `_open`: an index segment can open an object
    # (`$.items[0].name`) as well as an array (`$.matrix[0][0]`), so it isn't derivable from the segment itself.
    _closers: list[str] = field(default_factory=list[str], init=False)
    _need_comma: list[bool] = field(default_factory=lambda: [False], init=False)
    _started: bool = field(default=False, init=False)
    _open_string_path: tuple[str | int, ...] | None = field(default=None, init=False)

    def add_partial_args(self, partial_args: list[PartialArg]) -> Iterator[str]:
        """Decode one chunk's fragments, yielding the JSON text to append to the streamed arguments."""
        for partial_arg in partial_args:
            if partial_arg.json_path is None:  # pragma: no cover
                continue
            segments, closes_array = _parse_google_json_path(partial_arg.json_path)
            if closes_array:
                # A bare `$.tags[]` path closes the array at `$.tags`.
                yield from self._close_array(segments)
            else:
                yield from self._emit_value(segments, partial_arg)

    def close(self) -> Iterator[str]:
        """Yield the JSON text that completes the streamed arguments when the call ends."""
        if not self._started:
            yield '{}'
            return
        if self._open_string_path is not None:
            yield '"'
        yield from reversed(self._closers)
        yield '}'

    def _close_array(self, prefix: list[str | int]) -> Iterator[str]:
        if self._open[: len(prefix)] == prefix:
            # The array is open because it received elements: close it and anything still open inside it.
            yield from reversed(self._closers[len(prefix) - 1 :])
            del self._open[len(prefix) - 1 :]
            del self._closers[len(prefix) - 1 :]
            del self._need_comma[len(prefix) :]
        else:
            # Empty array: emit it as the value at the path.
            yield from self._emit_value(prefix, raw_json='[]')

    def _emit_value(
        self,
        segments: list[str | int],
        partial_arg: PartialArg | None = None,
        *,
        raw_json: str | None = None,
    ) -> Iterator[str]:
        if (
            partial_arg is not None
            and partial_arg.string_value is not None
            and self._open_string_path == tuple(segments)
        ):
            # A continuation slice of the string opened at this path carries no JSON structure of
            # its own: emit only its text, not the surrounding containers, commas, or keys.
            yield self._fragment_value(segments, partial_arg)
            return
        if not self._started:
            self._started = True
            yield '{'
        yield from self._open_containers(segments)
        level = len(segments) - 1
        if self._need_comma[level]:
            yield ','
        self._need_comma[level] = True
        if isinstance(segments[level], str):
            yield f'{json.dumps(segments[level])}:'
        if raw_json is not None:
            yield raw_json
        else:
            assert partial_arg is not None  # raw fragments always carry a typed value
            yield self._fragment_value(segments, partial_arg)

    def _open_containers(self, segments: list[str | int]) -> Iterator[str]:
        """Yield the JSON text that closes the containers the path descends past and opens the ones it needs."""
        # Containers stay open across fragments; close the ones the new path descends past.
        depth = 0
        while depth < len(self._open) and depth < len(segments) - 1 and self._open[depth] == segments[depth]:
            depth += 1
        yield from reversed(self._closers[depth:])
        del self._open[depth:]
        del self._closers[depth:]
        del self._need_comma[depth + 1 :]
        for level, seg in enumerate(segments[len(self._open) : -1], start=len(self._open)):
            if self._need_comma[level]:
                yield ','
            self._need_comma[level] = True
            opener = '{' if isinstance(segments[level + 1], str) else '['
            yield (f'{json.dumps(seg)}:' if isinstance(seg, str) else '') + opener
            self._open.append(seg)
            self._closers.append('}' if opener == '{' else ']')
            self._need_comma.append(False)

    def _fragment_value(self, segments: list[str | int], partial_arg: PartialArg) -> str:
        """The JSON text for one typed fragment."""
        path_key = tuple(segments)
        if partial_arg.string_value is not None:
            continuing = self._open_string_path == path_key
            escaped = json.dumps(partial_arg.string_value)[1:-1]
            if continuing:
                self._open_string_path = path_key if partial_arg.will_continue else None
                return escaped if partial_arg.will_continue else f'{escaped}"'
            if partial_arg.will_continue:
                self._open_string_path = path_key
                return f'"{escaped}'
            return f'"{escaped}"'
        if partial_arg.bool_value is not None:
            return json.dumps(partial_arg.bool_value)
        if partial_arg.null_value is not None:
            return 'null'
        if partial_arg.number_value is not None:
            return _json_number(partial_arg.number_value)
        # Defensive: the provider always sends exactly one typed value.
        return 'null'  # pragma: no cover


def _json_number(number: float) -> str:
    """The JSON text for a streamed `number_value`.

    Vertex sends every number as a float (`3.0` for an `integer` field), while complete `args` carry `3`:
    integral values become ints so the args match whether or not the flag is on.
    """
    return json.dumps(int(number) if number.is_integer() else number)


_JSON_PATH_ESCAPES = {'b': '\b', 'f': '\f', 'n': '\n', 'r': '\r', 't': '\t', '/': '/', '\\': '\\', "'": "'", '"': '"'}


def _parse_google_json_path(json_path: str) -> tuple[list[str | int], bool]:
    """Parse a Vertex `partial_args` JSONPath (RFC 9535) into its member names and array indexes.

    Handles `$.meta.author`, `$.tags[0]`, `$['key with.dots']`, `$["key"]` and a bare `$.tags[]`, which closes the array.
    """
    if not json_path.startswith('$'):
        raise _unsupported_json_path(json_path)
    segments: list[str | int] = []
    closes_array = False
    i = 1
    while i < len(json_path):
        if json_path[i] == '.':
            end = i + 1
            while end < len(json_path) and json_path[end] not in '.[':
                end += 1
            segments.append(json_path[i + 1 : end])
            i = end
        elif json_path.startswith('[]', i):
            closes_array = True
            i += 2
        elif json_path.startswith(("['", '["'), i):
            name, i = _read_quoted_selector(json_path, i + 1)
            segments.append(name)
        elif json_path[i] == '[' and (end := json_path.find(']', i)) > i + 1 and json_path[i + 1 : end].isdigit():
            segments.append(int(json_path[i + 1 : end]))
            i = end + 1
        else:
            raise _unsupported_json_path(json_path)
    return segments, closes_array


def _read_quoted_selector(json_path: str, start: int) -> tuple[str, int]:
    """Read the quoted member name at `start` (its opening quote), returning it and the index after its `]`."""
    quote = json_path[start]
    chars: list[str] = []
    i = start + 1
    while i < len(json_path) and json_path[i] != quote:
        char = json_path[i]
        if char == '\\':
            escape = json_path[i + 1 : i + 2]
            if escape == 'u' and len(hex_digits := json_path[i + 2 : i + 6]) == 4:
                chars.append(chr(int(hex_digits, 16)))
                i += 6
                continue
            if escape not in _JSON_PATH_ESCAPES:
                raise _unsupported_json_path(json_path)
            char = _JSON_PATH_ESCAPES[escape]
            i += 1
        chars.append(char)
        i += 1
    if not json_path.startswith(f'{quote}]', i):
        raise _unsupported_json_path(json_path)
    return ''.join(chars), i + 2


def _unsupported_json_path(json_path: str) -> UnexpectedModelBehavior:
    return UnexpectedModelBehavior(f'Unsupported JSONPath in streamed function call arguments: {json_path!r}')


@dataclass
class GeminiStreamedResponse(StreamedResponse):
    """Implementation of `StreamedResponse` for the Gemini model."""

    _model_name: GoogleModelName
    _response: _utils.PeekableAsyncStream[GenerateContentResponse, AsyncIterator[GenerateContentResponse]]
    _provider_name: str
    _model_id_namespace: str
    _provider_url: str
    _provider_timestamp: datetime | None = None
    _web_search_billed_per_prompt: bool = False
    _timestamp: datetime = field(default_factory=_utils.now_utc)
    _computer: _google_computer.NativeComputer | None = None
    _usage_received: bool | None = field(default=False, init=False)
    _file_search_tool_call_ids: list[str] = field(default_factory=list[str], init=False)
    _code_execution_tool_call_id: str | None = field(default=None, init=False)
    _media_processing_tool_call_id: str | None = field(default=None, init=False)
    _media_processing_tool_call_vendor_id: UUID | None = field(default=None, init=False)
    _has_content_filter: bool = field(default=False, init=False)
    _has_tool_invocations: bool = field(default=False, init=False)
    # Streamed text is split across chunks, while grounding offsets count from the start of the whole text.
    # Each run of text that becomes one `TextPart` is kept so the grounding citations can be placed on it.
    _text_runs: list[_GoogleStreamTextRun] = field(default_factory=list[_GoogleStreamTextRun], init=False)
    _continue_text_run: bool = field(default=False, init=False)
    _streamed_call_state: _GoogleStreamedFunctionCall | None = field(default=None, init=False)
    # Returns to fill from the grounding metadata that arrives on the final chunk: empty file_search returns (see
    # `_fill_empty_file_search_return_content`) and the last web_search return so far (see
    # `_fill_web_search_return_sources`). Each is reserved by `_reserve_part`.
    _pending_file_search_returns: list[NativeToolReturnPart] = field(
        default_factory=list[NativeToolReturnPart], init=False
    )
    _pending_web_search_return: NativeToolReturnPart | None = field(default=None, init=False)
    _grounding_metadata: GroundingMetadata | None = field(default=None, init=False)
    # google-genai streams a long decode's continuation requests as one stream, each request's chunks under its own
    # `response_id`. The first text or thinking of a new request starts a new part, as in the unary response, which
    # the SDK merges from each request's parts.
    _new_request_vendor_part_id: UUID | None = field(default=None, init=False)
    # A continuation token checkpoints the output up to and including its chunk. When a stream drops after a
    # checkpoint, google-genai resumes from that token without retracting the chunks it already yielded after it,
    # so the resumed request would repeat them. Live Argon streams carry a token on every chunk from the first
    # checkpoint on, except a request's final `STOP` chunk (2026-10-09), so this hasn't been seen.
    _uncheckpointed_output: bool = field(default=False, init=False)

    async def close_stream(self) -> None:
        await self._response.aclose()

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        if self._provider_timestamp is not None:
            self.provider_details = {'timestamp': self._provider_timestamp}
        # A stream that ends before a chunk reports a finish reason or a blocked prompt was cut off.
        self.state = 'incomplete'
        try:
            async for chunk in MapStreamDecodeErrors(self._response, self._model_name, errors.UnknownApiResponseError):
                for event in self._map_chunk(chunk):
                    yield event
            for event in self._map_trailing_grounding():
                yield event
        except (errors.APIError, httpx2.TransportError, httpx2.HTTPStatusError) as e:
            raise _map_api_error(e, self._model_name, self._model_id_namespace) from e

    def _map_chunk(self, chunk: GenerateContentResponse) -> Iterator[ModelResponseStreamEvent]:
        self._add_chunk_usage(chunk)

        if service_tier := _service_tier(chunk):
            self.provider_details = {**(self.provider_details or {}), 'service_tier': service_tier}

        # Capture traffic_type before the candidates guard, since usage_metadata
        # may be present on chunks without candidates.
        if (traffic_type := _traffic_type(chunk)) is not None:
            self.provider_details = {**(self.provider_details or {}), 'traffic_type': traffic_type}

        if not chunk.candidates:
            self._map_blocked_prompt(chunk)
            return

        candidate = chunk.candidates[0]
        self._track_continuation(chunk, candidate)

        if not self._has_content_filter and (finished := _finish_details(candidate)) is not None:
            finish_reason, finish_details = finished
            self.provider_details = {**(self.provider_details or {}), **finish_details}
            self.finish_reason = finish_reason
            self.state = 'complete'

        if candidate.grounding_metadata is not None:
            self._grounding_metadata = candidate.grounding_metadata

        if not self._has_tool_invocations:
            yield from self._map_url_context(candidate)

        if candidate.content is None or candidate.content.parts is None:
            return

        parts = candidate.content.parts
        if not parts:
            return

        if not self._has_tool_invocations:
            self._has_tool_invocations = _has_native_tool_invocations(parts)

        for part in parts:
            yield from self._map_part(part)

    def _add_chunk_usage(self, chunk: GenerateContentResponse) -> None:
        self._add_usage(
            _metadata_as_usage(chunk, self._provider_name, self._provider_url, self._usage),
            reported=chunk.usage_metadata is not None,
            cumulative=True,
        )
        if (initial_input_tokens := _initial_input_tokens(chunk)) is not None:
            mark_context_input_tokens(self, initial_input_tokens)
        # Grounding is counted from each chunk alone, and `web_searches` isn't carried forward like the token
        # fields in `_usage_metadata_as_usage`: Gemini sends all grounding metadata once, on the final chunk,
        # with the last `usage_metadata`. Seen in every grounded stream cassette and in live streams on
        # Gemini 3, 3.1 Pro and 2.5, with and without server-side tool invocations (2026-09-30).
        web_search_queries, returned_web_source = _grounding_searches(chunk)
        _set_web_search_usage(
            self._usage,
            web_search_queries,
            returned_web_source,
            billed_per_prompt=self._web_search_billed_per_prompt,
        )

    def _map_blocked_prompt(self, chunk: GenerateContentResponse) -> None:
        if (blocked_details := _blocked_prompt_details(chunk)) is None:
            return
        self._has_content_filter = True
        self.provider_details = {**(self.provider_details or {}), **blocked_details}
        self.finish_reason = 'content_filter'
        self.state = 'complete'
        if chunk.response_id:  # pragma: no branch
            self.provider_response_id = chunk.response_id

    def _track_continuation(self, chunk: GenerateContentResponse, candidate: Candidate) -> None:
        """Start a new part for a continuation request's first output, and refuse a resume that repeats output."""
        if chunk.response_id:  # pragma: no branch
            if self.provider_response_id not in (None, chunk.response_id):
                if self._uncheckpointed_output:
                    raise ModelAPIError(
                        self._model_name,
                        'The stream was interrupted after output that no continuation token covers, '
                        'and `google-genai` resumed it, which would repeat that output.',
                    )
                self._new_request_vendor_part_id = uuid4()
            self.provider_response_id = chunk.response_id
        if candidate.continuation_token:
            self._uncheckpointed_output = False
        elif candidate.content and candidate.content.parts:
            self._uncheckpointed_output = True

    def _map_url_context(self, candidate: Candidate) -> Iterator[ModelResponseStreamEvent]:
        """Map URL context metadata (for `WebFetchTool`), which is streamed in the first chunk, before the text.

        `_has_tool_invocations` reflects parts seen in *prior* chunks because we can't peek
        ahead in a stream. The non-streaming path (`_has_native_tool_invocations(parts)` in
        `_process_response_from_parts`) inspects all parts upfront and is safer. The
        streaming assumption — confirmed by Gemini 3 cassettes — is that
        `url_context_metadata` and native `tool_call`/`tool_response` parts are mutually
        exclusive: when `include_server_side_tool_invocations=True` the API returns
        tool_call/tool_response parts *instead of* the metadata, never both.
        """
        web_fetch_call, web_fetch_return = _map_url_context_metadata(candidate.url_context_metadata, self.provider_name)
        if web_fetch_call and web_fetch_return:
            yield self._parts_manager.handle_part(vendor_part_id=uuid4(), part=web_fetch_call)
            yield self._parts_manager.handle_part(vendor_part_id=uuid4(), part=web_fetch_return)

    def _map_part(self, part: Part) -> Iterator[ModelResponseStreamEvent]:
        # The gateway reports a stream's cost on the final chunk's last part, which can be an empty text part it adds.
        # `_map_chunk` adds the chunk's usage before mapping its parts, so that usage doesn't replace this cost.
        if part.part_metadata and (cost := gateway_reported_cost({'usage': part.part_metadata})) is not None:
            self._usage.cost = cost
        provider_details = _thought_signature_details(part)
        if part.text is not None and len(part.text) == 0 and not provider_details:
            return
        self._track_text_run(part)

        if part.text is not None:
            yield from self._map_text(part.text, part.thought, provider_details)
        elif part.function_call and (computer_call := _map_computer_call(part, self._computer, self.provider_name)):
            yield self._parts_manager.handle_part(vendor_part_id=uuid4(), part=computer_call)
        elif part.function_call:
            yield from self._map_function_call(part.function_call, provider_details)
        elif part.inline_data is not None:
            yield from self._map_inline_data(part.inline_data, part.thought, provider_details)
        elif part.tool_call:
            yield self._handle_tool_call(part.tool_call, provider_details)
        elif part.tool_response:
            yield from self._handle_tool_response(part.tool_response, provider_details)
        elif part.executable_code is not None:
            part_obj = self._handle_executable_code_streaming(part.executable_code)
            part_obj.provider_details = provider_details
            yield self._parts_manager.handle_part(vendor_part_id=uuid4(), part=part_obj)
        elif part.code_execution_result is not None:
            return_part = self._map_code_execution_result(part.code_execution_result)
            return_part.provider_details = provider_details
            yield self._parts_manager.handle_part(vendor_part_id=uuid4(), part=return_part)
        elif _is_signature_only_part(part):
            # See the signature-only media-processing comment in `_map_response_part`.
            pass
        else:
            assert part.function_response is not None, f'Unexpected part: {part}'

    def _map_function_call(
        self, function_call: FunctionCall, provider_details: dict[str, Any] | None
    ) -> Iterator[ModelResponseStreamEvent]:
        opens_streamed_call = (
            function_call.name is not None
            and function_call.will_continue
            and function_call.args is None
            and function_call.partial_args is None
        )
        ends_streamed_call = self._streamed_call_state is not None and (
            opens_streamed_call or not (function_call.name or function_call.args or function_call.partial_args)
        )
        if self._streamed_call_state is not None and ends_streamed_call:
            # Complete the streamed argument text as a final delta, so the call keeps the single
            # `PartStartEvent` it opened with. An empty function-call part closes a streamed call;
            # a new opening chunk closes the previous call defensively so two calls never share identity.
            state = self._streamed_call_state
            yield from self._parts_manager.handle_tool_call_delta_events(
                vendor_part_id=state.vendor_part_id, args=''.join(state.close())
            )
            self._streamed_call_state = None
        if opens_streamed_call:
            # With `stream_function_call_arguments` on Vertex, the opening chunk carries only
            # the tool name; argument chunks follow as `partial_args` fragments, and an empty
            # function-call part closes the call.
            assert function_call.name is not None  # an opening chunk always carries the tool name
            state = self._streamed_call_state = _GoogleStreamedFunctionCall()
            yield from self._parts_manager.handle_tool_call_delta_events(
                vendor_part_id=state.vendor_part_id,
                tool_name=function_call.name,
                tool_call_id=function_call.id,
                provider_name=self.provider_name if provider_details else None,
                provider_details=provider_details,
            )
        elif function_call.partial_args and self._streamed_call_state is not None:
            state = self._streamed_call_state
            for args_delta in state.add_partial_args(function_call.partial_args):
                yield from self._parts_manager.handle_tool_call_delta_events(
                    vendor_part_id=state.vendor_part_id, args=args_delta
                )
        elif not ends_streamed_call:
            yield from self._parts_manager.handle_tool_call_delta_events(
                vendor_part_id=uuid4(),
                tool_name=function_call.name,
                args=function_call.args,
                tool_call_id=function_call.id,
                provider_name=self.provider_name if provider_details else None,
                provider_details=provider_details,
            )

    def _track_text_run(self, part: Part) -> None:
        # A new request's first text starts a new part, like any text after a non-text part.
        is_text = part.text is not None and not part.thought
        if is_text and (not self._continue_text_run or self._new_request_vendor_part_id is not None):
            self._text_runs.append(_GoogleStreamTextRun(part_id=uuid4()))
        # Parts that make no part of their own, such as function responses, leave the text run going.
        if is_text or not (_is_signature_only_part(part) or part.function_response is not None):
            self._continue_text_run = is_text

    def _map_text(
        self, text: str, thought: bool | None, provider_details: dict[str, Any] | None
    ) -> Iterator[ModelResponseStreamEvent]:
        if thought:
            yield from self._parts_manager.handle_thinking_delta(
                vendor_part_id=self._new_request_vendor_part_id,
                content=text,
                provider_name=self.provider_name if provider_details else None,
                provider_details=provider_details,
            )
        else:
            text_run = self._text_runs[-1]
            text_run.content += text
            yield from self._parts_manager.handle_text_delta(
                vendor_part_id=text_run.part_id,
                content=text,
                provider_name=self.provider_name if provider_details else None,
                provider_details=provider_details,
            )
        self._new_request_vendor_part_id = None

    def _map_inline_data(
        self, inline_data: Blob, thought: bool | None, provider_details: dict[str, Any] | None
    ) -> Iterator[ModelResponseStreamEvent]:
        if thought:
            # Per https://ai.google.dev/gemini-api/docs/image-generation#thinking-process:
            # > The model generates up to two interim images to test composition and logic. The last image within Thinking is also the final rendered image.
            # We currently don't expose these image thoughts as they can't be represented with `ThinkingPart`
            return
        data = inline_data.data
        mime_type = inline_data.mime_type
        assert data and mime_type, 'Inline data must have data and mime type'
        content = BinaryContent(data=data, media_type=mime_type)
        yield self._parts_manager.handle_part(
            vendor_part_id=uuid4(),
            part=FilePart(
                content=BinaryContent.narrow_type(content),
                provider_name=self.provider_name if provider_details else None,
                provider_details=provider_details,
            ),
        )

    def _handle_tool_call(
        self, tool_call: ToolCall, provider_details: dict[str, Any] | None
    ) -> ModelResponseStreamEvent:
        """Map a native tool call, keeping a media-processing call's id for its response."""
        tool_call_part = _map_tool_call(tool_call, self.provider_name)
        tool_call_part.provider_details = provider_details
        tool_call_vendor_id = uuid4()
        if tool_call_part.tool_name == _MEDIA_PROCESSING_TOOL_NAME:
            self._media_processing_tool_call_id = tool_call_part.tool_call_id
            self._media_processing_tool_call_vendor_id = tool_call_vendor_id if tool_call.id is None else None
        return self._parts_manager.handle_part(vendor_part_id=tool_call_vendor_id, part=tool_call_part)

    def _map_trailing_grounding(self) -> Iterator[ModelResponseStreamEvent]:
        """Gemini sends the grounding metadata once, on the final chunk, after the text it grounds."""
        grounding_citations = _map_citations(
            [Part(text=text_run.content) for text_run in self._text_runs], self._grounding_metadata
        )
        for index, (citations, citations_details) in grounding_citations.items():
            yield from self._parts_manager.handle_text_delta(
                vendor_part_id=self._text_runs[index].part_id,
                content='',
                provider_name=self.provider_name,
                provider_details=citations_details,
                citations=citations,
            )
        for pending in self._pending_file_search_returns:
            _fill_empty_file_search_return_content(pending, self._grounding_metadata)
            yield self._parts_manager.handle_part(vendor_part_id=pending.tool_call_id, part=pending)
        if (pending := self._pending_web_search_return) is not None:
            _fill_web_search_return_sources(pending, self._grounding_metadata)
            yield self._parts_manager.handle_part(vendor_part_id=pending.tool_call_id, part=pending)
        if not self._has_tool_invocations:
            for part in _map_grounding_metadata_after_text(
                self._grounding_metadata, self.provider_name, self._file_search_tool_call_ids
            ):
                yield self._parts_manager.handle_part(vendor_part_id=uuid4(), part=part)

    def _handle_tool_response(
        self, tool_response: ToolResponse, provider_details: dict[str, Any] | None
    ) -> Iterator[ModelResponseStreamEvent]:
        """Map a native tool response, pairing a media-processing response with its call."""
        tool_response_part = _map_tool_response(tool_response, self.provider_name)
        tool_response_part.provider_details = provider_details
        if tool_response_part.tool_name == _MEDIA_PROCESSING_TOOL_NAME:
            if tool_response.id is None and self._media_processing_tool_call_id is not None:
                tool_response_part.tool_call_id = self._media_processing_tool_call_id
            elif self._media_processing_tool_call_vendor_id is not None:
                # The response can supply an ID omitted by the call; notify stream consumers too.
                yield from self._parts_manager.handle_tool_call_delta_events(
                    vendor_part_id=self._media_processing_tool_call_vendor_id,
                    tool_call_id=tool_response_part.tool_call_id,
                )
            self._media_processing_tool_call_id = None
            self._media_processing_tool_call_vendor_id = None
            yield self._parts_manager.handle_part(vendor_part_id=uuid4(), part=tool_response_part)
        elif tool_response_part.tool_name == WebSearchTool.kind:
            # Only the response's last web_search return gets the sources, so an earlier one is
            # complete once another arrives.
            if (previous := self._pending_web_search_return) is not None:
                yield self._parts_manager.handle_part(vendor_part_id=previous.tool_call_id, part=previous)
            self._pending_web_search_return = tool_response_part
            self._reserve_part(tool_response_part)
        elif tool_response_part.tool_name == FileSearchTool.kind and tool_response_part.content is None:
            self._pending_file_search_returns.append(tool_response_part)
            self._reserve_part(tool_response_part)
        else:
            yield self._parts_manager.handle_part(vendor_part_id=uuid4(), part=tool_response_part)

    def _reserve_part(self, part: NativeToolReturnPart) -> None:
        """Reserve the part's slot, but defer its `PartStartEvent` until it's complete.

        This way consumers see a single complete result rather than an incomplete one followed by a filled duplicate.
        """
        self._parts_manager.handle_part(vendor_part_id=part.tool_call_id, part=part)

    def _map_code_execution_result(self, code_execution_result: CodeExecutionResult) -> NativeToolReturnPart:
        """Map code execution result to a NativeToolReturnPart using instance state."""
        assert self._code_execution_tool_call_id is not None
        return _map_code_execution_result(code_execution_result, self.provider_name, self._code_execution_tool_call_id)

    def _handle_executable_code_streaming(self, executable_code: ExecutableCode) -> ModelResponsePart:
        """Map executable code to a file search or code execution call, and remember its id for the return."""
        part = _map_executable_code_part(
            executable_code,
            self.provider_name,
            file_search_enabled=_file_search_enabled(self.model_request_parameters),
        )
        if part.tool_name == FileSearchTool.kind:
            self._file_search_tool_call_ids.append(part.tool_call_id)
        else:
            self._code_execution_tool_call_id = part.tool_call_id
        return part

    @property
    def model_name(self) -> GoogleModelName:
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
        """Get the timestamp of the response."""
        return self._timestamp


def _apply_tool_choice(
    tool_defs: dict[str, ToolDefinition], resolved_tool_choice: ResolvedToolChoice
) -> tuple[dict[str, ToolDefinition], ToolChoiceScalar, list[str]]:
    """Return the tool definitions to send, the tool choice mode and the function names it allows."""
    if not isinstance(resolved_tool_choice, tuple):
        return tool_defs, resolved_tool_choice, []
    tool_choice_mode, tool_names = resolved_tool_choice
    if tool_choice_mode == 'auto':
        # Breaks caching, but Google doesn't support AUTO mode with allowed_function_names
        return {k: v for k, v in tool_defs.items() if k in tool_names}, tool_choice_mode, []
    # Ignore names that are not currently available.
    return tool_defs, tool_choice_mode, [name for name in tool_defs if name in tool_names]


def _split_function_responses(message_parts: list[PartDict]) -> list[ContentDict]:
    """Split a request's parts into user contents wherever `function_response` parts give way to other parts.

    This works around a Gemini bug where content objects containing functionResponse parts are treated as
    role=model even when role=user is explicitly specified.
    """
    # TODO: Remove workaround when https://github.com/pydantic/pydantic-ai/issues/4210 is resolved
    if not message_parts:
        return []
    contents: list[ContentDict] = []
    content_parts: list[PartDict] = []
    for part in message_parts:
        if content_parts and 'function_response' in content_parts[-1] and 'function_response' not in part:
            contents.append({'role': 'user', 'parts': content_parts})
            content_parts = []

        content_parts.append(part)

    contents.append({'role': 'user', 'parts': content_parts})
    return contents


def _needs_leading_user_turn(contents: list[ContentDict]) -> bool:
    """Whether `contents` must start with a synthetic user turn for Gemini to accept it.

    Gemini rejects empty `contents` and a function call turn that doesn't come right after a user turn or a function
    response turn, and some models reject a request whose only turn is a model turn. It accepts `contents` that start
    with a model turn of only text (and thoughts) when more turns follow. Verified on 2026-11-26 against the Gemini API
    and Vertex AI with Gemini 2.5 Flash-Lite, 2.5 Flash, 2.5 Pro, 3 Flash Preview, 3.1 Pro Preview and 3.8 Flash, and
    on 2026-11-27 against the Gemini API with Gemma 4 31B and Gemma 4 26B A4B.
    """
    if not contents:
        return True
    first = contents[0]
    if first.get('role') != 'model':
        return False
    return len(contents) == 1 or not all('text' in part for part in first.get('parts') or [])


def _content_model_response(
    m: ModelResponse,
    accepts: _StatelessArtifactPredicate,
    *,
    supports_tool_combination: bool = False,
    gemini_calls_by_id: Mapping[str, _google_computer.GeminiFunctionCall] | None = None,
) -> ContentDict | None:
    # `accepts` is `GoogleModel.accepts_stateless_artifacts`: thought signatures, and the native tool parts that
    # carry them, only go back to the transport that issued them, as the Gemini API and Google Cloud reject each
    # other's even though both providers can be named `google`. It also accepts the pre-v2 names (`google-gla`,
    # `google-vertex`), so history from before the v2 rename still routes them back.
    response_accepted = accepts(m, None)
    parts: list[PartDict] = []
    # Thought signature emitted by a `ThinkingPart`, to be carried over to the *next* part.
    pending_thinking_signature: str | None = None
    # Gemini requires the first `function_call` in a turn to carry a thought_signature; subsequent
    # ones don't. Per https://ai.google.dev/gemini-api/docs/thought-signatures#signatures-in-function-calling-parts.
    # Tracked here so each `ToolCallPart` arm can decide whether to fall back to the documented dummy signature.
    needs_function_call_signature = True

    for item in m.parts:
        item_signature = _decode_inline_thought_signature(item, m, accepts, response_accepted=response_accepted)
        if item_signature is None and pending_thinking_signature is not None:
            item_signature = base64.b64decode(pending_thinking_signature)
        pending_thinking_signature = None

        part: PartDict | None
        match item:
            case ToolCallPart():
                part = _function_call_part_dict(
                    item,
                    item_signature,
                    needs_signature=needs_function_call_signature,
                    computer_call=(gemini_calls_by_id or {}).get(item.tool_call_id),
                )
                needs_function_call_signature = False
            case TextPart():
                part = _attach_signature({'text': item.content}, item_signature)
            case ThinkingPart():
                if item.signature and accepts(m, item):
                    # The signature attaches to the _next_ part, not the thinking part itself.
                    pending_thinking_signature = item.signature
                part = _thinking_part_dict(item, item_signature)
            case NativeToolCallPart():
                part = _native_tool_call_part_dict(
                    item,
                    accepts(m, item) and not _is_interactions_step(item),
                    item_signature,
                    supports_tool_combination=supports_tool_combination,
                )
            case NativeToolReturnPart():
                part = _native_tool_return_part_dict(
                    item,
                    accepts(m, item) and not _is_interactions_step(item),
                    item_signature,
                    supports_tool_combination=supports_tool_combination,
                )
            case FilePart():
                inline_data_dict: BlobDict = {'data': item.content.data, 'mime_type': item.content.media_type}
                part = _attach_signature({'inline_data': inline_data_dict}, item_signature)
            case CompactionPart():  # pragma: no cover
                # Compaction parts are not sent back to models that don't support compaction.
                part = None
            case SpeechPart():  # pragma: no cover
                # Unconverted realtime speech; `prepare_messages` turns these into `TextPart`s in `Model.prepare_messages`.
                raise _unconverted_speech_part_error()
            case _:
                assert_never(item)

        if part:
            parts.append(part)

    if not parts:
        return None
    return ContentDict(role='model', parts=parts)


def _decode_inline_thought_signature(
    item: ModelResponsePart, m: ModelResponse, accepts: _StatelessArtifactPredicate, *, response_accepted: bool
) -> bytes | None:
    """Decode the thought signature stored on `item.provider_details`, if any.

    Returns the raw signature bytes ready to embed in a `PartDict`, or `None` if no signature
    applies (either missing, or issued by a transport this model can't send it back to).
    A part without a `provider_name` of its own is judged by its response (`response_accepted`).
    """
    if not item.provider_details:
        return None
    if not response_accepted and not accepts(m, item):
        return None
    raw = item.provider_details.get('thought_signature')
    if not raw:
        return None
    return base64.b64decode(raw)


def _attach_signature(part: PartDict, signature: bytes | None) -> PartDict:
    if signature is not None:
        part['thought_signature'] = signature
    return part


def _thinking_part_dict(item: ThinkingPart, signature: bytes | None) -> PartDict | None:
    if not item.content:
        return None
    return _attach_signature({'text': item.content, 'thought': True}, signature)


def _function_call_part_dict(
    item: ToolCallPart,
    signature: bytes | None,
    *,
    needs_signature: bool,
    computer_call: _google_computer.GeminiFunctionCall | None = None,
) -> PartDict:
    """A function call, or Gemini's original computer use call behind a `computer` call."""
    name, args = (
        (computer_call['name'], computer_call['args']) if computer_call else (item.tool_name, item.args_as_dict())
    )
    part: PartDict = {'function_call': FunctionCallDict(name=name, args=args, id=item.tool_call_id)}
    part = _attach_signature(part, signature)
    if signature is None and needs_signature:
        # Per https://ai.google.dev/gemini-api/docs/thought-signatures#faqs and
        # https://cloud.google.com/vertex-ai/generative-ai/docs/thought-signatures#using-rest-or-manual-handling
        # the documented dummy `skip_thought_signature_validator` works for both Gemini API and Google Cloud.
        # It's also what a signature from the other transport is replaced with: both reject each other's, and
        # both reject a first function call without one (verified live, 2026-10-27).
        part['thought_signature'] = b'skip_thought_signature_validator'
    return part


def _is_interactions_step(item: NativeToolCallPart | NativeToolReturnPart) -> bool:
    """Whether `item` came from `GoogleInteractionsModel`, which shares the `google` canonical system.

    Interactions native steps include tools and result shapes GenerateContent can't replay, such as remote MCP calls
    or a string code execution result, so they're omitted, as Interactions omits GenerateContent's native parts.
    """
    return 'google_interactions_step_index' in (item.provider_details or {})


def _native_tool_call_part_dict(
    item: NativeToolCallPart,
    accepted: bool,
    signature: bytes | None,
    *,
    supports_tool_combination: bool,
) -> PartDict | None:
    if not accepted:
        return None
    if item.tool_name == CodeExecutionTool.kind:
        return _attach_signature({'executable_code': cast(ExecutableCodeDict, item.args_as_dict())}, signature)
    if item.tool_name == _MEDIA_PROCESSING_TOOL_NAME:
        # Gemini rejects replayed media-processing steps with HTTP 400; follow-ups with the original video reprocess it.
        # TODO: Remove after full-replay rechecks succeed: https://github.com/pydantic/pydantic-ai/issues/10226
        return None
    tool_type = _NATIVE_TOOL_NAME_TO_TOOL_TYPE.get(item.tool_name)
    if tool_type is None:  # pragma: no cover
        raise UnexpectedModelBehavior(f'Unknown native tool name: {item.tool_name!r}')
    if not _can_echo_server_side_tool_part(item.tool_call_id, supports_tool_combination=supports_tool_combination):
        return None
    part: PartDict = {
        'tool_call': {'id': item.tool_call_id, 'tool_type': tool_type, 'args': item.args_as_dict()},
    }
    return _attach_signature(part, signature)


def _native_tool_return_part_dict(
    item: NativeToolReturnPart,
    accepted: bool,
    signature: bytes | None,
    *,
    supports_tool_combination: bool,
) -> PartDict | None:
    if not accepted:
        return None
    if item.tool_name == CodeExecutionTool.kind and isinstance(item.content, dict):
        return _attach_signature(
            {'code_execution_result': cast(CodeExecutionResultDict, item.content)},  # pyright: ignore[reportUnknownMemberType]
            signature,
        )
    if item.tool_name == _MEDIA_PROCESSING_TOOL_NAME:
        # See the media-processing call-side comment above.
        return None
    tool_type = _NATIVE_TOOL_NAME_TO_TOOL_TYPE.get(item.tool_name)
    if tool_type is None:  # pragma: no cover
        raise UnexpectedModelBehavior(f'Unknown native tool name: {item.tool_name!r}')
    if not _can_echo_server_side_tool_part(item.tool_call_id, supports_tool_combination=supports_tool_combination):
        return None
    response: dict[str, Any] = item.content if _utils.is_str_dict(item.content) else {'result': item.content}
    if item.tool_name == WebSearchTool.kind:
        # Added from the grounding metadata by `_fill_web_search_return_sources`; Gemini didn't send it.
        response = {key: value for key, value in response.items() if key != 'sources'}
    part: PartDict = {
        'tool_response': {'id': item.tool_call_id, 'tool_type': tool_type, 'response': response},
    }
    return _attach_signature(part, signature)


def _can_echo_server_side_tool_part(tool_call_id: str, *, supports_tool_combination: bool) -> bool:
    """Whether a server-side native-tool part can be echoed back to Gemini as `tool_call` / `tool_response`.

    Two reasons to skip:

    1. The model doesn't support tool combination (pre-Gemini-3) — those models never emit
       `tool_call`/`tool_response` parts and reject them in request bodies.
    2. The `tool_call_id` was synthesized by pydantic-ai (the `TOOL_CALL_ID_PREFIX` prefix from
       [`generate_tool_call_id`][pydantic_ai._utils.generate_tool_call_id]) — i.e. the part was
       reconstructed from `grounding_metadata` / `url_context_metadata` and never had a real
       Google id. Gemini rejects unknown ids, so message histories built before this round-trip
       support landed must drop those parts even on Gemini 3+.
    """
    if not supports_tool_combination:
        return False
    return not tool_call_id.startswith(_utils.TOOL_CALL_ID_PREFIX)


def _thought_signature_details(part: Part) -> dict[str, Any] | None:
    """The provider details that carry a part's thought signature, or `None` when it has none.

    Per https://ai.google.dev/gemini-api/docs/function-calling?example=meeting#thought-signatures:
    - Always send the thought_signature back to the model inside its original Part.
    - Don't merge a Part containing a signature with one that does not. This breaks the positional context of the thought.
    - Don't combine two Parts that both contain signatures, as the signature strings cannot be merged.
    """
    if not part.thought_signature:
        return None
    return {'thought_signature': base64.b64encode(part.thought_signature).decode('utf-8')}


def _process_part(
    part: Part,
    code_execution_tool_call_id: str | None,
    provider_name: str,
    *,
    file_search_enabled: bool = False,
    computer: _google_computer.NativeComputer | None = None,
) -> tuple[ModelResponsePart | None, str | None]:
    """Process a Google Part and return the corresponding ModelResponsePart.

    Returns:
        A tuple of (item, code_execution_tool_call_id). Returns (None, id) if the part should be skipped.
    """
    provider_details = _thought_signature_details(part)

    if part.executable_code is not None:
        item = _map_executable_code_part(part.executable_code, provider_name, file_search_enabled=file_search_enabled)
        if item.tool_name == CodeExecutionTool.kind:
            code_execution_tool_call_id = item.tool_call_id
    elif part.code_execution_result is not None:
        assert code_execution_tool_call_id is not None
        item = _map_code_execution_result(part.code_execution_result, provider_name, code_execution_tool_call_id)
    elif computer_call := _map_computer_call(part, computer, provider_name):
        item = computer_call
    elif (item := _map_response_part(part, provider_name)) is None:
        return None, code_execution_tool_call_id

    if provider_details:
        item.provider_details = {**(item.provider_details or {}), **provider_details}
        item.provider_name = provider_name

    return item, code_execution_tool_call_id


def _map_computer_call(
    part: Part, computer: _google_computer.NativeComputer | None, provider_name: str
) -> ComputerCallPart | None:
    """Gemini's call to Google's computer use tool as a `computer` call, or `None` for any other part."""
    call = part.function_call
    if computer is None or call is None or not computer.is_computer_call(call.name) or call.name is None:
        return None
    item = computer.to_call_part(call.name, call.args or {}, call.id, provider_name)
    if provider_details := _thought_signature_details(part):
        item.provider_details = {**(item.provider_details or {}), **provider_details}
    return item


def _requested_native_computer(
    model_request_parameters: ModelRequestParameters, messages: Sequence[ModelMessage] = ()
) -> _google_computer.NativeComputer | None:
    """For a `ComputerTool`, Google's computer use tool, holding the keys Gemini held after `messages`."""
    tool = next((t for t in model_request_parameters.native_tools if isinstance(t, ComputerTool)), None)
    if tool is None:
        return None
    # The request keeps a `ComputerTool` only beside a `computer` tool to run its calls.
    name = model_request_parameters.available_tool_names_for_kind(COMPUTER_KIND)[0]
    if clashing := sorted(_google_computer.COMPUTER_FUNCTIONS & model_request_parameters.declared_tool_defs.keys()):
        if tool.optional:
            # Left out like any optional native tool that can't be sent: the `computer` function tool goes instead.
            return None
        raise UserError(
            f"Google's computer use tool has predefined functions named {', '.join(map(repr, clashing))}, "
            "so a function tool can't have those names beside it. Rename the function tool."
        )
    computer = _google_computer.NativeComputer(name, tool.display_size)
    computer.restore_held_keys(messages)
    return computer


def _without_the_computer(
    name: str, tool_defs: dict[str, ToolDefinition], allowed_function_names: list[str]
) -> tuple[dict[str, ToolDefinition], list[str]]:
    """The function tools and allowed names to send beside Google's computer use tool, which replaces `name`."""
    if allowed_function_names == [name]:
        # Forced to the computer alone: `ANY` with only Google's tool sent makes Gemini call it.
        return {}, []
    # Gemini rejects a predefined function's name in `allowed_function_names`, and keeps its computer functions
    # callable beside the names it lists (both checked live on gemini-3.8-flash, 2026-11-20).
    return (
        {tool_name: t for tool_name, t in tool_defs.items() if tool_name != name},
        [tool_name for tool_name in allowed_function_names if tool_name != name],
    )


def _sent_native_computer(
    model_request_parameters: ModelRequestParameters,
    tool_defs: Mapping[str, ToolDefinition],
    tool_choice_mode: ToolChoiceScalar,
    allowed_function_names: list[str],
) -> _google_computer.NativeComputer | None:
    """Google's computer use tool, if this request sends it: not when `tool_choice` leaves out the `computer` tool."""
    computer = _requested_native_computer(model_request_parameters)
    if computer is None or computer.name not in tool_defs or tool_choice_mode == 'none':
        return None
    if allowed_function_names and computer.name not in allowed_function_names:
        # Gemini keeps its computer functions callable beside the names `allowedFunctionNames` lists.
        return None
    return computer


def _map_response_part(part: Part, provider_name: str) -> ModelResponsePart | None:
    """Map a part other than a code execution step, or return `None` for a part the response leaves out."""
    if part.text is not None:
        # Google sometimes sends empty text parts, we don't want to add them to the response
        if len(part.text) == 0 and not part.thought_signature:
            return None
        if part.thought:
            return ThinkingPart(content=part.text)
        return TextPart(content=part.text)
    if part.function_call:
        assert part.function_call.name is not None
        item = ToolCallPart(tool_name=part.function_call.name, args=part.function_call.args)
        if part.function_call.id is not None:
            item.tool_call_id = part.function_call.id
        return item
    if part.tool_call:
        return _map_tool_call(part.tool_call, provider_name)
    if part.tool_response:
        return _map_tool_response(part.tool_response, provider_name)
    if inline_data := part.inline_data:
        return _map_inline_data_part(inline_data, part.thought)
    if _is_signature_only_part(part):
        # Vertex AI reports agentic media-processing steps as signature-only parts. There is nothing to
        # show, and both backends reject them when replayed ("Invalid thought signature").
        return None
    raise UnexpectedModelBehavior(f'Unsupported response from Gemini: {part!r}')


def _map_inline_data_part(inline_data: Blob, thought: bool | None) -> FilePart | None:
    """Map an inline file, or return `None` for an interim image the model produced while thinking."""
    if thought:
        # See the thought-image comment in `GeminiStreamedResponse._map_inline_data`.
        return None
    data = inline_data.data
    mime_type = inline_data.mime_type
    assert data and mime_type, 'Inline data must have data and mime type'
    content = BinaryContent(data=data, media_type=mime_type)
    return FilePart(content=BinaryContent.narrow_type(content))


def _segment_anchor(text: str, segment: Segment, byte_offset: int = 0) -> ContentCitationAnchor | None:
    """Return the anchor of a segment's offsets in `text`, if they select the segment text Google reports for them."""
    start = _google_common.character_index(text, (segment.start_index or 0) - byte_offset)
    end = _google_common.character_index(text, (segment.end_index or 0) - byte_offset)
    if start is not None and end is not None and start < end and text[start:end] == segment.text:
        return ContentCitationAnchor(start=start, end=end)
    return None


def _locate_grounding_segment(
    parts: Sequence[Part], segment: Segment
) -> tuple[int | None, ContentCitationAnchor | None]:
    """Return the index of the text part a grounding segment belongs to, and its anchor in that part."""
    # Grounding supports the answer, so thought parts are never cited.
    text_parts = {index: part.text for index, part in enumerate(parts) if part.text and not part.thought}
    if (located := _locate_segment_by_offsets(text_parts, segment)) is not None:
        return located

    part_index = _grounding_segment_part_index(text_parts, segment)
    if part_index is None or not segment.text:
        return part_index, None
    # The offsets don't select the segment text, which Google sometimes reports a byte off. The text itself still
    # anchors the citation when it occurs only once in the part.
    text = text_parts[part_index]
    start = text.find(segment.text)
    if start != -1 and text.find(segment.text, start + 1) == -1:
        return part_index, ContentCitationAnchor(start=start, end=start + len(segment.text))
    return part_index, None


def _locate_segment_by_offsets(
    text_parts: dict[int, str], segment: Segment
) -> tuple[int, ContentCitationAnchor] | None:
    """Return the text part and anchor a grounding segment's offsets select, if they select the segment text."""
    if (index := segment.part_index) is not None and index in text_parts:
        if anchor := _segment_anchor(text_parts[index], segment):
            return index, anchor
        return None
    # Without a part index, the offsets count across all the text parts joined together.
    byte_offset = 0
    for index, text in text_parts.items():
        if anchor := _segment_anchor(text, segment, byte_offset):
            return index, anchor
        byte_offset += len(text.encode())
    return None


def _grounding_segment_part_index(text_parts: dict[int, str], segment: Segment) -> int | None:
    """Return the text part a grounding segment belongs to when its offsets don't select the segment text."""
    if (index := segment.part_index) is not None and index in text_parts:
        if segment.text is None or segment.text in text_parts[index]:
            return index
    if segment.text is not None:
        candidates = [index for index, text in text_parts.items() if segment.text in text]
        if len(candidates) == 1:
            return candidates[0]
    if len(text_parts) == 1:
        return next(iter(text_parts))
    return None


def _map_citation_source(chunk: GroundingChunk) -> CitationSource | None:
    if (web := chunk.web) and web.uri:
        return WebCitationSource(url=web.uri, title=web.title)
    if (maps := chunk.maps) and maps.uri:
        return WebCitationSource(url=maps.uri, title=maps.title, excerpts=[maps.text] if maps.text else [])
    if (image := chunk.image) and image.source_uri:
        return WebCitationSource(url=image.source_uri, title=image.title)
    if context := chunk.retrieved_context:
        excerpts = list(
            dict.fromkeys(
                text for text in (context.text, context.rag_chunk.text if context.rag_chunk else None) if text
            )
        )
        if any((context.document_name, context.title, excerpts)):
            return DocumentCitationSource(document_id=context.document_name, title=context.title, excerpts=excerpts)
    return None


def _map_citations(
    parts: Sequence[Part], grounding_metadata: GroundingMetadata | None
) -> dict[int, tuple[list[Citation], dict[str, Any]]]:
    """Map grounding supports to the citations and raw citation data of the text part each one belongs to."""
    if not grounding_metadata or not grounding_metadata.grounding_supports:
        return {}

    chunks = grounding_metadata.grounding_chunks or []
    citations_by_part: dict[int, tuple[list[Citation], dict[str, Any]]] = {}
    for support in grounding_metadata.grounding_supports:
        if (mapped := _map_grounding_support(parts, support, chunks)) is None:
            continue
        part_index, citation, citation_details = mapped
        citations, provider_details = citations_by_part.setdefault(part_index, ([], {'citations': []}))
        citations.append(citation)
        provider_details['citations'].append(citation_details)
    return citations_by_part


def _map_grounding_support(
    parts: Sequence[Part], support: GroundingSupport, chunks: list[GroundingChunk]
) -> tuple[int, Citation, dict[str, Any]] | None:
    """Map a grounding support to the text part it belongs to, its citation and its raw data, if it cites a source."""
    segment = support.segment
    if segment is None or segment.end_index is None:
        return None
    part_index, anchor = _locate_grounding_segment(parts, segment)
    if part_index is None:
        return None

    support_chunks = [
        chunks[index] if 0 <= index < len(chunks) else None for index in support.grounding_chunk_indices or []
    ]
    sources = [source for chunk in support_chunks if chunk and (source := _map_citation_source(chunk))]
    if not sources:
        return None
    # Supports refer to the response's chunks by index, so the raw data keeps the chunks it refers to, in the
    # order of `grounding_chunk_indices` and `confidence_scores`.
    citation_details = {
        **support.model_dump(mode='json', exclude_none=True),
        'grounding_chunks': [
            chunk.model_dump(mode='json', exclude_none=True) if chunk else None for chunk in support_chunks
        ],
    }
    return part_index, Citation(sources=sources, anchor=anchor), citation_details


def _is_signature_only_part(part: Part) -> bool:
    """Whether a part carries a thought signature and no other provider content."""
    return bool(part.thought_signature) and part.model_dump(exclude_none=True).keys() == {'thought_signature'}


def _set_grounding_citations(
    part: TextPart, citations: tuple[list[Citation], dict[str, Any]] | None, provider_name: str
) -> None:
    if citations is not None:
        part.citations, citations_details = citations
        part.provider_details = {**(part.provider_details or {}), **citations_details}
        part.provider_name = provider_name


def _response_provider_details(
    response: GenerateContentResponse, candidate: Candidate | None
) -> tuple[FinishReason | None, dict[str, Any]]:
    """The finish reason and provider details of a response that isn't streamed."""
    finish_reason: FinishReason | None = None
    provider_details: dict[str, Any] = {}
    if candidate and (finished := _finish_details(candidate)) is not None:  # pragma: no branch
        finish_reason, provider_details = finished
    elif candidate is None and (blocked_details := _blocked_prompt_details(response)):
        provider_details = blocked_details
        finish_reason = 'content_filter'

    if response.create_time is not None:  # pragma: no branch
        provider_details['timestamp'] = response.create_time

    if service_tier := _service_tier(response):
        provider_details['service_tier'] = service_tier

    # Add traffic_type to provider_details for Flex PayGo verification
    if (traffic_type := _traffic_type(response)) is not None:
        provider_details['traffic_type'] = traffic_type

    if candidate and (logprob_results := candidate.logprobs_result):
        provider_details['logprobs'] = logprob_results.model_dump(mode='json')
        provider_details['avg_logprobs'] = candidate.avg_logprobs
    return finish_reason, provider_details


def _finish_details(candidate: Candidate) -> tuple[FinishReason | None, dict[str, Any]] | None:
    """A candidate's mapped finish reason, and its raw finish reason and safety ratings; `None` until it finishes."""
    if not candidate.finish_reason:
        return None
    details: dict[str, Any] = {'finish_reason': candidate.finish_reason.value}
    if candidate.safety_ratings:
        details['safety_ratings'] = [r.model_dump(by_alias=True) for r in candidate.safety_ratings]
    return _FINISH_REASON_MAP.get(candidate.finish_reason.value), details


def _blocked_prompt_details(response: GenerateContentResponse) -> dict[str, Any] | None:
    """The block reason, its message and the safety ratings of a blocked prompt, or `None` when it wasn't blocked."""
    prompt_feedback = response.prompt_feedback
    if not prompt_feedback or not prompt_feedback.block_reason:
        return None
    details: dict[str, Any] = {'block_reason': prompt_feedback.block_reason.value}
    if prompt_feedback.block_reason_message:
        details['block_reason_message'] = prompt_feedback.block_reason_message
    if prompt_feedback.safety_ratings:
        details['safety_ratings'] = [r.model_dump(by_alias=True) for r in prompt_feedback.safety_ratings]
    return details


def _service_tier(response: GenerateContentResponse) -> str | None:
    """The service tier the `x-gemini-service-tier` response header reports, lowercased."""
    if (
        response.sdk_http_response
        and response.sdk_http_response.headers
        and (service_tier := response.sdk_http_response.headers.get('x-gemini-service-tier'))
    ):
        return service_tier.lower()
    return None


def _traffic_type(response: GenerateContentResponse) -> str | None:
    if response.usage_metadata and response.usage_metadata.traffic_type:
        return response.usage_metadata.traffic_type.value
    return None


@dataclass
class _ResponsePartsContext:
    """What `_process_response_from_parts` carries from one response part to the next."""

    grounding_metadata: GroundingMetadata | None
    media_processing_tool_call_id: str | None = None
    media_processing_tool_call_without_id: NativeToolCallPart | None = None
    file_search_tool_call_ids: list[str] = field(default_factory=list[str])
    last_web_search_return: NativeToolReturnPart | None = None


def _track_native_tool_return(item: NativeToolReturnPart, part: Part, context: _ResponsePartsContext) -> None:
    """Pair a media-processing return with its call, and keep or fill a return the grounding metadata completes."""
    if item.tool_name == _MEDIA_PROCESSING_TOOL_NAME:
        if (
            part.tool_response is not None
            and part.tool_response.id is None
            and context.media_processing_tool_call_id is not None
        ):
            item.tool_call_id = context.media_processing_tool_call_id
        elif context.media_processing_tool_call_without_id is not None:
            context.media_processing_tool_call_without_id.tool_call_id = item.tool_call_id
        context.media_processing_tool_call_id = None
        context.media_processing_tool_call_without_id = None
    elif item.tool_name == WebSearchTool.kind:
        context.last_web_search_return = item
    else:
        _fill_empty_file_search_return_content(item, context.grounding_metadata)


def _track_native_tool_call(item: NativeToolCallPart, part: Part, context: _ResponsePartsContext) -> None:
    """Keep a file search call's id for the grounding metadata, and a media-processing call for its return."""
    if item.tool_name == FileSearchTool.kind:
        context.file_search_tool_call_ids.append(item.tool_call_id)
    elif item.tool_name == _MEDIA_PROCESSING_TOOL_NAME:
        assert part.tool_call is not None
        context.media_processing_tool_call_id = item.tool_call_id
        context.media_processing_tool_call_without_id = item if part.tool_call.id is None else None


def _process_response_from_parts(
    parts: list[Part],
    grounding_metadata: GroundingMetadata | None,
    model_name: GoogleModelName,
    provider_name: str,
    provider_url: str,
    usage: usage.RequestUsage,
    provider_response_id: str | None,
    provider_details: dict[str, Any] | None = None,
    finish_reason: FinishReason | None = None,
    url_context_metadata: UrlContextMetadata | None = None,
    file_search_enabled: bool = False,
    computer: _google_computer.NativeComputer | None = None,
) -> ModelResponse:
    items: list[ModelResponsePart] = []
    has_native_tool_invocations = _has_native_tool_invocations(parts)
    if not has_native_tool_invocations:
        # URL context metadata comes before the text, also when streaming.
        web_fetch_call, web_fetch_return = _map_url_context_metadata(url_context_metadata, provider_name)
        if web_fetch_call and web_fetch_return:
            items.append(web_fetch_call)
            items.append(web_fetch_return)

    code_execution_tool_call_id: str | None = None
    context = _ResponsePartsContext(grounding_metadata=grounding_metadata)
    grounding_citations = _map_citations(parts, grounding_metadata)
    for part_index, part in enumerate(parts):
        item, code_execution_tool_call_id = _process_part(
            part,
            code_execution_tool_call_id,
            provider_name,
            file_search_enabled=file_search_enabled,
            computer=computer,
        )
        if item is None:
            continue
        if isinstance(item, TextPart):
            _set_grounding_citations(item, grounding_citations.get(part_index), provider_name)
        elif isinstance(item, NativeToolReturnPart):
            _track_native_tool_return(item, part, context)
        elif isinstance(item, NativeToolCallPart):
            _track_native_tool_call(item, part, context)
        items.append(item)

    if context.last_web_search_return is not None:
        _fill_web_search_return_sources(context.last_web_search_return, grounding_metadata)
    if not has_native_tool_invocations:
        items.extend(
            _map_grounding_metadata_after_text(grounding_metadata, provider_name, context.file_search_tool_call_ids)
        )

    return ModelResponse(
        parts=items,
        model_name=model_name,
        usage=usage,
        provider_response_id=provider_response_id,
        provider_details=provider_details,
        provider_name=provider_name,
        provider_url=provider_url,
        finish_reason=finish_reason,
    )


def _has_native_tool_invocations(parts: list[Part]) -> bool:
    """Whether the response carries explicit `tool_call`/`tool_response` parts.

    When the API returned these (because `include_server_side_tool_invocations` was set),
    metadata-based reconstruction (`_map_grounding_metadata`, `_map_url_context_metadata`,
    `_map_file_search_grounding_metadata`) must be skipped — otherwise we emit duplicate
    `NativeToolCallPart`/`NativeToolReturnPart` pairs for the same tool invocation.
    Agentic media-processing steps don't count: they arrive alongside the metadata for other tools, not
    instead of it. See https://ai.google.dev/api/caching#ToolConfig.
    """
    return any((tool := p.tool_call or p.tool_response) and not _is_media_processing_step(tool) for p in parts)


def _is_media_processing_step(tool: ToolCall | ToolResponse) -> bool:
    """Whether a `tool_call`/`tool_response` is an agentic media-processing step.

    Gemini omits `tool_type` on these steps and sends only an id; every other server-side tool sets
    `tool_type`. The SDK also defines `ToolType.MEDIA_PROCESSING` for them, so accept both shapes.
    """
    payload = tool.args if isinstance(tool, ToolCall) else tool.response
    return tool.tool_type == ToolType.MEDIA_PROCESSING or (tool.tool_type is None and not payload)


def _function_declaration_from_tool(tool: ToolDefinition) -> FunctionDeclarationDict:
    json_schema = tool.parameters_json_schema
    f = FunctionDeclarationDict(
        name=tool.name,
        description=tool.description or '',
        parameters_json_schema=json_schema,
    )
    if tool.return_schema:
        f['response_json_schema'] = tool.return_schema
    return f


def _metadata_as_usage(
    response: GenerateContentResponse,
    provider: str,
    provider_url: str,
    existing_usage: usage.RequestUsage | None = None,
) -> usage.RequestUsage:
    metadata = response.usage_metadata
    if metadata is None:
        return existing_usage or usage.RequestUsage(unmeasured_requests=1)
    return _usage_metadata_as_usage(
        prompt_token_count=metadata.prompt_token_count,
        output_token_count=metadata.candidates_token_count,
        cached_content_token_count=metadata.cached_content_token_count,
        thoughts_token_count=metadata.thoughts_token_count,
        tool_use_prompt_token_count=metadata.tool_use_prompt_token_count,
        prompt_tokens_details=metadata.prompt_tokens_details,
        cache_tokens_details=metadata.cache_tokens_details,
        output_tokens_details=metadata.candidates_tokens_details,
        tool_use_prompt_tokens_details=metadata.tool_use_prompt_tokens_details,
        output_details_prefix='candidates',
        extract_data=response.model_dump(include={'model_version', 'usage_metadata'}, by_alias=True),
        provider=provider,
        provider_url=provider_url,
        existing_usage=existing_usage,
    )


def _initial_input_tokens(response: GenerateContentResponse) -> int | None:
    """The first request's prompt tokens of a long decode google-genai continued in more requests, else `None`.

    The SDK sums usage over the requests, so `prompt_token_count` re-counts the output of every request but the last.
    `initial_prompt_token_count` is the first request's, and falls back to `prompt_token_count`, so the two differ only
    once a request has been continued. A stream's chunks carry the usage summed so far.
    """
    usage_metadata = response.usage_metadata
    if usage_metadata is None or usage_metadata.initial_prompt_token_count == usage_metadata.prompt_token_count:
        return None
    return usage_metadata.initial_prompt_token_count


def _grounding_searches(response: GenerateContentResponse) -> tuple[set[str], bool]:
    """Return the unique non-empty Google Search grounding queries and whether any web source came back."""
    grounding = [c.grounding_metadata for c in response.candidates or [] if c.grounding_metadata is not None]
    queries = {query for g in grounding for query in g.web_search_queries or [] if query.strip()}
    returned_web_source = any(chunk.web and chunk.web.uri for g in grounding for chunk in g.grounding_chunks or [])
    return queries, returned_web_source


def _set_web_search_usage(
    request_usage: usage.RequestUsage, queries: set[str], returned_web_source: bool, *, billed_per_prompt: bool
) -> None:
    """Record Google Search grounding on `request_usage` as the count Google bills.

    Gemini 3 bills each unique non-empty query; Gemini 2.5 and older bill once per grounded prompt, and only when it
    returned a web source. See https://ai.google.dev/gemini-api/docs/google-search#pricing and
    https://cloud.google.com/vertex-ai/generative-ai/pricing. genai-prices can't extract either from the raw payload,
    so the billed count is set as first-class `web_searches` and the query count as a `web_search_requests` detail.
    """
    if not queries:
        return
    request_usage.details['web_search_requests'] = len(queries)
    if billed_per_prompt:
        web_searches = 1 if returned_web_source else 0
    else:
        web_searches = len(queries)
    if web_searches:
        request_usage.web_searches = web_searches  # pyright: ignore[reportAttributeAccessIssue]


def _usage_metadata_as_usage(
    *,
    prompt_token_count: int | None,
    output_token_count: int | None,
    cached_content_token_count: int | None,
    thoughts_token_count: int | None,
    tool_use_prompt_token_count: int | None,
    prompt_tokens_details: Sequence[ModalityTokenCount] | None,
    cache_tokens_details: Sequence[ModalityTokenCount] | None,
    output_tokens_details: Sequence[ModalityTokenCount] | None,
    tool_use_prompt_tokens_details: Sequence[ModalityTokenCount] | None,
    output_details_prefix: Literal['candidates', 'response'],
    extract_data: dict[str, Any],
    provider: str,
    provider_url: str,
    existing_usage: usage.RequestUsage | None = None,
) -> usage.RequestUsage:
    """Map the usage metadata shared by Gemini generate-content and Live responses.

    Live names two fields differently (`responseTokenCount` / `responseTokensDetails` where
    generate-content says `candidates*`), so the caller passes the counts in and names the output
    detail keys with `output_details_prefix`. `extract_data` is the raw response payload
    [`RequestUsage.extract`][pydantic_ai.usage.RequestUsage.extract] reads for the typed fields; it
    speaks the generate-content field names, so a Live caller translates before handing it over.
    """
    if not any(
        (
            prompt_token_count,
            output_token_count,
            cached_content_token_count,
            thoughts_token_count,
            tool_use_prompt_token_count,
            prompt_tokens_details,
            cache_tokens_details,
            output_tokens_details,
            tool_use_prompt_tokens_details,
        )
    ):
        return existing_usage or usage.RequestUsage()

    details: dict[str, int] = {}
    if cached_content_token_count:
        details['cached_content_tokens'] = cached_content_token_count

    if thoughts_token_count:
        details['thoughts_tokens'] = thoughts_token_count

    if tool_use_prompt_token_count:
        details['tool_use_prompt_tokens'] = tool_use_prompt_token_count

    for prefix, metadata_details in [
        ('prompt', prompt_tokens_details),
        ('cache', cache_tokens_details),
        (output_details_prefix, output_tokens_details),
        ('tool_use_prompt', tool_use_prompt_tokens_details),
    ]:
        for detail in metadata_details or []:
            if not detail.modality or not detail.token_count:
                continue
            details[f'{detail.modality.lower()}_{prefix}_tokens'] = detail.token_count

    # Gemini streams usage as cumulative snapshots, but a field reported on an earlier chunk can be
    # absent from a later one (e.g. `cached_content_token_count` when streamed through a gateway, see https://github.com/pydantic/pydantic-ai/issues/5205).
    # Merge with the usage accumulated so far so those values survive instead of being overwritten with 0.
    if existing_usage:
        details = {**existing_usage.details, **details}

    new_usage = usage.RequestUsage.extract(
        extract_data,
        provider=provider,
        provider_url=provider_url,
        provider_fallback='google',
        details=details,
    )

    if existing_usage:
        _backfill_dropped_token_fields(new_usage, existing_usage)

    return new_usage


def _backfill_dropped_token_fields(new_usage: usage.RequestUsage, existing_usage: usage.RequestUsage) -> None:
    """Backfill the typed token fields a later cumulative chunk dropped from the usage so far.

    `extract` derives the typed token fields from the raw `usage_metadata`, not from the merged
    `details`, so a field a later cumulative chunk dropped stays zeroed. A later-chunk 0 means "dropped", safe only
    because Gemini usage_metadata is cumulative/monotonic (a real 0 never overwrites a prior non-zero). Unlike
    Anthropic's `_map_usage`, we can't re-extract from the merged `details`: Google's genai-prices mapping reads the
    raw API keys, not the keys stored in `details`, so `details` alone can't reconstruct the typed fields here.
    """
    new_usage.input_tokens = new_usage.input_tokens or existing_usage.input_tokens
    new_usage.cache_write_tokens = new_usage.cache_write_tokens or existing_usage.cache_write_tokens
    new_usage.cache_read_tokens = new_usage.cache_read_tokens or existing_usage.cache_read_tokens
    new_usage.output_tokens = new_usage.output_tokens or existing_usage.output_tokens
    new_usage.input_audio_tokens = new_usage.input_audio_tokens or existing_usage.input_audio_tokens
    new_usage.cache_audio_read_tokens = new_usage.cache_audio_read_tokens or existing_usage.cache_audio_read_tokens
    new_usage.output_audio_tokens = new_usage.output_audio_tokens or existing_usage.output_audio_tokens


def _map_executable_code(executable_code: ExecutableCode, provider_name: str, tool_call_id: str) -> NativeToolCallPart:
    part = NativeToolCallPart(
        provider_name=provider_name,
        tool_name=CodeExecutionTool.kind,
        args=executable_code.model_dump(mode='json', exclude_none=True),
        tool_call_id=tool_call_id,
    )
    part.otel_metadata = {'code_arg_name': 'code', 'code_arg_language': 'python'}
    return part


def _map_executable_code_part(
    executable_code: ExecutableCode, provider_name: str, *, file_search_enabled: bool
) -> NativeToolCallPart:
    """Map `executable_code` to a code execution call, or to a file search call if it runs `file_search.query()`.

    Without server-side tool invocation parts (Gemini 2.5, and Google Cloud on every model), Gemini shows its file
    search as `print(file_search.query(query=...))` code, whose results arrive in the grounding metadata.
    """
    tool_call_id = _utils.generate_tool_call_id()
    if (
        file_search_enabled
        and executable_code.code
        and (match := _FILE_SEARCH_QUERY_PATTERN.search(executable_code.code))
    ):
        query = match.group(2).replace('\\\\', '\\').replace('\\"', '"').replace("\\'", "'")
        return NativeToolCallPart(
            provider_name=provider_name,
            tool_name=FileSearchTool.kind,
            tool_call_id=tool_call_id,
            args={'query': query},
        )
    return _map_executable_code(executable_code, provider_name, tool_call_id)


def _file_search_enabled(model_request_parameters: ModelRequestParameters) -> bool:
    return any(isinstance(tool, FileSearchTool) for tool in model_request_parameters.native_tools)


def _map_code_execution_result(
    code_execution_result: CodeExecutionResult, provider_name: str, tool_call_id: str
) -> NativeToolReturnPart:
    return NativeToolReturnPart(
        provider_name=provider_name,
        tool_name=CodeExecutionTool.kind,
        content=code_execution_result.model_dump(mode='json', exclude_none=True),
        tool_call_id=tool_call_id,
    )


def _resolve_native_tool_name(tool: ToolCall | ToolResponse) -> str:
    if _is_media_processing_step(tool):
        return _MEDIA_PROCESSING_TOOL_NAME
    tool_type = tool.tool_type
    if tool_type is None:
        raise UnexpectedModelBehavior('Missing tool_type on native tool part')
    tool_name = _TOOL_TYPE_TO_NATIVE_TOOL_NAME.get(tool_type)
    if tool_name is None:  # pragma: no cover
        raise UnexpectedModelBehavior(f'Unknown tool type on native tool part: {tool_type!r}')
    return tool_name


def _map_tool_call(tool_call: ToolCall, provider_name: str) -> NativeToolCallPart:
    return NativeToolCallPart(
        provider_name=provider_name,
        tool_name=_resolve_native_tool_name(tool_call),
        tool_call_id=tool_call.id or _utils.generate_tool_call_id(),
        args=tool_call.args,
    )


def _map_tool_response(tool_response: ToolResponse, provider_name: str) -> NativeToolReturnPart:
    return NativeToolReturnPart(
        provider_name=provider_name,
        tool_name=_resolve_native_tool_name(tool_response),
        tool_call_id=tool_response.id or _utils.generate_tool_call_id(),
        content=tool_response.response,
    )


def _map_grounding_metadata_after_text(
    grounding_metadata: GroundingMetadata | None, provider_name: str, file_search_tool_call_ids: list[str]
) -> list[ModelResponsePart]:
    """Build the file and web search parts from the grounding metadata, without server-side tool invocation parts.

    Gemini sends the grounding metadata once, on the final chunk, after the text it grounds, so these parts come
    after the text in both streamed and complete responses. `file_search_tool_call_ids` are the ids of the calls that
    Gemini's `file_search.query()` executable code was mapped to, which only need their returns. Like the empty
    `tool_response`s on Gemini 3 (see `_fill_empty_file_search_return_content`), each gets all retrieved contexts.
    """
    parts: list[ModelResponsePart] = []
    if not file_search_tool_call_ids:
        file_search_call, file_search_return = _map_file_search_grounding_metadata(grounding_metadata, provider_name)
        if file_search_call and file_search_return:
            parts += [file_search_call, file_search_return]
    for tool_call_id in file_search_tool_call_ids:
        if file_search_return := _file_search_return_from_grounding_metadata(
            grounding_metadata, provider_name, tool_call_id
        ):
            parts.append(file_search_return)
    web_search_call, web_search_return = _map_grounding_metadata(grounding_metadata, provider_name)
    if web_search_call and web_search_return:
        parts += [web_search_call, web_search_return]
    return parts


def _web_search_sources(grounding_metadata: GroundingMetadata | None) -> list[dict[str, Any]]:
    grounding_chunks = grounding_metadata.grounding_chunks if grounding_metadata else None
    return [chunk.web.model_dump(mode='json') for chunk in grounding_chunks or [] if chunk.web]


def _fill_web_search_return_sources(item: NativeToolReturnPart, grounding_metadata: GroundingMetadata | None) -> None:
    """Add the web sources from the grounding metadata to the web_search return's content, as `sources`.

    The grounding metadata covers the whole response and doesn't say which search found which source, so they all go
    on the response's last web_search return. They're removed again when the return is sent back to Gemini.
    """
    if sources := _web_search_sources(grounding_metadata):
        content = item.content if _utils.is_str_dict(item.content) else {}
        item.content = {**content, 'sources': sources}


def _map_grounding_metadata(
    grounding_metadata: GroundingMetadata | None, provider_name: str
) -> tuple[NativeToolCallPart, NativeToolReturnPart] | tuple[None, None]:
    if grounding_metadata and (web_search_queries := grounding_metadata.web_search_queries):
        tool_call_id = _utils.generate_tool_call_id()
        return (
            NativeToolCallPart(
                provider_name=provider_name,
                tool_name=WebSearchTool.kind,
                tool_call_id=tool_call_id,
                args={'queries': web_search_queries},
            ),
            NativeToolReturnPart(
                provider_name=provider_name,
                tool_name=WebSearchTool.kind,
                tool_call_id=tool_call_id,
                content=_web_search_sources(grounding_metadata) if grounding_metadata.grounding_chunks else None,
            ),
        )
    else:
        return None, None


def _extract_file_search_retrieved_contexts(
    grounding_chunks: list[Any] | None,
) -> list[dict[str, Any]]:
    """Extract retrieved contexts from grounding chunks for file search.

    Returns an empty list if no retrieved contexts are found.
    """
    if not grounding_chunks:
        return []
    retrieved_contexts: list[dict[str, Any]] = []
    for chunk in grounding_chunks:
        if not chunk.retrieved_context:
            continue
        context_dict: dict[str, Any] = chunk.retrieved_context.model_dump(
            mode='json', exclude_none=True, by_alias=False
        )
        retrieved_contexts.append(context_dict)
    return retrieved_contexts


def _fill_empty_file_search_return_content(
    item: NativeToolReturnPart, grounding_metadata: GroundingMetadata | None
) -> None:
    """Fill an empty file_search `NativeToolReturnPart` from `grounding_metadata` in place.

    On Gemini 3+ the API returns explicit file_search `tool_call`/`tool_response` parts but leaves the
    `tool_response` content empty, delivering the retrieved contexts in `grounding_metadata` instead — in
    streaming, several chunks later. Metadata reconstruction is skipped when explicit parts are present (to
    avoid duplicate parts), so the contexts are recovered by filling the explicit part here. No-op for other
    tools or when the content is already set.
    """
    if item.tool_name != FileSearchTool.kind or item.content is not None:
        return
    grounding_chunks = grounding_metadata.grounding_chunks if grounding_metadata else None
    retrieved_contexts = _extract_file_search_retrieved_contexts(grounding_chunks)
    if retrieved_contexts:
        item.content = retrieved_contexts


def _file_search_return_from_grounding_metadata(
    grounding_metadata: GroundingMetadata | None, provider_name: str, tool_call_id: str
) -> NativeToolReturnPart | None:
    grounding_chunks = grounding_metadata.grounding_chunks if grounding_metadata else None
    if retrieved_contexts := _extract_file_search_retrieved_contexts(grounding_chunks):
        return NativeToolReturnPart(
            provider_name=provider_name,
            tool_name=FileSearchTool.kind,
            tool_call_id=tool_call_id,
            content=retrieved_contexts,
        )
    return None


def _map_file_search_grounding_metadata(
    grounding_metadata: GroundingMetadata | None, provider_name: str
) -> tuple[NativeToolCallPart, NativeToolReturnPart] | tuple[None, None]:
    tool_call_id = _utils.generate_tool_call_id()
    file_search_return = _file_search_return_from_grounding_metadata(grounding_metadata, provider_name, tool_call_id)
    if file_search_return is None:
        return None, None
    return (
        NativeToolCallPart(
            provider_name=provider_name,
            tool_name=FileSearchTool.kind,
            tool_call_id=tool_call_id,
            args={},
        ),
        file_search_return,
    )


def _map_url_context_metadata(
    url_context_metadata: UrlContextMetadata | None, provider_name: str
) -> tuple[NativeToolCallPart, NativeToolReturnPart] | tuple[None, None]:
    if url_context_metadata and (url_metadata := url_context_metadata.url_metadata):
        tool_call_id = _utils.generate_tool_call_id()
        # Extract URLs from the metadata
        urls = [meta.retrieved_url for meta in url_metadata if meta.retrieved_url]
        return (
            NativeToolCallPart(
                provider_name=provider_name,
                tool_name=WebFetchTool.kind,
                tool_call_id=tool_call_id,
                args={'urls': urls} if urls else None,
            ),
            NativeToolReturnPart(
                provider_name=provider_name,
                tool_name=WebFetchTool.kind,
                tool_call_id=tool_call_id,
                content=[meta.model_dump(mode='json') for meta in url_metadata],
            ),
        )
    else:
        return None, None
