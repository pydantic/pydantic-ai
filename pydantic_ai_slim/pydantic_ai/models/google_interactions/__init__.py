"""Google's stateless Interactions API."""

from __future__ import annotations

import base64
from collections.abc import AsyncGenerator, Generator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Literal, assert_never

import anyio
import httpx2
from pydantic import ConfigDict, JsonValue, TypeAdapter
from typing_extensions import TypedDict

from ... import _model_errors, _utils
from ..._file_input import KNOWN_DOCUMENT_MEDIA_TYPES, files_outside_media_types
from ..._http import DEFAULT_HTTP_TIMEOUT, LegacyHTTPStatusError as _LegacyHTTPStatusError
from ..._run_context import RunContext
from ..._thinking_part import render_replayed_thinking
from ...exceptions import ModelHTTPError, UnexpectedModelBehavior, UserError
from ...messages import (
    ERROR_OUTCOMES,
    BinaryContent,
    CachePoint,
    CompactionPart,
    DocumentMediaType,
    FilePart,
    FileUrl,
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    MultiModalContent,
    NativeToolCallPart,
    NativeToolReturnPart,
    SpeechPart,
    StructuredContent,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
)
from ...native_tools import (
    AbstractNativeTool,
    CodeExecutionTool,
    ComputerTool,
    FileSearchTool,
    ImageGenerationTool,
    MCPServerTool,
    WebFetchTool,
    WebSearchTool,
)
from ...profiles import ModelProfile, ModelProfileSpec, merge_profile
from ...profiles.google import (
    _IGNORED_SAMPLING_PARAMS,  # pyright: ignore[reportPrivateUsage]
    _OFFICE_DOCUMENT_MEDIA_TYPES,  # pyright: ignore[reportPrivateUsage]
    GoogleModelProfile,
    _google_cloud_rejects_office_documents,  # pyright: ignore[reportPrivateUsage]
    _with_google_cloud_sampling_params,  # pyright: ignore[reportPrivateUsage]
    google_interactions_model_profile,
)
from ...providers import Provider, infer_provider
from ...settings import ModelSettings, ThinkingEffort
from ...usage import RequestUsage
from .. import (
    Model,
    ModelRequestParameters,
    StreamedResponse,
    _download_item,  # pyright: ignore[reportPrivateUsage]
    _google_common,
    _sendable_request_parts,  # pyright: ignore[reportPrivateUsage]
    _unconverted_speech_part_error,  # pyright: ignore[reportPrivateUsage]
    _unprepared_part_error,  # pyright: ignore[reportPrivateUsage]
    _UnpreparedPart,  # pyright: ignore[reportPrivateUsage]
    _unprojected_instruction_delta_error,  # pyright: ignore[reportPrivateUsage]
    check_allow_model_requests,
    get_user_agent,
)
from .._tool_choice import resolve_tool_choice
from .._transport_errors import redact_echoed_header_value

try:
    from google.auth.exceptions import RefreshError, TransportError
    from google.genai import Client, __version__ as _genai_version, interactions as gi

    # Interactions uses separate compatibility errors that the public google.genai.errors does not export.
    from google.genai._gaos.lib.compat_errors import APIConnectionError, APIError, APIStatusError, APITimeoutError
    from google.genai._gaos.models import CreateInteractionRequestParam
    from google.genai.errors import ContinuationInterruptedError
    from google.genai.types import MediaResolution
except ImportError as _import_error:
    raise ImportError(
        'Please install `google-genai` to use the Google Interactions API: `pip install "pydantic-ai-slim[google]"`'
    ) from _import_error

from ..google import LatestGoogleModelNames
from ._replay import replay_step, step_index
from ._response import JSON_OBJECT, media_kind, process_response, replay_steps
from ._streaming import GoogleInteractionsStreamedResponse

__all__ = (
    'GoogleInteractionsModel',
    'GoogleInteractionsModelName',
    'GoogleInteractionsModelSettings',
    'GoogleInteractionsStreamedResponse',
)

GoogleInteractionsModelName = str | LatestGoogleModelNames
"""Possible Interactions model names.

The `Literal` lists the models to pick from, for autocomplete. Any other model id the Interactions API accepts works
too, as a `str`.
"""

_MODEL_NAME = TypeAdapter(gi.ModelParam)
_ERROR_LIST = TypeAdapter(list[JsonValue])
_GOOGLE_CLOUD_DOCUMENT_MEDIA_TYPES: frozenset[DocumentMediaType] = frozenset({'application/pdf', 'text/csv'})
_CONTENT_PARAM = TypeAdapter(gi.ContentParam, config=ConfigDict(arbitrary_types_allowed=True))
_RESPONSE_FORMAT = TypeAdapter(
    gi.CreateModelInteractionResponseFormatParam, config=ConfigDict(arbitrary_types_allowed=True)
)

_GENERATION_CONFIG = TypeAdapter(gi.GenerationConfigParam)
_EXTRA_BODY = TypeAdapter(dict[str, object])
_SAFETY_SETTINGS = TypeAdapter(list[gi.SafetySettingParam])
_LABELS = TypeAdapter(dict[str, str])
_SERVICE_TIER = TypeAdapter(gi.ServiceTier)
_STEPS = TypeAdapter(list[dict[str, JsonValue]])
_THINKING_LEVEL = TypeAdapter(gi.ThinkingLevel)
_THINKING_SUMMARIES = TypeAdapter(gi.ThinkingSummaries)
_IMAGE_SIZE = TypeAdapter(gi.ImageResponseFormatImageSize)
_IMAGE_MIME_TYPE = TypeAdapter(gi.ImageResponseFormatMimeType)
_NATIVE_TOOLS = TypeAdapter(list[gi.ToolParam], config=ConfigDict(arbitrary_types_allowed=True))
_VIDEO_RESOLUTION = TypeAdapter(MediaResolution)
_CONTENT_RESOLUTION = TypeAdapter(gi.MediaResolution)


class GoogleInteractionsModelSettings(ModelSettings, total=False):
    """Settings for Google's Interactions API.

    Sampling settings unsupported by this API (`top_k`, penalties, `logit_bias` and
    `parallel_tool_calls`) are ignored, and so is `max_retries`: the SDK has no per-request retry option.
    On the models `google_ignores_sampling_params` covers, `temperature` and `top_p` are ignored too.
    Explicit caching and token counting are unavailable.
    Models that use thinking budgets retain their default effort: Interactions exposes only thinking levels.

    These native Interactions settings are ignored by `GoogleModel`, except for the shared
    `google_labels` and `google_video_resolution`.
    Use the shared `thinking`, `thinking_summary`, and `service_tier` settings when switching
    between the two APIs.
    """

    google_interactions_thinking_level: gi.ThinkingLevel
    """Native thinking level; overrides the shared `thinking` setting."""
    google_interactions_thinking_summaries: gi.ThinkingSummaries
    """Whether the API includes thought summaries; overrides the shared `thinking_summary` setting."""
    google_interactions_safety_settings: list[gi.SafetySettingParam]
    """Safety settings in the Interactions API format. Support depends on the model and API."""
    google_interactions_response_format: gi.CreateModelInteractionResponseFormatParam
    """Native response format for text, image, audio or video generation.

    Structured output and `ImageGenerationTool` configure this automatically.
    Use inline delivery: video URI delivery requires server-side storage, which this model disables.
    """
    google_interactions_generation_config: gi.GenerationConfigParam
    """Additional typed generation configuration, including speech, transcription and video.

    Values override the corresponding shared model settings.
    """
    google_interactions_service_tier: gi.ServiceTier
    """Native service tier; overrides the shared `service_tier` setting, which Google Cloud requests ignore."""
    google_interactions_native_tools: list[gi.ToolParam]
    """Additional typed native tools, such as Google Maps and Vertex retrieval.

    Use `NativeTool` with the shared native-tool types when one represents the tool.
    """
    google_labels: dict[str, str]
    """Labels attached to the request."""
    google_video_resolution: MediaResolution
    """Default resolution for video inputs. Per-file `vendor_metadata` takes precedence."""


@dataclass(init=False)
class GoogleInteractionsModel(Model[Client]):
    """A Google model accessed through the Interactions API, with `store=False`.

    Select explicitly with `google-interactions:<model>`, or pass an existing Google provider.
    Every request sends the complete conversation, including signed thought and native-tool steps.
    This adapter does not store interactions or continue them by ID.
    """

    _model_name: GoogleInteractionsModelName = field(repr=False)
    unsupported_settings = frozenset(
        {'top_k', 'presence_penalty', 'frequency_penalty', 'logit_bias', 'parallel_tool_calls', 'max_retries'}
    )

    def __init__(
        self,
        model_name: GoogleInteractionsModelName,
        *,
        provider: Literal['google', 'google-cloud'] | Provider[Client] = 'google',
        profile: ModelProfileSpec | None = None,
        settings: GoogleInteractionsModelSettings | None = None,
    ):
        """Initialize an Interactions model using the existing Google provider and its client.

        Args:
            model_name: The public Google model ID.
            provider: Gemini API, Google Cloud, or a caller-configured Google provider.
            profile: Overrides for the model profile.
            settings: Default request settings.
        """
        self._model_name = model_name
        self._provider = infer_provider(provider) if isinstance(provider, str) else provider
        super().__init__(settings=settings, profile=profile)

    @property
    def client(self) -> Client:
        return self._provider.client

    @property
    def model_name(self) -> GoogleInteractionsModelName:
        """The model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The model provider."""
        return self._provider.name

    @property
    def base_url(self) -> str:
        return self._provider.base_url

    def _provider_model_profile(self) -> ModelProfile:
        model_name = self.model_name.rsplit('/', 1)[-1]
        return self._provider._configured_model_profile(model_name) or {}  # pyright: ignore[reportPrivateUsage]

    def _instance_profile_defaults(self, profile: ModelProfile) -> ModelProfile:
        """Add the Interactions API's profile, and `deprecation` from the schedule of the API the client reaches.

        `google_supports_computer_use` is turned off on Google Cloud, as `GoogleModel` turns it off there, so a
        `ComputerTool` error names `GoogleModel` only where it sends the tool. On Google Cloud,
        `supported_document_media_types` is also narrowed to PDF and CSV, plus Office files for the models Google
        documents as reading them there.
        `supports_system_prompts_before_user_turn` is turned off there too: a `system_input` step is verified only on
        the Gemini API.

        On Google Cloud, Gemini 3.5 Flash and Flash-Lite keep sending `temperature` and `top_p`, as Google Cloud
        documents the sampling parameters ignored only from Gemini 3.6 Flash on
        (<https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/content-generation-parameters>).
        A user who has checked a model on Google Cloud can turn the omission back on with `profile=`.
        """
        profile = merge_profile(profile, google_interactions_model_profile(self.model_name))
        google_cloud = bool(self.client.vertexai)
        if google_cloud:
            document_media_types = profile.get('supported_document_media_types', KNOWN_DOCUMENT_MEDIA_TYPES)
            readable_documents = _GOOGLE_CLOUD_DOCUMENT_MEDIA_TYPES
            if not _google_cloud_rejects_office_documents(self.model_name):
                readable_documents = readable_documents | _OFFICE_DOCUMENT_MEDIA_TYPES
            profile = merge_profile(
                profile,
                GoogleModelProfile(
                    google_supports_computer_use=False,
                    supports_system_prompts_before_user_turn=False,
                    # On Google Cloud, a document `content` part takes only PDF, CSV and Office files ("Only
                    # application/pdf, text/csv, and supported Office/OpenDocument MIME types are supported",
                    # `tests/models/test_file_format_support.py`). Office files are dropped for the models Google
                    # documents as not reading them, which `_google_cloud_rejects_office_documents` names.
                    supported_document_media_types=document_media_types & readable_documents,
                ),
            )
            profile = _with_google_cloud_sampling_params(profile, self.model_name)
        return _google_common.with_deprecation(self.model_name, profile, google_cloud=google_cloud)

    def _unsupported_settings(self) -> frozenset[str]:
        """Extend the class-level ignores with the sampling params this model ignores (see the profile)."""
        unsupported = self.unsupported_settings
        if self.profile.get('google_ignores_sampling_params', False):
            unsupported = unsupported | _IGNORED_SAMPLING_PARAMS
        return unsupported

    @cached_property
    def profile(self) -> GoogleModelProfile:
        """The model profile.

        On the Gemini API, `gemini-3.1-flash-image` and `gemini-nano-banana-2.1` get the thinking levels that API
        enforces for them, as on `GoogleModel`, unless the provider or the `profile=` argument sets
        `google_thinking_levels`.
        `ImageGenerationTool` is only supported when `supports_image_output` is true.
        """
        profile = GoogleModelProfile(**super().profile)
        if not self.client.vertexai:
            profile = _google_common.with_gemini_api_thinking_levels(self.model_name.rsplit('/', 1)[-1], profile)
        if not profile.get('supports_image_output', False):
            return GoogleModelProfile(
                **merge_profile(
                    profile,
                    ModelProfile(
                        supported_native_tools=profile.get('supported_native_tools', self.supported_native_tools())
                        - {ImageGenerationTool}
                    ),
                )
            )
        return profile

    def _refresh_http_client(self) -> None:
        # The SDK caches its transport on the lazy Interactions resource, so owned-client refresh must invalidate it.
        resource = self.client.aio._interactions  # pyright: ignore[reportPrivateUsage]
        previous = self.client._api_client._async_httpx_client  # pyright: ignore[reportPrivateUsage]
        super()._refresh_http_client()
        current = self.client._api_client._async_httpx_client  # pyright: ignore[reportPrivateUsage]
        if resource is not None and current is not previous and resource.sdk_configuration.async_client is previous:
            self.client.aio._interactions = None  # pyright: ignore[reportPrivateUsage]

    async def _prepare_client(self) -> None:
        api_client = self.client._api_client  # pyright: ignore[reportPrivateUsage]
        if self.client.vertexai and not api_client.api_key:
            # Interactions calls the synchronous token provider even from its async request path.
            # Resolve and refresh ADC outside the event loop before the SDK reads the cached token.
            await anyio.to_thread.run_sync(api_client._access_token)  # pyright: ignore[reportPrivateUsage]

    @classmethod
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        """Return the set of native tool types this model can handle."""
        return frozenset(
            {WebSearchTool, WebFetchTool, CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool}
        )

    def unsupported_native_tool_settings(self, native_tool: AbstractNativeTool) -> frozenset[str]:
        """Return all of `native_tool`'s restricting settings, as Interactions' native tools apply none of them."""
        return native_tool.restricting_settings

    def prepare_request(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> tuple[ModelSettings | None, ModelRequestParameters]:
        # Check before base validation so a computer use model points at `GoogleModel`, which sends the tool, not the
        # generic error.
        if self.profile.get('google_supports_computer_use', False) and _google_common.rejects_native_tool(
            self, model_request_parameters, ComputerTool
        ):
            # The `google:` prefix uses the Gemini API, so a Google Cloud model isn't pointed at it.
            prefix = '' if self.client.vertexai else ', with the `google:` prefix,'
            raise UserError(
                f'`ComputerTool` is not supported by `GoogleInteractionsModel`. Use `GoogleModel`{prefix} for computer '
                f'use with {self.model_name!r}.'
            )
        return super().prepare_request(model_settings, model_request_parameters)

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        raise NotImplementedError(
            'Token counting ahead of the request is not supported by `GoogleInteractionsModel`, as the Interactions '
            'API has no token-counting endpoint. Use `GoogleModel` to count tokens.'
        )

    def _no_batch_api_message(self) -> str:
        return (
            f'`GoogleInteractionsModel` {self.model_name!r} has no batch API: batch it with `GoogleModel` through the '
            'Gemini API, with the `google:` provider.'
        )

    def _settings_overriding_thinking(self, model_settings: Mapping[str, object]) -> tuple[str, ...]:
        overrides: list[str] = []
        if 'google_interactions_thinking_level' in model_settings:
            overrides.append('google_interactions_thinking_level')
        if 'google_interactions_generation_config' in model_settings:
            config = _GENERATION_CONFIG.validate_python(model_settings['google_interactions_generation_config'])
            if 'thinking_level' in config:
                overrides.append('google_interactions_generation_config')
        return tuple(overrides)

    def _settings_overriding_thinking_summary(self, model_settings: Mapping[str, object]) -> tuple[str, ...]:
        overrides: list[str] = []
        if 'google_interactions_thinking_summaries' in model_settings:
            overrides.append('google_interactions_thinking_summaries')
        if 'google_interactions_generation_config' in model_settings:
            config = _GENERATION_CONFIG.validate_python(model_settings['google_interactions_generation_config'])
            if 'thinking_summaries' in config:
                overrides.append('google_interactions_generation_config')
        return tuple(overrides)

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        check_allow_model_requests()
        model_settings, params = self.prepare_request(model_settings, model_request_parameters)
        request, steps = await self._build_request(messages, model_settings or {}, params)
        with self._map_api_errors():
            with self._map_credential_errors():
                await self._prepare_client()
                response = await self.client.aio.interactions.create(
                    request=self._create_request(request), **self._http_options(model_settings or {}, steps)
                )
        if not isinstance(response, gi.Interaction):
            raise UnexpectedModelBehavior('Expected a non-streaming Google interaction.')
        return process_response(
            response,
            self.model_name,
            self.system,
            self.base_url,
            self._canonical_system_stamp,
            web_search_billed_per_prompt=self.profile.get('google_web_search_billed_per_prompt', False),
        )

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[object] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        check_allow_model_requests()
        model_settings, params = self.prepare_request(model_settings, model_request_parameters)
        request, steps = await self._build_request(messages, model_settings or {}, params)
        request['stream'] = True
        with self._map_api_errors():
            with self._map_credential_errors():
                await self._prepare_client()
                response = await self.client.aio.interactions.create(
                    request=self._create_request(request), **self._http_options(model_settings or {}, steps)
                )
            if isinstance(response, gi.Interaction):
                raise UnexpectedModelBehavior('Expected a streaming Google interaction.')
            stream = GoogleInteractionsStreamedResponse(
                params,
                response,
                self.model_name,
                self.system,
                self.base_url,
                _close_response=response.close,
                _web_search_billed_per_prompt=self.profile.get('google_web_search_billed_per_prompt', False),
                _mcp_server_names=frozenset(
                    name
                    for tool in request.get('tools', [])
                    if tool['type'] == 'mcp_server' and (name := tool.get('name'))
                ),
            )
            stream.canonical_system = self._canonical_system_stamp
            try:
                yield stream
            finally:
                await stream.close_stream()

    @contextmanager
    def _map_credential_errors(self) -> Generator[None]:
        """Map a failed credential refresh while a request is sent.

        This is separate from `_map_api_errors`, which also spans the `yield` of `request_stream`, where a caller's
        own google-auth errors must pass through unchanged.
        """
        try:
            yield
        except (TransportError, RefreshError) as e:
            raise _google_common.map_google_credential_error(self.model_name, e) from e

    @contextmanager
    def _map_api_errors(self) -> Generator[None]:
        try:
            yield
        except (APIError, ContinuationInterruptedError) as exc:
            # A request that fails after google-genai continued a long decode raises `ContinuationInterruptedError`,
            # with the request's own error as its cause.
            error = exc.__cause__ if isinstance(exc, ContinuationInterruptedError) else exc
            if isinstance(error, APITimeoutError):
                raise _model_errors.connection_error(
                    self.model_name, redact_echoed_header_value(str(error)), error, timeout=True
                ) from exc
            elif isinstance(error, APIConnectionError):
                # A deprecated legacy `httpx.AsyncClient` raises its own status error, which google-genai wraps
                # in an `APIConnectionError`. TODO(v3): drop it, along with legacy `httpx.AsyncClient` support.
                if isinstance(error.__cause__, httpx2.HTTPStatusError | _LegacyHTTPStatusError):
                    response = error.__cause__.response
                    body, _, text = _model_errors.transport_error_body(response)
                    raise self._status_error(response.status_code, body, dict(response.headers), text) from exc
                raise _model_errors.connection_error(
                    self.model_name, redact_echoed_header_value(str(error)), error, timeout=False
                ) from exc
            elif isinstance(error, APIStatusError):
                headers = dict(error.response.headers)
                raise self._status_error(error.response.status_code, error.body, headers, str(error)) from exc
            elif isinstance(error, APIError):
                raise _model_errors.stream_error(self.model_name, str(error), error.body) from exc
            elif isinstance(error, TransportError | RefreshError):
                # Only a `ContinuationInterruptedError` cause gets here. Catching google-auth's errors in this
                # method's `except` would also map a caller's own, thrown into `request_stream`'s `yield`.
                raise _google_common.map_google_credential_error(self.model_name, error) from exc
            raise

    def _status_error(
        self, status_code: int, body: object, headers: dict[str, str], fallback_message: str
    ) -> ModelHTTPError:
        # Google's API layer, which rejects keys and quotas before Interactions sees the request, sends its error
        # wrapped in a list.
        if isinstance(body, list):
            items = _ERROR_LIST.validate_python(body)
            body = items[0] if len(items) == 1 else items
        error = body.get('error', body) if _utils.is_str_dict(body) else body
        status = error.get('status') if _utils.is_str_dict(error) else None
        code = error.get('code') if _utils.is_str_dict(error) else None
        status = status if isinstance(status, str) else None
        code = str(code) if isinstance(code, str | int) else None
        message = error.get('message') if _utils.is_str_dict(error) else None
        # Interactions' own errors name a lowercase `code` such as `invalid_request` where Google's API layer sends an
        # RPC `status`; neither spelling of one matches the other's categories.
        return _model_errors.google_status_error(
            self.model_name,
            status_code=status_code,
            status=status or code,
            message=message if isinstance(message, str) else fallback_message,
            body=body,
            headers=headers,
        )

    def _create_request(self, body: gi.CreateModelInteractionParam) -> CreateInteractionRequestParam:
        """The `request` for `interactions.create`, the one place it reads a per-request API version from.

        A client the caller built on the SDK's default API version is sent to `v1beta`, as `GoogleModel` sends it, and
        the SDK keeps the version on the requests that continue a long decode.
        """
        request: CreateInteractionRequestParam = {'body': body}
        if (api_version := _google_common.caller_api_version(self.client)) is not None:
            request['api_version'] = api_version
        return request

    def _http_options(self, settings: ModelSettings, steps: list[dict[str, JsonValue]]) -> _HttpOptions:
        headers = dict(settings.get('extra_headers', {}))
        # The SDK sends its own lowercase `user-agent` and merges per-request headers by exact name, so only a
        # lowercase line replaces it; any other spelling would go out as a second `User-Agent` line.
        caller_user_agents = [headers.pop(name) for name in [*headers] if name.lower() == 'user-agent']
        sdk_user_agent = self.client.aio.interactions.sdk_configuration.user_agent
        headers['user-agent'] = (
            ' '.join(filter(None, caller_user_agents)).strip() or sdk_user_agent
            if caller_user_agents
            else f'{sdk_user_agent} {get_user_agent()}'
        )
        http_options_timeout_ms = self.client._api_client._http_options.timeout  # pyright: ignore[reportPrivateUsage]
        # The Interactions SDK never sends `X-Server-Timeout`, so without this a long decode is cut off mid-stream.
        _google_common.set_server_timeout(headers, http_options_timeout_ms)
        options: _HttpOptions = {'extra_headers': headers}
        timeout = settings.get('timeout')
        http_client = self.client.aio.interactions.sdk_configuration.async_client
        # google-genai 2.x builds a request that sets no timeout with legacy HTTPX's `USE_CLIENT_DEFAULT`, which an
        # HTTPX2 client rejects. Send the HTTPX2 client's read timeout, or the default, to every phase instead, as
        # `BaseGoogleProvider._build_http_options` pins it for an `http_client`.
        # TODO: remove once the `google` extra requires `google-genai>=3` (https://github.com/pydantic/pydantic-ai/issues/12732).
        if (
            timeout is None
            and http_options_timeout_ms is None
            and isinstance(http_client, httpx2.AsyncClient)
            and int(_genai_version.split('.', 1)[0]) < 3
        ):
            timeout = http_client.timeout.read or DEFAULT_HTTP_TIMEOUT
        if timeout is not None:
            # google-genai applies a `Timeout` to each request it continues a long decode in. A number would bound the
            # whole call instead, and a stream would check it before each event.
            options['timeout'] = (
                httpx2.Timeout(timeout)
                if isinstance(timeout, (int, float))
                else httpx2.Timeout(connect=timeout.connect, read=timeout.read, write=timeout.write, pool=timeout.pool)
            )
        if (extra_body := settings.get('extra_body')) is not None:
            options['extra_body'] = _EXTRA_BODY.validate_python(extra_body)
        # The SDK's StepParam drops replay fields it has not typed yet, including MCP signatures.
        # Merge the validated steps after SDK serialization so every opaque field survives.
        options['extra_body'] = {**options.get('extra_body', {}), 'input': steps, 'store': False}
        return options

    async def _build_request(
        self, messages: list[ModelMessage], settings: ModelSettings, params: ModelRequestParameters
    ) -> tuple[gi.CreateModelInteractionParam, list[dict[str, JsonValue]]]:
        video_resolution = (
            _VIDEO_RESOLUTION.validate_python(settings['google_video_resolution'])
            if 'google_video_resolution' in settings
            else None
        )
        instructions, steps = await self._map_messages(messages, params, video_resolution=video_resolution)
        request: gi.CreateModelInteractionParam = {
            'model': _MODEL_NAME.validate_python(self.model_name),
            'store': False,
        }
        if instructions:
            request['system_instruction'] = '\n\n'.join(instructions)
        response_format: gi.CreateModelInteractionResponseFormatParam | None
        tools, response_format = self._map_tools(params)
        if 'google_interactions_native_tools' in settings:
            tools.extend(_NATIVE_TOOLS.validate_python(settings['google_interactions_native_tools']))
        if tools:
            request['tools'] = tools
        config = self._generation_config(settings, params)
        if config:
            request['generation_config'] = config
        response_format = self._response_format(settings, params, response_format)
        if response_format is not None:
            request['response_format'] = response_format
        if 'google_interactions_safety_settings' in settings:
            request['safety_settings'] = _SAFETY_SETTINGS.validate_python(
                settings['google_interactions_safety_settings']
            )
        if 'google_labels' in settings:
            request['labels'] = _LABELS.validate_python(settings['google_labels'])
        tier = settings.get('google_interactions_service_tier')
        # Google Cloud documents Flex and Priority only as headers that use Provisioned Throughput first, and its one
        # body tier, `deferred`, only for stored background requests. A body tier could silently skip that reserved
        # capacity, so the shared setting applies on the Gemini API only.
        if tier is None and not self.client.vertexai:
            tier = {'default': 'standard', 'flex': 'flex', 'priority': 'priority'}.get(
                settings.get('service_tier', 'auto')
            )
        if tier is not None:
            request['service_tier'] = _SERVICE_TIER.validate_python(tier)
        return request, _STEPS.validate_python(steps)

    def _response_format(
        self,
        settings: ModelSettings,
        params: ModelRequestParameters,
        response_format: gi.CreateModelInteractionResponseFormatParam | None,
    ) -> gi.CreateModelInteractionResponseFormatParam | None:
        if params.allow_image_output and response_format is None:
            response_format = [{'type': 'image'}, {'type': 'text'}] if params.allow_text_output else {'type': 'image'}
        if params.output_mode == 'native':
            assert params.output_object is not None
            response_format = {
                'type': 'text',
                'mime_type': 'application/json',
                'schema_': _google_common.map_response_schema(params.output_object),
            }
        elif params.output_mode == 'prompted':
            response_format = {'type': 'text', 'mime_type': 'application/json'}
        if 'google_interactions_response_format' in settings:
            response_format = _RESPONSE_FORMAT.validate_python(settings['google_interactions_response_format'])
        return response_format

    def _generation_config(self, settings: ModelSettings, params: ModelRequestParameters) -> gi.GenerationConfigParam:
        config: gi.GenerationConfigParam = {}
        ignored = self._unsupported_settings()
        for key in ('temperature', 'top_p', 'max_tokens', 'stop_sequences', 'seed'):
            if key in settings and key not in ignored:
                native_key = 'max_output_tokens' if key == 'max_tokens' else key
                config.update(_GENERATION_CONFIG.validate_python({native_key: settings.get(key)}))
        config.update(self._thinking_config(params.thinking, settings.get('thinking_summary')))
        if 'google_interactions_thinking_level' in settings:
            config['thinking_level'] = _THINKING_LEVEL.validate_python(settings['google_interactions_thinking_level'])
        if 'google_interactions_thinking_summaries' in settings:
            config['thinking_summaries'] = _THINKING_SUMMARIES.validate_python(
                settings['google_interactions_thinking_summaries']
            )
        if params.declared_tool_defs:
            config['tool_choice'] = self._tool_choice(settings, params)
        if 'google_interactions_generation_config' in settings:
            config.update(_GENERATION_CONFIG.validate_python(settings['google_interactions_generation_config']))
        return config

    def _tool_choice(self, settings: ModelSettings, params: ModelRequestParameters) -> gi.ToolChoiceParam:
        choice = resolve_tool_choice(settings, params)
        modes: dict[Literal['auto', 'none', 'required'], gi.ToolChoiceType] = {
            'auto': 'auto',
            'none': 'none',
            'required': 'any',
        }
        if self.profile.get('google_supports_strict_tool_definition') and not any(
            tool.strict is False for tool in params.declared_tool_defs.values()
        ):
            modes['auto'] = 'validated'
        if isinstance(choice, tuple):
            mode, names = choice
            return {'allowed_tools': {'mode': modes[mode], 'tools': sorted(names)}}
        else:
            return modes[choice]

    def _thinking_config(
        self, thinking: ThinkingEffort | bool | None, thinking_summary: bool | None = None
    ) -> gi.GenerationConfigParam:
        config: gi.GenerationConfigParam = {}
        if thinking is None:
            return config
        if thinking_summary is None:
            thinking_summary = thinking is not False
        config['thinking_summaries'] = 'auto' if thinking_summary else 'none'
        if thinking is not True and self.profile.get('google_supports_thinking_level', True):
            effort = 'minimal' if thinking is False else thinking
            level = _google_common.resolve_google_thinking_level(effort, self.profile)
            config['thinking_level'] = _THINKING_LEVEL.validate_python(level.lower())
        return config

    def _map_tools(
        self, params: ModelRequestParameters
    ) -> tuple[list[gi.ToolParam], gi.CreateModelInteractionResponseFormatParam | None]:
        tools: list[gi.ToolParam] = [
            {
                'type': 'function',
                'name': tool.name,
                'description': tool.description or '',
                'parameters': tool.parameters_json_schema,
            }
            for tool in params.declared_tool_defs.values()
        ]
        response_format: gi.CreateModelInteractionResponseFormatParam | None = None
        for tool in params.native_tools:
            match tool:
                case WebSearchTool():
                    tools.append({'type': 'google_search'})
                case WebFetchTool():
                    tools.append({'type': 'url_context'})
                case CodeExecutionTool():
                    tools.append({'type': 'code_execution'})
                case FileSearchTool():
                    tools.append(self._map_file_search_tool(tool))
                case MCPServerTool():
                    tools.append(self._map_mcp_tool(tool))
                case ImageGenerationTool():
                    image_format = self._map_image_generation_tool(tool)
                    response_format = [image_format, {'type': 'text'}] if params.allow_text_output else image_format
                case _:
                    raise UserError(f'`{type(tool).__name__}` is not supported by `GoogleInteractionsModel`.')
        return tools, response_format

    def _map_file_search_tool(self, tool: FileSearchTool) -> gi.FileSearchParam:
        file_search: gi.FileSearchParam = {
            'type': 'file_search',
            'file_search_store_names': list(tool.file_store_ids),
        }
        if tool.max_num_results is not None:
            file_search['top_k'] = tool.max_num_results
        return file_search

    def _map_mcp_tool(self, tool: MCPServerTool) -> gi.MCPServerParam:
        mcp: gi.MCPServerParam = {'type': 'mcp_server', 'url': tool.url, 'name': tool.id}
        if tool.headers:
            mcp['headers'] = tool.headers
        if tool.authorization_token:
            # The token is bare, as OpenAI, Anthropic and xAI take it; Interactions forwards `headers` as given.
            mcp['headers'] = {**mcp.get('headers', {}), 'Authorization': f'Bearer {tool.authorization_token}'}
        if tool.allowed_tools is not None:
            mcp['allowed_tools'] = [{'tools': tool.allowed_tools}]
        return mcp

    def _map_image_generation_tool(self, tool: ImageGenerationTool) -> gi.ImageResponseFormatParam:
        image_format: gi.ImageResponseFormatParam = {'type': 'image'}
        if tool.aspect_ratio:
            image_format['aspect_ratio'] = tool.aspect_ratio
        if tool.size not in (None, 'auto'):
            image_format['image_size'] = _IMAGE_SIZE.validate_python(tool.size)
        if tool.output_format not in (None, 'png'):
            image_format['mime_type'] = _IMAGE_MIME_TYPE.validate_python(f'image/{tool.output_format}')
        return image_format

    def _owns_native_tool_part(self, response: ModelResponse, part: NativeToolCallPart | NativeToolReturnPart) -> bool:
        # A part from `GoogleModel` shares the canonical system but comes from another API: only a part this API
        # returned carries its step's index.
        return super()._owns_native_tool_part(response, part) and step_index(part) is not None

    def _replays_native_tool_part(
        self, response: ModelResponse, part: NativeToolCallPart | NativeToolReturnPart
    ) -> bool:
        # Only a part that carries its Interactions step goes back.
        return 'type' in (part.provider_details or {}) and self.accepts_stateless_artifacts(response, part)

    async def _map_messages(
        self,
        messages: list[ModelMessage],
        params: ModelRequestParameters,
        *,
        video_resolution: MediaResolution | None = None,
    ) -> tuple[list[str], list[gi.StepParam | dict[str, JsonValue]]]:
        context = _MapMessagesContext(video_resolution=video_resolution)
        first_request = True
        for message in messages:
            if isinstance(message, ModelRequest):
                await self._map_request(message, context, first_request=first_request)
                first_request = False
            elif isinstance(message, ModelResponse):
                context.steps.extend(await self._map_model_response(message, context))
            else:
                assert_never(message)
        if parts := self._get_instruction_parts(messages, params):
            context.instructions.extend(part.content for part in parts)
        return context.instructions, context.steps

    async def _map_request(self, message: ModelRequest, context: _MapMessagesContext, *, first_request: bool) -> None:
        request_start = len(context.steps)
        # The first request's opening system prompts are the standing prompt, which `system_instruction` carries.
        context.in_standing_prompt = first_request
        for part in _sendable_request_parts(message.parts):
            await self._map_request_part(part, context)
            if not isinstance(part, SystemPromptPart):
                context.in_standing_prompt = False
        if context.system_input:
            self._add_system_input_step(context, request_start)
        if context.tool_files:
            context.steps.append({'type': 'user_input', 'content': context.tool_files})
            context.tool_files = []

    def _add_system_input_step(self, context: _MapMessagesContext, request_start: int) -> None:
        """Send a request's mid-conversation system prompts as one `system_input` step, right before its `user_input`.

        The API takes the step only directly before a `user_input` step, and
        `Model.prepare_messages` leaves a system prompt in that position only (see the profile's
        `supports_system_prompts_before_user_turn`); it renders every other one as a `<system>` block. This never
        renders a block itself: a request with no `user_input` step, which only messages `prepare_messages` didn't
        place can have, sends its system prompts in `system_instruction` instead, as on models without the step.
        """
        prompts, context.system_input = context.system_input, []
        texts = [text for text in prompts if text]
        if not texts:
            return
        at = next(
            (i for i in range(request_start, len(context.steps)) if context.steps[i].get('type') == 'user_input'), None
        )
        if at is None:
            context.instructions.extend(prompts)
            return
        step: dict[str, JsonValue] = {'type': 'system_input', 'content': [{'type': 'text', 'text': '\n\n'.join(texts)}]}
        context.steps.insert(at, step)

    async def _map_request_part(self, part: ModelRequestPart, context: _MapMessagesContext) -> None:
        if isinstance(part, _UnpreparedPart):
            raise _unprepared_part_error(part)
        match part:
            case SystemPromptPart():
                native = self._sends_system_prompts_before_user_turn and not context.in_standing_prompt
                (context.system_input if native else context.instructions).append(part.content)
            case UserPromptPart():
                if content := await self._map_user_prompt(part, context):
                    context.steps.append({'type': 'user_input', 'content': content})
            case ToolReturnPart():
                result, files = await self._map_tool_return(part, context)
                context.steps.append(result)
                context.tool_files.extend(files)
            case InstructionBaselinePart() | InstructionDeltaPart():
                raise _unprojected_instruction_delta_error()
            case SpeechPart():
                raise _unconverted_speech_part_error()
            case _:
                assert_never(part)

    async def _map_user_prompt(self, part: UserPromptPart, context: _MapMessagesContext) -> list[gi.ContentParam]:
        if isinstance(part.content, str):
            return [{'type': 'text', 'text': part.content}] if part.content else []
        content: list[gi.ContentParam] = []
        for item in part.content:
            if isinstance(item, str):
                if item:
                    content.append({'type': 'text', 'text': item})
            elif isinstance(item, (TextContent, StructuredContent)):
                content.append({'type': 'text', 'text': item.content})
            elif isinstance(item, CachePoint):
                continue
            elif isinstance(item, (FileUrl, BinaryContent, UploadedFile)):
                content.append(await self._map_file(item, context))
            else:
                assert_never(item)
        return content

    async def _map_file(
        self, item: FileUrl | BinaryContent | UploadedFile, context: _MapMessagesContext
    ) -> gi.ContentParam:
        if isinstance(item, UploadedFile):
            _utils.validate_uploaded_file_provider(
                item, system=self.canonical_system, model_type_name=type(self).__name__
            )
            if self.client.vertexai:
                if not item.file_id.startswith('gs://'):
                    raise UserError('UploadedFile for Google Interactions on Google Cloud must use a GCS URI (gs://).')
            elif not item.file_id.startswith('https://'):
                raise UserError(
                    'UploadedFile for Google Interactions on the Gemini API must use an HTTPS URI (https://).'
                )
            value: dict[str, object] = {'uri': item.file_id, 'mime_type': item.media_type}
        elif isinstance(item, BinaryContent):
            value = {'data': base64.b64encode(item.data).decode(), 'mime_type': item.media_type}
        else:
            if item.force_download:
                downloaded = await _download_item(item, data_format='bytes')
                value = {'data': base64.b64encode(downloaded['data']).decode(), 'mime_type': downloaded['data_type']}
            else:
                value = {'uri': item.url, 'mime_type': item.media_type}
        value['type'] = media_kind(str(value['mime_type']))
        self._apply_file_metadata(value, item.vendor_metadata or {}, context.video_resolution)
        return _CONTENT_PARAM.validate_python(value)

    def _apply_file_metadata(
        self, value: dict[str, object], metadata: Mapping[str, object], video_resolution: MediaResolution | None
    ) -> None:
        if value['type'] == 'video':
            self._apply_video_metadata(value, metadata, video_resolution)
        if 'media_resolution' in metadata:
            resolution = metadata['media_resolution']
            level = resolution.get('level') if _utils.is_str_dict(resolution) else resolution
            name = level.removeprefix('MEDIA_RESOLUTION_').lower() if isinstance(level, str) else None
            # Interactions has no `unspecified` level and rejects it, where `GoogleModel` keeps the default.
            if name is not None and name != 'unspecified':
                value['resolution'] = _CONTENT_RESOLUTION.validate_python(name)
        if 'media_processing' in metadata:
            value['processing'] = metadata['media_processing']

    def _apply_video_metadata(
        self, value: dict[str, object], metadata: Mapping[str, object], video_resolution: MediaResolution | None
    ) -> None:
        processing: dict[str, object] = {
            key: metadata[key] for key in ('start_offset', 'end_offset', 'fps') if key in metadata
        }
        if processing:
            value['processing'] = {'type': 'static', **processing}
        if video_resolution is not None and video_resolution != MediaResolution.MEDIA_RESOLUTION_UNSPECIFIED:
            value['resolution'] = _CONTENT_RESOLUTION.validate_python(
                video_resolution.value.removeprefix('MEDIA_RESOLUTION_').lower()
            )

    def _tool_files_named_by_identifier(self, part: ToolReturnPart) -> Sequence[MultiModalContent]:
        return files_outside_media_types(
            part.files, self.profile.get('google_supported_mime_types_in_tool_returns', ())
        )

    async def _map_tool_return(
        self, part: ToolReturnPart, context: _MapMessagesContext
    ) -> tuple[dict[str, JsonValue], list[gi.ContentParam]]:
        content: list[gi.ContentParam] = []
        fallback_files: list[MultiModalContent] = []
        supported_mime_types = self.profile.get('google_supported_mime_types_in_tool_returns', ())
        for item in part.content_items(mode='str', wrap_if_error=False):
            if isinstance(item, str):
                content.append({'type': 'text', 'text': item})
            elif item.media_type in supported_mime_types:
                content.append(await self._map_file(item, context))
            else:
                fallback_files.append(item)
        files: list[gi.ContentParam] = []
        if fallback_files:
            text, user_content = replace(part, content=fallback_files).model_response_str_and_user_content(
                wrap_if_error=False
            )
            content.append({'type': 'text', 'text': text})
            files = await self._map_user_prompt(UserPromptPart(user_content), context)
        result: _FunctionResultStep = {
            'type': 'function_result',
            'name': part.tool_name,
            'call_id': part.tool_call_id,
            'is_error': part.outcome in ERROR_OUTCOMES,
            'result': content,
        }
        return JSON_OBJECT.validate_python(result), files

    async def _map_model_response(
        self, message: ModelResponse, context: _MapMessagesContext
    ) -> list[gi.StepParam | dict[str, JsonValue]]:
        original = replay_steps(message) if self.accepts_stateless_artifacts(message) else None
        groups = self._replay_groups(message, original) if original is not None else {}
        steps: list[gi.StepParam | dict[str, JsonValue]] = []
        sent: set[int] = set()
        signed = False
        for part in message.parts:
            index = step_index(part)
            if original is not None and index in groups:
                assert index is not None
                if index in sent:
                    continue
                sent.add(index)
                added = [replay_step(original[index], groups[index])]
            else:
                added = await self._map_response_part(message, part, context, signed=signed)
            steps.extend(added)
            signed = signed or any(step.get('signature') or step.get('type') == 'function_call' for step in added)
        return steps

    def _replay_groups(
        self, message: ModelResponse, original: list[dict[str, JsonValue]]
    ) -> dict[int, list[ModelResponsePart]]:
        groups: dict[int, list[ModelResponsePart]] = {}
        for part in message.parts:
            index = step_index(part)
            if index is not None and 0 <= index < len(original) and self.accepts_stateless_artifacts(message, part):
                groups.setdefault(index, []).append(part)
        return groups

    async def _map_response_part(
        self, message: ModelResponse, part: ModelResponsePart, context: _MapMessagesContext, *, signed: bool
    ) -> list[gi.StepParam | dict[str, JsonValue]]:
        if isinstance(part, CompactionPart):
            return []
        steps: list[gi.StepParam | dict[str, JsonValue]] = []
        if part.provider_details and self.accepts_stateless_artifacts(message, part):
            signature = part.provider_details.get('thought_signature')
            if isinstance(signature, str):
                steps.append({'type': 'thought', 'signature': signature})
        match part:
            case TextPart():
                if part.content:
                    steps.append({'type': 'model_output', 'content': [{'type': 'text', 'text': part.content}]})
            case ThinkingPart():
                steps.extend(self._map_thinking_part(message, part))
            case ToolCallPart():
                steps.append(self._map_tool_call_part(part, signed=signed or bool(steps)))
            case FilePart():
                steps.append({'type': 'model_output', 'content': [await self._map_file(part.content, context)]})
            case NativeToolCallPart() | NativeToolReturnPart():
                steps.extend(self._map_native_part(message, part))
            case SpeechPart():
                raise _unconverted_speech_part_error()
            case _:
                assert_never(part)
        return steps

    def _map_tool_call_part(self, part: ToolCallPart, *, signed: bool) -> dict[str, JsonValue]:
        step: dict[str, JsonValue] = {
            'type': 'function_call',
            'id': part.tool_call_id,
            'name': part.tool_name,
            'arguments': JSON_OBJECT.validate_python(part.args_as_dict()),
        }
        if not signed:
            # Gemini rejects a turn whose first function call has no signature, which is the case for history from
            # another provider or transport. The SDK's step type has no `signature`, but the API accepts the documented
            # placeholder that `GoogleModel` also sends:
            # https://cloud.google.com/vertex-ai/generative-ai/docs/thought-signatures#using-rest-or-manual-handling
            step['signature'] = _SKIP_THOUGHT_SIGNATURE
        return step

    def _map_native_part(
        self, message: ModelResponse, part: NativeToolCallPart | NativeToolReturnPart
    ) -> list[dict[str, JsonValue]]:
        # GenerateContent history shares the canonical system but carries no Interactions step to replay: it goes as a
        # function tool call (`Model._native_tool_parts_as_tool_calls`).
        if not self._replays_native_tool_part(message, part):
            return []
        raw = JSON_OBJECT.validate_python(part.provider_details or {})
        return [
            replay_step(
                {key: value for key, value in raw.items() if not key.startswith('google_interactions_')}, [part]
            )
        ]

    def _map_thinking_part(self, message: ModelResponse, part: ThinkingPart) -> list[gi.StepParam]:
        if part.signature and self.accepts_stateless_artifacts(message, part):
            thought: gi.ThoughtStepParam = {'type': 'thought', 'signature': part.signature}
            if part.content:
                thought['summary'] = [{'type': 'text', 'text': part.content}]
            return [thought]
        elif part.content:
            text, user_turn = render_replayed_thinking(part.content, self.profile)
            if user_turn:
                return [{'type': 'user_input', 'content': [{'type': 'text', 'text': text}]}]
            return [{'type': 'model_output', 'content': [{'type': 'text', 'text': text}]}]
        return []


_SKIP_THOUGHT_SIGNATURE = base64.b64encode(b'skip_thought_signature_validator').decode()


@dataclass
class _MapMessagesContext:
    video_resolution: MediaResolution | None = None
    instructions: list[str] = field(default_factory=list[str])
    system_input: list[str] = field(default_factory=list[str])
    """The current request's mid-conversation system prompts, sent as one `system_input` step."""
    in_standing_prompt: bool = False
    steps: list[gi.StepParam | dict[str, JsonValue]] = field(default_factory=list[gi.StepParam | dict[str, JsonValue]])
    tool_files: list[gi.ContentParam] = field(default_factory=list[gi.ContentParam])


class _FunctionResultStep(TypedDict):
    # The public API accepts all five media kinds; the SDK's result union still only types text and images.
    type: Literal['function_result']
    name: str
    call_id: str
    is_error: bool
    result: list[gi.ContentParam]


class _HttpOptions(TypedDict, total=False):
    extra_headers: dict[str, str]
    extra_body: Mapping[str, object]
    timeout: httpx2.Timeout
