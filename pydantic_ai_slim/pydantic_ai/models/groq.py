from __future__ import annotations as _annotations

import warnings
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Generator, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from functools import cached_property
from typing import Any, Literal, assert_never, cast, overload

from pydantic import BaseModel, ValidationError
from pydantic_core import from_json

from .. import ModelHTTPError, _model_errors, _utils, usage
from .._file_input import file_input_feature
from .._framing import NATIVE_TOOL_CALL_TAG, NATIVE_TOOL_RESULT_TAG, frame
from .._gateway_cost import gateway_reported_cost
from .._run_context import RunContext
from .._thinking_part import split_content_into_text_and_thinking
from .._utils import generate_tool_call_id, guard_tool_call_id as _guard_tool_call_id, number_to_datetime
from ..exceptions import (
    ModelAPIError,
    ModelEmptyResponseError,
    ModelUnavailableError,
    UserError,
    _FeatureUnsupportedNotImplementedError,  # pyright: ignore[reportPrivateUsage]
)
from ..messages import (
    AudioUrl,
    BinaryContent,
    CachePoint,
    CompactionPart,
    DocumentUrl,
    FilePart,
    FinishReason,
    ImageUrl,
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
    ModelResponseStreamEvent,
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
    UserContent,
    UserPromptPart,
    VideoUrl,
)
from ..native_tools import AbstractNativeTool, WebSearchTool
from ..output import DEFAULT_OUTPUT_TOOL_NAME, OutputObjectDefinition
from ..profiles import DEFAULT_THINKING_TAGS, ModelProfile, ModelProfileSpec, merge_profile
from ..profiles.groq import GROQ_GPT_OSS_REASONING_EFFORT_MAP
from ..providers import Provider, infer_provider
from ..settings import ModelSettings, ServiceTier
from ..tools import ToolDefinition
from . import (
    Model,
    ModelRequestParameters,
    StreamedResponse,
    _download_item,  # pyright: ignore[reportPrivateUsage]
    _sendable_request_parts,  # pyright: ignore[reportPrivateUsage]
    _suggest_known_model_id_from_provider_error,  # pyright: ignore[reportPrivateUsage]
    _unconverted_speech_part_error,  # pyright: ignore[reportPrivateUsage]
    _unprepared_part_error,  # pyright: ignore[reportPrivateUsage]
    _UnpreparedPart,  # pyright: ignore[reportPrivateUsage]
    _unprojected_instruction_delta_error,  # pyright: ignore[reportPrivateUsage]
    check_allow_model_requests,
    get_user_agent,
)
from ._decode_errors import MapStreamDecodeErrors, check_json_response, map_decode_errors
from ._sdk_retries import with_max_retries
from ._tool_choice import resolve_tool_choice
from ._transport_errors import transport_error_message

try:
    from groq import (
        NOT_GIVEN,
        APIConnectionError,
        APIError,
        APIStatusError,
        APITimeoutError,
        AsyncGroq,
        AsyncStream,
        NotGiven,
    )
    from groq.types import chat
    from groq.types.chat.chat_completion_content_part_image_param import ImageURL
    from groq.types.chat.chat_completion_message import ExecutedTool
    from groq.types.chat.chat_completion_named_tool_choice_param import ChatCompletionNamedToolChoiceParam
    from groq.types.chat.chat_completion_tool_choice_option_param import ChatCompletionToolChoiceOptionParam
    from groq.types.chat.completion_create_params import SearchSettings
except ImportError as _import_error:
    raise ImportError(
        'Please install `groq` to use the Groq model, '
        'you can use the `groq` optional group — `pip install "pydantic-ai-slim[groq]"`'
    ) from _import_error

# Below the guard on purpose: `groq` requires `httpx`, so without the extra the error above
# is what users should see, not `ModuleNotFoundError: httpx`.
import httpx


@contextmanager
def _map_api_errors(model_name: str, model_id_namespace: str = 'groq') -> Generator[None]:
    try:
        yield
    except APIStatusError as e:
        if e.status_code >= 400:
            raise _map_status_error(e, model_name, model_id_namespace) from e
        raise ModelAPIError(model_name=model_name, message=e.message) from e  # pragma: lax no cover
    except APIConnectionError as e:
        if isinstance(cause := e.__cause__, httpx.HTTPStatusError):
            # A retrying transport raises this for a status it gave up on, and `groq` wraps it as if the connection
            # had failed, though the provider responded.
            raise _model_errors.transport_status_error(model_name, cause.response) from e
        raise _model_errors.connection_error(model_name, e.message, e, timeout=isinstance(e, APITimeoutError)) from e
    except APIError as e:
        # The SDK raises the base `APIError` for an error object inside a stream, after the HTTP 200 has already
        # been received; it gets the status the same error has before a stream opens.
        raise _model_errors.stream_error(model_name, e.message, e.body) from e
    except httpx.TransportError as e:
        # `groq` wraps transport failures in `APIConnectionError` only until the response starts; one that breaks
        # off a stream mid-way surfaces as the raw `httpx` error.
        timeout = isinstance(e, httpx.TimeoutException)
        raise _model_errors.connection_error(model_name, transport_error_message(e), e, timeout=timeout) from e


def _map_status_error(e: APIStatusError, model_name: str, model_id_namespace: str) -> ModelHTTPError:
    status_code = e.status_code
    body: object | None = e.body
    error = nested if _utils.is_str_dict(body) and _utils.is_str_dict(nested := body.get('error')) else {}
    code, error_type, message = error.get('code'), error.get('type'), error.get('message')
    code = code if isinstance(code, str) else None
    error_type = error_type if isinstance(error_type, str) else None
    suggested_model_id = None
    if code == 'model_not_found':
        suggested_model_id = _suggest_known_model_id_from_provider_error(model_id_namespace, model_name)
    # Groq's 498 means its flex service tier is out of capacity; its docs say to retry later.
    category = _model_errors.openai_compatible_category(status_code, code, error_type, message) or (
        ModelUnavailableError if status_code == 498 else None
    )
    return ModelHTTPError.for_category(
        category,
        status_code=status_code,
        model_name=model_name,
        body=body,
        headers=dict(e.response.headers),
        suggested_model_id=suggested_model_id,
        provider_error_code=code,
        provider_error_type=error_type,
    )


ProductionGroqModelNames = Literal[
    'openai/gpt-oss-120b',
    'openai/gpt-oss-20b',
]
"""Production Groq models from <https://console.groq.com/docs/models#production-models>."""

PreviewGroqModelNames = Literal['qwen/qwen3.8-27b']
"""Preview Groq models from <https://console.groq.com/docs/models#preview-models>."""

GroqModelName = str | ProductionGroqModelNames | PreviewGroqModelNames
"""Possible Groq model names.

The `Literal` lists the latest models to pick from, for autocomplete. Any other model id the API accepts works too,
as a `str`.

See <https://console.groq.com/docs/models> for an up to date list of models and more details.
"""

_FINISH_REASON_MAP: dict[Literal['stop', 'length', 'tool_calls', 'content_filter', 'function_call'], FinishReason] = {
    'stop': 'stop',
    'length': 'length',
    'tool_calls': 'tool_call',
    'content_filter': 'content_filter',
    'function_call': 'tool_call',
}


class GroqModelSettings(ModelSettings, total=False):
    """Settings used for a Groq model request."""

    # ALL FIELDS MUST BE `groq_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    groq_reasoning_format: Literal['hidden', 'raw', 'parsed']
    """The format of the reasoning output.

    See [the Groq docs](https://console.groq.com/docs/reasoning#reasoning-format) for more details.
    """

    groq_reasoning_effort: Literal['none', 'default', 'low', 'medium', 'high']
    """The reasoning effort level.

    See [the Groq docs](https://console.groq.com/docs/reasoning#reasoning-effort) for more details.
    """

    groq_service_tier: Literal['auto', 'on_demand', 'flex', 'performance']
    """The service tier to request from Groq.

    Takes precedence over the top-level
    [`service_tier`][pydantic_ai.settings.ModelSettings.service_tier], and is the only way to request
    Groq's enterprise `'performance'` tier.

    See [the Groq docs](https://console.groq.com/docs/service-tiers) for more details.
    """


# Unified `'priority'` is omitted: Groq's `'performance'` tier is enterprise-only, reachable only via `groq_service_tier`.
_UNIFIED_TO_GROQ_SERVICE_TIER: dict[ServiceTier, Literal['auto', 'on_demand', 'flex']] = {
    'auto': 'auto',
    'default': 'on_demand',
    'flex': 'flex',
}


@dataclass(init=False)
class GroqModel(Model[AsyncGroq]):
    """A model that uses the Groq API.

    Internally, this uses the [Groq Python client](https://github.com/groq/groq-python) to interact with the API.

    Apart from `__init__`, all methods are private or match those of the base class.
    """

    # Groq's chat API takes images and no other file.
    _unsupported_file_inputs = frozenset({'document', 'audio', 'video'})
    # Tool results are text-only here, so a tool's files go on the user channel, framed.
    _relocates_tool_files = True
    _names_every_tool_file = True

    unsupported_settings = frozenset({'citations', 'top_k'})

    _model_name: GroqModelName = field(repr=False)
    _provider: Provider[AsyncGroq] = field(repr=False)

    def __init__(
        self,
        model_name: GroqModelName,
        *,
        provider: Literal['groq', 'gateway'] | Provider[AsyncGroq] = 'groq',
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ):
        """Initialize a Groq model.

        Args:
            model_name: The name of the Groq model to use. List of model names available
                [here](https://console.groq.com/docs/models).
            provider: The provider to use for authentication and API access. Can be either the string
                'groq' or an instance of `Provider[AsyncGroq]`. If not provided, a new provider will be
                created using the other parameters.
            profile: The model profile to use. Defaults to a profile picked by the provider based on the model name.
            settings: Model-specific settings that will be used as defaults for this model.
        """
        self._model_name = model_name

        if isinstance(provider, str):
            provider = infer_provider('gateway/groq' if provider == 'gateway' else provider)
        self._provider = provider

        super().__init__(settings=settings, profile=profile)

    @property
    def client(self) -> AsyncGroq:
        return self._provider.client

    @property
    def base_url(self) -> str:
        return str(self.client.base_url)

    @property
    def model_name(self) -> GroqModelName:
        """The model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The model provider."""
        return self._provider.name

    @classmethod
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        """Return the set of builtin tool types this model can handle."""
        return frozenset({WebSearchTool})

    def unsupported_native_tool_settings(self, native_tool: AbstractNativeTool) -> frozenset[str]:
        """Return `native_tool`'s restricting settings other than the domain filters `search_settings` applies."""
        # `WebSearchTool` is the only native tool Groq supports.
        return native_tool.restricting_settings - {'allowed_domains', 'blocked_domains'}

    @cached_property
    def profile(self) -> ModelProfile:
        """The model profile.

        `WebSearchTool` is only supported if `groq_always_has_web_search_builtin_tool` is `True`.
        """
        _profile = super().profile
        if not _profile.get('groq_always_has_web_search_builtin_tool', False):
            new_tools = _profile.get('supported_native_tools', frozenset()) - {WebSearchTool}
            _profile = merge_profile(_profile, ModelProfile(supported_native_tools=new_tools))
        return _profile

    def prepare_request(
        self,
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[ModelSettings | None, ModelRequestParameters]:
        # Check for `WebSearchTool` before base validation to name the models that support it
        if (
            not self.profile.get('groq_always_has_web_search_builtin_tool', False)
            and any(isinstance(t, WebSearchTool) and not t.optional for t in model_request_parameters.native_tools)
            and not any(t.unless_native == WebSearchTool.kind for t in model_request_parameters.function_tools)
        ):
            raise UserError(
                f'`WebSearchTool` is not supported by Groq model {self.model_name!r}. '
                "Use a compound model such as 'groq/compound', or a local fallback such as "
                "`WebSearch(local='duckduckgo')`."
            )
        return super().prepare_request(model_settings, model_request_parameters)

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
        try:
            response = await self._completions_create(
                messages, False, cast(GroqModelSettings, model_settings or {}), model_request_parameters
            )
        except ModelHTTPError as e:
            # The Groq SDK tries to be helpful by raising an exception when generated tool arguments don't match the schema,
            # but we'd rather handle it ourselves so we can tell the model to retry the tool call.
            if (failed_generation := _parse_tool_use_failed_error(e.body)) is not None:
                if isinstance(failed_generation, _GroqToolUseFailedGeneration):
                    part = ToolCallPart(
                        tool_name=failed_generation.name,
                        args=failed_generation.arguments,
                    )
                elif failed_generation:
                    part = TextPart(content=failed_generation)
                else:  # pragma: no cover
                    part = None

                return ModelResponse(
                    parts=[part] if part else [],
                    model_name=e.model_name,
                    provider_name=self._provider.name,
                    provider_url=self.base_url,
                    finish_reason='error',
                )
            raise
        model_response = self._process_response(check_json_response(self.model_name, response))
        return model_response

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
        response = await self._completions_create(
            messages, True, cast(GroqModelSettings, model_settings or {}), model_request_parameters
        )
        async with response:
            yield await self._process_streamed_response(response, model_request_parameters)

    def _settings_overriding_thinking(self, model_settings: Mapping[str, object]) -> tuple[str, ...]:
        overriding: list[str] = []
        thinking = model_settings.get('thinking')
        supports_reasoning_disable = self.profile.get('groq_supports_reasoning_disable', False)
        # On qwen3, `thinking=False` disables reasoning through `reasoning_effort='none'`, which Groq lets win.
        if model_settings.get('groq_reasoning_format') and not (thinking is False and supports_reasoning_disable):
            overriding.append('groq_reasoning_format')
        # As in `_completions_create`, an explicit effort replaces the one a graded family maps `thinking` to, and
        # on qwen3 an explicit `'none'` disables the reasoning an enabling `thinking` asks for.
        effort = model_settings.get('groq_reasoning_effort')
        if effort is not None and (
            self.profile.get('groq_supports_graded_reasoning_effort', False)
            or (effort == 'none' and thinking is not False and supports_reasoning_disable)
        ):
            overriding.append('groq_reasoning_effort')
        return tuple(overriding)

    def _settings_overriding_thinking_summary(self, model_settings: Mapping[str, object]) -> tuple[str, ...]:
        # `_translate_thinking` sends an explicit format instead of the one `thinking_summary` maps to.
        return ('groq_reasoning_format',) if model_settings.get('groq_reasoning_format') else ()

    def _translate_thinking(
        self,
        model_settings: GroqModelSettings,
        model_request_parameters: ModelRequestParameters,
        disable_via_effort: bool,
    ) -> Literal['hidden', 'raw', 'parsed'] | NotGiven:
        """Get reasoning format, falling back to unified thinking when provider-specific setting is not set."""
        if fmt := model_settings.get('groq_reasoning_format'):
            return fmt
        if disable_via_effort:
            # qwen3 truly disables reasoning via `reasoning_effort='none'` (set in `extra_body`),
            # so no reasoning format is needed.
            return NOT_GIVEN
        thinking = model_request_parameters.thinking
        thinking_summary = model_settings.get('thinking_summary')
        if thinking_summary is not None and self.profile.get('supports_thinking', False):
            # Groq's reasoning models all reason by default, so this applies without a `thinking` setting too.
            return 'parsed' if thinking_summary else 'hidden'
        if thinking is False:
            if self.profile.get('thinking_always_enabled', False) and not self.profile.get(
                'groq_supports_graded_reasoning_effort', False
            ):
                # An always-on model with no effort knob has nothing to turn down, so nothing is sent.
                return NOT_GIVEN
            # Other reasoning models have no true disable: gpt-oss reasons at its lowest `reasoning_effort` (set in
            # `extra_body`), and 'hidden' keeps the reasoning out of the response.
            return 'hidden'
        if thinking is not None:
            return 'parsed'
        return NOT_GIVEN

    @overload
    async def _completions_create(
        self,
        messages: list[ModelMessage],
        stream: Literal[True],
        model_settings: GroqModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> AsyncStream[chat.ChatCompletionChunk]:
        pass

    @overload
    async def _completions_create(
        self,
        messages: list[ModelMessage],
        stream: Literal[False],
        model_settings: GroqModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> chat.ChatCompletion:
        pass

    async def _completions_create(
        self,
        messages: list[ModelMessage],
        stream: bool,
        model_settings: GroqModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> chat.ChatCompletion | AsyncStream[chat.ChatCompletionChunk]:
        tools, tool_choice = self._get_tool_choice(model_settings, model_request_parameters)
        native_tools, search_settings = self._get_native_tools(model_request_parameters)
        tools += native_tools

        groq_messages = await self._map_messages(messages, model_request_parameters)

        response_format = self._response_format(model_request_parameters, tools)

        # The Groq SDK merges headers into its defaults case-sensitively, so a user-agent replaces its default
        # `User-Agent` only under that spelling.
        extra_headers = {
            'User-Agent' if name.lower() == 'user-agent' else name: value
            for name, value in dict(model_settings.get('extra_headers', {})).items()
        }
        extra_headers.setdefault('User-Agent', get_user_agent())

        # qwen3 truly disables reasoning by sending `reasoning_effort='none'` (in `extra_body`); `_translate_thinking`
        # then omits `reasoning_format`. The flag is computed once and shared with `_translate_thinking` so the two
        # stay aligned for the default path. An explicit `groq_reasoning_format` does still ride alongside
        # `reasoning_effort='none'` on the wire (it short-circuits `_translate_thinking`), but Groq accepts the pair
        # (HTTP 200) and lets `reasoning_effort='none'` win — reasoning is disabled and the format is ignored.
        disable_via_effort = model_request_parameters.thinking is False and self.profile.get(
            'groq_supports_reasoning_disable', False
        )

        # `reasoning_effort` isn't a named param in the Groq SDK, and the SDK's `service_tier` param lacks
        # `'performance'` at our minimum SDK version, so both are passed via `extra_body`.
        body_params: dict[str, object] = {}
        effort = self._reasoning_effort(model_settings, model_request_parameters, disable_via_effort)
        if effort is not None:
            body_params['reasoning_effort'] = effort
        service_tier = model_settings.get('groq_service_tier')
        if service_tier is None and (unified_service_tier := model_settings.get('service_tier')) is not None:
            service_tier = _UNIFIED_TO_GROQ_SERVICE_TIER.get(unified_service_tier)
        if service_tier is not None:
            body_params['service_tier'] = service_tier
        extra_body = model_settings.get('extra_body')
        if body_params:
            # `ModelSettings.extra_body` is typed `object`, so narrowing it for the merge reads back as `Unknown`.
            merged_extra_body: dict[str, object] = {}
            if isinstance(extra_body, Mapping):
                merged_extra_body.update(extra_body)  # pyright: ignore[reportUnknownArgumentType]
            merged_extra_body.update(body_params)
            extra_body = merged_extra_body

        with _map_api_errors(self.model_name, self._provider.model_id_namespace), map_decode_errors(self.model_name):
            return await with_max_retries(self.client, model_settings).chat.completions.create(
                model=self._model_name,
                messages=groq_messages,
                n=1,
                parallel_tool_calls=model_settings.get('parallel_tool_calls', NOT_GIVEN) if tools else NOT_GIVEN,
                tools=tools or NOT_GIVEN,
                tool_choice=tool_choice or NOT_GIVEN,
                stop=model_settings.get('stop_sequences', NOT_GIVEN),
                stream=stream,
                response_format=response_format or NOT_GIVEN,
                max_tokens=model_settings.get('max_tokens', NOT_GIVEN),
                temperature=model_settings.get('temperature', NOT_GIVEN),
                top_p=model_settings.get('top_p', NOT_GIVEN),
                timeout=model_settings.get('timeout', NOT_GIVEN),
                seed=model_settings.get('seed', NOT_GIVEN),
                presence_penalty=model_settings.get('presence_penalty', NOT_GIVEN),
                reasoning_format=self._translate_thinking(model_settings, model_request_parameters, disable_via_effort),
                frequency_penalty=model_settings.get('frequency_penalty', NOT_GIVEN),
                logit_bias=model_settings.get('logit_bias', NOT_GIVEN),
                extra_headers=extra_headers,
                extra_body=extra_body,
                search_settings=search_settings,
            )

    def _reasoning_effort(
        self,
        model_settings: GroqModelSettings,
        model_request_parameters: ModelRequestParameters,
        disable_via_effort: bool,
    ) -> Literal['none', 'default', 'low', 'medium', 'high'] | None:
        # `reasoning_effort` value sets are family-specific on Groq, so precedence is:
        # qwen3 disable (`'none'`) > explicit `groq_reasoning_effort` > unified `thinking` mapping > nothing.
        # The unified mapping only applies to graded families (gpt-oss: low/medium/high); qwen3's enable levels
        # have no gradation (only none/default) so unified thinking there just controls `reasoning_format`.
        groq_reasoning_effort = model_settings.get('groq_reasoning_effort')
        if disable_via_effort and groq_reasoning_effort is not None:
            warnings.warn(
                "`thinking=False` disables reasoning on this Groq model via `reasoning_effort='none'`, "
                'which overrides the `groq_reasoning_effort` setting; `groq_reasoning_effort` will be ignored.',
                UserWarning,
            )
        effort = 'none' if disable_via_effort else groq_reasoning_effort
        if effort is None and self.profile.get('groq_supports_graded_reasoning_effort', False):
            thinking = model_request_parameters.thinking
            if thinking is True:
                effort = 'medium'
            elif thinking is False:
                # gpt-oss can't turn reasoning off (`'none'` is a 400), so it reasons as little as it can.
                effort = GROQ_GPT_OSS_REASONING_EFFORT_MAP['minimal']
            elif thinking is not None:
                effort = GROQ_GPT_OSS_REASONING_EFFORT_MAP[thinking]
        return effort

    def _process_response(self, response: chat.ChatCompletion) -> ModelResponse:
        """Process a non-streamed response, and prepare a message to return."""
        if not response.choices:
            raise ModelEmptyResponseError(
                self.model_name, f'Empty response from {self.system}: no choices', body=response.model_dump()
            )
        choice = response.choices[0]
        items: list[ModelResponsePart] = []
        if choice.message.reasoning is not None:
            # NOTE: The `reasoning` field is only present if `groq_reasoning_format` is set to `parsed`.
            items.append(ThinkingPart(content=choice.message.reasoning))
        if choice.message.executed_tools:
            for tool in choice.message.executed_tools:
                call_part, return_part = _map_executed_tool(tool, self.system)
                if call_part and return_part:  # pragma: no branch
                    items.append(call_part)
                    items.append(return_part)
        if choice.message.content:
            # NOTE: The `<think>` tag is only present if `groq_reasoning_format` is set to `raw`.
            items.extend(
                split_content_into_text_and_thinking(
                    choice.message.content, self.profile.get('thinking_tags', DEFAULT_THINKING_TAGS)
                )
            )
        if choice.message.tool_calls is not None:
            for c in choice.message.tool_calls:
                items.append(ToolCallPart(tool_name=c.function.name, args=c.function.arguments, tool_call_id=c.id))

        raw_finish_reason = choice.finish_reason
        provider_details: dict[str, Any] = {'finish_reason': raw_finish_reason}
        if response.created:  # pragma: no branch
            provider_details['timestamp'] = number_to_datetime(response.created)
        # `ChatCompletion` declares no `service_tier` field at our minimum SDK version, so it arrives as an extra.
        if isinstance(service_tier := getattr(response, 'service_tier', None), str):
            provider_details['service_tier'] = service_tier
        finish_reason = _FINISH_REASON_MAP.get(raw_finish_reason)
        return ModelResponse(
            parts=items,
            usage=_map_usage(response, self._provider.name, self.base_url, response.model),
            model_name=response.model,
            provider_response_id=response.id,
            provider_name=self._provider.name,
            provider_url=self.base_url,
            finish_reason=finish_reason,
            provider_details=provider_details,
        )

    async def _process_streamed_response(
        self, response: AsyncStream[chat.ChatCompletionChunk], model_request_parameters: ModelRequestParameters
    ) -> GroqStreamedResponse:
        """Process a streamed response, and prepare a streaming response to return."""
        peekable_response: _utils.PeekableAsyncStream[
            chat.ChatCompletionChunk, AsyncStream[chat.ChatCompletionChunk]
        ] = _utils.PeekableAsyncStream(response)
        with _map_api_errors(self.model_name, self._provider.model_id_namespace), map_decode_errors(self.model_name):
            first_chunk = await peekable_response.peek()
        if isinstance(first_chunk, _utils.Unset):
            raise ModelEmptyResponseError(self.model_name, 'Streamed response ended without content or tool calls')

        return GroqStreamedResponse(
            model_request_parameters=model_request_parameters,
            _response=peekable_response,
            _model_name=first_chunk.model,
            _model_profile=self.profile,
            _provider_name=self._provider.name,
            _model_id_namespace=self._provider.model_id_namespace,
            _provider_url=self.base_url,
            _provider_timestamp=number_to_datetime(first_chunk.created),
        )

    def _get_tool_choice(
        self,
        model_settings: GroqModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[list[chat.ChatCompletionToolParam], ChatCompletionToolChoiceOptionParam | None]:
        """Determine which tools to send and the API tool_choice value.

        Returns:
            A tuple of (filtered_tools, tool_choice).
        """
        resolved_tool_choice = resolve_tool_choice(model_settings, model_request_parameters)
        tool_defs = model_request_parameters.declared_tool_defs

        tool_choice: ChatCompletionToolChoiceOptionParam
        if resolved_tool_choice in ('auto', 'required', 'none'):
            # Use native 'none' mode to keep tool definitions cached while disabling tool calls
            tool_choice = resolved_tool_choice
        elif isinstance(resolved_tool_choice, tuple):
            tool_choice_mode, tool_names = resolved_tool_choice
            if tool_choice_mode == 'required' and len(tool_names) == 1:
                tool_choice = ChatCompletionNamedToolChoiceParam(
                    type='function',
                    function={'name': next(iter(tool_names))},
                )
            else:
                # Breaks caching, but Groq doesn't support limiting tools via API arg
                tool_defs = {k: v for k, v in tool_defs.items() if k in tool_names}
                tool_choice = tool_choice_mode
        else:
            assert_never(resolved_tool_choice)

        tools: list[chat.ChatCompletionToolParam] = [self._map_tool_definition(t) for t in tool_defs.values()]

        if not tools:
            return tools, None

        return tools, tool_choice

    def _get_native_tools(
        self, model_request_parameters: ModelRequestParameters
    ) -> tuple[list[chat.ChatCompletionToolParam], SearchSettings | NotGiven]:
        tools: list[chat.ChatCompletionToolParam] = []
        search_settings: SearchSettings | NotGiven = NOT_GIVEN
        for tool in model_request_parameters.native_tools:
            if isinstance(tool, WebSearchTool):
                # Compound models run web search implicitly, so we forward only the domain filters
                # (as `search_settings`) rather than emitting a tool definition.
                ss: SearchSettings = {}
                if tool.allowed_domains:
                    ss['include_domains'] = tool.allowed_domains
                if tool.blocked_domains:
                    ss['exclude_domains'] = tool.blocked_domains
                if ss:
                    search_settings = ss
            else:  # pragma: no cover
                raise UserError(
                    f'`{tool.__class__.__name__}` is not supported by `GroqModel`. If it should be, please file an issue.'
                )
        return tools, search_settings

    async def _map_messages(
        self, messages: list[ModelMessage], model_request_parameters: ModelRequestParameters
    ) -> list[chat.ChatCompletionMessageParam]:
        """Just maps a `pydantic_ai.Message` to a `groq.types.ChatCompletionMessageParam`."""
        groq_messages: list[chat.ChatCompletionMessageParam] = []
        for message in messages:
            match message:
                case ModelRequest():
                    async for item in self._map_user_message(message):
                        groq_messages.append(item)
                case ModelResponse():
                    groq_messages.append(self._map_model_response(message))
                case _:
                    assert_never(message)
        if instruction_parts := self._get_instruction_parts(messages, model_request_parameters):
            system_prompt_count = next(
                (i for i, m in enumerate(groq_messages) if m.get('role') != 'system'), len(groq_messages)
            )
            groq_messages[system_prompt_count:system_prompt_count] = [
                chat.ChatCompletionSystemMessageParam(role='system', content=part.content) for part in instruction_parts
            ]
        return groq_messages

    def _map_model_response(self, message: ModelResponse) -> chat.ChatCompletionAssistantMessageParam:
        texts: list[str] = []
        tool_calls: list[chat.ChatCompletionMessageToolCallParam] = []
        for item in message.parts:
            match item:
                case TextPart():
                    texts.append(item.content)
                case ToolCallPart():
                    tool_calls.append(self._map_tool_call(item))
                case ThinkingPart():
                    texts.append(self._map_thinking_part(item))
                case NativeToolCallPart() | NativeToolReturnPart():
                    if framed := self._map_native_tool_part(message, item):
                        texts.append(framed)
                case FilePart():  # pragma: no cover
                    # Files generated by models are not sent back to models that don't themselves generate files.
                    pass
                case CompactionPart():  # pragma: no cover
                    # Compaction parts are not sent back to models that don't support compaction.
                    pass
                case SpeechPart():  # pragma: no cover
                    # Unconverted realtime speech; `prepare_messages` turns these into `TextPart`s in `Model.prepare_messages`.
                    raise _unconverted_speech_part_error()
                case _:
                    assert_never(item)
        message_param = chat.ChatCompletionAssistantMessageParam(role='assistant')
        if texts:
            # Note: model responses from this model should only have one text item, so the following
            # shouldn't merge multiple texts into one unless you switch models between runs:
            message_param['content'] = '\n\n'.join(texts)
        if tool_calls:
            message_param['tool_calls'] = tool_calls
        return message_param

    def _map_native_tool_part(
        self, message: ModelResponse, part: NativeToolCallPart | NativeToolReturnPart
    ) -> str | None:
        """Frame this adapter's own web search call/result as assistant text, or `None` to leave a part out.

        Groq's compound models report web search in the response's `executed_tools`, but the assistant
        message the API accepts has no `executed_tools` field to replay them in, so the call and its
        results go back framed instead of being dropped from a continued conversation. Native parts
        from another provider, and kinds Groq doesn't produce, are left out as before.
        """
        if part.tool_name != WebSearchTool.kind or not self.accepts_stateless_artifacts(message, part):
            return None
        if isinstance(part, NativeToolCallPart):
            return frame(
                NATIVE_TOOL_CALL_TAG,
                part.args_as_json_str(),
                provider=part.provider_name,
                tool=part.tool_name,
                id=part.tool_call_id,
            )
        return frame(
            NATIVE_TOOL_RESULT_TAG,
            part.model_response_str(),
            provider=part.provider_name,
            tool=part.tool_name,
            id=part.tool_call_id,
        )

    def _map_thinking_part(self, part: ThinkingPart) -> str:
        start_tag, end_tag = self.profile.get('thinking_tags', DEFAULT_THINKING_TAGS)
        return '\n'.join([start_tag, part.content, end_tag])

    @staticmethod
    def _map_tool_call(t: ToolCallPart) -> chat.ChatCompletionMessageToolCallParam:
        return chat.ChatCompletionMessageToolCallParam(
            id=_guard_tool_call_id(t=t),
            type='function',
            function={'name': t.tool_name, 'arguments': t.args_as_json_str()},
        )

    @staticmethod
    def _map_tool_definition(f: ToolDefinition) -> chat.ChatCompletionToolParam:
        return {
            'type': 'function',
            'function': {
                'name': f.name,
                'description': f.description or '',
                'parameters': f.parameters_json_schema,
            },
        }

    def _response_format(
        self, model_request_parameters: ModelRequestParameters, tools: list[chat.ChatCompletionToolParam]
    ) -> chat.completion_create_params.ResponseFormat | None:
        """Return the response format the output mode asks for."""
        if model_request_parameters.output_mode == 'native':
            # Groq returns a 400 for `response_format` combined with function tools.
            if model_request_parameters.function_tools:
                raise UserError(
                    'This model does not support `NativeOutput` and function tools at the same time. Use `output_type=ToolOutput(...)` instead.'
                )
            output_object = model_request_parameters.output_object
            assert output_object is not None
            return self._map_json_schema(output_object)
        if (
            model_request_parameters.output_mode == 'prompted'
            and not tools
            and self.profile.get('supports_json_object_output', False)
        ):  # pragma: no branch
            return {'type': 'json_object'}
        return None

    def _map_json_schema(self, o: OutputObjectDefinition) -> chat.completion_create_params.ResponseFormat:
        response_format_param: chat.completion_create_params.ResponseFormatResponseFormatJsonSchema = {
            'type': 'json_schema',
            'json_schema': {
                'name': o.name or DEFAULT_OUTPUT_TOOL_NAME,
                'schema': o.json_schema,
                'strict': o.strict,
            },
        }
        if o.description:  # pragma: no branch
            response_format_param['json_schema']['description'] = o.description
        return response_format_param

    async def _map_user_message(self, message: ModelRequest) -> AsyncIterable[chat.ChatCompletionMessageParam]:
        file_content: list[UserContent] = []
        for part in _sendable_request_parts(message.parts):
            if isinstance(part, SystemPromptPart):
                yield chat.ChatCompletionSystemMessageParam(role='system', content=part.content)
            elif isinstance(part, UserPromptPart):
                yield await self._map_user_prompt(part)
            elif isinstance(part, ToolReturnPart):
                tool_text, tool_file_content = part.model_response_str_and_user_content()
                file_content.extend(tool_file_content)
                yield chat.ChatCompletionToolMessageParam(
                    role='tool',
                    tool_call_id=_guard_tool_call_id(t=part),
                    content=tool_text,
                )
            elif isinstance(part, (InstructionBaselinePart, InstructionDeltaPart)):
                raise _unprojected_instruction_delta_error()
            elif isinstance(part, SpeechPart):  # pragma: no cover
                # Unconverted realtime speech; `prepare_messages` turns these into `UserPromptPart`s.
                raise _unconverted_speech_part_error()
            elif isinstance(part, _UnpreparedPart):  # pragma: no cover
                raise _unprepared_part_error(part)
            else:
                assert_never(part)
        if file_content:
            yield await self._map_user_prompt(UserPromptPart(content=file_content))

    async def _map_user_prompt(self, part: UserPromptPart) -> chat.ChatCompletionUserMessageParam:
        content: str | list[chat.ChatCompletionContentPartParam]
        if isinstance(part.content, str):
            content = part.content
        else:
            content = []
            for item in part.content:
                match item:
                    case str() | TextContent():
                        content.append(self._map_text_content(item))
                    case ImageUrl():
                        content.append(await self._map_image_url(item))
                    case BinaryContent():
                        content.append(self._map_binary_content(item))
                    case DocumentUrl():
                        raise _FeatureUnsupportedNotImplementedError(
                            self.model_name, 'document_input', 'DocumentUrl is not supported in Groq user prompts'
                        )
                    case AudioUrl():
                        raise _FeatureUnsupportedNotImplementedError(
                            self.model_name, 'audio_input', 'AudioUrl is not supported in Groq user prompts'
                        )
                    case VideoUrl():
                        raise _FeatureUnsupportedNotImplementedError(
                            self.model_name, 'video_input', 'VideoUrl is not supported in Groq user prompts'
                        )
                    case UploadedFile():
                        raise _FeatureUnsupportedNotImplementedError(
                            self.model_name, 'uploaded_file_input', 'UploadedFile is not supported in Groq user prompts'
                        )
                    case CachePoint():
                        pass
                    case _:
                        assert_never(item)

        return chat.ChatCompletionUserMessageParam(role='user', content=content)

    @staticmethod
    def _map_text_content(item: str | TextContent) -> chat.ChatCompletionContentPartTextParam:
        text = item if isinstance(item, str) else item.content
        return chat.ChatCompletionContentPartTextParam(text=text, type='text')

    @staticmethod
    async def _map_image_url(item: ImageUrl) -> chat.ChatCompletionContentPartImageParam:
        image_url_str = item.url
        if item.force_download:
            downloaded = await _download_item(item, data_format='base64_uri')
            image_url_str = downloaded['data']
        image_url: ImageURL = {'url': image_url_str}
        if metadata := item.vendor_metadata:
            image_url['detail'] = metadata.get('detail', 'auto')
        return chat.ChatCompletionContentPartImageParam(image_url=image_url, type='image_url')

    def _map_binary_content(self, item: BinaryContent) -> chat.ChatCompletionContentPartImageParam:
        if not item.is_image:
            raise _FeatureUnsupportedNotImplementedError(
                self.model_name,
                file_input_feature(item),
                'Only images are supported for BinaryContent in Groq user prompts',
            )
        image_url: ImageURL = {'url': item.data_uri}
        if metadata := item.vendor_metadata:
            image_url['detail'] = metadata.get('detail', 'auto')
        return chat.ChatCompletionContentPartImageParam(image_url=image_url, type='image_url')


@dataclass
class GroqStreamedResponse(StreamedResponse):
    """Implementation of `StreamedResponse` for Groq models."""

    _model_name: GroqModelName
    _model_profile: ModelProfile
    _response: _utils.PeekableAsyncStream[chat.ChatCompletionChunk, AsyncStream[chat.ChatCompletionChunk]]
    _provider_name: str
    _model_id_namespace: str
    _provider_url: str
    _provider_timestamp: datetime | None = None
    _timestamp: datetime = field(default_factory=_utils.now_utc)
    _usage_received: bool | None = field(default=False, init=False)
    _executed_tool_call_id: str | None = field(default=None, init=False)
    _reasoning_index: int = field(default=0, init=False)
    _reasoning: bool = field(default=False, init=False)

    async def close_stream(self) -> None:
        await self._response.source.close()

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        with _map_api_errors(self._model_name, self._model_id_namespace):
            try:
                if self._provider_timestamp is not None:  # pragma: no branch
                    self.provider_details = {'timestamp': self._provider_timestamp}
                async for chunk in MapStreamDecodeErrors(self._response, self._model_name):
                    for event in self._map_chunk(chunk):
                        yield event
            except APIError as e:
                # The Groq SDK tries to be helpful by raising an exception when generated tool arguments don't match the schema,
                # but we'd rather handle it ourselves so we can tell the model to retry the tool call
                if (failed_generation := _parse_tool_use_failed_error(e.body)) is not None:
                    for event in self._map_tool_use_failed(failed_generation):
                        yield event
                    return
                raise

    def _map_chunk(self, chunk: chat.ChatCompletionChunk) -> Iterator[ModelResponseStreamEvent]:
        self._add_usage(
            _map_usage(chunk, self._provider_name, self._provider_url, self._model_name),
            reported=chunk.x_groq is not None and chunk.x_groq.usage is not None,
        )

        if chunk.id:  # pragma: no branch
            self.provider_response_id = chunk.id

        try:
            choice = chunk.choices[0]
        except IndexError:
            return

        if raw_finish_reason := choice.finish_reason:
            self.provider_details = {**(self.provider_details or {}), 'finish_reason': raw_finish_reason}
            self.finish_reason = _FINISH_REASON_MAP.get(raw_finish_reason)

        yield from self._map_reasoning_delta(choice.delta.reasoning)

        if choice.delta.executed_tools:
            yield from self._map_executed_tools(choice.delta.executed_tools)

        # Handle the text part of the response
        content = choice.delta.content
        if content:
            yield from self._parts_manager.handle_text_delta(
                vendor_part_id='content',
                content=content,
                thinking_tags=self._model_profile.get('thinking_tags', DEFAULT_THINKING_TAGS),
                ignore_leading_whitespace=self._model_profile.get('ignore_streamed_leading_whitespace', False),
            )

        # Handle the tool calls
        for dtc in choice.delta.tool_calls or []:
            yield from self._parts_manager.handle_tool_call_delta_events(
                vendor_part_id=dtc.index,
                tool_name=dtc.function.name if dtc.function is not None else None,
                args=dtc.function.arguments if dtc.function is not None else None,
                tool_call_id=dtc.id,
            )

    def _map_reasoning_delta(self, reasoning: str | None) -> Iterator[ModelResponseStreamEvent]:
        if reasoning is None:
            self._reasoning = False
            return

        if not self._reasoning:
            self._reasoning_index += 1
            self._reasoning = True

        # NOTE: The `reasoning` field is only present if `groq_reasoning_format` is set to `parsed`.
        yield from self._parts_manager.handle_thinking_delta(
            vendor_part_id=f'reasoning-{self._reasoning_index}', content=reasoning
        )

    def _map_executed_tools(self, executed_tools: list[ExecutedTool]) -> Iterator[ModelResponseStreamEvent]:
        for tool in executed_tools:
            call_part, return_part = _map_executed_tool(
                tool, self.provider_name, streaming=True, tool_call_id=self._executed_tool_call_id
            )
            if call_part:
                yield from self._parts_manager.release_held_text()
                self._executed_tool_call_id = call_part.tool_call_id
                yield self._parts_manager.handle_part(
                    vendor_part_id=f'executed_tools-{tool.index}-call', part=call_part
                )
            if return_part:
                yield from self._parts_manager.release_held_text()
                self._executed_tool_call_id = None
                yield self._parts_manager.handle_part(
                    vendor_part_id=f'executed_tools-{tool.index}-return', part=return_part
                )

    def _map_tool_use_failed(
        self, failed_generation: _GroqToolUseFailedGeneration | str
    ) -> Iterator[ModelResponseStreamEvent]:
        if isinstance(failed_generation, _GroqToolUseFailedGeneration):
            yield from self._parts_manager.release_held_text()
            yield self._parts_manager.handle_tool_call_part(
                vendor_part_id='tool_use_failed',
                tool_name=failed_generation.name,
                args=failed_generation.arguments,
            )
        elif failed_generation:  # pragma: no cover
            # This branch is not covered because when streaming, the non-tool call text would already
            # have streamed before the `tool_use_failed` error which comes with `failed_generation=''`,
            # but we keep this here for (hypothetical?) cases where that field would not be empty.
            yield from self._parts_manager.handle_text_delta(
                vendor_part_id='tool_use_failed',
                content=failed_generation,
                thinking_tags=self._model_profile.get('thinking_tags', DEFAULT_THINKING_TAGS),
                ignore_leading_whitespace=self._model_profile.get('ignore_streamed_leading_whitespace', False),
            )

    @property
    def model_name(self) -> GroqModelName:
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


def _map_usage(
    completion: chat.ChatCompletionChunk | chat.ChatCompletion,
    provider: str,
    provider_url: str,
    model: str,
) -> usage.RequestUsage:
    response_usage = None
    if isinstance(completion, chat.ChatCompletion):
        response_usage = completion.usage
    elif completion.x_groq is not None:
        response_usage = completion.x_groq.usage

    if response_usage is None:
        return usage.RequestUsage(unmeasured_requests=1)

    usage_data = response_usage.model_dump(exclude_none=True)
    details: dict[str, int] = {
        k: v
        for k, v in usage_data.items()
        if k not in {'prompt_tokens', 'completion_tokens', 'total_tokens'}
        if isinstance(v, int)
    }
    # Lift only `completion_tokens_details` (reasoning_tokens) into `details`: genai-prices
    # doesn't surface those, but it does map `prompt_tokens_details.cached_tokens` to
    # first-class `cache_read_tokens`, so lifting that too would double-report it.
    completion_tokens_details: dict[str, Any] = usage_data.get('completion_tokens_details') or {}
    details.update({k: v for k, v in completion_tokens_details.items() if isinstance(v, int)})

    request_usage = usage.RequestUsage.extract(
        dict(model=model, usage=usage_data),
        provider=provider,
        provider_url=provider_url,
        provider_fallback='groq',
        details=details or None,
    )
    # The Gateway injects cost into top-level usage; Groq's token counts live in x_groq.usage.
    if isinstance(completion, chat.ChatCompletionChunk) and completion.usage is not None:
        if (cost := gateway_reported_cost({'usage': completion.usage.model_dump(exclude_none=True)})) is not None:
            request_usage.cost = cost
    return request_usage


class _GroqToolUseFailedGeneration(BaseModel):
    name: str
    arguments: dict[str, Any]


class _GroqToolUseFailedInnerError(BaseModel):
    message: str
    type: Literal['invalid_request_error']
    code: Literal['tool_use_failed']
    failed_generation: str


class _GroqToolUseFailedError(BaseModel):
    # The Groq SDK tries to be helpful by raising an exception when generated tool arguments don't match the schema,
    # but we'd rather handle it ourselves so we can tell the model to retry the tool call.
    # Example payload from `exception.body`:
    # {
    #     'error': {
    #         'message': "Tool call validation failed: tool call validation failed: parameters for tool get_something_by_name did not match schema: errors: [missing properties: 'name', additionalProperties 'foo' not allowed]",
    #         'type': 'invalid_request_error',
    #         'code': 'tool_use_failed',
    #         'failed_generation': '{"name": "get_something_by_name", "arguments": {\n  "foo": "bar"\n}}',
    #     }
    # }

    error: _GroqToolUseFailedInnerError


def _parse_tool_use_failed_error(body: Any) -> _GroqToolUseFailedGeneration | str | None:
    if not isinstance(body, dict):
        return None

    try:
        error = _GroqToolUseFailedError.model_validate(body)
        error = error.error
    except ValidationError:
        try:
            error = _GroqToolUseFailedInnerError.model_validate(body)
        except ValidationError:
            return None

    try:
        return _GroqToolUseFailedGeneration.model_validate_json(error.failed_generation)
    except ValidationError:
        return error.failed_generation


def _map_executed_tool(
    tool: ExecutedTool, provider_name: str, streaming: bool = False, tool_call_id: str | None = None
) -> tuple[NativeToolCallPart | None, NativeToolReturnPart | None]:
    if tool.type == 'search':
        if tool.search_results and (tool.search_results.images or tool.search_results.results):
            results = tool.search_results.model_dump(mode='json')
        else:
            results = tool.output

        tool_call_id = tool_call_id or generate_tool_call_id()
        call_part = NativeToolCallPart(
            tool_name=WebSearchTool.kind,
            args=from_json(tool.arguments),
            provider_name=provider_name,
            tool_call_id=tool_call_id,
        )
        return_part = NativeToolReturnPart(
            tool_name=WebSearchTool.kind,
            content=results,
            provider_name=provider_name,
            tool_call_id=tool_call_id,
        )

        if streaming:
            if results:
                return None, return_part
            else:
                return call_part, None
        else:
            return call_part, return_part
    else:
        return None, None
