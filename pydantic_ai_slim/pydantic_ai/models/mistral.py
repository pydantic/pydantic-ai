from __future__ import annotations as _annotations

import warnings
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Generator, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, assert_never, cast, get_args

import httpx2
import pydantic_core
from typing_extensions import deprecated

from .. import _model_errors, _utils
from .._file_input import TEXT_DOCUMENT_MEDIA_TYPES, file_input_feature
from .._http import HTTPTimeout, legacy_httpx
from .._run_context import RunContext
from .._utils import (
    generate_tool_call_id as _generate_tool_call_id,
    has_yaml_structured_suffix as _has_yaml_structured_suffix,
    is_text_like_media_type as _is_text_like_media_type,
    now_utc as _now_utc,
    number_to_datetime,
)
from .._warnings import PydanticAIDeprecationWarning
from ..exceptions import (
    ModelAPIError,
    ModelContextWindowExceededError,
    ModelEmptyResponseError,
    ModelHTTPError,
    ModelNotFoundError,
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
from ..profiles import ModelProfile, ModelProfileSpec, merge_profile
from ..profiles.mistral import MistralModelProfile, MistralReasoningEffort
from ..providers import Provider, infer_provider
from ..settings import ModelSettings, ThinkingLevel
from ..usage import RequestUsage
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
from ._tool_choice import resolve_tool_choice
from ._transport_errors import transport_error_message

try:
    from mistralai.client import VERSION as MISTRAL_SDK_VERSION, Mistral
    from mistralai.client.errors import MistralError
    from mistralai.client.models import (
        AudioChunk as MistralAudioChunk,
        ChatCompletionChoiceFinishReason as MistralFinishReason,
        ChatCompletionRequestMessage as MistralMessages,
        ChatCompletionRequestTool as MistralChatCompletionRequestTool,
        ChatCompletionResponse as MistralChatCompletionResponse,
        ChatCompletionStreamRequestTool as MistralChatCompletionStreamRequestTool,
        CompletionChunk as MistralCompletionChunk,
        CompletionEvent as MistralCompletionEvent,
        ContentChunk as MistralContentChunk,
        DocumentURLChunk as MistralDocumentURLChunk,
        FileChunk as MistralFileChunk,
        FunctionCall as MistralFunctionCall,
        FunctionName as MistralFunctionName,
        ImageURL as MistralImageURL,
        ImageURLChunk as MistralImageURLChunk,
        ReferenceChunk as MistralReferenceChunk,
        ResourceChunk as MistralResourceChunk,
        ResourceLinkChunk as MistralResourceLinkChunk,
        TextChunk as MistralTextChunk,
        ThinkChunk as MistralThinkChunk,
        Tool as MistralTool,
        ToolCall as MistralToolCall,
        ToolChoice as MistralToolChoice,
        ToolChoiceEnum as MistralToolChoiceEnum,
        UnknownContentChunk as MistralUnknownContentChunk,
    )
    from mistralai.client.models.assistantmessage import (
        AssistantMessage as MistralAssistantMessage,
        AssistantMessageContent as MistralContent,
    )
    from mistralai.client.models.function import Function as MistralFunction
    from mistralai.client.models.systemmessage import SystemMessage as MistralSystemMessage
    from mistralai.client.models.thinkchunk import Thinking as MistralThinking
    from mistralai.client.models.toolmessage import ToolMessage as MistralToolMessage
    from mistralai.client.models.usermessage import UserMessage as MistralUserMessage
    from mistralai.client.types import UNSET, OptionalNullable as MistralOptionalNullable
    from mistralai.client.types.basemodel import Unset as MistralUnset
    from mistralai.client.utils.eventstreaming import EventStreamAsync as MistralEventStreamAsync
except ImportError as e:  # pragma: lax no cover
    raise ImportError(
        'Please install `mistral` to use the Mistral model, '
        'you can use the `mistral` optional group — `pip install "pydantic-ai-slim[mistral]"`'
    ) from e

# A deprecated legacy `httpx.AsyncClient` raises its own exceptions, which `mistralai` lets through unwrapped too.
# TODO(v3): drop these, along with legacy `httpx.AsyncClient` support.
if TYPE_CHECKING:
    from httpx import (
        HTTPStatusError as _LegacyHTTPStatusError,
        TimeoutException as _LegacyTimeoutException,
        TransportError as _LegacyTransportError,
    )
else:
    # Without legacy `httpx` no error is one of its classes, so the `httpx2` ones, caught anyway, stand in.
    _LegacyHTTPStatusError = legacy_httpx.HTTPStatusError if legacy_httpx is not None else httpx2.HTTPStatusError
    _LegacyTransportError = legacy_httpx.TransportError if legacy_httpx is not None else httpx2.TransportError
    _LegacyTimeoutException = legacy_httpx.TimeoutException if legacy_httpx is not None else httpx2.TimeoutException


@contextmanager
def _map_api_errors(model_name: str) -> Generator[None]:
    try:
        yield
    except MistralError as e:
        # The SDK's base class also covers the `HTTPValidationError` it raises for a 422 and the
        # `ResponseValidationError` it raises for a 200 body it can't parse, not just `SDKError`.
        if e.status_code >= 400:
            raise _map_status_error(e, model_name) from e
        raise ModelAPIError(model_name=model_name, message=e.message) from e
    except (httpx2.HTTPStatusError, _LegacyHTTPStatusError) as e:
        # A retrying transport raises this for a status it gave up on, and `mistralai` lets it through unwrapped.
        body, _, text = _model_errors.transport_error_body(e.response)
        raise _status_error(
            model_name,
            status_code=e.response.status_code,
            body=body,
            parsed=body,
            headers=dict(e.response.headers),
            text=text,
        ) from e
    except (httpx2.TransportError, _LegacyTransportError) as e:
        # `mistralai` doesn't wrap connection errors and timeouts in its own exceptions.
        timeout = isinstance(e, (httpx2.TimeoutException, _LegacyTimeoutException))
        raise _model_errors.connection_error(model_name, transport_error_message(e), e, timeout=timeout) from e


def _map_status_error(e: MistralError, model_name: str) -> ModelHTTPError:
    try:
        error = pydantic_core.from_json(e.body)
    except ValueError:
        error = None
    return _status_error(
        model_name,
        status_code=e.status_code,
        body=e.body,
        parsed=error,
        headers=dict(e.headers),
    )


def _budget_untouched(headers: dict[str, str]) -> bool:
    """Whether a rate limit response shows the whole per-minute token budget still available.

    Mistral sends a prompt larger than the per-minute token budget as a 429 with code `'1300'`, like genuine
    exhaustion, but the remaining budget then equals the limit, so a retry can never succeed.
    """
    remaining = headers.get('x-ratelimit-remaining-tokens-minute')
    return remaining is not None and remaining == headers.get('x-ratelimit-limit-tokens-minute')


def _status_error(
    model_name: str,
    *,
    status_code: int,
    body: object,
    parsed: object,
    headers: dict[str, str],
    text: str | None = None,
) -> ModelHTTPError:
    """The error for a Mistral API error status, classified by `parsed`, the error object its `body` holds.

    Without a message in `parsed`, the status is classified with `text`, the body's text if no SDK read it.
    """
    code = parsed.get('code') if _utils.is_str_dict(parsed) else None
    error_type = parsed.get('type') if _utils.is_str_dict(parsed) else None
    error_message = parsed.get('message') if _utils.is_str_dict(parsed) else None
    message = error_message if isinstance(error_message, str) else text
    # Mistral sends its numeric error codes as strings.
    code = str(code) if isinstance(code, str | int) else None
    suggested_model_id = None
    if error_type == 'invalid_model':
        # Mistral rejects an unknown model name with a 400 of this type (code `'1500'`).
        category = ModelNotFoundError
        suggested_model_id = _suggest_known_model_id_from_provider_error('mistral', model_name)
    # Mistral sends a context window overflow with the type `invalid_request_prompt_too_long` (code `'3059'`).
    # `'3051'` is its generic invalid arguments code, so it only means an overflow when the message says so.
    elif (
        error_type == 'invalid_request_prompt_too_long'
        or (code == '3051' and isinstance(error_message, str) and 'maximum context length' in error_message.lower())
        or (code == '1300' and _budget_untouched(headers))
    ):
        category = ModelContextWindowExceededError
    else:
        category = _model_errors.http_status_category(status_code, message)
    return ModelHTTPError.for_category(
        category,
        status_code=status_code,
        model_name=model_name,
        body=body,
        headers=headers,
        suggested_model_id=suggested_model_id,
        provider_error_code=code,
        provider_error_type=error_type if isinstance(error_type, str) else None,
    )


LatestMistralModelNames = Literal[
    'mistral-large-latest',
    'mistral-medium-latest',
    'mistral-small-latest',
    'magistral-medium-latest',
    'magistral-small-latest',
    'codestral-latest',
    'ministral-14b-latest',
    'ministral-8b-latest',
    'ministral-3b-latest',
]
"""Latest Mistral models: `-latest` aliases are Mistral's canonical model ids."""

MistralModelName = str | LatestMistralModelNames
"""Possible Mistral model names.

Since Mistral supports a variety of date-stamped models, we explicitly list the most popular models but
allow any name in the type hints.
See [the Mistral docs](https://docs.mistral.ai/models) for a full list.
"""

_FINISH_REASON_MAP: dict[MistralFinishReason, FinishReason] = {
    'stop': 'stop',
    'length': 'length',
    'model_length': 'length',
    'error': 'error',
    'tool_calls': 'tool_call',
}

_MISTRAL_REASONING_EFFORT_MAP: dict[ThinkingLevel, Literal['none', 'high']] = {
    True: 'high',
    False: 'none',
    'minimal': 'high',
    'low': 'high',
    'medium': 'high',
    'high': 'high',
    'xhigh': 'high',
    'max': 'high',
}
"""Maps the unified `thinking` setting to `reasoning_effort` when the profile sets no `mistral_reasoning_efforts`.

Small 4 and Medium 3.5 accept only `'high'` (full thinking) and `'none'` (thinking suppressed), so every
enabled level maps to `'high'`; only `thinking=False` maps to `'none'`. See
https://docs.mistral.ai/capabilities/reasoning/.
"""

_MISTRAL_REASONING_EFFORT_ORDER: tuple[MistralReasoningEffort, ...] = get_args(MistralReasoningEffort)
"""Every `reasoning_effort` value, from least to most reasoning."""


class MistralModelSettings(ModelSettings, total=False):
    """Settings used for a Mistral model request."""

    # ALL FIELDS MUST BE `mistral_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    mistral_prompt_cache_key: str
    """Used by Mistral to improve cache hit rates for similar requests, mirroring `openai_prompt_cache_key`.

    See the [Mistral prompt caching documentation](https://docs.mistral.ai/studio-api/conversations/advanced/prompt-caching)
    for more information.
    """

    mistral_watermarking: bool
    """Ask Mistral to watermark the model output, forwarded as the SDK's `watermarking` argument.

    Marking is off by default and must be requested on every call: the organization setting in the
    Mistral console does not apply to API requests. See the
    [Mistral watermarking documentation](https://docs.mistral.ai/inference/watermarking) for how
    detection works and its limits, such as short or constrained output carrying too little signal
    to detect reliably.

    Pydantic AI forwards the flag only: it neither detects nor strips watermarks.
    """


@dataclass(init=False)
class MistralModel(Model[Mistral]):
    """A model that uses Mistral.

    Internally, this uses the [Mistral Python client](https://github.com/mistralai/client-python) to interact with the API.

    [API Documentation](https://docs.mistral.ai/)
    """

    unsupported_settings = frozenset({'citations', 'extra_body', 'logit_bias', 'service_tier', 'top_k'})

    # Mistral's chat API reads PDFs and takes text files inlined into the prompt, and has no audio or video part.
    _unsupported_file_inputs = frozenset({'audio', 'video'})
    # Tool results are text-only here, so a tool's files go on the user channel, framed.
    _relocates_tool_files = True
    _names_every_tool_file = True
    _supported_media_types = {'document': frozenset({'application/pdf', *TEXT_DOCUMENT_MEDIA_TYPES})}

    _model_name: MistralModelName = field(repr=False)
    _provider: Provider[Mistral] = field(repr=False)
    # TODO(v3): remove this field, the deprecated `json_mode_schema_prompt` property and its `__init__` parameter.
    _json_mode_schema_prompt: str = field(repr=False)

    def __init__(
        self,
        model_name: MistralModelName,
        *,
        provider: Literal['mistral'] | Provider[Mistral] = 'mistral',
        profile: ModelProfileSpec | None = None,
        json_mode_schema_prompt: str | None = None,
        settings: ModelSettings | None = None,
    ):
        """Initialize a Mistral model.

        Args:
            model_name: The name of the model to use.
            provider: The provider to use for authentication and API access. Can be either the string
                'mistral' or an instance of `Provider[Mistral]`. If not provided, a new provider will be
                created using the other parameters.
            profile: The model profile to use. Defaults to a profile picked by the provider based on the model name.
            json_mode_schema_prompt: Deprecated, to be removed in v3: it has no effect. The instructions for
                prompted output come from the `template` of [`PromptedOutput`][pydantic_ai.output.PromptedOutput],
                or else the model profile's
                [`prompted_output_template`][pydantic_ai.profiles.ModelProfile.prompted_output_template].
            settings: Model-specific settings that will be used as defaults for this model.
        """
        self._model_name = model_name
        if json_mode_schema_prompt is None:
            json_mode_schema_prompt = 'Answer in JSON Object, respect the format:\n```\n{schema}\n```\n'
        else:
            warnings.warn(
                '`json_mode_schema_prompt` is deprecated and will be removed in v3, as it has no effect. Set the '
                'instructions for prompted output with `PromptedOutput(template=...)` or the model profile setting '
                '`prompted_output_template`.',
                PydanticAIDeprecationWarning,
                stacklevel=2,
            )
        self._json_mode_schema_prompt = json_mode_schema_prompt

        if isinstance(provider, str):
            provider = infer_provider(provider)
        self._provider = provider

        super().__init__(settings=settings, profile=profile)

    # The message is spelled out on each decorator rather than shared: a type checker only reports a deprecation
    # whose message is a string literal.
    @property
    @deprecated(
        '`json_mode_schema_prompt` is deprecated and will be removed in v3, as it has no effect.',
        category=PydanticAIDeprecationWarning,
    )
    def json_mode_schema_prompt(self) -> str:
        """Deprecated, to be removed in v3: it has no effect."""
        return self._json_mode_schema_prompt

    @json_mode_schema_prompt.setter
    @deprecated(
        '`json_mode_schema_prompt` is deprecated and will be removed in v3, as it has no effect.',
        category=PydanticAIDeprecationWarning,
    )
    def json_mode_schema_prompt(self, value: str) -> None:
        self._json_mode_schema_prompt = value

    @property
    def client(self) -> Mistral:
        return self._provider.client

    @property
    def base_url(self) -> str:
        return self._provider.base_url

    @property
    def model_name(self) -> MistralModelName:
        """The model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The model provider."""
        return self._provider.name

    @cached_property
    def profile(self) -> MistralModelProfile:
        """The model profile."""
        return cast(MistralModelProfile, super().profile)

    def _instance_profile_defaults(self, profile: ModelProfile) -> ModelProfile:
        """Default `mistral_supports_user_message_after_tool_message` by host, unless the provider's profile sets it.

        This is a host-based default `models/AGENTS.md` allows: Mistral's own API accepts a `user` message right after
        a `tool` message (verified live 2026-11-26 on its current models), while a self-hosted or Mistral-compatible
        endpoint may still reject it, so any other host keeps the separator. Leaving it in only costs an extra
        assistant message, and the user's `profile=` can set it either way.
        """
        if 'mistral_supports_user_message_after_tool_message' in profile:
            return profile
        is_mistral_api = httpx2.URL(self.base_url).host == 'api.mistral.ai'
        return merge_profile(
            profile, MistralModelProfile(mistral_supports_user_message_after_tool_message=is_mistral_api)
        )

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        """Make a non-streaming request to the model from Pydantic AI call."""
        check_allow_model_requests()
        model_settings, model_request_parameters = self.prepare_request(
            model_settings,
            model_request_parameters,
        )
        response = await self._completions_create(
            messages, cast(MistralModelSettings, model_settings or {}), model_request_parameters
        )
        model_response = self._process_response(response)
        return model_response

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        """Make a streaming request to the model from Pydantic AI call."""
        check_allow_model_requests()
        model_settings, model_request_parameters = self.prepare_request(
            model_settings,
            model_request_parameters,
        )
        with _map_api_errors(self.model_name):
            response = await self._stream_completions_create(
                messages, cast(MistralModelSettings, model_settings or {}), model_request_parameters
            )
        async with response:
            yield await self._process_streamed_response(response, model_request_parameters)

    async def _completions_create(
        self,
        messages: list[ModelMessage],
        model_settings: MistralModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> MistralChatCompletionResponse:
        """Make a non-streaming request to the model."""
        # TODO(Marcelo): We need to replace the current MistralAI client to use the beta client.
        # See https://docs.mistral.ai/agents/connectors/websearch/ to support web search.
        tools, tool_choice = self._get_tool_choice(model_request_parameters, model_settings)

        with _map_api_errors(self.model_name):
            response = await self.client.chat.complete_async(
                model=str(self._model_name),
                messages=await self._map_messages(messages, model_request_parameters),
                n=1,
                tools=cast(list[MistralChatCompletionRequestTool], tools) if tools else UNSET,
                tool_choice=tool_choice,
                stream=False,
                max_tokens=model_settings.get('max_tokens', UNSET),
                temperature=model_settings.get('temperature', UNSET),
                top_p=model_settings.get('top_p', 1),
                timeout_ms=self._get_timeout_ms(model_settings.get('timeout')),
                retries=self._get_retries(model_settings),
                random_seed=model_settings.get('seed', UNSET),
                presence_penalty=model_settings.get('presence_penalty'),
                frequency_penalty=model_settings.get('frequency_penalty'),
                stop=model_settings.get('stop_sequences', None),
                reasoning_effort=self._translate_thinking(model_request_parameters),
                parallel_tool_calls=model_settings.get('parallel_tool_calls'),
                prompt_cache_key=model_settings.get('mistral_prompt_cache_key', UNSET),
                watermarking=model_settings.get('mistral_watermarking', UNSET),
                http_headers=self._http_headers(model_settings),
            )

        assert response, 'An unexpected empty response from Mistral.'
        return response

    async def _stream_completions_create(
        self,
        messages: list[ModelMessage],
        model_settings: MistralModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> MistralEventStreamAsync[MistralCompletionEvent]:
        """Create a streaming completion request to the Mistral model."""
        response: MistralEventStreamAsync[MistralCompletionEvent] | None
        mistral_messages = await self._map_messages(messages, model_request_parameters)
        reasoning_effort = self._translate_thinking(model_request_parameters)

        # TODO(Marcelo): We need to replace the current MistralAI client to use the beta client.
        # See https://docs.mistral.ai/agents/connectors/websearch/ to support web search.
        tools, tool_choice = self._get_tool_choice(model_request_parameters, model_settings)

        response = await self.client.chat.stream_async(
            model=str(self._model_name),
            messages=mistral_messages,
            n=1 if tools else UNSET,
            tools=cast(list[MistralChatCompletionStreamRequestTool], tools) if tools else UNSET,
            tool_choice=tool_choice,
            stream=True,
            temperature=model_settings.get('temperature', UNSET),
            top_p=model_settings.get('top_p', 1 if tools or model_request_parameters.output_tools else None),
            max_tokens=model_settings.get('max_tokens', UNSET),
            timeout_ms=self._get_timeout_ms(model_settings.get('timeout')),
            retries=self._get_retries(model_settings),
            random_seed=model_settings.get('seed', UNSET),
            presence_penalty=model_settings.get('presence_penalty'),
            frequency_penalty=model_settings.get('frequency_penalty'),
            stop=model_settings.get('stop_sequences', None),
            reasoning_effort=reasoning_effort,
            parallel_tool_calls=model_settings.get('parallel_tool_calls'),
            prompt_cache_key=model_settings.get('mistral_prompt_cache_key', UNSET),
            watermarking=model_settings.get('mistral_watermarking', UNSET),
            http_headers=self._http_headers(model_settings),
        )
        assert response, 'An unexpected empty response from Mistral.'
        return response

    @staticmethod
    def _http_headers(model_settings: MistralModelSettings) -> dict[str, str]:
        """The per-request headers: `extra_headers`, with one `user-agent`, the caller's if they set one, else ours.

        The SDK's `CustomUserAgentHook` replaces a `user-agent` that doesn't start with its `mistral-client-python/`
        label (and raises `IndexError` on one without a space), and a `user-agent` under another spelling would go
        out as a second line next to it. So every spelling folds into one lowercase `user-agent` behind that label.
        """
        headers = dict(model_settings.get('extra_headers', {}))
        user_agents = [headers.pop(name) for name in [*headers] if name.lower() == 'user-agent']
        user_agent = user_agents[-1] if user_agents else get_user_agent()
        headers['user-agent'] = f'mistral-client-python/{MISTRAL_SDK_VERSION} {user_agent}'
        return headers

    def _get_tool_choice(
        self,
        model_request_parameters: ModelRequestParameters,
        model_settings: MistralModelSettings,
    ) -> tuple[list[MistralTool] | None, MistralToolChoice | MistralToolChoiceEnum | None]:
        """Get tools and tool choice for the model.

        Returns a tuple of (tools, tool_choice):
        - tools: List of MistralTool definitions to send, or None if no tools
        - tool_choice: "auto", "any", "none", "required", a `ToolChoice` naming a single forced tool, or None

        Tool choice semantics:
        - "auto": Default mode. Model decides if it uses the tool or not.
        - "any": Select any tool.
        - "none": Prevents tool use.
        - "required": Forces tool use.
        """
        resolved_tool_choice = resolve_tool_choice(model_settings, model_request_parameters)
        tool_defs = model_request_parameters.declared_tool_defs

        tool_choice: MistralToolChoice | MistralToolChoiceEnum
        match resolved_tool_choice:
            case 'auto':
                tool_choice = 'auto'
            case 'required':
                tool_choice = 'any'
            case 'none':
                # Mistral returns garbled responses when tool_choice='none' with tools present.
                # Don't send tools at all.
                return None, None
            case ('required', tool_names) if len(tool_names) == 1:
                # Name the single forced tool natively and keep all tools, so the tools prefix stays cacheable.
                (tool_name,) = tool_names
                tool_choice = MistralToolChoice(function=MistralFunctionName(name=tool_name))
            case (tool_choice_mode, tool_names):
                # Breaks caching, but Mistral doesn't support limiting tools to a subset via API arg
                tool_defs = {k: v for k, v in tool_defs.items() if k in tool_names}
                tool_choice = 'auto' if tool_choice_mode == 'auto' else 'any'
            case _:
                assert_never(resolved_tool_choice)

        if not tool_defs:
            return None, None

        # A profile's `json_schema_transformer` sets `strict` from the schema on every tool that leaves it unset,
        # so on such a model `strict=True` needn't be the user's request: `zai-glm-5-3` would get strict mode on
        # every tool unasked.
        sends_strict = self.profile.get('json_schema_transformer') is None
        _tool_functions = [
            MistralFunction(
                name=r.name,
                parameters=r.parameters_json_schema,
                description=r.description or '',
                strict=True if sends_strict and r.strict is True else None,
            )
            for r in tool_defs.values()
        ]
        tools = [MistralTool(function=f) for f in _tool_functions]

        return tools, tool_choice

    def _process_response(self, response: MistralChatCompletionResponse) -> ModelResponse:
        """Process a non-streamed response, and prepare a message to return."""
        if not response.choices:
            raise ModelEmptyResponseError(
                self.model_name, f'Empty response from {self.system}: no choices', body=response.model_dump()
            )

        choice = response.choices[0]
        if choice.message is None:
            raise ModelEmptyResponseError(
                self.model_name, 'Unexpected empty response message from Mistral', body=response.model_dump()
            )
        content = choice.message.content
        tool_calls = choice.message.tool_calls

        parts: list[ModelResponsePart] = []
        text, thinking = _map_content(content)
        for thought in thinking:
            parts.append(ThinkingPart(content=thought))
        if text:
            parts.append(TextPart(content=text))

        if isinstance(tool_calls, list):
            for tool_call in tool_calls:
                tool = self._map_mistral_to_pydantic_tool_call(tool_call=tool_call)
                parts.append(tool)

        raw_finish_reason = choice.finish_reason
        provider_details: dict[str, Any] = {'finish_reason': raw_finish_reason}
        if response.created:  # pragma: no branch
            provider_details['timestamp'] = number_to_datetime(response.created)
        if (service_tier := _service_tier(response)) is not None:
            provider_details['service_tier'] = service_tier
        finish_reason = _FINISH_REASON_MAP.get(raw_finish_reason)

        return ModelResponse(
            parts=parts,
            usage=_map_usage(response, self._provider.name, self._provider.base_url, response.model),
            model_name=response.model,
            provider_response_id=response.id,
            provider_name=self._provider.name,
            provider_url=self._provider.base_url,
            finish_reason=finish_reason,
            provider_details=provider_details,
        )

    async def _process_streamed_response(
        self,
        response: MistralEventStreamAsync[MistralCompletionEvent],
        model_request_parameters: ModelRequestParameters,
    ) -> StreamedResponse:
        """Process a streamed response, and prepare a streaming response to return."""
        peekable_response: _utils.PeekableAsyncStream[
            MistralCompletionEvent, MistralEventStreamAsync[MistralCompletionEvent]
        ] = _utils.PeekableAsyncStream(response)
        with _map_api_errors(self.model_name):
            first_chunk = await peekable_response.peek()
        if isinstance(first_chunk, _utils.Unset):
            raise ModelEmptyResponseError(self.model_name, 'Streamed response ended without content or tool calls')

        return MistralStreamedResponse(
            model_request_parameters=model_request_parameters,
            _response=peekable_response,
            _model_name=first_chunk.data.model,
            _provider_name=self._provider.name,
            _provider_url=self._provider.base_url,
            _provider_timestamp=number_to_datetime(first_chunk.data.created) if first_chunk.data.created else None,
        )

    @staticmethod
    def _map_mistral_to_pydantic_tool_call(tool_call: MistralToolCall) -> ToolCallPart:
        """Maps a MistralToolCall to a ToolCall."""
        tool_call_id = tool_call.id or _generate_tool_call_id()
        func_call = tool_call.function

        return ToolCallPart(func_call.name, func_call.arguments, tool_call_id)

    @staticmethod
    def _map_tool_call(t: ToolCallPart) -> MistralToolCall:
        """Maps a pydantic-ai ToolCall to a MistralToolCall."""
        return MistralToolCall(
            id=_utils.guard_tool_call_id(t=t),
            type='function',
            function=MistralFunctionCall(name=t.tool_name, arguments=t.args_as_json_str()),
        )

    @staticmethod
    def _get_timeout_ms(timeout: HTTPTimeout | int | float | None) -> int | None:
        """Convert a timeout to milliseconds."""
        if timeout is None:
            return None
        if isinstance(timeout, (int, float)):
            return int(1000 * timeout)
        raise NotImplementedError('Timeout object is not yet supported for MistralModel.')

    @staticmethod
    def _get_retries(model_settings: MistralModelSettings) -> None | MistralUnset:
        """Map `max_retries` onto the SDK's per-request `retries`.

        Mistral's retry config bounds retries by elapsed time rather than by count, so only `0` can be expressed:
        `None` turns retries off for the request, and `UNSET` keeps the client's `retry_config`.
        """
        return None if model_settings.get('max_retries') == 0 else UNSET

    def _translate_thinking(
        self,
        model_request_parameters: ModelRequestParameters,
    ) -> MistralReasoningEffort | MistralUnset:
        """Map the unified `thinking` setting to Mistral's `reasoning_effort`.

        A model whose profile sets `mistral_reasoning_efforts` (such as Mistral Large 4) gets the closest effort it
        accepts. Otherwise, a model with adjustable reasoning gets `'high'` or `'none'`, and a model that always
        reasons with no effort to set (the dated `magistral` ids) receives nothing, not even for `thinking=False`.
        """
        thinking = model_request_parameters.thinking
        if thinking is None:
            return UNSET
        if (accepted := self.profile.get('mistral_reasoning_efforts')) is not None:
            return self._closest_reasoning_effort(thinking, accepted)
        if self.profile.get('thinking_always_enabled', False):
            return UNSET
        return _MISTRAL_REASONING_EFFORT_MAP[thinking]

    @staticmethod
    def _closest_reasoning_effort(
        thinking: ThinkingLevel, accepted: frozenset[MistralReasoningEffort]
    ) -> MistralReasoningEffort | MistralUnset:
        """Map the unified `thinking` setting to the closest `reasoning_effort` the model accepts.

        `thinking=False` maps to `'none'` if accepted, else the lowest accepted effort.
        """
        requested: MistralReasoningEffort
        if thinking is False:
            requested = 'none'
        # `True` asks for `'high'`, Mistral's recommended default.
        elif thinking is True:
            requested = 'high'
        # The API also takes `'max'`, but `mistralai` before 3.5 doesn't list it and leaves it out of the request
        # instead of sending it, so `'max'` asks for the highest effort the SDK can send.
        elif thinking == 'max':
            requested = 'xhigh'
        else:
            requested = thinking
        order = _MISTRAL_REASONING_EFFORT_ORDER
        accepted_in_order: list[MistralReasoningEffort] = [effort for effort in order if effort in accepted]
        # The lowest accepted effort at or above the requested one, else the highest.
        for effort in accepted_in_order:
            if order.index(effort) >= order.index(requested):
                return effort
        return accepted_in_order[-1] if accepted_in_order else UNSET

    async def _map_user_message(self, message: ModelRequest) -> AsyncIterable[MistralMessages]:
        file_content: list[UserContent] = []
        for part in _sendable_request_parts(message.parts):
            if isinstance(part, SystemPromptPart):
                yield MistralSystemMessage(content=part.content)
            elif isinstance(part, UserPromptPart):
                yield await self._map_user_prompt(part)
            elif isinstance(part, ToolReturnPart):
                tool_text, files = part.model_response_str_and_user_content()
                file_content.extend(files)
                yield MistralToolMessage(
                    tool_call_id=part.tool_call_id,
                    content=tool_text,
                )
            elif isinstance(part, (InstructionBaselinePart, InstructionDeltaPart)):
                raise _unprojected_instruction_delta_error()
            elif isinstance(part, _UnpreparedPart):  # pragma: no cover
                raise _unprepared_part_error(part)
            elif isinstance(part, SpeechPart):  # pragma: no cover
                # Unconverted realtime speech; `prepare_messages` turns these into `UserPromptPart`s in `Model.prepare_messages`.
                raise _unconverted_speech_part_error()
            else:
                assert_never(part)
        if file_content:
            yield await self._map_user_prompt(UserPromptPart(content=file_content))

    async def _map_messages(
        self, messages: Sequence[ModelMessage], model_request_parameters: ModelRequestParameters
    ) -> list[MistralMessages]:
        """Just maps a `pydantic_ai.Message` to a `MistralMessage`."""
        mistral_messages: list[MistralMessages] = []
        for message in messages:
            match message:
                case ModelRequest():
                    async for msg in self._map_user_message(message):
                        mistral_messages.append(msg)
                case ModelResponse():
                    if (assistant_message := self._map_model_response(message)) is not None:
                        mistral_messages.append(assistant_message)
                case _:
                    assert_never(message)
        if instruction_parts := self._get_instruction_parts(messages, model_request_parameters):
            system_prompt_count = next(
                (i for i, m in enumerate(mistral_messages) if not isinstance(m, MistralSystemMessage)),
                len(mistral_messages),
            )
            mistral_messages[system_prompt_count:system_prompt_count] = [
                MistralSystemMessage(content=part.content) for part in instruction_parts
            ]

        return self._separate_tool_and_user_messages_if_needed(mistral_messages)

    def _separate_tool_and_user_messages_if_needed(
        self, mistral_messages: list[MistralMessages]
    ) -> list[MistralMessages]:
        """Separate a `tool` message from a following `user` message, unless the profile says the API takes them."""
        if self.profile.get('mistral_supports_user_message_after_tool_message', False):
            return mistral_messages
        return _separate_tool_and_user_messages(mistral_messages)

    def _map_model_response(self, message: ModelResponse) -> MistralAssistantMessage | None:
        content_chunks: list[MistralContentChunk] = []
        thinking_chunks: list[MistralThinking] = []
        tool_calls: list[MistralToolCall] = []

        for part in message.parts:
            match part:
                case TextPart():
                    content_chunks.append(MistralTextChunk(text=part.content))
                case ThinkingPart():
                    thinking_chunks.append(MistralTextChunk(text=part.content))
                case ToolCallPart():
                    tool_calls.append(self._map_tool_call(part))
                case NativeToolCallPart() | NativeToolReturnPart():  # pragma: no cover
                    # This is currently never returned from mistral
                    pass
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
                    assert_never(part)
        if thinking_chunks:
            content_chunks.insert(0, MistralThinkChunk(thinking=thinking_chunks))
        if not content_chunks and not tool_calls:
            # Mistral rejects an assistant message with neither content nor tool calls
            # (e.g. an empty `ModelResponse` the agent graph retries). Omit it, mirroring
            # the OpenAI and Anthropic adapters.
            return None
        return MistralAssistantMessage(content=content_chunks, tool_calls=tool_calls)

    async def _map_user_prompt(self, part: UserPromptPart) -> MistralUserMessage:
        content: str | list[MistralContentChunk]
        if isinstance(part.content, str):
            content = part.content
        else:
            content = []
            for item in part.content:
                match item:
                    case str():
                        content.append(MistralTextChunk(text=item))
                    case TextContent():
                        content.append(MistralTextChunk(text=item.content))
                    case ImageUrl():
                        content.append(await self._map_image_url(item))
                    case BinaryContent():
                        content.append(self._map_binary_content(item))
                    case DocumentUrl():
                        content.append(await self._map_document_url(item))
                    case AudioUrl():
                        raise _FeatureUnsupportedNotImplementedError(
                            self.model_name, 'audio_input', 'AudioUrl is not supported in Mistral user prompts'
                        )
                    case VideoUrl():
                        raise _FeatureUnsupportedNotImplementedError(
                            self.model_name, 'video_input', 'VideoUrl is not supported in Mistral user prompts'
                        )
                    case UploadedFile():
                        raise _FeatureUnsupportedNotImplementedError(
                            self.model_name,
                            'uploaded_file_input',
                            'UploadedFile is not supported in Mistral user prompts',
                        )
                    case CachePoint():
                        pass
                    case _:
                        assert_never(item)
        return MistralUserMessage(content=content)

    @staticmethod
    async def _map_image_url(item: ImageUrl) -> MistralImageURLChunk:
        if item.force_download:
            downloaded = await _download_item(item, data_format='base64_uri')
            image_url = MistralImageURL(url=downloaded['data'])
        else:
            image_url = MistralImageURL(url=item.url)
        if metadata := item.vendor_metadata:
            image_url.detail = metadata.get('detail', 'auto')
        return MistralImageURLChunk(image_url=image_url, type='image_url')

    @staticmethod
    def _is_inlined_as_text(item: BinaryContent) -> bool:
        """Whether `item` is inlined as a text chunk. An `image/*+yaml` type is an image, and keeps its image chunk."""
        return _is_text_like_media_type(item.media_type) or (
            _has_yaml_structured_suffix(item.media_type) and not item.is_image
        )

    def _inlines_text_file(self, item: BinaryContent | DocumentUrl) -> bool:
        if isinstance(item, BinaryContent):
            return self._is_inlined_as_text(item)
        return _is_text_like_media_type(item.media_type)

    def _map_binary_content(self, item: BinaryContent) -> MistralContentChunk:
        if self._is_inlined_as_text(item):
            return MistralTextChunk(
                text=self._format_inlined_text_file(
                    item.data.decode('utf-8'),
                    media_type=item.media_type,
                    identifier=item.identifier,
                )
            )
        elif item.is_image:
            image_url = MistralImageURL(url=item.data_uri)
            if metadata := item.vendor_metadata:
                image_url.detail = metadata.get('detail', 'auto')
            return MistralImageURLChunk(image_url=image_url, type='image_url')
        elif item.media_type == 'application/pdf':
            return MistralDocumentURLChunk(document_url=item.data_uri, type='document_url')
        else:
            raise _FeatureUnsupportedNotImplementedError(
                self.model_name,
                file_input_feature(item),
                'BinaryContent other than text-like, image, or PDF is not supported in Mistral user prompts',
            )

    async def _map_document_url(self, item: DocumentUrl) -> MistralContentChunk:
        if _is_text_like_media_type(item.media_type):
            downloaded_text = await _download_item(item, data_format='text')
            return MistralTextChunk(
                text=self._format_inlined_text_file(
                    downloaded_text['data'],
                    media_type=item.media_type,
                    identifier=item.identifier,
                )
            )
        elif item.media_type == 'application/pdf':
            if item.force_download:
                downloaded = await _download_item(item, data_format='base64_uri')
                return MistralDocumentURLChunk(document_url=downloaded['data'], type='document_url')
            else:
                return MistralDocumentURLChunk(document_url=item.url, type='document_url')
        else:
            raise _FeatureUnsupportedNotImplementedError(
                self.model_name,
                'document_input',
                'DocumentUrl other than text-like or PDF is not supported in Mistral user prompts',
            )


def _separate_tool_and_user_messages(mistral_messages: list[MistralMessages]) -> list[MistralMessages]:
    # Insert an assistant message between a tool message and a following user message, for endpoints that
    # reject the sequence with `Unexpected role 'user' after role 'tool'`.
    processed_messages: list[MistralMessages] = []
    for i, current_message in enumerate(mistral_messages):
        processed_messages.append(current_message)

        if isinstance(current_message, MistralToolMessage) and i + 1 < len(mistral_messages):
            next_message = mistral_messages[i + 1]
            if isinstance(next_message, MistralUserMessage):
                # Insert a dummy assistant message
                processed_messages.append(MistralAssistantMessage(content=[MistralTextChunk(text='OK')]))

    return processed_messages


MistralToolCallId = str | None


@dataclass
class MistralStreamedResponse(StreamedResponse):
    """Implementation of `StreamedResponse` for Mistral models."""

    _model_name: MistralModelName
    _response: _utils.PeekableAsyncStream[MistralCompletionEvent, MistralEventStreamAsync[MistralCompletionEvent]]
    _provider_name: str
    _provider_url: str
    _provider_timestamp: datetime | None = None
    _timestamp: datetime = field(default_factory=_now_utc)
    _usage_received: bool | None = field(default=False, init=False)

    async def close_stream(self) -> None:
        await self._response.source.response.aclose()

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        with _map_api_errors(self._model_name):
            if self._provider_timestamp is not None:  # pragma: no branch
                self.provider_details = {'timestamp': self._provider_timestamp}
            # The SDK ends a stream that breaks off before its terminal chunk silently, so it was cut off unless a
            # chunk reports a finish reason.
            self.state = 'incomplete'
            chunk: MistralCompletionEvent
            async for chunk in self._response:
                for event in self._map_chunk(chunk.data):
                    yield event

    def _map_chunk(self, chunk: MistralCompletionChunk) -> Iterator[ModelResponseStreamEvent]:
        self._add_usage(
            _map_usage(chunk, self._provider_name, self._provider_url, self._model_name),
            reported=chunk.usage is not None,
        )

        if chunk.id:  # pragma: no branch
            self.provider_response_id = chunk.id

        if (service_tier := _service_tier(chunk)) is not None:
            self.provider_details = {**(self.provider_details or {}), 'service_tier': service_tier}

        try:
            choice = chunk.choices[0]
        except IndexError:
            return

        if raw_finish_reason := choice.finish_reason:
            self.provider_details = {**(self.provider_details or {}), 'finish_reason': raw_finish_reason}
            self.finish_reason = _FINISH_REASON_MAP.get(raw_finish_reason)
            self.state = 'complete'

        # Handle the text part of the response
        content = choice.delta.content
        text, thinking = _map_content(content)
        for thought in thinking:
            yield from self._parts_manager.handle_thinking_delta(vendor_part_id='thinking', content=thought)
        if text:
            yield from self._parts_manager.handle_text_delta(vendor_part_id='content', content=text)

        yield from self._handle_tool_call_deltas(choice.delta.tool_calls or [])

    def _handle_tool_call_deltas(self, tool_calls: list[MistralToolCall]) -> Iterator[ModelResponseStreamEvent]:
        """Accumulate streamed tool-call fragments that share a wire `index` into one call.

        Continuation deltas can carry an empty name, and the SDK fills an absent id with `'null'`;
        both are normalized to `None` so the first name and id are retained.
        """
        for dtc in tool_calls:
            yield from self._parts_manager.handle_tool_call_delta_events(
                vendor_part_id=dtc.index,
                tool_name=dtc.function.name or None,
                args=dtc.function.arguments,
                tool_call_id=None if dtc.id == 'null' else dtc.id,
            )

    @property
    def model_name(self) -> MistralModelName:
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


if TYPE_CHECKING:
    # TODO(v3): remove these deprecated constants and the `__getattr__` at the bottom of this module.
    VALID_JSON_TYPE_MAPPING: dict[str, type]
    """Deprecated, to be removed in v3: the Python type for each JSON schema type."""
    SIMPLE_JSON_TYPE_MAPPING: dict[str, str]
    """Deprecated, to be removed in v3: the Python type name for each JSON schema type but `object`."""


def _map_usage(
    response: MistralChatCompletionResponse | MistralCompletionChunk,
    provider: str,
    provider_url: str,
    model: str,
) -> RequestUsage:
    """Maps a Mistral Completion Chunk or Chat Completion Response to a Usage."""
    if response.usage is None:
        return RequestUsage(unmeasured_requests=1)
    usage_data = response.usage.model_dump(exclude_none=True)
    details: dict[str, int] = {
        k: v
        for k, v in usage_data.items()
        if k not in {'prompt_tokens', 'completion_tokens', 'total_tokens'}
        if isinstance(v, int)
    }
    # genai-prices reads these into `output_reasoning_tokens` but not into `details`, which instrumentation reports.
    # `prompt_tokens_details.cached_tokens` stays out: it already becomes `cache_read_tokens`.
    completion_details = usage_data.get('completion_tokens_details')
    reasoning_tokens = completion_details.get('reasoning_tokens') if _utils.is_str_dict(completion_details) else None
    if isinstance(reasoning_tokens, int) and reasoning_tokens:
        details['reasoning_tokens'] = reasoning_tokens
    return RequestUsage.extract(
        dict(model=model, usage=usage_data),
        provider=provider,
        provider_url=provider_url,
        provider_fallback='mistral',
        details=details or None,
    )


def _service_tier(response: MistralChatCompletionResponse | MistralCompletionChunk) -> str | None:
    """The tier that served the request, which Mistral reports in `usage`."""
    service_tier = response.usage.service_tier if response.usage is not None else None
    return service_tier if isinstance(service_tier, str) else None


def _map_content(content: MistralOptionalNullable[MistralContent]) -> tuple[str | None, list[str]]:
    """Maps the delta content from a Mistral Completion Chunk to a string or None."""
    text: str | None = None
    thinking: list[str] = []

    if isinstance(content, MistralUnset) or not content:
        return None, []
    elif isinstance(content, list):
        for chunk in content:
            match chunk:
                case MistralTextChunk():
                    text = (text or '') + chunk.text
                case MistralThinkChunk():
                    thinking.extend(_map_think_chunk(chunk))
                case MistralReferenceChunk():
                    pass
                case (
                    MistralImageURLChunk()
                    | MistralDocumentURLChunk()
                    | MistralFileChunk()
                    | MistralAudioChunk()
                    | MistralResourceChunk()
                    | MistralResourceLinkChunk()
                ):  # pragma: no cover
                    pass
                case MistralUnknownContentChunk():  # pragma: no cover
                    pass
                case _:
                    assert_never(chunk)
    elif isinstance(content, str):
        text = content

    # Note: Check len to handle potential mismatch between function calls and responses from the API. (`msg: not the same number of function class and responses`)
    if text and len(text) == 0:  # pragma: no cover
        text = None

    return text, thinking


def _map_think_chunk(chunk: MistralThinkChunk) -> list[str]:
    thinking: list[str] = []
    for thought in chunk.thinking:
        if thought.type == 'text':  # pragma: no branch
            thinking.append(thought.text)
    return thinking


def __getattr__(name: str) -> object:
    deprecated_mappings: dict[str, dict[str, type] | dict[str, str]] = {
        'VALID_JSON_TYPE_MAPPING': {
            'string': str,
            'integer': int,
            'number': float,
            'boolean': bool,
            'array': list,
            'object': dict,
            'null': type(None),
        },
        'SIMPLE_JSON_TYPE_MAPPING': {
            'string': 'str',
            'integer': 'int',
            'number': 'float',
            'boolean': 'bool',
            'array': 'list',
            'null': 'None',
        },
    }
    if (mapping := deprecated_mappings.get(name)) is not None:
        warnings.warn(
            f'`{name}` is deprecated and will be removed in v3, as Pydantic AI no longer uses it. '
            'Define your own mapping if you need one.',
            PydanticAIDeprecationWarning,
            stacklevel=2,
        )
        return mapping
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
