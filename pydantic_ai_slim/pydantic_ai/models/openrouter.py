from __future__ import annotations as _annotations

from collections.abc import AsyncGenerator, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal
from itertools import chain
from typing import Annotated, Any, Literal, TypeAlias, cast

from pydantic import BaseModel, Discriminator, ValidationError, field_validator
from typing_extensions import TypedDict, override

from .. import _model_errors, usage
from .._gateway_cost import parse_cost
from .._run_context import RunContext
from .._utils import is_str_dict
from ..exceptions import (
    ModelAPIError,
    ModelContextWindowExceededError,
    ModelHTTPError,
    ModelRequestRejectedError,
    UserError,
)
from ..messages import (
    BinaryContent,
    CachePoint,
    FinishReason,
    ModelMessage,
    ModelResponse,
    ModelResponseStreamEvent,
    ModelSettingsDeltaPart,
    PartStartEvent,
    ThinkingPart,
    UserContent,
    VideoUrl,
)
from ..native_tools import AbstractNativeTool, AdvisorTool, OpenRouterWebSearchToolSettings, WebSearchTool
from ..profiles import ModelProfileSpec
from ..providers import Provider
from ..providers.openrouter import OpenRouterModelProfile, OpenRouterProvider
from ..settings import CacheSetting, ModelSettings, ThinkingLevel, merge_model_settings
from ..tools import ToolDefinition
from . import (
    ModelRequestParameters,
    StreamedResponse,
    _download_item,  # pyright: ignore[reportPrivateUsage]
    _effort_window_baseline,  # pyright: ignore[reportPrivateUsage]
    _request_scoped_suffix_start,  # pyright: ignore[reportPrivateUsage]
    _request_scoped_tail_texts,  # pyright: ignore[reportPrivateUsage]
    _without_model_settings_deltas,  # pyright: ignore[reportPrivateUsage]
)
from ._prompt_cache import (
    excess_cache_points,
    instruction_cache_boundaries,
    previous_tail_needing_breakpoint,
    raise_earlier_cache_ttls,
    split_cache_setting,
    split_instruction_cache_points,
)
from ._reasoning_details import ReasoningDetail, from_reasoning_detail, into_reasoning_detail
from ._tool_choice import support_tool_forcing, tool_forcing_unavailable_reason

try:
    from openai import APIConnectionError, APIError, AsyncOpenAI, omit
    from openai.types import chat, completion_usage
    from openai.types.chat import chat_completion, chat_completion_chunk, chat_completion_message_function_tool_call
    from openai.types.chat.chat_completion_content_part_param import ChatCompletionContentPartParam
    from openai.types.chat.chat_completion_message import Annotation as _OpenAIAnnotation
    from openai.types.chat.chat_completion_tool_choice_option_param import ChatCompletionToolChoiceOptionParam
    from openai.types.chat.completion_create_params import WebSearchOptions
    from openai.types.shared import ReasoningEffort

    from .openai import OpenAIChatModel, OpenAIChatModelSettings, OpenAIStreamedResponse
    from .openai._chat_completions import LenientChatCompletion, LenientChatCompletionChunk
    from .openai._errors import flags_input, metadata_raw_reports_context_window
    from .openai._response_fields import map_usage as _map_openai_usage
except ImportError as _import_error:
    raise ImportError(
        'Please install `openai` to use the OpenRouter model, '
        'you can use the `openai` optional group — `pip install "pydantic-ai-slim[openai]"`'
    ) from _import_error


class _LeadingCachePointPlaceholder(dict[str, Any]):
    """The empty text part a `CachePoint` opening a user message sits on until `_move_leading_cache_controls` moves it.

    A subclass, so the placeholder is told apart from a user's own empty text part by type, not shape.
    """


_CHAT_FINISH_REASON_MAP: dict[Literal['stop', 'length', 'tool_calls', 'content_filter', 'error'], FinishReason] = {
    'stop': 'stop',
    'length': 'length',
    'tool_calls': 'tool_call',
    'content_filter': 'content_filter',
    'error': 'error',
}

# https://openrouter.ai/docs/guides/best-practices/reasoning-tokens
_OPENROUTER_EFFORT_MAP: dict[ThinkingLevel, Literal['low', 'medium', 'high', 'max', 'none']] = {
    True: 'medium',
    False: 'none',
    'minimal': 'low',
    'low': 'low',
    'medium': 'medium',
    'high': 'high',
    'xhigh': 'high',
    # OpenRouter snaps `max` to the highest effort each routed model supports.
    'max': 'max',
}


class _VideoURL(TypedDict):
    """Video URL payload for OpenRouter content parts."""

    url: str


class _ChatCompletionContentPartVideoUrlParam(TypedDict):
    """Video URL content part parameter for OpenRouter.

    OpenRouter supports video_url content parts, which the OpenAI client doesn't support.
    The structure mirrors the image_url format with a video_url field.
    """

    video_url: _VideoURL

    type: Literal['video_url']
    """The type of content part."""


class _ReasoningEffortUpdate(TypedDict):
    effort: Literal['low', 'medium', 'high', 'max', 'none']


class _ConfigurationUpdate(TypedDict):
    reasoning: _ReasoningEffortUpdate


class _ChatCompletionConfigurationUpdateMessageParam(chat.ChatCompletionSystemMessageParam):
    """A content-less system message that changes the reasoning effort from its position on.

    OpenRouter's extension to Chat Completions, which it translates to the routed model's own form: OpenAI's
    `configuration_update` input item or Anthropic's per-message `output_config`.
    See https://openrouter.ai/docs/guides/best-practices/reasoning-tokens#changing-effort-mid-conversation.
    """

    configuration_update: _ConfigurationUpdate


class _OpenRouterMaxPrice(TypedDict, total=False):
    """The object specifying the maximum price you want to pay for this request. USD price per million tokens, for prompt and completion."""

    prompt: int
    completion: int
    image: int
    audio: int
    request: int


KnownOpenRouterProviders = Literal[
    'z-ai',
    'cerebras',
    'venice',
    'moonshotai',
    'morph',
    'stealth',
    'wandb',
    'klusterai',
    'openai',
    'sambanova',
    'amazon-bedrock',
    'mistral',
    'nextbit',
    'atoma',
    'ai21',
    'minimax',
    'baseten',
    'anthropic',
    'featherless',
    'groq',
    'lambda',
    'azure',
    'ncompass',
    'deepseek',
    'hyperbolic',
    'crusoe',
    'cohere',
    'mancer',
    'avian',
    'perplexity',
    'novita',
    'siliconflow',
    'switchpoint',
    'xai',
    'inflection',
    'fireworks',
    'deepinfra',
    'inference-net',
    'inception',
    'atlas-cloud',
    'nvidia',
    'alibaba',
    'friendli',
    'infermatic',
    'targon',
    'ubicloud',
    'aion-labs',
    'liquid',
    'nineteen',
    'cloudflare',
    'nebius',
    'chutes',
    'enfer',
    'crofai',
    'open-inference',
    'phala',
    'gmicloud',
    'meta',
    'relace',
    'parasail',
    'together',
    'google-ai-studio',
    'google-vertex',
]
"""Known providers in the OpenRouter marketplace"""

OpenRouterProviderName = str | KnownOpenRouterProviders
"""Possible OpenRouter provider names.

Since OpenRouter is constantly updating their list of providers, we explicitly list some known providers but
allow any name in the type hints.
See [the OpenRouter API](https://openrouter.ai/docs/api/api-reference/providers/list-all-providers) for a full list.
"""

OpenRouterTransforms = Literal['middle-out']
"""Available messages transforms for OpenRouter models with limited token windows.

Currently only supports 'middle-out', but is expected to grow in the future.
"""

OpenRouterCacheTTL = bool | Literal['5m', '1h']
"""Cache breakpoint time-to-live for OpenRouter prompt caching.

`True` selects the default TTL ('5m'); '5m' or '1h' may be given explicitly. The TTL is only
forwarded to downstream providers that support it (Anthropic); it is omitted for Gemini.
"""

_CACHE_SETTINGS_KEYS = (
    'openrouter_cache_instructions',
    'openrouter_cache_messages',
    'openrouter_cache_tool_definitions',
)


def _move_trailing_cache_control(openai_messages: list[chat.ChatCompletionMessageParam]) -> None:
    """Keep only the last conversation breakpoint, and move it off the end of the request and off tool results.

    Runs for profiles without `openrouter_supports_trailing_cache_control` (Gemini routes), where OpenRouter uses only the
    last breakpoint across message content. A breakpoint on the final content part of the request makes OpenRouter's
    Google Vertex endpoint bill the prompt twice, and one on a tool message isn't used, so the breakpoint goes on the
    last part of the closest earlier user or assistant message. A breakpoint inside the final user message, with
    content after it, stays where it is. System message breakpoints aren't touched.
    """
    carriers = _conversation_cache_control_carriers(openai_messages)
    if not carriers:
        return
    message_index, part_index, last_carrier = carriers[-1]
    cache_control = last_carrier['cache_control']
    for _, _, part in carriers:
        del part['cache_control']

    message = openai_messages[message_index]
    is_request_end = (
        message_index == len(openai_messages) - 1 and part_index == len(cast(list[Any], message.get('content'))) - 1
    )
    if message['role'] != 'tool' and not is_request_end:
        last_carrier['cache_control'] = cache_control
        return
    for earlier in reversed(openai_messages[:message_index]):
        content = earlier.get('content')
        if earlier['role'] in ('user', 'assistant') and content:
            if isinstance(content, str):
                cast(dict[str, Any], earlier)['content'] = [
                    {'type': 'text', 'text': content, 'cache_control': cache_control}
                ]
            else:
                cast(list[dict[str, Any]], content)[-1]['cache_control'] = cache_control
            return


def _conversation_cache_control_carriers(
    openai_messages: list[chat.ChatCompletionMessageParam],
) -> list[tuple[int, int, dict[str, Any]]]:
    """Each content part outside system messages that carries a `cache_control`, with its message and part index."""
    return [
        (message_index, part_index, part)
        for message_index, message in enumerate(openai_messages)
        if message['role'] not in ('system', 'developer') and isinstance(content := message.get('content'), list)
        for part_index, part in enumerate(cast(list[dict[str, Any]], content))
        if 'cache_control' in part
    ]


def _chat_message_block_count(message: chat.ChatCompletionMessageParam) -> int:
    """How many content blocks a mapped chat message becomes downstream: its content parts plus its tool calls."""
    content = message.get('content')
    count = len(content) if isinstance(content, list) else int(bool(content))
    if message['role'] == 'assistant':
        count += len(list(message.get('tool_calls') or []))
    return count


class OpenRouterProviderConfig(TypedDict, total=False):
    """Represents the 'Provider' object from the OpenRouter API."""

    order: list[OpenRouterProviderName]
    """List of provider slugs or endpoint slugs to try in order (e.g. ["anthropic", "openai"]). [See details](https://openrouter.ai/docs/features/provider-routing#ordering-specific-providers)

    A provider slug such as `'deepinfra'` matches all of that provider's endpoints. An endpoint slug such as
    `'deepinfra/turbo'` matches only that endpoint. [See endpoint slugs](https://openrouter.ai/docs/features/provider-routing#targeting-specific-provider-endpoints)
    """

    allow_fallbacks: bool
    """Whether to allow backup providers when the primary is unavailable. [See details](https://openrouter.ai/docs/features/provider-routing#disabling-fallbacks)"""

    require_parameters: bool
    """Only use providers that support all parameters in your request."""

    data_collection: Literal['allow', 'deny']
    """Control whether to use providers that may store data. [See details](https://openrouter.ai/docs/features/provider-routing#requiring-providers-to-comply-with-data-policies)"""

    zdr: bool
    """Restrict routing to only ZDR (Zero Data Retention) endpoints. [See details](https://openrouter.ai/docs/features/provider-routing#zero-data-retention-enforcement)"""

    only: list[OpenRouterProviderName]
    """List of provider slugs or endpoint slugs to allow for this request. [See details](https://openrouter.ai/docs/features/provider-routing#allowing-only-specific-providers)

    A provider slug such as `'deepinfra'` allows any of that provider's endpoints. To pin one endpoint, pass its
    endpoint slug, such as `'deepinfra/turbo'`. [See endpoint slugs](https://openrouter.ai/docs/features/provider-routing#targeting-specific-provider-endpoints)
    """

    ignore: list[str]
    """List of provider slugs or endpoint slugs to skip for this request. [See details](https://openrouter.ai/docs/features/provider-routing#ignoring-providers)

    A provider slug such as `'deepinfra'` skips all of that provider's endpoints. An endpoint slug such as
    `'deepinfra/turbo'` skips only that endpoint. [See endpoint slugs](https://openrouter.ai/docs/features/provider-routing#targeting-specific-provider-endpoints)
    """

    quantizations: list[
        Literal['int4', 'int8', 'fp4', 'mxfp4', 'nvfp4', 'fp6', 'fp8', 'mxfp8', 'fp16', 'bf16', 'fp32', 'unknown']
    ]
    """List of quantization levels to filter by (e.g. ["int4", "int8"]). [See details](https://openrouter.ai/docs/features/provider-routing#quantization)"""

    sort: Literal['price', 'throughput', 'latency', 'exacto']
    """Sort providers by price, throughput, latency, or exacto. [See details](https://openrouter.ai/docs/features/provider-routing#provider-sorting) and [Exacto](https://openrouter.ai/docs/guides/routing/model-variants/exacto)."""

    max_price: _OpenRouterMaxPrice
    """The maximum pricing you want to pay for this request. [See details](https://openrouter.ai/docs/features/provider-routing#max-price)"""


class OpenRouterReasoning(TypedDict, total=False):
    """Configuration for reasoning tokens in OpenRouter requests.

    Reasoning tokens allow models to show their step-by-step thinking process.
    You can configure this using either OpenAI-style effort levels or Anthropic-style
    token limits, but not both simultaneously.
    """

    effort: Literal['max', 'xhigh', 'high', 'medium', 'low', 'minimal', 'none']
    """OpenAI-style reasoning effort level. Cannot be used with max_tokens."""

    max_tokens: int
    """Anthropic-style specific token limit for reasoning. Cannot be used with effort."""

    exclude: bool
    """Whether to exclude reasoning tokens from the response. Default is False. All models support this."""

    enabled: bool
    """Whether to enable reasoning with default parameters. Default is inferred from effort or max_tokens."""


class OpenRouterUsageConfig(TypedDict, total=False):
    """Configuration for OpenRouter usage."""

    include: bool


class OpenRouterModelSettings(ModelSettings, total=False):
    """Settings used for an OpenRouter model request."""

    # ALL FIELDS MUST BE `openrouter_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    openrouter_models: list[str]
    """A list of fallback models.

    These models will be tried, in order, if the main model returns an error. [See details](https://openrouter.ai/docs/features/model-routing#the-models-parameter)
    """

    openrouter_provider: OpenRouterProviderConfig
    """OpenRouter routes requests to the best available providers for your model. By default, requests are load balanced across the top providers to maximize uptime.

    You can customize how your requests are routed using the provider object. [See more](https://openrouter.ai/docs/features/provider-routing)"""

    openrouter_preset: str
    """Presets allow you to separate your LLM configuration from your code.

    Create and manage presets through the OpenRouter web application to control provider routing, model selection, system prompts, and other parameters, then reference them in OpenRouter API requests. [See more](https://openrouter.ai/docs/features/presets)"""

    openrouter_transforms: list[OpenRouterTransforms]
    """To help with prompts that exceed the maximum context size of a model.

    Transforms work by removing or truncating messages from the middle of the prompt, until the prompt fits within the model's context window. [See more](https://openrouter.ai/docs/features/message-transforms)
    """

    openrouter_reasoning: OpenRouterReasoning
    """To control the reasoning tokens in the request.

    The reasoning config object consolidates settings for controlling reasoning strength across different models. [See more](https://openrouter.ai/docs/use-cases/reasoning-tokens)
    """

    openrouter_usage: OpenRouterUsageConfig
    """To control the usage of the model.

    The usage config object consolidates settings for enabling detailed usage information. [See more](https://openrouter.ai/docs/use-cases/usage-accounting)
    """

    openrouter_cache_instructions: OpenRouterCacheTTL
    """Whether to add `cache_control` to stable system instructions.

    When enabled, supported downstream providers (Anthropic, Gemini, OpenAI GPT-5.6 and GPT-6) can cache stable
    system instructions and reduce costs. If dynamic instructions are present, the cache
    point is placed before them, matching Anthropic's static-prefix caching behavior.
    For Gemini models, this setting is ignored when dynamic instructions are present because
    OpenRouter normalizes system/developer messages into a single immutable `systemInstruction`.
    For OpenAI GPT-5.6 and GPT-6 it is ignored in the same case, since only Anthropic routes split the
    static prefix from the dynamic tail.
    Ignored for other downstream providers.
    If `True`, uses TTL='5m'. You can also specify '5m' or '1h' directly.
    TTL is only included for Anthropic models; Gemini and OpenAI do not support explicit TTL.

    See https://openrouter.ai/docs/guides/best-practices/prompt-caching for more information.
    """

    openrouter_cache_messages: OpenRouterCacheTTL
    """Convenience setting to enable caching for the last message in the conversation.

    On Anthropic and OpenAI GPT-5.6 and GPT-6 routes, this adds `cache_control` to the last content block
    in the final message (regardless of role), which is useful for Anthropic's prefix-based
    caching in multi-turn conversations. In tool-use flows, this may target a tool result
    message rather than a user message, which is correct for prefix caching.
    Ignored for downstream providers that do not support explicit cache control.
    If `True`, uses TTL='5m'. You can also specify '5m' or '1h' directly.
    TTL is only included for Anthropic models; Gemini and OpenAI do not support explicit TTL.

    On Gemini routes, OpenRouter uses only the last breakpoint across normal message
    content, and it goes on the closest user or assistant message
    before the final one: a breakpoint at the very end of the request makes OpenRouter's
    Google Vertex endpoint bill the prompt twice, and one on a tool result isn't used.

    See https://openrouter.ai/docs/guides/best-practices/prompt-caching for more information.
    """

    openrouter_cache_tool_definitions: OpenRouterCacheTTL
    """Whether to add `cache_control` to the last tool definition.

    When enabled, the last tool in the `tools` array will have `cache_control` set,
    allowing supported downstream providers to cache tool definitions and reduce costs.
    Ignored for downstream providers that do not support explicit tool definition caching.
    If `True`, uses TTL='5m'. You can also specify '5m' or '1h' directly.
    TTL is only included for Anthropic models.

    Currently only effective for Anthropic models via OpenRouter, as tool definition
    caching is not documented for other providers.

    See https://openrouter.ai/docs/guides/best-practices/prompt-caching for more information.
    """


class _OpenRouterError(BaseModel):
    """Utility class to validate error messages from OpenRouter."""

    code: int
    message: str
    metadata: dict[str, Any] | None = None


def _map_openrouter_error(error: _OpenRouterError, model_name: str, *, in_stream: bool = False) -> ModelHTTPError:
    """Map an error OpenRouter sent inside a 200 response or stream.

    Its `code` is the HTTP status OpenRouter uses for the same error, so it's reported as the status code although
    the response's own status was 200.
    """
    category = _model_errors.openai_compatible_category(error.code, None, None, error.message)
    if category is ModelRequestRejectedError and metadata_raw_reports_context_window(error.metadata):
        category = ModelContextWindowExceededError
    if error.code == 403 and flags_input(error.metadata):
        # A 403 for flagged input is a rejected request, not a credentials problem.
        category = ModelRequestRejectedError
    return ModelHTTPError.for_category(
        category,
        status_code=error.code,
        model_name=model_name,
        body=error.message,
        provider_error_code=str(error.code),
        in_stream=in_stream,
    )


class _OpenRouterFileAnnotation(BaseModel, frozen=True):
    """File annotation from OpenRouter.

    OpenRouter can return file annotations when processing uploaded files like PDFs.
    The schema is flexible since OpenRouter doesn't document the exact fields.
    """

    type: Literal['file']
    file: dict[str, Any] | None = None


_OpenRouterAnnotation: TypeAlias = _OpenAIAnnotation | _OpenRouterFileAnnotation


class _OpenRouterFunction(chat_completion_message_function_tool_call.Function):
    arguments: str | None  # type: ignore[reportIncompatibleVariableOverride]
    """
    The arguments to call the function with, as generated by the model in JSON
    format. Note that the model does not always generate valid JSON, and may
    hallucinate parameters not defined by your function schema. Validate the
    arguments in your code before calling your function.
    """


class _OpenRouterChatCompletionMessageFunctionToolCall(chat.ChatCompletionMessageFunctionToolCall):
    function: _OpenRouterFunction  # type: ignore[reportIncompatibleVariableOverride]
    """The function that the model called."""


_OpenRouterChatCompletionMessageToolCallUnion: TypeAlias = Annotated[
    _OpenRouterChatCompletionMessageFunctionToolCall | chat.ChatCompletionMessageCustomToolCall,
    Discriminator(discriminator='type'),
]


class _OpenRouterCompletionMessage(chat.ChatCompletionMessage):
    """Wrapped chat completion message with OpenRouter specific attributes."""

    reasoning: str | None = None
    """The reasoning text associated with the message, if any."""

    reasoning_details: list[ReasoningDetail] | None = None
    """The reasoning details associated with the message, if any."""

    tool_calls: list[_OpenRouterChatCompletionMessageToolCallUnion] | None = None  # type: ignore[reportIncompatibleVariableOverride]
    """The tool calls generated by the model, such as function calls."""

    annotations: list[_OpenRouterAnnotation] | None = None  # type: ignore[reportIncompatibleVariableOverride]
    """Annotations associated with the message, supporting both url_citation and file types."""


class _OpenRouterChoice(chat_completion.Choice):
    """Wraps OpenAI chat completion choice with OpenRouter specific attributes."""

    native_finish_reason: str | None = None
    """The provided finish reason by the downstream provider from OpenRouter."""

    finish_reason: Literal['stop', 'length', 'tool_calls', 'content_filter', 'error']  # type: ignore[reportIncompatibleVariableOverride]
    """OpenRouter specific finish reasons.

    Notably, removes 'function_call' and adds 'error' finish reasons.
    """

    message: _OpenRouterCompletionMessage  # type: ignore[reportIncompatibleVariableOverride]
    """A wrapped chat completion message with OpenRouter specific attributes."""


@dataclass
class _OpenRouterCostDetails:
    """OpenRouter specific cost details."""

    upstream_inference_cost: float | None = None
    upstream_inference_prompt_cost: float | None = None
    upstream_inference_completions_cost: float | None = None


@dataclass
class _OpenRouterServerToolUseDetails:
    """Counts of OpenRouter server-side tool calls.

    OpenRouter reports these aggregate counts in usage, including when individual server-tool
    calls are not exposed as message parts in the Chat Completions response.
    """

    tool_calls_requested: int | None = None
    tool_calls_executed: int | None = None

    web_search_requests: int | None = None


class _OpenRouterPromptTokenDetails(completion_usage.PromptTokensDetails):
    """Wraps OpenAI completion token details with OpenRouter specific attributes."""

    cache_write_tokens: int | None = None

    video_tokens: int | None = None


class _OpenRouterCompletionTokenDetails(completion_usage.CompletionTokensDetails):
    """Wraps OpenAI completion token details with OpenRouter specific attributes."""

    image_tokens: int | None = None


class _OpenRouterUsage(completion_usage.CompletionUsage):
    """Wraps OpenAI completion usage with OpenRouter specific attributes."""

    cost: float | None = None

    cost_details: _OpenRouterCostDetails | None = None

    is_byok: bool | None = None

    server_tool_use_details: _OpenRouterServerToolUseDetails | None = None

    prompt_tokens_details: _OpenRouterPromptTokenDetails | None = None  # type: ignore[reportIncompatibleVariableOverride]

    completion_tokens_details: _OpenRouterCompletionTokenDetails | None = None  # type: ignore[reportIncompatibleVariableOverride]


class _OpenRouterChatCompletion(LenientChatCompletion):
    """Wraps OpenAI chat completion with OpenRouter specific attributes."""

    provider: str
    """The downstream provider that was used by OpenRouter."""

    choices: list[_OpenRouterChoice]  # type: ignore[reportIncompatibleVariableOverride]
    """A list of chat completion choices modified with OpenRouter specific attributes."""

    error: _OpenRouterError | None = None
    """OpenRouter specific error attribute."""

    usage: _OpenRouterUsage | None = None  # type: ignore[reportIncompatibleVariableOverride]
    """OpenRouter specific usage attribute."""


class _OpenRouterErrorResponse(BaseModel, extra='allow'):
    """OpenRouter error response with null standard fields (see https://github.com/pydantic/pydantic-ai/issues/3994)."""

    error: _OpenRouterError
    model: str | None = None


class _OpenRouterNoCompletionResponse(BaseModel, extra='allow'):
    """OpenRouter body carrying no completion: null `choices` and no error envelope (see https://github.com/pydantic/pydantic-ai/issues/6900).

    `provider` is typed `str | None` on purpose: a body whose `provider` is a *dict* is a
    malformed nested-provider response, not this shape, so it fails validation here and
    stays fatal.

    `choices` cannot be dropped in favour of `extra='allow'` the way `_OpenRouterErrorResponse`'s
    was: there `error` is the discriminator, whereas here `choices` is the only field that
    identifies the shape, so without it this model would match almost any body.

    `Literal[None]` rather than a bare `None` annotation: this module uses
    `from __future__ import annotations`, so annotations are strings, and on Python 3.14
    (PEP 649) resolving the string `'None'` raises `PydanticUserError` under pydantic
    below 2.13 — the `3.14 (lowest-versions)` CI job. It resolves fine on 3.13 and on
    pydantic 2.13+, so a local check on either will not reproduce it.
    """

    choices: Literal[None]
    error: Literal[None] = None
    provider: str | None = None
    model: str | None = None


class _OpenRouterNestedCompletion(_OpenRouterChatCompletion):
    """Completion nested in the `provider` field where provider name may be null (see https://github.com/pydantic/pydantic-ai/issues/3994)."""

    provider: str = 'unknown'
    created: int = 0

    @field_validator('provider', mode='before')
    @classmethod
    def _coerce_null_provider(cls, v: Any) -> str:
        return v if isinstance(v, str) else 'unknown'


class _OpenRouterNestedProviderResponse(BaseModel, extra='allow'):
    """OpenRouter response where the real completion is nested in `provider` (see https://github.com/pydantic/pydantic-ai/issues/3994)."""

    provider: _OpenRouterNestedCompletion


def _raise_for_no_completion(response_dict: dict[str, Any], model_name: str, exc: ValidationError) -> None:
    """Raise `ModelAPIError` if the body carries no completion and no error envelope.

    Returns normally for any other shape so the caller can keep trying the shapes it knows.
    Shared by the non-streamed and streamed paths so both classify this body the same way.
    """
    try:
        no_completion = _OpenRouterNoCompletionResponse.model_validate(response_dict)
    except ValidationError:
        return

    # A body with no completion and no error envelope is a transient provider hiccup, not a
    # malformed request, so it belongs in the `ModelAPIError` family rather than surfacing as a
    # bare `ValidationError` (which reaches callers as `UnexpectedModelBehavior`).
    raise ModelAPIError(
        model_name=no_completion.model or model_name,
        message='OpenRouter returned a response with null `choices` and no error envelope',
    ) from exc


def _map_openrouter_provider_details(
    response: _OpenRouterChatCompletion | _OpenRouterChatCompletionChunk,
) -> dict[str, Any]:
    provider_details: dict[str, Any] = {}

    provider_details['downstream_provider'] = response.provider
    if native_finish_reason := response.choices[0].native_finish_reason:
        provider_details['finish_reason'] = native_finish_reason
    return provider_details


def _map_openrouter_usage_provider_details(
    response: _OpenRouterChatCompletion | _OpenRouterChatCompletionChunk,
) -> dict[str, Any]:
    provider_details: dict[str, Any] = {}
    if not (usage := response.usage):
        return provider_details

    if cost := usage.cost:
        provider_details['cost'] = cost

    if cost_details := usage.cost_details:
        provider_details['upstream_inference_cost'] = cost_details.upstream_inference_cost
        provider_details['upstream_inference_prompt_cost'] = cost_details.upstream_inference_prompt_cost
        provider_details['upstream_inference_completions_cost'] = cost_details.upstream_inference_completions_cost

    if (is_byok := usage.is_byok) is not None:
        provider_details['is_byok'] = is_byok

    server_tool_use: dict[str, int | None] = {}
    if server_tool_use_details := usage.server_tool_use_details:
        if (tool_calls_requested := server_tool_use_details.tool_calls_requested) is not None:
            server_tool_use['tool_calls_requested'] = tool_calls_requested
        if (tool_calls_executed := server_tool_use_details.tool_calls_executed) is not None:
            server_tool_use['tool_calls_executed'] = tool_calls_executed
        if (web_search_requests := server_tool_use_details.web_search_requests) is not None:
            server_tool_use['web_search_requests'] = web_search_requests
    if server_tool_use:
        provider_details['server_tool_use'] = server_tool_use

    return provider_details


def _dump_openrouter_annotations(annotations: list[_OpenRouterAnnotation]) -> list[dict[str, Any]]:
    """Dump the `url_citation` search sources and file citations OpenRouter attaches to a message."""
    return [annotation.model_dump(mode='json') for annotation in annotations]


def _map_openrouter_usage(
    response: _OpenRouterChatCompletion | _OpenRouterChatCompletionChunk,
    provider: str,
    provider_url: str,
    model: str,
) -> usage.RequestUsage:
    request_usage = _map_openai_usage(response, provider, provider_url, model)

    if not (response_usage := response.usage):
        return request_usage

    if (details := response_usage.prompt_tokens_details) and (cache_write_tokens := details.cache_write_tokens):
        request_usage.cache_write_tokens = cache_write_tokens

    # OpenRouter's reported cost takes precedence over the `genai-prices` estimate, as the Pydantic AI Gateway's does.
    cost_details = response_usage.cost_details
    if (
        cost := _reported_cost(
            response_usage.cost, response_usage.is_byok, cost_details.upstream_inference_cost if cost_details else None
        )
    ) is not None:
        request_usage.cost = cost

    return request_usage


def _reported_cost(cost: object, is_byok: bool | None, upstream_inference_cost: object) -> Decimal | None:
    """What a request cost, from the `usage` OpenRouter reports on it, or `None` if it reports no cost.

    `cost` is what OpenRouter charged. With a BYOK key the upstream provider bills the inference to that key
    instead: that's `cost_details.upstream_inference_cost`, and `cost` only holds OpenRouter's BYOK fee.
    """
    if (total := parse_cost(cost)) is None:
        return None
    if is_byok and (upstream_cost := parse_cost(upstream_inference_cost)) is not None:
        total += upstream_cost
    return total


def _openrouter_settings_to_openai_settings(
    model_settings: OpenRouterModelSettings,
    model_request_parameters: ModelRequestParameters,
    *,
    thinking_always_enabled: bool = False,
    lowest_reasoning_effort: Literal['minimal', 'low'] = 'low',
) -> OpenAIChatModelSettings:
    """Transforms a 'OpenRouterModelSettings' object into an 'OpenAIChatModelSettings' object.

    Args:
        model_settings: The 'OpenRouterModelSettings' object to transform.
        model_request_parameters: The 'ModelRequestParameters' object to use for the transformation.
        thinking_always_enabled: Whether the routed model always reasons, so `thinking=False` asks for its lowest
            effort instead of turning reasoning off.
        lowest_reasoning_effort: The lowest effort the routed model accepts, sent for `thinking=False` when it
            always reasons.

    Returns:
        An 'OpenAIChatModelSettings' object with equivalent settings.
    """
    # Copy so the `openrouter_` pops and `extra_body` updates never mutate the caller's dict:
    # `merge_model_settings` can return the model's own `settings` by identity, so popping in place
    # would drop the keys on the next request.
    model_settings = model_settings.copy()
    configured = model_settings.get('extra_body')
    extra_body: dict[str, object] = {} if configured is None else dict(cast(dict[str, object], configured))

    if models := model_settings.pop('openrouter_models', None):
        extra_body['models'] = models
    if provider := model_settings.pop('openrouter_provider', None):
        extra_body['provider'] = provider
    if preset := model_settings.pop('openrouter_preset', None):
        extra_body['preset'] = preset
    if transforms := model_settings.pop('openrouter_transforms', None):
        extra_body['transforms'] = transforms
    explicit_reasoning = 'openrouter_reasoning' in model_settings
    # Fall back to unified thinking when openrouter_reasoning is not set
    if not explicit_reasoning and model_request_parameters.thinking is not None:
        model_settings['openrouter_reasoning'] = _openrouter_reasoning_from_thinking(
            model_request_parameters.thinking,
            thinking_always_enabled=thinking_always_enabled,
            lowest_reasoning_effort=lowest_reasoning_effort,
        )

    # Fall back to unified cache; explicit openrouter_cache_* settings take precedence. OpenRouter has
    # no automatic caching mode, so the library places breakpoints at the end of the tool definitions,
    # the static instructions and the conversation (unless only the stable prefix is cached, with
    # `messages=False`); the downstream-provider profile gates still apply when these settings are consumed.
    if (cache := model_request_parameters.cache) and not any(key in model_settings for key in _CACHE_SETTINGS_KEYS):
        retention, messages = split_cache_setting(cache)
        ttl: Literal['5m', '1h'] = retention if retention in ('5m', '1h') else '5m'
        model_settings['openrouter_cache_instructions'] = ttl
        model_settings['openrouter_cache_tool_definitions'] = ttl
        if messages:
            model_settings['openrouter_cache_messages'] = ttl

    if reasoning := _wire_reasoning(model_settings, explicit_reasoning=explicit_reasoning):
        extra_body['reasoning'] = reasoning
    if usage := model_settings.pop('openrouter_usage', None):
        extra_body['usage'] = usage

    # Note: openrouter_reasoning, openrouter_cache_instructions, openrouter_cache_messages, and
    # openrouter_cache_tool_definitions are intentionally NOT popped here - they are consumed
    # by OpenRouterModel._map_messages and ._get_tool_choice via the model_settings dict, not passed
    # to the OpenAI SDK.

    model_settings['extra_body'] = extra_body

    return OpenAIChatModelSettings(**model_settings)  # type: ignore[reportCallIssue]


def _wire_reasoning(
    model_settings: OpenRouterModelSettings, *, explicit_reasoning: bool
) -> OpenRouterReasoning | dict[str, Any] | None:
    """The `reasoning` body field: `openrouter_reasoning`, plus `exclude` for `thinking_summary=False`."""
    reasoning = model_settings.get('openrouter_reasoning')
    if not explicit_reasoning and model_settings.get('thinking_summary') is False:
        # Only on the wire: in `openrouter_reasoning`, `exclude` would read as a request to reason. Anthropic routes
        # still return the thinking in `reasoning_details`.
        return {**(reasoning or {}), 'exclude': True}
    return reasoning


def _openrouter_reasoning_from_thinking(
    thinking: ThinkingLevel, *, thinking_always_enabled: bool, lowest_reasoning_effort: Literal['minimal', 'low']
) -> OpenRouterReasoning:
    """The `reasoning` that unified thinking maps to, for a request that sets no `openrouter_reasoning`."""
    openrouter_reasoning: OpenRouterReasoning
    if thinking is False and thinking_always_enabled:
        # The routed model can't stop reasoning (OpenRouter rejects `effort='none'` with "Reasoning is
        # mandatory"), so it reasons as little as it can.
        openrouter_reasoning = {'effort': lowest_reasoning_effort}
    else:
        openrouter_reasoning = {'effort': _OPENROUTER_EFFORT_MAP[thinking]}
    if thinking is not False:
        # Some reasoning-optional routes require explicit `enabled` even when `effort` is set.
        openrouter_reasoning['enabled'] = True
    return openrouter_reasoning


def _map_web_search_parameters(tool: WebSearchTool) -> dict[str, Any]:
    parameters: dict[str, Any] = {'search_context_size': tool.search_context_size}
    if (user_location := tool.user_location) is not None:
        parameters['user_location'] = {'type': 'approximate', **user_location}
    if (allowed_domains := tool.allowed_domains) is not None:
        parameters['allowed_domains'] = allowed_domains
    if (blocked_domains := tool.blocked_domains) is not None:
        parameters['excluded_domains'] = blocked_domains
    if (max_uses := tool.max_uses) is not None:
        parameters['max_uses'] = max_uses
    settings = (tool.provider_settings or {}).get('openrouter', {})
    # Like model settings, options this version doesn't know are ignored rather than sent.
    known_options = OpenRouterWebSearchToolSettings.__optional_keys__
    return {**parameters, **{option: value for option, value in settings.items() if option in known_options}}


class OpenRouterModel(OpenAIChatModel):
    """Extends OpenAIChatModel to capture extra metadata for Openrouter."""

    # OpenRouter extends Chat Completions with a `video_url` content part, so video is up to the model.
    _unsupported_file_inputs = frozenset()
    # OpenRouter extends Chat Completions with a `configuration_update` system message, too.
    _renders_effort_deltas = True

    def __init__(
        self,
        model_name: str,
        *,
        provider: Literal['openrouter'] | Provider[AsyncOpenAI] = 'openrouter',
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ):
        """Initialize an OpenRouter model.

        Args:
            model_name: The name of the model to use.
            provider: The provider to use for authentication and API access. If not provided, a new provider will be created with the default settings.
            profile: The model profile to use. Defaults to a profile picked by the provider based on the model name.
            settings: Model-specific settings that will be used as defaults for this model.
        """
        super().__init__(model_name, provider=provider or OpenRouterProvider(), profile=profile, settings=settings)

    @property
    def _resolved_profile(self) -> OpenRouterModelProfile:
        return cast(OpenRouterModelProfile, self.profile)

    @property
    @override
    def _system_entries_follow_user_turn(self) -> bool:
        # `_map_messages` checks this to move them there (`_place_system_messages_before_generation`), so the
        # lookalike note's "preceding" wording and the placement share one condition.
        return self._resolved_profile.get('supports_inline_system_prompts', False) and self._resolved_profile.get(
            'openrouter_system_messages_precede_generation', False
        )

    @override
    def resolve_cache_retention(self, model_settings: ModelSettings | None) -> timedelta | None:
        """Resolve the longest explicit retention accepted by OpenRouter's downstream model."""
        if not self._resolved_profile.get('openrouter_supports_cache_ttl', False):
            return None
        return super().resolve_cache_retention(model_settings)

    @override
    def _caching_not_enabled(self, model_settings: ModelSettings | None) -> bool:
        # OpenRouter's Gemini routes cache implicitly, like OpenAI, so unconfigured isn't uncached there.
        # https://openrouter.ai/docs/guides/best-practices/prompt-caching#google-gemini
        if self.model_name.removeprefix('~').startswith('google/'):
            return False
        return super()._caching_not_enabled(model_settings)

    @override
    def _has_provider_cache_settings(self, merged_settings: ModelSettings) -> bool:
        return any(key in merged_settings for key in _CACHE_SETTINGS_KEYS)

    @override
    def _effective_cache_settings(self, merged_settings: ModelSettings) -> tuple[CacheSetting | None, ...]:
        # Mirrors the unified-cache translation precedence: when any explicit `openrouter_cache_*` setting is
        # present, the unified value contributes nothing, since it also adds nothing to the request. Each
        # setting only takes effect where the downstream provider supports it.
        if self._has_provider_cache_settings(merged_settings):
            settings = cast(OpenRouterModelSettings, merged_settings)
            supports_cache_control = self._resolved_profile.get('openrouter_supports_cache_control', False)
            return (
                settings.get('openrouter_cache_instructions') if supports_cache_control else None,
                settings.get('openrouter_cache_messages') if supports_cache_control else None,
                settings.get('openrouter_cache_tool_definitions')
                if self._resolved_profile.get('openrouter_supports_tool_cache', False)
                else None,
            )
        return super()._effective_cache_settings(merged_settings)

    def _build_cache_control(self, ttl: OpenRouterCacheTTL = '5m') -> dict[str, str]:
        """Build a `cache_control` dict for the downstream provider.

        Args:
            ttl: The cache time-to-live. `True` is treated as `'5m'`.
                Only included for providers that support it (Anthropic).
        """
        resolved_ttl: Literal['5m', '1h'] = '5m' if isinstance(ttl, bool) else ttl
        cache_control: dict[str, str] = {'type': 'ephemeral'}
        if self._resolved_profile.get('openrouter_supports_cache_ttl', False):
            cache_control['ttl'] = resolved_ttl
        return cache_control

    def _limit_cache_points(
        self,
        openai_messages: list[chat.ChatCompletionMessageParam],
        *,
        has_tool_cache_point: bool = False,
    ) -> None:
        """Limit the number of cache breakpoints to the downstream provider's maximum.

        Tool cache points and the first system/developer cache point always take priority; excess
        breakpoints on the remaining messages are removed oldest-first, after the instruction cache
        point behind the `on_change='append'` blocks (see `split_instruction_cache_points`).
        Downstreams without a declared maximum (`openrouter_max_cache_points`) are not limited.

        Args:
            openai_messages: The mapped OpenAI messages to limit.
            has_tool_cache_point: Whether a tool definition cache point was added by `_get_tool_choice`.
        """
        max_points = self._resolved_profile.get('openrouter_max_cache_points')
        if max_points is None:
            return

        # The leading system messages carry the instruction points. A later one is a mid-conversation system message,
        # whose breakpoint is a message point like any other.
        system_prefix_count = _system_prefix_count(openai_messages)
        reserved, optional_points = split_instruction_cache_points(
            [
                cast('dict[str, Any]', part)
                for msg in openai_messages[:system_prefix_count]
                if isinstance(content := msg.get('content'), list)
                for part in content
                if 'cache_control' in cast('dict[str, Any]', part)
            ]
        )
        reserved += int(has_tool_cache_point)

        message_parts = (
            cast('dict[str, Any]', part)
            for msg in reversed(openai_messages[system_prefix_count:])
            if isinstance(content := msg.get('content'), list)
            for part in reversed(content)
        )
        for part_dict in excess_cache_points(
            chain(message_parts, optional_points),
            max_points=max_points,
            reserved=reserved,
            is_cache_point=lambda part: 'cache_control' in part,
            description='downstream provider',
        ):
            del part_dict['cache_control']

    @override
    def _finalize_cache_breakpoints(
        self, tools: list[chat.ChatCompletionToolParam], openai_messages: list[chat.ChatCompletionMessageParam]
    ) -> None:
        """Raise each breakpoint's TTL to the longest TTL of a breakpoint after it.

        Anthropic rejects a request where a one-hour breakpoint comes after a five-minute one, processing `tools`, then
        `system`, then `messages` (https://platform.claude.com/docs/en/build-with-claude/prompt-caching), and OpenRouter
        passes that error through. Walking the tools and then the messages matches that order: the only `system`
        messages are the leading ones that become Anthropic's `system`, and the mid-conversation ones that stay in
        `messages` as native entries where they are.
        """
        if not self._resolved_profile.get('openrouter_supports_cache_ttl', False):
            return
        blocks: list[object] = [*tools]
        for message in openai_messages:
            content = message.get('content')
            blocks.extend(content if isinstance(content, list) else [])
        carriers = [block for block in blocks if is_str_dict(block) and block.get('cache_control')]
        ttls: list[Literal['5m', '1h']] = [carrier['cache_control'].get('ttl', '5m') for carrier in carriers]
        for carrier, ttl, raised_ttl in zip(carriers, ttls, raise_earlier_cache_ttls(ttls), strict=True):
            if raised_ttl != ttl:
                carrier['cache_control'] = self._build_cache_control(raised_ttl)

    def _add_cache_control(self, params: list[ChatCompletionContentPartParam], ttl: OpenRouterCacheTTL = '5m') -> None:
        """Add `cache_control` to the last content part.

        Mirrors the Anthropic model's `_add_cache_control_to_last_param` behavior for
        OpenRouter's Anthropic, Gemini and OpenAI GPT-5.6 and GPT-6 routes. A `CachePoint` that opens a user message has
        nothing in that message to attach to, so it goes on an empty placeholder part that
        `_move_leading_cache_controls` moves onto the previous user message once the whole
        request is mapped.

        See https://openrouter.ai/docs/guides/best-practices/prompt-caching for more information.

        Args:
            params: List of content parts to modify.
            ttl: The cache time-to-live (`True` -> `'5m'`, or `'5m'`/`'1h'`).
                Ignored for providers that don't support it.
        """
        if not self._resolved_profile.get('openrouter_supports_cache_control', False):
            return

        if not params:
            params.append(cast(ChatCompletionContentPartParam, _LeadingCachePointPlaceholder(type='text', text='')))

        last_param = cast(dict[str, Any], params[-1])
        last_param['cache_control'] = self._build_cache_control(ttl)

    @staticmethod
    def _move_leading_cache_controls(openai_messages: list[chat.ChatCompletionMessageParam]) -> None:
        """Move the `cache_control` a leading `CachePoint` left on a placeholder onto the previous user message.

        "Cache everything up to here" is the end of the previous message, where Anthropic, Bedrock and
        OpenAI put a leading `CachePoint`. Only user messages carry it here, since a tool result's
        `cache_control` isn't documented for OpenRouter, so the closest earlier user message gets it,
        keeping a longer TTL already there. With only tool results and assistant turns before it, the
        breakpoint is dropped. The placeholder is removed.

        Raises `UserError` when nothing but system messages comes before it, and when the
        `CachePoint` is its message's only content: dropping that message would leave the assistant turn
        last, which Anthropic reads as a prefill.

        `move_leading_cache_breakpoints` in `openai/_caching.py` handles the same shape for OpenAI's
        `prompt_cache_breakpoint`. It isn't shared because the rules differ in every step: here only user
        messages carry the marker, a longer TTL already on the target wins, a missing target drops the
        marker instead of raising, a `CachePoint`-only message raises instead of being deleted, and the
        placeholder is recognized by type rather than shape. Check the other one when changing either.
        """
        for index, message in enumerate(openai_messages):
            content = message.get('content')
            if not isinstance(content, list) or not content:
                continue
            rest = list(content)
            placeholder = rest.pop(0)
            if not isinstance(placeholder, _LeadingCachePointPlaceholder):
                continue
            earlier = [
                cast(dict[str, Any], previous)
                for previous in openai_messages[:index]
                if previous['role'] not in ('system', 'developer')
            ]
            if not earlier or not rest:
                raise UserError(
                    'CachePoint cannot be the first content in a user message - there must be previous content to attach the CachePoint to. '
                    'To cache system instructions or tool definitions, use the `openrouter_cache_instructions` or `openrouter_cache_tool_definitions` settings instead.'
                )
            OpenRouterModel._move_cache_control_to_previous_user_message(earlier, placeholder['cache_control'])
            cast(dict[str, Any], message)['content'] = rest

    @staticmethod
    def _move_cache_control_to_previous_user_message(
        earlier: list[dict[str, Any]], cache_control: dict[str, str]
    ) -> None:
        """Put `cache_control` on the last user message in `earlier`, unless that message has a `1h` one."""
        target = next((m for m in reversed(earlier) if m['role'] == 'user' and m.get('content')), None)
        if target is not None:
            if isinstance(target_content := target['content'], str):
                target['content'] = [{'type': 'text', 'text': target_content, 'cache_control': cache_control}]
            elif target_content[-1].get('cache_control', {}).get('ttl') != '1h':
                target_content[-1]['cache_control'] = cache_control

    def _add_cache_control_to_message(
        self, message: chat.ChatCompletionMessageParam, ttl: OpenRouterCacheTTL = '5m'
    ) -> None:
        """Add `cache_control` to the last content block in a mapped chat message."""
        content = message.get('content')
        if isinstance(content, str):
            message['content'] = [  # type: ignore[typeddict-unknown-key]
                {'type': 'text', 'text': content, 'cache_control': self._build_cache_control(ttl)}
            ]
        elif isinstance(content, list) and content:
            last_part = cast(dict[str, Any], content[-1])
            last_part.setdefault('cache_control', self._build_cache_control(ttl))

    def _add_cache_control_to_instructions(
        self,
        openai_messages: list[chat.ChatCompletionMessageParam],
        messages: Sequence[ModelMessage],
        model_request_parameters: ModelRequestParameters,
        ttl: OpenRouterCacheTTL,
    ) -> None:
        instruction_parts = self._get_instruction_parts(messages, model_request_parameters)
        if not instruction_parts:
            # The leading system messages only: a later one is a mid-conversation system message, not the system prompt.
            if system_prefix_count := _system_prefix_count(openai_messages):
                self._add_cache_control_to_message(openai_messages[system_prefix_count - 1], ttl)
            return

        instruction_role = self._resolved_profile.get('openai_system_prompt_role', None) or 'system'
        if instruction_role not in ('system', 'developer'):
            return

        caches_instruction_prefix = self._resolved_profile.get('openrouter_supports_dynamic_instruction_cache', False)
        if not caches_instruction_prefix and any(part.dynamic for part in instruction_parts):
            # OpenRouter normalizes Google system/developer messages into Gemini's single
            # `systemInstruction`, which Gemini caches as an immutable block (explicit
            # cache_control path). Unlike Anthropic prefix caching, we can't cache only the
            # static instruction prefix and leave a dynamic tail uncached in that shape, so
            # skip instruction caching when dynamic instructions are present. That includes
            # `on_change='append'` blocks: one holding per-user state would make every
            # conversation write its own cache entry.
            # https://openrouter.ai/docs/guides/best-practices/prompt-caching
            # https://ai.google.dev/api/caching  ('systemInstruction': Input only. Immutable)
            return

        instruction_prefix_count = next(
            (index for index, msg in enumerate(openai_messages) if msg.get('role') != instruction_role),
            len(openai_messages),
        )
        # Instruction parts are mapped as the tail of the system/developer prefix.
        first_instruction_index = instruction_prefix_count - len(instruction_parts)

        if not caches_instruction_prefix:
            # Only static instructions: the whole system instruction gets one cache point at its end.
            self._add_cache_control_to_message(openai_messages[instruction_prefix_count - 1], ttl)
            return

        # After the literal instructions (or the system prompt when there are none), and after the append blocks;
        # see `instruction_cache_boundaries`. `_limit_cache_points` drops the second first.
        static_parts, stable_parts = instruction_cache_boundaries(instruction_parts)
        static_end = first_instruction_index + static_parts
        if static_end:
            self._add_cache_control_to_message(openai_messages[static_end - 1], ttl)
        stable_end = first_instruction_index + stable_parts
        if stable_end > static_end:
            self._add_cache_control_to_message(openai_messages[stable_end - 1], ttl)

    @classmethod
    @override
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        """Return the set of builtin tool types this model can handle.

        OpenRouter supports web search through its server-tool API.
        """
        return frozenset({WebSearchTool, AdvisorTool})

    @override
    def unsupported_native_tool_settings(self, native_tool: AbstractNativeTool) -> frozenset[str]:
        """Return `native_tool`'s restricting settings that OpenRouter's web search server tool doesn't take.

        That is `external_web_access=False`. The domain filters and `max_uses` are forwarded, though whether they
        take effect depends on the search engine OpenRouter selects.
        """
        if isinstance(native_tool, WebSearchTool):
            return native_tool.restricting_settings - {'allowed_domains', 'blocked_domains', 'max_uses'}
        return frozenset()

    @override
    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        messages, model_settings = self._effort_delta_request(messages, model_settings, model_request_parameters)
        return await super().request(messages, model_settings, model_request_parameters)

    @override
    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        messages, model_settings = self._effort_delta_request(messages, model_settings, model_request_parameters)
        async with super().request_stream(
            messages, model_settings, model_request_parameters, run_context
        ) as streamed_response:
            yield streamed_response

    def _effort_delta_request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[list[ModelMessage], ModelSettings | None]:
        """Decide whether this request sends effort changes as `configuration_update` messages.

        It does when the history holds a mid-conversation change (a `ModelSettingsDeltaPart` that
        `prepare_messages` kept for this model) and no explicit `openrouter_reasoning` or `openai_reasoning_effort`
        rules it out: those are sent as is. The request then keeps the window's opening effort as its
        `reasoning.effort`, so its prefix matches the earlier requests'. Otherwise the parts are removed and the
        current effort goes out as `reasoning.effort`, as it would without them.

        Runs before `prepare_request` turns the unified `thinking` setting into `reasoning`, so it pins the opening
        effort as the request's `thinking`.
        """
        baseline, has_changes = _effort_window_baseline(messages)
        merged: Mapping[str, object] = merge_model_settings(self.settings, model_settings) or {}
        if (
            has_changes
            # `prepare_messages` already dropped the parts on a model without the channel, but a direct `request`
            # call with stored history doesn't run it.
            and self.profile.get('supports_mid_conversation_effort', False)
            and not self._overrides_unified_effort(merged)
            and merged.get('openai_reasoning_effort') is None
        ):
            if baseline is not None and isinstance(merged.get('thinking', model_request_parameters.thinking), str):
                model_settings = ModelSettings(**(model_settings or {}))
                model_settings['thinking'] = baseline
            return messages, model_settings
        return _without_model_settings_deltas(messages), model_settings

    @override
    def prepare_request(
        self,
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[ModelSettings | None, ModelRequestParameters]:
        merged_settings, customized_parameters = super().prepare_request(model_settings, model_request_parameters)
        new_settings = _openrouter_settings_to_openai_settings(
            cast(OpenRouterModelSettings, merged_settings or {}),
            customized_parameters,
            thinking_always_enabled=self.profile.get('thinking_always_enabled', False),
            lowest_reasoning_effort=self._resolved_profile.get('openrouter_lowest_reasoning_effort', 'low'),
        )
        return new_settings, customized_parameters

    @override
    def _translate_thinking(
        self,
        model_settings: OpenAIChatModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> ReasoningEffort | Any:
        """OpenRouter handles reasoning via extra_body['reasoning'], not the reasoning_effort parameter.

        Only pass through explicit openai_reasoning_effort if set; unified thinking
        is handled in _openrouter_settings_to_openai_settings via extra_body['reasoning'].
        """
        if effort := model_settings.get('openai_reasoning_effort'):
            return effort
        return omit

    @override
    def _request_thinks(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> bool:
        openrouter_model_settings = cast(OpenRouterModelSettings, model_settings or {})
        # OpenRouter-specific reasoning takes precedence over the settings `OpenAIChatModel` reads.
        if 'openrouter_reasoning' in openrouter_model_settings:
            openrouter_reasoning = openrouter_model_settings['openrouter_reasoning']
            return (
                bool(openrouter_reasoning)
                and openrouter_reasoning.get('enabled', True)
                and openrouter_reasoning.get('effort') != 'none'
            )
        return super()._request_thinks(model_settings, model_request_parameters)

    @override
    def _settings_overriding_thinking(self, model_settings: Mapping[str, object]) -> tuple[str, ...]:
        # `openrouter_reasoning` replaces the unified mapping. `openai_reasoning_effort` is sent beside it instead.
        return ('openrouter_reasoning',) if 'openrouter_reasoning' in model_settings else ()

    @override
    def _settings_overriding_thinking_summary(self, model_settings: Mapping[str, object]) -> tuple[str, ...]:
        # Only `thinking_summary=False` is translated here, as `exclude`, which `openrouter_reasoning` leaves out.
        if 'openrouter_reasoning' in model_settings and model_settings.get('thinking_summary') is False:
            return ('openrouter_reasoning',)
        return ()

    @override
    def _supports_tool_forcing(
        self, model_settings: OpenAIChatModelSettings, model_request_parameters: ModelRequestParameters
    ) -> bool:
        thinking = self._request_thinks(model_settings, model_request_parameters)
        profile = self._resolved_profile
        disables_thinking = profile.get('forced_tool_choice_disables_thinking', False)
        # A route that can't force while thinking returns a 400 whenever the request reasons. On Anthropic routes,
        # where a forced choice answers without thinking, OpenRouter instead drops `reasoning` and answers without any,
        # so a resolved forced choice falls back to `'auto'` rather than losing it, and an explicit forcing
        # `tool_choice` only conflicts with thinking the user asked for: thinking the model does by default, or at its
        # lowest effort on `thinking=False`, gives way to it, as on the direct API.
        forcing_thinking = thinking
        thinking_remedy = "Disable thinking with `thinking=False` or `openrouter_reasoning={'enabled': False}`"
        if disables_thinking:
            forcing_thinking = (
                thinking
                and model_request_parameters.thinking is not False
                and (
                    'openrouter_reasoning' in model_settings
                    or model_settings.get('openai_reasoning_effort') is not None
                    or model_request_parameters.thinking is not None
                )
            )
            thinking_remedy = f'OpenRouter would silently drop reasoning. {thinking_remedy}'
        return support_tool_forcing(
            self.model_name,
            model_settings,
            tool_forcing_unavailable_reason(profile, thinking=forcing_thinking, thinking_remedy=thinking_remedy),
            disables_thinking=thinking and disables_thinking,
        )

    @override
    def _get_tool_choice(
        self,
        model_settings: OpenAIChatModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[list[chat.ChatCompletionToolParam], ChatCompletionToolChoiceOptionParam | None]:
        tools, tool_choice = super()._get_tool_choice(model_settings, model_request_parameters)

        if (
            tools
            and (cache_tool_defs := model_settings.get('openrouter_cache_tool_definitions'))
            and self._resolved_profile.get('openrouter_supports_tool_cache', False)
        ):
            last_tool = cast(dict[str, Any], tools[-1])
            last_tool['cache_control'] = self._build_cache_control(cache_tool_defs)

        # Append server tools after the cache block so the tool-definitions cache breakpoint stays on the last function tool.
        advisor = next((t for t in model_request_parameters.native_tools if isinstance(t, AdvisorTool)), None)
        if advisor is not None:
            advisor_settings = (advisor.provider_settings or {}).get('openrouter', {})
            parameters: dict[str, Any] = {
                'model': advisor.model,
                'forward_transcript': advisor_settings.get('forward_transcript', False),
                **({'max_completion_tokens': advisor.max_tokens} if advisor.max_tokens is not None else {}),
            }
            tools.append(cast(chat.ChatCompletionToolParam, {'type': 'openrouter:advisor', 'parameters': parameters}))

        web_search = next((t for t in model_request_parameters.native_tools if isinstance(t, WebSearchTool)), None)
        if web_search is not None:
            tools.append(
                cast(
                    chat.ChatCompletionToolParam,
                    {'type': 'openrouter:web_search', 'parameters': _map_web_search_parameters(web_search)},
                )
            )

        return tools, tool_choice

    @override
    async def _map_messages(
        self,
        messages: Sequence[ModelMessage],
        model_request_parameters: ModelRequestParameters,
        *,
        model_settings: ModelSettings | None = None,
    ) -> list[chat.ChatCompletionMessageParam]:
        mapped = await super()._map_messages(messages, model_request_parameters, model_settings=model_settings)
        if self._system_entries_follow_user_turn:
            _place_system_messages_before_generation(mapped)
        # A `configuration_update` message has no content to carry a breakpoint, and an empty text block with one is
        # rejected, so breakpoints are placed as if it weren't there and it goes back in its place afterwards.
        updates = [(index, message) for index, message in enumerate(mapped) if 'configuration_update' in message]
        openai_messages = [message for message in mapped if 'configuration_update' not in message]
        self._move_leading_cache_controls(openai_messages)

        if (
            openai_messages
            and model_settings
            and (cache_messages := model_settings.get('openrouter_cache_messages'))
            and self._resolved_profile.get('openrouter_supports_cache_control', False)
        ):
            self._add_message_cache_controls(openai_messages, messages, cache_messages)

        if (
            model_settings
            and (cache_instructions := model_settings.get('openrouter_cache_instructions'))
            and self._resolved_profile.get('openrouter_supports_cache_control', False)
        ):
            self._add_cache_control_to_instructions(
                openai_messages, messages, model_request_parameters, cache_instructions
            )

        if not self._resolved_profile.get('openrouter_supports_trailing_cache_control', True):
            _move_trailing_cache_control(openai_messages)

        has_tool_cache_point = bool(
            model_settings
            and model_settings.get('openrouter_cache_tool_definitions')
            and model_request_parameters.declared_tool_defs
            and self._resolved_profile.get('openrouter_supports_tool_cache', False)
        )
        self._limit_cache_points(openai_messages, has_tool_cache_point=has_tool_cache_point)

        for index, update in updates:
            openai_messages.insert(index, update)
        return openai_messages

    def _add_message_cache_controls(
        self,
        openai_messages: list[chat.ChatCompletionMessageParam],
        messages: Sequence[ModelMessage],
        cache_messages: OpenRouterCacheTTL,
    ) -> None:
        """Put the `openrouter_cache_messages` breakpoints on the conversation."""
        # OpenRouter may route to Amazon Bedrock, whose lookback for the previous request's cache entry
        # spans only about 20 content blocks, so after a wide turn the end of the previous request gets a
        # breakpoint too. On other downstreams it's redundant but harmless.
        previous_tail = previous_tail_needing_breakpoint(
            [message['role'] for message in openai_messages],
            [_chat_message_block_count(message) for message in openai_messages],
        )
        if previous_tail is not None:
            self._add_cache_control_to_message(openai_messages[previous_tail], cache_messages)
        # A request-scoped prompt ends the request as its own user message (see `_request_scoped_tail_texts`),
        # and the next request won't send it, so the breakpoint goes on the message before it. So does a downgraded
        # capability part's frame, with any `system` message that a route takes after the user turn behind it.
        end, _ = _request_scoped_suffix_start(
            openai_messages,
            _request_scoped_tail_texts(messages),
            _request_scoped_message_text,
            is_after_tail=lambda message: message['role'] == 'system',
        )
        if end:
            self._add_cache_control_to_message(openai_messages[end - 1], cache_messages)

    @override
    def _map_model_settings_delta(self, part: ModelSettingsDeltaPart) -> chat.ChatCompletionMessageParam | None:
        # Only the mid-conversation changes render: a window's opening effort went out as the request-level
        # `reasoning.effort`. `_effort_delta_request` has already removed every part when this request sends the
        # current effort at request level instead.
        if part.top_level or (effort := part.settings.get('thinking')) is None:
            return None
        return _ChatCompletionConfigurationUpdateMessageParam(
            role='system', content='', configuration_update={'reasoning': {'effort': _OPENROUTER_EFFORT_MAP[effort]}}
        )

    @override
    def _get_web_search_options(self, model_request_parameters: ModelRequestParameters) -> WebSearchOptions | None:
        """OpenRouter maps web search to its server tool, not the OpenAI `web_search_options` parameter."""
        return None

    @override
    def validate_completion(self, response: chat.ChatCompletion) -> _OpenRouterChatCompletion:
        response_dict = response.model_dump(warnings=False)

        try:
            validated = _OpenRouterChatCompletion.model_validate(response_dict)
        except ValidationError as exc:
            # OpenRouter intermittently returns responses with null standard fields (https://github.com/pydantic/pydantic-ai/issues/3994).
            # Try known quirky response shapes before giving up.
            try:
                error_response = _OpenRouterErrorResponse.model_validate(response_dict)
            except ValidationError:
                pass
            else:
                raise _map_openrouter_error(error_response.error, error_response.model or self.model_name)

            # `ModelAPIError` is `FallbackModel`'s default `fallback_on`, so raising it here lets the
            # transient reach fallback on this non-streamed path.
            _raise_for_no_completion(response_dict, self.model_name, exc)

            try:
                nested = _OpenRouterNestedProviderResponse.model_validate(response_dict)
            except ValidationError:
                raise exc

            validated = nested.provider
            if not validated.created:
                validated.created = response_dict.get('created') or 0

        if error := validated.error:
            raise _map_openrouter_error(error, validated.model)

        return validated

    @override
    def _process_thinking(self, message: chat.ChatCompletionMessage) -> list[ThinkingPart] | None:
        assert isinstance(message, _OpenRouterCompletionMessage)

        if reasoning_details := message.reasoning_details:
            return [from_reasoning_detail(detail, self.system) for detail in reasoning_details]
        else:
            return super()._process_thinking(message)

    @override
    def _process_provider_details(self, response: chat.ChatCompletion) -> dict[str, Any] | None:
        assert isinstance(response, _OpenRouterChatCompletion)

        provider_details = super()._process_provider_details(response) or {}
        provider_details.update(_map_openrouter_provider_details(response))
        provider_details.update(_map_openrouter_usage_provider_details(response))
        if annotations := response.choices[0].message.annotations:
            provider_details['annotations'] = _dump_openrouter_annotations(annotations)
        return provider_details or None

    @override
    def _map_usage(self, response: chat.ChatCompletion) -> usage.RequestUsage:
        assert isinstance(response, _OpenRouterChatCompletion)
        return _map_openrouter_usage(response, self._provider.name, self._provider.base_url, self.model_name)

    @override
    def _renders_thinking_as_text(self, message: ModelResponse, part: ThinkingPart) -> bool:
        return not self.accepts_stateless_artifacts(message, part) and super()._renders_thinking_as_text(message, part)

    @dataclass
    class _MapModelResponseContext(OpenAIChatModel._MapModelResponseContext):  # type: ignore[reportPrivateUsage]
        reasoning_details: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])

        def _into_message_param(self) -> chat.ChatCompletionAssistantMessageParam | None:
            message_param = super()._into_message_param()
            if self.reasoning_details:
                if message_param is None:
                    message_param = chat.ChatCompletionAssistantMessageParam(role='assistant', content=None)
                message_param['reasoning_details'] = self.reasoning_details  # type: ignore[reportGeneralTypeIssues]
            return message_param

        @override
        def _map_response_thinking_part(self, item: ThinkingPart) -> None:
            assert isinstance(self._model, OpenRouterModel)
            if self.accepts_stateless_artifacts(item):
                if reasoning_detail := into_reasoning_detail(item):  # pragma: lax no cover
                    self.reasoning_details.append(reasoning_detail.model_dump())
            else:  # pragma: lax no cover
                super()._map_response_thinking_part(item)

    @property
    @override
    def streamed_response_cls(self):
        return OpenRouterStreamedResponse

    @override
    async def _map_user_prompt_content_item(
        self, item: UserContent, content: list[ChatCompletionContentPartParam]
    ) -> None:
        if isinstance(item, CachePoint):
            self._add_cache_control(content, ttl=item.ttl)
        else:
            await super()._map_user_prompt_content_item(item, content)

    @override
    async def _map_binary_content_item(self, item: BinaryContent) -> ChatCompletionContentPartParam:
        """Map a BinaryContent item to a chat completion content part for OpenRouter."""
        if item.is_video:
            video_url: _VideoURL = {'url': item.data_uri}
            return cast(
                ChatCompletionContentPartParam,
                _ChatCompletionContentPartVideoUrlParam(video_url=video_url, type='video_url'),
            )

        return await super()._map_binary_content_item(item)

    @override
    async def _map_video_url_item(self, item: VideoUrl) -> ChatCompletionContentPartParam:
        """Map a VideoUrl to a chat completion content part for OpenRouter."""
        video_url: _VideoURL = {'url': item.url}
        if item.force_download:
            video_content = await _download_item(item, data_format='base64_uri', type_format='extension')
            video_url['url'] = video_content['data']
        # OpenRouter extends OpenAI's API to support video_url, but it's not in the OpenAI client types.
        # At runtime, the OpenAI client accepts dicts that match the expected structure.
        return cast(
            ChatCompletionContentPartParam,
            _ChatCompletionContentPartVideoUrlParam(video_url=video_url, type='video_url'),
        )

    @override
    def _map_finish_reason(  # type: ignore[reportIncompatibleMethodOverride]
        self, key: Literal['stop', 'length', 'tool_calls', 'content_filter', 'error']
    ) -> FinishReason | None:
        return _CHAT_FINISH_REASON_MAP.get(key)

    @override
    def _map_tool_definition(self, f: ToolDefinition, model_settings: ModelSettings) -> chat.ChatCompletionToolParam:
        """Map a tool definition, forwarding downstream-provider tool flags through OpenRouter.

        For example, when routing to an Anthropic model with `anthropic_eager_input_streaming`
        set, the `eager_input_streaming` flag is added to the tool param so OpenRouter forwards
        it to Anthropic.
        """
        tool_def = super()._map_tool_definition(f, model_settings)
        # A `~anthropic/...` latest alias routes to an Anthropic model too, as in `_caching_not_enabled`.
        if self.model_name.removeprefix('~').startswith('anthropic/') and model_settings.get(
            'anthropic_eager_input_streaming'
        ):
            tool_def['eager_input_streaming'] = True  # type: ignore[typeddict-item]
        return tool_def


class _OpenRouterChoiceDelta(chat_completion_chunk.ChoiceDelta):
    """Wrapped chat completion message with OpenRouter specific attributes."""

    reasoning: str | None = None
    """The reasoning text associated with the message, if any."""

    reasoning_details: list[ReasoningDetail] | None = None
    """The reasoning details associated with the message, if any."""

    annotations: list[_OpenRouterAnnotation] | None = None
    """Annotations associated with the message, supporting both url_citation and file types."""


class _OpenRouterChunkChoice(chat_completion_chunk.Choice):
    """Wraps OpenAI chat completion chunk choice with OpenRouter specific attributes."""

    native_finish_reason: str | None = None
    """The provided finish reason by the downstream provider from OpenRouter."""

    finish_reason: Literal['stop', 'length', 'tool_calls', 'content_filter', 'error'] | None  # type: ignore[reportIncompatibleVariableOverride]
    """OpenRouter specific finish reasons for streaming chunks.

    Notably, removes 'function_call' and adds 'error' finish reasons.
    """

    delta: _OpenRouterChoiceDelta  # type: ignore[reportIncompatibleVariableOverride]
    """A wrapped chat completion delta with OpenRouter specific attributes."""


class _OpenRouterChatCompletionChunk(LenientChatCompletionChunk):
    """Wraps OpenAI chat completion with OpenRouter specific attributes."""

    provider: str | None = None
    """The downstream provider that was used by OpenRouter.

    May be absent in early streaming chunks; only the final chunk typically carries
    the provider name.
    """

    choices: list[_OpenRouterChunkChoice]  # type: ignore[reportIncompatibleVariableOverride]
    """A list of chat completion chunk choices modified with OpenRouter specific attributes."""

    usage: _OpenRouterUsage | None = None  # type: ignore[reportIncompatibleVariableOverride]
    """Usage statistics for the completion request."""


@dataclass
class OpenRouterStreamedResponse(OpenAIStreamedResponse):
    """Implementation of `StreamedResponse` for OpenRouter models."""

    _annotations: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]], init=False)

    @override
    async def validate_chunks(self):
        try:
            async for chunk in self._response:
                chunk_dict = chunk.model_dump()
                try:
                    validated = _OpenRouterChatCompletionChunk.model_validate(chunk_dict)
                except ValidationError as exc:
                    # Parity with `OpenRouterModel.validate_completion`: the same no-completion body can
                    # arrive mid-stream. `_OpenRouterChatCompletionChunk.choices` is required and non-null,
                    # so a null-`choices` chunk has always been terminal here — unlike `OpenAIStreamedResponse`,
                    # which skips such chunks (https://github.com/pydantic/pydantic-ai/issues/5165). This only
                    # improves the exception, from a bare `ValidationError` to `ModelAPIError`; it does not
                    # newly terminate any stream that used to succeed.
                    # Classification only: `FallbackModel`'s window is `Model.request_stream`'s own
                    # `__aenter__`, which returns before any chunk is validated, so this never falls back.
                    # Only the no-completion shape is mapped here: it is the only one of the three shapes
                    # `validate_completion` knows that has been reproduced on a stream. An error-envelope
                    # chunk never reaches this branch — the openai SDK raises `APIError` at SSE decode for
                    # any body carrying a truthy `error`, handled below — and the nested-provider shape
                    # carries `message`, not `delta`, so it cannot arrive as a chunk at all.
                    _raise_for_no_completion(chunk_dict, self._model_name, exc)
                    raise
                yield validated
        except APIConnectionError:
            # A transport failure mid-stream (read timeout, connection reset) carries no error body;
            # `OpenAIStreamedResponse` maps it to `ModelAPIError`.
            raise
        except APIError as e:
            try:
                error = _OpenRouterError.model_validate(e.body)
            except ValidationError:
                # An error object without an integer `code`: classify it like any OpenAI-compatible in-stream error.
                raise _model_errors.stream_error(self._model_name, e.message, e.body) from e
            raise _map_openrouter_error(error, self._model_name, in_stream=True) from e

    @override
    def _map_thinking_delta(self, choice: chat_completion_chunk.Choice) -> Iterable[ModelResponseStreamEvent]:
        assert isinstance(choice, _OpenRouterChunkChoice)

        if reasoning_details := choice.delta.reasoning_details:
            yield from self._release_held_text()
            for i, detail in enumerate(reasoning_details):
                thinking_part = from_reasoning_detail(detail, self._provider_name)
                # OpenRouter's index is stable across chunks, unlike the position in the current
                # chunk. It distinguishes separate details while merging deltas for one detail.
                # The type remains part of the identifier because Gemini 3 Pro can emit text and
                # encrypted details with the same index; those must remain separate ThinkingParts
                # for thought-signature handling. The reasoning generation scopes the id to this
                # reasoning segment, so reasoning resuming after text starts a new part (#19869).
                vendor_id = (
                    f'reasoning_detail_{detail.type}_{detail.index if detail.index is not None else i}'
                    f'_{self._reasoning_generation}'
                )
                for event in self._parts_manager.handle_thinking_delta(
                    vendor_part_id=vendor_id,
                    id=thinking_part.id,
                    content=thinking_part.content,
                    signature=thinking_part.signature,
                    provider_name=self._provider_name,
                    provider_details=thinking_part.provider_details,
                ):
                    if isinstance(event, PartStartEvent):
                        self._advance_part_boundary('reasoning')
                    yield event
        else:
            yield from super()._map_thinking_delta(choice)

    @override
    def _map_provider_details(self, chunk: chat.ChatCompletionChunk) -> dict[str, Any] | None:
        assert isinstance(chunk, _OpenRouterChatCompletionChunk)

        provider_details = super()._map_provider_details(chunk) or {}
        provider_details.update(_map_openrouter_provider_details(chunk))
        if annotations := chunk.choices[0].delta.annotations:
            self._annotations.extend(_dump_openrouter_annotations(annotations))
            # Provider details are shallow-merged across chunks, so publish the running list.
            provider_details['annotations'] = list(self._annotations)
        return provider_details or None

    @override
    def _map_chunk_provider_details(self, chunk: chat.ChatCompletionChunk) -> dict[str, Any] | None:
        assert isinstance(chunk, _OpenRouterChatCompletionChunk)
        # Usage often arrives on a final chunk without choices.
        return _map_openrouter_usage_provider_details(chunk) or None

    @override
    def _map_usage(self, response: chat.ChatCompletionChunk) -> usage.RequestUsage:
        assert isinstance(response, _OpenRouterChatCompletionChunk)
        return _map_openrouter_usage(response, self._provider_name, self._provider_url, self.model_name)

    @override
    def _map_finish_reason(  # type: ignore[reportIncompatibleMethodOverride]
        self, key: Literal['stop', 'length', 'tool_calls', 'content_filter', 'error']
    ) -> FinishReason | None:
        return _CHAT_FINISH_REASON_MAP.get(key)


def _request_scoped_message_text(message: chat.ChatCompletionMessageParam) -> str | None:
    """A user or system message's text content, which is how a request-scoped prompt renders.

    It's a `system` message on a route that takes one mid-conversation, and a `<system>`-tagged user message elsewhere.
    """
    content = message.get('content')
    return content if message['role'] in ('user', 'system') and isinstance(content, str) else None


def _system_prefix_count(messages: Sequence[chat.ChatCompletionMessageParam]) -> int:
    """How many `system` and `developer` messages lead the request: the system prompt and instructions."""
    return next(
        (index for index, message in enumerate(messages) if message['role'] not in ('system', 'developer')),
        len(messages),
    )


def _place_system_messages_before_generation(messages: list[chat.ChatCompletionMessageParam]) -> None:
    """Move each mid-conversation `system` message past the user and tool messages that follow it.

    On a route with `openrouter_system_messages_precede_generation`, the message goes right before an assistant turn
    or at the end of the request, the placement Anthropic's own API accepts. An instruction governs the generation
    that follows it, which is the same one either way, so moving it costs nothing and keeps its authority. Only user
    and tool messages are hopped over, so a later instruction never overtakes an earlier one. The content-less
    `configuration_update` message is hopped over too, since it doesn't have to follow these rules. The leading
    system messages are the system prompt and stay where they are. See
    `place_system_messages_before_generation` for `AnthropicModel`'s counterpart.
    """
    for index in range(len(messages) - 1, _system_prefix_count(messages) - 1, -1):
        if messages[index]['role'] != 'system' or 'configuration_update' in messages[index]:
            continue
        target = index + 1
        while target < len(messages) and (
            messages[target]['role'] in ('user', 'tool') or 'configuration_update' in messages[target]
        ):
            target += 1
        if target > index + 1:
            messages.insert(target - 1, messages.pop(index))
