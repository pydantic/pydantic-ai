from __future__ import annotations as _annotations

from collections.abc import AsyncIterator, Iterable, Iterator
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Literal, cast

from pydantic import BaseModel, JsonValue, ValidationError
from typing_extensions import override

from .. import usage
from .._utils import is_str_dict
from ..messages import (
    ModelResponse,
    ModelResponsePart,
    ModelResponseStreamEvent,
    NativeToolCallPart,
    NativeToolReturnPart,
    ThinkingPart,
)
from ..native_tools import AbstractNativeTool, WebFetchTool, WebSearchTool
from ..profiles import ModelProfile, ModelProfileSpec, merge_profile
from ..providers import Provider
from ..providers.deepseek import DeepSeekModelName, DeepSeekModelProfile
from ..settings import ModelSettings
from ..tools import ToolDefinition
from . import ModelRequestParameters

try:
    from openai import AsyncOpenAI
    from openai.types import chat, responses
    from openai.types.chat import chat_completion_chunk
    from openai.types.chat.chat_completion_tool_choice_option_param import ChatCompletionToolChoiceOptionParam
    from openai.types.chat.completion_create_params import WebSearchOptions

    from .openai import (
        OpenAIChatModel,
        OpenAIChatModelSettings,
        OpenAIResponsesModel,
        OpenAIResponsesStreamedResponse,
        OpenAIStreamedResponse,
    )
    from .openai._chat_completions import (
        LenientChatCompletion,
        LenientChatCompletionChoice,
        LenientChatCompletionChunk,
        LenientChatCompletionMessage,
    )
    from .openai._response_fields import map_usage
except ImportError as _import_error:  # pragma: no cover
    raise ImportError(
        'Please install the `openai` package to use the DeepSeek models, '
        'you can use the `openai` optional group — `pip install "pydantic-ai-slim[openai]"`'
    ) from _import_error

__all__ = (
    'DeepSeekChatModel',
    'DeepSeekChatStreamedResponse',
    'DeepSeekResponsesModel',
    'DeepSeekResponsesStreamedResponse',
)

_WEB_TOOL_KEY = 'deepseek_web_tool'
"""`provider_details` key holding the `_WebToolDetails` a web tool call is sent back with.

It's on the return part for the Responses API. Chat Completions streams a page's signature after the result, and only
the call part takes deltas, so there it's on the call part.
"""


class _WebToolDetails(BaseModel):
    """What DeepSeek needs to get a web tool call back, besides the parts' normalized fields."""

    kind: str
    step: int | None = None
    """The Chat Completions step the call was made in."""
    signature: str | None = None


def _web_tool_result(call: NativeToolCallPart, message: ModelResponse) -> NativeToolReturnPart | None:
    """The result of `call` in `message`, or `None` if it has none or the call isn't from one of DeepSeek's web tools."""
    for part in message.parts:
        if (
            isinstance(part, NativeToolReturnPart)
            and (part.tool_name, part.tool_call_id) == (call.tool_name, call.tool_call_id)
            and any(_WEB_TOOL_KEY in (details or {}) for details in (call.provider_details, part.provider_details))
        ):
            return part
    return None


def _web_tool_details(call: NativeToolCallPart, result: NativeToolReturnPart) -> _WebToolDetails | None:
    """The details DeepSeek gets the call back with, or `None` if edited history no longer holds valid ones."""
    details = {**(call.provider_details or {}), **(result.provider_details or {})}
    try:
        return _WebToolDetails.model_validate(details[_WEB_TOOL_KEY])
    except ValidationError:
        return None


class _WebToolItem(BaseModel):
    """A `web_search_call` item from one of DeepSeek's web tools, as received and as sent back."""

    type: Literal['web_search_call']
    id: str
    kind: str
    status: Literal['in_progress', 'searching', 'completed', 'failed']
    action: dict[str, JsonValue] | None = None
    page: dict[str, JsonValue] | None = None
    signature: str | None = None
    error: dict[str, JsonValue] | None = None


def _web_tool_parts(
    item: responses.ResponseFunctionWebSearch, provider_name: str
) -> tuple[NativeToolCallPart, NativeToolReturnPart] | None:
    """The parts for a `web_search_call` item from one of DeepSeek's web tools, or `None` for a standard item."""
    wire = item.model_dump(mode='json', exclude_unset=True, warnings=False)
    if 'kind' not in wire:
        return None
    parsed = _WebToolItem.model_validate(wire)
    name = WebFetchTool.kind if parsed.kind == 'read_link' else WebSearchTool.kind
    action = parsed.action or {}
    content = {
        'status': parsed.status,
        'sources': action.get('sources'),
        'page': parsed.page,
        'error': parsed.error,
    }
    return (
        NativeToolCallPart(
            tool_name=name,
            args={key: value for key, value in action.items() if key != 'sources'},
            tool_call_id=parsed.id,
            id=parsed.id,
            provider_name=provider_name,
        ),
        NativeToolReturnPart(
            tool_name=name,
            content={key: value for key, value in content.items() if value is not None},
            tool_call_id=parsed.id,
            outcome='failed' if parsed.status == 'failed' else 'success',
            provider_name=provider_name,
            provider_details={_WEB_TOOL_KEY: parsed.model_dump(include={'kind', 'signature'}, exclude_none=True)},
        ),
    )


def _map_usage(
    response: responses.Response, provider_name: str, provider_url: str, model_name: str
) -> usage.RequestUsage:
    """Map a response's usage, with its web tool call counts.

    DeepSeek bills none of these calls, only the tokens their results add to the context:
    https://api-docs.deepseek.com/quick_start/pricing/.
    """
    request_usage = map_usage(response, provider_name, provider_url, model_name, bills_web_searches=False)
    return _add_web_tool_counts(request_usage, response.usage)


def _add_web_tool_counts(request_usage: usage.RequestUsage, response_usage: BaseModel | None) -> usage.RequestUsage:
    """Add the non-zero web tool call counts of `usage.server_tool_use` to the usage details."""
    counts = (response_usage.model_extra or {}).get('server_tool_use') if response_usage else None
    if is_str_dict(counts):
        request_usage.details.update(
            {
                key: count
                for key in ('tool_search', 'tool_fetch', 'tool_image_search')
                if isinstance(count := counts.get(key), int) and not isinstance(count, bool) and count > 0
            }
        )
    return request_usage


class DeepSeekResponsesModel(OpenAIResponsesModel):
    """A model that uses DeepSeek's Responses API.

    With a model whose profile sets
    [`deepseek_supports_web_tools`][pydantic_ai.providers.deepseek.DeepSeekModelProfile.deepseek_supports_web_tools],
    as `deepseek-flash`'s does, [`WebSearchTool`][pydantic_ai.native_tools.WebSearchTool] and
    [`WebFetchTool`][pydantic_ai.native_tools.WebFetchTool] run as DeepSeek's server-side `deepseek_web_search` and
    `deepseek_read_url` tools. Their signed results are kept in the message history and sent back on later requests.
    With any other model, it behaves like [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel].

    Apart from `__init__`, all methods are private or match those of the base class.
    """

    def __init__(
        self,
        model_name: DeepSeekModelName | str,
        *,
        provider: Literal['deepseek'] | Provider[AsyncOpenAI] = 'deepseek',
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ):
        """Initialize a DeepSeek Responses model.

        Args:
            model_name: The name of the DeepSeek model to use.
            provider: The provider to use. Defaults to `'deepseek'`.
            profile: The model profile to use. Defaults to a profile picked by the provider based on the model name.
            settings: Default model settings for this model instance.
        """
        super().__init__(model_name, provider=provider, profile=profile, settings=settings)

    @classmethod
    @override
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        """Return the set of native tool types this model class can handle.

        That's the `OpenAIResponsesModel` set plus `WebFetchTool`, for DeepSeek's URL reading. The
        [`profile`][pydantic_ai.models.deepseek.DeepSeekResponsesModel.profile] keeps `WebFetchTool` only for a model
        DeepSeek runs its web tools on.
        """
        return super().supported_native_tools() | {WebFetchTool}

    @cached_property
    @override
    def profile(self) -> DeepSeekModelProfile:
        """The model profile.

        With `deepseek_supports_web_tools`, which `DeepSeekProvider` sets for `deepseek-flash`, `url_citation`
        offsets map to a [`ContentCitationAnchor`][pydantic_ai.messages.ContentCitationAnchor]. Without it,
        `WebFetchTool` leaves the supported native tools, and the model sends and maps what `OpenAIResponsesModel` does.
        """
        profile = DeepSeekModelProfile(**super().profile)
        if profile.get('deepseek_supports_web_tools', False):
            # DeepSeek's `url_citation` offsets span the cited text: its content holds no citation markers. The flag is
            # set here rather than by `DeepSeekProvider`, so `OpenAIResponsesModel` keeps its marker anchors.
            update = DeepSeekModelProfile(openai_responses_url_citation_content_offsets=True)
        else:
            update = DeepSeekModelProfile(
                supported_native_tools=profile.get('supported_native_tools', frozenset()) - {WebFetchTool}
            )
        return DeepSeekModelProfile(**merge_profile(profile, update))

    @override
    def unsupported_native_tool_settings(self, native_tool: AbstractNativeTool) -> frozenset[str]:
        """Return `native_tool`'s restricting settings that the model can't apply.

        DeepSeek's web tools take none of them. Otherwise, as for `OpenAIResponsesModel`.
        """
        if self.profile.get('deepseek_supports_web_tools', False) and isinstance(
            native_tool, WebSearchTool | WebFetchTool
        ):
            return native_tool.restricting_settings
        return super().unsupported_native_tool_settings(native_tool)

    @override
    def _get_native_tools(self, model_request_parameters: ModelRequestParameters) -> list[responses.ToolParam]:
        if not self.profile.get('deepseek_supports_web_tools', False):
            return super()._get_native_tools(model_request_parameters)
        native_tools = model_request_parameters.native_tools
        other_tools = [tool for tool in native_tools if not isinstance(tool, WebSearchTool | WebFetchTool)]
        # The SDK's tool union doesn't declare DeepSeek's server-side tools.
        return [
            *(
                cast(
                    responses.ToolParam,
                    {'type': 'deepseek_read_url' if isinstance(tool, WebFetchTool) else 'deepseek_web_search'},
                )
                for tool in native_tools
                if isinstance(tool, WebSearchTool | WebFetchTool)
            ),
            *super()._get_native_tools(replace(model_request_parameters, native_tools=other_tools)),
        ]

    @override
    def _map_web_search_call(
        self, item: responses.ResponseFunctionWebSearch
    ) -> tuple[NativeToolCallPart, NativeToolReturnPart]:
        if self.profile.get('deepseek_supports_web_tools', False) and (parts := _web_tool_parts(item, self.system)):
            return parts
        return super()._map_web_search_call(item)

    @override
    def _map_usage(self, response: responses.Response) -> usage.RequestUsage:
        if not self.profile.get('deepseek_supports_web_tools', False):
            return super()._map_usage(response)
        return _map_usage(response, self._provider.name, self._provider.base_url, self.model_name)

    @property
    @override
    def _streamed_response_cls(self) -> type[OpenAIResponsesStreamedResponse]:
        if self.profile.get('deepseek_supports_web_tools', False):
            return DeepSeekResponsesStreamedResponse
        return super()._streamed_response_cls

    @override
    def _map_native_tool_call_replay(
        self, item: NativeToolCallPart, message: ModelResponse
    ) -> list[responses.ResponseInputItemParam] | None:
        result = _web_tool_result(item, message)
        if (
            not self.profile.get('deepseek_supports_web_tools', False)
            or result is None
            or not self.accepts_stateless_artifacts(message, item)
        ):
            return super()._map_native_tool_call_replay(item, message)
        details = _web_tool_details(item, result)
        content = result.content
        if details is None or not is_str_dict(content):
            return []
        action = item.args_as_dict()
        if details.kind == 'read_link':
            # Chat Completions names the action `read_link`. Sent back here under that name, the request succeeds but
            # the page isn't restored.
            action = {**action, 'type': 'open_page'}
        if 'sources' in content:
            action = {**action, 'sources': content['sources']}
        # History may come from storage or a UI client, so only the web tool's own fields are restored.
        try:
            replay = _WebToolItem.model_validate(
                {
                    'type': 'web_search_call',
                    'id': item.tool_call_id,
                    'action': action,
                    'status': content.get('status'),
                    'page': content.get('page'),
                    'error': content.get('error'),
                    'kind': details.kind,
                    'signature': details.signature,
                }
            )
        except ValidationError:
            return []
        # The SDK's input item union doesn't declare DeepSeek's extra fields.
        return [cast(responses.ResponseInputItemParam, replay.model_dump(mode='json', exclude_none=True))]


@dataclass
class DeepSeekResponsesStreamedResponse(OpenAIResponsesStreamedResponse):
    """Implementation of `StreamedResponse` for DeepSeek's Responses API with its web tools."""

    @override
    def _map_web_search_call_added(self, item: responses.ResponseFunctionWebSearch) -> ModelResponseStreamEvent:
        if (parts := _web_tool_parts(item, self.provider_name)) is None:
            return super()._map_web_search_call_added(item)
        return self._parts_manager.handle_part(vendor_part_id=f'{item.id}-call', part=replace(parts[0], args=None))

    @override
    def _map_web_search_call_done(
        self, item: responses.ResponseFunctionWebSearch
    ) -> Iterator[ModelResponseStreamEvent]:
        if (parts := _web_tool_parts(item, self.provider_name)) is None:
            yield from super()._map_web_search_call_done(item)
            return
        call_part, return_part = parts
        if self._parts_manager.get_part_by_vendor_id(f'{item.id}-call') is None:
            yield self._parts_manager.handle_part(vendor_part_id=f'{item.id}-call', part=call_part)
        else:
            yield from self._parts_manager.handle_tool_call_delta_events(
                vendor_part_id=f'{item.id}-call', args=call_part.args
            )
        yield self._parts_manager.handle_part(vendor_part_id=f'{item.id}-return', part=return_part)

    @override
    def _map_usage(self, response: responses.Response) -> usage.RequestUsage:
        return _map_usage(response, self._provider_name, self._provider_url, self.model_name)


_WebToolName = Literal['deepseek_web_search', 'deepseek_read_url']

_CHAT_WEB_TOOLS: dict[str, _WebToolName] = {
    WebSearchTool.kind: 'deepseek_web_search',
    WebFetchTool.kind: 'deepseek_read_url',
}
_CHAT_NATIVE_TOOL_NAMES = {wire_name: tool_name for tool_name, wire_name in _CHAT_WEB_TOOLS.items()}


class _ChatWebToolResult(BaseModel):
    """The outcome of a web tool call, as a Chat Completions stream reports it when the call completes."""

    index: int
    id: str
    status: Literal['completed', 'failed'] | None = None
    sources: list[JsonValue] | None = None
    page: dict[str, JsonValue] | None = None
    error: dict[str, JsonValue] | None = None

    def return_part(self, tool_name: str, provider_name: str) -> NativeToolReturnPart:
        return NativeToolReturnPart(
            tool_name=tool_name,
            content=self.model_dump(mode='json', include={'status', 'sources', 'page', 'error'}, exclude_none=True),
            tool_call_id=self.id,
            outcome='failed' if self.status == 'failed' else 'success',
            provider_name=provider_name,
        )


class _ChatWebToolCall(_ChatWebToolResult):
    """A web tool call in a Chat Completions step, as received and as sent back."""

    type: _WebToolName
    kind: str
    action: dict[str, JsonValue]
    signature: str | None = None

    @property
    def tool_name(self) -> str:
        return _CHAT_NATIVE_TOOL_NAMES[self.type]

    def call_part(self, step: int, provider_name: str) -> NativeToolCallPart:
        details = _WebToolDetails(kind=self.kind, step=step, signature=self.signature)
        return NativeToolCallPart(
            tool_name=self.tool_name,
            args=self.action,
            tool_call_id=self.id,
            provider_name=provider_name,
            provider_details={_WEB_TOOL_KEY: details.model_dump(exclude_none=True)},
        )


def _chat_web_tool_call(
    call: NativeToolCallPart, message: ModelResponse
) -> tuple[_ChatWebToolCall, _WebToolDetails] | None:
    """The Chat Completions web tool call `call` in `message` goes back as, with its details, or `None` if it can't.

    The call's `index` in its step is the caller's to set. History may come from storage or a UI client, so only the web
    tool's own fields are restored.
    """
    result = _web_tool_result(call, message)
    details = None if result is None else _web_tool_details(call, result)
    content = None if result is None else result.content
    if details is None or not is_str_dict(content):
        return None
    try:
        web_tool_call = _ChatWebToolCall.model_validate(
            {
                'index': 0,
                'id': call.tool_call_id,
                'type': _CHAT_WEB_TOOLS.get(call.tool_name),
                'kind': details.kind,
                'action': call.args_as_dict(),
                'status': content.get('status'),
                'sources': content.get('sources'),
                'page': content.get('page'),
                'error': content.get('error'),
                'signature': details.signature,
            }
        )
    except ValidationError:
        return None
    return web_tool_call, details


class _ChatWebToolStep(BaseModel):
    """One step of `server_tool_calls`: the thinking before the calls, and the calls."""

    index: int
    reasoning_content: str | None = None
    calls: list[_ChatWebToolCall]


class _ChatWebToolEvent(BaseModel):
    """A `server_tool_event`, the progress of one web tool call in a stream."""

    type: str
    step: int
    call: dict[str, JsonValue] | None = None


class _ChatMessage(LenientChatCompletionMessage):
    server_tool_calls: list[_ChatWebToolStep] | None = None


class _ChatChoice(LenientChatCompletionChoice):
    message: _ChatMessage  # pyright: ignore[reportIncompatibleVariableOverride]


class _ChatCompletion(LenientChatCompletion):
    choices: list[_ChatChoice]  # pyright: ignore[reportIncompatibleVariableOverride]


class _ChatDelta(chat_completion_chunk.ChoiceDelta):
    server_tool_calls: list[_ChatWebToolStep] | None = None


class _ChatChunkChoice(chat_completion_chunk.Choice):
    delta: _ChatDelta  # pyright: ignore[reportIncompatibleVariableOverride]
    finish_reason: str | None = None  # pyright: ignore[reportIncompatibleVariableOverride]
    server_tool_event: _ChatWebToolEvent | None = None


class _ChatChunk(LenientChatCompletionChunk):
    choices: list[_ChatChunkChoice]  # pyright: ignore[reportIncompatibleVariableOverride]


class DeepSeekChatModel(OpenAIChatModel):
    """A model that uses DeepSeek's Chat Completions API.

    With a model whose profile sets
    [`deepseek_supports_web_tools`][pydantic_ai.providers.deepseek.DeepSeekModelProfile.deepseek_supports_web_tools],
    as `deepseek-flash`'s does, [`WebSearchTool`][pydantic_ai.native_tools.WebSearchTool] and
    [`WebFetchTool`][pydantic_ai.native_tools.WebFetchTool] run as DeepSeek's server-side `deepseek_web_search` and
    `deepseek_read_url` tools. Their signed results are kept in the message history and sent back on later requests.
    With any other model, it behaves like [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel].

    Apart from `__init__`, all methods are private or match those of the base class.
    """

    def __init__(
        self,
        model_name: DeepSeekModelName | str,
        *,
        provider: Literal['deepseek'] | Provider[AsyncOpenAI] = 'deepseek',
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ):
        """Initialize a DeepSeek Chat Completions model.

        Args:
            model_name: The name of the DeepSeek model to use.
            provider: The provider to use. Defaults to `'deepseek'`.
            profile: The model profile to use. Defaults to a profile picked by the provider based on the model name.
            settings: Default model settings for this model instance.
        """
        super().__init__(model_name, provider=provider, profile=profile, settings=settings)

    @classmethod
    @override
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        """Return the set of native tool types this model class can handle.

        That's the `OpenAIChatModel` set plus `WebFetchTool`, for DeepSeek's URL reading. The
        [`profile`][pydantic_ai.models.deepseek.DeepSeekChatModel.profile] keeps `WebFetchTool` only for a model
        DeepSeek runs its web tools on.
        """
        return super().supported_native_tools() | {WebFetchTool}

    @cached_property
    @override
    def profile(self) -> DeepSeekModelProfile:
        """The model profile.

        With `deepseek_supports_web_tools`, which `DeepSeekProvider` sets for `deepseek-flash`, `url_citation`
        offsets map to a [`ContentCitationAnchor`][pydantic_ai.messages.ContentCitationAnchor]. Without it,
        `WebFetchTool` leaves the supported native tools, and the model sends and maps what `OpenAIChatModel` does.
        """
        profile = DeepSeekModelProfile(**super().profile)
        if profile.get('deepseek_supports_web_tools', False):
            # DeepSeek's `url_citation` offsets span the cited text: its content holds no citation markers. The flag is
            # set here rather than by `DeepSeekProvider`, so `OpenAIChatModel` keeps its marker anchors.
            update = DeepSeekModelProfile(openai_chat_url_citation_content_offsets=True)
        else:
            update = DeepSeekModelProfile(
                supported_native_tools=profile.get('supported_native_tools', frozenset()) - {WebFetchTool}
            )
        return DeepSeekModelProfile(**merge_profile(profile, update))

    # DeepSeek's web tool calls, which this API returns and reads in either DeepSeek API's shape.
    _returns_native_tool_parts = True

    @override
    def _owns_native_tool_part(self, response: ModelResponse, part: NativeToolCallPart | NativeToolReturnPart) -> bool:
        # Only a DeepSeek web tool call this model sends back, with its result: one it can't, without the web tools,
        # without its result, or with missing or invalid details, goes as a function tool call rather than being
        # dropped.
        return super()._owns_native_tool_part(response, part) and self._replays_native_tool_part(response, part)

    @override
    def _supports_web_search(self, profile: ModelProfile) -> bool:
        return profile.get('deepseek_supports_web_tools', False) or super()._supports_web_search(profile)

    @override
    def _replays_native_tool_part(
        self, response: ModelResponse, part: NativeToolCallPart | NativeToolReturnPart
    ) -> bool:
        # The rule `_MapModelResponseContext._map_response_builtin_part` sends web tool calls back by, each with the
        # result it reads from the response.
        if isinstance(part, NativeToolReturnPart):
            return any(
                isinstance(call, NativeToolCallPart)
                and _web_tool_result(call, response) is part
                and self._replays_native_tool_part(response, call)
                for call in response.parts
            )
        return (
            self.profile.get('deepseek_supports_web_tools', False)
            and self.accepts_stateless_artifacts(response, part)
            and _chat_web_tool_call(part, response) is not None
        )

    @override
    def _get_web_search_options(self, model_request_parameters: ModelRequestParameters) -> WebSearchOptions | None:
        # DeepSeek rejects `web_search_options` in a request that declares its web tools.
        if self.profile.get('deepseek_supports_web_tools', False):
            return None
        return super()._get_web_search_options(model_request_parameters)

    def _web_tools(self, model_request_parameters: ModelRequestParameters) -> list[chat.ChatCompletionToolParam]:
        if not self.profile.get('deepseek_supports_web_tools', False):
            return []
        # The SDK's tool union doesn't declare DeepSeek's server-side tools.
        return [
            cast(chat.ChatCompletionToolParam, {'type': _CHAT_WEB_TOOLS[tool.kind]})
            for tool in model_request_parameters.native_tools
            if isinstance(tool, WebSearchTool | WebFetchTool)
        ]

    @override
    def _get_tool_choice(
        self, model_settings: OpenAIChatModelSettings, model_request_parameters: ModelRequestParameters
    ) -> tuple[list[chat.ChatCompletionToolParam], ChatCompletionToolChoiceOptionParam | None]:
        web_tools = self._web_tools(model_request_parameters)
        if web_tools:
            # DeepSeek ignores `strict` on its default endpoint, but rejects it beside its web tools.
            model_request_parameters = replace(
                model_request_parameters,
                function_tools=[replace(tool, strict=None) for tool in model_request_parameters.function_tools],
                output_tools=[replace(tool, strict=None) for tool in model_request_parameters.output_tools],
            )
        tools, tool_choice = super()._get_tool_choice(model_settings, model_request_parameters)
        return [*web_tools, *tools], tool_choice

    @override
    def _map_tool_choice_restriction(
        self,
        tool_choice_mode: Literal['auto', 'required'],
        tool_names: set[str],
        tool_defs: dict[str, ToolDefinition],
        model_settings: OpenAIChatModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[dict[str, ToolDefinition], ChatCompletionToolChoiceOptionParam]:
        mapped_defs, tool_choice = super()._map_tool_choice_restriction(
            tool_choice_mode, tool_names, tool_defs, model_settings, model_request_parameters
        )
        if (
            isinstance(tool_choice, dict)
            and tool_choice['type'] == 'function'
            and self._web_tools(model_request_parameters)
        ):
            # DeepSeek rejects a named choice beside its web tools, even with thinking off, but accepts `required`.
            return {name: tool for name, tool in tool_defs.items() if name in tool_names}, 'required'
        return mapped_defs, tool_choice

    @override
    def validate_completion(self, response: chat.ChatCompletion) -> LenientChatCompletion:
        if not self.profile.get('deepseek_supports_web_tools', False):
            return super().validate_completion(response)
        return _ChatCompletion.model_validate(response.model_dump(warnings=False))

    @override
    def _process_native_tool_calls(self, message: chat.ChatCompletionMessage) -> list[ModelResponsePart]:
        parts = super()._process_native_tool_calls(message)
        if not isinstance(message, _ChatMessage):
            return parts
        for step in message.server_tool_calls or ():
            if step.reasoning_content:
                parts.append(
                    ThinkingPart(id='reasoning_content', content=step.reasoning_content, provider_name=self.system)
                )
            parts.extend(call.call_part(step.index, self.system) for call in step.calls)
            parts.extend(call.return_part(call.tool_name, self.system) for call in step.calls)
        return parts

    @override
    def _map_usage(self, response: chat.ChatCompletion) -> usage.RequestUsage:
        request_usage = super()._map_usage(response)
        if not self.profile.get('deepseek_supports_web_tools', False):
            return request_usage
        return _add_web_tool_counts(request_usage, response.usage)

    @property
    @override
    def streamed_response_cls(self) -> type[OpenAIStreamedResponse]:
        if self.profile.get('deepseek_supports_web_tools', False):
            return DeepSeekChatStreamedResponse
        return super().streamed_response_cls

    @dataclass
    class _MapModelResponseContext(OpenAIChatModel._MapModelResponseContext):  # pyright: ignore[reportPrivateUsage]
        web_tool_steps: list[_ChatWebToolStep] = field(default_factory=list[_ChatWebToolStep])

        @override
        def _map_response_builtin_part(self, item: NativeToolCallPart | NativeToolReturnPart) -> None:
            assert isinstance(self._model, DeepSeekChatModel)
            assert self.message is not None
            if (
                not self._model.profile.get('deepseek_supports_web_tools', False)
                or not isinstance(item, NativeToolCallPart)
                or not self.accepts_stateless_artifacts(item)
                or (replayed := _chat_web_tool_call(item, self.message)) is None
            ):
                return
            call, details = replayed
            thinking = self.thinkings.get('reasoning_content')
            previous = self.web_tool_steps[-1] if self.web_tool_steps else None
            same_step = previous is not None and not thinking and details.step in (None, previous.index)
            if previous and same_step:
                previous.calls.append(call.model_copy(update={'index': len(previous.calls)}))
                return
            index = details.step if details.step is not None else (previous.index + 1 if previous else 0)
            # A step's thinking goes back with the step. The message's own thinking is only what follows the last one.
            reasoning_content = '\n\n'.join(self.thinkings.pop('reasoning_content', ())) or None
            self.web_tool_steps.append(_ChatWebToolStep(index=index, reasoning_content=reasoning_content, calls=[call]))

        @override
        def _into_message_param(self) -> chat.ChatCompletionAssistantMessageParam | None:
            if self.web_tool_steps and not self.texts and not self.tool_calls:
                # DeepSeek rejects `null` content in a message with no tool calls, even when it has web tool calls. The
                # text keeps the message, and the thinking after the last step with it.
                self.texts.append('')
            message_param = super()._into_message_param()
            if message_param is not None and self.web_tool_steps:
                message_param['server_tool_calls'] = [  # pyright: ignore[reportGeneralTypeIssues]
                    step.model_dump(mode='json', exclude_none=True) for step in self.web_tool_steps
                ]
            return message_param


@dataclass
class DeepSeekChatStreamedResponse(OpenAIStreamedResponse):
    """Implementation of `StreamedResponse` for DeepSeek's Chat Completions API with its web tools."""

    @override
    async def validate_chunks(self) -> AsyncIterator[chat.ChatCompletionChunk]:
        async for chunk in self._response:
            yield _ChatChunk.model_validate(chunk.model_dump(warnings=False))

    @override
    def _map_part_delta(self, choice: chat_completion_chunk.Choice) -> Iterable[ModelResponseStreamEvent]:
        assert isinstance(choice, _ChatChunkChoice)
        if choice.server_tool_event:
            yield from self._map_web_tool_event(choice.server_tool_event)
        yield from super()._map_part_delta(choice)
        for step in choice.delta.server_tool_calls or ():
            for call in step.calls:
                yield from self._map_final_web_tool_call(call, step.index)

    def _map_web_tool_event(self, event: _ChatWebToolEvent) -> Iterator[ModelResponseStreamEvent]:
        if event.type == 'call_started':
            call = _ChatWebToolCall.model_validate(event.call)
            yield from self._start_web_tool_call(call, event.step)
        elif event.type == 'call_completed':
            result = _ChatWebToolResult.model_validate(event.call)
            call_part = self._parts_manager.get_part_by_vendor_id(('web_tool_call', result.id))
            if isinstance(call_part, NativeToolCallPart):
                yield from self._release_held_text()
                yield self._parts_manager.handle_part(
                    vendor_part_id=('web_tool_return', result.id),
                    part=result.return_part(call_part.tool_name, self.provider_name),
                )

    def _map_final_web_tool_call(self, call: _ChatWebToolCall, step: int) -> Iterator[ModelResponseStreamEvent]:
        """Map a call of the last chunk, which repeats each call with its signature and any result still missing."""
        if self._parts_manager.get_part_by_vendor_id(('web_tool_call', call.id)) is None:
            yield from self._start_web_tool_call(call, step)
        elif call.signature:
            yield from self._parts_manager.handle_tool_call_delta_events(
                vendor_part_id=('web_tool_call', call.id),
                tool_call_id=call.id,
                provider_name=self.provider_name,
                provider_details=call.call_part(step, self.provider_name).provider_details,
            )
        if self._parts_manager.get_part_by_vendor_id(('web_tool_return', call.id)) is None:
            yield from self._release_held_text()
            yield self._parts_manager.handle_part(
                vendor_part_id=('web_tool_return', call.id), part=call.return_part(call.tool_name, self.provider_name)
            )

    def _start_web_tool_call(self, call: _ChatWebToolCall, step: int) -> Iterator[ModelResponseStreamEvent]:
        # Text held back as a possible tag start is released first, so it stays ahead of the call.
        yield from self._release_held_text()
        event = self._parts_manager.handle_part(
            vendor_part_id=('web_tool_call', call.id), part=call.call_part(step, self.provider_name)
        )
        # Thinking after the call is the next step's. DeepSeek streams the thinking of all steps without a separator.
        self._advance_part_boundary('tool')
        yield event

    @override
    def _map_usage(self, response: chat.ChatCompletionChunk) -> usage.RequestUsage:
        return _add_web_tool_counts(super()._map_usage(response), response.usage)
