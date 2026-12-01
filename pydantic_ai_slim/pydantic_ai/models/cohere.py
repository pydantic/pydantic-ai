from __future__ import annotations as _annotations

from collections.abc import AsyncGenerator, AsyncIterator, Generator, Iterable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from types import EllipsisType
from typing import Any, Literal, assert_never, cast, overload

from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelContextWindowExceededError,
    ModelEmptyResponseError,
    ModelHTTPError,
)

from .. import _model_errors, usage
from .._json_schema import JsonSchema, JsonSchemaTransformer
from .._run_context import RunContext
from .._utils import (
    PeekableAsyncStream as _PeekableAsyncStream,
    Unset as _Unset,
    generate_tool_call_id as _generate_tool_call_id,
    guard_tool_call_id as _guard_tool_call_id,
    is_str_dict as _is_str_dict,
    now_utc as _now_utc,
)
from ..messages import (
    CachePoint,
    CompactionPart,
    FilePart,
    FinishReason,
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
    UserPromptPart,
)
from ..profiles import ModelProfileSpec
from ..providers import Provider, infer_provider
from ..settings import ModelSettings, ThinkingEffort
from ..tools import ToolDefinition
from . import (
    Model,
    ModelRequestParameters,
    StreamedResponse,
    _sendable_request_parts,  # pyright: ignore[reportPrivateUsage]
    _unconverted_speech_part_error,  # pyright: ignore[reportPrivateUsage]
    _unprepared_part_error,  # pyright: ignore[reportPrivateUsage]
    _UnpreparedPart,  # pyright: ignore[reportPrivateUsage]
    _unprojected_instruction_delta_error,  # pyright: ignore[reportPrivateUsage]
    check_allow_model_requests,
)
from ._tool_choice import resolve_tool_choice
from ._transport_errors import transport_error_message

try:
    from cohere import (
        AssistantChatMessageV2,
        AsyncClientV2,
        ChatFinishReason,
        ChatMessageV2,
        Content as CohereContent,
        ContentDeltaV2ChatStreamResponse,
        MessageEndV2ChatStreamResponse,
        MessageStartV2ChatStreamResponse,
        SystemChatMessageV2,
        TextAssistantMessageV2ContentOneItem,
        TextContent as CohereTextContent,
        Thinking as CohereThinking,
        ThinkingAssistantMessageV2ContentOneItem,
        ToolCallDeltaV2ChatStreamResponse,
        ToolCallStartV2ChatStreamResponse,
        ToolCallV2,
        ToolCallV2Function,
        ToolChatMessageV2,
        ToolPlanDeltaV2ChatStreamResponse,
        ToolV2,
        ToolV2Function,
        Usage as CohereUsage,
        UserChatMessageV2,
        V2ChatResponse,
        V2ChatStreamResponse,
    )
    from cohere.core.api_error import ApiError
    from cohere.core.request_options import RequestOptions
    from cohere.types.response_format_v2 import ResponseFormatV2
    from cohere.v2.client import OMIT
except ImportError as _import_error:
    raise ImportError(
        'Please install `cohere` to use the Cohere model, '
        'you can use the `cohere` optional group — `pip install "pydantic-ai-slim[cohere]"`'
    ) from _import_error

# Below the guard on purpose: `cohere` requires `httpx`, so without the extra the error above
# is what users should see, not `ModuleNotFoundError: httpx`.
import httpx

LatestCohereModelNames = Literal[
    'command-a-plus-05-2026',
    'command-a-reasoning-08-2025',
    'command-a-vision-07-2025',
    'command-a-03-2025',
    'command-r-plus-08-2024',
    'command-r-08-2024',
    'command-r7b-12-2024',
]
"""Latest Cohere models."""

CohereModelName = str | LatestCohereModelNames
"""Possible Cohere model names.

Since Cohere supports a variety of date-stamped models, we explicitly list the latest models but
allow any name in the type hints.
See [Cohere's docs](https://docs.cohere.com/v2/docs/models) for a list of all available models.
"""


@contextmanager
def _map_api_errors(model_name: str) -> Generator[None]:
    try:
        yield
    except ApiError as e:
        if (status_code := e.status_code) and status_code >= 400:
            message = e.body.get('message') if _is_str_dict(e.body) else None
            category = _model_errors.http_status_category(status_code, message)
            # Cohere reports a context window overflow as a 400 identifiable only by its message, like
            # `too many tokens: size limit exceeded by N tokens`.
            if status_code == 400 and isinstance(message, str) and message.lower().startswith('too many tokens'):
                category = ModelContextWindowExceededError
            raise ModelHTTPError.for_category(
                category, status_code=status_code, model_name=model_name, body=e.body, headers=e.headers
            ) from e
        raise ModelAPIError(model_name=model_name, message=str(e)) from e
    except httpx.HTTPStatusError as e:
        # A retrying transport raises this for a status it gave up on, and `cohere` lets it through unwrapped.
        raise _model_errors.transport_status_error(model_name, e.response) from e
    except httpx.TransportError as e:
        # `cohere` doesn't wrap connection errors and timeouts in its own exceptions.
        timeout = isinstance(e, httpx.TimeoutException)
        message = transport_error_message(e)
        raise _model_errors.connection_error(model_name, message, e, timeout=timeout) from e


_THINKING_TOKEN_BUDGETS: dict[ThinkingEffort, int] = {
    'minimal': 512,
    'low': 2048,
    'medium': 8192,
    'high': 16384,
    # Cohere suggests a 31K budget for maximum reasoning, leaving at least 1K tokens for the response.
    'xhigh': 31000,
    'max': 31000,
}
"""Maps unified thinking effort levels to Cohere's `thinking.token_budget`.

See [the Cohere docs](https://docs.cohere.com/docs/reasoning).
"""

_TOOL_PLAN_VENDOR_PART_ID = 'tool_plan'
"""Parts-manager key of the streamed plan Cohere writes before its tool calls."""

_FINISH_REASON_MAP: dict[ChatFinishReason, FinishReason] = {
    'COMPLETE': 'stop',
    'STOP_SEQUENCE': 'stop',
    'MAX_TOKENS': 'length',
    'TOOL_CALL': 'tool_call',
    'ERROR': 'error',
    'TIMEOUT': 'error',
}


class CohereModelSettings(ModelSettings, total=False):
    """Settings used for a Cohere model request."""

    # ALL FIELDS MUST BE `cohere_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    # This class is a placeholder for any future cohere-specific settings


@dataclass(init=False)
class _CohereJsonSchemaTransformer(JsonSchemaTransformer):
    """Adapt an output JSON schema to the subset Cohere's `response_format` accepts.

    Unsupported validation keywords are moved into descriptions so the model still sees
    the intent. Schemas with no faithful representation are left unchanged, in which
    case Cohere may return a 400.
    """

    _UNSUPPORTED_KEYWORDS = (
        'multipleOf',
        'maximum',
        'exclusiveMaximum',
        'minimum',
        'exclusiveMinimum',
        'maxLength',
        'minLength',
        'pattern',
        'maxItems',
        'minItems',
        'uniqueItems',
        'maxProperties',
        'minProperties',
    )

    def transform(self, schema: JsonSchema) -> JsonSchema:
        schema = dict(schema)
        if 'oneOf' in schema:
            schema['anyOf'] = schema.pop('oneOf')
        all_of: list[Any] | None = schema.get('allOf')
        if isinstance(all_of, list) and len(all_of) == 1:
            inlined: JsonSchema = schema.pop('allOf')[0]
            if isinstance(inlined, dict):
                desc = inlined.pop('description', None)
                schema.update(inlined)
                if desc:
                    existing = schema.get('description')
                    schema['description'] = f'{existing} {desc}'.strip() if existing else desc
        constraints = [(k, schema.pop(k)) for k in self._UNSUPPORTED_KEYWORDS if k in schema]
        if constraints:
            note = ', '.join(f'`{k}`: {v!r}' for k, v in constraints)
            existing = schema.get('description')
            schema['description'] = (
                f'{existing} (enforced client-side, not by the API: {note})'.strip()
                if existing
                else f'Enforced client-side, not by the API: {note}'
            )
        return schema


def _cohere_response_format(model_request_parameters: ModelRequestParameters) -> dict[str, Any] | None:
    """Map the requested output mode to Cohere's `response_format`, or None for tool output."""
    if model_request_parameters.output_mode == 'native':
        output_object = model_request_parameters.output_object
        assert output_object is not None
        schema = _CohereJsonSchemaTransformer(output_object.json_schema, prefer_inlined_defs=True).walk()
        return {'type': 'json_object', 'json_schema': schema}
    elif model_request_parameters.output_mode == 'prompted':
        return {'type': 'json_object'}
    else:
        return None


class CohereModel(Model[AsyncClientV2]):
    """A model that uses the Cohere API.

    Internally, this uses the [Cohere Python client](
    https://github.com/cohere-ai/cohere-python) to interact with the API.

    Apart from `__init__`, all methods are private or match those of the base class.
    """

    # Cohere's chat API takes text only.
    _unsupported_file_inputs = frozenset({'image', 'document', 'audio', 'video'})

    unsupported_settings = frozenset(
        {'extra_body', 'extra_headers', 'logit_bias', 'parallel_tool_calls', 'service_tier', 'timeout'}
    )

    _model_name: CohereModelName = field(repr=False)
    _provider: Provider[AsyncClientV2] = field(repr=False)

    def __init__(
        self,
        model_name: CohereModelName,
        *,
        provider: Literal['cohere'] | Provider[AsyncClientV2] = 'cohere',
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ):
        """Initialize an Cohere model.

        Args:
            model_name: The name of the Cohere model to use. List of model names
                available [here](https://docs.cohere.com/docs/models#command).
            provider: The provider to use for authentication and API access. Can be either the string
                'cohere' or an instance of `Provider[AsyncClientV2]`. If not provided, a new provider will be
                created using the other parameters.
            profile: The model profile to use. Defaults to a profile picked by the provider based on the model name.
            settings: Model-specific settings that will be used as defaults for this model.
        """
        self._model_name = model_name

        if isinstance(provider, str):
            provider = infer_provider(provider)
        self._provider = provider

        super().__init__(settings=settings, profile=profile)

    @property
    def client(self) -> AsyncClientV2:
        return self._provider.client

    @property
    def base_url(self) -> str:
        client_wrapper = self.client._client_wrapper  # pyright: ignore[reportPrivateUsage]
        return str(client_wrapper.get_base_url())

    @property
    def model_name(self) -> CohereModelName:
        """The model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The model provider."""
        return self._provider.name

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
        response = await self._chat(messages, model_settings or {}, model_request_parameters)
        model_response = self._process_response(response)
        return model_response

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[object] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        check_allow_model_requests()
        model_settings, model_request_parameters = self.prepare_request(
            model_settings,
            model_request_parameters,
        )
        cohere_settings: CohereModelSettings = model_settings or {}
        response_iter = await self._chat(messages, cohere_settings, model_request_parameters, stream=True)
        peekable_response: _PeekableAsyncStream[V2ChatStreamResponse, AsyncIterator[V2ChatStreamResponse]] = (
            _PeekableAsyncStream(response_iter)
        )
        try:
            with _map_api_errors(self.model_name):
                first_event = await peekable_response.peek()
            if isinstance(first_event, _Unset):
                raise ModelEmptyResponseError(self.model_name, 'Streamed response ended without content or tool calls')
            yield CohereStreamedResponse(
                model_request_parameters=model_request_parameters,
                _model_name=self._model_name,
                _provider_name=self._provider.name,
                _provider_url=self.base_url,
                _response=peekable_response,
            )
        finally:
            # The wrapper cancels an active pull before closing the SDK generator.
            await peekable_response.aclose()

    @overload
    async def _chat(
        self,
        messages: list[ModelMessage],
        model_settings: CohereModelSettings,
        model_request_parameters: ModelRequestParameters,
        *,
        stream: Literal[False] = False,
    ) -> V2ChatResponse: ...

    @overload
    async def _chat(
        self,
        messages: list[ModelMessage],
        model_settings: CohereModelSettings,
        model_request_parameters: ModelRequestParameters,
        *,
        stream: Literal[True],
    ) -> AsyncIterator[V2ChatStreamResponse]: ...

    async def _chat(
        self,
        messages: list[ModelMessage],
        model_settings: CohereModelSettings,
        model_request_parameters: ModelRequestParameters,
        *,
        stream: bool = False,
    ) -> V2ChatResponse | AsyncIterator[V2ChatStreamResponse]:
        tools, tool_choice = self._get_tool_choice(model_request_parameters, model_settings)

        cohere_messages = self._map_messages(messages, model_request_parameters)
        with _map_api_errors(self.model_name):
            chat = self.client.chat_stream if stream else self.client.chat
            response_format = _cohere_response_format(model_request_parameters)
            if response_format is not None:
                response = chat(
                    model=self._model_name,
                    messages=cohere_messages,
                    tools=tools or OMIT,
                    tool_choice=tool_choice,
                    thinking=self._translate_thinking(model_request_parameters) or OMIT,
                    max_tokens=model_settings.get('max_tokens', OMIT),
                    stop_sequences=model_settings.get('stop_sequences', OMIT),
                    temperature=model_settings.get('temperature', OMIT),
                    p=model_settings.get('top_p', OMIT),
                    k=model_settings.get('top_k', OMIT),
                    seed=model_settings.get('seed', OMIT),
                    presence_penalty=model_settings.get('presence_penalty', OMIT),
                    frequency_penalty=model_settings.get('frequency_penalty', OMIT),
                    request_options=(
                        None
                        if (max_retries := model_settings.get('max_retries')) is None
                        else RequestOptions(max_retries=max_retries)
                    ),
                    response_format=cast('ResponseFormatV2', response_format),
                )
            else:
                response = chat(
                    model=self._model_name,
                    messages=cohere_messages,
                    tools=tools or OMIT,
                    tool_choice=tool_choice,
                    thinking=self._translate_thinking(model_request_parameters) or OMIT,
                    max_tokens=model_settings.get('max_tokens', OMIT),
                    stop_sequences=model_settings.get('stop_sequences', OMIT),
                    temperature=model_settings.get('temperature', OMIT),
                    p=model_settings.get('top_p', OMIT),
                    k=model_settings.get('top_k', OMIT),
                    seed=model_settings.get('seed', OMIT),
                    presence_penalty=model_settings.get('presence_penalty', OMIT),
                    frequency_penalty=model_settings.get('frequency_penalty', OMIT),
                    request_options=(
                        None
                        if (max_retries := model_settings.get('max_retries')) is None
                        else RequestOptions(max_retries=max_retries)
                    ),
                )
            if isinstance(response, AsyncIterator):
                return response
            return await response

    def _translate_thinking(self, model_request_parameters: ModelRequestParameters) -> CohereThinking | None:
        """Map the unified `thinking` setting to Cohere's `thinking` parameter.

        Reasoning models think by default; `thinking=False` turns that off, and an effort level caps the
        thinking at a `token_budget`.
        """
        thinking = model_request_parameters.thinking
        if thinking is None:
            return None
        if thinking is False:
            return CohereThinking(type='disabled')
        if thinking is True:
            return CohereThinking(type='enabled')
        return CohereThinking(type='enabled', token_budget=_THINKING_TOKEN_BUDGETS[thinking])

    def _get_tool_choice(
        self,
        model_request_parameters: ModelRequestParameters,
        model_settings: CohereModelSettings,
    ) -> tuple[list[ToolV2], Literal['REQUIRED', 'NONE'] | EllipsisType]:
        """Get the tools and tool choice to send to the Cohere v2 chat API.

        Cohere only accepts `'REQUIRED'`/`'NONE'` for `tool_choice` (or omission to let the
        model decide) and has no way to target a tool by name, so when the resolved choice
        restricts to a named subset we filter the tools to that subset and force/allow tool use
        via `tool_choice`, mirroring `MistralModel`.
        """
        resolved = resolve_tool_choice(model_settings, model_request_parameters)
        tool_defs = model_request_parameters.declared_tool_defs

        if isinstance(resolved, tuple):
            # Cohere can't target a tool by name, so restrict the tools to the chosen subset
            # and force/allow tool use via `tool_choice` below.
            mode, tool_names = resolved
            tool_defs = {name: tool_def for name, tool_def in tool_defs.items() if name in tool_names}
        else:
            mode = resolved

        tool_choice: Literal['REQUIRED', 'NONE'] | EllipsisType
        if mode == 'none':
            # Unlike Mistral (which garbles responses unless tools are dropped), Cohere accepts
            # `'NONE'` with the tools still present, so we leave the tools list intact here.
            tool_choice = 'NONE'
        elif mode == 'required':
            tool_choice = 'REQUIRED'
        elif mode == 'auto':
            tool_choice = OMIT
        else:
            assert_never(mode)

        tools = [self._map_tool_definition(tool_def) for tool_def in tool_defs.values()]
        return tools, tool_choice

    def _process_response(self, response: V2ChatResponse) -> ModelResponse:
        """Process a non-streamed response, and prepare a message to return."""
        parts: list[ModelResponsePart] = []
        if tool_plan := response.message.tool_plan:
            # A thinking part, not text: text streamed before a tool call would become `run_stream`'s output.
            parts.append(
                ThinkingPart(content=tool_plan, provider_name=self.system, provider_details={'tool_plan': True})
            )
        if response.message.content is not None:
            for content in response.message.content:
                if content.type == 'text':
                    parts.append(TextPart(content=content.text))
                elif content.type == 'thinking':  # pragma: no branch
                    parts.append(ThinkingPart(content=content.thinking))
        for c in response.message.tool_calls or []:
            if c.function and c.function.name:
                parts.append(
                    ToolCallPart(
                        tool_name=c.function.name,
                        args=c.function.arguments,
                        tool_call_id=c.id or _generate_tool_call_id(),
                    )
                )

        finish_reason, provider_details = _map_finish_reason(response.finish_reason)

        provider_url = self.base_url
        return ModelResponse(
            parts=parts,
            usage=_map_usage(response, self._provider.name, provider_url, self._model_name),
            model_name=self._model_name,
            provider_name=self._provider.name,
            provider_url=provider_url,
            finish_reason=finish_reason,
            provider_details=provider_details,
            provider_response_id=response.id,
        )

    def _map_messages(
        self, messages: list[ModelMessage], model_request_parameters: ModelRequestParameters
    ) -> list[ChatMessageV2]:
        """Just maps a `pydantic_ai.Message` to a `cohere.ChatMessageV2`."""
        cohere_messages: list[ChatMessageV2] = []
        for message in messages:
            match message:
                case ModelRequest():
                    cohere_messages.extend(self._map_user_message(message))
                case ModelResponse():
                    if (message_param := self._map_model_response(message)) is not None:
                        cohere_messages.append(message_param)
                case _:
                    assert_never(message)
        if instruction_parts := self._get_instruction_parts(messages, model_request_parameters):
            system_prompt_count = next(
                (i for i, m in enumerate(cohere_messages) if not isinstance(m, SystemChatMessageV2)),
                len(cohere_messages),
            )
            instruction_messages = [SystemChatMessageV2(role='system', content=p.content) for p in instruction_parts]
            cohere_messages[system_prompt_count:system_prompt_count] = instruction_messages
        return cohere_messages

    def _map_model_response(self, message: ModelResponse) -> AssistantChatMessageV2 | None:
        texts: list[str] = []
        thinking: list[str] = []
        tool_plans: list[str] = []
        tool_calls: list[ToolCallV2] = []
        has_tool_calls = bool(message.tool_calls)
        for item in message.parts:
            match item:
                case TextPart():
                    texts.append(item.content)
                case ThinkingPart() if has_tool_calls and self._is_own_tool_plan(item):
                    tool_plans.append(item.content)
                case ThinkingPart():
                    thinking.append(item.content)
                case ToolCallPart():
                    tool_calls.append(self._map_tool_call(item))
                case NativeToolCallPart() | NativeToolReturnPart() | FilePart() | CompactionPart():  # pragma: no cover
                    pass
                case SpeechPart():  # pragma: no cover
                    # Unconverted realtime speech; `prepare_messages` turns these into `TextPart`s in `Model.prepare_messages`.
                    raise _unconverted_speech_part_error()
                case _:
                    assert_never(item)

        if not texts and not thinking and not tool_calls:
            # Cohere rejects an assistant message with neither content nor tool calls
            # (e.g. an empty `ModelResponse` the agent graph retries). Omit it, mirroring
            # the OpenAI and Anthropic adapters.
            return None
        message_param = AssistantChatMessageV2(role='assistant')
        if tool_plans:
            message_param.tool_plan = '\n\n'.join(tool_plans)
        if texts or thinking:
            contents: list[TextAssistantMessageV2ContentOneItem | ThinkingAssistantMessageV2ContentOneItem] = []
            if thinking:
                contents.append(ThinkingAssistantMessageV2ContentOneItem(thinking='\n\n'.join(thinking)))
            if texts:  # pragma: no branch
                contents.append(TextAssistantMessageV2ContentOneItem(text='\n\n'.join(texts)))
            message_param.content = contents
        if tool_calls:
            message_param.tool_calls = tool_calls
        return message_param

    def _is_own_tool_plan(self, part: ThinkingPart) -> bool:
        """Whether `part` is the plan this provider wrote before its tool calls, which goes back as `tool_plan`."""
        return (
            part.provider_name == self.system
            and part.provider_details is not None
            and part.provider_details.get('tool_plan') is True
        )

    @staticmethod
    def _map_tool_call(t: ToolCallPart) -> ToolCallV2:
        return ToolCallV2(
            id=_guard_tool_call_id(t=t),
            type='function',
            function=ToolCallV2Function(
                name=t.tool_name,
                arguments=t.args_as_json_str(),
            ),
        )

    @staticmethod
    def _map_tool_definition(f: ToolDefinition) -> ToolV2:
        return ToolV2(
            type='function',
            function=ToolV2Function(
                name=f.name,
                description=f.description,
                parameters=f.parameters_json_schema,
            ),
        )

    @classmethod
    def _map_user_message(cls, message: ModelRequest) -> Iterable[ChatMessageV2]:
        for part in _sendable_request_parts(message.parts):
            if isinstance(part, SystemPromptPart):
                yield SystemChatMessageV2(role='system', content=part.content)
            elif isinstance(part, UserPromptPart):
                yield cls._map_user_prompt(part)
            elif isinstance(part, ToolReturnPart):
                if part.files:
                    raise NotImplementedError('Files are not supported in Cohere tool returns')
                yield ToolChatMessageV2(
                    role='tool',
                    tool_call_id=_guard_tool_call_id(t=part),
                    content=part.model_response_str(),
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

    @staticmethod
    def _map_user_prompt(part: UserPromptPart) -> UserChatMessageV2:
        if isinstance(part.content, str):
            return UserChatMessageV2(role='user', content=part.content)
        cohere_content: list[CohereContent] = []
        for c in part.content:
            if isinstance(c, str | TextContent):
                cohere_content.append(CohereTextContent(text=c if isinstance(c, str) else c.content))
            elif isinstance(c, CachePoint):
                continue
            else:
                raise RuntimeError('Cohere does not yet support multi-modal inputs.')
        return UserChatMessageV2(role='user', content=cohere_content)


def _map_finish_reason(raw: ChatFinishReason) -> tuple[FinishReason | None, dict[str, str]]:
    provider_details: dict[str, str] = {'finish_reason': raw}
    return _FINISH_REASON_MAP.get(raw), provider_details


def _map_usage(response: V2ChatResponse, provider: str, provider_url: str, model: str) -> usage.RequestUsage:
    u = response.usage
    if u is None:
        return usage.RequestUsage(unmeasured_requests=1)
    return _map_cohere_usage(u, provider, provider_url, model)


def _map_cohere_usage(u: CohereUsage, provider: str, provider_url: str, model: str) -> usage.RequestUsage:
    """Map usage shared by chat responses and message-end stream events."""
    details: dict[str, int] = {}
    if billed_units := u.billed_units:
        for key, value in (
            ('input_tokens', billed_units.input_tokens),
            ('output_tokens', billed_units.output_tokens),
            ('search_units', billed_units.search_units),
            ('classifications', billed_units.classifications),
        ):
            if value:
                details[key] = int(value)

    usage_data: dict[str, object] = u.model_dump(exclude_none=True)
    # Cohere SDK usage counts are typed as floats, while genai-prices extracts integer token fields.
    if _is_str_dict(tokens := usage_data.get('tokens')):
        for key in ('input_tokens', 'output_tokens'):
            if isinstance(value := tokens.get(key), int | float):
                tokens[key] = int(value)
    if isinstance(cached_tokens := usage_data.get('cached_tokens'), int | float):
        usage_data['cached_tokens'] = int(cached_tokens)

    if not tokens and not cached_tokens:
        return usage.RequestUsage(details=details)

    return usage.RequestUsage.extract(
        dict(model=model, usage=usage_data),
        provider=provider,
        provider_url=provider_url,
        provider_fallback='cohere',
        api_flavor='tokens',
        details=details or None,
    )


@dataclass
class CohereStreamedResponse(StreamedResponse):
    """Implementation of `StreamedResponse` for Cohere models."""

    model_request_parameters: ModelRequestParameters
    _model_name: CohereModelName
    _provider_name: str
    _provider_url: str
    _response: _PeekableAsyncStream[V2ChatStreamResponse, AsyncIterator[V2ChatStreamResponse]]
    _timestamp: datetime = field(default_factory=_now_utc)
    _usage_received: bool | None = field(default=False, init=False)

    async def close_stream(self) -> None:
        await self._response.aclose()

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        with _map_api_errors(self._model_name):
            async for event in self._response:
                for part_event in self._map_event(event):
                    yield part_event

    def _map_event(self, event: V2ChatStreamResponse) -> Iterator[ModelResponseStreamEvent]:
        match event:
            case MessageStartV2ChatStreamResponse():
                # The SDK can parse the terminal [DONE] sentinel as a message-start with an empty ID.
                if event.id:
                    self.provider_response_id = event.id
            case ContentDeltaV2ChatStreamResponse():
                yield from self._handle_content_delta(event)
            case ToolPlanDeltaV2ChatStreamResponse():
                if event.delta and event.delta.message and (tool_plan := event.delta.message.tool_plan):
                    yield from self._parts_manager.handle_thinking_delta(
                        vendor_part_id=_TOOL_PLAN_VENDOR_PART_ID,
                        content=tool_plan,
                        provider_name=self._provider_name,
                        provider_details={'tool_plan': True},
                    )
            case ToolCallStartV2ChatStreamResponse() | ToolCallDeltaV2ChatStreamResponse():
                yield from self._handle_tool_call(event)
            case MessageEndV2ChatStreamResponse():
                if event.delta:
                    if raw_finish_reason := event.delta.finish_reason:
                        self.finish_reason, self.provider_details = _map_finish_reason(raw_finish_reason)
                    if event.delta.usage:
                        self._add_usage(
                            _map_cohere_usage(
                                event.delta.usage, self._provider_name, self._provider_url, self._model_name
                            ),
                            reported=True,
                        )
            case _:
                pass

    def _handle_content_delta(self, event: ContentDeltaV2ChatStreamResponse) -> Iterator[ModelResponseStreamEvent]:
        if event.delta and event.delta.message and event.delta.message.content:
            content = event.delta.message.content
            if thinking := content.thinking:
                yield from self._parts_manager.handle_thinking_delta(
                    vendor_part_id=('thinking', event.index), content=thinking
                )
            elif text := content.text:
                yield from self._parts_manager.handle_text_delta(vendor_part_id=('text', event.index), content=text)

    def _handle_tool_call(
        self, event: ToolCallStartV2ChatStreamResponse | ToolCallDeltaV2ChatStreamResponse
    ) -> Iterator[ModelResponseStreamEvent]:
        if event.index is not None and event.delta and event.delta.message and event.delta.message.tool_calls:
            tool_call = event.delta.message.tool_calls
            if isinstance(tool_call, ToolCallV2):
                tool_name = tool_call.function.name if tool_call.function else None
                tool_call_id = tool_call.id
                args = None
            else:
                tool_name = None
                tool_call_id = None
                args = tool_call.function.arguments if tool_call.function else None
            part_event = self._parts_manager.handle_tool_call_delta(
                vendor_part_id=('tool', event.index), tool_name=tool_name, tool_call_id=tool_call_id, args=args
            )
            if part_event is not None:
                yield part_event

    @property
    def model_name(self) -> CohereModelName:
        """Get the model name of the response."""
        return self._model_name

    @property
    def provider_name(self) -> str:
        """Get the provider name."""
        return self._provider_name

    @property
    def provider_url(self) -> str:
        """Get the provider URL."""
        return self._provider_url

    @property
    def timestamp(self) -> datetime:
        """Get the timestamp of the response."""
        return self._timestamp
