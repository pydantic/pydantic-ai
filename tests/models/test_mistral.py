from __future__ import annotations as _annotations

import json
import re
import warnings
from collections.abc import AsyncIterable, AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from functools import cached_property
from typing import Any, Literal, NotRequired, cast
from unittest.mock import AsyncMock, patch

import httpx
import httpx2
import pytest
from cassetter import Cassette
from pydantic import BaseModel
from typing_extensions import TypedDict

from pydantic_ai import (
    AgentStreamEvent,
    BinaryContent,
    DocumentUrl,
    FinalResultEvent,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    RetryInfo,
    RunContext,
    StructuredDict,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolCallPartDelta,
    ToolOutput,
    ToolReturnPart,
    UploadedFile,
    UseEnumMemberDocstrings,
    UserPromptPart,
    VideoUrl,
)
from pydantic_ai.agent import Agent
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelConnectionError,
    ModelEmptyResponseError,
    ModelHTTPError,
    ModelRateLimitError,
    ModelRetry,
    ModelTimeoutError,
    PydanticAIDeprecationWarning,
    TransportPhase,
    UnexpectedModelBehavior,
)
from pydantic_ai.messages import BinaryImage
from pydantic_ai.models import ModelRequestParameters, ToolDefinition, get_user_agent
from pydantic_ai.settings import ModelSettings, ThinkingLevel
from pydantic_ai.usage import RequestUsage, RunUsage

from .._inline_snapshot import snapshot
from ..cassette_utils import request_json
from ..conftest import (
    IsDatetime,
    IsInstance,
    IsNow,
    IsStr,
    RequestCapture,
    raise_if_exception,
    try_import,
)
from .mock_async_stream import MockAsyncStream

with try_import() as imports_successful:
    from mistralai.client import VERSION as MISTRAL_SDK_VERSION, Mistral
    from mistralai.client.errors import HTTPValidationError, ResponseValidationError, SDKError
    from mistralai.client.models import (
        AssistantMessage as MistralAssistantMessage,
        ChatCompletionChoice as MistralChatCompletionChoice,
        ChatCompletionResponse as MistralChatCompletionResponse,
        CompletionChunk as MistralCompletionChunk,
        CompletionEvent as MistralCompletionEvent,
        CompletionResponseStreamChoice as MistralCompletionResponseStreamChoice,
        CompletionResponseStreamChoiceFinishReason as MistralCompletionResponseStreamChoiceFinishReason,
        ContentChunk as MistralContentChunk,
        DeltaMessage as MistralDeltaMessage,
        FunctionCall as MistralFunctionCall,
        ImageURL as MistralImageURL,
        ImageURLChunk as MistralImageURLChunk,
        ReferenceChunk as MistralReferenceChunk,
        TextChunk,
        TextChunk as MistralTextChunk,
        ToolCall as MistralToolCall,
        UsageInfo as MistralUsageInfo,
        UserMessage,
    )
    from mistralai.client.types.basemodel import Unset as MistralUnset

    from pydantic_ai.models import mistral as mistral_module
    from pydantic_ai.models.mistral import (
        MistralModel,
        MistralModelSettings,
        _map_content,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.profiles import ModelProfile, merge_profile
    from pydantic_ai.profiles.mistral import MistralModelProfile, MistralReasoningEffort
    from pydantic_ai.providers.mistral import MistralProvider
    from pydantic_ai.providers.openai import OpenAIProvider

    MockChatCompletion = MistralChatCompletionResponse | Exception
    MockCompletionEvent = MistralCompletionEvent | Exception

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='mistral or openai not installed'),
]


def test_mistral_hidden_tools_stay_off_the_wire():
    """Guard Mistral's single-line switch from `tool_defs` to `declared_tool_defs`."""
    model = MistralModel('mistral-small-latest', provider=MistralProvider(api_key='foobar'))
    hidden = ToolDefinition(
        name='process_refund',
        description='Process a refund.',
        parameters_json_schema={'type': 'object', 'properties': {}},
        defer_loading=True,
        capability_id='refunds',
    )
    visible = ToolDefinition(name='visible')

    _, prepared = model.prepare_request(None, ModelRequestParameters(function_tools=[hidden, visible]))
    assert prepared.tool_visibility == {'process_refund': 'withheld', 'visible': 'visible'}

    tools, _ = model._get_tool_choice(prepared, {})  # pyright: ignore[reportPrivateUsage]
    assert tools is not None
    assert [tool.function.name for tool in tools] == ['visible']


@dataclass
class MockSdkConfiguration:
    def get_server_details(self) -> tuple[str, ...]:
        return ('https://api.mistral.ai',)


@dataclass
class MockMistralAI:
    completions: MockChatCompletion | Sequence[MockChatCompletion] | None = None
    stream: Sequence[MockCompletionEvent] | Sequence[Sequence[MockCompletionEvent]] | None = None
    index: int = 0
    chat_completion_kwargs: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])

    @cached_property
    def sdk_configuration(self) -> MockSdkConfiguration:
        return MockSdkConfiguration()

    @cached_property
    def chat(self) -> Any:
        if self.stream:
            return type(
                'Chat',
                (),
                {'stream_async': self.chat_completions_create, 'complete_async': self.chat_completions_create},
            )
        else:
            return type('Chat', (), {'complete_async': self.chat_completions_create})

    @classmethod
    def create_mock(cls, completions: MockChatCompletion | Sequence[MockChatCompletion]) -> Mistral:
        return cast(Mistral, cls(completions=completions))

    @classmethod
    def create_stream_mock(
        cls, completions_streams: Sequence[MockCompletionEvent] | Sequence[Sequence[MockCompletionEvent]]
    ) -> Mistral:
        return cast(Mistral, cls(stream=completions_streams))

    async def chat_completions_create(  # pragma: lax no cover
        self, *_args: Any, stream: bool = False, **kwargs: Any
    ) -> MistralChatCompletionResponse | MockAsyncStream[MockCompletionEvent]:
        self.chat_completion_kwargs.append(kwargs)
        if stream or self.stream:
            assert self.stream is not None, 'you can only use `stream=True` if `stream` is provided'
            if isinstance(self.stream[0], list):
                response = MockAsyncStream(iter(cast(list[MockCompletionEvent], self.stream[self.index])))
            else:
                response = MockAsyncStream(iter(cast(list[MockCompletionEvent], self.stream)))
        else:
            assert self.completions is not None, 'you can only use `stream=False` if `completions` are provided'
            if isinstance(self.completions, Sequence):
                raise_if_exception(self.completions[self.index])
                response = cast(MistralChatCompletionResponse, self.completions[self.index])
            else:
                raise_if_exception(self.completions)
                response = cast(MistralChatCompletionResponse, self.completions)
        self.index += 1
        return response


async def test_tool_call_args_sent_as_canonical_json_string(allow_model_requests: None):
    """String and dict args for the same call go on the wire as the same compact JSON string.

    Mistral returns arguments with whitespace (`{"city": "Paris"}`), while a history loaded back from a UI
    protocol or storage may hold the same call's args as a dict. Sending both as one string keeps the request
    bytes, and the prompt cache, stable across that round trip.

    Malformed args are sent wrapped in `INVALID_JSON`, not verbatim.
    Regression test for https://github.com/pydantic/pydantic-ai/issues/7101.
    """

    def history(args: str | dict[str, Any]) -> list[ModelMessage]:
        return [
            ModelRequest(parts=[UserPromptPart('What is the weather in Paris?')]),
            ModelResponse(parts=[ToolCallPart('get_weather', args, tool_call_id='call_1')]),
            ModelRequest(parts=[ToolReturnPart('get_weather', 'sunny', tool_call_id='call_1')]),
        ]

    sent: list[Any] = []
    for args in ('{"city": "Paris", "days": 2}', {'city': 'Paris', 'days': 2}, '{"city": "Paris"'):
        mock_client = MockMistralAI.create_mock(completion_message(MistralAssistantMessage(content='OK')))
        model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
        await Agent(model).run(message_history=history(args))
        assistant = cast(MockMistralAI, mock_client).chat_completion_kwargs[0]['messages'][1]
        sent.append(assistant.tool_calls[0].function.arguments)

    assert sent == snapshot(
        [
            '{"city":"Paris","days":2}',
            '{"city":"Paris","days":2}',
            '{"INVALID_JSON":"{\\"city\\": \\"Paris\\""}',
        ]
    )


def completion_message(
    message: MistralAssistantMessage, *, usage: MistralUsageInfo | None = None, with_created: bool = True
) -> MistralChatCompletionResponse:
    return MistralChatCompletionResponse(
        id='123',
        choices=[MistralChatCompletionChoice(finish_reason='stop', index=0, message=message)],
        created=1704067200 if with_created else 0,  # 2024-01-01
        model='mistral-large-123',
        object='chat.completion',
        usage=usage or MistralUsageInfo(prompt_tokens=1, completion_tokens=1, total_tokens=1),
    )


def chunk(
    delta: list[MistralDeltaMessage],
    finish_reason: MistralCompletionResponseStreamChoiceFinishReason | None = None,
    with_created: bool = True,
) -> MistralCompletionEvent:
    return MistralCompletionEvent(
        data=MistralCompletionChunk(
            id='x',
            choices=[
                MistralCompletionResponseStreamChoice(index=index, delta=delta, finish_reason=finish_reason)
                for index, delta in enumerate(delta)
            ],
            created=1704067200 if with_created else 0,  # 2024-01-01
            model='gpt-4',
            object='chat.completion.chunk',
            usage=MistralUsageInfo(prompt_tokens=1, completion_tokens=1, total_tokens=1),
        )
    )


def text_chunk(
    text: str, finish_reason: MistralCompletionResponseStreamChoiceFinishReason | None = None
) -> MistralCompletionEvent:
    return chunk([MistralDeltaMessage(content=text, role='assistant')], finish_reason=finish_reason)


def text_chunkk(
    text: str, finish_reason: MistralCompletionResponseStreamChoiceFinishReason | None = None
) -> MistralCompletionEvent:
    return chunk(
        [MistralDeltaMessage(content=[MistralTextChunk(text=text)], role='assistant')], finish_reason=finish_reason
    )


def func_chunk(
    tool_calls: list[MistralToolCall], finish_reason: MistralCompletionResponseStreamChoiceFinishReason | None = None
) -> MistralCompletionEvent:
    return chunk([MistralDeltaMessage(tool_calls=tool_calls, role='assistant')], finish_reason=finish_reason)


#####################
## Init
#####################


def test_init():
    provider = MistralProvider(api_key='foobar')
    m = MistralModel('mistral-large-latest', provider=provider)
    assert m.client is provider.client
    assert m.model_name == 'mistral-large-latest'
    assert m.base_url == 'https://api.mistral.ai'


def test_json_mode_schema_prompt_is_deprecated():
    """`json_mode_schema_prompt` has no effect, so passing it warns and leaving it out doesn't.

    A unit test: the warning fires when the model is built, before any request a cassette could record.
    """
    provider = MistralProvider(api_key='foobar')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        MistralModel('mistral-small-latest', provider=provider)

    with pytest.warns(
        PydanticAIDeprecationWarning,
        match=r'`json_mode_schema_prompt` is deprecated and will be removed in v3, as it has no effect\. Set the '
        r'instructions for prompted output with `PromptedOutput\(template=\.\.\.\)` or the model profile setting '
        r'`prompted_output_template`\.',
    ) as record:
        MistralModel('mistral-small-latest', provider=provider, json_mode_schema_prompt='{schema}')
    assert record[0].filename == __file__


def test_json_mode_schema_prompt_attribute_is_deprecated():
    """The `json_mode_schema_prompt` attribute keeps its value until v3, and warns on every read and write.

    A unit test: reading and setting an attribute sends no request a cassette could record.
    """
    provider = MistralProvider(api_key='foobar')
    m = MistralModel('mistral-small-latest', provider=provider)
    deprecation = r'`json_mode_schema_prompt` is deprecated and will be removed in v3, as it has no effect\.'

    with pytest.warns(PydanticAIDeprecationWarning, match=deprecation):
        assert m.json_mode_schema_prompt == 'Answer in JSON Object, respect the format:\n```\n{schema}\n```\n'  # pyright: ignore[reportDeprecated]
    with pytest.warns(PydanticAIDeprecationWarning, match=deprecation):
        m.json_mode_schema_prompt = 'JSON: {schema}'  # pyright: ignore[reportDeprecated]
    with pytest.warns(PydanticAIDeprecationWarning, match=deprecation):
        assert m.json_mode_schema_prompt == 'JSON: {schema}'  # pyright: ignore[reportDeprecated]


def test_json_type_mappings_are_deprecated_and_keep_their_values():
    """`VALID_JSON_TYPE_MAPPING` and `SIMPLE_JSON_TYPE_MAPPING` keep their values until v3, and warn when read.

    A unit test: reading a module attribute sends no request a cassette could record.
    """
    with pytest.warns(
        PydanticAIDeprecationWarning,
        match=r'`VALID_JSON_TYPE_MAPPING` is deprecated and will be removed in v3, as Pydantic AI no longer uses it\. '
        r'Define your own mapping if you need one\.',
    ):
        valid_json_type_mapping = mistral_module.VALID_JSON_TYPE_MAPPING
    assert valid_json_type_mapping == {
        'string': str,
        'integer': int,
        'number': float,
        'boolean': bool,
        'array': list,
        'object': dict,
        'null': type(None),
    }
    with pytest.warns(
        PydanticAIDeprecationWarning,
        match=r'`SIMPLE_JSON_TYPE_MAPPING` is deprecated and will be removed in v3, as Pydantic AI no longer uses it\. '
        r'Define your own mapping if you need one\.',
    ):
        simple_json_type_mapping = mistral_module.SIMPLE_JSON_TYPE_MAPPING
    assert simple_json_type_mapping == snapshot(
        {'string': 'str', 'integer': 'int', 'number': 'float', 'boolean': 'bool', 'array': 'list', 'null': 'None'}
    )
    with pytest.raises(AttributeError, match="has no attribute 'Missing'"):
        mistral_module.Missing


#####################
## Completion
#####################


async def test_multiple_completions(allow_model_requests: None):
    completions = [
        # First completion: created is "now" (simulate IsNow)
        completion_message(
            MistralAssistantMessage(content='world'),
            usage=MistralUsageInfo(prompt_tokens=1, completion_tokens=1, total_tokens=1),
            with_created=False,
        ),
        # Second completion: created is fixed 2024-01-01 00:00:00 UTC
        completion_message(MistralAssistantMessage(content='hello again')),
    ]
    mock_client = MockMistralAI.create_mock(completions)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model=model)

    result = await agent.run('hello')

    assert result.output == 'world'
    assert result.usage.input_tokens == 1
    assert result.usage.output_tokens == 1

    result = await agent.run('hello again', message_history=result.new_messages())
    assert result.output == 'hello again'
    assert result.usage.input_tokens == 1
    assert result.usage.output_tokens == 1
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='world')],
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={'finish_reason': 'stop'},
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='hello again', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='hello again')],
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_three_completions(allow_model_requests: None):
    completions = [
        completion_message(
            MistralAssistantMessage(content='world'),
            usage=MistralUsageInfo(prompt_tokens=1, completion_tokens=1, total_tokens=1),
        ),
        completion_message(MistralAssistantMessage(content='hello again')),
        completion_message(MistralAssistantMessage(content='final message')),
    ]
    mock_client = MockMistralAI.create_mock(completions)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model=model)

    result = await agent.run('hello')

    assert result.output == 'world'
    assert result.usage.input_tokens == 1
    assert result.usage.output_tokens == 1

    result = await agent.run('hello again', message_history=result.all_messages())
    assert result.output == 'hello again'
    assert result.usage.input_tokens == 1
    assert result.usage.output_tokens == 1

    result = await agent.run('final message', message_history=result.all_messages())
    assert result.output == 'final message'
    assert result.usage.input_tokens == 1
    assert result.usage.output_tokens == 1
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='world')],
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='hello again', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='hello again')],
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='final message', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='final message')],
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_usage_with_cached_tokens(allow_model_requests: None):
    # Mistral reports prompt-cache hits nested under `prompt_tokens_details.cached_tokens`,
    # which genai-prices maps to the first-class `cache_read_tokens` field.
    # https://docs.mistral.ai/studio-api/conversations/advanced/prompt-caching
    usage = MistralUsageInfo.model_validate(
        {
            'prompt_tokens': 1013,
            'completion_tokens': 30,
            'total_tokens': 1043,
            'prompt_tokens_details': {'cached_tokens': 1008},
        }
    )
    completion = completion_message(MistralAssistantMessage(content='world'), usage=usage)
    mock_client = MockMistralAI.create_mock(completion)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model=model)

    result = await agent.run('hello')

    assert result.usage == snapshot(RunUsage(input_tokens=1013, cache_read_tokens=1008, output_tokens=30, requests=1))


@pytest.mark.vcr()
async def test_mistral_history_uses_prompt_cache(allow_model_requests: None, mistral_api_key: str, vcr: Cassette):
    instructions = ' '.join(['Retain this instruction prefix for the entire conversation.'] * 24)
    settings = MistralModelSettings(mistral_prompt_cache_key='pydantic-ai-test-mistral-history-cache')
    agent = Agent(
        MistralModel('mistral-large-latest', provider=MistralProvider(api_key=mistral_api_key)),
        instructions=instructions,
    )

    first = await agent.run('Reply with exactly: cache probe one.', model_settings=settings)
    second = await agent.run(
        'Reply with exactly: cache probe two.',
        message_history=first.all_messages(),
        model_settings=settings,
    )

    second_request = request_json(vcr.requests[1])
    assert second_request['messages'][2]['content'] == [{'text': first.output, 'type': 'text'}]
    assert second.usage.cache_read_tokens >= 64


#####################
## Completion Stream
#####################


async def test_stream_text(allow_model_requests: None):
    stream = [
        text_chunk('hello '),
        text_chunk('world '),
        text_chunk('welcome '),
        text_chunkk('mistral'),
        chunk([]),
    ]
    mock_client = MockMistralAI.create_stream_mock(stream)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model=model)

    async with agent.run_stream('') as result:
        assert not result.is_complete
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(
            ['hello ', 'hello world ', 'hello world welcome ', 'hello world welcome mistral']
        )
        assert result.is_complete
        assert result.usage.input_tokens == 5
        assert result.usage.output_tokens == 5


@pytest.mark.parametrize('with_tool', [False, True])
async def test_stream_forwards_model_settings(allow_model_requests: None, with_tool: bool):
    """The mock captures request fields that VCR matching does not compare."""
    stream = [text_chunk('hello'), chunk([])]
    mock_client = MockMistralAI.create_stream_mock(stream)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(
        model,
        model_settings=MistralModelSettings(
            temperature=0.0,
            top_p=1.0,
            max_tokens=100,
            timeout=2.5,
            seed=42,
            presence_penalty=0.3,
            frequency_penalty=0.1,
            stop_sequences=['STOP'],
        ),
    )

    if with_tool:

        @agent.tool_plain
        def echo(value: str) -> str:
            return value  # pragma: no cover

    async with agent.run_stream('hello') as result:
        await result.get_output()

    kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
    assert {
        'temperature': kwargs['temperature'],
        'top_p': kwargs['top_p'],
        'max_tokens': kwargs['max_tokens'],
        'timeout_ms': kwargs['timeout_ms'],
        'random_seed': kwargs['random_seed'],
        'presence_penalty': kwargs['presence_penalty'],
        'frequency_penalty': kwargs['frequency_penalty'],
        'stop': kwargs['stop'],
    } == snapshot(
        {
            'temperature': 0.0,
            'top_p': 1.0,
            'max_tokens': 100,
            'timeout_ms': 2500,
            'random_seed': 42,
            'presence_penalty': 0.3,
            'frequency_penalty': 0.1,
            'stop': ['STOP'],
        }
    )
    if with_tool:
        assert len(kwargs['tools']) == 1
        assert kwargs['tool_choice'] == 'auto'
    else:
        assert isinstance(kwargs['tools'], MistralUnset)
        assert kwargs['tool_choice'] is None


@pytest.mark.parametrize('with_tool', [False, True])
async def test_stream_preserves_unset_model_settings(allow_model_requests: None, with_tool: bool):
    """Consolidating request paths must not add defaults to no-tool requests."""
    stream = [text_chunk('hello'), chunk([])]
    mock_client = MockMistralAI.create_stream_mock(stream)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model)

    if with_tool:

        @agent.tool_plain
        def echo(value: str) -> str:
            return value  # pragma: no cover

    async with agent.run_stream('hello') as result:
        await result.get_output()

    kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
    if with_tool:
        assert kwargs['top_p'] == 1
        assert kwargs['n'] == 1
    else:
        assert kwargs['top_p'] is None
        assert isinstance(kwargs['n'], MistralUnset)
    assert isinstance(kwargs['temperature'], MistralUnset)
    assert isinstance(kwargs['max_tokens'], MistralUnset)
    assert isinstance(kwargs['random_seed'], MistralUnset)


async def test_stream_usage_with_cached_tokens(allow_model_requests: None):
    stream = [
        MistralCompletionEvent(
            data=MistralCompletionChunk(
                id='x',
                choices=[
                    MistralCompletionResponseStreamChoice(
                        index=0,
                        delta=MistralDeltaMessage(content='world', role='assistant'),
                        finish_reason='stop',
                    )
                ],
                created=1704067200,
                model='mistral-large-latest',
                object='chat.completion.chunk',
                usage=MistralUsageInfo.model_validate(
                    {
                        'prompt_tokens': 1013,
                        'completion_tokens': 30,
                        'total_tokens': 1043,
                        'prompt_tokens_details': {'cached_tokens': 1008},
                    }
                ),
            )
        ),
    ]
    mock_client = MockMistralAI.create_stream_mock(stream)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model=model)

    async with agent.run_stream('') as result:
        async for _ in result.stream_text(debounce_by=None):
            pass

    # `prompt_tokens_details.cached_tokens` is surfaced as first-class `cache_read_tokens`.
    assert result.usage == snapshot(
        RunUsage(input_tokens=1013, cache_read_tokens=1008, output_tokens=30, requests=1, cost=Decimal('0.002206'))
    )


async def test_stream_text_finish_reason(allow_model_requests: None):
    stream = [
        text_chunk('hello '),
        text_chunkk('world'),
        text_chunk('.', finish_reason='stop'),
    ]
    mock_client = MockMistralAI.create_stream_mock(stream)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model=model)

    async with agent.run_stream('') as result:
        assert not result.is_complete
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(
            ['hello ', 'hello world', 'hello world.']
        )
        assert result.is_complete


async def test_no_delta(allow_model_requests: None):
    stream = [
        chunk([], with_created=False),
        text_chunk('hello '),
        text_chunk('world'),
    ]
    mock_client = MockMistralAI.create_stream_mock(stream)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model=model)

    async with agent.run_stream('') as result:
        assert not result.is_complete
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(['hello ', 'hello world'])
        assert result.is_complete
        assert result.usage.input_tokens == 3
        assert result.usage.output_tokens == 3


#####################
## Completion Model Structured
#####################


async def test_request_native_with_arguments_dict_response(allow_model_requests: None):
    class CityLocation(BaseModel):
        city: str
        country: str

    completion = completion_message(
        MistralAssistantMessage(
            content=None,
            role='assistant',
            tool_calls=[
                MistralToolCall(
                    id='123',
                    function=MistralFunctionCall(arguments={'city': 'paris', 'country': 'france'}, name='final_result'),
                    type='function',
                )
            ],
        ),
        usage=MistralUsageInfo(prompt_tokens=1, completion_tokens=2, total_tokens=3),
    )
    mock_client = MockMistralAI.create_mock(completion)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model=model, output_type=CityLocation)

    result = await agent.run('User prompt value')

    assert result.output == CityLocation(city='paris', country='france')
    assert result.usage.input_tokens == 1
    assert result.usage.output_tokens == 2
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='User prompt value', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args={'city': 'paris', 'country': 'france'},
                        tool_call_id='123',
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=1, output_tokens=2),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id='123',
                        tool_kind='output',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_request_native_with_arguments_str_response(allow_model_requests: None):
    class CityLocation(BaseModel):
        city: str
        country: str

    completion = completion_message(
        MistralAssistantMessage(
            content=None,
            role='assistant',
            tool_calls=[
                MistralToolCall(
                    id='123',
                    function=MistralFunctionCall(
                        arguments='{"city": "paris", "country": "france"}', name='final_result'
                    ),
                    type='function',
                )
            ],
        )
    )
    mock_client = MockMistralAI.create_mock(completion)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model=model, output_type=CityLocation)

    result = await agent.run('User prompt value')

    assert result.output == CityLocation(city='paris', country='france')
    assert result.usage.input_tokens == 1
    assert result.usage.output_tokens == 1
    assert result.usage.details == {}
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='User prompt value', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"city": "paris", "country": "france"}',
                        tool_call_id='123',
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id='123',
                        tool_kind='output',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_request_output_type_with_arguments_str_response(allow_model_requests: None):
    completion = completion_message(
        MistralAssistantMessage(
            content=None,
            role='assistant',
            tool_calls=[
                MistralToolCall(
                    id='123',
                    function=MistralFunctionCall(arguments='{"response": 42}', name='final_result'),
                    type='function',
                )
            ],
        )
    )
    mock_client = MockMistralAI.create_mock(completion)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model=model, output_type=int, instructions='System prompt value')

    result = await agent.run('User prompt value')

    assert result.output == 42
    assert result.usage.input_tokens == 1
    assert result.usage.output_tokens == 1
    assert result.usage.details == {}
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='User prompt value', timestamp=IsNow(tz=UTC)),
                ],
                instructions='System prompt value',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result', args='{"response": 42}', tool_call_id='123', tool_kind='output'
                    )
                ],
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id='123',
                        tool_kind='output',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


#####################
## Completion Model Structured Stream (JSON Mode)
#####################


async def test_stream_structured_with_all_type(allow_model_requests: None):
    class MyTypedDict(TypedDict, total=False):
        first: str
        second: int
        bool_value: bool
        nullable_value: int | None
        array_value: list[str]
        dict_value: dict[str, Any]
        dict_int_value: dict[str, int]
        dict_str_value: dict[int, str]

    stream = [
        text_chunk('{'),
        text_chunk('"first": "One'),
        text_chunk(
            '", "second": 2',
        ),
        text_chunk(
            ', "bool_value": true',
        ),
        text_chunk(
            ', "nullable_value": null',
        ),
        text_chunk(
            ', "array_value": ["A", "B", "C"]',
        ),
        text_chunk(
            ', "dict_value": {"A": "A", "B":"B"}',
        ),
        text_chunk(
            ', "dict_int_value": {"A": 1, "B":2}',
        ),
        text_chunk('}'),
        chunk([]),
    ]

    mock_client = MockMistralAI.create_stream_mock(stream)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model, output_type=MyTypedDict)

    async with agent.run_stream('User prompt value') as result:
        assert not result.is_complete
        v = [dict(c) async for c in result.stream_output(debounce_by=None)]
        assert v == snapshot(
            [
                {
                    'first': 'One',
                    'second': 2,
                    'bool_value': True,
                    'nullable_value': None,
                    'array_value': ['A', 'B', 'C'],
                    'dict_value': {'A': 'A', 'B': 'B'},
                    'dict_int_value': {'A': 1, 'B': 2},
                }
            ]
        )
        assert result.is_complete
        assert result.usage.input_tokens == 10
        assert result.usage.output_tokens == 10

        # double check usage matches stream count
        assert result.usage.output_tokens == len(stream)


@pytest.mark.parametrize(
    'chunks',
    [
        pytest.param(['Paris is', ' lovely.'], id='prose'),
        pytest.param(['42'], id='non_object_json'),
        pytest.param(['{"city": "Par', 'is", "country": "France"}'], id='output_tool_json'),
    ],
)
async def test_stream_text_allowed_content_is_text(allow_model_requests: None, chunks: list[str]):
    """With text output allowed, streamed content is the text answer, even where it parses as an output tool's JSON.

    `agent.run` returns the same text for the same content, since `MistralModel` maps content to a `TextPart`.
    A mock stream, since a live model offered output tools doesn't reliably answer with these exact contents instead of
    calling a tool.
    """

    class CityLocation(BaseModel):
        city: str
        country: str

    content = ''.join(chunks)
    stream_client = MockMistralAI.create_stream_mock(
        [text_chunk(text) for text in chunks[:-1]] + [text_chunk(chunks[-1], finish_reason='stop')]
    )
    agent = Agent(
        MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=stream_client)),
        output_type=[str, CityLocation],
    )

    async with agent.run_stream('User prompt value') as result:
        assert await result.get_output() == content
    assert result.response.parts == [TextPart(content=content)]

    run_client = MockMistralAI.create_mock(completion_message(MistralAssistantMessage(content=content)))
    run_model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=run_client))
    assert (await agent.run('User prompt value', model=run_model)).output == content


async def test_stream_structured_output_tool_call(allow_model_requests: None):
    """An output tool call streamed in fragments streams as that call, whatever the output tools.

    Pins each event, the response after it, the final parts and the output. A mock stream, since a live model doesn't
    reliably split the arguments at these chunks.
    """

    class CityLocation(BaseModel):
        city: str
        country: str

    fragments = [('c1', 'final_result', '{"city": "Paris", "coun'), ('null', '', 'try": "Fr'), ('null', '', 'ance"}')]
    mock_client = MockMistralAI.create_stream_mock(
        [
            func_chunk(
                [MistralToolCall(index=0, id=call_id, function=MistralFunctionCall(name=name, arguments=arguments))],
                finish_reason='tool_calls' if n == len(fragments) - 1 else None,
            )
            for n, (call_id, name, arguments) in enumerate(fragments)
        ]
    )
    agent = Agent(
        MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client)),
        output_type=CityLocation,
    )

    steps: list[tuple[AgentStreamEvent, ModelResponse]] = []
    async with agent.iter('User prompt value') as run:
        async for node in run:
            if Agent.is_model_request_node(node):
                async with node.stream(run.ctx) as stream:
                    async for event in stream:
                        steps.append((event, stream.response))

    assert run.result is not None
    assert run.result.output == CityLocation(city='Paris', country='France')
    assert steps == snapshot(
        [
            (
                PartStartEvent(
                    index=0,
                    part=ToolCallPart(
                        tool_name='final_result', args='{"city": "Paris", "coun', tool_call_id='c1', tool_kind='output'
                    ),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='final_result',
                            args='{"city": "Paris", "coun',
                            tool_call_id='c1',
                            tool_kind='output',
                        )
                    ],
                    usage=RequestUsage(output_tokens=1, input_tokens=1),
                    model_name='gpt-4',
                    model_id='mistral:mistral-large-latest',
                    timestamp=IsDatetime(),
                    provider_name='mistral',
                    provider_url='https://api.mistral.ai',
                    provider_details={'timestamp': IsDatetime()},
                    provider_response_id='x',
                    state='incomplete',
                ),
            ),
            (
                FinalResultEvent(tool_name='final_result', tool_call_id='c1'),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='final_result',
                            args='{"city": "Paris", "coun',
                            tool_call_id='c1',
                            tool_kind='output',
                        )
                    ],
                    usage=RequestUsage(output_tokens=1, input_tokens=1),
                    model_name='gpt-4',
                    model_id='mistral:mistral-large-latest',
                    timestamp=IsDatetime(),
                    provider_name='mistral',
                    provider_url='https://api.mistral.ai',
                    provider_details={'timestamp': IsDatetime()},
                    provider_response_id='x',
                    state='incomplete',
                ),
            ),
            (
                PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta='try": "Fr', tool_call_id='c1')),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='final_result',
                            args='{"city": "Paris", "country": "Fr',
                            tool_call_id='c1',
                            tool_kind='output',
                        )
                    ],
                    usage=RequestUsage(output_tokens=2, input_tokens=2),
                    model_name='gpt-4',
                    model_id='mistral:mistral-large-latest',
                    timestamp=IsDatetime(),
                    provider_name='mistral',
                    provider_url='https://api.mistral.ai',
                    provider_details={'timestamp': IsDatetime()},
                    provider_response_id='x',
                    state='incomplete',
                ),
            ),
            (
                PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta='ance"}', tool_call_id='c1')),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='final_result',
                            args='{"city": "Paris", "country": "France"}',
                            tool_call_id='c1',
                            tool_kind='output',
                        )
                    ],
                    usage=RequestUsage(output_tokens=3, input_tokens=3),
                    model_name='gpt-4',
                    model_id='mistral:mistral-large-latest',
                    timestamp=IsDatetime(),
                    provider_name='mistral',
                    provider_url='https://api.mistral.ai',
                    provider_details={'timestamp': IsDatetime(), 'finish_reason': 'tool_calls'},
                    provider_response_id='x',
                    finish_reason='tool_call',
                    state='incomplete',
                ),
            ),
            (
                PartEndEvent(
                    index=0,
                    part=ToolCallPart(
                        tool_name='final_result',
                        args='{"city": "Paris", "country": "France"}',
                        tool_call_id='c1',
                        tool_kind='output',
                    ),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='final_result',
                            args='{"city": "Paris", "country": "France"}',
                            tool_call_id='c1',
                            tool_kind='output',
                        )
                    ],
                    usage=RequestUsage(output_tokens=3, input_tokens=3),
                    model_name='gpt-4',
                    model_id='mistral:mistral-large-latest',
                    timestamp=IsDatetime(),
                    provider_name='mistral',
                    provider_url='https://api.mistral.ai',
                    provider_details={'timestamp': IsDatetime(), 'finish_reason': 'tool_calls'},
                    provider_response_id='x',
                    finish_reason='tool_call',
                    state='incomplete',
                ),
            ),
        ]
    )
    assert run.result.response.parts == snapshot(
        [
            ToolCallPart(
                tool_name='final_result',
                args='{"city": "Paris", "country": "France"}',
                tool_call_id='c1',
                tool_kind='output',
            )
        ]
    )


@pytest.mark.parametrize(
    'chunks, tool_output, requests',
    [
        pytest.param(['{"city": "Paris", "coun', 'try": "France"}'], False, 1, id='output_json'),
        pytest.param(['Paris is', ' lovely.'], False, 2, id='prose'),
        pytest.param(['{"city": "Paris", "coun', 'try": "France"}'], True, 2, id='tool_output_json'),
    ],
)
async def test_stream_text_not_allowed_content_is_text(
    allow_model_requests: None, chunks: list[str], tool_output: bool, requests: int
):
    """With text output not allowed, streamed content is a `TextPart`, and the run handles it as `agent.run` does.

    A structured `output_type` parses the text as its JSON. `ToolOutput` takes only the tool call, so the run retries, as
    it does on prose, and the model calls the output tool. A mock stream, since the request sends `tool_choice='any'`,
    so a live model doesn't answer with content.
    """

    class CityLocation(BaseModel):
        city: str
        country: str

    content = ''.join(chunks)
    tool_call = MistralToolCall(
        id='c1', function=MistralFunctionCall(name='final_result', arguments='{"city": "Paris", "country": "France"}')
    )
    agent = Agent(output_type=ToolOutput(CityLocation) if tool_output else CityLocation)

    stream_client = MockMistralAI.create_stream_mock(
        [
            [text_chunk(text) for text in chunks[:-1]] + [text_chunk(chunks[-1], finish_reason='stop')],
            [func_chunk([tool_call], finish_reason='tool_calls')],
        ]
    )
    stream_model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=stream_client))
    async with agent.run_stream('User prompt value', model=stream_model) as result:
        assert await result.get_output() == CityLocation(city='Paris', country='France')
    assert result.all_messages()[1].parts == [TextPart(content=content)]
    assert [kwargs['tool_choice'] for kwargs in get_mock_chat_completion_kwargs(stream_client)] == ['any'] * requests

    run_client = MockMistralAI.create_mock(
        [
            completion_message(MistralAssistantMessage(content=content, role='assistant')),
            completion_message(MistralAssistantMessage(content=None, role='assistant', tool_calls=[tool_call])),
        ]
    )
    run_model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=run_client))
    run_result = await agent.run('User prompt value', model=run_model)
    assert run_result.output == CityLocation(city='Paris', country='France')
    assert run_result.all_messages()[1].parts == [TextPart(content=content)]
    assert [kwargs['tool_choice'] for kwargs in get_mock_chat_completion_kwargs(run_client)] == ['any'] * requests


async def test_stream_result_type_primitif_dict(allow_model_requests: None):
    """This test tests the primitif result with the pydantic ai format model response"""

    class MyTypedDict(TypedDict, total=False):
        first: str
        second: str

    stream = [
        text_chunk('{'),
        text_chunk('"'),
        text_chunk('f'),
        text_chunk('i'),
        text_chunk('r'),
        text_chunk('s'),
        text_chunk('t'),
        text_chunk('"'),
        text_chunk(':'),
        text_chunk(' '),
        text_chunk('"'),
        text_chunk('O'),
        text_chunk('n'),
        text_chunk('e'),
        text_chunk('"'),
        text_chunk(','),
        text_chunk(' '),
        text_chunk('"'),
        text_chunk('s'),
        text_chunk('e'),
        text_chunk('c'),
        text_chunk('o'),
        text_chunk('n'),
        text_chunk('d'),
        text_chunk('"'),
        text_chunk(':'),
        text_chunk(' '),
        text_chunk('"'),
        text_chunk('T'),
        text_chunk('w'),
        text_chunk('o'),
        text_chunk('"'),
        text_chunk('}'),
        chunk([]),
    ]

    mock_client = MockMistralAI.create_stream_mock(stream)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model=model, output_type=MyTypedDict)

    async with agent.run_stream('User prompt value') as result:
        assert not result.is_complete
        v = [c async for c in result.stream_output(debounce_by=None)]
        assert v == snapshot([{'first': 'One', 'second': 'Two'}])
        assert result.is_complete
        assert result.usage.input_tokens == 34
        assert result.usage.output_tokens == 34

        # double check usage matches stream count
        assert result.usage.output_tokens == len(stream)


async def test_stream_result_type_primitif_int(allow_model_requests: None):
    """This test tests the primitif result with the pydantic ai format model response"""

    stream = [
        # {'response':
        text_chunk('{'),
        text_chunk('"resp'),
        text_chunk('onse":'),
        text_chunk('1'),
        text_chunk('}'),
        chunk([]),
    ]

    mock_client = MockMistralAI.create_stream_mock(stream)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model=model, output_type=int)

    async with agent.run_stream('User prompt value') as result:
        assert not result.is_complete
        v = [c async for c in result.stream_output(debounce_by=None)]
        assert v == snapshot([1])
        assert result.is_complete
        assert result.usage.input_tokens == 6
        assert result.usage.output_tokens == 6

        # double check usage matches stream count
        assert result.usage.output_tokens == len(stream)


class _StringField(TypedDict):
    value: str


class _PartialIntField(TypedDict):
    value: int
    label: NotRequired[str]


class _FloatField(TypedDict):
    value: float


@pytest.mark.parametrize(
    'output_type, json_chunks, expected',
    [
        pytest.param(float, ('{"response":20', '}'), 20.0, id='number-accepts-integer'),
        pytest.param(float, ('{"response":1', '.5}'), 1.5, id='number-accepts-decimal-continuation'),
        pytest.param(int, ('{"response":1.0', '}'), 1, id='integer-accepts-zero-fraction'),
        pytest.param(_StringField, ('{"value":"item 1', '2"}'), {'value': 'item 12'}, id='string-ending-in-digit'),
        pytest.param(_StringField, ('{"value":"item \\"1', '2"}'), {'value': 'item "12'}, id='escaped-quote'),
        pytest.param(_StringField, ('{"value":"\\u12', '34"}'), {'value': '\u1234'}, id='incomplete-unicode-escape'),
        pytest.param(
            _PartialIntField, ('{"value":1 ', ',"label":"x"}'), {'value': 1, 'label': 'x'}, id='integer-then-whitespace'
        ),
        pytest.param(_FloatField, ('{"value":1.2', '3}'), {'value': 1.23}, id='float-continuation'),
    ],
)
async def test_stream_result_type_json_content(
    allow_model_requests: None,
    output_type: type[object],
    json_chunks: tuple[str, ...],
    expected: object,
) -> None:
    """Content split inside a token gives the complete value.

    Use mock chunks because a live model cannot reliably emit the exact spellings and boundaries.
    """
    stream = [text_chunk(text) for text in json_chunks[:-1]]
    stream.append(text_chunk(json_chunks[-1], finish_reason='stop'))
    mock_client = MockMistralAI.create_stream_mock(stream)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model=model, output_type=output_type)

    async with agent.run_stream('User prompt value') as result:
        assert await result.get_output() == expected


@pytest.mark.parametrize(
    'output_type, partial_value, valid_value, expected',
    [
        pytest.param(float, '1', '2.5', 2.5, id='number-with-integer-prefix'),
        pytest.param(int, '1.0', '2', 2, id='integer-with-integral-float-prefix'),
    ],
)
async def test_stream_result_type_numeric_json_retries_malformed_continuation(
    allow_model_requests: None,
    output_type: type[int] | type[float],
    partial_value: str,
    valid_value: str,
    expected: int | float,
) -> None:
    """A numeric prefix whose continuation makes the JSON malformed retries, and the next answer is the output.

    A live model cannot reliably reproduce the exact chunk boundary and malformed retry sequence.
    """
    streams = [
        [text_chunk(f'{{"response":{partial_value}'), text_chunk('x}', finish_reason='stop')],
        [text_chunk(f'{{"response":{valid_value}}}', finish_reason='stop')],
    ]
    mock_client = MockMistralAI.create_stream_mock(streams)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model=model, output_type=output_type)

    async with agent.run_stream('User prompt value') as result:
        assert await result.get_output() == expected

    assert len(get_mock_chat_completion_kwargs(mock_client)) == 2


class _StaleIntField(TypedDict):
    value: int


class _DuplicateIntField(TypedDict):
    a: int
    b: str


class _NullableIntField(TypedDict):
    value: int | None


@pytest.mark.parametrize(
    'output_type, json_chunks',
    [
        pytest.param(int, ('{"response":1', '.5}'), id='top-level-int'),
        pytest.param(list[int], ('{"response":[1', '.5]}'), id='array-of-int'),
        pytest.param(_StaleIntField, ('{"value":1', '.5}'), id='object-int-field'),
        pytest.param(_NullableIntField, ('{"value":1', '.5}'), id='nullable-object-int-field'),
        pytest.param(_DuplicateIntField, ('{"a":0,"b":"x","a":1', '.5}'), id='duplicate-key'),
    ],
)
async def test_stream_output_defers_stale_integer_prefix(
    allow_model_requests: None,
    output_type: Any,
    json_chunks: tuple[str, str],
) -> None:
    """Regression test for https://github.com/pydantic/pydantic-ai/issues/6504.

    A live model cannot reliably reproduce the exact numeric spelling and chunk boundary, so this
    uses mocked SDK chunks.

    When a chunk boundary falls inside a number right after an integral prefix (`1`) and the
    completed value is non-integral (`1.5`), the run must not return the prefix `1`, a value the
    model never produced: the invalid `1.5` must reach the output-retry path. As the issue notes, a
    top-level integer, an integer array item, and an integer object field all share this hazard.
    """
    stream = [text_chunk(json_chunks[0]), text_chunk(json_chunks[1], finish_reason='stop')]
    mock_client = MockMistralAI.create_stream_mock(stream)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent: Agent[None, Any] = Agent(model=model, output_type=output_type)

    # `run_stream` exhausts output retries and raises while entering the context manager, so the
    # body never runs.
    with pytest.raises(UnexpectedModelBehavior, match='Exceeded maximum output retries'):
        async with agent.run_stream('User prompt value'):
            pass  # pragma: no cover


async def test_stream_result_type_primitif_array(allow_model_requests: None):
    """This test tests the primitif result with the pydantic ai format model response"""

    stream = [
        # {'response':
        text_chunk('{'),
        text_chunk('"resp'),
        text_chunk('onse":'),
        text_chunk('['),
        text_chunk('"'),
        text_chunk('f'),
        text_chunk('i'),
        text_chunk('r'),
        text_chunk('s'),
        text_chunk('t'),
        text_chunk('"'),
        text_chunk(','),
        text_chunk('"'),
        text_chunk('O'),
        text_chunk('n'),
        text_chunk('e'),
        text_chunk('"'),
        text_chunk(','),
        text_chunk('"'),
        text_chunk('s'),
        text_chunk('e'),
        text_chunk('c'),
        text_chunk('o'),
        text_chunk('n'),
        text_chunk('d'),
        text_chunk('"'),
        text_chunk(','),
        text_chunk('"'),
        text_chunk('T'),
        text_chunk('w'),
        text_chunk('o'),
        text_chunk('"'),
        text_chunk(']'),
        text_chunk('}'),
        chunk([]),
    ]

    mock_client = MockMistralAI.create_stream_mock(stream)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model, output_type=list[str])

    async with agent.run_stream('User prompt value') as result:
        assert not result.is_complete
        v = [c async for c in result.stream_output(debounce_by=None)]
        assert v == snapshot([['first', 'One', 'second', 'Two']])
        assert result.is_complete
        assert result.usage.input_tokens == 35
        assert result.usage.output_tokens == 35

        # double check usage matches stream count
        assert result.usage.output_tokens == len(stream)


async def test_stream_structured_dict_list_form_items(allow_model_requests: None):
    """Streamed text output whose schema spells a tuple as a draft-7 `items` list is checked as a plain array.

    `zod-to-json-schema`, which the MCP TypeScript SDK uses for zod v3 schemas, emits this shape. The check runs
    on text the model streams instead of calling the output tool, which a recording can't reliably trigger.
    """
    schema = {
        'type': 'object',
        'properties': {
            'pair': {'type': 'array', 'minItems': 2, 'maxItems': 2, 'items': [{'type': 'string'}, {'type': 'integer'}]}
        },
        'required': ['pair'],
    }
    mock_client = MockMistralAI.create_stream_mock([text_chunk('{"pair": ["a", 1]}'), chunk([])])
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model, output_type=StructuredDict(schema, name='Pair'))

    async with agent.run_stream('User prompt value') as result:
        assert await result.get_output() == snapshot({'pair': ['a', 1]})


async def test_stream_structured_dict_type_list(allow_model_requests: None):
    """Streamed text output whose schema gives `type` as a list of types loads, rather than failing on the list (#12889).

    It needs the model to stream text instead of calling the output tool, which a recording can't reliably trigger.
    """
    schema = {
        'type': 'object',
        'properties': {
            'name': {'type': ['string', 'null']},
            'tags': {'type': 'array', 'items': {'type': ['string', 'integer']}},
        },
        'required': ['name', 'tags'],
    }
    mock_client = MockMistralAI.create_stream_mock([text_chunk('{"name": null, "tags": ["a", 1]}'), chunk([])])
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model, output_type=StructuredDict(schema, name='Tagged'))

    async with agent.run_stream('User prompt value') as result:
        assert await result.get_output() == snapshot({'name': None, 'tags': ['a', 1]})


async def test_stream_result_type_basemodel_with_default_params(allow_model_requests: None):
    class MyTypedBaseModel(BaseModel):
        first: str = ''  # Note: Default, set value.
        second: str = ''  # Note: Default, set value.

    stream = [
        text_chunk('{'),
        text_chunk('"'),
        text_chunk('f'),
        text_chunk('i'),
        text_chunk('r'),
        text_chunk('s'),
        text_chunk('t'),
        text_chunk('"'),
        text_chunk(':'),
        text_chunk(' '),
        text_chunk('"'),
        text_chunk('O'),
        text_chunk('n'),
        text_chunk('e'),
        text_chunk('"'),
        text_chunk(','),
        text_chunk(' '),
        text_chunk('"'),
        text_chunk('s'),
        text_chunk('e'),
        text_chunk('c'),
        text_chunk('o'),
        text_chunk('n'),
        text_chunk('d'),
        text_chunk('"'),
        text_chunk(':'),
        text_chunk(' '),
        text_chunk('"'),
        text_chunk('T'),
        text_chunk('w'),
        text_chunk('o'),
        text_chunk('"'),
        text_chunk('}'),
        chunk([]),
    ]

    mock_client = MockMistralAI.create_stream_mock(stream)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model=model, output_type=MyTypedBaseModel)

    async with agent.run_stream('User prompt value') as result:
        assert not result.is_complete
        v = [c async for c in result.stream_output(debounce_by=None)]
        assert v == snapshot([MyTypedBaseModel(first='One', second='Two')])
        assert result.is_complete
        assert result.usage.input_tokens == 34
        assert result.usage.output_tokens == 34

        # double check usage matches stream count
        assert result.usage.output_tokens == len(stream)


async def test_stream_result_type_basemodel_with_required_params(allow_model_requests: None):
    class MyTypedBaseModel(BaseModel):
        first: str  # Note: Required params
        second: str  # Note: Required params

    stream = [
        text_chunk('{'),
        text_chunk('"'),
        text_chunk('f'),
        text_chunk('i'),
        text_chunk('r'),
        text_chunk('s'),
        text_chunk('t'),
        text_chunk('"'),
        text_chunk(':'),
        text_chunk(' '),
        text_chunk('"'),
        text_chunk('O'),
        text_chunk('n'),
        text_chunk('e'),
        text_chunk('"'),
        text_chunk(','),
        text_chunk(' '),
        text_chunk('"'),
        text_chunk('s'),
        text_chunk('e'),
        text_chunk('c'),
        text_chunk('o'),
        text_chunk('n'),
        text_chunk('d'),
        text_chunk('"'),
        text_chunk(':'),
        text_chunk(' '),
        text_chunk('"'),
        text_chunk('T'),
        text_chunk('w'),
        text_chunk('o'),
        text_chunk('"'),
        text_chunk('}'),
        chunk([]),
    ]

    mock_client = MockMistralAI.create_stream_mock(stream)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model=model, output_type=MyTypedBaseModel)

    async with agent.run_stream('User prompt value') as result:
        assert not result.is_complete
        v = [c async for c in result.stream_output(debounce_by=None)]
        assert v == snapshot([MyTypedBaseModel(first='One', second='Two')])
        assert result.is_complete
        assert result.usage.input_tokens == 34
        assert result.usage.output_tokens == 34

        # double check cost matches stream count
        assert result.usage.output_tokens == len(stream)


#####################
## Completion Function call
#####################


async def test_request_tool_call(allow_model_requests: None):
    completion = [
        completion_message(
            MistralAssistantMessage(
                content=None,
                role='assistant',
                tool_calls=[
                    MistralToolCall(
                        id='1',
                        function=MistralFunctionCall(arguments='{"loc_name": "San Fransisco"}', name='get_location'),
                        type='function',
                    )
                ],
            ),
            usage=MistralUsageInfo(
                completion_tokens=1,
                prompt_tokens=2,
                total_tokens=3,
            ),
        ),
        completion_message(
            MistralAssistantMessage(
                content=None,
                role='assistant',
                tool_calls=[
                    MistralToolCall(
                        id='2',
                        function=MistralFunctionCall(arguments='{"loc_name": "London"}', name='get_location'),
                        type='function',
                    )
                ],
            ),
            usage=MistralUsageInfo(
                completion_tokens=2,
                prompt_tokens=3,
                total_tokens=6,
            ),
        ),
        completion_message(MistralAssistantMessage(content='final response', role='assistant')),
    ]
    mock_client = MockMistralAI.create_mock(completion)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model, system_prompt='this is the system prompt')

    @agent.tool_plain
    async def get_location(loc_name: str) -> str:
        if loc_name == 'London':
            return json.dumps({'lat': 51, 'lng': 0})
        else:
            raise ModelRetry('Wrong location, please try again')

    result = await agent.run('Hello')

    assert result.output == 'final response'
    assert result.usage.input_tokens == 6
    assert result.usage.output_tokens == 4
    assert result.usage.total_tokens == 10
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(content='this is the system prompt', timestamp=IsNow(tz=UTC)),
                    UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='get_location',
                        args='{"loc_name": "San Fransisco"}',
                        tool_call_id='1',
                    )
                ],
                usage=RequestUsage(input_tokens=2, output_tokens=1),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='Wrong location, please try again',
                        tool_name='get_location',
                        tool_call_id='1',
                        timestamp=IsNow(tz=UTC),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='get_location',
                        args='{"loc_name": "London"}',
                        tool_call_id='2',
                    )
                ],
                usage=RequestUsage(input_tokens=3, output_tokens=2),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_location',
                        content='{"lat": 51, "lng": 0}',
                        tool_call_id='2',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='final response')],
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_request_tool_call_with_result_type(allow_model_requests: None):
    class MyTypedDict(TypedDict, total=False):
        lat: int
        lng: int

    completion = [
        completion_message(
            MistralAssistantMessage(
                content=None,
                role='assistant',
                tool_calls=[
                    MistralToolCall(
                        id='1',
                        function=MistralFunctionCall(arguments='{"loc_name": "San Fransisco"}', name='get_location'),
                        type='function',
                    )
                ],
            ),
            usage=MistralUsageInfo(
                completion_tokens=1,
                prompt_tokens=2,
                total_tokens=3,
            ),
        ),
        completion_message(
            MistralAssistantMessage(
                content=None,
                role='assistant',
                tool_calls=[
                    MistralToolCall(
                        id='2',
                        function=MistralFunctionCall(arguments='{"loc_name": "London"}', name='get_location'),
                        type='function',
                    )
                ],
            ),
            usage=MistralUsageInfo(
                completion_tokens=2,
                prompt_tokens=3,
                total_tokens=6,
            ),
        ),
        completion_message(
            MistralAssistantMessage(
                content=None,
                role='assistant',
                tool_calls=[
                    MistralToolCall(
                        id='1',
                        function=MistralFunctionCall(arguments='{"lat": 51, "lng": 0}', name='final_result'),
                        type='function',
                    )
                ],
            ),
            usage=MistralUsageInfo(
                completion_tokens=1,
                prompt_tokens=2,
                total_tokens=3,
            ),
        ),
    ]
    mock_client = MockMistralAI.create_mock(completion)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model, instructions='this is the system prompt', output_type=MyTypedDict)

    @agent.tool_plain
    async def get_location(loc_name: str) -> str:
        if loc_name == 'London':
            return json.dumps({'lat': 51, 'lng': 0})
        else:
            raise ModelRetry('Wrong location, please try again')

    result = await agent.run('Hello')

    assert result.output == {'lat': 51, 'lng': 0}
    assert result.usage.input_tokens == 7
    assert result.usage.output_tokens == 4
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
                ],
                instructions='this is the system prompt',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='get_location',
                        args='{"loc_name": "San Fransisco"}',
                        tool_call_id='1',
                    )
                ],
                usage=RequestUsage(input_tokens=2, output_tokens=1),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='Wrong location, please try again',
                        tool_name='get_location',
                        tool_call_id='1',
                        timestamp=IsNow(tz=UTC),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                    )
                ],
                instructions='this is the system prompt',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='get_location',
                        args='{"loc_name": "London"}',
                        tool_call_id='2',
                    )
                ],
                usage=RequestUsage(input_tokens=3, output_tokens=2),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_location',
                        content='{"lat": 51, "lng": 0}',
                        tool_call_id='2',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                instructions='this is the system prompt',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result', args='{"lat": 51, "lng": 0}', tool_call_id='1', tool_kind='output'
                    )
                ],
                usage=RequestUsage(input_tokens=2, output_tokens=1),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id='1',
                        tool_kind='output',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


#####################
## Completion Function call Stream
#####################


async def test_stream_tool_call_with_return_type(allow_model_requests: None):
    class MyTypedDict(TypedDict, total=False):
        won: bool

    completion = [
        [
            chunk(
                delta=[MistralDeltaMessage(role=MistralUnset(), content='', tool_calls=MistralUnset())],
                finish_reason='tool_calls',
            ),
            func_chunk(
                tool_calls=[
                    MistralToolCall(
                        id='1',
                        function=MistralFunctionCall(arguments='{"loc_name": "San Fransisco"}', name='get_location'),
                        type='function',
                    )
                ],
                finish_reason='tool_calls',
            ),
        ],
        [
            chunk(
                delta=[MistralDeltaMessage(role=MistralUnset(), content='', tool_calls=MistralUnset())],
                finish_reason='tool_calls',
            ),
            func_chunk(
                tool_calls=[
                    MistralToolCall(
                        id='1',
                        function=MistralFunctionCall(arguments='{"won": true}', name='final_result'),
                        type=None,
                    )
                ],
                finish_reason='tool_calls',
            ),
        ],
    ]

    mock_client = MockMistralAI.create_stream_mock(completion)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model, instructions='this is the system prompt', output_type=MyTypedDict)

    @agent.tool_plain
    async def get_location(loc_name: str) -> str:
        return json.dumps({'lat': 51, 'lng': 0})

    async with agent.run_stream('User prompt value') as result:
        assert not result.is_complete
        v = [c async for c in result.stream_output(debounce_by=None)]
        assert v == snapshot([{'won': True}, {'won': True}])
        assert result.is_complete
        assert result.timestamp == IsNow(tz=UTC)
        assert result.usage.input_tokens == 4
        assert result.usage.output_tokens == 4

        # double check usage matches stream count
        assert result.usage.output_tokens == 4

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='User prompt value', timestamp=IsNow(tz=UTC)),
                ],
                instructions='this is the system prompt',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='get_location',
                        args='{"loc_name": "San Fransisco"}',
                        tool_call_id='1',
                    )
                ],
                usage=RequestUsage(input_tokens=2, output_tokens=2),
                model_name='gpt-4',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'tool_calls',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='x',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_location',
                        content='{"lat": 51, "lng": 0}',
                        tool_call_id='1',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                instructions='this is the system prompt',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name='final_result', args='{"won": true}', tool_call_id='1', tool_kind='output')
                ],
                usage=RequestUsage(input_tokens=2, output_tokens=2),
                model_name='gpt-4',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'tool_calls',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='x',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id='1',
                        tool_kind='output',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    assert await result.get_output() == {'won': True}


async def test_stream_tool_call(allow_model_requests: None):
    completion = [
        [
            chunk(
                delta=[MistralDeltaMessage(role=MistralUnset(), content='', tool_calls=MistralUnset())],
                finish_reason='tool_calls',
            ),
            func_chunk(
                tool_calls=[
                    MistralToolCall(
                        id='1',
                        function=MistralFunctionCall(arguments='{"loc_name": "San Fransisco"}', name='get_location'),
                        type='function',
                    )
                ],
                finish_reason='tool_calls',
            ),
        ],
        [
            chunk(delta=[MistralDeltaMessage(role='assistant', content='', tool_calls=MistralUnset())]),
            chunk(delta=[MistralDeltaMessage(role=MistralUnset(), content='final ', tool_calls=MistralUnset())]),
            chunk(delta=[MistralDeltaMessage(role=MistralUnset(), content='response', tool_calls=MistralUnset())]),
            chunk(
                delta=[MistralDeltaMessage(role=MistralUnset(), content='', tool_calls=MistralUnset())],
                finish_reason='stop',
            ),
        ],
    ]

    mock_client = MockMistralAI.create_stream_mock(completion)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model, instructions='this is the system prompt')

    @agent.tool_plain
    async def get_location(loc_name: str) -> str:
        return json.dumps({'lat': 51, 'lng': 0})

    async with agent.run_stream('User prompt value') as result:
        assert not result.is_complete
        v = [c async for c in result.stream_output(debounce_by=None)]
        assert v == snapshot(['final ', 'final response', 'final response'])
        assert result.is_complete
        assert result.timestamp == IsNow(tz=UTC)
        assert result.usage.input_tokens == 6
        assert result.usage.output_tokens == 6

        # double check usage matches stream count
        assert result.usage.output_tokens == 6

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='User prompt value', timestamp=IsNow(tz=UTC)),
                ],
                instructions='this is the system prompt',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='get_location',
                        args='{"loc_name": "San Fransisco"}',
                        tool_call_id='1',
                    )
                ],
                usage=RequestUsage(input_tokens=2, output_tokens=2),
                model_name='gpt-4',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'tool_calls',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='x',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_location',
                        content='{"lat": 51, "lng": 0}',
                        tool_call_id='1',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                instructions='this is the system prompt',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='final response')],
                usage=RequestUsage(input_tokens=4, output_tokens=4),
                model_name='gpt-4',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='x',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@dataclass(frozen=True)
class StreamedToolCallsCase:
    id: str
    chunks: list[list[tuple[int, str, str, str]]]
    """Tool-call deltas per chunk, each as `(index, id, name, arguments)`."""
    expected: list[tuple[str, str, str]]
    """The response's tool calls, each as `(tool_name, args, tool_call_id)`."""


STREAMED_TOOL_CALLS_CASES = [
    StreamedToolCallsCase(
        id='fragments_name_first',
        chunks=[[(0, 'c1', 'search', '')], [(0, 'null', '', '{"query": "ver')], [(0, 'null', '', 'rous"}')]],
        expected=[('search', '{"query": "verrous"}', 'c1')],
    ),
    StreamedToolCallsCase(
        id='fragments_name_later',
        chunks=[[(0, 'null', '', '{"query":')], [(0, 'c1', 'search', ' "verrous"}')]],
        expected=[('search', '{"query": "verrous"}', 'c1')],
    ),
    StreamedToolCallsCase(
        id='fragments_without_id',
        chunks=[[(0, 'null', 'search', '{"query":')], [(0, 'null', '', ' "verrous"}')]],
        expected=[('search', '{"query": "verrous"}', IsStr(regex=r'pyd_ai_.+'))],
    ),
    StreamedToolCallsCase(
        id='interleaved_fragments',
        chunks=[
            [(0, 'c1', 'search', '{"query": '), (1, 'c2', 'lookup', '{"city": ')],
            [(0, 'null', '', '"verrous"}'), (1, 'null', '', '"Paris"}')],
        ],
        expected=[('search', '{"query": "verrous"}', 'c1'), ('lookup', '{"city": "Paris"}', 'c2')],
    ),
    StreamedToolCallsCase(
        id='whole_calls_in_separate_chunks',
        chunks=[[(0, 'c1', 'search', '{"query": "verrous"}')], [(1, 'c2', 'lookup', '{"city": "Paris"}')]],
        expected=[('search', '{"query": "verrous"}', 'c1'), ('lookup', '{"city": "Paris"}', 'c2')],
    ),
    StreamedToolCallsCase(
        id='whole_call_without_arguments',
        chunks=[[(0, 'c1', 'ping', '')]],
        expected=[('ping', '', 'c1')],
    ),
]


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in STREAMED_TOOL_CALLS_CASES])
async def test_stream_tool_call_deltas(allow_model_requests: None, case: StreamedToolCallsCase):
    """Streamed tool-call deltas accumulate per wire `index`, in shapes `test_mistral_stream_parallel_tool_calls` doesn't record.

    A mock stream, since no live model was seen sending these shapes. Continuation deltas carry an empty name and the
    SDK-default `'null'` id, which must not replace the call's own.
    """
    # Built inside the test so importing this module does not require the mistral package.
    tool_call_chunks = [
        func_chunk(
            [
                MistralToolCall(index=index, id=call_id, function=MistralFunctionCall(name=name, arguments=arguments))
                for index, call_id, name, arguments in deltas
            ],
            finish_reason='tool_calls' if n == len(case.chunks) - 1 else None,
        )
        for n, deltas in enumerate(case.chunks)
    ]
    mock_client = MockMistralAI.create_stream_mock(
        [tool_call_chunks, [text_chunk('final response', finish_reason='stop')]]
    )
    agent = Agent(MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client)))

    @agent.tool_plain
    def search(query: str) -> str:
        return 'found'

    @agent.tool_plain
    def lookup(city: str) -> str:
        return 'found'

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    async with agent.run_stream('User prompt value') as result:
        await result.get_output()

    response = result.all_messages()[1]
    assert isinstance(response, ModelResponse)
    assert [(call.tool_name, call.args, call.tool_call_id) for call in response.tool_calls] == case.expected


PARALLEL_TOOL_CALLS_EXPECTATIONS: dict[str, tuple[list[tuple[str, dict[str, Any], str]], bool]] = {
    'mistral-small-latest': snapshot(
        (
            [
                ('get_weather', {'city': 'Paris'}, 'Fi65w8Plu'),
                ('get_weather', {'city': 'London'}, 'NpJQUR1bV'),
                ('get_time', {'tz': 'UTC'}, 'lPaisIfGU'),
            ],
            False,
        )
    ),
    'zai-glm-5-3': snapshot(
        (
            [
                ('get_weather', {'city': 'Paris'}, 'chatcmpl-tool-a3e7e88e93ca0b08'),
                ('get_weather', {'city': 'London'}, 'chatcmpl-tool-9c49fd171e27c24f'),
                ('get_time', {'tz': 'UTC'}, 'chatcmpl-tool-9a5a1060e45bc189'),
            ],
            True,
        )
    ),
}


@pytest.mark.vcr()
@pytest.mark.parametrize('model_name', ['mistral-small-latest', 'zai-glm-5-3'])
async def test_mistral_stream_parallel_tool_calls(allow_model_requests: None, mistral_api_key: str, model_name: str):
    """Parallel tool calls survive streaming, whether a model sends each call whole or in fragments.

    `mistral-small-latest` sends every call whole, all in one chunk, each under its own `index`. `zai-glm-5-3` splits
    each call across chunks under its `index`: continuation fragments carry an empty name and the SDK-default `'null'`
    id, and one chunk ends one call and starts the next. The expectation pins whether the stream was fragmented.
    """
    agent = Agent(MistralModel(model_name, provider=MistralProvider(api_key=mistral_api_key)))

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return f'Sunny in {city}.'

    @agent.tool_plain
    def get_time(tz: str) -> str:
        return f'12:00 in {tz}.'

    tool_call_deltas = 0

    async def count_tool_call_deltas(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        nonlocal tool_call_deltas
        async for event in stream:
            if isinstance(event, PartDeltaEvent) and isinstance(event.delta, ToolCallPartDelta):
                tool_call_deltas += 1

    result = await agent.run(
        'Call get_weather for Paris, get_weather for London, and get_time for UTC. Call all three tools at once.',
        event_stream_handler=count_tool_call_deltas,
    )

    response = result.all_messages()[1]
    assert isinstance(response, ModelResponse)
    tool_calls = [(call.tool_name, call.args_as_dict(), call.tool_call_id) for call in response.tool_calls]
    assert (tool_calls, tool_call_deltas > 0) == PARALLEL_TOOL_CALLS_EXPECTATIONS[model_name]


async def test_stream_tool_call_with_retry(allow_model_requests: None):
    completion = [
        [
            chunk(
                delta=[MistralDeltaMessage(role=MistralUnset(), content='', tool_calls=MistralUnset())],
                finish_reason='tool_calls',
            ),
            func_chunk(
                tool_calls=[
                    MistralToolCall(
                        id='1',
                        function=MistralFunctionCall(arguments='{"loc_name": "San Fransisco"}', name='get_location'),
                        type='function',
                    )
                ],
                finish_reason='tool_calls',
            ),
        ],
        [
            func_chunk(
                tool_calls=[
                    MistralToolCall(
                        id='2',
                        function=MistralFunctionCall(arguments='{"loc_name": "London"}', name='get_location'),
                        type='function',
                    )
                ],
                finish_reason='tool_calls',
            ),
        ],
        [
            chunk(delta=[MistralDeltaMessage(role='assistant', content='', tool_calls=MistralUnset())]),
            chunk(delta=[MistralDeltaMessage(role=MistralUnset(), content='final ', tool_calls=MistralUnset())]),
            chunk(delta=[MistralDeltaMessage(role=MistralUnset(), content='response', tool_calls=MistralUnset())]),
            chunk(
                delta=[MistralDeltaMessage(role=MistralUnset(), content='', tool_calls=MistralUnset())],
                finish_reason='stop',
            ),
        ],
    ]

    mock_client = MockMistralAI.create_stream_mock(completion)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(model, instructions='this is the system prompt')

    @agent.tool_plain
    async def get_location(loc_name: str) -> str:
        if loc_name == 'London':
            return json.dumps({'lat': 51, 'lng': 0})
        else:
            raise ModelRetry('Wrong location, please try again')

    async with agent.run_stream('User prompt value') as result:
        assert not result.is_complete
        v = [c async for c in result.stream_text(debounce_by=None)]
        assert v == snapshot(['final ', 'final response'])
        assert result.is_complete
        assert result.timestamp == IsNow(tz=UTC)
        assert result.usage.input_tokens == 7
        assert result.usage.output_tokens == 7

        # double check usage matches stream count
        assert result.usage.output_tokens == 7

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='User prompt value', timestamp=IsNow(tz=UTC)),
                ],
                instructions='this is the system prompt',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='get_location',
                        args='{"loc_name": "San Fransisco"}',
                        tool_call_id='1',
                    )
                ],
                usage=RequestUsage(input_tokens=2, output_tokens=2),
                model_name='gpt-4',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'tool_calls',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='x',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='Wrong location, please try again',
                        tool_name='get_location',
                        tool_call_id='1',
                        timestamp=IsNow(tz=UTC),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                    )
                ],
                instructions='this is the system prompt',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='get_location',
                        args='{"loc_name": "London"}',
                        tool_call_id='2',
                    )
                ],
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                model_name='gpt-4',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'tool_calls',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='x',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_location',
                        content='{"lat": 51, "lng": 0}',
                        tool_call_id='2',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                instructions='this is the system prompt',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='final response')],
                usage=RequestUsage(input_tokens=4, output_tokens=4),
                model_name='gpt-4',
                model_id='mistral:mistral-large-latest',
                timestamp=IsNow(tz=UTC),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='x',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


#####################
## Test methods
#####################


@pytest.mark.vcr()
async def test_image_as_binary_content_tool_response(
    allow_model_requests: None, mistral_api_key: str, image_content: BinaryContent
):
    m = MistralModel('pixtral-12b-latest', provider=MistralProvider(api_key=mistral_api_key))
    agent = Agent(m)

    @agent.tool_plain
    async def get_image() -> BinaryContent:
        return image_content

    result = await agent.run(['What fruit is in the image you can get from the get_image tool? Call the tool.'])
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=['What fruit is in the image you can get from the get_image tool? Call the tool.'],
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='get_image', args='{}', tool_call_id='FI5qQGzDE')],
                usage=RequestUsage(input_tokens=65, output_tokens=16, cost=Decimal('0.00001215')),
                model_name='pixtral-12b-latest',
                model_id='mistral:pixtral-12b-latest',
                timestamp=IsDatetime(),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={'finish_reason': 'tool_calls', 'timestamp': IsDatetime()},
                provider_response_id='20c656d7c70e4362858160d9d241ce92',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_image',
                        content=IsInstance(BinaryImage),
                        tool_call_id='FI5qQGzDE',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(
                        content='The image shows a kiwi fruit that has been cut in half. Kiwis are small, oval-shaped fruits with a bright green flesh and tiny black seeds. They have a sweet and tangy flavor and are known for being rich in vitamin C and fiber.'
                    )
                ],
                usage=RequestUsage(input_tokens=1540, output_tokens=54, cost=Decimal('0.0002391')),
                model_name='pixtral-12b-latest',
                model_id='mistral:pixtral-12b-latest',
                timestamp=IsDatetime(),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={'finish_reason': 'stop', 'timestamp': IsDatetime()},
                provider_response_id='b9df7d6167a74543aed6c27557ab0a29',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_text_content_input(allow_model_requests: None):
    c = completion_message(MistralAssistantMessage(content='world', role='assistant'))
    mock_client = MockMistralAI.create_mock(c)
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))

    part = UserPromptPart(
        content=[
            'Hello',
            TextContent(content='This is some text content.', metadata={'key': 'value'}),
        ]
    )
    m = await model._map_user_prompt(part)  # pyright: ignore[reportPrivateUsage]
    assert m == snapshot(UserMessage(content=[TextChunk(text='Hello'), TextChunk(text='This is some text content.')]))


async def test_image_url_input(allow_model_requests: None):
    c = completion_message(MistralAssistantMessage(content='world', role='assistant'))
    mock_client = MockMistralAI.create_mock(c)
    m = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(m)

    result = await agent.run(
        [
            'hello',
            ImageUrl(url='https://t3.ftcdn.net/jpg/00/85/79/92/360_F_85799278_0BBGV9OAdQDTLnKwAPBCcg1J7QtiieJY.jpg'),
        ]
    )
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=[
                            'hello',
                            ImageUrl(
                                url='https://t3.ftcdn.net/jpg/00/85/79/92/360_F_85799278_0BBGV9OAdQDTLnKwAPBCcg1J7QtiieJY.jpg',
                                identifier='bd38f5',
                            ),
                        ],
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='world')],
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsDatetime(),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_image_as_binary_content_input(allow_model_requests: None):
    c = completion_message(MistralAssistantMessage(content='world', role='assistant'))
    mock_client = MockMistralAI.create_mock(c)
    m = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(m)

    # Fake image bytes for testing
    image_bytes = b'fake image data'

    result = await agent.run(['hello', BinaryContent(data=image_bytes, media_type='image/jpeg')])
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=[
                            'hello',
                            BinaryContent(data=image_bytes, media_type='image/jpeg'),
                        ],
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='world')],
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsDatetime(),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def get_mock_chat_completion_kwargs(mistral_client: Mistral) -> list[dict[str, Any]]:
    if isinstance(mistral_client, MockMistralAI):
        return mistral_client.chat_completion_kwargs
    else:  # pragma: no cover
        raise RuntimeError('Not a MockMistralAI instance')


async def test_image_detail_vendor_metadata(allow_model_requests: None):
    """`vendor_metadata['detail']` is forwarded to the Mistral API for image inputs."""
    c = completion_message(MistralAssistantMessage(content='done', role='assistant'))
    mock_client = MockMistralAI.create_mock(c)
    m = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(m)

    image_url = ImageUrl('https://example.com/image.png', vendor_metadata={'detail': 'high'})
    binary_image = BinaryContent(b'\x89PNG', media_type='image/png', vendor_metadata={'detail': 'low'})

    await agent.run(['Describe these images.', image_url, binary_image])

    messages = get_mock_chat_completion_kwargs(mock_client)[0]['messages']
    details = [
        chunk.image_url.detail
        for chunk in messages[0].content
        if isinstance(chunk, MistralImageURLChunk) and isinstance(chunk.image_url, MistralImageURL)
    ]
    assert details == snapshot(['high', 'low'])


async def test_pdf_url_input(allow_model_requests: None):
    c = completion_message(MistralAssistantMessage(content='world', role='assistant'))
    mock_client = MockMistralAI.create_mock(c)
    m = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(m)

    result = await agent.run(
        [
            'hello',
            DocumentUrl(url='https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf'),
        ]
    )
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=[
                            'hello',
                            DocumentUrl(
                                url='https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf',
                                identifier='c6720d',
                            ),
                        ],
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='world')],
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsDatetime(),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_pdf_as_binary_content_input(allow_model_requests: None):
    c = completion_message(MistralAssistantMessage(content='world', role='assistant'))
    mock_client = MockMistralAI.create_mock(c)
    m = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(m)

    base64_content = b'%PDF-1.\rtrailer<</Root<</Pages<</Kids[<</MediaBox[0 0 3 3]>>>>>>>>>'

    result = await agent.run(['hello', BinaryContent(data=base64_content, media_type='application/pdf')])
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=[
                            'hello',
                            BinaryContent(data=base64_content, media_type='application/pdf', identifier='b9d976'),
                        ],
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='world')],
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsDatetime(),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_txt_url_input(allow_model_requests: None):
    c = completion_message(MistralAssistantMessage(content='world', role='assistant'))
    mock_client = MockMistralAI.create_mock(c)
    m = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(m)

    document_url = DocumentUrl(
        url='https://examplefiles.org/files/documents/plaintext-example-file-download.txt',
        media_type='text/plain',
    )

    with patch('pydantic_ai.models.mistral.download_item', new_callable=AsyncMock) as mock_download:
        mock_download.return_value = {'data': 'Dummy TXT file', 'data_type': 'text/plain'}
        result = await agent.run(['hello', document_url])

    mock_download.assert_called_once()
    assert mock_download.call_args[1]['data_format'] == 'text'
    assert result.output == 'world'

    messages = get_mock_chat_completion_kwargs(mock_client)[0]['messages']
    assert messages[0].content == snapshot(
        [
            MistralTextChunk(text='hello'),
            MistralTextChunk(
                text="""\
-----BEGIN FILE id="bff1f1" type="text/plain"-----
Dummy TXT file
-----END FILE id="bff1f1"-----\
"""
            ),
        ]
    )


@pytest.mark.vcr()
async def test_text_document_as_binary_content_input(
    allow_model_requests: None, text_document_content: BinaryContent, mistral_api_key: str
):
    m = MistralModel('mistral-large-latest', provider=MistralProvider(api_key=mistral_api_key))
    agent = Agent(m)

    result = await agent.run(['What is the main content on this document?', text_document_content])
    assert result.output == snapshot("""\
The document you provided is a **dummy text file** with no meaningful content. It simply contains the text:

**"Dummy TXT file"**

This appears to be a placeholder or test file with no substantive information. If this was part of a larger dataset or system, it might be used for testing file handling, encoding, or transmission.\
""")


@pytest.mark.vcr()
async def test_text_document_url_input(
    allow_model_requests: None, mistral_api_key: str, disable_ssrf_protection_for_vcr: None
):
    m = MistralModel('mistral-large-latest', provider=MistralProvider(api_key=mistral_api_key))
    agent = Agent(m)

    document_url = DocumentUrl(url='https://www.w3.org/TR/2003/REC-PNG-20031110/iso_8859-1.txt')

    result = await agent.run(['What is the main content on this document, in one sentence?', document_url])
    assert result.output == snapshot(
        'This document lists the graphical (non-control) characters defined by the **ISO 8859-1 (1987) character encoding standard**, including their hexadecimal codes and descriptions.'
    )


async def test_audio_as_binary_content_input(allow_model_requests: None):
    c = completion_message(MistralAssistantMessage(content='world', role='assistant'))
    mock_client = MockMistralAI.create_mock(c)
    m = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(m)

    base64_content = b'//uQZ'

    with pytest.raises(
        NotImplementedError,
        match='BinaryContent other than text-like, image, or PDF is not supported in Mistral user prompts',
    ):
        await agent.run(['hello', BinaryContent(data=base64_content, media_type='audio/wav')])


async def test_video_url_input(allow_model_requests: None):
    c = completion_message(MistralAssistantMessage(content='world', role='assistant'))
    mock_client = MockMistralAI.create_mock(c)
    m = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(m)

    with pytest.raises(NotImplementedError, match='VideoUrl is not supported in Mistral user prompts'):
        await agent.run(['hello', VideoUrl(url='https://www.google.com')])


async def test_uploaded_file_input(allow_model_requests: None):
    c = completion_message(MistralAssistantMessage(content='world', role='assistant'))
    mock_client = MockMistralAI.create_mock(c)
    m = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(m)

    with pytest.raises(NotImplementedError, match='UploadedFile is not supported in Mistral user prompts'):
        await agent.run(['hello', UploadedFile(file_id='file-123', provider_name='anthropic')])


class _StreamBreakingOff(httpx2.AsyncByteStream):
    """A response body that sends `first` and then breaks off with `error`."""

    def __init__(self, first: bytes, error: Exception):
        self.first = first
        self.error = error

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.first
        raise self.error


_TEXT_CHUNK = {
    'id': '1',
    'object': 'chat.completion.chunk',
    'created': 0,
    'model': 'mistral-small-latest',
    'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'Hello'}, 'finish_reason': None}],
}


def _connect_error(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError('connection refused', request=request)


def _read_timeout(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout('timed out', request=request)


def _stream_breaking_off(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(
        200,
        headers={'content-type': 'text/event-stream'},
        stream=_StreamBreakingOff(
            f'data: {json.dumps(_TEXT_CHUNK)}\n\n'.encode(), httpx2.ReadError('connection reset')
        ),
    )


def _client(handler: Callable[[httpx2.Request], httpx2.Response]) -> Callable[[], httpx2.AsyncClient]:
    return lambda: httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


def _legacy_connect_error(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError('connection refused', request=request)


def _legacy_read_timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout('timed out', request=request)


def _legacy_client(handler: Callable[[httpx.Request], httpx.Response]) -> Callable[[], httpx.AsyncClient]:
    return lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))


# The provider warns that it's deprecated when handed a legacy client.
_LEGACY_CLIENT_DEPRECATED = pytest.mark.filterwarnings(
    'ignore:`httpx.AsyncClient` support for the Mistral provider is deprecated'
)


@pytest.mark.parametrize(
    ('http_client', 'stream', 'message', 'cause', 'error', 'phase'),
    [
        pytest.param(
            _client(_connect_error),
            False,
            'connection refused',
            httpx2.ConnectError,
            ModelConnectionError,
            'connect',
            id='connect',
        ),
        pytest.param(
            _client(_connect_error),
            True,
            'connection refused',
            httpx2.ConnectError,
            ModelConnectionError,
            'connect',
            id='stream-connect',
        ),
        pytest.param(
            _client(_stream_breaking_off),
            True,
            'connection reset',
            httpx2.ReadError,
            ModelConnectionError,
            'read',
            id='mid-stream',
        ),
        pytest.param(
            _client(_read_timeout), False, 'timed out', httpx2.ReadTimeout, ModelTimeoutError, 'read', id='timeout'
        ),
        pytest.param(
            _client(_read_timeout),
            True,
            'timed out',
            httpx2.ReadTimeout,
            ModelTimeoutError,
            'read',
            id='stream-timeout',
        ),
        pytest.param(
            _legacy_client(_legacy_connect_error),
            False,
            'connection refused',
            httpx.ConnectError,
            ModelConnectionError,
            'connect',
            id='legacy-connect',
            marks=_LEGACY_CLIENT_DEPRECATED,
        ),
        pytest.param(
            _legacy_client(_legacy_connect_error),
            True,
            'connection refused',
            httpx.ConnectError,
            ModelConnectionError,
            'connect',
            id='legacy-stream-connect',
            marks=_LEGACY_CLIENT_DEPRECATED,
        ),
        pytest.param(
            _legacy_client(_legacy_read_timeout),
            False,
            'timed out',
            httpx.ReadTimeout,
            ModelTimeoutError,
            'read',
            id='legacy-timeout',
            marks=_LEGACY_CLIENT_DEPRECATED,
        ),
        pytest.param(
            _legacy_client(_legacy_read_timeout),
            True,
            'timed out',
            httpx.ReadTimeout,
            ModelTimeoutError,
            'read',
            id='legacy-stream-timeout',
            marks=_LEGACY_CLIENT_DEPRECATED,
        ),
    ],
)
async def test_model_transport_error(
    allow_model_requests: None,
    http_client: Callable[[], httpx2.AsyncClient | httpx.AsyncClient],
    stream: bool,
    message: str,
    cause: type[Exception],
    error: type[ModelConnectionError],
    phase: TransportPhase,
) -> None:
    """`mistralai` doesn't wrap transport failures; a cassette can't replay one, so a mock transport raises it.

    A timeout is a `ModelTimeoutError`. A deprecated legacy `httpx.AsyncClient` raises its own exceptions, which must
    be mapped the same way.
    """
    async with http_client() as client:
        provider = MistralProvider(api_key='test-key', http_client=client, base_url='http://localhost')
        agent = Agent(MistralModel('mistral-small-latest', provider=provider))
        with pytest.raises(ModelAPIError) as exc_info:
            if stream:
                async with agent.run_stream('hello') as result:
                    await result.get_output()
            else:
                await agent.run('hello')

    assert type(exc_info.value) is error
    assert exc_info.value.phase == phase
    assert exc_info.value.message == message
    assert isinstance(exc_info.value.__cause__, cause)


@_LEGACY_CLIENT_DEPRECATED
@pytest.mark.parametrize('stream', [False, True], ids=['request', 'stream'])
async def test_legacy_client_gave_up_status_error(allow_model_requests: None, stream: bool) -> None:
    """A status a retrying transport on a legacy `httpx.AsyncClient` gave up on gets the category its body names.

    The transport raises `httpx.HTTPStatusError`, which `mistralai` lets through unwrapped. A mock transport raises it,
    since a cassette can't replay a raised exception.
    """

    def gave_up(request: httpx.Request) -> httpx.Response:
        response = httpx.Response(
            429, json={'object': 'error', 'message': 'Requests rate limit exceeded', 'type': 'rate_limited'}
        )
        raise httpx.HTTPStatusError('Error status 429', request=request, response=response)

    async with httpx.AsyncClient(transport=httpx.MockTransport(gave_up)) as client:
        provider = MistralProvider(api_key='test-key', http_client=client, base_url='http://localhost')
        agent = Agent(MistralModel('mistral-small-latest', provider=provider))
        with pytest.raises(ModelRateLimitError) as exc_info:
            if stream:
                async with agent.run_stream('hello') as result:
                    # The error raises while the stream opens.
                    await result.get_output()  # pragma: no cover
            else:
                await agent.run('hello')

    assert isinstance(exc_info.value, ModelHTTPError)
    assert (exc_info.value.status_code, exc_info.value.provider_error_type) == (429, 'rate_limited')
    assert isinstance(exc_info.value.__cause__, httpx.HTTPStatusError)


def test_model_status_error(allow_model_requests: None) -> None:
    response = httpx2.Response(500, headers={'retry-after': '30', 'x-request-id': 'rid-1'}, content=b'test error')
    mock_client = MockMistralAI.create_mock(SDKError('test error', raw_response=response))
    m = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(m)
    with pytest.raises(ModelHTTPError) as exc_info:
        agent.run_sync('hello')
    exc = exc_info.value
    assert str(exc) == snapshot('status_code: 500, model_name: mistral-large-latest, body: test error')
    # SDKError.headers is httpx2.Headers; _map_api_errors converts it with dict() — verify it lands correctly.
    assert exc.headers is not None
    assert exc.headers.get('retry-after') == '30'
    assert exc.headers.get('x-request-id') == 'rid-1'


def test_model_non_http_error(allow_model_requests: None) -> None:
    response = httpx2.Response(300, content=b'redirect')
    mock_client = MockMistralAI.create_mock(SDKError('Connection error', raw_response=response))
    m = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(m)
    with pytest.raises(ModelAPIError) as exc_info:
        agent.run_sync('hello')
    assert exc_info.value.model_name == 'mistral-large-latest'


_MISTRAL_422_BODY: dict[str, Any] = {
    'detail': [{'type': 'missing', 'loc': ['body', 'messages'], 'msg': 'Field required', 'input': None}]
}


@pytest.mark.vcr(ignore_hosts=['mistral.example'])
@pytest.mark.parametrize('stream', [False, True], ids=['request', 'stream'])
async def test_model_validation_error_raises_model_http_error(allow_model_requests: None, stream: bool) -> None:
    """A 422 raises the SDK's `HTTPValidationError`, not `SDKError`, and still surfaces as `ModelHTTPError`.

    A mock transport stands in for a cassette so the test pins the error class, not which fields the live API rejects.
    """

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(422, json=_MISTRAL_422_BODY, headers={'x-request-id': 'rid-1'})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        m = MistralModel(
            'mistral-large-latest',
            provider=MistralProvider(api_key='test', base_url='https://mistral.example', http_client=client),
        )
        with pytest.raises(ModelHTTPError) as exc_info:
            if stream:
                async with Agent(m).run_stream('hello') as result:
                    await result.get_output()  # pragma: no cover — the error raises while the stream opens
            else:
                await Agent(m).run('hello')

    exc = exc_info.value
    assert exc.status_code == 422
    assert json.loads(cast(str, exc.body)) == _MISTRAL_422_BODY
    assert exc.headers is not None
    assert exc.headers.get('x-request-id') == 'rid-1'
    assert isinstance(exc.__cause__, HTTPValidationError)


@pytest.mark.vcr(ignore_hosts=['mistral.example'])
async def test_model_unparseable_response_body_raises_model_api_error(allow_model_requests: None) -> None:
    """A 200 body the SDK can't parse raises its `ResponseValidationError`, which surfaces as `ModelAPIError`.

    A mock transport stands in for a cassette because no real provider returns such a body on demand.
    """

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=b'   ', headers={'content-type': 'application/json'})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        m = MistralModel(
            'mistral-large-latest',
            provider=MistralProvider(api_key='test', base_url='https://mistral.example', http_client=client),
        )
        with pytest.raises(ModelAPIError) as exc_info:
            await Agent(m).run('hello')

    assert type(exc_info.value) is ModelAPIError
    assert exc_info.value.model_name == 'mistral-large-latest'
    assert isinstance(exc_info.value.__cause__, ResponseValidationError)


async def test_mistral_model_instructions(allow_model_requests: None, mistral_api_key: str):
    c = completion_message(MistralAssistantMessage(content='world', role='assistant'))
    mock_client = MockMistralAI.create_mock(c)
    m = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(m, instructions='You are a helpful assistant.')

    result = await agent.run('hello')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='hello', timestamp=IsDatetime())],
                timestamp=IsNow(tz=UTC),
                instructions='You are a helpful assistant.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='world')],
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                model_name='mistral-large-123',
                model_id='mistral:mistral-large-latest',
                timestamp=IsDatetime(),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.vcr()
async def test_mistral_forwards_penalties(allow_model_requests: None, mistral_api_key: str, vcr: Cassette):
    m = MistralModel('mistral-large-latest', provider=MistralProvider(api_key=mistral_api_key))
    agent = Agent(m, model_settings=MistralModelSettings(presence_penalty=0.5, frequency_penalty=0.25))

    result = await agent.run('hello')

    assert result.output
    sent = request_json(vcr.requests[0])
    assert sent['presence_penalty'] == 0.5
    assert sent['frequency_penalty'] == 0.25


@pytest.mark.vcr()
async def test_mistral_model_thinking_part(allow_model_requests: None, openai_api_key: str, mistral_api_key: str):
    openai_model = OpenAIResponsesModel('o3-mini', provider=OpenAIProvider(api_key=openai_api_key))
    settings = OpenAIResponsesModelSettings(openai_reasoning_effort='high', openai_reasoning_summary='detailed')
    agent = Agent(openai_model, model_settings=settings)

    result = await agent.run('How do I cross the street?')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='How do I cross the street?', timestamp=IsDatetime())],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content=IsStr(),
                        id='rs_68bb645d50f48196a0c49fd603b87f4503498c8aa840cf12',
                        signature=IsStr(),
                        provider_name='openai',
                    ),
                    ThinkingPart(
                        content=IsStr(),
                        id='rs_68bb645d50f48196a0c49fd603b87f4503498c8aa840cf12',
                        provider_name='openai',
                    ),
                    ThinkingPart(
                        content=IsStr(),
                        id='rs_68bb645d50f48196a0c49fd603b87f4503498c8aa840cf12',
                        provider_name='openai',
                    ),
                    TextPart(
                        content=IsStr(),
                        id='msg_68bb64663d1c8196b9c7e78e7018cc4103498c8aa840cf12',
                        provider_name='openai',
                    ),
                ],
                usage=RequestUsage(
                    input_tokens=13,
                    output_tokens=1616,
                    output_reasoning_tokens=1344,
                    details={'reasoning_tokens': 1344},
                    cost=Decimal('0.0071247'),
                ),
                model_name='o3-mini-2025-01-31',
                model_id='openai:o3-mini',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'completed',
                    'timestamp': datetime(2025, 9, 5, 22, 29, 38, tzinfo=UTC),
                    'service_tier': 'default',
                },
                provider_response_id='resp_68bb6452990081968f5aff503a55e3b903498c8aa840cf12',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    mistral_model = MistralModel('magistral-medium-latest', provider=MistralProvider(api_key=mistral_api_key))
    result = await agent.run(
        'Considering the way to cross the street, analogously, how do I cross the river?',
        model=mistral_model,
        message_history=result.all_messages(),
    )
    assert result.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Considering the way to cross the street, analogously, how do I cross the river?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(content=IsStr()),
                    TextPart(content=IsStr()),
                ],
                usage=RequestUsage(input_tokens=664, output_tokens=747, cost=Decimal('0.005063')),
                model_name='magistral-medium-latest',
                model_id='mistral:magistral-medium-latest',
                timestamp=IsDatetime(),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2025, 9, 5, 22, 30, tzinfo=UTC),
                },
                provider_response_id='9abe8b736bff46af8e979b52334a57cd',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.vcr()
async def test_mistral_model_thinking_part_iter(allow_model_requests: None, mistral_api_key: str):
    model = MistralModel('magistral-medium-latest', provider=MistralProvider(api_key=mistral_api_key))
    agent = Agent(model)

    async with agent.iter(user_prompt='How do I cross the street?') as agent_run:
        async for node in agent_run:
            if Agent.is_model_request_node(node) or Agent.is_call_tools_node(node):
                async with node.stream(agent_run.ctx) as request_stream:
                    async for _ in request_stream:
                        pass

    assert agent_run.result is not None
    assert agent_run.result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='How do I cross the street?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content='Okay, the user is asking how to cross the street. I know that crossing the street safely involves a few key steps: first, look both ways to check for oncoming traffic; second, use a crosswalk if one is available; third, obey any traffic signals or signs that may be present; and finally, proceed with caution until you have safely reached the other side. Let me compile this information into a clear and concise response.'
                    ),
                    TextPart(
                        content="""\
To cross the street safely, follow these steps:

1. Look both ways to check for oncoming traffic.
2. Use a crosswalk if one is available.
3. Obey any traffic signals or signs that may be present.
4. Proceed with caution until you have safely reached the other side.

```markdown
To cross the street safely, follow these steps:

1. Look both ways to check for oncoming traffic.
2. Use a crosswalk if one is available.
3. Obey any traffic signals or signs that may be present.
4. Proceed with caution until you have safely reached the other side.
```

By following these steps, you can ensure a safe crossing.\
"""
                    ),
                ],
                usage=RequestUsage(input_tokens=10, output_tokens=232, cost=Decimal('0.00118')),
                model_name='magistral-medium-latest',
                model_id='mistral:magistral-medium-latest',
                timestamp=IsDatetime(),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': datetime(2025, 11, 28, 2, 19, 53, tzinfo=UTC),
                },
                provider_response_id='9f9d90210f194076abeee223863eaaf0',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_image_url_force_download() -> None:
    """Test that force_download=True calls download_item for ImageUrl in MistralModel."""
    m = MistralModel('mistral-large-2512', provider=MistralProvider(api_key='test-key'))

    with patch('pydantic_ai.models.mistral.download_item', new_callable=AsyncMock) as mock_download:
        mock_download.return_value = {
            'data': 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==',
            'data_type': 'image/png',
        }

        messages = [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=[
                            'Test image',
                            ImageUrl(
                                url='https://example.com/image.png',
                                media_type='image/png',
                                force_download=True,
                            ),
                        ]
                    )
                ]
            )
        ]

        await m._map_messages(messages, ModelRequestParameters())  # pyright: ignore[reportPrivateUsage]

        mock_download.assert_called_once()
        assert mock_download.call_args[0][0].url == 'https://example.com/image.png'
        assert mock_download.call_args[1]['data_format'] == 'base64_uri'


async def test_image_url_no_force_download() -> None:
    """Test that force_download=False does not call download_item for ImageUrl in MistralModel."""
    m = MistralModel('mistral-large-2512', provider=MistralProvider(api_key='test-key'))

    with patch('pydantic_ai.models.mistral.download_item', new_callable=AsyncMock) as mock_download:
        messages = [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=[
                            'Test image',
                            ImageUrl(
                                url='https://example.com/image.png',
                                media_type='image/png',
                                force_download=False,
                            ),
                        ]
                    )
                ]
            )
        ]

        await m._map_messages(messages, ModelRequestParameters())  # pyright: ignore[reportPrivateUsage]

        mock_download.assert_not_called()


async def test_text_document_binary_content_mapping(text_document_content: BinaryContent) -> None:
    """Test that text-like BinaryContent is inlined as MistralTextChunk.

    Unit test, not VCR: the cassette matcher keys only on method/path, so this pins the internal
    `_map_messages` chunk shape; wire validity is proven by `test_text_document_as_binary_content_input`.
    """
    m = MistralModel('mistral-large-2512', provider=MistralProvider(api_key='test-key'))

    messages = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'What is in this document?',
                        text_document_content,
                    ]
                )
            ]
        )
    ]

    mapped = await m._map_messages(messages, ModelRequestParameters())  # pyright: ignore[reportPrivateUsage]
    user_msg = mapped[0]
    assert isinstance(user_msg, UserMessage)
    assert user_msg.content is not None
    assert isinstance(user_msg.content, list)
    assert len(user_msg.content) == 2
    text_chunks = [chunk for chunk in user_msg.content if isinstance(chunk, MistralTextChunk)]
    assert len(text_chunks) == 2
    inlined = text_chunks[1].text
    assert '-----BEGIN FILE' in inlined
    assert 'Dummy TXT file' in inlined
    assert '-----END FILE' in inlined
    assert text_document_content.media_type in inlined
    assert text_document_content.identifier in inlined


async def test_parameterized_media_type_text_file_inlined() -> None:
    """Test that a parameterized text-like media type is inlined as MistralTextChunk.

    Unit test, not VCR: `BinaryContent.from_data_uri` stores `application/json;charset=utf-8`
    verbatim, and before the classifier ignored parameters the mapping raised
    `NotImplementedError` for this content.
    """
    json_content = BinaryContent.from_data_uri('data:application/json;charset=utf-8;base64,eyJhIjogMX0=')
    m = MistralModel('mistral-large-2512', provider=MistralProvider(api_key='test-key'))

    messages = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'What is in this document?',
                        json_content,
                    ]
                )
            ]
        )
    ]

    mapped = await m._map_messages(messages, ModelRequestParameters())  # pyright: ignore[reportPrivateUsage]
    user_msg = mapped[0]
    assert isinstance(user_msg, UserMessage)
    assert user_msg.content is not None
    assert isinstance(user_msg.content, list)
    assert len(user_msg.content) == 2
    text_chunks = [chunk for chunk in user_msg.content if isinstance(chunk, MistralTextChunk)]
    assert len(text_chunks) == 2
    inlined = text_chunks[1].text
    assert '-----BEGIN FILE' in inlined
    assert '{"a": 1}' in inlined
    assert '-----END FILE' in inlined
    assert json_content.media_type in inlined
    assert json_content.identifier in inlined


async def test_document_url_force_download() -> None:
    """Test that force_download=True calls download_item for DocumentUrl PDF in MistralModel."""
    m = MistralModel('mistral-large-2512', provider=MistralProvider(api_key='test-key'))

    with patch('pydantic_ai.models.mistral.download_item', new_callable=AsyncMock) as mock_download:
        mock_download.return_value = {
            'data': 'data:application/pdf;base64,JVBERi0xLjQKJdPr6eEKMSAwIG9iago8PC9UeXBlL',
            'data_type': 'application/pdf',
        }

        messages = [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=[
                            'Test PDF',
                            DocumentUrl(
                                url='https://example.com/document.pdf',
                                media_type='application/pdf',
                                force_download=True,
                            ),
                        ]
                    )
                ]
            )
        ]

        await m._map_messages(messages, ModelRequestParameters())  # pyright: ignore[reportPrivateUsage]

        mock_download.assert_called_once()
        assert mock_download.call_args[0][0].url == 'https://example.com/document.pdf'
        assert mock_download.call_args[1]['data_format'] == 'base64_uri'


async def test_document_url_no_force_download() -> None:
    """Test that force_download=False does not call download_item for DocumentUrl PDF in MistralModel."""
    m = MistralModel('mistral-large-2512', provider=MistralProvider(api_key='test-key'))

    with patch('pydantic_ai.models.mistral.download_item', new_callable=AsyncMock) as mock_download:
        messages = [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=[
                            'Test PDF',
                            DocumentUrl(
                                url='https://example.com/document.pdf',
                                media_type='application/pdf',
                                force_download=False,
                            ),
                        ]
                    )
                ]
            )
        ]

        await m._map_messages(messages, ModelRequestParameters())  # pyright: ignore[reportPrivateUsage]

        mock_download.assert_not_called()


def test_map_content_concatenates_text_chunks() -> None:
    """Test that _map_content correctly concatenates multiple MistralTextChunks."""
    content: list[MistralContentChunk] = [
        MistralTextChunk(text='Hello'),
        MistralTextChunk(text=' world'),
    ]

    text, thinking = _map_content(content)

    assert text == 'Hello world'
    assert thinking == []


def test_get_timeout_ms() -> None:
    assert MistralModel._get_timeout_ms(None) is None  # pyright: ignore[reportPrivateUsage]
    assert MistralModel._get_timeout_ms(30) == 30000  # pyright: ignore[reportPrivateUsage]
    assert MistralModel._get_timeout_ms(1.5) == 1500  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(NotImplementedError, match=re.escape('Timeout object is not yet supported for MistralModel.')):
        MistralModel._get_timeout_ms(httpx2.Timeout(30))  # pyright: ignore[reportPrivateUsage]


def test_map_content_handles_reference_chunk() -> None:
    """Test that _map_content does not fail when encountering a MistralReferenceChunk."""
    content: list[MistralContentChunk] = [
        MistralTextChunk(text='Hello'),
        MistralReferenceChunk(reference_ids=[1, 2, 3]),
        MistralTextChunk(text=' world'),
    ]

    text, thinking = _map_content(content)

    assert text == 'Hello world'
    assert thinking == []


async def test_stream_cancel(allow_model_requests: None):
    stream = [text_chunk('hello '), text_chunk('world'), chunk([])]
    mock_client = MockMistralAI.create_stream_mock(stream)
    m = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(m)

    async with agent.run_stream('') as result:
        async for _ in result.stream_text(delta=True, debounce_by=None):  # pragma: no branch
            break
        await result.cancel()
        await result.cancel()  # double cancel is a no-op
        assert result.cancelled

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='hello ')],
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                model_name='gpt-4',
                model_id='mistral:mistral-large-latest',
                timestamp=IsDatetime(),
                provider_name='mistral',
                provider_url='https://api.mistral.ai',
                provider_details={'timestamp': IsDatetime()},
                provider_response_id='x',
                run_id=IsStr(),
                conversation_id=IsStr(),
                state='interrupted',
            ),
        ]
    )


async def test_mistral_empty_response_skipped_in_history(allow_model_requests: None):
    """An empty `ModelResponse(parts=[])` must not be sent back as an assistant message with
    neither content nor tool calls, which Mistral rejects with a 400. The agent graph retries
    empty responses by emitting a `RetryFeedbackPart`, relying on the model adapter to omit the
    empty response from the API payload.
    """
    completions = [
        completion_message(MistralAssistantMessage(content=None, role='assistant')),
        completion_message(MistralAssistantMessage(content='hello back', role='assistant')),
    ]
    mock_client = MockMistralAI.create_mock(completions)
    m = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(m)

    result = await agent.run('hello')
    assert result.output == 'hello back'

    # The empty response is omitted from the payload (no assistant message with neither content nor
    # tool calls, which would trigger a 400); the retry feedback is appended instead so the model can
    # self-correct. Mistral honors a mid-conversation system message, so the feedback keeps the
    # system voice rather than degrading to `<system>`-tagged user text.
    second_call_messages = get_mock_chat_completion_kwargs(mock_client)[1]['messages']
    assert not any(message.role == 'assistant' for message in second_call_messages)
    assert [message.role for message in second_call_messages] == ['user', 'system']
    assert second_call_messages[-1].content == snapshot('Please return text.')


#####################
## Reasoning effort
#####################

# Kwarg-level unit tests: the cassette matcher ignores the request body, so a mis-mapped
# `reasoning_effort` would replay green against a recording. The wire bodies themselves
# (mapped values, UNSET omission, magistral absence) are pinned in tests/test_thinking_wire_contract.py.


@pytest.mark.parametrize(
    'thinking,expected',
    [
        pytest.param(True, 'high', id='true'),
        pytest.param(False, 'none', id='false'),
        pytest.param('minimal', 'high', id='minimal'),
        pytest.param('low', 'high', id='low'),
        pytest.param('medium', 'high', id='medium'),
        pytest.param('high', 'high', id='high'),
        pytest.param('xhigh', 'high', id='xhigh'),
    ],
)
@pytest.mark.parametrize(
    'model_name',
    [
        'mistral-small-latest',
        # Aliases of Mistral Medium 3.5 and Small 4, which reason only when asked to.
        'magistral-medium-latest',
        'magistral-small-latest',
    ],
)
async def test_reasoning_effort_with_unified_thinking(
    allow_model_requests: None, thinking: ThinkingLevel, expected: str, model_name: str
) -> None:
    """Unified `thinking` values map to Mistral's `reasoning_effort` ('high' for any enabled level, 'none' only for `False`)."""
    c = completion_message(MistralAssistantMessage(content='thought deeply', role='assistant'))
    mock_client = MockMistralAI(completions=c)
    m = MistralModel(model_name, provider=MistralProvider(mistral_client=cast(Mistral, mock_client)))
    agent = Agent(m)

    result = await agent.run('hello', model_settings=MistralModelSettings(thinking=thinking))
    assert result.output == 'thought deeply'
    assert mock_client.chat_completion_kwargs[-1]['reasoning_effort'] == expected


async def test_reasoning_effort_not_sent_for_unsupported_model(allow_model_requests: None) -> None:
    """`thinking` is silently ignored on models without adjustable reasoning, so `reasoning_effort` stays UNSET."""
    c = completion_message(MistralAssistantMessage(content='hello', role='assistant'))
    mock_client = MockMistralAI(completions=c)
    m = MistralModel('mistral-large-2512', provider=MistralProvider(mistral_client=cast(Mistral, mock_client)))
    agent = Agent(m)

    result = await agent.run('hello', model_settings=MistralModelSettings(thinking='high'))
    assert result.output == 'hello'
    assert isinstance(mock_client.chat_completion_kwargs[-1]['reasoning_effort'], MistralUnset)


@pytest.mark.parametrize('thinking', [True, False, 'minimal', 'low', 'medium', 'high', 'xhigh'])
async def test_reasoning_effort_not_sent_for_always_on_model(
    allow_model_requests: None, thinking: ThinkingLevel
) -> None:
    """A dated `magistral` id always reasons and has no effort knob, so `reasoning_effort` is never sent,
    not even for `False`: there is nothing to turn down."""
    c = completion_message(MistralAssistantMessage(content='hello', role='assistant'))
    mock_client = MockMistralAI(completions=c)
    m = MistralModel('magistral-medium-2509', provider=MistralProvider(mistral_client=cast(Mistral, mock_client)))
    agent = Agent(m)

    result = await agent.run('hello', model_settings=MistralModelSettings(thinking=thinking))
    assert result.output == 'hello'
    assert isinstance(mock_client.chat_completion_kwargs[-1]['reasoning_effort'], MistralUnset)


@pytest.mark.parametrize(
    'model_name', ['mistral-small-latest', 'mistral-large-4', 'deepseek-v4-1-flash-1017', 'zai-glm-5-3']
)
async def test_reasoning_effort_not_sent_without_config(allow_model_requests: None, model_name: str) -> None:
    """Without any thinking config, reasoning_effort should be UNSET."""
    c = completion_message(MistralAssistantMessage(content='hello', role='assistant'))
    mock_client = MockMistralAI(completions=c)
    m = MistralModel(model_name, provider=MistralProvider(mistral_client=cast(Mistral, mock_client)))
    agent = Agent(m)

    result = await agent.run('hello')
    assert result.output == 'hello'
    assert isinstance(mock_client.chat_completion_kwargs[-1]['reasoning_effort'], MistralUnset)


@pytest.mark.parametrize(
    'model_name, thinking, expected',
    [
        pytest.param('mistral-small-latest', 'high', 'high', id='small-4-high'),
        pytest.param('mistral-large-4', False, 'low', id='large-4-disable'),
        pytest.param('deepseek-v4-1-flash-1017', 'max', 'xhigh', id='deepseek-v4-1-flash-max'),
        pytest.param('zai-glm-5-3', False, 'low', id='glm-5-3-disable'),
    ],
)
async def test_reasoning_effort_stream_with_unified_thinking(
    allow_model_requests: None, model_name: str, thinking: ThinkingLevel, expected: str
) -> None:
    """Unified `thinking` maps to the same `reasoning_effort` in streaming mode as in `request`."""
    stream = [text_chunk('hello '), text_chunk('world', finish_reason='stop')]
    mock_client = MockMistralAI(stream=stream)
    m = MistralModel(model_name, provider=MistralProvider(mistral_client=cast(Mistral, mock_client)))
    agent = Agent(m)

    async with agent.run_stream('hello', model_settings=MistralModelSettings(thinking=thinking)) as result:
        text = await result.get_output()
    assert text == 'hello world'
    assert mock_client.chat_completion_kwargs[-1]['reasoning_effort'] == expected


@pytest.mark.parametrize('model_name', ['mistral-small-latest', 'mistral-large-4'])
async def test_reasoning_effort_stream_not_sent_without_config(allow_model_requests: None, model_name: str) -> None:
    """Without any thinking config, reasoning_effort should be UNSET in streaming mode."""
    stream = [text_chunk('hello', finish_reason='stop')]
    mock_client = MockMistralAI(stream=stream)
    m = MistralModel(model_name, provider=MistralProvider(mistral_client=cast(Mistral, mock_client)))
    agent = Agent(m)

    async with agent.run_stream('hello') as result:
        text = await result.get_output()
    assert text == 'hello'
    assert isinstance(mock_client.chat_completion_kwargs[-1]['reasoning_effort'], MistralUnset)


async def test_reasoning_effort_stream_with_tools(allow_model_requests: None) -> None:
    """`thinking=False` sends `reasoning_effort='none'` on every request of a streamed tool-call round trip."""
    streams = [
        [
            func_chunk(
                [
                    MistralToolCall(
                        id='1',
                        function=MistralFunctionCall(arguments='{"loc_name": "London"}', name='get_location'),
                        type='function',
                    )
                ],
                finish_reason='tool_calls',
            )
        ],
        [text_chunk('done', finish_reason='stop')],
    ]
    mock_client = MockMistralAI(stream=streams)
    m = MistralModel('mistral-small-latest', provider=MistralProvider(mistral_client=cast(Mistral, mock_client)))
    agent = Agent(m)

    @agent.tool_plain
    async def get_location(loc_name: str) -> str:
        return json.dumps({'lat': 51, 'lng': 0})

    async with agent.run_stream('hello', model_settings=MistralModelSettings(thinking=False)) as result:
        text = await result.get_output()
    assert text == 'done'
    assert len(mock_client.chat_completion_kwargs) == 2
    assert all(kwargs['reasoning_effort'] == 'none' for kwargs in mock_client.chat_completion_kwargs)


@pytest.mark.parametrize('model_name', ['mistral-large-4', 'mistral-large-4-0'])
@pytest.mark.parametrize(
    'thinking, expected_reasoning_effort',
    [
        (False, 'low'),
        ('minimal', 'low'),
        ('low', 'low'),
        ('medium', 'medium'),
        (True, 'high'),
        ('high', 'high'),
        ('xhigh', 'high'),
        ('max', 'high'),
    ],
)
async def test_large4_requested_efforts_map_to_closest_supported_level(
    allow_model_requests: None, model_name: str, thinking: ThinkingLevel, expected_reasoning_effort: str
) -> None:
    """Large 4 accepts `'low'`/`'medium'`/`'high'` and can't turn reasoning off, so `thinking=False` sends `'low'`.

    A unit test, so every level on both ids is pinned without a recording each; `test_thinking_wire_contract.py`
    records the `False`, `'medium'` and unset cases against the API.
    """
    c = completion_message(MistralAssistantMessage(content='thought deeply', role='assistant'))
    mock_client = MockMistralAI(completions=c)
    m = MistralModel(model_name, provider=MistralProvider(mistral_client=cast(Mistral, mock_client)))
    agent = Agent(m)

    result = await agent.run('hello', model_settings=MistralModelSettings(thinking=thinking))
    assert result.output == 'thought deeply'
    assert mock_client.chat_completion_kwargs[-1]['reasoning_effort'] == expected_reasoning_effort


@pytest.mark.parametrize(
    'thinking, expected_reasoning_effort',
    [
        (False, 'none'),
        ('minimal', 'low'),
        ('low', 'low'),
        ('medium', 'high'),
        (True, 'high'),
        ('high', 'high'),
        ('xhigh', 'xhigh'),
        ('max', 'xhigh'),
    ],
)
async def test_deepseek_v4_1_flash_requested_efforts_map_to_closest_supported_level(
    allow_model_requests: None, thinking: ThinkingLevel, expected_reasoning_effort: str
) -> None:
    """DeepSeek V4.1 Flash on Mistral accepts `'none'`/`'low'`/`'high'`/`'xhigh'`, so `thinking=False` sends `'none'`.

    The API also accepts `'max'`, which the pinned `mistralai` can't send, so `'max'` sends `'xhigh'`.
    A unit test, so every level is pinned without a recording each; `test_thinking_wire_contract.py` records the
    `True`, `False` and `'max'` cases against the API.
    """
    c = completion_message(MistralAssistantMessage(content='thought deeply', role='assistant'))
    mock_client = MockMistralAI(completions=c)
    m = MistralModel('deepseek-v4-1-flash-1017', provider=MistralProvider(mistral_client=cast(Mistral, mock_client)))
    agent = Agent(m)

    result = await agent.run('hello', model_settings=MistralModelSettings(thinking=thinking))
    assert result.output == 'thought deeply'
    assert mock_client.chat_completion_kwargs[-1]['reasoning_effort'] == expected_reasoning_effort


@pytest.mark.parametrize(
    'model_name', ['zai-glm-5-3', 'zai-glm-5-3-flash', 'zai-glm-5', 'zai-glm-latest', 'glm-5-latest']
)
@pytest.mark.parametrize(
    'thinking, expected_reasoning_effort',
    [
        (False, 'low'),
        ('minimal', 'low'),
        ('low', 'low'),
        ('medium', 'high'),
        (True, 'high'),
        ('high', 'high'),
        ('xhigh', 'high'),
        ('max', 'high'),
    ],
)
async def test_glm_5_3_requested_efforts_map_to_closest_supported_level(
    allow_model_requests: None, model_name: str, thinking: ThinkingLevel, expected_reasoning_effort: str
) -> None:
    """GLM-5.3 on Mistral accepts `'low'`/`'high'` and can't turn reasoning off, so `thinking=False` sends `'low'`.

    The API also accepts `'max'`, which the pinned `mistralai` can't send, so `'max'` sends `'high'`.
    A unit test, so every level on every id is pinned without a recording each; `test_thinking_wire_contract.py`
    records the `False` case on each id against the API.
    """
    c = completion_message(MistralAssistantMessage(content='thought deeply', role='assistant'))
    mock_client = MockMistralAI(completions=c)
    m = MistralModel(model_name, provider=MistralProvider(mistral_client=cast(Mistral, mock_client)))
    agent = Agent(m)

    result = await agent.run('hello', model_settings=MistralModelSettings(thinking=thinking))
    assert result.output == 'thought deeply'
    assert mock_client.chat_completion_kwargs[-1]['reasoning_effort'] == expected_reasoning_effort


@pytest.mark.parametrize(
    'reasoning_efforts, thinking, expected_reasoning_effort',
    [
        pytest.param(frozenset({'none', 'high'}), False, 'none', id='false-none-accepted'),
        pytest.param(frozenset({'none', 'high'}), 'low', 'high', id='lowest-at-or-above'),
        pytest.param(frozenset({'low', 'medium'}), 'high', 'medium', id='highest-below'),
        pytest.param(frozenset({'none', 'low', 'high', 'xhigh'}), 'xhigh', 'xhigh', id='xhigh-accepted'),
        pytest.param(frozenset({'none', 'low', 'high', 'xhigh'}), 'max', 'xhigh', id='max-asks-for-xhigh'),
        pytest.param(frozenset({'low', 'xhigh'}), 'high', 'xhigh', id='high-lowest-above'),
        pytest.param(frozenset({'minimal', 'high'}), 'minimal', 'minimal', id='minimal-accepted'),
        pytest.param(frozenset({'minimal', 'high'}), False, 'minimal', id='false-lowest-minimal'),
    ],
)
async def test_reasoning_efforts_profile_override(
    allow_model_requests: None,
    reasoning_efforts: frozenset[MistralReasoningEffort],
    thinking: ThinkingLevel,
    expected_reasoning_effort: str,
) -> None:
    """A user's `profile=` overrides the provider's `mistral_reasoning_efforts`.

    A unit test: these effort sets come only from a user `profile=`, which no Mistral model serves to record.
    """
    c = completion_message(MistralAssistantMessage(content='thought deeply', role='assistant'))
    mock_client = MockMistralAI(completions=c)
    m = MistralModel(
        'mistral-large-4',
        provider=MistralProvider(mistral_client=cast(Mistral, mock_client)),
        profile=MistralModelProfile(mistral_reasoning_efforts=reasoning_efforts),
    )
    agent = Agent(m)

    result = await agent.run('hello', model_settings=MistralModelSettings(thinking=thinking))
    assert result.output == 'thought deeply'
    assert mock_client.chat_completion_kwargs[-1]['reasoning_effort'] == expected_reasoning_effort


async def test_empty_reasoning_efforts_omits_reasoning_effort(allow_model_requests: None) -> None:
    """A profile that accepts no `reasoning_effort` value sends none.

    A unit test: an empty effort set comes only from a user `profile=`, which no Mistral model serves to record.
    """
    c = completion_message(MistralAssistantMessage(content='thought deeply', role='assistant'))
    mock_client = MockMistralAI(completions=c)
    m = MistralModel(
        'mistral-large-4',
        provider=MistralProvider(mistral_client=cast(Mistral, mock_client)),
        profile=MistralModelProfile(mistral_reasoning_efforts=frozenset()),
    )
    agent = Agent(m)

    result = await agent.run('hello', model_settings=MistralModelSettings(thinking=True))
    assert result.output == 'thought deeply'
    assert isinstance(mock_client.chat_completion_kwargs[-1]['reasoning_effort'], MistralUnset)


@pytest.mark.parametrize(
    'reasoning_efforts, thinking, expected_reasoning_effort',
    [
        pytest.param(frozenset({'none', 'high'}), False, 'none', id='false-none-accepted'),
        pytest.param(frozenset({'none', 'high'}), 'low', 'high', id='lowest-at-or-above'),
        pytest.param(frozenset({'low', 'medium'}), 'high', 'medium', id='highest-below'),
        pytest.param(frozenset({'none', 'low', 'high', 'xhigh'}), 'max', 'xhigh', id='max-asks-for-xhigh'),
        pytest.param(frozenset[str](), True, None, id='empty-omits'),
    ],
)
async def test_reasoning_efforts_profile_override_stream(
    allow_model_requests: None,
    reasoning_efforts: frozenset[MistralReasoningEffort],
    thinking: ThinkingLevel,
    expected_reasoning_effort: str | None,
) -> None:
    """A user's `profile=` sets `reasoning_effort` in streaming mode as in `request`; `None` expects it omitted.

    A unit test: these effort sets come only from a user `profile=`, which no Mistral model serves to record.
    """
    stream = [text_chunk('hello '), text_chunk('world', finish_reason='stop')]
    mock_client = MockMistralAI(stream=stream)
    m = MistralModel(
        'mistral-large-4',
        provider=MistralProvider(mistral_client=cast(Mistral, mock_client)),
        profile=MistralModelProfile(mistral_reasoning_efforts=reasoning_efforts),
    )
    agent = Agent(m)

    async with agent.run_stream('hello', model_settings=MistralModelSettings(thinking=thinking)) as result:
        text = await result.get_output()
    assert text == 'hello world'
    sent = mock_client.chat_completion_kwargs[-1]['reasoning_effort']
    assert (None if isinstance(sent, MistralUnset) else sent) == expected_reasoning_effort


#####################
## Prompt cache key / parallel tool calls
#####################


async def test_prompt_cache_key_sent(allow_model_requests: None) -> None:
    """`mistral_prompt_cache_key` reaches the SDK call when set.

    Asserts on `MockMistralAI.chat_completion_kwargs` (pre-serialization SDK kwargs) rather than
    a VCR cassette, since the cassette only captures the serialized HTTP body and can't
    distinguish an omitted kwarg from one explicitly set to its default.
    """
    c = completion_message(MistralAssistantMessage(content='hello', role='assistant'))
    mock_client = MockMistralAI(completions=c)
    m = MistralModel('mistral-small-latest', provider=MistralProvider(mistral_client=cast(Mistral, mock_client)))
    agent = Agent(m)

    result = await agent.run('hello', model_settings=MistralModelSettings(mistral_prompt_cache_key='conv-123'))
    assert result.output == 'hello'
    assert mock_client.chat_completion_kwargs[-1]['prompt_cache_key'] == 'conv-123'


async def test_prompt_cache_key_unset_without_config(allow_model_requests: None) -> None:
    """Without `mistral_prompt_cache_key`, `prompt_cache_key` stays `UNSET`.

    Asserts on `MockMistralAI.chat_completion_kwargs` (pre-serialization SDK kwargs) rather than
    a VCR cassette, since the cassette only captures the serialized HTTP body and can't
    distinguish an omitted kwarg from one explicitly set to its default.
    """
    c = completion_message(MistralAssistantMessage(content='hello', role='assistant'))
    mock_client = MockMistralAI(completions=c)
    m = MistralModel('mistral-small-latest', provider=MistralProvider(mistral_client=cast(Mistral, mock_client)))
    agent = Agent(m)

    result = await agent.run('hello')
    assert result.output == 'hello'
    assert isinstance(mock_client.chat_completion_kwargs[-1]['prompt_cache_key'], MistralUnset)


async def test_prompt_cache_key_stream(allow_model_requests: None) -> None:
    """`mistral_prompt_cache_key` reaches the SDK call in streaming mode too, and stays `UNSET` by default.

    Asserts on `MockMistralAI.chat_completion_kwargs` (pre-serialization SDK kwargs) rather than
    a VCR cassette, since the cassette only captures the serialized HTTP body and can't
    distinguish an omitted kwarg from one explicitly set to its default.
    """
    stream = [text_chunk('hello', finish_reason='stop')]
    mock_client = MockMistralAI(stream=stream)
    m = MistralModel('mistral-small-latest', provider=MistralProvider(mistral_client=cast(Mistral, mock_client)))
    agent = Agent(m)

    async with agent.run_stream('hello') as result:
        await result.get_output()
    assert isinstance(mock_client.chat_completion_kwargs[-1]['prompt_cache_key'], MistralUnset)

    async with agent.run_stream(
        'hello', model_settings=MistralModelSettings(mistral_prompt_cache_key='conv-123')
    ) as result:
        text = await result.get_output()
    assert text == 'hello'
    assert mock_client.chat_completion_kwargs[-1]['prompt_cache_key'] == 'conv-123'


async def test_parallel_tool_calls_sent(allow_model_requests: None) -> None:
    """`parallel_tool_calls` reaches the SDK call when set, and is `None` (omitted by the SDK) by default.

    Asserts on `MockMistralAI.chat_completion_kwargs` (pre-serialization SDK kwargs) rather than
    a VCR cassette, since the cassette only captures the serialized HTTP body and can't
    distinguish an omitted kwarg from one explicitly set to its default.
    """
    c = completion_message(MistralAssistantMessage(content='hello', role='assistant'))
    mock_client = MockMistralAI(completions=c)
    m = MistralModel('mistral-small-latest', provider=MistralProvider(mistral_client=cast(Mistral, mock_client)))
    agent = Agent(m)

    result = await agent.run('hello')
    assert result.output == 'hello'
    assert mock_client.chat_completion_kwargs[-1]['parallel_tool_calls'] is None

    result = await agent.run('hello', model_settings=MistralModelSettings(parallel_tool_calls=False))
    assert result.output == 'hello'
    assert mock_client.chat_completion_kwargs[-1]['parallel_tool_calls'] is False


async def test_parallel_tool_calls_stream(allow_model_requests: None) -> None:
    """`parallel_tool_calls` reaches the SDK call in streaming mode too, and is `None` by default.

    Asserts on `MockMistralAI.chat_completion_kwargs` (pre-serialization SDK kwargs) rather than
    a VCR cassette, since the cassette only captures the serialized HTTP body and can't
    distinguish an omitted kwarg from one explicitly set to its default.
    """
    stream = [text_chunk('hello', finish_reason='stop')]
    mock_client = MockMistralAI(stream=stream)
    m = MistralModel('mistral-small-latest', provider=MistralProvider(mistral_client=cast(Mistral, mock_client)))
    agent = Agent(m)

    async with agent.run_stream('hello') as result:
        await result.get_output()
    assert mock_client.chat_completion_kwargs[-1]['parallel_tool_calls'] is None

    async with agent.run_stream('hello', model_settings=MistralModelSettings(parallel_tool_calls=True)) as result:
        text = await result.get_output()
    assert text == 'hello'
    assert mock_client.chat_completion_kwargs[-1]['parallel_tool_calls'] is True


# Opted in, and the cassette was recorded with the described options in the request, so the recording only
# matches what the code sends while the enum keeps opting in.
class TicketPriority(UseEnumMemberDocstrings, str, Enum):  # noqa: UP042
    """How urgent the ticket is."""

    low = 'low'
    """Can wait a week."""
    high = 'high'
    """Needs attention today."""


@pytest.mark.vcr()
async def test_mistral_enum_member_docstrings_reach_the_wire(
    allow_model_requests: None, mistral_api_key: str, request_capture: RequestCapture
):
    """A documented enum goes to Mistral as `anyOf` of `const`s with descriptions, and the model calls with one."""
    provider = MistralProvider(api_key=mistral_api_key, http_client=request_capture.client)
    agent = Agent(
        MistralModel('mistral-small-latest', provider=provider), instructions='Set the priority of the ticket.'
    )

    @agent.tool_plain
    def set_priority(priority: TicketPriority) -> str:
        return f'Priority set to {priority.value}.'

    result = await agent.run('Production is down for every customer.')
    calls = [
        part
        for message in result.all_messages()
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]
    assert calls[0].args_as_dict() == {'priority': 'high'}
    body = request_capture.body('/chat/completions')
    assert cast(list[dict[str, Any]], body['tools'])[0]['function']['parameters'] == snapshot(
        {
            '$defs': {
                'TicketPriority': {
                    'anyOf': [
                        {'const': 'low', 'description': 'Can wait a week.'},
                        {'const': 'high', 'description': 'Needs attention today.'},
                    ],
                    'description': 'How urgent the ticket is.',
                    'title': 'TicketPriority',
                    'type': 'string',
                }
            },
            'additionalProperties': False,
            'properties': {'priority': {'$ref': '#/$defs/TicketPriority'}},
            'required': ['priority'],
            'type': 'object',
        }
    )


class _MeetingSlot(BaseModel):
    start: str
    end: str


@pytest.mark.vcr()
async def test_mistral_glm_5_3_alias_gets_nested_tool_args_as_objects(
    allow_model_requests: None, mistral_api_key: str, request_capture: RequestCapture
):
    """`zai-glm-latest` is GLM-5.3 on Mistral's API, which stringifies a nested argument whose schema is a `$ref`.

    The tool schema goes out with `$defs` inlined, so the nested argument comes back as an object and validates.
    See https://github.com/pydantic/pydantic-ai/issues/10243.
    """
    provider = MistralProvider(api_key=mistral_api_key, http_client=request_capture.client)
    agent = Agent(MistralModel('zai-glm-latest', provider=provider), retries=0)
    meetings: list[tuple[str, dict[str, str]]] = []

    @agent.tool_plain
    def schedule(title: str, slot: _MeetingSlot) -> str:
        """Schedule a meeting in the given slot."""
        meetings.append((title, slot.model_dump()))
        return 'scheduled'

    result = await agent.run(
        'Schedule "Design review" on 2030-03-04 from 10:00 to 10:30 UTC. Call the tool, then reply done.'
    )

    assert result.output
    assert meetings == snapshot([('Design review', {'start': '2030-03-04T10:00:00Z', 'end': '2030-03-04T10:30:00Z'})])
    assert request_capture.body('/chat/completions')['tools'] == snapshot(
        [
            {
                'function': {
                    'name': 'schedule',
                    'parameters': {
                        'additionalProperties': False,
                        'properties': {
                            'title': {'type': 'string'},
                            'slot': {
                                'properties': {'start': {'type': 'string'}, 'end': {'type': 'string'}},
                                'required': ['start', 'end'],
                                'title': '_MeetingSlot',
                                'type': 'object',
                            },
                        },
                        'required': ['title', 'slot'],
                        'type': 'object',
                    },
                    'description': 'Schedule a meeting in the given slot.',
                },
                'type': 'function',
            }
        ]
    )


def _tool_call_ids_on_the_wire(body: dict[str, Any]) -> list[tuple[str, list[str]]]:
    """Each message's role with the tool call IDs it carries: an assistant's calls, or a tool message's answer."""
    ids: list[tuple[str, list[str]]] = []
    for message in cast(list[dict[str, Any]], body['messages']):
        if tool_calls := cast(list[dict[str, Any]], message.get('tool_calls') or []):
            ids.append((message['role'], [call['id'] for call in tool_calls]))
        elif message['role'] == 'tool':
            ids.append(('tool', [message['tool_call_id']]))
    return ids


@pytest.mark.vcr()
async def test_mistral_foreign_tool_call_ids_are_rewritten(
    allow_model_requests: None, mistral_api_key: str, request_capture: RequestCapture
):
    """A history with IDs from other providers and Pydantic AI continues on a model that only takes 9 alphanumerics.

    `voxtral-small` rejects every other ID with a 400. The rewrite is a function of the history, so a second
    request over the same history sends the same bytes, and the stored history keeps its original IDs.
    """
    provider = MistralProvider(api_key=mistral_api_key, http_client=request_capture.client)
    agent = Agent(MistralModel('voxtral-small-latest', provider=provider))

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return f'Sunny in {city}.'  # pragma: no cover

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='What is the weather in Paris, London and Berlin?')]),
        ModelResponse(
            parts=[
                ToolCallPart('get_weather', {'city': 'Paris'}, tool_call_id='call_abc123def456ghi789jkl012'),
                ToolCallPart('get_weather', {'city': 'Londres'}, tool_call_id='toolu_01A09q90qw90lq917835lq9'),
                ToolCallPart('get_weather', {'city': 'Berlin'}, tool_call_id='pyd_ai_0123456789abcdef0123456789abcdef'),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart('get_weather', 'Sunny, 21C', tool_call_id='call_abc123def456ghi789jkl012'),
                ToolReturnPart(
                    'get_weather',
                    'Use the English city name.',
                    tool_call_id='toolu_01A09q90qw90lq917835lq9',
                    outcome='retried',
                ),
                ToolReturnPart('get_weather', 'Cloudy, 15C', tool_call_id='pyd_ai_0123456789abcdef0123456789abcdef'),
            ]
        ),
        ModelResponse(parts=[ToolCallPart('get_weather', {'city': 'London'}, tool_call_id='aB3dE5gH9')]),
        ModelRequest(parts=[ToolReturnPart('get_weather', 'Rainy, 12C', tool_call_id='aB3dE5gH9')]),
    ]

    prompt = 'Summarize the weather in those three cities in one sentence, without calling tools.'
    first = await agent.run(prompt, message_history=history)
    second = await agent.run(prompt, message_history=history)

    assert first.output and second.output
    first_body, _ = request_capture.bodies('/chat/completions')
    # The valid ID passes through, the others become hashes, and every call still pairs with its answer.
    assert _tool_call_ids_on_the_wire(first_body) == snapshot(
        [
            ('assistant', ['2pESUE4jw', 'l4LUGq9qS', '9qOPVjwIC']),
            ('tool', ['2pESUE4jw']),
            ('tool', ['l4LUGq9qS']),
            ('tool', ['9qOPVjwIC']),
            ('assistant', ['aB3dE5gH9']),
            ('tool', ['aB3dE5gH9']),
        ]
    )
    assert request_capture.raw_bodies[0] == request_capture.raw_bodies[1]
    assert [part.tool_call_id for part in history[1].parts if isinstance(part, ToolCallPart)] == [
        'call_abc123def456ghi789jkl012',
        'toolu_01A09q90qw90lq917835lq9',
        'pyd_ai_0123456789abcdef0123456789abcdef',
    ]


@pytest.mark.vcr()
async def test_mistral_tool_result_tags_name_the_rewritten_tool_call_id(
    allow_model_requests: None, mistral_api_key: str, request_capture: RequestCapture, image_content: BinaryImage
):
    """The `<pyai:tool_result>` tags framing a tool's image name the same rewritten ID as the call and its tool message."""
    provider = MistralProvider(api_key=mistral_api_key, http_client=request_capture.client)
    agent = Agent(MistralModel('mistral-small-latest', provider=provider))

    @agent.tool_plain
    def get_image() -> BinaryImage:
        return image_content  # pragma: no cover

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Get the image.')]),
        ModelResponse(parts=[ToolCallPart('get_image', {}, tool_call_id='call_abc123def456ghi789jkl012')]),
        ModelRequest(parts=[ToolReturnPart('get_image', image_content, tool_call_id='call_abc123def456ghi789jkl012')]),
    ]

    result = await agent.run('Which fruit is in the image? Answer in one word.', message_history=history)

    assert result.output
    body = request_capture.body('/chat/completions')
    assert _tool_call_ids_on_the_wire(body) == snapshot([('assistant', ['2pESUE4jw']), ('tool', ['2pESUE4jw'])])
    tags = [
        chunk['text']
        for message in cast(list[dict[str, Any]], body['messages'])
        if message['role'] == 'user' and isinstance(message['content'], list)
        for chunk in cast(list[dict[str, Any]], message['content'])
        if chunk['type'] == 'text' and chunk['text'].startswith('<pyai:tool_result')
    ]
    assert tags == [
        f'<pyai:tool_result tool_name="get_image" tool_call_id="2pESUE4jw" file_id="{image_content.identifier}">'
    ]


def _tool_then_user_history() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(content='What is the weather in Paris and London?')]),
        ModelResponse(
            parts=[
                ToolCallPart('get_weather', {'city': 'Paris'}, tool_call_id='aB3dE5gH9'),
                ToolCallPart('get_weather', {'city': 'London'}, tool_call_id='kL7mN2pQ4'),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart('get_weather', 'Sunny, 21C', tool_call_id='aB3dE5gH9'),
                ToolReturnPart('get_weather', 'Rainy, 12C', tool_call_id='kL7mN2pQ4'),
            ]
        ),
    ]


def _roles_on_the_wire(body: dict[str, Any]) -> list[str]:
    return [message['role'] for message in cast(list[dict[str, Any]], body['messages'])]


@pytest.mark.vcr()
async def test_mistral_api_accepts_user_message_after_tool_message(
    allow_model_requests: None, mistral_api_key: str, request_capture: RequestCapture
):
    """Mistral's own API takes a `user` message right after a `tool` message, so no assistant separator is sent."""
    provider = MistralProvider(api_key=mistral_api_key, http_client=request_capture.client)
    agent = Agent(MistralModel('mistral-small-latest', provider=provider))

    result = await agent.run(
        'Now answer in one word: should I bring a jacket?', message_history=_tool_then_user_history()
    )

    assert result.output
    assert _roles_on_the_wire(request_capture.body('/chat/completions')) == snapshot(
        ['user', 'assistant', 'tool', 'tool', 'user']
    )


_SEPARATED_ROLES = ['user', 'assistant', 'tool', 'tool', 'assistant', 'user']
_ADJACENT_ROLES = ['user', 'assistant', 'tool', 'tool', 'user']


@pytest.mark.parametrize(
    ('base_url', 'supports_user_after_tool', 'expected_roles'),
    [
        pytest.param('https://api.mistral.ai', None, _ADJACENT_ROLES, id='mistral-api'),
        pytest.param('https://mistral.example.com/v1', None, _SEPARATED_ROLES, id='custom-base-url'),
        pytest.param('https://api.mistral.ai', False, _SEPARATED_ROLES, id='mistral-api-profile-off'),
        pytest.param('https://mistral.example.com/v1', True, _ADJACENT_ROLES, id='custom-base-url-profile-on'),
    ],
)
async def test_user_message_after_tool_message_separator(
    allow_model_requests: None, base_url: str, supports_user_after_tool: bool | None, expected_roles: list[str]
):
    """Any host but Mistral's own API keeps the `'OK'` separator, and an explicit profile value wins either way.

    Not a VCR test: the custom base URL has no real endpoint to record against, and the cassette matchers don't key on
    the request body, so a recording wouldn't catch a change to the outbound message roles this asserts.
    """
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                'id': '1',
                'object': 'chat.completion',
                'created': 0,
                'model': 'mistral-small-latest',
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'Yes.'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
            },
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        provider = MistralProvider(api_key='test-key', http_client=http_client, base_url=base_url)
        profile = (
            None
            if supports_user_after_tool is None
            else MistralModelProfile(mistral_supports_user_message_after_tool_message=supports_user_after_tool)
        )
        agent = Agent(MistralModel('mistral-small-latest', provider=provider, profile=profile))
        await agent.run('Should I bring a jacket?', message_history=_tool_then_user_history())

    messages = cast(list[dict[str, Any]], bodies[0]['messages'])
    assert [message['role'] for message in messages] == expected_roles
    separators = [
        message['content'] for message in messages if message['role'] == 'assistant' and not message.get('tool_calls')
    ]
    assert separators == ([[{'type': 'text', 'text': 'OK'}]] if expected_roles == _SEPARATED_ROLES else [])


def test_provider_profile_sets_user_message_after_tool_message():
    """A provider whose profile sets the flag decides it, whatever the host.

    Not a VCR test: profile precedence is resolved when the model is built, before any request, so a cassette can't
    observe it.
    """

    class StrictMistralProvider(MistralProvider):
        @staticmethod
        def model_profile(model_name: str) -> ModelProfile:
            return merge_profile(
                MistralProvider.model_profile(model_name),
                MistralModelProfile(mistral_supports_user_message_after_tool_message=False),
            )

    model = MistralModel('mistral-small-latest', provider=StrictMistralProvider(api_key='test-key'))
    assert model.base_url == 'https://api.mistral.ai'
    assert model.profile.get('mistral_supports_user_message_after_tool_message') is False


@pytest.mark.vcr()
async def test_mistral_text_only_model_gets_a_note_for_a_tool_image(
    allow_model_requests: None, mistral_api_key: str, request_capture: RequestCapture, image_content: BinaryImage
):
    """Codestral takes no images: Mistral's API answers one with a 400 ("Image input is not enabled for this model").

    So the image a tool returned is replaced by a note in the request, and the run goes on.
    `test_mistral_tool_result_tags_name_the_rewritten_tool_call_id` covers a model that is sent the image.
    """
    provider = MistralProvider(api_key=mistral_api_key, http_client=request_capture.client)
    agent = Agent(MistralModel('codestral-latest', provider=provider))

    @agent.tool_plain
    def get_image() -> BinaryImage:
        return image_content  # pragma: no cover

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Get the image.')]),
        ModelResponse(parts=[ToolCallPart('get_image', {}, tool_call_id='aB3dE5gH9')]),
        ModelRequest(parts=[ToolReturnPart('get_image', image_content, tool_call_id='aB3dE5gH9')]),
    ]

    result = await agent.run('Could you see the image? Answer in one sentence.', message_history=history)

    assert result.output
    assert request_capture.body('/chat/completions')['messages'] == snapshot(
        [
            {'content': 'Get the image.', 'role': 'user'},
            {
                'role': 'assistant',
                'content': [],
                'tool_calls': [
                    {
                        'function': {'name': 'get_image', 'arguments': '{}'},
                        'id': 'aB3dE5gH9',
                        'type': 'function',
                        'index': 0,
                    }
                ],
                'prefix': False,
            },
            {
                'content': 'File 241a70 (image/jpeg, 98,572 bytes) was not sent: this model cannot read images.',
                'role': 'tool',
                'tool_call_id': 'aB3dE5gH9',
            },
            {'content': 'Could you see the image? Answer in one sentence.', 'role': 'user'},
        ]
    )


async def test_empty_choices_raise_model_empty_response_error(allow_model_requests: None):
    """A completion without choices is a model error, so `FallbackModel` falls back on it, rather than an `AssertionError`.

    Mocked because no provider returns a completion without choices on demand.
    """
    response = completion_message(MistralAssistantMessage(content='unused'))
    response.choices = []
    model = MistralModel(
        'mistral-large-latest', provider=MistralProvider(mistral_client=MockMistralAI.create_mock(response))
    )

    with pytest.raises(ModelEmptyResponseError, match='Empty response from mistral: no choices') as exc_info:
        await Agent(model).run('hello')
    assert exc_info.value.model_name == 'mistral-large-latest'
    assert exc_info.value.body == snapshot(
        {
            'id': '123',
            'object': 'chat.completion',
            'model': 'mistral-large-123',
            'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 1},
            'created': 1704067200,
            'choices': [],
        }
    )


async def test_choice_without_message_raises_model_empty_response_error(allow_model_requests: None):
    """Mocked because no provider returns a choice without a message on demand."""
    response = completion_message(MistralAssistantMessage(content='unused'))
    response.choices[0].message = None
    model = MistralModel(
        'mistral-large-latest', provider=MistralProvider(mistral_client=MockMistralAI.create_mock(response))
    )

    with pytest.raises(ModelEmptyResponseError, match='Unexpected empty response message from Mistral') as exc_info:
        await Agent(model).run('hello')
    assert exc_info.value.body == snapshot(
        {
            'id': '123',
            'object': 'chat.completion',
            'model': 'mistral-large-123',
            'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 1},
            'created': 1704067200,
            'choices': [{'index': 0, 'finish_reason': 'stop'}],
        }
    )


async def test_empty_stream_raises_model_empty_response_error(allow_model_requests: None):
    """Mocked because no provider sends an empty stream on demand."""
    mock_client = MockMistralAI.create_stream_mock([[]])
    model = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))

    with pytest.raises(ModelEmptyResponseError, match='Streamed response ended without content or tool calls'):
        async with Agent(model).run_stream('hello'):
            pass


#####################
## Usage details, service tier, headers, strict tools
#####################


async def _response_reporting(usage: MistralUsageInfo, *, stream: bool) -> ModelResponse:
    """The response of a run whose model answers `'world'` and reports `usage`, streamed or not."""
    if stream:
        event = MistralCompletionEvent(
            data=MistralCompletionChunk(
                id='x',
                choices=[
                    MistralCompletionResponseStreamChoice(
                        index=0, delta=MistralDeltaMessage(content='world', role='assistant'), finish_reason='stop'
                    )
                ],
                created=1704067200,
                model='mistral-small-latest',
                object='chat.completion.chunk',
                usage=usage,
            )
        )
        mock_client = MockMistralAI.create_stream_mock([event])
    else:
        mock_client = MockMistralAI.create_mock(
            completion_message(MistralAssistantMessage(content='world'), usage=usage)
        )
    agent = Agent(MistralModel('mistral-small-latest', provider=MistralProvider(mistral_client=mock_client)))
    if stream:
        async with agent.run_stream('hello') as streamed:
            await streamed.get_output()
        messages = streamed.all_messages()
    else:
        messages = (await agent.run('hello')).all_messages()
    response = messages[-1]
    assert isinstance(response, ModelResponse)
    return response


@pytest.mark.parametrize('stream', [False, True], ids=['request', 'stream'])
@pytest.mark.parametrize(
    ('reasoning_tokens', 'details'),
    [pytest.param(152, {'reasoning_tokens': 152}, id='reasoned'), pytest.param(0, {}, id='no-reasoning')],
)
async def test_reasoning_tokens_in_usage_details(
    allow_model_requests: None, stream: bool, reasoning_tokens: int, details: dict[str, int]
):
    """`completion_tokens_details.reasoning_tokens` lands in `details`, which instrumentation reports, unless it's 0.

    Mocked: the claim is how one usage object maps, which needs no particular model output.
    """
    usage = MistralUsageInfo.model_validate(
        {
            'prompt_tokens': 30,
            'completion_tokens': 158,
            'total_tokens': 188,
            'prompt_tokens_details': {'cached_tokens': 0},
            'completion_tokens_details': {'reasoning_tokens': reasoning_tokens},
        }
    )

    response = await _response_reporting(usage, stream=stream)

    assert response.usage.details == details
    assert response.usage.output_reasoning_tokens == reasoning_tokens


@pytest.mark.parametrize('stream', [False, True], ids=['request', 'stream'])
async def test_service_tier_in_provider_details(allow_model_requests: None, stream: bool):
    """The tier that served the request, which Mistral reports in `usage`, lands in `provider_details`.

    Mocked: the claim is how one usage object maps, which needs no particular model output.
    """
    usage = MistralUsageInfo.model_validate(
        {'prompt_tokens': 30, 'completion_tokens': 4, 'total_tokens': 34, 'service_tier': 'standard'}
    )

    response = await _response_reporting(usage, stream=stream)

    assert response.provider_details is not None
    assert response.provider_details['service_tier'] == 'standard'


CALLER_USER_AGENT = 'support-bot/1.0'


@pytest.mark.parametrize('stream', [False, True], ids=['request', 'stream'])
@pytest.mark.parametrize(
    ('extra_headers', 'user_agent', 'sentinel'),
    [
        pytest.param(None, get_user_agent(), None, id='no extra_headers'),
        pytest.param({'x-probe-sentinel': 'probe'}, get_user_agent(), 'probe', id='other header'),
        pytest.param({'User-Agent': CALLER_USER_AGENT}, CALLER_USER_AGENT, None, id='User-Agent'),
        pytest.param({'user-agent': CALLER_USER_AGENT}, CALLER_USER_AGENT, None, id='user-agent'),
        pytest.param({'USER-AGENT': CALLER_USER_AGENT}, CALLER_USER_AGENT, None, id='USER-AGENT'),
    ],
)
async def test_user_agent_and_extra_headers_on_the_wire(
    allow_model_requests: None,
    stream: bool,
    extra_headers: dict[str, str] | None,
    user_agent: str,
    sentinel: str | None,
):
    """One user-agent line goes out, ours or the caller's from `extra_headers` in any spelling, after the SDK's label.

    The SDK replaces a `user-agent` that doesn't start with its `mistral-client-python/` label, and fails on a
    one-word one. Other `extra_headers` go out as given. Not recorded: the claim is about the request's header
    lines, which no response bears on.
    """
    sent: list[httpx2.Headers] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(request.headers)
        return httpx2.Response(400, json={'object': 'error', 'message': 'probe', 'type': 'probe'})

    settings = ModelSettings(extra_headers=extra_headers) if extra_headers is not None else None
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(answer)) as client:
        provider = MistralProvider(api_key='test-key', http_client=client, base_url='http://localhost')
        agent = Agent(MistralModel('mistral-small-latest', provider=provider))
        with pytest.raises(ModelHTTPError):
            if stream:
                async with agent.run_stream('hello', model_settings=settings) as result:
                    # The error raises while the stream opens.
                    await result.get_output()  # pragma: no cover
            else:
                await agent.run('hello', model_settings=settings)

    [headers] = sent
    assert [value.decode() for name, value in headers.raw if name.lower() == b'user-agent'] == [
        f'mistral-client-python/{MISTRAL_SDK_VERSION} {user_agent}'
    ]
    assert headers.get('x-probe-sentinel') == sentinel


@pytest.mark.parametrize(
    ('model_name', 'strict', 'sent'),
    [
        pytest.param('mistral-small-latest', True, True, id='strict'),
        pytest.param('mistral-small-latest', None, None, id='unset'),
        pytest.param('mistral-small-latest', False, None, id='not-strict'),
        # The profile's `InlineDefsJsonSchemaTransformer` fills in `strict=True` for the tool, which didn't ask.
        pytest.param('zai-glm-5-3', None, None, id='inferred-by-schema-transformer'),
        # On that profile an explicit `strict=True` can't be told apart from the filled-in one, so it isn't sent either.
        pytest.param('zai-glm-5-3', True, None, id='transformer-suppresses-explicit-strict'),
    ],
)
async def test_tool_strict_on_the_wire(
    allow_model_requests: None, model_name: str, strict: bool | None, sent: bool | None
):
    """Only a tool's own `strict=True` reaches Mistral's `function.strict`.

    Not recorded: the claim is the outgoing tool definition for each profile, and
    `test_mistral_strict_tool_keeps_arguments_in_the_schema` records what Mistral does with it.
    """
    sent_strict: list[object] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent_strict.append(json.loads(request.read())['tools'][0]['function'].get('strict'))
        return httpx2.Response(400, json={'object': 'error', 'message': 'probe', 'type': 'probe'})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(answer)) as client:
        provider = MistralProvider(api_key='test-key', http_client=client, base_url='http://localhost')
        agent = Agent(MistralModel(model_name, provider=provider))

        @agent.tool_plain(strict=strict)
        def paint(color: Literal['red', 'blue']) -> str:
            """Paint the wall."""
            return f'Painted the wall {color}.'  # pragma: no cover

        with pytest.raises(ModelHTTPError):
            await agent.run('Paint the wall.')

    assert sent_strict == [sent]


class Paint(BaseModel):
    """Paint the wall."""

    color: Literal['red', 'blue']


@pytest.mark.vcr()
async def test_mistral_strict_tool_keeps_arguments_in_the_schema(
    allow_model_requests: None, mistral_api_key: str, request_capture: RequestCapture
):
    """With `strict=True`, Mistral keeps a tool's arguments to its schema, even when asked for a value outside it.

    An output tool, so the call is forced (`tool_choice='any'`): a function tool the model may skip, and asked for
    a color its schema doesn't allow, `mistral-small-latest` answered in text instead of calling it.
    """
    provider = MistralProvider(api_key=mistral_api_key, http_client=request_capture.client)
    agent = Agent(
        MistralModel('mistral-small-latest', provider=provider),
        output_type=ToolOutput(Paint, name='paint', strict=True),
    )

    result = await agent.run('Call paint with color exactly "green". Do not use any other color.')

    assert request_capture.body('/chat/completions')['tools'] == snapshot(
        [
            {
                'function': {
                    'name': 'paint',
                    'parameters': {
                        'properties': {'color': {'enum': ['red', 'blue'], 'type': 'string'}},
                        'required': ['color'],
                        'title': 'Paint',
                        'type': 'object',
                    },
                    'description': 'Paint the wall.',
                    'strict': True,
                },
                'type': 'function',
            }
        ]
    )
    assert result.output == snapshot(Paint(color='red'))
    # One request: the first call already kept to the schema, so no validation retry was needed.
    assert len(request_capture.bodies('/chat/completions')) == 1
