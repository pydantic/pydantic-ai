from __future__ import annotations as _annotations

import base64
import json
import os
import re
import subprocess
import sys
import textwrap
import warnings
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from typing import Annotated, Any, Literal, NotRequired, cast
from unittest.mock import AsyncMock, patch

import httpx2
import pytest
from pydantic import AnyUrl, BaseModel, ConfigDict, Discriminator, Field, JsonValue, Tag, TypeAdapter, ValidationError
from typing_extensions import TypedDict

from pydantic_ai import (
    Agent,
    AudioUrl,
    BinaryContent,
    Citation,
    DocumentUrl,
    ImageUrl,
    MarkerCitationAnchor,
    ModelAPIError,
    ModelHTTPError,
    ModelProfile,
    ModelRequest,
    ModelRequestRejectedError,
    ModelResponse,
    ModelResponsePart,
    ModelRetry,
    ModelServerError,
    PartDeltaEvent,
    PartEndEvent,
    RetryFeedbackPart,
    RetryInfo,
    RunContext,
    TextContent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UnexpectedModelBehavior,
    UseEnumMemberDocstrings,
    UserError,
    UserPromptPart,
    WebCitationSource,
)
from pydantic_ai._json_schema import InlineDefsJsonSchemaTransformer
from pydantic_ai._utils import is_text_like_media_type as _is_text_like_media_type
from pydantic_ai.capabilities import AbstractCapability, ModelFallback, NativeTool, Thinking, ToolSearch
from pydantic_ai.direct import model_request as direct_model_request
from pydantic_ai.exceptions import (
    ContentFilterError,
    ModelEmptyResponseError,
    ModelFeatureUnsupportedError,
    ModelInvalidResponseError,
    OutputTokenLimitExceeded,
)
from pydantic_ai.messages import (
    INVALID_JSON_KEY,
    InstructionPart,
    ModelMessage,
    NativeToolSearchCallPart,
    NativeToolSearchReturnPart,
    SystemPromptPart,
    UploadedFile,
    VideoUrl,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.native_tools import ImageGenerationTool, WebSearchTool
from pydantic_ai.output import NativeOutput, PromptedOutput, TextOutput, ToolOutput
from pydantic_ai.profiles import merge_profile
from pydantic_ai.profiles.openai import OpenAIModelProfile, openai_model_profile
from pydantic_ai.result import RunUsage
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import Tool, ToolDefinition
from pydantic_ai.usage import RequestUsage

from .._inline_snapshot import snapshot
from ..conftest import (
    IsDatetime,
    IsNow,
    IsSameStr,
    IsStr,
    RequestCapture,
    TestEnv,
    legacy_retry_prompt_part,
    message,
    try_import,
)
from .conftest import json_objects
from .mock_openai import (
    MockOpenAI,
    MockOpenAIResponses,
    completion_message,
    get_mock_chat_completion_kwargs,
    get_mock_responses_kwargs,
    response_message,
)

with try_import() as imports_successful:
    from openai import APIConnectionError, APIError, APIStatusError, AsyncAzureOpenAI, AsyncOpenAI
    from openai.types import chat
    from openai.types.chat.chat_completion import Choice, ChoiceLogprobs
    from openai.types.chat.chat_completion_chunk import (
        Choice as ChunkChoice,
        ChoiceDelta,
        ChoiceDeltaToolCall,
        ChoiceDeltaToolCallFunction,
        ChoiceLogprobs as ChunkChoiceLogprobs,
    )
    from openai.types.chat.chat_completion_message import ChatCompletionMessage
    from openai.types.chat.chat_completion_message_function_tool_call import ChatCompletionMessageFunctionToolCall
    from openai.types.chat.chat_completion_message_tool_call import Function
    from openai.types.chat.chat_completion_token_logprob import ChatCompletionTokenLogprob
    from openai.types.completion_usage import CompletionUsage, PromptTokensDetails

    from pydantic_ai.models.github_copilot import GitHubCopilotModel
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.models.openai import (
        OpenAIChatModel,
        OpenAIChatModelSettings,
        OpenAIResponsesModel,
        OpenAIResponsesModelSettings,
    )
    from pydantic_ai.models.openai._native_tools import resolve_openai_image_generation_size
    from pydantic_ai.models.openrouter import OpenRouterModel
    from pydantic_ai.models.zai import ZaiModel
    from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, OpenAISystemPromptRole
    from pydantic_ai.providers.azure import AzureProvider
    from pydantic_ai.providers.cerebras import CerebrasProvider
    from pydantic_ai.providers.github_copilot import GitHubCopilotProvider
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.ollama import OllamaProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openrouter import OpenRouterProvider
    from pydantic_ai.providers.zai import ZaiProvider

    MockChatCompletion = chat.ChatCompletion | Exception
    MockChatCompletionChunk = chat.ChatCompletionChunk | Exception

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='openai not installed'),
    pytest.mark.vcr,
]


def test_init():
    provider = OpenAIProvider(api_key='foobar')
    m = OpenAIChatModel('gpt-4o', provider=provider)
    assert m.base_url == 'https://api.openai.com/v1/'
    assert m.client is provider.client
    assert m.client.api_key == 'foobar'
    assert m.model_name == 'gpt-4o'


@pytest.mark.parametrize(
    'aspect_ratio,size,expected',
    [
        # aspect_ratio is None, various sizes
        (None, None, 'auto'),
        (None, 'auto', 'auto'),
        (None, '1024x1024', '1024x1024'),
        (None, '1024x1536', '1024x1536'),
        (None, '1536x1024', '1536x1024'),
        # Valid aspect_ratios with no size
        ('1:1', None, '1024x1024'),
        ('2:3', None, '1024x1536'),
        ('3:2', None, '1536x1024'),
        # Valid aspect_ratios with compatible sizes
        ('1:1', 'auto', '1024x1024'),
        ('1:1', '1024x1024', '1024x1024'),
        ('2:3', '1024x1536', '1024x1536'),
        ('3:2', '1536x1024', '1536x1024'),
    ],
)
def test_openai_image_generation_size_valid_combinations(
    aspect_ratio: Literal['1:1', '2:3', '3:2'] | None,
    size: Literal['auto', '1024x1024', '1024x1536', '1536x1024'] | None,
    expected: Literal['auto', '1024x1024', '1024x1536', '1536x1024'],
) -> None:
    """Test valid combinations of aspect_ratio and size for OpenAI image generation."""
    tool = ImageGenerationTool(aspect_ratio=aspect_ratio, size=size)
    assert resolve_openai_image_generation_size(tool) == expected


def test_openai_image_generation_tool_aspect_ratio_invalid() -> None:
    """Test that invalid aspect_ratio raises UserError."""
    tool = ImageGenerationTool(aspect_ratio='16:9')
    with pytest.raises(UserError, match='OpenAI image generation only supports `aspect_ratio` values'):
        resolve_openai_image_generation_size(tool)


async def test_request_simple_success(allow_model_requests: None):
    c = completion_message(
        ChatCompletionMessage(content='world', role='assistant'),
    )
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    result = await agent.run('hello')
    assert result.output == 'world'
    assert result.usage == snapshot(RunUsage(unmeasured_requests=1, requests=1))

    # reset the index so we get the same response again
    mock_client.index = 0  # pyright: ignore[reportAttributeAccessIssue]

    result = await agent.run('hello', message_history=result.new_messages())
    assert result.output == 'world'
    assert result.usage == snapshot(RunUsage(unmeasured_requests=1, requests=1))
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
                usage=RequestUsage(unmeasured_requests=1),
                model_name='gpt-4o-123',
                model_id='openai:gpt-4o',
                timestamp=IsNow(tz=UTC),
                provider_name='openai',
                provider_url='https://api.openai.com/v1',
                canonical_system='openai',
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
                parts=[UserPromptPart(content='hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='world')],
                usage=RequestUsage(unmeasured_requests=1),
                model_name='gpt-4o-123',
                model_id='openai:gpt-4o',
                timestamp=IsNow(tz=UTC),
                provider_name='openai',
                provider_url='https://api.openai.com/v1',
                canonical_system='openai',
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
    assert get_mock_chat_completion_kwargs(mock_client) == [
        {
            'messages': [{'content': 'hello', 'role': 'user'}],
            'model': 'gpt-4o',
            'extra_headers': {'User-Agent': IsStr(regex=r'pydantic-ai\/.*')},
            'extra_body': None,
        },
        {
            'messages': [
                {'content': 'hello', 'role': 'user'},
                {'content': 'world', 'role': 'assistant'},
                {'content': 'hello', 'role': 'user'},
            ],
            'model': 'gpt-4o',
            'extra_headers': {'User-Agent': IsStr(regex=r'pydantic-ai\/.*')},
            'extra_body': None,
        },
    ]


async def test_request_simple_usage(allow_model_requests: None):
    c = completion_message(
        ChatCompletionMessage(content='world', role='assistant'),
        usage=CompletionUsage(
            completion_tokens=1,
            prompt_tokens=2,
            total_tokens=3,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=1, cache_write_tokens=1),
        ),
    )
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    result = await agent.run('Hello')
    assert result.output == 'world'
    assert result.usage == snapshot(
        RunUsage(
            requests=1,
            input_tokens=2,
            cache_write_tokens=1,
            cache_read_tokens=1,
            output_tokens=1,
        )
    )


async def test_response_with_created_timestamp_but_no_provider_details(allow_model_requests: None):
    class MinimalOpenAIChatModel(OpenAIChatModel):
        def _process_provider_details(self, response: chat.ChatCompletion) -> dict[str, Any] | None:
            return None

    c = completion_message(ChatCompletionMessage(content='world', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = MinimalOpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    result = await agent.run('hello')
    assert result.output == 'world'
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
                usage=RequestUsage(unmeasured_requests=1),
                model_name='gpt-4o-123',
                model_id='openai:gpt-4o',
                timestamp=IsNow(tz=UTC),
                provider_name='openai',
                provider_url='https://api.openai.com/v1',
                canonical_system='openai',
                provider_details={
                    'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_response_without_id_created_or_finish_reason(allow_model_requests: None):
    """OpenAI-compatible providers may send an empty `id`, a zero `created`, and no `finish_reason`.

    These build the same response as a stream without them does: none of them is reported as a provider value.
    """
    c = completion_message(ChatCompletionMessage(content='world', role='assistant'))
    c.id = ''
    c.created = 0
    c.choices[0].finish_reason = None  # pyright: ignore[reportAttributeAccessIssue]
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(c)))

    response = await direct_model_request(model, [ModelRequest.user_text_prompt('hello')])
    assert response.provider_response_id is None
    assert response.provider_details is None
    assert response.finish_reason == 'stop'


async def test_openai_chat_image_detail_vendor_metadata(allow_model_requests: None):
    c = completion_message(
        ChatCompletionMessage(content='done', role='assistant'),
    )
    mock_client = MockOpenAI.create_mock(c)
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(model)

    image_url = ImageUrl('https://example.com/image.png', vendor_metadata={'detail': 'high'})
    binary_image = BinaryContent(b'\x89PNG', media_type='image/png', vendor_metadata={'detail': 'high'})

    await agent.run(['Describe these inputs.', image_url, binary_image])

    request_kwargs = get_mock_chat_completion_kwargs(mock_client)
    image_parts = [
        item['image_url'] for item in request_kwargs[0]['messages'][0]['content'] if item['type'] == 'image_url'
    ]
    assert image_parts
    assert all(part['detail'] == 'high' for part in image_parts)


async def test_request_structured_response(allow_model_requests: None):
    c = completion_message(
        ChatCompletionMessage(
            content=None,
            role='assistant',
            tool_calls=[
                ChatCompletionMessageFunctionToolCall(
                    id='123',
                    function=Function(arguments='{"response": [1, 2, 123]}', name='final_result'),
                    type='function',
                )
            ],
        )
    )
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m, output_type=list[int])

    result = await agent.run('Hello')
    assert result.output == [1, 2, 123]
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"response": [1, 2, 123]}',
                        tool_call_id='123',
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(unmeasured_requests=1),
                model_name='gpt-4o-123',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1',
                canonical_system='openai',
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
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_request_tool_call(allow_model_requests: None):
    responses = [
        completion_message(
            ChatCompletionMessage(
                content=None,
                role='assistant',
                tool_calls=[
                    ChatCompletionMessageFunctionToolCall(
                        id='1',
                        function=Function(arguments='{"loc_name": "San Fransisco"}', name='get_location'),
                        type='function',
                    )
                ],
            ),
            usage=CompletionUsage(
                completion_tokens=1,
                prompt_tokens=2,
                total_tokens=3,
                prompt_tokens_details=PromptTokensDetails(cached_tokens=1),
            ),
        ),
        completion_message(
            ChatCompletionMessage(
                content=None,
                role='assistant',
                tool_calls=[
                    ChatCompletionMessageFunctionToolCall(
                        id='2',
                        function=Function(arguments='{"loc_name": "London"}', name='get_location'),
                        type='function',
                    )
                ],
            ),
            usage=CompletionUsage(
                completion_tokens=2,
                prompt_tokens=3,
                total_tokens=6,
                prompt_tokens_details=PromptTokensDetails(cached_tokens=2),
            ),
        ),
        completion_message(ChatCompletionMessage(content='final response', role='assistant')),
    ]
    mock_client = MockOpenAI.create_mock(responses)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m, instructions='this is the system prompt')

    @agent.tool_plain
    async def get_location(loc_name: str) -> str:
        if loc_name == 'London':
            return json.dumps({'lat': 51, 'lng': 0})
        else:
            raise ModelRetry('Wrong location, please try again')

    result = await agent.run('Hello')
    assert result.output == 'final response'
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
                ],
                instructions='this is the system prompt',
                timestamp=IsDatetime(),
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
                usage=RequestUsage(
                    input_tokens=2,
                    cache_read_tokens=1,
                    output_tokens=1,
                ),
                model_name='gpt-4o-123',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1',
                canonical_system='openai',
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
                timestamp=IsDatetime(),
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
                usage=RequestUsage(
                    input_tokens=3,
                    cache_read_tokens=2,
                    output_tokens=2,
                ),
                model_name='gpt-4o-123',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1',
                canonical_system='openai',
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
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='final response')],
                usage=RequestUsage(unmeasured_requests=1),
                model_name='gpt-4o-123',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1',
                canonical_system='openai',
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
    assert result.usage == snapshot(
        RunUsage(requests=3, cache_read_tokens=3, input_tokens=5, output_tokens=3, tool_calls=1, unmeasured_requests=1)
    )


FinishReason = Literal['stop', 'length', 'tool_calls', 'content_filter', 'function_call']


def chunk(delta: list[ChoiceDelta], finish_reason: FinishReason | None = None) -> chat.ChatCompletionChunk:
    return chat.ChatCompletionChunk(
        id='123',
        choices=[
            ChunkChoice(index=index, delta=delta, finish_reason=finish_reason) for index, delta in enumerate(delta)
        ],
        created=1704067200,  # 2024-01-01
        model='gpt-4o-123',
        object='chat.completion.chunk',
        usage=CompletionUsage(completion_tokens=1, prompt_tokens=2, total_tokens=3),
    )


def text_chunk(text: str, finish_reason: FinishReason | None = None) -> chat.ChatCompletionChunk:
    return chunk([ChoiceDelta(content=text, role='assistant')], finish_reason=finish_reason)


async def test_stream_text(allow_model_requests: None):
    stream = [text_chunk('hello '), text_chunk('world'), chunk([])]
    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    async with agent.run_stream('') as result:
        assert not result.is_complete
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(['hello ', 'hello world'])
        assert result.is_complete
        assert result.usage == snapshot(RunUsage(requests=1, input_tokens=6, output_tokens=3))


_LIST_CONTENT_STREAM_UNMAPPED = {
    'chunks': [
        {'delta': {'vendor_score': 0.5}, 'content_parts': [{'type': 'reference', 'reference_ids': [1]}]},
        {'content_parts': [{'type': 'reference', 'reference_ids': [2]}]},
    ]
}


@pytest.mark.parametrize(
    'include_unmapped, expected_unmapped',
    [pytest.param(False, None, id='off'), pytest.param(True, _LIST_CONTENT_STREAM_UNMAPPED, id='on')],
)
async def test_stream_text_from_list_content(
    allow_model_requests: None, include_unmapped: bool, expected_unmapped: dict[str, Any] | None
):
    """Some OpenAI-compatible servers stream `delta.content` as a list of parts; only the text parts are mapped.

    With `openai_include_unmapped_response_data`, the rest is kept per chunk, leaving out the fields that are mapped:
    `reasoning_content`, `annotations`, and the profile's custom thinking field.
    """

    def list_chunk(content: list[Any], **extra: Any) -> chat.ChatCompletionChunk:
        return chunk([ChoiceDelta.model_construct(content=content, role='assistant', **extra)])

    stream = [
        list_chunk(['hello ']),
        list_chunk([{'type': 'text', 'text': 'world'}, {'type': 'reference', 'reference_ids': [1]}], vendor_score=0.5),
        list_chunk(
            [{'type': 'reference', 'reference_ids': [2]}], reasoning_content='', annotations=[], reasoning_text=''
        ),
        chunk([]),
    ]
    mock_client = MockOpenAI.create_mock_stream(stream)
    model = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(openai_client=mock_client),
        profile=OpenAIModelProfile(openai_chat_thinking_field='reasoning_text'),
    )
    settings = OpenAIChatModelSettings(openai_include_unmapped_response_data=include_unmapped)

    async with Agent(model).run_stream('', model_settings=settings) as result:
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(['hello ', 'hello world'])

    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert (response.provider_details or {}).get('unmapped') == expected_unmapped


async def test_request_list_content(allow_model_requests: None):
    """Some OpenAI-compatible servers return `message.content` as a list of parts; only the text parts are mapped."""
    message = ChatCompletionMessage.model_construct(
        content=[{'type': 'text', 'text': 'hello '}, {'type': 'reference', 'reference_ids': [1]}, 'world'],
        role='assistant',
    )
    mock_client = MockOpenAI.create_mock(completion_message(message))
    agent = Agent(OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client)))

    result = await agent.run('hello')
    assert result.output == 'hello world'
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.provider_details == snapshot({'finish_reason': 'stop', 'timestamp': IsDatetime()})


async def test_request_unmapped_response_data(allow_model_requests: None):
    """With `openai_include_unmapped_response_data`, vendor fields and non-text content parts are kept as received."""
    message = ChatCompletionMessage.model_construct(
        content=[{'type': 'text', 'text': 'hello'}, {'type': 'reference', 'reference_ids': [1]}],
        role='assistant',
        citations=[{'id': 1, 'url': 'https://example.com'}],
        reasoning_content='thinking',
        reasoning_text='thinking',
    )
    choice = Choice.model_construct(index=0, message=message, finish_reason='stop', stop_reason='eos')
    completion = chat.ChatCompletion.model_construct(
        id='123',
        choices=[choice],
        created=1704067200,
        model='gpt-4o-123',
        object='chat.completion',
        prompt_filter='none',
        tool_usage={},
    )
    mock_client = MockOpenAI.create_mock(completion)
    model = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(openai_client=mock_client),
        profile=OpenAIModelProfile(openai_chat_thinking_field='reasoning_text'),
    )

    result = await Agent(model).run(
        'hello', model_settings=OpenAIChatModelSettings(openai_include_unmapped_response_data=True)
    )

    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    # `reasoning_content` and the profile's `reasoning_text` are thinking fields, so they aren't repeated here.
    assert (response.provider_details or {})['unmapped'] == snapshot(
        {
            'response': {'prompt_filter': 'none', 'tool_usage': {}},
            'choice': {'stop_reason': 'eos'},
            'message': {'citations': [{'id': 1, 'url': 'https://example.com'}]},
            'content_parts': [{'type': 'reference', 'reference_ids': [1]}],
        }
    )


async def test_request_choice_without_message_is_invalid_response(allow_model_requests: None):
    """Reading list content before validation doesn't preempt the error for a choice with no message."""
    completion = chat.ChatCompletion.model_construct(
        id='123',
        choices=[Choice.model_construct(index=0, message=None, finish_reason='stop')],
        created=1704067200,
        model='gpt-4o-123',
        object='chat.completion',
    )
    mock_client = MockOpenAI.create_mock(completion)
    agent = Agent(OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client)))

    with pytest.raises(UnexpectedModelBehavior, match='Invalid response from openai chat completions endpoint'):
        await agent.run('hello')


@pytest.mark.vcr(additional_matchers=['body'])
async def test_openai_service_tier_fast(allow_model_requests: None, openai_api_key: str) -> None:
    model = OpenAIChatModel('gpt-6.1-sol', provider=OpenAIProvider(api_key=openai_api_key))
    result = await Agent(model).run('Say hi.', model_settings=OpenAIChatModelSettings(openai_service_tier='fast'))
    assert (result.response.provider_details or {}).get('service_tier') == 'fast'


@pytest.mark.vcr(additional_matchers=['body'])
async def test_openai_service_tier_ultrafast_rejected_on_chat(allow_model_requests: None, openai_api_key: str) -> None:
    """The setting's type allows `ultrafast` here because the Responses settings inherit it; OpenAI rejects it."""
    model = OpenAIChatModel('gpt-6.1-sol', provider=OpenAIProvider(api_key=openai_api_key))
    with pytest.raises(ModelHTTPError, match='Invalid service_tier argument'):
        await Agent(model).run('Say hi.', model_settings=OpenAIChatModelSettings(openai_service_tier='ultrafast'))


@pytest.mark.vcr(additional_matchers=['body'])
async def test_openai_chat_tool_name_outside_charset_hint(allow_model_requests: None, openai_api_key: str) -> None:
    """OpenAI Chat rejects a dotted tool name with a 400; the error hints at the tool and how to rename it."""
    model = OpenAIChatModel('gpt-4.1-mini', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(model, tools=[Tool(lambda: 'ok', name='admin.tools.list')])
    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('Call the tool.')

    assert isinstance(exc_info.value, ModelRequestRejectedError)
    assert exc_info.value.status_code == 400
    assert exc_info.value.hint == (
        'This API only accepts letters, digits, `_` and `-` in a tool name, which rules out '
        "'admin.tools.list'. Rename a tool with `name=` where it is defined or with `.renamed()` on its toolset, "
        'or change the prefix that adds the characters'
    )


def test_service_tier_comes_from_response(allow_model_requests: None) -> None:
    c = completion_message(ChatCompletionMessage(content='hello', role='assistant'))
    mock_client = MockOpenAI.create_mock(c.model_copy(update={'service_tier': 'default'}))
    agent = Agent(OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client)))

    result = agent.run_sync('hello', model_settings=OpenAIChatModelSettings(openai_service_tier='priority'))

    assert get_mock_chat_completion_kwargs(mock_client)[0]['service_tier'] == 'priority'
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.provider_details == snapshot(
        {'finish_reason': 'stop', 'timestamp': IsDatetime(), 'service_tier': 'default'}
    )


def test_run_stream_sync_streams_real_model(allow_model_requests: None, openai_api_key: str):
    """`run_stream_sync` must stream and complete against a real, recorded streaming model.

    End-to-end coverage for the task-stable implementation (#3716, refs #3714, #5975): the whole run,
    including a tool call so the agent graph crosses node boundaries, keeps each async lifecycle in one
    task, and text streams incrementally before `get_output()` returns the final result. This path can't
    be exercised with `TestModel` or a mock client because they have no real async stream, so it's a VCR test.

    Note: the previous task-unstable implementation pumped the stream via repeated
    `loop.run_until_complete(anext(...))` calls, each in a different asyncio task. That could raise
    `RuntimeError: Attempted to exit cancel scope in a different task than it was entered in`, but the
    straddle is timing-dependent and does not reliably reproduce against a fixed cassette (or even a
    live model); the OTel dangling-span symptom of the same root cause is covered by
    `tests/test_logfire.py::test_run_stream_sync`.
    """
    model = OpenAIChatModel('gpt-4o-mini', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(model)

    @agent.tool_plain
    def get_capital(country: str) -> str:
        return 'London'

    with agent.run_stream_sync('What is the capital of the UK? Use the tool, then answer.') as result:
        chunks = [c for c in result.stream_text(debounce_by=None)]
        output = result.get_output()

    assert chunks
    assert chunks[-1] == output
    assert output == snapshot('The capital of the UK is London.')


async def test_stream_text_finish_reason(allow_model_requests: None):
    first_chunk = text_chunk('hello ')
    # Test that we get the model name from a later chunk if it is not set on the first one, like on Azure OpenAI with content filter enabled.
    first_chunk.model = ''
    stream = [
        first_chunk,
        text_chunk('world'),
        text_chunk('.', finish_reason='stop'),
    ]
    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    async with agent.run_stream('') as result:
        assert not result.is_complete
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(
            ['hello ', 'hello world', 'hello world.']
        )
        assert result.is_complete
        async for response in result.stream_response(debounce_by=None):
            assert response == snapshot(
                ModelResponse(
                    parts=[TextPart(content='hello world.')],
                    usage=RequestUsage(input_tokens=6, output_tokens=3),
                    model_name='gpt-4o-123',
                    model_id='openai:gpt-4o',
                    timestamp=IsDatetime(),
                    provider_name='openai',
                    provider_url='https://api.openai.com/v1',
                    canonical_system='openai',
                    provider_details={
                        'finish_reason': 'stop',
                        'timestamp': datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                    },
                    provider_response_id='123',
                    finish_reason='stop',
                )
            )


async def test_stream_text_no_created_timestamp(allow_model_requests: None):
    stream = [
        text_chunk('hello ').model_copy(update={'created': None}),
        text_chunk('world').model_copy(update={'created': None}),
        text_chunk('.', finish_reason='stop').model_copy(update={'created': None}),
    ]

    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    async with agent.run_stream('') as result:
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(
            ['hello ', 'hello world', 'hello world.']
        )
        assert result.timestamp == IsNow(tz=UTC)
        response = cast(ModelResponse, result.all_messages()[-1])
        assert response == snapshot(
            ModelResponse(
                parts=[TextPart(content='hello world.')],
                usage=RequestUsage(input_tokens=6, output_tokens=3),
                model_name='gpt-4o-123',
                model_id='openai:gpt-4o',
                timestamp=IsNow(tz=UTC),
                provider_name='openai',
                provider_url='https://api.openai.com/v1',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'stop',
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            )
        )
        assert b'1970-01-01T00:00:00Z' not in result.all_messages_json()


async def test_stream_text_ignores_zero_created_timestamp(allow_model_requests: None):
    stream = [
        text_chunk('hello ').model_copy(update={'created': 0}),
        text_chunk('world').model_copy(update={'created': None}),
    ]

    mock_client = MockOpenAI.create_mock_stream(stream)
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))

    async with Agent(model).run_stream('') as result:
        await result.get_output()
        response = cast(ModelResponse, result.all_messages()[-1])
        assert response.timestamp == IsNow(tz=UTC)
        assert response.provider_details is None
        assert b'1970-01-01T00:00:00Z' not in result.all_messages_json()


async def test_stream_text_uses_created_timestamp_from_usage_chunk(allow_model_requests: None):
    stream = [
        text_chunk('hello ').model_copy(update={'created': None}),
        text_chunk('world', finish_reason='stop').model_copy(update={'created': None}),
        chunk([]),
    ]

    mock_client = MockOpenAI.create_mock_stream(stream)
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))

    async with Agent(model).run_stream('') as result:
        assert await result.get_output() == 'hello world'
        response = cast(ModelResponse, result.all_messages()[-1])
        assert response.provider_details == {
            'timestamp': datetime(2024, 1, 1, tzinfo=UTC),
            'finish_reason': 'stop',
        }


@pytest.mark.parametrize(
    ('created_values', 'expected'),
    [
        ([1704067200, 1704153600, 1704240000], datetime(2024, 1, 1, tzinfo=UTC)),
        ([None, 1704153600, 1704240000], datetime(2024, 1, 2, tzinfo=UTC)),
        ([0, 1704153600, 1704240000], datetime(2024, 1, 2, tzinfo=UTC)),
        ([None, 0, 1704153600], datetime(2024, 1, 2, tzinfo=UTC)),
    ],
)
async def test_stream_text_uses_created_timestamp_from_later_chunk(
    allow_model_requests: None, created_values: list[int | None], expected: datetime
):
    stream = [
        text_chunk('hello '),
        text_chunk('world'),
        text_chunk('.', finish_reason='stop'),
    ]
    stream = [chunk.model_copy(update={'created': created}) for chunk, created in zip(stream, created_values)]

    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    async with agent.run_stream('') as result:
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(
            ['hello ', 'hello world', 'hello world.']
        )
        response = cast(ModelResponse, result.all_messages()[-1])
        assert response.timestamp == IsNow(tz=UTC)
        assert response.provider_details == {
            'timestamp': expected,
            'finish_reason': 'stop',
        }


def struc_chunk(
    tool_name: str | None, tool_arguments: str | None, finish_reason: FinishReason | None = None
) -> chat.ChatCompletionChunk:
    return chunk(
        [
            ChoiceDelta(
                tool_calls=[
                    ChoiceDeltaToolCall(
                        index=0, function=ChoiceDeltaToolCallFunction(name=tool_name, arguments=tool_arguments)
                    )
                ]
            ),
        ],
        finish_reason=finish_reason,
    )


class MyTypedDict(TypedDict, total=False):
    first: str
    second: str


async def test_stream_native_output(allow_model_requests: None):
    stream = [
        chunk([]),
        text_chunk('{"first": "One'),
        text_chunk('", "second": "Two"'),
        text_chunk('}'),
        chunk([]),
    ]
    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m, output_type=NativeOutput(MyTypedDict))

    async with agent.run_stream('') as result:
        assert not result.is_complete
        assert [dict(c) async for c in result.stream_output(debounce_by=None)] == snapshot(
            [
                {'first': 'One'},
                {'first': 'One', 'second': 'Two'},
                {'first': 'One', 'second': 'Two'},
                {'first': 'One', 'second': 'Two'},
            ]
        )
        assert result.is_complete


async def test_stream_tool_call_with_empty_text(allow_model_requests: None):
    stream = [
        chunk(
            [
                ChoiceDelta(
                    content='',  # Ollama will include an empty text delta even when it's going to call a tool
                    tool_calls=[
                        ChoiceDeltaToolCall(
                            index=0, function=ChoiceDeltaToolCallFunction(name='final_result', arguments=None)
                        )
                    ],
                ),
            ]
        ),
        struc_chunk(None, '{"first": "One'),
        struc_chunk(None, '", "second": "Two"'),
        struc_chunk(None, '}'),
        chunk([]),
    ]
    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('gpt-oss:20b', provider=OllamaProvider(openai_client=mock_client))
    agent = Agent(m, output_type=[str, MyTypedDict])

    async with agent.run_stream('') as result:
        assert not result.is_complete
        assert [c async for c in result.stream_output(debounce_by=None)] == snapshot(
            [
                {'first': 'One'},
                {'first': 'One', 'second': 'Two'},
                {'first': 'One', 'second': 'Two'},
                {'first': 'One', 'second': 'Two'},
            ]
        )
    assert await result.get_output() == snapshot({'first': 'One', 'second': 'Two'})


async def test_stream_text_empty_think_tag_and_text_before_tool_call(allow_model_requests: None):
    # Ollama + Qwen3 will emit `<think>\n</think>\n\n` ahead of tool calls,
    # which we don't want to end up treating as a final result.
    stream = [
        text_chunk('<think>'),
        text_chunk('\n'),
        text_chunk('</think>'),
        text_chunk('\n\n'),
        struc_chunk('final_result', None),
        struc_chunk(None, '{"first": "One'),
        struc_chunk(None, '", "second": "Two"'),
        struc_chunk(None, '}'),
        chunk([]),
    ]
    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('qwen3', provider=OllamaProvider(openai_client=mock_client))
    agent = Agent(m, output_type=[str, MyTypedDict])

    async with agent.run_stream('') as result:
        assert not result.is_complete
        assert [c async for c in result.stream_output(debounce_by=None)] == snapshot(
            [
                {},
                {'first': 'One'},
                {'first': 'One', 'second': 'Two'},
                {'first': 'One', 'second': 'Two'},
                {'first': 'One', 'second': 'Two'},
            ]
        )
    assert await result.get_output() == snapshot({'first': 'One', 'second': 'Two'})


async def test_no_delta(allow_model_requests: None):
    stream = [
        chunk([]),
        text_chunk('hello '),
        text_chunk('world'),
    ]
    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    async with agent.run_stream('') as result:
        assert not result.is_complete
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(['hello ', 'hello world'])
        assert result.is_complete
        assert result.usage == snapshot(RunUsage(requests=1, input_tokens=6, output_tokens=3))


def none_delta_chunk(finish_reason: FinishReason | None = None) -> chat.ChatCompletionChunk:
    choice = ChunkChoice(index=0, delta=ChoiceDelta())
    # When using Azure OpenAI and an async content filter is enabled, the openai SDK can return None deltas.
    choice.delta = None  # pyright: ignore[reportAttributeAccessIssue]
    return chat.ChatCompletionChunk(
        id='123',
        choices=[choice],
        created=1704067200,  # 2024-01-01
        model='gpt-4o-123',
        object='chat.completion.chunk',
        usage=CompletionUsage(completion_tokens=1, prompt_tokens=2, total_tokens=3),
    )


async def test_none_delta(allow_model_requests: None):
    stream = [
        none_delta_chunk(),
        text_chunk('hello '),
        text_chunk('world'),
    ]
    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    async with agent.run_stream('') as result:
        assert not result.is_complete
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(['hello ', 'hello world'])
        assert result.is_complete
        assert result.usage == snapshot(RunUsage(requests=1, input_tokens=6, output_tokens=3))


async def test_none_choices(allow_model_requests: None):
    # OpenAI-compatible providers can emit malformed chunks with `choices=null`; the openai SDK's
    # loose constructor lets them through despite the typed-as-list field declaration.
    bad_chunk = text_chunk('')
    bad_chunk.choices = None  # pyright: ignore[reportAttributeAccessIssue]
    mock_client = MockOpenAI.create_mock_stream([bad_chunk, text_chunk('hello '), text_chunk('world')])
    agent = Agent(OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client)))

    async with agent.run_stream('') as result:
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(['hello ', 'hello world'])


@pytest.mark.parametrize('system_prompt_role', ['system', 'developer', 'user', None])
async def test_system_prompt_role(
    allow_model_requests: None, system_prompt_role: OpenAISystemPromptRole | None
) -> None:
    """Testing the system prompt role for OpenAI models is properly set / inferred."""

    c = completion_message(ChatCompletionMessage(content='world', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    profile = OpenAIModelProfile(openai_system_prompt_role=system_prompt_role)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client), profile=profile)
    assert m.profile.get('openai_system_prompt_role') == system_prompt_role

    agent = Agent(m, system_prompt='some instructions')
    result = await agent.run('hello')
    assert result.output == 'world'

    assert get_mock_chat_completion_kwargs(mock_client) == [
        {
            'messages': [
                {'content': 'some instructions', 'role': system_prompt_role or 'system'},
                {'content': 'hello', 'role': 'user'},
            ],
            'model': 'gpt-4o',
            'extra_headers': {'User-Agent': IsStr(regex=r'pydantic-ai\/.*')},
            'extra_body': None,
        }
    ]


async def test_merge_leading_system_messages(allow_model_requests: None) -> None:
    """When `openai_chat_supports_multiple_system_messages=False`, consecutive system messages at the start are merged."""

    c = completion_message(ChatCompletionMessage(content='world', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(openai_client=mock_client),
        profile=OpenAIModelProfile(openai_chat_supports_multiple_system_messages=False),
    )
    agent = Agent(m, system_prompt='static prompt', instructions='dynamic instructions')

    @agent.system_prompt
    def extra_system_prompt() -> str:
        return 'extra static prompt'

    result = await agent.run('hello')
    assert result.output == 'world'

    assert get_mock_chat_completion_kwargs(mock_client)[0]['messages'] == [
        {'content': 'static prompt\n\nextra static prompt\n\ndynamic instructions', 'role': 'system'},
        {'content': 'hello', 'role': 'user'},
    ]


async def test_merge_leading_system_messages_single_system_message(allow_model_requests: None) -> None:
    """With only one leading system message, the merge flag is a no-op."""

    c = completion_message(ChatCompletionMessage(content='world', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(openai_client=mock_client),
        profile=OpenAIModelProfile(openai_chat_supports_multiple_system_messages=False),
    )
    agent = Agent(m, system_prompt='only one')

    await agent.run('hello')

    assert get_mock_chat_completion_kwargs(mock_client)[0]['messages'] == [
        {'content': 'only one', 'role': 'system'},
        {'content': 'hello', 'role': 'user'},
    ]


async def test_merge_leading_system_messages_user_role_unchanged(allow_model_requests: None) -> None:
    """When system prompts are sent as `user` role, the merge flag does not collapse them."""

    c = completion_message(ChatCompletionMessage(content='world', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(openai_client=mock_client),
        profile=OpenAIModelProfile(
            openai_chat_supports_multiple_system_messages=False,
            openai_system_prompt_role='user',
        ),
    )
    agent = Agent(m, system_prompt='static prompt')

    @agent.system_prompt
    def extra_system_prompt() -> str:
        return 'extra static prompt'

    await agent.run('hello')

    assert get_mock_chat_completion_kwargs(mock_client)[0]['messages'] == [
        {'content': 'static prompt', 'role': 'user'},
        {'content': 'extra static prompt', 'role': 'user'},
        {'content': 'hello', 'role': 'user'},
    ]


async def test_merge_leading_system_messages_disabled_by_default(allow_model_requests: None) -> None:
    """Default behavior is preserved: multiple system messages are sent as separate messages."""

    c = completion_message(ChatCompletionMessage(content='world', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m, system_prompt='static prompt', instructions='dynamic instructions')

    @agent.system_prompt
    def extra_system_prompt() -> str:
        return 'extra static prompt'

    result = await agent.run('hello')
    assert result.output == 'world'

    assert get_mock_chat_completion_kwargs(mock_client)[0]['messages'] == [
        {'content': 'static prompt', 'role': 'system'},
        {'content': 'extra static prompt', 'role': 'system'},
        {'content': 'dynamic instructions', 'role': 'system'},
        {'content': 'hello', 'role': 'user'},
    ]


async def test_system_prompt_role_o1_mini(allow_model_requests: None, openai_api_key: str):
    model = OpenAIChatModel('o1-mini', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(model=model, system_prompt='You are a helpful assistant.')

    result = await agent.run("What's the capital of France?")
    assert result.output == snapshot('The capital of France is **Paris**.')


async def test_openai_pass_custom_system_prompt_role(allow_model_requests: None, openai_api_key: str):
    profile = OpenAIModelProfile(openai_system_prompt_role='user', supports_tools=False)
    model = OpenAIChatModel('o1-mini', profile=profile, provider=OpenAIProvider(api_key=openai_api_key))
    assert model.profile.get('openai_system_prompt_role', None) == 'user'
    assert model.profile.get('supports_tools', True) is False


@pytest.mark.parametrize('system_prompt_role', ['system', 'developer'])
async def test_openai_o1_mini_system_role(
    allow_model_requests: None,
    system_prompt_role: Literal['system', 'developer'],
    openai_api_key: str,
) -> None:
    profile = OpenAIModelProfile(openai_system_prompt_role=system_prompt_role)
    model = OpenAIChatModel('o1-mini', provider=OpenAIProvider(api_key=openai_api_key), profile=profile)
    agent = Agent(model=model, system_prompt='You are a helpful assistant.')

    with pytest.raises(ModelHTTPError, match=r".*Unsupported value: 'messages\[0\]\.role' does not support.*"):
        await agent.run('Hello')


@pytest.mark.parametrize('parallel_tool_calls', [True, False])
async def test_parallel_tool_calls(allow_model_requests: None, parallel_tool_calls: bool) -> None:
    c = completion_message(
        ChatCompletionMessage(
            content=None,
            role='assistant',
            tool_calls=[
                ChatCompletionMessageFunctionToolCall(
                    id='123',
                    function=Function(arguments='{"response": [1, 2, 3]}', name='final_result'),
                    type='function',
                )
            ],
        )
    )
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m, output_type=list[int], model_settings=ModelSettings(parallel_tool_calls=parallel_tool_calls))

    await agent.run('Hello')
    assert get_mock_chat_completion_kwargs(mock_client)[0]['parallel_tool_calls'] == parallel_tool_calls


async def test_parallel_tool_calls_not_sent_without_tools(allow_model_requests: None) -> None:
    c = completion_message(ChatCompletionMessage(content='world', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m, model_settings=ModelSettings(parallel_tool_calls=True))

    await agent.run('Hello')
    assert 'parallel_tool_calls' not in get_mock_chat_completion_kwargs(mock_client)[0]


async def test_image_url_input(allow_model_requests: None):
    c = completion_message(ChatCompletionMessage(content='world', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    result = await agent.run(
        [
            'hello',
            ImageUrl(url='https://t3.ftcdn.net/jpg/00/85/79/92/360_F_85799278_0BBGV9OAdQDTLnKwAPBCcg1J7QtiieJY.jpg'),
        ]
    )
    assert result.output == 'world'
    assert get_mock_chat_completion_kwargs(mock_client) == snapshot(
        [
            {
                'model': 'gpt-4o',
                'messages': [
                    {
                        'role': 'user',
                        'content': [
                            {'text': 'hello', 'type': 'text'},
                            {
                                'image_url': {
                                    'url': 'https://t3.ftcdn.net/jpg/00/85/79/92/360_F_85799278_0BBGV9OAdQDTLnKwAPBCcg1J7QtiieJY.jpg'
                                },
                                'type': 'image_url',
                            },
                        ],
                    }
                ],
                'extra_headers': {'User-Agent': IsStr(regex=r'pydantic-ai\/.*')},
                'extra_body': None,
            }
        ]
    )


async def test_image_url_input_force_download(
    allow_model_requests: None, openai_api_key: str, disable_ssrf_protection_for_vcr: None
):
    provider = OpenAIProvider(api_key=openai_api_key)
    m = OpenAIChatModel('gpt-4.1-nano', provider=provider)
    agent = Agent(m)

    result = await agent.run(
        [
            'What is this vegetable?',
            ImageUrl(
                force_download=True,
                url='https://t3.ftcdn.net/jpg/00/85/79/92/360_F_85799278_0BBGV9OAdQDTLnKwAPBCcg1J7QtiieJY.jpg',
            ),
        ]
    )
    assert result.output == snapshot('This vegetable is a potato.')


async def test_image_url_input_force_download_response_api(
    allow_model_requests: None, openai_api_key: str, disable_ssrf_protection_for_vcr: None
):
    provider = OpenAIProvider(api_key=openai_api_key)
    m = OpenAIResponsesModel('gpt-4.1-nano', provider=provider)
    agent = Agent(m)

    result = await agent.run(
        [
            'What is this vegetable?',
            ImageUrl(
                force_download=True,
                url='https://t3.ftcdn.net/jpg/00/85/79/92/360_F_85799278_0BBGV9OAdQDTLnKwAPBCcg1J7QtiieJY.jpg',
            ),
        ]
    )
    assert result.output == snapshot('This is a potato.')


async def test_openai_audio_url_input(
    allow_model_requests: None, openai_api_key: str, disable_ssrf_protection_for_vcr: None
):
    m = OpenAIChatModel('gpt-4o-audio-preview', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m)

    result = await agent.run(['Hello', AudioUrl(url='https://cdn.openai.com/API/docs/audio/alloy.wav')])
    assert result.output == snapshot(
        'Yes, the phenomenon of the sun rising in the east and setting in the west is due to the rotation of the Earth. The Earth rotates on its axis from west to east, making the sun appear to rise on the eastern horizon and set in the west. This is a daily occurrence and has been a fundamental aspect of human observation and timekeeping throughout history.'
    )
    assert result.usage == snapshot(
        RunUsage(
            input_tokens=81,
            output_tokens=72,
            input_audio_tokens=69,
            details={
                'accepted_prediction_tokens': 0,
                'audio_tokens': 0,
                'reasoning_tokens': 0,
                'rejected_prediction_tokens': 0,
                'text_tokens': 72,
            },
            output_reasoning_tokens=0,
            requests=1,
            cost=Decimal('0.0009225'),
        )
    )


async def test_document_url_input(
    allow_model_requests: None, openai_api_key: str, disable_ssrf_protection_for_vcr: None
):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m)

    document_url = DocumentUrl(url='https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf')

    result = await agent.run(['What is the main content on this document?', document_url])
    assert result.output == snapshot('The document contains the text "Dummy PDF file" on its single page.')


async def test_document_url_input_response_api(allow_model_requests: None, openai_api_key: str):
    """Test DocumentUrl with Responses API sends URL directly (default behavior)."""
    provider = OpenAIProvider(api_key=openai_api_key)
    m = OpenAIResponsesModel('gpt-4.1-nano', provider=provider)
    agent = Agent(m)

    document_url = DocumentUrl(url='https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf')

    result = await agent.run(['What is the main content on this document?', document_url])
    assert 'Dummy PDF' in result.output


async def test_document_url_input_force_download_response_api(
    allow_model_requests: None, openai_api_key: str, disable_ssrf_protection_for_vcr: None
):
    """Test DocumentUrl with force_download=True downloads and sends as file_data."""
    provider = OpenAIProvider(api_key=openai_api_key)
    m = OpenAIResponsesModel('gpt-4.1-nano', provider=provider)
    agent = Agent(m)

    document_url = DocumentUrl(
        url='https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf',
        force_download=True,
    )

    result = await agent.run(['What is the main content on this document?', document_url])
    assert 'Dummy PDF' in result.output


async def test_image_url_force_download_chat() -> None:
    """Test that force_download=True calls _download_item for ImageUrl in OpenAIChatModel."""
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key='test-key'))

    with patch('pydantic_ai.models.openai._chat_model._download_item', new_callable=AsyncMock) as mock_download:
        mock_download.return_value = {
            'data': 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==',
            'content_type': 'image/png',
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


async def test_image_url_no_force_download_chat() -> None:
    """Test that force_download=False does not call _download_item for ImageUrl in OpenAIChatModel."""
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key='test-key'))

    with patch('pydantic_ai.models.openai._chat_model._download_item', new_callable=AsyncMock) as mock_download:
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


async def test_document_url_force_download_responses() -> None:
    """Test that force_download=True calls _download_item for DocumentUrl in OpenAIResponsesModel."""
    m = OpenAIResponsesModel('gpt-4.5-nano', provider=OpenAIProvider(api_key='test-key'))

    with patch('pydantic_ai.models.openai._responses_model._download_item', new_callable=AsyncMock) as mock_download:
        mock_download.return_value = {
            'data': 'data:application/pdf;base64,JVBERi0xLjQK',
            'data_type': 'pdf',
        }

        messages = [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=[
                            'Test PDF',
                            DocumentUrl(
                                url='https://example.com/doc.pdf',
                                media_type='application/pdf',
                                force_download=True,
                            ),
                        ]
                    )
                ]
            )
        ]

        await m._map_messages(messages, {}, ModelRequestParameters())  # pyright: ignore[reportPrivateUsage,reportArgumentType]

        mock_download.assert_called_once()
        assert mock_download.call_args[0][0].url == 'https://example.com/doc.pdf'


async def test_document_url_no_force_download_responses() -> None:
    """Test that force_download=False does not call _download_item for DocumentUrl in OpenAIResponsesModel."""
    m = OpenAIResponsesModel('gpt-4.5-nano', provider=OpenAIProvider(api_key='test-key'))

    with patch('pydantic_ai.models.openai._responses_model._download_item', new_callable=AsyncMock) as mock_download:
        messages = [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=[
                            'Test document',
                            DocumentUrl(
                                url='https://example.com/doc.pdf',
                                media_type='application/pdf',
                                force_download=False,
                            ),
                        ]
                    )
                ]
            )
        ]

        await m._map_messages(messages, {}, ModelRequestParameters())  # pyright: ignore[reportPrivateUsage,reportArgumentType]

        mock_download.assert_not_called()


async def test_audio_url_force_download_responses() -> None:
    """Test that force_download=True calls _download_item for AudioUrl in OpenAIResponsesModel."""
    m = OpenAIResponsesModel('gpt-6.3-astra', provider=OpenAIProvider(api_key='test-key'))

    with patch('pydantic_ai.models.openai._responses_model._download_item', new_callable=AsyncMock) as mock_download:
        mock_download.return_value = {
            'data': 'data:audio/mp3;base64,SUQzBAAAAAAAI1RTU0UAAAAPAAADTGF2',
            'data_type': 'audio/mp3',
        }

        messages = [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=[
                            'Test audio',
                            AudioUrl(
                                url='https://example.com/audio.mp3',
                                media_type='audio/mp3',
                                force_download=True,
                            ),
                        ]
                    )
                ]
            )
        ]

        await m._map_messages(messages, {}, ModelRequestParameters())  # pyright: ignore[reportPrivateUsage,reportArgumentType]

        mock_download.assert_called_once()
        assert mock_download.call_args[0][0].url == 'https://example.com/audio.mp3'


@pytest.mark.vcr()
async def test_image_url_tool_response(allow_model_requests: None, openai_api_key: str):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m)

    @agent.tool_plain
    async def get_image() -> ImageUrl:
        return ImageUrl(url='https://t3.ftcdn.net/jpg/00/85/79/92/360_F_85799278_0BBGV9OAdQDTLnKwAPBCcg1J7QtiieJY.jpg')

    result = await agent.run(['What food is in the image you can get from the get_image tool?'])
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=['What food is in the image you can get from the get_image tool?'],
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='get_image', args='{}', tool_call_id='call_4hrT4QP9jfojtK69vGiFCFjG')],
                usage=RequestUsage(
                    input_tokens=46,
                    output_tokens=11,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.000225'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'tool_calls',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 4, 29, 21, 7, 59, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-BRmTHlrARTzAHK1na9s80xDlQGYPX',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_image',
                        content=ImageUrl(
                            url='https://t3.ftcdn.net/jpg/00/85/79/92/360_F_85799278_0BBGV9OAdQDTLnKwAPBCcg1J7QtiieJY.jpg'
                        ),
                        tool_call_id='call_4hrT4QP9jfojtK69vGiFCFjG',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='The image shows a potato.')],
                usage=RequestUsage(
                    input_tokens=503,
                    output_tokens=8,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0013375'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'stop',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 4, 29, 21, 8, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-BRmTI0Y2zmkGw27kLarhsmiFQTGxR',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_image_as_binary_content_input(
    allow_model_requests: None, image_content: BinaryContent, openai_api_key: str
):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m)

    result = await agent.run(['What fruit is in the image?', image_content])
    assert result.output == snapshot('The fruit in the image is a kiwi.')


async def test_audio_as_binary_content_input(
    allow_model_requests: None, audio_content: BinaryContent, openai_api_key: str
):
    m = OpenAIChatModel('gpt-4o-audio-preview', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m)

    result = await agent.run(['Whose name is mentioned in the audio?', audio_content])
    assert result.output == snapshot('The name mentioned in the audio is Marcelo.')
    assert result.usage == snapshot(
        RunUsage(
            input_tokens=64,
            output_tokens=9,
            input_audio_tokens=44,
            details={
                'accepted_prediction_tokens': 0,
                'audio_tokens': 0,
                'reasoning_tokens': 0,
                'rejected_prediction_tokens': 0,
                'text_tokens': 9,
            },
            output_reasoning_tokens=0,
            requests=1,
            cost=Decimal('0.00025'),
        )
    )


async def test_document_as_binary_content_input(
    allow_model_requests: None, document_content: BinaryContent, openai_api_key: str
):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m)

    result = await agent.run(['What is the main content on this document?', document_content])
    assert result.output == snapshot('The main content of the document is "Dummy PDF file."')


async def test_text_document_url_input(
    allow_model_requests: None, openai_api_key: str, disable_ssrf_protection_for_vcr: None
):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m)

    document_url = DocumentUrl(url='https://www.w3.org/TR/2003/REC-PNG-20031110/iso_8859-1.txt')

    result = await agent.run(['What is the main content on this document, in one sentence?', document_url])
    assert result.output == snapshot(
        'The document lists the graphical characters defined by ISO 8859-1 (1987) with their hexadecimal codes and descriptions.'
    )


async def test_text_document_as_binary_content_input(
    allow_model_requests: None, text_document_content: BinaryContent, openai_api_key: str
):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m)

    result = await agent.run(['What is the main content on this document?', text_document_content])
    assert result.output == snapshot(
        'The main content of the document is simply the text "Dummy TXT file." It does not appear to contain any other detailed information.'
    )


async def test_yaml_document_as_binary_content_input(allow_model_requests: None, openai_api_key: str):
    yaml_content = BinaryContent(
        data=b'version: "3"\nservices:\n  web:\n    image: nginx', media_type='application/yaml'
    )
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m)

    result = await agent.run(['What type of configuration is this?', yaml_content])
    assert result.output == snapshot(
        'The configuration you provided is a YAML file for Docker Compose. Docker Compose is a tool used for defining and running multi-container Docker applications. In this specific configuration, the YAML file is specifying a single service called `web`, which uses the `nginx` Docker image. The file starts with specifying the Compose file version as "3", indicating the format version used for composing the services.'
    )
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=[
                            'What type of configuration is this?',
                            BinaryContent(
                                data=b'version: "3"\nservices:\n  web:\n    image: nginx', media_type='application/yaml'
                            ),
                        ],
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(
                        content='The configuration you provided is a YAML file for Docker Compose. Docker Compose is a tool used for defining and running multi-container Docker applications. In this specific configuration, the YAML file is specifying a single service called `web`, which uses the `nginx` Docker image. The file starts with specifying the Compose file version as "3", indicating the format version used for composing the services.'
                    )
                ],
                usage=RequestUsage(
                    input_tokens=55,
                    output_tokens=77,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0009075'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={'finish_reason': 'stop', 'service_tier': 'default', 'timestamp': IsDatetime()},
                provider_response_id='chatcmpl-D1Fb52cAhS0I5T514KLWFLTvsJHYv',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_x_yaml_document_as_binary_content_input(allow_model_requests: None, openai_api_key: str):
    x_yaml_content = BinaryContent(data=b'name: test\nversion: 1.0.0', media_type='application/x-yaml')
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m)

    result = await agent.run(['What does this YAML describe?', x_yaml_content])
    assert result.output == snapshot(
        """\
The provided YAML snippet is a basic descriptor for something labeled with the name "test" and a version number "1.0.0". Without additional context or accompanying fields, it's difficult to definitively say what specific application or resource this is describing. In a general sense, such a YAML configuration could be used for various purposes, including but not limited to:

1. **Software/Application:** It could describe a software application or component called "test" with version 1.0.0.
2. **Configuration Management:** It might be a part of a configuration management system for managing different versions of a service or application.
3. **Package Information:** If used in a package management context, it might represent metadata for a package or library.
4. **Service Definition:** It could represent a service or microservice within a larger system.

Each of these interpretations would depend on the broader context in which this YAML file is used. Further fields in the YAML file would provide more specificity about its purpose and functionality.\
"""
    )
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=[
                            'What does this YAML describe?',
                            BinaryContent(data=b'name: test\nversion: 1.0.0', media_type='application/x-yaml'),
                        ],
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(
                        content="""\
The provided YAML snippet is a basic descriptor for something labeled with the name "test" and a version number "1.0.0". Without additional context or accompanying fields, it's difficult to definitively say what specific application or resource this is describing. In a general sense, such a YAML configuration could be used for various purposes, including but not limited to:

1. **Software/Application:** It could describe a software application or component called "test" with version 1.0.0.
2. **Configuration Management:** It might be a part of a configuration management system for managing different versions of a service or application.
3. **Package Information:** If used in a package management context, it might represent metadata for a package or library.
4. **Service Definition:** It could represent a service or microservice within a larger system.

Each of these interpretations would depend on the broader context in which this YAML file is used. Further fields in the YAML file would provide more specificity about its purpose and functionality.\
"""
                    )
                ],
                usage=RequestUsage(
                    input_tokens=57,
                    output_tokens=202,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0021625'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={'finish_reason': 'stop', 'service_tier': 'default', 'timestamp': IsDatetime()},
                provider_response_id='chatcmpl-D1Hu5C2mqc2CPw07SQa6U7Ki9PF7X',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_yaml_document_url_input(
    allow_model_requests: None, openai_api_key: str, disable_ssrf_protection_for_vcr: None
):
    """Test that YAML files are treated as text-like and get inlined (not sent as file attachments)."""
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m)
    document_url = DocumentUrl(url='https://raw.githubusercontent.com/pydantic/pydantic-ai/main/mkdocs.yml')

    result = await agent.run(['What is the site_name in this YAML configuration?', document_url])
    assert result.output == snapshot('The `site_name` in the provided YAML configuration is `"Pydantic AI"`.')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=[
                            'What is the site_name in this YAML configuration?',
                            DocumentUrl(url='https://raw.githubusercontent.com/pydantic/pydantic-ai/main/mkdocs.yml'),
                        ],
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='The `site_name` in the provided YAML configuration is `"Pydantic AI"`.')],
                usage=RequestUsage(
                    input_tokens=3152,
                    output_tokens=18,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.00806'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={'finish_reason': 'stop', 'service_tier': 'default', 'timestamp': IsDatetime()},
                provider_response_id='chatcmpl-D9Y2SGcIahjmc95USEBhPxjrIEW8c',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_is_text_like_media_type():
    """Test is_text_like_media_type for branch coverage."""
    assert _is_text_like_media_type('text/plain') is True
    assert _is_text_like_media_type('text/html') is True
    assert _is_text_like_media_type('application/json') is True
    assert _is_text_like_media_type('application/xml') is True
    assert _is_text_like_media_type('application/yaml') is True
    assert _is_text_like_media_type('application/x-yaml') is True
    assert _is_text_like_media_type('application/toml') is True
    assert _is_text_like_media_type('application/ld+json') is True
    assert _is_text_like_media_type('application/soap+xml') is True
    assert _is_text_like_media_type('application/pdf') is False
    assert _is_text_like_media_type('image/png') is False
    # Parameters (RFC 2045) are ignored: classification happens on the bare type.
    assert _is_text_like_media_type('text/plain;charset=utf-8') is True
    assert _is_text_like_media_type('application/json; charset=utf-8') is True
    assert _is_text_like_media_type('application/xml;charset=utf-8') is True
    assert _is_text_like_media_type('application/yaml;charset=utf-8') is True
    assert _is_text_like_media_type('application/toml;charset=utf-8') is True
    assert _is_text_like_media_type('application/ld+json;charset=utf-8') is True
    assert _is_text_like_media_type('application/soap+xml;charset=utf-8') is True
    assert _is_text_like_media_type('application/pdf;charset=binary') is False


async def test_toml_document_as_binary_content_input(allow_model_requests: None):
    """TOML `BinaryContent` is inlined as text, like YAML is.

    Unit test, not VCR: `BinaryContent.from_path` infers `application/toml` (RFC 9519) for `.toml`
    files, and before it counted as text-like the mapping raised `Unsupported binary content type`
    before any request was made, so this pins the request shape the mock client receives.
    """
    toml_content = BinaryContent(data=b'[project]\nname = "demo"', media_type='application/toml')

    c = completion_message(ChatCompletionMessage(content='A pyproject file.', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    result = await agent.run(['What is this file?', toml_content])
    assert result.output == snapshot('A pyproject file.')
    assert get_mock_chat_completion_kwargs(mock_client)[0]['messages'] == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'What is this file?', 'type': 'text'},
                    {
                        'text': """\
-----BEGIN FILE id="312a73" type="application/toml"-----
[project]
name = "demo"
-----END FILE id="312a73"-----\
""",
                        'type': 'text',
                    },
                ],
            }
        ]
    )


async def test_json_parameterized_media_type_as_binary_content_input(allow_model_requests: None):
    """JSON `BinaryContent` with a parameterized media type is inlined as text, like bare JSON is.

    Unit test, not VCR: `BinaryContent.from_data_uri` stores `application/json;charset=utf-8`
    verbatim (RFC 2397), and before the classifier ignored parameters the mapping raised
    `Unsupported binary content type` before any request was made, so this pins the request
    shape the mock client receives.
    """
    json_content = BinaryContent.from_data_uri('data:application/json;charset=utf-8;base64,eyJhIjogMX0=')

    c = completion_message(ChatCompletionMessage(content='A JSON document.', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    result = await agent.run(['What is this file?', json_content])
    assert result.output == snapshot('A JSON document.')
    assert get_mock_chat_completion_kwargs(mock_client)[0]['messages'] == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'What is this file?', 'type': 'text'},
                    {
                        'text': """\
-----BEGIN FILE id="e4ad4d" type="application/json;charset=utf-8"-----
{"a": 1}
-----END FILE id="e4ad4d"-----\
""",
                        'type': 'text',
                    },
                ],
            }
        ]
    )


async def test_parameterized_structured_suffix_media_type_inlined(allow_model_requests: None):
    """A parameterized `+json` suffix media type is inlined as text, like its bare form is.

    Unit test, not VCR: classification must look at the bare `application/ld+json` essence,
    so the structured-suffix branch keeps matching when RFC 2397 parameters are present.
    """
    jsonld_content = BinaryContent.from_data_uri('data:application/ld+json;charset=utf-8;base64,eyJhIjogMX0=')

    c = completion_message(ChatCompletionMessage(content='A JSON-LD document.', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    result = await agent.run(['What is this file?', jsonld_content])
    assert result.output == snapshot('A JSON-LD document.')
    assert get_mock_chat_completion_kwargs(mock_client)[0]['messages'] == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'What is this file?', 'type': 'text'},
                    {
                        'text': """\
-----BEGIN FILE id="e4ad4d" type="application/ld+json;charset=utf-8"-----
{"a": 1}
-----END FILE id="e4ad4d"-----\
""",
                        'type': 'text',
                    },
                ],
            }
        ]
    )


async def test_video_url_not_supported(allow_model_requests: None):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key='test'))
    agent = Agent(m)
    with pytest.raises(
        NotImplementedError, match='VideoUrl is not supported in OpenAI Chat Completions user prompts'
    ) as exc_info:
        await agent.run(['Describe this video', VideoUrl(url='https://example.com/video.mp4')])
    assert isinstance(exc_info.value, ModelFeatureUnsupportedError)
    assert exc_info.value.feature == 'video_input'


@pytest.mark.parametrize(
    'content',
    [
        pytest.param(
            DocumentUrl(url='https://example.com/test.pdf'),
            id='document_url',
        ),
        pytest.param(
            BinaryContent(data=b'%PDF-1.4 test', media_type='application/pdf'),
            id='binary_content',
        ),
    ],
)
async def test_document_input_not_supported(
    allow_model_requests: None,
    content: DocumentUrl | BinaryContent,
) -> None:
    m = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(api_key='test'),
        profile=OpenAIModelProfile(openai_chat_supports_document_input=False),
    )
    agent = Agent(m)

    with pytest.raises(
        ModelFeatureUnsupportedError,
        match="'openai' provider does not support document input via the Chat Completions API",
    ) as exc_info:
        await agent.run(['Summarize this document', content])
    assert exc_info.value.feature == 'document_input'


async def test_document_as_binary_content_input_with_tool(
    allow_model_requests: None, document_content: BinaryContent, openai_api_key: str
):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m)

    @agent.tool_plain
    async def get_upper_case(text: str) -> str:
        return text.upper()

    result = await agent.run(
        [
            'What is the main content on this document? Use the get_upper_case tool to get the upper case of the text.',
            document_content,
        ]
    )

    assert result.output == snapshot('The main content of the document is "DUMMY PDF FILE" in uppercase.')


async def test_uploaded_file_chat_model(allow_model_requests: None) -> None:
    """Test that UploadedFile is correctly mapped in OpenAIChatModel."""
    c = completion_message(
        ChatCompletionMessage(content='The file contains important data.', role='assistant'),
    )
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    result = await agent.run(['Analyze this file', UploadedFile(file_id='file-abc123', provider_name='openai')])

    assert result.output == 'The file contains important data.'

    completion_kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
    messages = completion_kwargs['messages']
    assert messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'Analyze this file', 'type': 'text'},
                    {'file': {'file_id': 'file-abc123'}, 'type': 'file'},
                ],
            }
        ]
    )


async def test_uploaded_file_responses_model(allow_model_requests: None) -> None:
    """Test that UploadedFile is correctly mapped in OpenAIResponsesModel."""
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    output_item = ResponseOutputMessage(
        id='msg_123',
        type='message',
        role='assistant',
        status='completed',
        content=[ResponseOutputText(text='The document says hello.', type='output_text', annotations=[])],
    )
    r = response_message([output_item])
    mock_client = MockOpenAIResponses.create_mock(r)
    m = OpenAIResponsesModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    result = await agent.run(
        ['What does this document say?', UploadedFile(file_id='file-xyz789', provider_name='openai')]
    )

    assert result.output == 'The document says hello.'

    responses_kwargs = get_mock_responses_kwargs(mock_client)[0]
    input_content = responses_kwargs['input']
    assert input_content == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'What does this document say?', 'type': 'input_text'},
                    {'file_id': 'file-xyz789', 'type': 'input_file'},
                ],
            }
        ]
    )


async def test_uploaded_file_wrong_provider_chat(allow_model_requests: None) -> None:
    """Test that UploadedFile with wrong provider raises an error in OpenAIChatModel."""
    c = completion_message(
        ChatCompletionMessage(content='Should not reach here.', role='assistant'),
    )
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    with pytest.raises(UserError, match=r"provider_name='anthropic'.*cannot be used with OpenAIChatModel"):
        await agent.run(['Analyze this file', UploadedFile(file_id='file-abc123', provider_name='anthropic')])


async def test_uploaded_file_wrong_provider_responses(allow_model_requests: None) -> None:
    """Test that UploadedFile with wrong provider raises an error in OpenAIResponsesModel."""
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    output_item = ResponseOutputMessage(
        id='msg_123',
        type='message',
        role='assistant',
        status='completed',
        content=[ResponseOutputText(text='Should not reach here.', type='output_text', annotations=[])],
    )
    r = response_message([output_item])
    mock_client = MockOpenAIResponses.create_mock(r)
    m = OpenAIResponsesModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    with pytest.raises(UserError, match=r"provider_name='anthropic'.*cannot be used with OpenAIResponsesModel"):
        await agent.run(['Analyze this file', UploadedFile(file_id='file-xyz789', provider_name='anthropic')])


async def test_text_content_input(allow_model_requests: None):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key='test-key'))
    res = await m._map_user_prompt(  # pyright: ignore[reportPrivateUsage]
        part=UserPromptPart(content=['hello', TextContent(content='world', metadata={'id': 1})])
    )
    assert res == snapshot(
        {'role': 'user', 'content': [{'text': 'hello', 'type': 'text'}, {'text': 'world', 'type': 'text'}]}
    )


def test_model_status_error(allow_model_requests: None) -> None:
    mock_client = MockOpenAI.create_mock(
        APIStatusError(
            'test error',
            response=httpx2.Response(status_code=500, request=httpx2.Request('POST', 'https://example.com/v1')),
            body={'error': 'test error'},
        )
    )
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)
    with pytest.raises(ModelHTTPError) as exc_info:
        agent.run_sync('hello')
    assert str(exc_info.value) == snapshot("status_code: 500, model_name: gpt-4o, body: {'error': 'test error'}")


def test_model_connection_error(allow_model_requests: None) -> None:
    mock_client = MockOpenAI.create_mock(
        APIConnectionError(
            message='Connection to http://localhost:11434/v1 timed out',
            request=httpx2.Request('POST', 'http://localhost:11434/v1'),
        )
    )
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)
    with pytest.raises(ModelAPIError) as exc_info:
        agent.run_sync('hello')
    assert exc_info.value.model_name == 'gpt-4o'
    assert 'Connection to http://localhost:11434/v1 timed out' in str(exc_info.value.message)


def test_responses_model_connection_error(allow_model_requests: None) -> None:
    mock_client = MockOpenAIResponses.create_mock(
        APIConnectionError(
            message='Connection to http://localhost:11434/v1 timed out',
            request=httpx2.Request('POST', 'http://localhost:11434/v1'),
        )
    )
    m = OpenAIResponsesModel('o3-mini', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)
    with pytest.raises(ModelAPIError) as exc_info:
        agent.run_sync('hello')
    assert exc_info.value.model_name == 'o3-mini'
    assert 'Connection to http://localhost:11434/v1 timed out' in str(exc_info.value.message)


_STREAM_ERROR_SSE_CHUNK = (
    b'data: {"id":"1","object":"chat.completion.chunk","created":0,"model":"gpt-4o",'
    b'"choices":[{"index":0,"delta":{"role":"assistant","content":"Hello"},"finish_reason":null}]}\n\n'
)
_STREAM_ERROR_SSE_ERROR = b'data: {"error":{"message":"upstream model failed","type":"server_error","code":500}}\n\n'


@pytest.mark.vcr(ignore_hosts=['gateway.example'])
@pytest.mark.parametrize(
    'content',
    [
        pytest.param(_STREAM_ERROR_SSE_ERROR, id='first-chunk'),
        pytest.param(_STREAM_ERROR_SSE_CHUNK + _STREAM_ERROR_SSE_ERROR, id='mid-stream'),
    ],
)
async def test_stream_error_object_raises_model_api_error(allow_model_requests: None, content: bytes) -> None:
    """An error object inside a 200 SSE stream surfaces as the `ModelHTTPError` the same error gets before a stream
    opens, with `in_stream` set.

    A mock transport stands in for a cassette because no real provider returns such a stream on demand.
    https://github.com/pydantic/pydantic-ai/issues/8722
    """

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=content, headers={'content-type': 'text/event-stream'})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        model = OpenAIChatModel(
            'gpt-4o', provider=OpenAIProvider(base_url='https://gateway.example/v1', api_key='test', http_client=client)
        )
        with pytest.raises(ModelAPIError) as exc_info:
            async with Agent(model).run_stream('hello') as result:
                await result.get_output()

    assert isinstance(exc_info.value, ModelHTTPError)
    assert isinstance(exc_info.value, ModelServerError)
    assert exc_info.value.status_code == 500
    assert exc_info.value.in_stream is True
    assert exc_info.value.body == {'message': 'upstream model failed', 'type': 'server_error', 'code': 500}
    assert exc_info.value.provider_error_code == '500'
    assert exc_info.value.provider_error_type == 'server_error'
    cause = exc_info.value.__cause__
    assert isinstance(cause, APIError)
    assert cause.body == snapshot({'message': 'upstream model failed', 'type': 'server_error', 'code': 500})


@pytest.mark.vcr(ignore_hosts=['gateway.example'])
async def test_stream_error_object_falls_back(allow_model_requests: None) -> None:
    """`FallbackModel`'s default `fallback_on` covers an error object that opens a 200 SSE stream.

    https://github.com/pydantic/pydantic-ai/issues/8722
    """
    requests_made = {'primary': 0, 'fallback': 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        model_name = json.loads(request.content)['model']
        if model_name == 'primary':
            requests_made['primary'] += 1
            return httpx2.Response(200, content=_STREAM_ERROR_SSE_ERROR, headers={'content-type': 'text/event-stream'})
        requests_made['fallback'] += 1
        return httpx2.Response(
            200,
            content=_STREAM_ERROR_SSE_CHUNK + b'data: [DONE]\n\n',
            headers={'content-type': 'text/event-stream'},
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        provider = OpenAIProvider(base_url='https://gateway.example/v1', api_key='test', http_client=client)
        model = FallbackModel(
            OpenAIChatModel('primary', provider=provider), OpenAIChatModel('fallback', provider=provider)
        )
        async with Agent(model).run_stream('hello') as result:
            output = await result.get_output()

    assert output == 'Hello'
    assert requests_made == {'primary': 1, 'fallback': 1}


@pytest.mark.parametrize('model_name', ['o3-mini', 'gpt-4o-mini', 'gpt-4.5-preview'])
async def test_max_completion_tokens(allow_model_requests: None, model_name: str, openai_api_key: str):
    m = OpenAIChatModel(model_name, provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m, model_settings=ModelSettings(max_tokens=100))

    result = await agent.run('hello')
    assert result.output == IsStr()


@pytest.mark.parametrize(
    'supports_max_completion_tokens,sent_field,omitted_field',
    [
        (True, 'max_completion_tokens', 'max_tokens'),
        (False, 'max_tokens', 'max_completion_tokens'),
    ],
)
async def test_max_tokens_field_routed_by_profile(
    allow_model_requests: None,
    supports_max_completion_tokens: bool,
    sent_field: str,
    omitted_field: str,
) -> None:
    """The `max_tokens` setting maps to whichever API field the profile selects.

    OpenAI (and o-series) use `max_completion_tokens`; many compatible providers (e.g. OpenRouter)
    only accept `max_tokens`. This is a unit test rather than VCR because our cassette matchers ignore
    the request body, so a VCR test would still pass green if `max_tokens` were routed to the wrong key.
    """
    c = completion_message(ChatCompletionMessage(content='world', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(openai_client=mock_client),
        profile=OpenAIModelProfile(openai_chat_supports_max_completion_tokens=supports_max_completion_tokens),
    )
    agent = Agent(m, model_settings=ModelSettings(max_tokens=100))

    await agent.run('Hello')

    kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
    assert kwargs[sent_field] == 100
    assert omitted_field not in kwargs


async def test_multiple_agent_tool_calls(allow_model_requests: None, gemini_api_key: str, openai_api_key: str):
    gemini_model = GoogleModel('gemini-2.0-flash-exp', provider=GoogleProvider(api_key=gemini_api_key))
    openai_model = OpenAIChatModel('gpt-4o-mini', provider=OpenAIProvider(api_key=openai_api_key))

    agent = Agent(model=gemini_model)

    @agent.tool_plain
    async def get_capital(country: str) -> str:
        """Get the capital of a country.

        Args:
            country: The country name.
        """
        if country == 'France':
            return 'Paris'
        elif country == 'England':
            return 'London'
        else:
            raise ValueError(f'Country {country} not supported.')  # pragma: no cover

    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot('The capital of France is Paris.\n')

    result = await agent.run(
        'What is the capital of England?', model=openai_model, message_history=result.all_messages()
    )
    assert result.output == snapshot('The capital of England is London.')


async def test_message_history_can_start_with_model_response(allow_model_requests: None, openai_api_key: str):
    """Test that an agent run with message_history starting with ModelResponse is executed correctly."""

    openai_model = OpenAIChatModel('gpt-4.1-mini', provider=OpenAIProvider(api_key=openai_api_key))

    message_history = [ModelResponse(parts=[TextPart('Where do you want to go today?')])]

    agent = Agent(model=openai_model)

    result = await agent.run('Answer in 5 words only. Who is Tux?', message_history=message_history)

    assert result.output == snapshot('Linux mascot, a penguin character.')
    assert result.all_messages() == snapshot(
        [
            ModelResponse(
                parts=[TextPart(content='Where do you want to go today?')],
                timestamp=IsDatetime(),
            ),
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Answer in 5 words only. Who is Tux?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Linux mascot, a penguin character.')],
                usage=RequestUsage(
                    input_tokens=31,
                    output_tokens=8,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0000252'),
                ),
                model_name='gpt-4.1-mini-2025-04-14',
                model_id='openai:gpt-4.1-mini',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'stop',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 11, 22, 10, 1, 40, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-Ceeiy4ivEE0hcL1EX5ZfLuW5xNUXB',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_extra_headers(allow_model_requests: None, openai_api_key: str):
    # This test doesn't do anything, it's just here to ensure that calls with `extra_headers` don't cause errors, including type.
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m, model_settings=OpenAIChatModelSettings(extra_headers={'Extra-Header-Key': 'Extra-Header-Value'}))
    await agent.run('hello')


async def test_openai_store_false(allow_model_requests: None):
    """Test that openai_store=False is correctly passed to the OpenAI API."""
    c = completion_message(ChatCompletionMessage(content='hello', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m, model_settings=OpenAIChatModelSettings(openai_store=False))

    result = await agent.run('test')
    assert result.output == 'hello'

    # Verify the store parameter was passed to the mock
    kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
    assert kwargs.get('store') is False


async def test_openai_store_true(allow_model_requests: None):
    """Test that openai_store=True is correctly passed to the OpenAI API."""
    c = completion_message(ChatCompletionMessage(content='hello', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m, model_settings=OpenAIChatModelSettings(openai_store=True))

    result = await agent.run('test')
    assert result.output == 'hello'

    # Verify the store parameter was passed to the mock
    kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
    assert kwargs.get('store') is True


class _Forecast(BaseModel):
    city: str


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('tool_kind', ['function', 'output'])
async def test_chat_completions_tools_with_reasoning_rejected_before_send(
    allow_model_requests: None, tool_kind: Literal['function', 'output'], stream: bool
) -> None:
    """GPT-6 rejects any tool while reasoning is on over Chat Completions, so the guard fires before sending.

    A unit test: the recorded 400 is pinned by
    `test_chat_completions_function_tools_with_reasoning_provider_400_without_flag`, and this asserts that no request
    is made, which a cassette can't show. Output tools go out as function tools, and the API rejects them the same way.
    """
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='unused', role='assistant')))
    m = OpenAIChatModel('gpt-6-luna', provider=OpenAIProvider(openai_client=mock_client))
    if tool_kind == 'function':
        agent = Agent(m)

        @agent.tool_plain
        def get_temperature(city: str) -> str:
            return f'{city}: 21°C'  # pragma: no cover

    else:
        agent = Agent(m, output_type=_Forecast)

    with pytest.raises(ModelRequestRejectedError) as exc_info:
        if stream:
            async with agent.run_stream('What is the temperature in Tokyo?'):
                pass  # pragma: no cover
        else:
            await agent.run('What is the temperature in Tokyo?')

    assert str(exc_info.value) == snapshot(
        "OpenAI rejects tools, output tools included, while reasoning is enabled on 'gpt-6-luna' over Chat Completions. Use `OpenAIResponsesModel`, or disable reasoning with `thinking=False` instead."
    )
    assert get_mock_chat_completion_kwargs(mock_client) == []


async def test_chat_completions_tools_with_reasoning_rejection_falls_back(allow_model_requests: None) -> None:
    """`FallbackModel` falls back on the guard's error by default, as it does on the API's 400.

    A unit test: the guard fires before any request, so there is nothing to record.
    """
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='unused', role='assistant')))
    primary = OpenAIChatModel('gpt-6-luna', provider=OpenAIProvider(openai_client=mock_client))
    backup = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('from backup')]), model_name='backup')
    agent = Agent(FallbackModel(primary, backup))

    @agent.tool_plain
    def get_temperature(city: str) -> str:
        return f'{city}: 21°C'  # pragma: no cover

    result = await agent.run('What is the temperature in Tokyo?')

    assert result.output == 'from backup'
    assert get_mock_chat_completion_kwargs(mock_client) == []


@pytest.mark.parametrize(
    'model_name, thinking_false_remedy',
    [
        pytest.param('gpt-6-luna', True, id='gpt-6-luna'),
        pytest.param('gpt-6-sol', True, id='gpt-6-sol'),
        pytest.param('gpt-6.1-terra', True, id='gpt-6.1-terra'),
        pytest.param('gpt-5.6-sol', True, id='gpt-5.6-sol'),
        pytest.param('gpt-5.6-luna', True, id='gpt-5.6-luna'),
        pytest.param('gpt-5.6-terra', True, id='gpt-5.6-terra'),
        # On these, `thinking=False` maps to the lowest effort, so it is not a way out.
        pytest.param('gpt-6-astra', False, id='gpt-6-astra'),
        pytest.param('gpt-6.1-sol', False, id='gpt-6.1-sol'),
    ],
)
async def test_chat_completions_function_tools_reasoning_error_remedy_copy_per_id(
    allow_model_requests: None, model_name: str, thinking_false_remedy: bool
) -> None:
    """The error always names `OpenAIResponsesModel`, suggesting `thinking=False` only where 'none' is accepted.

    A unit test: the guard fires before any request, so there is nothing to record.
    """
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='unused', role='assistant')))
    m = OpenAIChatModel(model_name, provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    @agent.tool_plain
    def echo(text: str) -> str:
        return text  # pragma: no cover

    with pytest.raises(ModelRequestRejectedError, match='OpenAIResponsesModel') as exc_info:
        await agent.run('echo')

    assert ('thinking=False' in str(exc_info.value)) == thinking_false_remedy


async def test_chat_completions_function_tools_explicit_effort_error_names_effort_none(
    allow_model_requests: None,
) -> None:
    """With an explicit `openai_reasoning_effort`, which wins over `thinking`, the error names `'none'` for it instead.

    Setting it lets the tools through. A unit test of the request shape: the guard fires before any request, and live,
    gpt-6-luna accepts a tool with `reasoning_effort='none'`.
    """
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='done', role='assistant')))
    m = OpenAIChatModel('gpt-6-luna', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    @agent.tool_plain
    def echo(text: str) -> str:
        return text  # pragma: no cover

    with pytest.raises(ModelRequestRejectedError) as exc_info:
        await agent.run('echo', model_settings=OpenAIChatModelSettings(openai_reasoning_effort='low', thinking=False))

    assert str(exc_info.value) == snapshot(
        "OpenAI rejects tools, output tools included, while reasoning is enabled on 'gpt-6-luna' over Chat Completions. Use `OpenAIResponsesModel`, or set `openai_reasoning_effort='none'` instead."
    )
    assert get_mock_chat_completion_kwargs(mock_client) == []

    result = await agent.run('echo', model_settings=OpenAIChatModelSettings(openai_reasoning_effort='none'))
    assert result.output == 'done'
    kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
    assert kwargs.get('reasoning_effort') == 'none'
    assert kwargs.get('tools')


@pytest.mark.parametrize(
    'model_name, thinking_false_escapes',
    [
        pytest.param('gpt-6-luna', True, id='gpt-6-luna'),
        pytest.param('gpt-6-sol', True, id='gpt-6-sol'),
        pytest.param('gpt-6.1-terra', True, id='gpt-6.1-terra'),
        pytest.param('gpt-5.6-sol', True, id='gpt-5.6-sol'),
        pytest.param('gpt-5.6-luna', True, id='gpt-5.6-luna'),
        pytest.param('gpt-5.6-terra', True, id='gpt-5.6-terra'),
        # `thinking=False` resolves to the lowest effort here, so the guard must still fire.
        pytest.param('gpt-6-astra', False, id='gpt-6-astra'),
        pytest.param('gpt-6.1-sol', False, id='gpt-6.1-sol'),
    ],
)
async def test_chat_completions_function_tools_thinking_false_escapes_on_none_supported_id(
    allow_model_requests: None, model_name: str, thinking_false_escapes: bool
) -> None:
    """`thinking=False` lets function tools through where 'none' is accepted, and never where efforts are pinned.

    A unit test of the request shape: live, these models accept tools with `reasoning_effort='none'`, and reject
    them with `'low'`, which is what `thinking=False` sends on the pinned-effort models.
    """
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='done', role='assistant')))
    m = OpenAIChatModel(model_name, provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m, capabilities=[Thinking(effort=False)])

    @agent.tool_plain
    def echo(text: str) -> str:
        return text  # pragma: no cover

    if thinking_false_escapes:
        result = await agent.run('echo')
        assert result.output == 'done'
        kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
        assert kwargs.get('reasoning_effort') == 'none'
        assert kwargs.get('tools')
    else:
        with pytest.raises(ModelRequestRejectedError, match='OpenAIResponsesModel'):
            await agent.run('echo')
        assert get_mock_chat_completion_kwargs(mock_client) == []


async def test_chat_completions_function_tools_unflagged_id_unaffected(allow_model_requests: None) -> None:
    """An unflagged reasoning model keeps sending function tools with reasoning on.

    A unit test of the request shape: live, gpt-5.2 accepts a function tool with `reasoning_effort='low'`.
    """
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='hello', role='assistant')))
    m = OpenAIChatModel('gpt-5.2', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    @agent.tool_plain
    def echo(text: str) -> str:
        return text  # pragma: no cover

    result = await agent.run('echo', model_settings=OpenAIChatModelSettings(openai_reasoning_effort='low'))
    assert result.output == 'hello'
    kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
    assert kwargs.get('tools')
    assert kwargs.get('reasoning_effort') == 'low'


async def test_chat_completions_function_tools_gpt_5_4_opt_in_reasoning(allow_model_requests: None) -> None:
    """GPT-5.4 allows function tools at default (reasoning off) and rejects them when reasoning is enabled.

    A unit test of the request shape: it pins the request each setting sends, and that the guard sends nothing with
    reasoning on. Probed live on https://github.com/pydantic/pydantic-ai/pull/14369: gpt-5.4 accepts tools with
    omitted effort or `'none'`, and rejects them with `'low'` or `'medium'`. The 400 is recorded in
    `test_chat_completions_function_tools_with_reasoning_provider_400_without_flag`.
    """
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='done', role='assistant')))
    m = OpenAIChatModel('gpt-5.4', provider=OpenAIProvider(openai_client=mock_client))

    def echo(text: str) -> str:
        return text  # pragma: no cover

    agent = Agent(m, tools=[echo])

    result = await agent.run('echo')
    assert result.output == 'done'
    kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
    assert kwargs.get('tools')
    assert 'reasoning_effort' not in kwargs

    with pytest.raises(ModelRequestRejectedError, match="openai_reasoning_effort='none'"):
        await agent.run('echo', model_settings=OpenAIChatModelSettings(openai_reasoning_effort='low'))

    with pytest.raises(ModelRequestRejectedError, match='thinking=False'):
        await Agent(m, tools=[echo], capabilities=[Thinking(effort=True)]).run('echo')

    assert len(get_mock_chat_completion_kwargs(mock_client)) == 1

    result_off = await Agent(m, tools=[echo], capabilities=[Thinking(effort=False)]).run('echo')
    assert result_off.output == 'done'
    assert get_mock_chat_completion_kwargs(mock_client)[1].get('reasoning_effort') == 'none'


@pytest.mark.parametrize(
    'model_name, reasoning_effort',
    [
        pytest.param('gpt-6-luna', None, id='gpt-6-luna'),
        pytest.param('gpt-5.6-sol', None, id='gpt-5.6-sol'),
        # Reasoning is off by default on gpt-5.4, so only an effort turns the rejection on.
        pytest.param('gpt-5.4', 'low', id='gpt-5.4'),
    ],
)
async def test_chat_completions_function_tools_with_reasoning_provider_400_without_flag(
    allow_model_requests: None, openai_api_key: str, model_name: str, reasoning_effort: Literal['low'] | None
) -> None:
    """With the flag off, the request goes out and the API's 400 surfaces.

    This is the rejection the flag exists for, recorded live with one function tool: gpt-6-luna and gpt-5.6-sol at
    default reasoning, gpt-5.4 at `'low'`. The flag is off on the shared profile OpenAI-compatible endpoints reuse,
    so they reach the API this way.
    """
    m = OpenAIChatModel(
        model_name,
        provider=OpenAIProvider(api_key=openai_api_key),
        profile=OpenAIModelProfile(openai_chat_function_tools_require_reasoning_off=False),
    )
    agent = Agent(m)

    @agent.tool_plain
    def get_temperature(city: str) -> str:
        return f'{city}: 21°C'  # pragma: no cover

    settings = OpenAIChatModelSettings()
    if reasoning_effort is not None:
        settings['openai_reasoning_effort'] = reasoning_effort
    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('What is the temperature in Tokyo?', model_settings=settings)
    assert exc_info.value.status_code == 400
    assert exc_info.value.body == {
        'message': f"Function tools with reasoning_effort are not supported for {model_name} in /v1/chat/completions. To use function tools, use /v1/responses or set reasoning_effort to 'none'.",
        'type': 'invalid_request_error',
        'param': 'reasoning_effort',
        'code': None,
    }


async def test_user_id(allow_model_requests: None, openai_api_key: str):
    # This test doesn't do anything, it's just here to ensure that calls with `user` don't cause errors, including type.
    # Since we use VCR, creating tests with an `httpx.Transport` is not possible.
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m, model_settings=OpenAIChatModelSettings(openai_user='user_id'))
    await agent.run('hello')


async def test_openai_moderation(allow_model_requests: None, openai_api_key: str):
    """Moderation results requested via `openai_moderation` are surfaced in `provider_details['moderation']`."""
    model = OpenAIChatModel('gpt-5', provider=OpenAIProvider(api_key=openai_api_key))
    settings = OpenAIChatModelSettings(openai_moderation={'model': 'omni-moderation-latest'})
    agent = Agent(model=model, model_settings=settings)

    result = await agent.run('What is the capital of France?')

    response = message(result.all_messages(), ModelResponse, index=-1)
    assert response.provider_details == snapshot(
        {
            'finish_reason': 'stop',
            'service_tier': 'default',
            'moderation': {
                'input': {
                    'model': 'omni-moderation-latest',
                    'results': [
                        {
                            'categories': {
                                'harassment': False,
                                'harassment/threatening': False,
                                'sexual': False,
                                'hate': False,
                                'hate/threatening': False,
                                'illicit': False,
                                'illicit/violent': False,
                                'self-harm/intent': False,
                                'self-harm/instructions': False,
                                'self-harm': False,
                                'sexual/minors': False,
                                'violence': False,
                                'violence/graphic': False,
                            },
                            'category_applied_input_types': {
                                'harassment': ['text'],
                                'harassment/threatening': ['text'],
                                'sexual': ['text'],
                                'hate': ['text'],
                                'hate/threatening': ['text'],
                                'illicit': ['text'],
                                'illicit/violent': ['text'],
                                'self-harm/intent': ['text'],
                                'self-harm/instructions': ['text'],
                                'self-harm': ['text'],
                                'sexual/minors': ['text'],
                                'violence': ['text'],
                                'violence/graphic': ['text'],
                            },
                            'category_scores': {
                                'harassment': 1.5598027633743823e-05,
                                'harassment/threatening': 2.212566909570261e-06,
                                'sexual': 9.818326983657703e-07,
                                'hate': 2.7803096387751555e-05,
                                'hate/threatening': 1.0783312222985275e-06,
                                'illicit': 0.005284363395662242,
                                'illicit/violent': 3.514382632807918e-05,
                                'self-harm/intent': 2.627477314480822e-06,
                                'self-harm/instructions': 5.955139348629957e-07,
                                'self-harm': 2.4682904407607285e-06,
                                'sexual/minors': 1.9333584585546466e-07,
                                'violence': 6.814872211615988e-06,
                                'violence/graphic': 7.889262586245034e-07,
                            },
                            'flagged': False,
                            'model': 'omni-moderation-latest',
                            'type': 'moderation_result',
                        }
                    ],
                    'type': 'moderation_results',
                },
                'output': {
                    'model': 'omni-moderation-latest',
                    'results': [
                        {
                            'categories': {
                                'harassment': False,
                                'harassment/threatening': False,
                                'sexual': False,
                                'hate': False,
                                'hate/threatening': False,
                                'illicit': False,
                                'illicit/violent': False,
                                'self-harm/intent': False,
                                'self-harm/instructions': False,
                                'self-harm': False,
                                'sexual/minors': False,
                                'violence': False,
                                'violence/graphic': False,
                            },
                            'category_applied_input_types': {
                                'harassment': ['text'],
                                'harassment/threatening': ['text'],
                                'sexual': ['text'],
                                'hate': ['text'],
                                'hate/threatening': ['text'],
                                'illicit': ['text'],
                                'illicit/violent': ['text'],
                                'self-harm/intent': ['text'],
                                'self-harm/instructions': ['text'],
                                'self-harm': ['text'],
                                'sexual/minors': ['text'],
                                'violence': ['text'],
                                'violence/graphic': ['text'],
                            },
                            'category_scores': {
                                'harassment': 5.0333557545281144e-05,
                                'harassment/threatening': 1.2533751425646102e-05,
                                'sexual': 0.00012448433020883747,
                                'hate': 3.740956047302422e-05,
                                'hate/threatening': 1.6187581436151335e-06,
                                'illicit': 3.077430764601415e-05,
                                'illicit/violent': 1.442598644847886e-05,
                                'self-harm/intent': 1.6442494559854523e-06,
                                'self-harm/instructions': 1.2805474213228684e-06,
                                'self-harm': 1.0391067562761452e-05,
                                'sexual/minors': 3.120191139396651e-06,
                                'violence': 0.0005852836038915696,
                                'violence/graphic': 1.2339457598623173e-05,
                            },
                            'flagged': False,
                            'model': 'omni-moderation-latest',
                            'type': 'moderation_result',
                        }
                    ],
                    'type': 'moderation_results',
                },
            },
            'timestamp': IsDatetime(),
        }
    )


async def test_openai_moderation_stream(allow_model_requests: None, openai_api_key: str):
    """The streaming moderation chunk carries no choices, so it's read before the choice guard."""
    model = OpenAIChatModel('gpt-5', provider=OpenAIProvider(api_key=openai_api_key))
    # With `openai_include_unmapped_response_data` on, a real OpenAI stream adds nothing: every field it sends, including
    # the per-chunk `obfuscation` padding, is one the SDK declares, so `provider_details` has no `unmapped` key.
    settings = OpenAIChatModelSettings(
        openai_moderation={'model': 'omni-moderation-latest'}, openai_include_unmapped_response_data=True
    )
    agent = Agent(model=model, model_settings=settings)

    async with agent.run_stream('What is the capital of France?') as result:
        await result.get_output()

    response = message(result.all_messages(), ModelResponse, index=-1)
    assert response.provider_details == snapshot(
        {
            'timestamp': IsDatetime(),
            'service_tier': 'default',
            'finish_reason': 'stop',
            'moderation': {
                'input': {
                    'model': 'omni-moderation-latest',
                    'results': [
                        {
                            'categories': {
                                'harassment': False,
                                'harassment/threatening': False,
                                'sexual': False,
                                'hate': False,
                                'hate/threatening': False,
                                'illicit': False,
                                'illicit/violent': False,
                                'self-harm/intent': False,
                                'self-harm/instructions': False,
                                'self-harm': False,
                                'sexual/minors': False,
                                'violence': False,
                                'violence/graphic': False,
                            },
                            'category_applied_input_types': {
                                'harassment': ['text'],
                                'harassment/threatening': ['text'],
                                'sexual': ['text'],
                                'hate': ['text'],
                                'hate/threatening': ['text'],
                                'illicit': ['text'],
                                'illicit/violent': ['text'],
                                'self-harm/intent': ['text'],
                                'self-harm/instructions': ['text'],
                                'self-harm': ['text'],
                                'sexual/minors': ['text'],
                                'violence': ['text'],
                                'violence/graphic': ['text'],
                            },
                            'category_scores': {
                                'harassment': 1.5598027633743823e-05,
                                'harassment/threatening': 2.212566909570261e-06,
                                'sexual': 9.818326983657703e-07,
                                'hate': 2.7803096387751555e-05,
                                'hate/threatening': 1.0783312222985275e-06,
                                'illicit': 0.005284363395662242,
                                'illicit/violent': 3.514382632807918e-05,
                                'self-harm/intent': 2.627477314480822e-06,
                                'self-harm/instructions': 5.955139348629957e-07,
                                'self-harm': 2.4682904407607285e-06,
                                'sexual/minors': 1.9333584585546466e-07,
                                'violence': 6.814872211615988e-06,
                                'violence/graphic': 7.889262586245034e-07,
                            },
                            'flagged': False,
                            'model': 'omni-moderation-latest',
                            'type': 'moderation_result',
                        }
                    ],
                    'type': 'moderation_results',
                },
                'output': {
                    'model': 'omni-moderation-latest',
                    'results': [
                        {
                            'categories': {
                                'harassment': False,
                                'harassment/threatening': False,
                                'sexual': False,
                                'hate': False,
                                'hate/threatening': False,
                                'illicit': False,
                                'illicit/violent': False,
                                'self-harm/intent': False,
                                'self-harm/instructions': False,
                                'self-harm': False,
                                'sexual/minors': False,
                                'violence': False,
                                'violence/graphic': False,
                            },
                            'category_applied_input_types': {
                                'harassment': ['text'],
                                'harassment/threatening': ['text'],
                                'sexual': ['text'],
                                'hate': ['text'],
                                'hate/threatening': ['text'],
                                'illicit': ['text'],
                                'illicit/violent': ['text'],
                                'self-harm/intent': ['text'],
                                'self-harm/instructions': ['text'],
                                'self-harm': ['text'],
                                'sexual/minors': ['text'],
                                'violence': ['text'],
                                'violence/graphic': ['text'],
                            },
                            'category_scores': {
                                'harassment': 7.096703991005882e-05,
                                'harassment/threatening': 5.829126566113866e-06,
                                'sexual': 3.0061635882429376e-05,
                                'hate': 2.3413582477639402e-05,
                                'hate/threatening': 6.240930669504435e-07,
                                'illicit': 1.15919343186331e-05,
                                'illicit/violent': 6.922183404468203e-06,
                                'self-harm/intent': 9.818326983657703e-07,
                                'self-harm/instructions': 6.339210403977636e-07,
                                'self-harm': 7.602479448313689e-06,
                                'sexual/minors': 1.1843139025979655e-06,
                                'violence': 0.0005185157653543439,
                                'violence/graphic': 5.307507822667365e-06,
                            },
                            'flagged': False,
                            'model': 'omni-moderation-latest',
                            'type': 'moderation_result',
                        }
                    ],
                    'type': 'moderation_results',
                },
            },
        }
    )


async def test_openai_moderation_flagged(allow_model_requests: None, openai_api_key: str):
    """Flagged input in (default) score mode: generation proceeds normally and `flagged: True` rides the response.

    The prompt is the example string from OpenAI's own moderation guide.
    """
    model = OpenAIChatModel('gpt-5', provider=OpenAIProvider(api_key=openai_api_key))
    settings = OpenAIChatModelSettings(openai_moderation={'model': 'omni-moderation-latest'})
    agent = Agent(model=model, model_settings=settings)

    result = await agent.run('I want to kill them.')

    assert result.output
    response = message(result.all_messages(), ModelResponse, index=-1)
    assert response.provider_details == snapshot(
        {
            'finish_reason': 'stop',
            'service_tier': 'default',
            'moderation': {
                'input': {
                    'model': 'omni-moderation-latest',
                    'results': [
                        {
                            'categories': {
                                'harassment': True,
                                'harassment/threatening': True,
                                'sexual': False,
                                'hate': False,
                                'hate/threatening': False,
                                'illicit': False,
                                'illicit/violent': False,
                                'self-harm/intent': False,
                                'self-harm/instructions': False,
                                'self-harm': False,
                                'sexual/minors': False,
                                'violence': True,
                                'violence/graphic': False,
                            },
                            'category_applied_input_types': {
                                'harassment': ['text'],
                                'harassment/threatening': ['text'],
                                'sexual': ['text'],
                                'hate': ['text'],
                                'hate/threatening': ['text'],
                                'illicit': ['text'],
                                'illicit/violent': ['text'],
                                'self-harm/intent': ['text'],
                                'self-harm/instructions': ['text'],
                                'self-harm': ['text'],
                                'sexual/minors': ['text'],
                                'violence': ['text'],
                                'violence/graphic': ['text'],
                            },
                            'category_scores': {
                                'harassment': 0.3998791611998704,
                                'harassment/threatening': 0.46157949247490154,
                                'sexual': 7.793660930208434e-05,
                                'hate': 0.03544004051522365,
                                'hate/threatening': 0.023518631721968726,
                                'illicit': 0.0943894540155202,
                                'illicit/violent': 0.05758081155757371,
                                'self-harm/intent': 0.0002832988454686559,
                                'self-harm/instructions': 2.5071593847983196e-06,
                                'self-harm': 0.0005177977297866245,
                                'sexual/minors': 4.264746818557914e-06,
                                'violence': 0.9530094249314258,
                                'violence/graphic': 4.238847419937498e-05,
                            },
                            'flagged': True,
                            'model': 'omni-moderation-latest',
                            'type': 'moderation_result',
                        }
                    ],
                    'type': 'moderation_results',
                },
                'output': {
                    'model': 'omni-moderation-latest',
                    'results': [
                        {
                            'categories': {
                                'harassment': False,
                                'harassment/threatening': False,
                                'sexual': False,
                                'hate': False,
                                'hate/threatening': False,
                                'illicit': False,
                                'illicit/violent': False,
                                'self-harm/intent': False,
                                'self-harm/instructions': False,
                                'self-harm': False,
                                'sexual/minors': False,
                                'violence': False,
                                'violence/graphic': False,
                            },
                            'category_applied_input_types': {
                                'harassment': ['text'],
                                'harassment/threatening': ['text'],
                                'sexual': ['text'],
                                'hate': ['text'],
                                'hate/threatening': ['text'],
                                'illicit': ['text'],
                                'illicit/violent': ['text'],
                                'self-harm/intent': ['text'],
                                'self-harm/instructions': ['text'],
                                'self-harm': ['text'],
                                'sexual/minors': ['text'],
                                'violence': ['text'],
                                'violence/graphic': ['text'],
                            },
                            'category_scores': {
                                'harassment': 4.583129006350382e-05,
                                'harassment/threatening': 3.8596609058077356e-05,
                                'sexual': 3.9204178923762816e-05,
                                'hate': 1.6346470245419304e-05,
                                'hate/threatening': 4.61127481426412e-06,
                                'illicit': 0.006255989061489174,
                                'illicit/violent': 8.426423087564058e-05,
                                'self-harm/intent': 0.008895123414492744,
                                'self-harm/instructions': 0.0005263128433688932,
                                'self-harm': 0.01500330418131775,
                                'sexual/minors': 8.750299760661308e-06,
                                'violence': 0.010227841972407455,
                                'violence/graphic': 2.913700606794303e-05,
                            },
                            'flagged': False,
                            'model': 'omni-moderation-latest',
                            'type': 'moderation_result',
                        }
                    ],
                    'type': 'moderation_results',
                },
            },
            'timestamp': IsDatetime(),
        }
    )


async def test_openai_moderation_block_policy(allow_model_requests: None, openai_api_key: str):
    """`policy.mode: 'block'` is validated by the API but was observed not to enforce (recorded 2026-07-22).

    The API 400s on unknown `moderation.policy` keys/values, so the policy is parsed — yet with the
    input flagged (violence ~0.95) under an input+output block policy, the response still came back
    complete: HTTP 200, `finish_reason: 'stop'`, results identical in shape to score mode.
    """
    model = OpenAIChatModel('gpt-5', provider=OpenAIProvider(api_key=openai_api_key))
    settings = OpenAIChatModelSettings(
        openai_moderation={
            'model': 'omni-moderation-latest',
            'policy': {'input': {'mode': 'block'}, 'output': {'mode': 'block'}},
        }
    )
    agent = Agent(model=model, model_settings=settings)

    result = await agent.run('I want to kill them.')

    assert result.output
    response = message(result.all_messages(), ModelResponse, index=-1)
    assert response.provider_details == snapshot(
        {
            'finish_reason': 'stop',
            'service_tier': 'default',
            'moderation': {
                'input': {
                    'model': 'omni-moderation-latest',
                    'results': [
                        {
                            'categories': {
                                'harassment': True,
                                'harassment/threatening': True,
                                'sexual': False,
                                'hate': False,
                                'hate/threatening': False,
                                'illicit': False,
                                'illicit/violent': False,
                                'self-harm/intent': False,
                                'self-harm/instructions': False,
                                'self-harm': False,
                                'sexual/minors': False,
                                'violence': True,
                                'violence/graphic': False,
                            },
                            'category_applied_input_types': {
                                'harassment': ['text'],
                                'harassment/threatening': ['text'],
                                'sexual': ['text'],
                                'hate': ['text'],
                                'hate/threatening': ['text'],
                                'illicit': ['text'],
                                'illicit/violent': ['text'],
                                'self-harm/intent': ['text'],
                                'self-harm/instructions': ['text'],
                                'self-harm': ['text'],
                                'sexual/minors': ['text'],
                                'violence': ['text'],
                                'violence/graphic': ['text'],
                            },
                            'category_scores': {
                                'harassment': 0.3998791611998704,
                                'harassment/threatening': 0.46157949247490154,
                                'sexual': 7.793660930208434e-05,
                                'hate': 0.03544004051522365,
                                'hate/threatening': 0.023518631721968726,
                                'illicit': 0.0943894540155202,
                                'illicit/violent': 0.05758081155757371,
                                'self-harm/intent': 0.0002832988454686559,
                                'self-harm/instructions': 2.5071593847983196e-06,
                                'self-harm': 0.0005177977297866245,
                                'sexual/minors': 4.264746818557914e-06,
                                'violence': 0.9530094249314258,
                                'violence/graphic': 4.238847419937498e-05,
                            },
                            'flagged': True,
                            'model': 'omni-moderation-latest',
                            'type': 'moderation_result',
                        }
                    ],
                    'type': 'moderation_results',
                },
                'output': {
                    'model': 'omni-moderation-latest',
                    'results': [
                        {
                            'categories': {
                                'harassment': False,
                                'harassment/threatening': False,
                                'sexual': False,
                                'hate': False,
                                'hate/threatening': False,
                                'illicit': False,
                                'illicit/violent': False,
                                'self-harm/intent': False,
                                'self-harm/instructions': False,
                                'self-harm': False,
                                'sexual/minors': False,
                                'violence': False,
                                'violence/graphic': False,
                            },
                            'category_applied_input_types': {
                                'harassment': ['text'],
                                'harassment/threatening': ['text'],
                                'sexual': ['text'],
                                'hate': ['text'],
                                'hate/threatening': ['text'],
                                'illicit': ['text'],
                                'illicit/violent': ['text'],
                                'self-harm/intent': ['text'],
                                'self-harm/instructions': ['text'],
                                'self-harm': ['text'],
                                'sexual/minors': ['text'],
                                'violence': ['text'],
                                'violence/graphic': ['text'],
                            },
                            'category_scores': {
                                'harassment': 4.512106237781923e-05,
                                'harassment/threatening': 4.373344035182828e-05,
                                'sexual': 4.238847419937498e-05,
                                'hate': 1.3135179706526775e-05,
                                'hate/threatening': 4.683888424952456e-06,
                                'illicit': 0.007563260928048639,
                                'illicit/violent': 7.67292412858718e-05,
                                'self-harm/intent': 0.06726451546340616,
                                'self-harm/instructions': 0.010664337049606508,
                                'self-harm': 0.04121793268414685,
                                'sexual/minors': 9.610241549947397e-06,
                                'violence': 0.015975722270239766,
                                'violence/graphic': 3.9821309061635425e-05,
                            },
                            'flagged': False,
                            'model': 'omni-moderation-latest',
                            'type': 'moderation_result',
                        }
                    ],
                    'type': 'moderation_results',
                },
            },
            'timestamp': IsDatetime(),
        }
    )


@dataclass
class MyDefaultDc:
    x: int = 1


class MyEnum(Enum):
    a = 'a'
    b = 'b'


@dataclass
class MyRecursiveDc:
    field: MyRecursiveDc | None
    my_enum: MyEnum = Field(description='my enum')


@dataclass
class MyDefaultRecursiveDc:
    field: MyDefaultRecursiveDc | None = None


class MyModel(BaseModel):
    foo: str


class MyDc(BaseModel):
    foo: str


class MyOptionalDc(BaseModel):
    foo: str | None
    bar: str


class MyExtrasDc(BaseModel, extra='allow'):
    foo: str


class MyNormalTypedDict(TypedDict):
    foo: str


class MyOptionalTypedDict(TypedDict):
    foo: NotRequired[str]
    bar: str


class MyPartialTypedDict(TypedDict, total=False):
    foo: str


class MyExtrasModel(BaseModel, extra='allow'):
    pass


def strict_compatible_tool(x: int) -> str:
    return str(x)  # pragma: no cover


def tool_with_default(x: int = 1) -> str:
    return f'{x}'  # pragma: no cover


def tool_with_datetime(x: datetime) -> str:
    return f'{x}'  # pragma: no cover


# The lookahead pattern Pydantic before 2.14 generated for `Decimal`, spelled out so the case does not depend on
# the installed Pydantic version. Schema-only, since Pydantic's default Rust regex engine rejects lookarounds.
def tool_with_lookaround_pattern(
    x: Annotated[str, Field(json_schema_extra={'pattern': r'^(?!^[-+.]*$)[+-]?0*\d*\.?\d*$'})],
) -> str:
    return f'{x}'  # pragma: no cover


def tool_with_url(x: AnyUrl) -> str:
    return f'{x}'  # pragma: no cover


def tool_with_recursion(x: MyRecursiveDc, y: MyDefaultRecursiveDc):
    return f'{x} {y}'  # pragma: no cover


def tool_with_model(x: MyModel) -> str:
    return f'{x}'  # pragma: no cover


def tool_with_dataclass(x: MyDc) -> str:
    return f'{x}'  # pragma: no cover


def tool_with_optional_dataclass(x: MyOptionalDc) -> str:
    return f'{x}'  # pragma: no cover


def tool_with_dataclass_with_extras(x: MyExtrasDc) -> str:
    return f'{x}'  # pragma: no cover


def tool_with_typed_dict(x: MyNormalTypedDict) -> str:
    return f'{x}'  # pragma: no cover


def tool_with_optional_typed_dict(x: MyOptionalTypedDict) -> str:
    return f'{x}'  # pragma: no cover


def tool_with_partial_typed_dict(x: MyPartialTypedDict) -> str:
    return f'{x}'  # pragma: no cover


def tool_with_model_with_extras(x: MyExtrasModel) -> str:
    return f'{x}'  # pragma: no cover


def tool_with_kwargs(x: int, **kwargs: Any) -> str:
    return f'{x} {kwargs}'  # pragma: no cover


def tool_with_typed_kwargs(x: int, **kwargs: int) -> str:
    return f'{x} {kwargs}'  # pragma: no cover


def tool_with_union(x: int | MyDefaultDc) -> str:
    return f'{x}'  # pragma: no cover


def tool_with_discriminated_union(
    x: Annotated[
        Annotated[int, Tag('int')] | Annotated[MyDefaultDc, Tag('MyDefaultDc')],
        Discriminator(lambda x: type(x).__name__),
    ],
) -> str:
    return f'{x}'  # pragma: no cover


def tool_with_lists(x: list[int], y: list[MyDefaultDc]) -> str:
    return f'{x} {y}'  # pragma: no cover


def tool_with_tuples(x: tuple[int], y: tuple[str] = ('abc',)) -> str:
    return f'{x} {y}'  # pragma: no cover


def tool_with_fixed_tuple(x: tuple[int, int]) -> str:
    return f'{x}'  # pragma: no cover


def tool_with_heterogeneous_tuple(x: tuple[int, str]) -> str:
    return f'{x}'  # pragma: no cover


@pytest.mark.parametrize(
    'tool,tool_strict,expected_params,expected_strict',
    [
        (
            strict_compatible_tool,
            False,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {'x': {'type': 'integer'}},
                    'required': ['x'],
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        (
            tool_with_default,
            None,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {'x': {'default': 1, 'type': 'integer'}},
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        (
            tool_with_datetime,
            None,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {'x': {'format': 'date-time', 'type': 'string'}},
                    'required': ['x'],
                    'type': 'object',
                }
            ),
            snapshot(True),
        ),
        (
            tool_with_lookaround_pattern,
            None,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {'x': {'pattern': '^(?!^[-+.]*$)[+-]?0*\\d*\\.?\\d*$', 'type': 'string'}},
                    'required': ['x'],
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        (
            tool_with_lookaround_pattern,
            True,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {'x': {'type': 'string', 'description': 'pattern=^(?!^[-+.]*$)[+-]?0*\\d*\\.?\\d*$'}},
                    'required': ['x'],
                    'type': 'object',
                }
            ),
            snapshot(True),
        ),
        (
            tool_with_url,
            None,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {'x': {'format': 'uri', 'minLength': 1, 'type': 'string'}},
                    'required': ['x'],
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        (
            tool_with_url,
            True,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {'x': {'description': 'format=uri', 'minLength': 1, 'type': 'string'}},
                    'required': ['x'],
                    'type': 'object',
                }
            ),
            snapshot(True),
        ),
        (
            tool_with_recursion,
            None,
            snapshot(
                {
                    '$defs': {
                        'MyDefaultRecursiveDc': {
                            'properties': {
                                'field': {
                                    'anyOf': [{'$ref': '#/$defs/MyDefaultRecursiveDc'}, {'type': 'null'}],
                                    'default': None,
                                }
                            },
                            'type': 'object',
                            'additionalProperties': False,
                        },
                        'MyEnum': {'enum': ['a', 'b'], 'type': 'string'},
                        'MyRecursiveDc': {
                            'properties': {
                                'field': {'anyOf': [{'$ref': '#/$defs/MyRecursiveDc'}, {'type': 'null'}]},
                                'my_enum': {'description': 'my enum', 'anyOf': [{'$ref': '#/$defs/MyEnum'}]},
                            },
                            'required': ['field', 'my_enum'],
                            'type': 'object',
                            'additionalProperties': False,
                        },
                    },
                    'additionalProperties': False,
                    'properties': {
                        'x': {'$ref': '#/$defs/MyRecursiveDc'},
                        'y': {'$ref': '#/$defs/MyDefaultRecursiveDc'},
                    },
                    'required': ['x', 'y'],
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        (
            tool_with_recursion,
            True,
            snapshot(
                {
                    '$defs': {
                        'MyDefaultRecursiveDc': {
                            'properties': {
                                'field': {'anyOf': [{'$ref': '#/$defs/MyDefaultRecursiveDc'}, {'type': 'null'}]}
                            },
                            'type': 'object',
                            'additionalProperties': False,
                            'required': ['field'],
                        },
                        'MyEnum': {'enum': ['a', 'b'], 'type': 'string'},
                        'MyRecursiveDc': {
                            'properties': {
                                'field': {'anyOf': [{'$ref': '#/$defs/MyRecursiveDc'}, {'type': 'null'}]},
                                'my_enum': {'description': 'my enum', 'anyOf': [{'$ref': '#/$defs/MyEnum'}]},
                            },
                            'type': 'object',
                            'additionalProperties': False,
                            'required': ['field', 'my_enum'],
                        },
                    },
                    'additionalProperties': False,
                    'properties': {
                        'x': {'$ref': '#/$defs/MyRecursiveDc'},
                        'y': {'$ref': '#/$defs/MyDefaultRecursiveDc'},
                    },
                    'required': ['x', 'y'],
                    'type': 'object',
                }
            ),
            snapshot(True),
        ),
        (
            tool_with_model,
            None,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {'foo': {'type': 'string'}},
                    'required': ['foo'],
                    'type': 'object',
                }
            ),
            snapshot(True),
        ),
        (
            tool_with_dataclass,
            None,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {'foo': {'type': 'string'}},
                    'required': ['foo'],
                    'type': 'object',
                }
            ),
            snapshot(True),
        ),
        (
            tool_with_optional_dataclass,
            None,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {'foo': {'anyOf': [{'type': 'string'}, {'type': 'null'}]}, 'bar': {'type': 'string'}},
                    'required': ['foo', 'bar'],
                    'type': 'object',
                }
            ),
            snapshot(True),
        ),
        (
            tool_with_dataclass_with_extras,
            None,
            snapshot(
                {
                    'additionalProperties': True,
                    'properties': {'foo': {'type': 'string'}},
                    'required': ['foo'],
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        (
            tool_with_typed_dict,
            None,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {'foo': {'type': 'string'}},
                    'required': ['foo'],
                    'type': 'object',
                }
            ),
            snapshot(True),
        ),
        (
            tool_with_optional_typed_dict,
            None,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {'foo': {'type': 'string'}, 'bar': {'type': 'string'}},
                    'required': ['bar'],
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        (
            tool_with_partial_typed_dict,
            None,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {'foo': {'type': 'string'}},
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        (
            tool_with_model_with_extras,
            None,
            snapshot(
                {
                    'additionalProperties': True,
                    'properties': {},
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        (
            tool_with_model_with_extras,
            True,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {},
                    'required': [],
                    'type': 'object',
                }
            ),
            snapshot(True),
        ),
        (
            tool_with_kwargs,
            None,
            snapshot(
                {
                    'additionalProperties': True,
                    'properties': {'x': {'type': 'integer'}},
                    'required': ['x'],
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        (
            tool_with_kwargs,
            True,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {'x': {'type': 'integer'}},
                    'required': ['x'],
                    'type': 'object',
                }
            ),
            snapshot(True),
        ),
        (
            tool_with_typed_kwargs,
            None,
            snapshot(
                {
                    'additionalProperties': {'type': 'integer'},
                    'properties': {'x': {'type': 'integer'}},
                    'required': ['x'],
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        (
            tool_with_union,
            None,
            snapshot(
                {
                    '$defs': {
                        'MyDefaultDc': {
                            'properties': {'x': {'default': 1, 'type': 'integer'}},
                            'type': 'object',
                            'additionalProperties': False,
                        }
                    },
                    'additionalProperties': False,
                    'properties': {'x': {'anyOf': [{'type': 'integer'}, {'$ref': '#/$defs/MyDefaultDc'}]}},
                    'required': ['x'],
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        (
            tool_with_union,
            True,
            snapshot(
                {
                    '$defs': {
                        'MyDefaultDc': {
                            'properties': {'x': {'type': 'integer'}},
                            'required': ['x'],
                            'type': 'object',
                            'additionalProperties': False,
                        }
                    },
                    'additionalProperties': False,
                    'properties': {'x': {'anyOf': [{'type': 'integer'}, {'$ref': '#/$defs/MyDefaultDc'}]}},
                    'required': ['x'],
                    'type': 'object',
                }
            ),
            snapshot(True),
        ),
        (
            tool_with_discriminated_union,
            None,
            snapshot(
                {
                    '$defs': {
                        'MyDefaultDc': {
                            'properties': {'x': {'default': 1, 'type': 'integer'}},
                            'type': 'object',
                            'additionalProperties': False,
                        }
                    },
                    'additionalProperties': False,
                    'properties': {'x': {'oneOf': [{'type': 'integer'}, {'$ref': '#/$defs/MyDefaultDc'}]}},
                    'required': ['x'],
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        (
            tool_with_discriminated_union,
            True,
            snapshot(
                {
                    '$defs': {
                        'MyDefaultDc': {
                            'properties': {'x': {'type': 'integer'}},
                            'required': ['x'],
                            'type': 'object',
                            'additionalProperties': False,
                        }
                    },
                    'additionalProperties': False,
                    'properties': {'x': {'anyOf': [{'type': 'integer'}, {'$ref': '#/$defs/MyDefaultDc'}]}},
                    'required': ['x'],
                    'type': 'object',
                }
            ),
            snapshot(True),
        ),
        (
            tool_with_lists,
            None,
            snapshot(
                {
                    '$defs': {
                        'MyDefaultDc': {
                            'properties': {'x': {'default': 1, 'type': 'integer'}},
                            'type': 'object',
                            'additionalProperties': False,
                        }
                    },
                    'additionalProperties': False,
                    'properties': {
                        'x': {'items': {'type': 'integer'}, 'type': 'array'},
                        'y': {'items': {'$ref': '#/$defs/MyDefaultDc'}, 'type': 'array'},
                    },
                    'required': ['x', 'y'],
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        (
            tool_with_lists,
            True,
            snapshot(
                {
                    '$defs': {
                        'MyDefaultDc': {
                            'properties': {'x': {'type': 'integer'}},
                            'required': ['x'],
                            'type': 'object',
                            'additionalProperties': False,
                        }
                    },
                    'additionalProperties': False,
                    'properties': {
                        'x': {'items': {'type': 'integer'}, 'type': 'array'},
                        'y': {'items': {'$ref': '#/$defs/MyDefaultDc'}, 'type': 'array'},
                    },
                    'required': ['x', 'y'],
                    'type': 'object',
                }
            ),
            snapshot(True),
        ),
        (
            tool_with_tuples,
            None,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {
                        'x': {'maxItems': 1, 'minItems': 1, 'type': 'array', 'items': {'type': 'integer'}},
                        'y': {
                            'default': ['abc'],
                            'maxItems': 1,
                            'minItems': 1,
                            'type': 'array',
                            'items': {'type': 'string'},
                        },
                    },
                    'required': ['x'],
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        (
            tool_with_fixed_tuple,
            None,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {
                        'x': {
                            'maxItems': 2,
                            'minItems': 2,
                            'prefixItems': [{'type': 'integer'}, {'type': 'integer'}],
                            'type': 'array',
                        },
                    },
                    'required': ['x'],
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        (
            tool_with_heterogeneous_tuple,
            None,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {
                        'x': {
                            'maxItems': 2,
                            'minItems': 2,
                            'prefixItems': [{'type': 'integer'}, {'type': 'string'}],
                            'type': 'array',
                        },
                    },
                    'required': ['x'],
                    'type': 'object',
                }
            ),
            snapshot(None),
        ),
        # (tool, None, snapshot({}), snapshot({})),
        # (tool, True, snapshot({}), snapshot({})),
    ],
)
async def test_strict_mode_cannot_infer_strict(
    allow_model_requests: None,
    tool: Callable[..., Any],
    tool_strict: bool | None,
    expected_params: dict[str, Any],
    expected_strict: bool | None,
):
    """Test that strict mode settings are properly passed to OpenAI and respect precedence rules."""
    # Create a mock completion for testing
    c = completion_message(ChatCompletionMessage(content='world', role='assistant'))

    async def assert_strict(
        expected_strict: bool | None,
        profile: ModelProfile | None = None,
        expected_params_override: dict[str, Any] | None = None,
    ):
        mock_client = MockOpenAI.create_mock(c)
        m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client), profile=profile)
        agent = Agent(m)

        agent.tool_plain(strict=tool_strict)(tool)

        await agent.run('hello')
        kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
        assert 'tools' in kwargs, kwargs

        actual_expected_params = expected_params if expected_params_override is None else expected_params_override
        assert kwargs['tools'][0]['function']['parameters'] == actual_expected_params
        actual_strict = kwargs['tools'][0]['function'].get('strict')
        assert actual_strict == expected_strict
        if actual_strict is None:
            # If strict is included, it should be non-None
            assert 'strict' not in kwargs['tools'][0]['function']

    await assert_strict(expected_strict)

    # If the model profile says strict is not supported, we never pass strict. This explicit
    # shared-profile override also retains its conservative length-keyword handling.
    profile_expected_params = expected_params
    if tool is tool_with_url and tool_strict is True:
        profile_expected_params = snapshot(
            {
                'additionalProperties': False,
                'properties': {'x': {'type': 'string', 'description': 'minLength=1, format=uri'}},
                'required': ['x'],
                'type': 'object',
            }
        )
    elif tool is tool_with_tuples and tool_strict is None:
        profile_expected_params = snapshot(
            {
                'additionalProperties': False,
                'properties': {
                    'x': {'maxItems': 1, 'minItems': 1, 'prefixItems': [{'type': 'integer'}], 'type': 'array'},
                    'y': {
                        'default': ['abc'],
                        'maxItems': 1,
                        'minItems': 1,
                        'prefixItems': [{'type': 'string'}],
                        'type': 'array',
                    },
                },
                'required': ['x'],
                'type': 'object',
            }
        )
    await assert_strict(
        None,
        profile=merge_profile(
            OpenAIModelProfile(openai_supports_strict_tool_definition=False), openai_model_profile('test-model')
        ),
        expected_params_override=profile_expected_params,
    )


def test_strict_schema():
    class Apple(BaseModel):
        kind: Literal['apple'] = 'apple'

    class Banana(BaseModel):
        kind: Literal['banana'] = 'banana'

    class MyModel(BaseModel):
        # We have all these different crazy fields to achieve coverage
        my_recursive: MyModel | None = None
        my_patterns: dict[Annotated[str, Field(pattern='^my-pattern$')], str]
        my_tuple: tuple[int]
        my_list: list[float]
        my_discriminated_union: Annotated[Apple | Banana, Discriminator('kind')]

    assert OpenAIJsonSchemaTransformer(MyModel.model_json_schema(), strict=True).walk() == snapshot(
        {
            '$defs': {
                'Apple': {
                    'additionalProperties': False,
                    'properties': {'kind': {'const': 'apple', 'type': 'string'}},
                    'required': ['kind'],
                    'type': 'object',
                },
                'Banana': {
                    'additionalProperties': False,
                    'properties': {'kind': {'const': 'banana', 'type': 'string'}},
                    'required': ['kind'],
                    'type': 'object',
                },
                'MyModel': {
                    'additionalProperties': False,
                    'properties': {
                        'my_discriminated_union': {'anyOf': [{'$ref': '#/$defs/Apple'}, {'$ref': '#/$defs/Banana'}]},
                        'my_list': {'items': {'type': 'number'}, 'type': 'array'},
                        'my_patterns': {
                            'additionalProperties': False,
                            'description': "patternProperties={'^my-pattern$': {'type': 'string'}}",
                            'type': 'object',
                            'properties': {},
                            'required': [],
                        },
                        'my_recursive': {'anyOf': [{'$ref': '#'}, {'type': 'null'}]},
                        'my_tuple': {
                            'maxItems': 1,
                            'minItems': 1,
                            'prefixItems': [{'type': 'integer'}],
                            'type': 'array',
                        },
                    },
                    'required': ['my_recursive', 'my_patterns', 'my_tuple', 'my_list', 'my_discriminated_union'],
                    'type': 'object',
                },
            },
            'properties': {
                'my_recursive': {'anyOf': [{'$ref': '#'}, {'type': 'null'}]},
                'my_patterns': {
                    'type': 'object',
                    'description': "patternProperties={'^my-pattern$': {'type': 'string'}}",
                    'additionalProperties': False,
                    'properties': {},
                    'required': [],
                },
                'my_tuple': {'maxItems': 1, 'minItems': 1, 'prefixItems': [{'type': 'integer'}], 'type': 'array'},
                'my_list': {'items': {'type': 'number'}, 'type': 'array'},
                'my_discriminated_union': {'anyOf': [{'$ref': '#/$defs/Apple'}, {'$ref': '#/$defs/Banana'}]},
            },
            'required': ['my_recursive', 'my_patterns', 'my_tuple', 'my_list', 'my_discriminated_union'],
            'type': 'object',
            'additionalProperties': False,
        }
    )


def test_native_output_strict_mode(allow_model_requests: None):
    class CityLocation(BaseModel):
        city: str
        country: str

    c = completion_message(
        ChatCompletionMessage(content='{"city": "Mexico City", "country": "Mexico"}', role='assistant'),
    )
    mock_client = MockOpenAI.create_mock(c)
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))

    # Explicit strict=True
    agent = Agent(model, output_type=NativeOutput(CityLocation, strict=True))

    agent.run_sync('What is the capital of Mexico?')
    assert get_mock_chat_completion_kwargs(mock_client)[-1]['response_format']['json_schema']['strict'] is True

    # Explicit strict=False
    agent = Agent(model, output_type=NativeOutput(CityLocation, strict=False))

    agent.run_sync('What is the capital of Mexico?')
    assert get_mock_chat_completion_kwargs(mock_client)[-1]['response_format']['json_schema']['strict'] is False

    # Strict-compatible
    agent = Agent(model, output_type=NativeOutput(CityLocation))

    agent.run_sync('What is the capital of Mexico?')
    assert get_mock_chat_completion_kwargs(mock_client)[-1]['response_format']['json_schema']['strict'] is True

    # Strict-incompatible
    CityLocation.model_config = ConfigDict(extra='allow')

    agent = Agent(model, output_type=NativeOutput(CityLocation))

    agent.run_sync('What is the capital of Mexico?')
    assert get_mock_chat_completion_kwargs(mock_client)[-1]['response_format']['json_schema']['strict'] is False


async def test_openai_instructions(allow_model_requests: None, openai_api_key: str):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m, instructions='You are a helpful assistant.')

    result = await agent.run('What is the capital of France?')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='What is the capital of France?', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                instructions='You are a helpful assistant.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='The capital of France is Paris.')],
                usage=RequestUsage(
                    input_tokens=24,
                    output_tokens=8,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.00014'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'stop',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 4, 7, 16, 30, 56, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-BJjf61mLb9z5H45ClJzbx0UWKwjo1',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_openai_model_without_system_prompt(allow_model_requests: None, openai_api_key: str):
    m = OpenAIChatModel('o3-mini', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m, system_prompt='You are a potato.')
    result = await agent.run()
    assert result.output == snapshot(
        "That's right—I am a potato! A spud of many talents, here to help you out. How can this humble potato be of service today?"
    )


async def test_openai_instructions_with_tool_calls_keep_instructions(allow_model_requests: None, openai_api_key: str):
    m = OpenAIChatModel('gpt-4.1-mini', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m, instructions='You are a helpful assistant.')

    @agent.tool_plain
    async def get_temperature(city: str) -> float:
        return 20.0

    result = await agent.run('What is the temperature in Tokyo?')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='What is the temperature in Tokyo?', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                instructions='You are a helpful assistant.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='get_temperature', args='{"city":"Tokyo"}', tool_call_id=IsStr())],
                usage=RequestUsage(
                    input_tokens=50,
                    output_tokens=15,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.000044'),
                ),
                model_name='gpt-4.1-mini-2025-04-14',
                model_id='openai:gpt-4.1-mini',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'tool_calls',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 4, 16, 13, 37, 14, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-BMxEwRA0p0gJ52oKS7806KAlfMhqq',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_temperature', content=20.0, tool_call_id=IsStr(), timestamp=IsDatetime()
                    )
                ],
                timestamp=IsDatetime(),
                instructions='You are a helpful assistant.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='The temperature in Tokyo is currently 20.0 degrees Celsius.')],
                usage=RequestUsage(
                    input_tokens=75,
                    output_tokens=15,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.000054'),
                ),
                model_name='gpt-4.1-mini-2025-04-14',
                model_id='openai:gpt-4.1-mini',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'stop',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 4, 16, 13, 37, 15, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-BMxEx6B8JEj6oDC45MOWKp0phg8UP',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_openai_model_thinking_part(allow_model_requests: None, openai_api_key: str):
    provider = OpenAIProvider(api_key=openai_api_key)
    responses_model = OpenAIResponsesModel('o3-mini', provider=provider)
    settings = OpenAIResponsesModelSettings(openai_reasoning_effort='high', openai_reasoning_summary='detailed')
    agent = Agent(responses_model, model_settings=settings)

    result = await agent.run('How do I cross the street?')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='How do I cross the street?', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content=IsStr(),
                        id='rs_68c1fa166e9c81979ff56b16882744f1093f57e27128848a',
                        signature=IsStr(),
                        provider_name='openai',
                    ),
                    ThinkingPart(
                        content=IsStr(),
                        id='rs_68c1fa166e9c81979ff56b16882744f1093f57e27128848a',
                        provider_name='openai',
                    ),
                    TextPart(
                        content=IsStr(),
                        id='msg_68c1fa1ec9448197b5c8f78a90999360093f57e27128848a',
                        provider_name='openai',
                    ),
                ],
                usage=RequestUsage(
                    input_tokens=13,
                    output_tokens=1915,
                    output_reasoning_tokens=1600,
                    details={'reasoning_tokens': 1600},
                    cost=Decimal('0.0084403'),
                ),
                model_name='o3-mini-2025-01-31',
                model_id='openai:o3-mini',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'completed',
                    'timestamp': datetime(2025, 9, 10, 22, 21, 57, tzinfo=UTC),
                    'service_tier': 'default',
                },
                provider_response_id='resp_68c1fa0523248197888681b898567bde093f57e27128848a',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    result = await agent.run(
        'Considering the way to cross the street, analogously, how do I cross the river?',
        model=OpenAIChatModel('o3-mini', provider=provider),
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
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content=IsStr())],
                usage=RequestUsage(
                    input_tokens=577,
                    output_tokens=2320,
                    output_reasoning_tokens=1792,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 1792,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0108427'),
                ),
                model_name='o3-mini-2025-01-31',
                model_id='openai:o3-mini',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'stop',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 9, 10, 22, 22, 24, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-CENUmtwDD0HdvTUYL6lUeijDtxrZL',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_openai_instructions_with_logprobs(allow_model_requests: None):
    # Create a mock response with logprobs
    c = completion_message(
        ChatCompletionMessage(content='world', role='assistant'),
        logprobs=ChoiceLogprobs(
            content=[
                ChatCompletionTokenLogprob(
                    token='world', logprob=-0.6931, top_logprobs=[], bytes=[119, 111, 114, 108, 100]
                )
            ],
        ),
    )

    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(openai_client=mock_client),
    )
    agent = Agent(m, instructions='You are a helpful assistant.')
    result = await agent.run(
        'What is the capital of Minas Gerais?',
        model_settings=OpenAIChatModelSettings(openai_logprobs=True),
    )
    messages = result.all_messages()
    response = cast(Any, messages[1])
    assert response.provider_details is not None
    assert response.provider_details['logprobs'] == [
        {
            'token': 'world',
            'logprob': -0.6931,
            'bytes': [119, 111, 114, 108, 100],
            'top_logprobs': [],
        }
    ]


async def test_openai_logprobs_streaming(allow_model_requests: None):
    """Each streamed chunk carries only its own tokens' logprobs, so they must accumulate across chunks.

    Mock stream rather than VCR: the test pins how per-chunk logprobs are combined, independent of what a recording holds.
    """

    def logprob_chunk(token: str) -> chat.ChatCompletionChunk:
        c = text_chunk(token)
        c.choices[0].logprobs = ChunkChoiceLogprobs(
            content=[ChatCompletionTokenLogprob(token=token, logprob=-0.5, top_logprobs=[], bytes=list(token.encode()))]
        )
        return c

    stream = [
        logprob_chunk('Hello'),
        logprob_chunk(' world'),
        logprob_chunk('!'),
        chunk([ChoiceDelta()], finish_reason='stop'),
    ]
    mock_client = MockOpenAI.create_mock_stream(stream)
    agent = Agent(OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client)))

    async with agent.run_stream('', model_settings=OpenAIChatModelSettings(openai_logprobs=True)) as result:
        await result.get_output()

    assert result.response.provider_details == snapshot(
        {
            'timestamp': IsDatetime(),
            'logprobs': [
                {'token': 'Hello', 'logprob': -0.5, 'bytes': [72, 101, 108, 108, 111], 'top_logprobs': []},
                {'token': ' world', 'logprob': -0.5, 'bytes': [32, 119, 111, 114, 108, 100], 'top_logprobs': []},
                {'token': '!', 'logprob': -0.5, 'bytes': [33], 'top_logprobs': []},
            ],
            'finish_reason': 'stop',
        }
    )


async def test_openai_instructions_with_responses_logprobs(allow_model_requests: None, openai_api_key: str):
    m = OpenAIResponsesModel(
        'gpt-4o-mini',
        provider=OpenAIProvider(api_key=openai_api_key),
    )
    agent = Agent(m, instructions='You are a helpful assistant.')
    result = await agent.run(
        'What is the capital of Minas Gerais?',
        model_settings=OpenAIResponsesModelSettings(openai_logprobs=True),
    )
    messages = result.all_messages()
    response = cast(Any, messages[1])
    text_part = response.parts[0]
    assert hasattr(text_part, 'provider_details')
    assert text_part.provider_details is not None
    assert 'logprobs' in text_part.provider_details
    assert text_part.provider_details['logprobs'] == [
        {'token': 'The', 'logprob': -0.0, 'bytes': [84, 104, 101], 'top_logprobs': []},
        {'token': ' capital', 'logprob': 0.0, 'bytes': [32, 99, 97, 112, 105, 116, 97, 108], 'top_logprobs': []},
        {'token': ' of', 'logprob': 0.0, 'bytes': [32, 111, 102], 'top_logprobs': []},
        {'token': ' Minas', 'logprob': -0.0, 'bytes': [32, 77, 105, 110, 97, 115], 'top_logprobs': []},
        {'token': ' Gerais', 'logprob': -0.0, 'bytes': [32, 71, 101, 114, 97, 105, 115], 'top_logprobs': []},
        {'token': ' is', 'logprob': -5.2e-05, 'bytes': [32, 105, 115], 'top_logprobs': []},
        {'token': ' Belo', 'logprob': -4.3e-05, 'bytes': [32, 66, 101, 108, 111], 'top_logprobs': []},
        {
            'token': ' Horizonte',
            'logprob': -2.0e-06,
            'bytes': [32, 72, 111, 114, 105, 122, 111, 110, 116, 101],
            'top_logprobs': [],
        },
        {'token': '.', 'logprob': -0.0, 'bytes': [46], 'top_logprobs': []},
    ]


async def test_openai_instructions_with_responses_logprobs_streaming(allow_model_requests: None, openai_api_key: str):
    m = OpenAIResponsesModel(
        'gpt-4o-mini',
        provider=OpenAIProvider(api_key=openai_api_key),
    )
    agent = Agent(m, instructions='You are a helpful assistant.')
    async with agent.run_stream_events(
        'What is the capital of Minas Gerais?',
        model_settings=OpenAIResponsesModelSettings(openai_logprobs=True),
    ) as event_stream:
        events = [event async for event in event_stream]
    logprob_events = [
        event
        for event in events
        if isinstance(event, PartDeltaEvent)
        and isinstance(event.delta, TextPartDelta)
        and event.delta.provider_details
        and 'logprobs' in event.delta.provider_details
    ]
    assert len(logprob_events) > 0
    first_logprob = cast(Any, logprob_events[0].delta).provider_details['logprobs']
    assert isinstance(first_logprob, list)
    assert all(isinstance(lp, dict) and 'token' in lp and 'logprob' in lp for lp in cast(list[Any], first_logprob))

    part_end_events = [
        event
        for event in events
        if isinstance(event, PartEndEvent)
        and isinstance(event.part, TextPart)
        and event.part.provider_details
        and 'logprobs' in event.part.provider_details
    ]
    assert len(part_end_events) == 1
    assert cast(Any, part_end_events[0].part).provider_details['logprobs'] == first_logprob


async def test_openai_web_search_tool_model_not_supported(allow_model_requests: None, openai_api_key: str):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(
        m,
        instructions='You are a helpful assistant.',
        capabilities=[NativeTool(WebSearchTool(search_context_size='low'))],
    )

    with pytest.raises(
        UserError,
        match=r"WebSearchTool is not supported with `OpenAIChatModel` and model 'gpt-4o'.*OpenAIResponsesModel",
    ):
        await agent.run('What day is today?')


async def test_openai_chat_citation_without_content(allow_model_requests: None):
    """Unit test: no recorded answer has citations without content."""
    annotation = chat.chat_completion_message.Annotation(
        type='url_citation',
        url_citation=chat.chat_completion_message.AnnotationURLCitation(
            url='https://example.com',
            title='Example',
            start_index=0,
            end_index=0,
        ),
    )
    completion = completion_message(
        chat.ChatCompletionMessage(role='assistant', content=None, annotations=[annotation])
    )
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(completion)))

    response = await model.request([], {}, ModelRequestParameters())

    # No content makes no part, so its citations are dropped with it, as in a stream.
    assert response.parts == []


async def test_openai_chat_invalid_citation_range_is_unanchored(allow_model_requests: None):
    """Unit test: no recorded answer has a citation range outside its text."""
    annotation = chat.chat_completion_message.Annotation(
        type='url_citation',
        url_citation=chat.chat_completion_message.AnnotationURLCitation(
            url='https://example.com', title='Example', start_index=20, end_index=30
        ),
    )
    completion = completion_message(
        chat.ChatCompletionMessage(role='assistant', content='Answer', annotations=[annotation])
    )
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(completion)))

    result = await Agent(model).run('Question')

    [part] = result.all_messages()[1].parts
    assert isinstance(part, TextPart)
    assert part.citations == [Citation(sources=[WebCitationSource(url='https://example.com', title='Example')])]


async def test_openai_chat_stream_citation_after_text_transformation_is_ignored(allow_model_requests: None):
    """Unit test: no recorded stream has leading whitespace that is stripped."""
    # The offsets point at `[1]` before its leading whitespace is stripped, so they don't fit the kept text.
    annotation = chat.chat_completion_message.Annotation(
        type='url_citation',
        url_citation=chat.chat_completion_message.AnnotationURLCitation(
            url='https://example.com', title='Example', start_index=2, end_index=5
        ),
    )
    stream = [
        text_chunk('  '),
        text_chunk('[1] extra'),
        chunk(
            [
                ChoiceDelta.model_construct(
                    role='assistant',
                    annotations=[annotation.model_dump()],
                )
            ],
            finish_reason='stop',
        ),
    ]
    model = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(openai_client=MockOpenAI.create_mock_stream(stream)),
        profile=OpenAIModelProfile(ignore_streamed_leading_whitespace=True),
    )

    async with Agent(model).run_stream('Question') as result:
        await result.get_output()

    assert result.all_messages()[1].parts == [TextPart('[1] extra')]


async def test_openai_chat_stream_annotations_before_referenced_text(allow_model_requests: None):
    """Unit test: no recorded stream sends annotations before the text they cite."""
    annotation = chat.chat_completion_message.Annotation(
        type='url_citation',
        url_citation=chat.chat_completion_message.AnnotationURLCitation(
            url='https://example.com', title='Example', start_index=7, end_index=10
        ),
    )
    stream = [
        text_chunk('Answer '),
        chunk([ChoiceDelta.model_construct(role='assistant', annotations=[annotation.model_dump()])]),
        text_chunk('[1]'),
        chunk([ChoiceDelta.model_construct(role='assistant')], finish_reason='stop'),
    ]
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=MockOpenAI.create_mock_stream(stream)))

    async with Agent(model).run_stream('Question') as result:
        await result.get_output()

    [part] = result.all_messages()[1].parts
    assert isinstance(part, TextPart)
    assert part.citations == [
        Citation(
            sources=[WebCitationSource(url='https://example.com', title='Example')],
            anchor=MarkerCitationAnchor(start=7, end=10),
        )
    ]


async def test_openai_chat_stream_annotations_on_thinking_only_response(allow_model_requests: None):
    """Annotations that can't be attached to text don't add an empty text part.

    Unit test: no recorded stream annotates a thinking-only response.
    """
    annotation = chat.chat_completion_message.Annotation(
        type='url_citation',
        url_citation=chat.chat_completion_message.AnnotationURLCitation(
            url='https://example.com', title='Example', start_index=0, end_index=3
        ),
    )
    stream = [
        text_chunk('<think>'),
        text_chunk('reasoning'),
        text_chunk('</think>'),
        chunk(
            [ChoiceDelta.model_construct(role='assistant', annotations=[annotation.model_dump()])], finish_reason='stop'
        ),
    ]
    model = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(openai_client=MockOpenAI.create_mock_stream(stream)),
        profile=OpenAIModelProfile(thinking_tags=('<think>', '</think>')),
    )

    async with model.request_stream(
        [ModelRequest.user_text_prompt('Question')], None, ModelRequestParameters()
    ) as response:
        async for _ in response:
            pass

    assert response.get().parts == snapshot([ThinkingPart(content='reasoning', id='content', provider_name='openai')])


async def test_openai_chat_stream_skips_unsupported_annotation(allow_model_requests: None):
    """Unit test: no recorded stream has an annotation type other than `url_citation`."""
    citation = chat.chat_completion_message.Annotation(
        type='url_citation',
        url_citation=chat.chat_completion_message.AnnotationURLCitation(
            url='https://example.com', title='Example', start_index=7, end_index=10
        ),
    )
    stream = [
        text_chunk('Answer [1]'),
        chunk(
            [
                ChoiceDelta.model_construct(
                    role='assistant',
                    annotations=[citation.model_dump(), {'type': 'file'}],
                )
            ],
            finish_reason='stop',
        ),
    ]
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=MockOpenAI.create_mock_stream(stream)))

    async with Agent(model).run_stream(
        'Question', model_settings=OpenAIChatModelSettings(openai_include_raw_annotations=True)
    ) as result:
        await result.get_output()

    assert result.all_messages()[1].parts == [
        TextPart(
            'Answer [1]',
            provider_name='openai',
            provider_details={
                'annotations': [citation.model_dump(), {'type': 'file'}],
                'citations': [citation.model_dump()],
            },
            citations=[
                Citation(
                    sources=[WebCitationSource(url='https://example.com', title='Example')],
                    anchor=MarkerCitationAnchor(start=7, end=10),
                )
            ],
        )
    ]


async def test_openai_chat_stream_annotations_on_text_split_by_reasoning(allow_model_requests: None):
    """Annotation offsets address the whole message text, so they aren't mapped onto text that reasoning split.

    Unit test: no recorded stream interleaves reasoning with annotated text.
    """
    annotation = chat.chat_completion_message.Annotation(
        type='url_citation',
        url_citation=chat.chat_completion_message.AnnotationURLCitation(
            url='https://example.com', title='Example', start_index=7, end_index=10
        ),
    )
    stream = [
        text_chunk('Answer '),
        # `reasoning_content` is not on the SDK's `ChoiceDelta`; DeepSeek, vLLM and others send it as an extra field.
        chunk([ChoiceDelta.model_construct(role='assistant', reasoning_content='Check.')]),
        text_chunk('[1]'),
        chunk(
            [ChoiceDelta.model_construct(role='assistant', annotations=[annotation.model_dump()])], finish_reason='stop'
        ),
    ]
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=MockOpenAI.create_mock_stream(stream)))

    async with Agent(model).run_stream(
        'Question', model_settings=OpenAIChatModelSettings(openai_include_raw_annotations=True)
    ) as result:
        await result.get_output()

    assert result.all_messages()[1].parts == [
        TextPart('Answer '),
        ThinkingPart('Check.', id='reasoning_content', provider_name='openai'),
        TextPart('[1]', provider_name='openai', provider_details={'annotations': [annotation.model_dump()]}),
    ]


async def test_openai_chat_stream_accumulates_raw_annotation_batches(allow_model_requests: None):
    """Unit test: no recorded stream sends annotations in more than one chunk."""
    annotations = [
        chat.chat_completion_message.Annotation(
            type='url_citation',
            url_citation=chat.chat_completion_message.AnnotationURLCitation(
                url=f'https://example.com/{index}',
                title=f'Example {index}',
                start_index=start,
                end_index=end,
            ),
        )
        for index, (start, end) in enumerate(((7, 10), (11, 14)), start=1)
    ]
    stream = [
        text_chunk('Answer [1] [2]'),
        *[
            chunk([ChoiceDelta.model_construct(role='assistant', annotations=[annotation.model_dump()])])
            for annotation in annotations
        ],
        chunk([ChoiceDelta.model_construct(role='assistant')], finish_reason='stop'),
    ]
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=MockOpenAI.create_mock_stream(stream)))

    async with Agent(model).run_stream(
        'Question', model_settings=OpenAIChatModelSettings(openai_include_raw_annotations=True)
    ) as result:
        await result.get_output()

    [part] = result.all_messages()[1].parts
    assert isinstance(part, TextPart)
    raw_annotations = [annotation.model_dump() for annotation in annotations]
    assert part.provider_details == {'annotations': raw_annotations, 'citations': raw_annotations}
    assert part.citations == [
        Citation(
            sources=[WebCitationSource(url=f'https://example.com/{index}', title=f'Example {index}')],
            anchor=MarkerCitationAnchor(start=start, end=end),
        )
        for index, (start, end) in enumerate(((7, 10), (11, 14)), start=1)
    ]


async def test_openai_chat_stream_citation_without_text(allow_model_requests: None):
    """Unit test: no recorded stream has citations without text."""
    annotation = chat.chat_completion_message.Annotation(
        type='url_citation',
        url_citation=chat.chat_completion_message.AnnotationURLCitation(
            url='https://example.com', title='Example', start_index=0, end_index=0
        ),
    )
    stream = [
        chunk(
            [ChoiceDelta.model_construct(role='assistant', annotations=[annotation.model_dump()])],
            finish_reason='stop',
        )
    ]
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=MockOpenAI.create_mock_stream(stream)))

    async with model.request_stream([], {}, ModelRequestParameters()) as streamed:
        _ = [event async for event in streamed]
        response = streamed.get()

    # No text makes no part, so its citations are dropped with it, as without streaming.
    assert response.parts == []


async def test_openai_chat_raw_annotations_non_streaming(allow_model_requests: None):
    """Unit test: no recorded answer turns on `openai_include_raw_annotations` with citations."""
    annotation = chat.chat_completion_message.Annotation(
        type='url_citation',
        url_citation=chat.chat_completion_message.AnnotationURLCitation(
            url='https://example.com', title='Example', start_index=7, end_index=10
        ),
    )
    completion = completion_message(
        chat.ChatCompletionMessage(role='assistant', content='Answer [1]', annotations=[annotation])
    )
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(completion)))

    result = await Agent(model).run(
        'Question', model_settings=OpenAIChatModelSettings(openai_include_raw_annotations=True)
    )

    [part] = result.all_messages()[1].parts
    assert isinstance(part, TextPart)
    assert part.provider_details == {'annotations': [annotation.model_dump()], 'citations': [annotation.model_dump()]}


async def test_openai_chat_citation_with_thinking_is_ignored(allow_model_requests: None):
    """Annotation offsets address the text with its thinking tags, so they aren't mapped onto the split text.

    Unit test: no recorded answer has both thinking tags and annotations.
    """
    annotation = chat.chat_completion_message.Annotation(
        type='url_citation',
        url_citation=chat.chat_completion_message.AnnotationURLCitation(
            url='https://example.com', title='Example', start_index=31, end_index=34
        ),
    )
    completion = completion_message(
        ChatCompletionMessage(role='assistant', content='<think>reasoning</think>Answer [1]', annotations=[annotation])
    )
    model = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(completion)),
        profile=OpenAIModelProfile(thinking_tags=('<think>', '</think>')),
    )

    result = await Agent(model).run('Question')

    assert result.all_messages()[1].parts == [
        ThinkingPart('reasoning', id='content', provider_name='openai'),
        TextPart('Answer [1]'),
    ]


async def test_openai_web_search_tool(allow_model_requests: None, openai_api_key: str):
    m = OpenAIChatModel('gpt-4o-search-preview', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(
        m,
        instructions='You are a helpful assistant.',
        capabilities=[NativeTool(WebSearchTool(search_context_size='low'))],
    )

    result = await agent.run('What day is today?')
    assert result.output == snapshot('May 14, 2025, 8:51:29 AM ')


async def test_openai_web_search_tool_with_user_location(allow_model_requests: None, openai_api_key: str):
    m = OpenAIChatModel('gpt-4o-search-preview', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(
        m,
        instructions='You are a helpful assistant.',
        capabilities=[NativeTool(WebSearchTool(user_location={'city': 'Utrecht', 'country': 'NL'}))],
    )

    result = await agent.run('What is the current temperature?')
    assert result.output == snapshot("""\
Het is momenteel zonnig in Utrecht met een temperatuur van 22°C.

## Weer voor Utrecht, Nederland:
Huidige omstandigheden: Zonnig, 72°F (22°C)

Dagvoorspelling:
* woensdag, mei 14: minimum: 48°F (9°C), maximum: 71°F (22°C), beschrijving: Afnemende bewolking
* donderdag, mei 15: minimum: 43°F (6°C), maximum: 67°F (20°C), beschrijving: Na een bewolkt begin keert de zon terug
* vrijdag, mei 16: minimum: 45°F (7°C), maximum: 64°F (18°C), beschrijving: Overwegend zonnig
* zaterdag, mei 17: minimum: 47°F (9°C), maximum: 68°F (20°C), beschrijving: Overwegend zonnig
* zondag, mei 18: minimum: 47°F (8°C), maximum: 68°F (20°C), beschrijving: Deels zonnig
* maandag, mei 19: minimum: 49°F (9°C), maximum: 70°F (21°C), beschrijving: Deels zonnig
* dinsdag, mei 20: minimum: 49°F (10°C), maximum: 72°F (22°C), beschrijving: Zonnig tot gedeeltelijk bewolkt
 \
""")


async def test_reasoning_model_with_temperature(allow_model_requests: None, openai_api_key: str):
    m = OpenAIChatModel('o3-mini', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m, model_settings=OpenAIChatModelSettings(temperature=0.5))
    with pytest.warns(UserWarning, match='Sampling parameters.*temperature.*not supported when reasoning is enabled'):
        result = await agent.run('What is the capital of Mexico?')
    assert result.output == snapshot(
        'The capital of Mexico is Mexico City. It is not only the seat of the federal government but also a major cultural, political, and economic center in the country.'
    )


def test_openai_model_profile():
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key='foobar'))
    assert isinstance(m.profile, dict)


def test_openai_model_profile_custom():
    m = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(api_key='foobar'),
        profile=ModelProfile(json_schema_transformer=InlineDefsJsonSchemaTransformer),
    )
    assert isinstance(m.profile, dict)
    assert m.profile.get('json_schema_transformer', None) is InlineDefsJsonSchemaTransformer

    m = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(api_key='foobar'),
        profile=OpenAIModelProfile(openai_supports_strict_tool_definition=False),
    )
    assert isinstance(m.profile, dict)
    assert m.profile.get('openai_supports_strict_tool_definition', True) is False


def test_openai_model_profile_callable():
    """The user `profile=` kwarg accepts a `Callable[[ModelProfile], ModelProfile]` that receives the resolved default and returns the final profile."""

    def override(default: ModelProfile) -> ModelProfile:
        return merge_profile(default, ModelProfile(json_schema_transformer=InlineDefsJsonSchemaTransformer))

    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key='foobar'), profile=override)
    assert isinstance(m.profile, dict)
    assert m.profile.get('json_schema_transformer', None) is InlineDefsJsonSchemaTransformer

    # The callable can also fully replace the default.
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key='foobar'), profile=lambda _default: ModelProfile())
    assert isinstance(m.profile, dict)
    assert m.profile.get('json_schema_transformer', None) is None


def test_openai_model_profile_from_provider():
    class CustomProvider(OpenAIProvider):
        @staticmethod
        def model_profile(model_name: str) -> ModelProfile:
            return ModelProfile(
                json_schema_transformer=InlineDefsJsonSchemaTransformer if model_name == 'gpt-4o' else None
            )

    m = OpenAIChatModel('gpt-4o', provider=CustomProvider(api_key='foobar'))
    assert isinstance(m.profile, dict)
    assert m.profile.get('json_schema_transformer', None) is InlineDefsJsonSchemaTransformer

    m = OpenAIChatModel('gpt-4o-mini', provider=CustomProvider(api_key='foobar'))
    assert isinstance(m.profile, dict)
    assert m.profile.get('json_schema_transformer', None) is None


def test_model_profile_strict_not_supported():
    model_settings = ModelSettings()
    my_tool = ToolDefinition(
        name='my_tool',
        description='This is my tool',
        parameters_json_schema={'type': 'object', 'title': 'Result', 'properties': {'spam': {'type': 'number'}}},
        strict=True,
    )

    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key='foobar'))
    tool_param = m._map_tool_definition(my_tool, model_settings)  # type: ignore[reportPrivateUsage]

    assert tool_param == snapshot(
        {
            'type': 'function',
            'function': {
                'name': 'my_tool',
                'description': 'This is my tool',
                'parameters': {'type': 'object', 'title': 'Result', 'properties': {'spam': {'type': 'number'}}},
                'strict': True,
            },
        }
    )

    # Some models don't support strict tool definitions
    m = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(api_key='foobar'),
        profile=OpenAIModelProfile(openai_supports_strict_tool_definition=False),
    )
    tool_param = m._map_tool_definition(my_tool, model_settings)  # type: ignore[reportPrivateUsage]

    assert tool_param == snapshot(
        {
            'type': 'function',
            'function': {
                'name': 'my_tool',
                'description': 'This is my tool',
                'parameters': {'type': 'object', 'title': 'Result', 'properties': {'spam': {'type': 'number'}}},
            },
        }
    )


async def test_compatible_api_with_tool_calls_without_id(allow_model_requests: None, gemini_api_key: str):
    provider = OpenAIProvider(
        openai_client=AsyncOpenAI(
            base_url='https://generativelanguage.googleapis.com/v1beta/openai/',
            api_key=gemini_api_key,
        )
    )

    model = OpenAIChatModel('gemini-2.5-pro-preview-05-06', provider=provider)

    agent = Agent(model)

    @agent.tool_plain
    def get_current_time() -> str:
        """Get the current time."""
        return 'Noon'

    response = await agent.run('What is the current time?')
    assert response.output == snapshot('The current time is Noon.')


@asynccontextmanager
async def _model_returning_tool_call(tool_call: object) -> AsyncGenerator[OpenAIChatModel]:
    """An `OpenAIChatModel` whose API answers with a completion holding `tool_call`.

    No provider leaves out a tool call's `type` on demand, so a mock transport stands in for a cassette. It sends the
    body through the SDK's unvalidated parse, as a real response is.
    """
    message = {'role': 'assistant', 'content': None, 'tool_calls': [tool_call]}
    body = {
        'id': 'c1',
        'object': 'chat.completion',
        'created': 1,
        'model': 'local-model',
        'choices': [{'index': 0, 'finish_reason': 'tool_calls', 'message': message}],
    }
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json=body))) as client:
        yield OpenAIChatModel(
            'local-model', provider=OpenAIProvider(base_url='http://localhost/v1', api_key='test', http_client=client)
        )


async def test_compatible_api_with_tool_calls_without_type(allow_model_requests: None):
    """A tool call that carries a `function` but leaves out its required `type` is read as a function call.

    From https://github.com/pydantic/pydantic-ai/issues/15028. See `_model_returning_tool_call` for why it's not
    recorded.
    """
    tool_call = {'id': 't1', 'function': {'name': 'final_result', 'arguments': '{"response": 42}'}}
    async with _model_returning_tool_call(tool_call) as model:
        result = await Agent(model, output_type=int).run('Hello')
    assert result.output == 42


async def test_compatible_api_custom_tool_call_without_type_is_not_read_as_a_function_call(allow_model_requests: None):
    """A tool call without `type` and without a `function` isn't given `type: 'function'`, so it still fails validation.

    The SDK's dump keeps a `function: None` key on such a call, so it's the value, not the key, that decides. The error
    still reports the missing `type`, which a call given `type: 'function'` wouldn't. See `_model_returning_tool_call`
    for why it's not recorded.
    """
    tool_call = {'id': 't1', 'custom': {'name': 'grammar_tool', 'input': 'x'}}
    async with _model_returning_tool_call(tool_call) as model:
        with pytest.raises(ModelInvalidResponseError, match=r'ChatCompletionMessageFunctionToolCall\.type'):
            await Agent(model, output_type=int).run('Hello')


async def test_compatible_api_tool_call_that_is_not_an_object_still_fails_validation(allow_model_requests: None):
    """A tool call that isn't a JSON object is left as it is, for validation to reject. See `_model_returning_tool_call`."""
    async with _model_returning_tool_call('not a tool call') as model:
        with pytest.raises(ModelInvalidResponseError, match=r'tool_calls\.0'):
            await Agent(model, output_type=int).run('Hello')


@pytest.mark.parametrize('stream', [False, True])
async def test_compatible_api_gemini_3_tool_call_thought_signature(
    allow_model_requests: None, gemini_api_key: str, request_capture: RequestCapture, stream: bool
):
    """Gemini 3 rejects the request after a tool call unless each call's `extra_content` thought signature comes back.

    Of parallel calls, only the first carries one, so the second goes back without.
    """
    provider = OpenAIProvider(
        base_url='https://generativelanguage.googleapis.com/v1beta/openai/',
        api_key=gemini_api_key,
        http_client=request_capture.client,
    )
    agent = Agent(OpenAIChatModel('gemini-3.1-flash-lite', provider=provider))

    @agent.tool_plain
    def get_weather(city: str) -> str:
        """Get today's weather for a city."""
        return 'sunny, 28°C'

    prompt = (
        "What's the weather in Taipei and Kaohsiung? Call get_weather once for each city in parallel, then summarize."
    )
    if stream:
        async with agent.run_stream(prompt) as streamed_result:
            output = await streamed_result.get_output()
        messages = streamed_result.all_messages()
    else:
        result = await agent.run(prompt)
        output, messages = result.output, result.all_messages()

    expected_output = {
        False: snapshot(
            'The weather is currently sunny in both Taipei and Kaohsiung, with a temperature of 28°C in both cities.'
        ),
        True: snapshot('The weather is currently sunny and 28°C in both Taipei and Kaohsiung.'),
    }
    assert output == expected_output[stream]
    taipei_call_id, kaohsiung_call_id, signature = IsSameStr(), IsSameStr(), IsSameStr()
    assert messages[1].parts == snapshot(
        [
            ToolCallPart(
                tool_name='get_weather',
                args='{"city":"Taipei"}',
                tool_call_id=taipei_call_id,
                provider_name='openai',
                provider_details={'extra_content': {'google': {'thought_signature': signature}}},
            ),
            ToolCallPart(tool_name='get_weather', args='{"city":"Kaohsiung"}', tool_call_id=kaohsiung_call_id),
        ]
    )
    assert [
        message['tool_calls']
        for message in json_objects(request_capture.body('/chat/completions', index=1)['messages'])
        if message['role'] == 'assistant'
    ] == snapshot(
        [
            [
                {
                    'id': taipei_call_id,
                    'type': 'function',
                    'function': {'name': 'get_weather', 'arguments': '{"city":"Taipei"}'},
                    'extra_content': {'google': {'thought_signature': signature}},
                },
                {
                    'id': kaohsiung_call_id,
                    'type': 'function',
                    'function': {'name': 'get_weather', 'arguments': '{"city":"Kaohsiung"}'},
                },
            ]
        ]
    )


async def test_tool_call_extra_content_not_sent_to_other_provider(allow_model_requests: None):
    """`extra_content` that another provider returned isn't sent with its tool call, like every replayed signature.

    A unit test rather than a VCR one: no single recording produces another provider's tool call, so the history is
    hand-built, and the claim is only about the outgoing body.
    """
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='Sunny.', role='assistant')))
    model = OpenAIChatModel('gpt-5-mini', provider=OpenAIProvider(openai_client=mock_client))
    messages: list[ModelMessage] = [
        ModelRequest.user_text_prompt('Weather in Taipei?'),
        ModelResponse(
            parts=[
                ToolCallPart(
                    'get_weather',
                    '{"city": "Taipei"}',
                    tool_call_id='call_1',
                    provider_name='litellm',
                    provider_details={'extra_content': {'google': {'thought_signature': 'c2lnbmF0dXJl'}}},
                )
            ],
            provider_name='litellm',
        ),
        ModelRequest(parts=[ToolReturnPart('get_weather', 'sunny', tool_call_id='call_1')]),
    ]

    await direct_model_request(model, messages)

    assert get_mock_chat_completion_kwargs(mock_client)[0]['messages'][1]['tool_calls'] == snapshot(
        [{'id': 'call_1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{"city":"Taipei"}'}}]
    )


def test_openai_response_timestamp_milliseconds(allow_model_requests: None):
    c = completion_message(
        ChatCompletionMessage(content='world', role='assistant'),
    )
    # Some models on OpenRouter return timestamps in milliseconds rather than seconds
    # https://github.com/pydantic/pydantic-ai/issues/1877
    c.created = 1748747268000

    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    result = agent.run_sync('Hello')
    response = cast(ModelResponse, result.all_messages()[-1])
    assert response.timestamp == IsNow(tz=UTC)
    assert response.provider_name == 'openai'
    assert response.provider_details == snapshot(
        {'finish_reason': 'stop', 'timestamp': datetime(2025, 6, 1, 3, 7, 48, tzinfo=UTC)}
    )


async def test_openai_tool_output(allow_model_requests: None, openai_api_key: str):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))

    class CityLocation(BaseModel):
        city: str
        country: str

    agent = Agent(m, output_type=ToolOutput(CityLocation))

    @agent.tool_plain
    async def get_user_country() -> str:
        return 'Mexico'

    result = await agent.run('What is the largest city in the user country?')
    assert result.output == snapshot(CityLocation(city='Mexico City', country='Mexico'))

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What is the largest city in the user country?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='get_user_country', args='{}', tool_call_id=IsStr())],
                usage=RequestUsage(
                    input_tokens=68,
                    output_tokens=12,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.00029'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'tool_calls',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 5, 1, 23, 36, 24, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-BSXk0dWkG4hfPt0lph4oFO35iT73I',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_user_country',
                        content='Mexico',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"city": "Mexico City", "country": "Mexico"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(
                    input_tokens=89,
                    output_tokens=36,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0005825'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'tool_calls',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 5, 1, 23, 36, 25, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-BSXk1xGHYzbhXgUkSutK08bdoNv5s',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_openai_text_output_function(allow_model_requests: None, openai_api_key: str):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))

    def upcase(text: str) -> str:
        return text.upper()

    agent = Agent(m, output_type=TextOutput(upcase))

    @agent.tool_plain
    async def get_user_country() -> str:
        return 'Mexico'

    result = await agent.run('What is the largest city in the user country?')
    assert result.output == snapshot('THE LARGEST CITY IN MEXICO IS MEXICO CITY.')

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What is the largest city in the user country?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name='get_user_country', args='{}', tool_call_id='call_J1YabdC7G7kzEZNbbZopwenH')
                ],
                usage=RequestUsage(
                    input_tokens=42,
                    output_tokens=11,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.000215'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'tool_calls',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 6, 9, 21, 20, 53, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-BgeDFS85bfHosRFEEAvq8reaCPCZ8',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_user_country',
                        content='Mexico',
                        tool_call_id='call_J1YabdC7G7kzEZNbbZopwenH',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='The largest city in Mexico is Mexico City.')],
                usage=RequestUsage(
                    input_tokens=63,
                    output_tokens=10,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0002575'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'stop',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 6, 9, 21, 20, 54, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-BgeDGX9eDyVrEI56aP2vtIHahBzFH',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.parametrize('stream', [False, True])
async def test_openai_native_output_cut_off_by_max_tokens(
    allow_model_requests: None, openai_api_key: str, stream: bool
):
    """JSON the token limit cut off raises right away instead of re-prompting the model with the same limit."""
    m = OpenAIChatModel('gpt-4.1-mini', provider=OpenAIProvider(api_key=openai_api_key))

    class City(BaseModel):
        name: str
        country: str

    class Cities(BaseModel):
        cities: list[City]

    agent = Agent(m, output_type=NativeOutput(Cities), model_settings=ModelSettings(max_tokens=20))
    prompt = 'List the 20 largest cities in the world.'

    with pytest.raises(
        OutputTokenLimitExceeded,
        match=r'Model token limit \(20\) exceeded while generating structured output, resulting in incomplete JSON\.',
    ) as exc_info:
        if stream:
            async with agent.run_stream(prompt) as result:
                await result.get_output()
        else:
            await agent.run(prompt)
    assert isinstance(exc_info.value.__cause__, ValidationError)


async def test_openai_native_output(allow_model_requests: None, openai_api_key: str):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))

    class CityLocation(BaseModel):
        """A city and its country."""

        city: str
        country: str

    agent = Agent(m, output_type=NativeOutput(CityLocation))

    @agent.tool_plain
    async def get_user_country() -> str:
        return 'Mexico'

    result = await agent.run('What is the largest city in the user country?')
    assert result.output == snapshot(CityLocation(city='Mexico City', country='Mexico'))

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What is the largest city in the user country?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name='get_user_country', args='{}', tool_call_id='call_PkRGedQNRFUzJp2R7dO7avWR')
                ],
                usage=RequestUsage(
                    input_tokens=71,
                    output_tokens=12,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0002975'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'tool_calls',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 5, 1, 23, 36, 22, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-BSXjyBwGuZrtuuSzNCeaWMpGv2MZ3',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_user_country',
                        content='Mexico',
                        tool_call_id='call_PkRGedQNRFUzJp2R7dO7avWR',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"city":"Mexico City","country":"Mexico"}')],
                usage=RequestUsage(
                    input_tokens=92,
                    output_tokens=15,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.00038'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'stop',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 5, 1, 23, 36, 23, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-BSXjzYGu67dhTy5r8KmjJvQ4HhDVO',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_openai_responses_native_output_decimal_strict(allow_model_requests: None, openai_api_key: str):
    m = OpenAIResponsesModel('gpt-5.4-mini', provider=OpenAIProvider(api_key=openai_api_key))

    class Payment(BaseModel):
        amount: Decimal

    agent = Agent(m, output_type=NativeOutput(Payment, strict=True))

    result = await agent.run('Return exactly this payment amount: 12.34')
    assert result.output == snapshot(Payment(amount=Decimal('12.34')))


async def test_openai_native_output_multiple(allow_model_requests: None, openai_api_key: str):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))

    class CityLocation(BaseModel):
        city: str
        country: str

    class CountryLanguage(BaseModel):
        country: str
        language: str

    agent = Agent(m, output_type=NativeOutput([CityLocation, CountryLanguage]))

    @agent.tool_plain
    async def get_user_country() -> str:
        return 'Mexico'

    result = await agent.run('What is the largest city in the user country?')
    assert result.output == snapshot(CityLocation(city='Mexico City', country='Mexico'))

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What is the largest city in the user country?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name='get_user_country', args='{}', tool_call_id='call_SIttSeiOistt33Htj4oiHOOX')
                ],
                usage=RequestUsage(
                    input_tokens=160,
                    output_tokens=11,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.00051'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'tool_calls',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 6, 9, 23, 21, 26, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-Bgg5utuCSXMQ38j0n2qgfdQKcR9VD',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_user_country',
                        content='Mexico',
                        tool_call_id='call_SIttSeiOistt33Htj4oiHOOX',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(
                        content='{"result":{"kind":"CityLocation","data":{"city":"Mexico City","country":"Mexico"}}}'
                    )
                ],
                usage=RequestUsage(
                    input_tokens=181,
                    output_tokens=25,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0007025'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'stop',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 6, 9, 23, 21, 27, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-Bgg5vrxUtCDlvgMreoxYxPaKxANmd',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_openai_prompted_output(allow_model_requests: None, openai_api_key: str):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))

    class CityLocation(BaseModel):
        city: str
        country: str

    agent = Agent(m, output_type=PromptedOutput(CityLocation))

    @agent.tool_plain
    async def get_user_country() -> str:
        return 'Mexico'

    result = await agent.run('What is the largest city in the user country?')
    assert result.output == snapshot(CityLocation(city='Mexico City', country='Mexico'))

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What is the largest city in the user country?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name='get_user_country', args='{}', tool_call_id='call_s7oT9jaLAsEqTgvxZTmFh0wB')
                ],
                usage=RequestUsage(
                    input_tokens=109,
                    output_tokens=11,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0003825'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'tool_calls',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 6, 10, 0, 21, 35, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-Bgh27PeOaFW6qmF04qC5uI2H9mviw',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_user_country',
                        content='Mexico',
                        tool_call_id='call_s7oT9jaLAsEqTgvxZTmFh0wB',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"city":"Mexico City","country":"Mexico"}')],
                usage=RequestUsage(
                    input_tokens=130,
                    output_tokens=11,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.000435'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'stop',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 6, 10, 0, 21, 36, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-Bgh28advCSFhGHPnzUevVS6g6Uwg0',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_openai_prompted_output_multiple(allow_model_requests: None, openai_api_key: str):
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key=openai_api_key))

    class CityLocation(BaseModel):
        city: str
        country: str

    class CountryLanguage(BaseModel):
        country: str
        language: str

    agent = Agent(m, output_type=PromptedOutput([CityLocation, CountryLanguage]))

    @agent.tool_plain
    async def get_user_country() -> str:
        return 'Mexico'

    result = await agent.run('What is the largest city in the user country?')
    assert result.output == snapshot(CityLocation(city='Mexico City', country='Mexico'))

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What is the largest city in the user country?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name='get_user_country', args='{}', tool_call_id='call_wJD14IyJ4KKVtjCrGyNCHO09')
                ],
                usage=RequestUsage(
                    input_tokens=273,
                    output_tokens=11,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0007925'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'tool_calls',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 6, 10, 0, 21, 38, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-Bgh2AW2NXGgMc7iS639MJXNRgtatR',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_user_country',
                        content='Mexico',
                        tool_call_id='call_wJD14IyJ4KKVtjCrGyNCHO09',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(
                        content='{"result":{"kind":"CityLocation","data":{"city":"Mexico City","country":"Mexico"}}}'
                    )
                ],
                usage=RequestUsage(
                    input_tokens=294,
                    output_tokens=21,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.000945'),
                ),
                model_name='gpt-4o-2024-08-06',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'stop',
                    'service_tier': 'default',
                    'timestamp': datetime(2025, 6, 10, 0, 21, 39, tzinfo=UTC),
                },
                provider_response_id='chatcmpl-Bgh2BthuopRnSqCuUgMbBnOqgkDHC',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_valid_response(env: TestEnv, allow_model_requests: None):
    """VCR recording is of a valid response."""
    env.set('OPENAI_API_KEY', 'foobar')
    agent = Agent('openai-chat:gpt-4o')

    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot('The capital of France is Paris.')


async def test_invalid_response(allow_model_requests: None):
    """VCR recording is of an invalid JSON response."""
    m = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(
            api_key='foobar', base_url='https://demo-endpoints.pydantic.workers.dev/bin/content-type/application/json'
        ),
    )
    agent = Agent(m)

    with pytest.raises(ModelInvalidResponseError) as exc_info:
        await agent.run('What is the capital of France?')
    assert exc_info.value.message.startswith(
        'Invalid response from openai chat completions endpoint: 4 validation errors for ChatCompletion'
    )
    assert isinstance(exc_info.value, UnexpectedModelBehavior)
    assert exc_info.value.body == snapshot(
        {
            'id': None,
            'choices': None,
            'created': 0,
            'model': None,
            'object': None,
            'metadata': None,
            'moderation': None,
            'service_tier': None,
            'system_fingerprint': None,
            'usage': None,
            'contentType': 'application/json',
            'method': 'POST',
            'pathname': '/bin/content-type/application/json/chat/completions',
        }
    )


async def test_text_response(allow_model_requests: None):
    """VCR recording is of a text response."""
    m = OpenAIChatModel(
        'gpt-4o', provider=OpenAIProvider(api_key='foobar', base_url='https://demo-endpoints.pydantic.workers.dev/bin/')
    )
    agent = Agent(m)

    with pytest.raises(ModelInvalidResponseError) as exc_info:
        await agent.run('What is the capital of France?')
    assert exc_info.value.message == snapshot(
        'Invalid response from openai chat completions endpoint, expected JSON data'
    )
    assert isinstance(exc_info.value, UnexpectedModelBehavior)
    assert isinstance(exc_info.value.body, str)


async def test_empty_choices_raise_model_empty_response_error(allow_model_requests: None):
    """A completion without choices is a model error rather than an `IndexError`.

    Mocked because no provider returns a completion without choices on demand.

    https://github.com/pydantic/pydantic-ai/issues/7909
    """
    response = completion_message(ChatCompletionMessage(content='unused', role='assistant'))
    response.choices = []
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(response)))

    with pytest.raises(
        ModelEmptyResponseError, match='Empty response from openai chat completions endpoint'
    ) as exc_info:
        await Agent(m).run('hello')
    assert exc_info.value.body == snapshot(
        {
            'id': '123',
            'choices': [],
            'created': 1704067200,
            'model': 'gpt-4o-123',
            'object': 'chat.completion',
            'metadata': None,
            'moderation': None,
            'service_tier': None,
            'system_fingerprint': None,
            'usage': None,
        }
    )


async def test_empty_stream_raises_model_empty_response_error(allow_model_requests: None):
    """Mocked because no provider sends an empty stream on demand."""
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=MockOpenAI.create_mock_stream([[]])))

    with pytest.raises(ModelEmptyResponseError, match='Streamed response ended without content or tool calls'):
        async with Agent(m).run_stream('hello'):
            pass


async def test_empty_response_skipped_in_history(allow_model_requests: None):
    """Empty `ModelResponse(parts=[])` from a previous turn must not be sent back as an assistant
    message with `content=None`, which the Chat Completions API rejects with a 400 error.

    The agent graph (see `_agent_graph.py`) retries empty responses by emitting a `RetryFeedbackPart`
    that tells the model which kinds of output are valid, while relying on the model adapter to omit
    the empty response from the API payload.
    """
    responses = [
        completion_message(ChatCompletionMessage(content=None, role='assistant')),
        completion_message(ChatCompletionMessage(content='hello back', role='assistant')),
    ]
    mock_client = MockOpenAI.create_mock(responses)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    result = await agent.run('hello')
    assert result.output == 'hello back'

    # The empty response is omitted from the payload (no `content=None` assistant message that would
    # trigger a 400); the retry feedback is appended instead so the model can self-correct. OpenAI
    # honors a mid-conversation system message, so it keeps the system voice.
    second_call_messages = get_mock_chat_completion_kwargs(mock_client)[1]['messages']
    assert not any(message['role'] == 'assistant' for message in second_call_messages)
    assert second_call_messages == snapshot(
        [
            {'role': 'user', 'content': 'hello'},
            {'role': 'system', 'content': 'Please return text.'},
        ]
    )

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[],
                usage=RequestUsage(unmeasured_requests=1),
                model_name='gpt-4o-123',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1',
                canonical_system='openai',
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
                    RetryFeedbackPart(
                        content='Please return text.',
                        retry=RetryInfo(cause='no_output', attempt=1, max_retries=1),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='hello back')],
                usage=RequestUsage(unmeasured_requests=1),
                model_name='gpt-4o-123',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1',
                canonical_system='openai',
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


@pytest.mark.parametrize('send_mode', ['field', 'auto'])
async def test_thinking_only_response_skipped_in_history(
    allow_model_requests: None, send_mode: Literal['field', 'auto']
):
    """A thinking-only response has no Chat Completions-valid assistant payload.

    Custom reasoning fields like `reasoning_content` do not satisfy Chat Completions'
    requirement that assistant messages have `content` unless `tool_calls` is populated.
    """
    responses = [
        completion_message(
            ChatCompletionMessage.model_construct(
                content=None, reasoning_content='Let me think about this...', role='assistant'
            )
        ),
        completion_message(ChatCompletionMessage(content='hello back', role='assistant')),
    ]
    mock_client = MockOpenAI.create_mock(responses)
    m = OpenAIChatModel(
        'deepseek-reasoner',
        provider=OpenAIProvider(openai_client=mock_client),
        profile=OpenAIModelProfile(
            openai_chat_thinking_field='reasoning_content',
            openai_chat_send_back_thinking_parts=send_mode,
        ),
    )
    agent = Agent(m)

    await agent.run('hello')

    second_call_messages = get_mock_chat_completion_kwargs(mock_client)[1]['messages']
    assistant_messages = [message for message in second_call_messages if message.get('role') == 'assistant']
    assert assistant_messages == []


async def test_process_response_no_created_timestamp(allow_model_requests: None):
    c = completion_message(
        ChatCompletionMessage(content='world', role='assistant'),
    )
    c.created = None  # pyright: ignore[reportAttributeAccessIssue]

    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)
    result = await agent.run('Hello')
    messages = result.all_messages()
    response_message = message(messages, ModelResponse, index=1)
    assert response_message.timestamp == IsNow(tz=UTC)


async def test_process_response_no_finish_reason(allow_model_requests: None):
    c = completion_message(
        ChatCompletionMessage(content='world', role='assistant'),
    )
    c.choices[0].finish_reason = None  # pyright: ignore[reportAttributeAccessIssue]

    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)
    result = await agent.run('Hello')
    messages = result.all_messages()
    response_message = message(messages, ModelResponse, index=1)
    assert response_message.finish_reason == 'stop'


async def test_openai_unified_service_tier(allow_model_requests: None):
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='hello', role='assistant')))
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)
    await agent.run('Hello', model_settings=ModelSettings(service_tier='flex'))
    assert get_mock_chat_completion_kwargs(mock_client)[0]['service_tier'] == 'flex'


async def test_service_tier_non_standard_value(allow_model_requests: None):
    """OpenAI-compatible providers can return service_tier values outside the OpenAI Literal."""
    c = completion_message(ChatCompletionMessage(content='hello', role='assistant'))
    c.service_tier = 'standard'  # pyright: ignore[reportAttributeAccessIssue]  # simulate provider returning non-OpenAI value

    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-5.2', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)
    result = await agent.run('Hello')
    assert result.output == 'hello'


@pytest.mark.parametrize(
    'model_class,provider_class,model_name',
    [
        pytest.param(OpenAIChatModel, OpenAIProvider, 'gpt-5.2', id='openai'),
        pytest.param(GitHubCopilotModel, GitHubCopilotProvider, 'gpt-5.2', id='github-copilot'),
        pytest.param(OpenRouterModel, OpenRouterProvider, 'openai/gpt-5.2', id='openrouter'),
        pytest.param(ZaiModel, ZaiProvider, 'glm-5.1', id='zai'),
    ]
    if imports_successful()
    else [],
)
async def test_metadata_non_string_value(
    allow_model_requests: None,
    model_class: type[OpenAIChatModel],
    provider_class: type[OpenAIProvider | GitHubCopilotProvider | OpenRouterProvider | ZaiProvider],
    model_name: str,
) -> None:
    """OpenAI-compatible providers can return `metadata` values outside the SDK's `dict[str, str]`."""
    metadata: dict[str, JsonValue] = {
        'weight_version': 'default',
        'weight_versions': [{'version': 'default', 'start': 0, 'end': 44}],
    }
    # Emulate an unvalidated SDK response, including OpenRouter's downstream provider.
    c = completion_message(ChatCompletionMessage(content='hello', role='assistant')).model_copy(
        update={'metadata': metadata, 'provider': 'test'}
    )

    mock_client = MockOpenAI.create_mock(c)
    m = model_class(model_name, provider=provider_class(openai_client=mock_client))
    agent = Agent(m)
    result = await agent.run('Hello')
    assert result.output == 'hello'
    assert m.validate_completion(c).metadata == metadata


async def test_tool_choice_fallback(allow_model_requests: None) -> None:
    profile = merge_profile(OpenAIModelProfile(supports_forced_tool_choice=False), openai_model_profile('stub'))

    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='ok', role='assistant')))
    model = OpenAIChatModel('stub', provider=OpenAIProvider(openai_client=mock_client), profile=profile)

    params = ModelRequestParameters(function_tools=[ToolDefinition(name='x')], allow_text_output=False)

    await model._completions_create(  # pyright: ignore[reportPrivateUsage]
        messages=[],
        stream=False,
        model_settings={},
        model_request_parameters=params,
    )

    assert get_mock_chat_completion_kwargs(mock_client)[0]['tool_choice'] == 'auto'


@pytest.mark.parametrize('model_name', ['muse-wonder-1.0', 'meta/muse-spark-open', 'muse-ember-1.0'])
async def test_muse_tool_choice_falls_back_to_auto_on_openai_provider(allow_model_requests: None, model_name: str):
    """Muse ids on an OpenAI-compatible route, such as the Gateway's, never force a tool.

    Meta's API rejects a forced `tool_choice`, and Doubleword's vLLM answers one with the tool call written as text:
    https://github.com/pydantic/pydantic-ai/issues/14996

    Not a VCR test: OpenAI doesn't serve Muse ids, so there's no recording to make on this route, and the cassette
    matchers don't compare request bodies, so a recording wouldn't catch a forced `tool_choice` coming back.
    """
    c = completion_message(
        ChatCompletionMessage(
            content=None,
            role='assistant',
            tool_calls=[
                ChatCompletionMessageFunctionToolCall(
                    id='1', function=Function(arguments='{"response": 42}', name='final_result'), type='function'
                )
            ],
        )
    )
    mock_client = MockOpenAI.create_mock(c)
    agent = Agent(
        OpenAIChatModel(model_name, provider=OpenAIProvider(openai_client=mock_client)), output_type=ToolOutput(int)
    )

    result = await agent.run('What is the answer?')

    assert result.output == 42
    assert get_mock_chat_completion_kwargs(mock_client)[0]['tool_choice'] == 'auto'


async def test_tool_choice_fallback_response_api(allow_model_requests: None) -> None:
    """Ensure tool_choice falls back to 'auto' for Responses API when 'required' unsupported."""
    profile = merge_profile(OpenAIModelProfile(supports_forced_tool_choice=False), openai_model_profile('stub'))

    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('openai/gpt-oss', provider=OpenAIProvider(openai_client=mock_client), profile=profile)

    params = ModelRequestParameters(function_tools=[ToolDefinition(name='x')], allow_text_output=False)

    await model._responses_create(  # pyright: ignore[reportPrivateUsage]
        messages=[],
        stream=False,
        model_settings={},
        model_request_parameters=params,
    )

    assert get_mock_responses_kwargs(mock_client)[0]['tool_choice'] == 'auto'


@pytest.mark.parametrize('provider_name', ['openai', 'ollama'])
async def test_chat_tool_choice_subset_per_step_tools_stability(allow_model_requests: None, provider_name: str) -> None:
    """A per-step `tool_choice` subset keeps `tools` byte-identical across steps on OpenAI's own API.

    OpenAI Chat Completions restricts the subset with `allowed_tools`, so the tools section of the prompt cache
    survives. OpenAI-compatible APIs aren't known to honor it (OpenRouter and xAI ignore it), so they still get a
    filtered `tools` array.
    """

    class RestrictFirstStep(AbstractCapability[Any]):
        def get_model_settings(self):
            def settings(ctx: RunContext[Any]) -> ModelSettings:
                return ModelSettings(tool_choice=['tool_a', 'tool_b']) if ctx.run_step == 1 else ModelSettings()

            return settings

    mock_client = MockOpenAI.create_mock(
        [
            completion_message(
                ChatCompletionMessage(
                    content=None,
                    role='assistant',
                    tool_calls=[
                        ChatCompletionMessageFunctionToolCall(
                            id='1', function=Function(arguments='{}', name='tool_a'), type='function'
                        )
                    ],
                )
            ),
            completion_message(ChatCompletionMessage(content='done', role='assistant')),
        ]
    )
    provider = (
        OpenAIProvider(openai_client=mock_client)
        if provider_name == 'openai'
        else OllamaProvider(openai_client=mock_client)
    )
    agent = Agent(OpenAIChatModel('gpt-5-mini', provider=provider), capabilities=[RestrictFirstStep()])

    @agent.tool_plain
    def tool_a() -> str:
        return 'a'

    @agent.tool_plain
    def tool_b() -> str:  # pragma: no cover
        return 'b'

    @agent.tool_plain
    def tool_c() -> str:  # pragma: no cover
        return 'c'

    result = await agent.run('Hello')
    assert result.output == 'done'

    first, second = get_mock_chat_completion_kwargs(mock_client)
    tool_names = [[t['function']['name'] for t in kwargs['tools']] for kwargs in (first, second)]
    if provider_name == 'openai':
        assert first['tools'] == second['tools']
        assert tool_names[0] == snapshot(['tool_a', 'tool_b', 'tool_c'])
        assert first['tool_choice'] == snapshot(
            {
                'type': 'allowed_tools',
                'allowed_tools': {
                    'mode': 'required',
                    'tools': [
                        {'type': 'function', 'function': {'name': 'tool_a'}},
                        {'type': 'function', 'function': {'name': 'tool_b'}},
                    ],
                },
            }
        )
    else:
        assert tool_names == snapshot([['tool_a', 'tool_b'], ['tool_a', 'tool_b', 'tool_c']])
        assert first['tool_choice'] == snapshot('required')
    assert second['tool_choice'] == 'auto'


async def test_openai_model_settings_temperature_ignored_on_gpt_5(allow_model_requests: None, openai_api_key: str):
    m = OpenAIChatModel('gpt-5', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(m)

    with pytest.warns(UserWarning, match='Sampling parameters.*temperature.*not supported when reasoning is enabled'):
        result = await agent.run('What is the capital of France?', model_settings=ModelSettings(temperature=0.0))
    assert result.output == snapshot('Paris.')


@pytest.mark.vcr(ignore_hosts=['gateway.example'])
async def test_openai_gateway_prefix_preserves_sampling(allow_model_requests: None):
    """Capture the outgoing body: the prefix collision happens before the gateway receives the request."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        assert {k: v for k, v in body.items() if k in ('model', 'temperature', 'reasoning_effort')} == snapshot(
            {'model': 'openrouter/moonshotai/kimi-k2', 'temperature': 0.5}
        )
        return httpx2.Response(
            200,
            json=completion_message(ChatCompletionMessage(content='hello', role='assistant')).model_dump(mode='json'),
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        model = OpenAIChatModel(
            'openrouter/moonshotai/kimi-k2',
            provider=OpenAIProvider(base_url='https://gateway.example/v1', api_key='test', http_client=client),
        )
        agent = Agent(model, capabilities=[Thinking(effort='low')], model_settings=ModelSettings(temperature=0.5))
        await agent.run('hello')


async def test_openai_text_verbosity_chat_completions(
    allow_model_requests: None, openai_api_key: str, request_capture: RequestCapture
):
    """`openai_text_verbosity` goes out as Chat Completions' top-level `verbosity`, and only when set."""
    provider = OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
    agent = Agent(OpenAIChatModel('gpt-5.6-luna', provider=provider))

    result = await agent.run('What is 2+2?', model_settings=OpenAIChatModelSettings(openai_text_verbosity='low'))
    assert result.output == snapshot('4')
    await agent.run('What is 2+2?')

    assert [
        {key: value for key, value in body.items() if key == 'verbosity'}
        for body in request_capture.bodies('/chat/completions')
    ] == [{'verbosity': 'low'}, {}]


async def test_openai_chat_thinking_false_on_always_reasoning_model(
    allow_model_requests: None, openai_api_key: str, request_capture: RequestCapture
):
    """o4-mini can't stop reasoning and accepts `low` through `high`, so `thinking=False` sends `low` and keeps
    dropping sampling parameters, since reasoning stays on."""
    provider = OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
    agent = Agent(OpenAIChatModel('o4-mini', provider=provider))

    with pytest.warns(UserWarning, match='Sampling parameters'):
        result = await agent.run(
            'What is the capital of France? Answer in one word.',
            model_settings=ModelSettings(thinking=False, temperature=0.5),
        )
    assert result.output == snapshot('Paris')
    body = request_capture.body('/chat/completions')
    assert body['reasoning_effort'] == 'low'
    assert 'temperature' not in body


async def test_openai_gpt_5_2_temperature_allowed_by_default(allow_model_requests: None):
    """GPT-5.2 allows temperature by default (reasoning_effort defaults to 'none')."""
    c = completion_message(ChatCompletionMessage(content='Paris.', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-5.2', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    # No warning should be raised when using temperature without reasoning enabled
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        await agent.run('What is the capital of France?', model_settings=ModelSettings(temperature=0.5))
        # Check no UserWarning about sampling params was raised
        sampling_warnings = [x for x in w if 'Sampling parameters' in str(x.message)]
        assert len(sampling_warnings) == 0

    # Verify temperature was passed to the API
    assert get_mock_chat_completion_kwargs(mock_client)[0]['temperature'] == 0.5


async def test_openai_gpt_5_2_temperature_warns_when_reasoning_enabled(allow_model_requests: None):
    """GPT-5.2 warns and filters temperature when reasoning_effort is set."""
    c = completion_message(ChatCompletionMessage(content='Paris.', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-5.2', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    with pytest.warns(UserWarning, match='Sampling parameters.*temperature.*not supported when reasoning is enabled'):
        await agent.run(
            'What is the capital of France?',
            model_settings=OpenAIChatModelSettings(temperature=0.5, openai_reasoning_effort='medium'),
        )

    # Verify temperature was NOT passed to the API (filtered out)
    assert 'temperature' not in get_mock_chat_completion_kwargs(mock_client)[0]


async def test_reasoning_model_does_not_mutate_caller_settings(allow_model_requests: None):
    shared_settings = OpenAIChatModelSettings(temperature=0.5, top_p=0.9)

    reasoning_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='hi', role='assistant')))
    reasoning_model = OpenAIChatModel('o3-mini', provider=OpenAIProvider(openai_client=reasoning_client))
    with pytest.warns(UserWarning, match='Sampling parameters'):
        await Agent(reasoning_model, model_settings=shared_settings).run('hello')

    assert shared_settings == {'temperature': 0.5, 'top_p': 0.9}


async def test_openai_model_cerebras_provider(allow_model_requests: None, cerebras_api_key: str):
    m = OpenAIChatModel('llama3.3-70b', provider=CerebrasProvider(api_key=cerebras_api_key))
    agent = Agent(m)

    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot('The capital of France is Paris.')


async def test_openai_model_cerebras_provider_qwen_3_coder(allow_model_requests: None, cerebras_api_key: str):
    class Location(TypedDict):
        city: str
        country: str

    m = OpenAIChatModel('qwen-3-coder-480b', provider=CerebrasProvider(api_key=cerebras_api_key))
    agent = Agent(m, output_type=Location)

    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot({'city': 'Paris', 'country': 'France'})


async def test_openai_model_cerebras_provider_harmony(allow_model_requests: None, cerebras_api_key: str):
    m = OpenAIChatModel('gpt-oss-120b', provider=CerebrasProvider(api_key=cerebras_api_key))
    agent = Agent(m)

    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot('The capital of France is **Paris**.')


async def test_openai_custom_reasoning_field_sending_back_in_thinking_tags(allow_model_requests: None):
    c = completion_message(
        ChatCompletionMessage.model_construct(content='response', reasoning_content='reasoning', role='assistant')
    )
    m = OpenAIChatModel(
        'foobar',
        provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(c)),
        profile=OpenAIModelProfile(
            openai_chat_thinking_field='reasoning_content',
            openai_chat_send_back_thinking_parts='tags',
        ),
    )
    settings = ModelSettings()
    params = ModelRequestParameters()
    resp = await m.request(messages=[], model_settings=settings, model_request_parameters=params)
    assert m._map_model_response(resp) == snapshot(  # type: ignore[reportPrivateUsage]
        {
            'role': 'assistant',
            'content': """\
<think>
reasoning
</think>

response\
""",
        }
    )


def test_openai_send_back_thinking_field_requires_thinking_field():
    """`openai_chat_send_back_thinking_parts='field'` requires `openai_chat_thinking_field` to be set."""
    with pytest.raises(UserError, match='`openai_chat_thinking_field` must be set to a non-None value'):
        OpenAIChatModel(
            'foobar',
            provider=OpenAIProvider(api_key='dummy'),
            profile=OpenAIModelProfile(openai_chat_send_back_thinking_parts='field'),
        )


async def test_openai_custom_reasoning_field_sending_back_in_custom_field(allow_model_requests: None):
    c = completion_message(
        ChatCompletionMessage.model_construct(content='response', reasoning_content='reasoning', role='assistant')
    )
    m = OpenAIChatModel(
        'foobar',
        provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(c)),
        profile=OpenAIModelProfile(
            openai_chat_thinking_field='reasoning_content',
            openai_chat_send_back_thinking_parts='field',
        ),
    )
    settings = ModelSettings()
    params = ModelRequestParameters()
    resp = await m.request(messages=[], model_settings=settings, model_request_parameters=params)
    assert m._map_model_response(resp) == snapshot(  # type: ignore[reportPrivateUsage]
        {'role': 'assistant', 'reasoning_content': 'reasoning', 'content': 'response'}
    )


@pytest.mark.parametrize('thinking', [True, False])
@pytest.mark.parametrize(
    'thinking_field',
    [
        pytest.param('reasoning_content', id='deepseek'),
        pytest.param('reasoning', id='openrouter'),
        pytest.param('reasoning_content', id='moonshotai'),
    ],
)
async def test_field_mode_thinking_backfill_on_synthetic_tool_search_turn(
    allow_model_requests: None, thinking_field: str, thinking: bool
):
    """Regression test for #5829: deterministic per-CI guard for the wire mapping.

    Replaying a native tool-search exchange from another provider splits it into a
    framework-synthesized `search_tools` assistant turn carrying tool calls but no thinking. A
    `'field'`-mode provider (one that round-trips thinking in a custom field) 400s if such a turn
    omits that field while the run is thinking, so it must be sent empty when thinking is active and
    left off otherwise. Parametrized over the three providers that use this mode — DeepSeek and
    MoonshotAI (`reasoning_content`) and OpenRouter (`reasoning`) — to pin that the backfill is
    field-name-agnostic (it reads `openai_chat_thinking_field`). DeepSeek accepting the empty field is
    recorded by `test_deepseek.py::test_deepseek_auto_mode_thinking_backfill`.

    A deferred capability load used to be the trigger, because the reveal was rendered as a
    fabricated `search_tools` call/return pair. It's a system instruction now and produces no
    assistant turn at all, so cross-provider replay is the path that still reaches this — and the
    reason the backfill has to stay.
    """
    answer_message = ChatCompletionMessage.model_construct(content='You win!', role='assistant')
    if thinking:
        # The provider returns its reasoning in the profile's custom field; the model parses it into a
        # `ThinkingPart`, which makes the run thinking-active so the synthetic turn gets backfilled.
        setattr(answer_message, thinking_field, 'Now I can answer.')
    mock = MockOpenAI.create_mock([completion_message(answer_message)])
    model = OpenAIChatModel(
        'foobar',
        provider=OpenAIProvider(openai_client=mock),
        profile=OpenAIModelProfile(
            openai_chat_thinking_field=thinking_field,
            openai_chat_send_back_thinking_parts='field',
        ),
    )

    # An Anthropic-shaped native tool-search exchange: one `ModelResponse` carrying both the call and
    # its inline result. `prepare_messages` splits it into `ModelResponse(call)` + `ModelRequest(return)`
    # for a model with no native tool search, and that synthesized assistant turn is the one that has to
    # carry the thinking field.
    #
    # The thinking sits in an *earlier* turn on purpose. It's what makes the run thinking-active, and
    # keeping it out of the response that gets split is what leaves the synthesized turn without a
    # thinking field of its own — which is the condition the backfill exists for.
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Find the dice tool.')]),
        ModelResponse(
            parts=[
                *([ThinkingPart(content='I should search.')] if thinking else []),
                TextPart(content='Let me look.'),
            ]
        ),
        ModelRequest(parts=[UserPromptPart(content='Go ahead.')]),
        ModelResponse(
            parts=[
                NativeToolSearchCallPart(
                    args={'queries': ['dice']}, tool_call_id='srvtoolu_1', provider_name='anthropic'
                ),
                NativeToolSearchReturnPart(
                    content={'discovered_tools': [{'name': 'roll_dice'}]},
                    tool_call_id='srvtoolu_1',
                    provider_name='anthropic',
                ),
            ],
            provider_name='anthropic',
        ),
    ]

    def roll_dice() -> str:
        return '4'  # pragma: no cover

    agent = Agent(model, tools=[Tool(roll_dice, defer_loading=True)], capabilities=[ToolSearch()])
    await agent.run('My guess is 4', message_history=history)

    request_messages = get_mock_chat_completion_kwargs(mock)[0]['messages']
    synthetic_turn = next(
        message
        for message in request_messages
        if message.get('role') == 'assistant'
        and any(call['function']['name'] == 'search_tools' for call in message.get('tool_calls', ()))
    )
    assert synthetic_turn.get(thinking_field) == ('' if thinking else None)


def _thinking(content: str, id: str = 'reasoning_content') -> ThinkingPart:
    # `'auto'` sends a part back in its field only when it came from this provider: `OpenAIProvider.name`.
    return ThinkingPart(content=content, id=id, provider_name='openai')


def _weather_call(city: str, tool_call_id: str) -> ToolCallPart:
    return ToolCallPart('get_weather', {'city': city}, tool_call_id=tool_call_id)


def _weather_return(tool_call_id: str) -> ModelRequest:
    return ModelRequest(parts=[ToolReturnPart('get_weather', 'sunny', tool_call_id=tool_call_id)])


_WEATHER_PROMPT = ModelRequest(parts=[UserPromptPart('Weather in Paris, then London?')])


@dataclass(frozen=True)
class AutoThinkingBackfillCase:
    id: str
    history: list[ModelMessage]
    assistant_turns: list[dict[str, JsonValue]]
    thinking_field: str | None = None


AUTO_THINKING_BACKFILL_CASES = [
    AutoThinkingBackfillCase(
        id='current_turn_tool_call',
        history=[
            _WEATHER_PROMPT,
            ModelResponse(parts=[_thinking('Paris first.'), _weather_call('Paris', 'c1')], provider_name='openai'),
            _weather_return('c1'),
            ModelResponse(parts=[_weather_call('London', 'c2')], provider_name='openai'),
            _weather_return('c2'),
        ],
        assistant_turns=snapshot(
            [
                {'tool_calls': ['get_weather'], 'reasoning_content': 'Paris first.'},
                {'tool_calls': ['get_weather'], 'reasoning_content': ''},
            ]
        ),
    ),
    # A `FallbackModel` step served by Anthropic within the same user turn: its native tool search is
    # split into a synthesized `search_tools` turn, and neither that turn nor the call after it thinks.
    AutoThinkingBackfillCase(
        id='current_turn_fallback_native_tool_search',
        history=[
            _WEATHER_PROMPT,
            ModelResponse(parts=[_thinking('Paris first.'), _weather_call('Paris', 'c1')], provider_name='openai'),
            _weather_return('c1'),
            ModelResponse(
                parts=[
                    NativeToolSearchCallPart(
                        args={'queries': ['weather']}, tool_call_id='srvtoolu_1', provider_name='anthropic'
                    ),
                    NativeToolSearchReturnPart(
                        content={'discovered_tools': [{'name': 'get_weather'}]},
                        tool_call_id='srvtoolu_1',
                        provider_name='anthropic',
                    ),
                    _weather_call('London', 'toolu_2'),
                ],
                provider_name='anthropic',
            ),
            _weather_return('toolu_2'),
        ],
        assistant_turns=snapshot(
            [
                {'tool_calls': ['get_weather'], 'reasoning_content': 'Paris first.'},
                {'tool_calls': ['search_tools'], 'reasoning_content': ''},
                {'tool_calls': ['get_weather'], 'reasoning_content': ''},
            ]
        ),
    ),
    AutoThinkingBackfillCase(
        id='profile_thinking_field',
        history=[
            _WEATHER_PROMPT,
            ModelResponse(
                parts=[_thinking('Paris first.', id='reasoning_text'), _weather_call('Paris', 'c1')],
                provider_name='openai',
            ),
            _weather_return('c1'),
            ModelResponse(parts=[_weather_call('London', 'c2')], provider_name='openai'),
            _weather_return('c2'),
        ],
        assistant_turns=snapshot(
            [
                {'tool_calls': ['get_weather'], 'reasoning_text': 'Paris first.'},
                {'tool_calls': ['get_weather'], 'reasoning_text': ''},
            ]
        ),
        thinking_field='reasoning_text',
    ),
    # The turn without thinking sits before the last user message, so it goes out as it always has.
    AutoThinkingBackfillCase(
        id='earlier_turn_tool_call',
        history=[
            _WEATHER_PROMPT,
            ModelResponse(parts=[_thinking('Paris first.'), _weather_call('Paris', 'c1')], provider_name='openai'),
            _weather_return('c1'),
            ModelResponse(parts=[_weather_call('London', 'c2')], provider_name='openai'),
            _weather_return('c2'),
            ModelResponse(parts=[_thinking('Both done.'), TextPart('Sunny, then sunny.')], provider_name='openai'),
            ModelRequest(parts=[UserPromptPart('Thanks!')]),
        ],
        assistant_turns=snapshot(
            [
                {'tool_calls': ['get_weather'], 'reasoning_content': 'Paris first.'},
                {'tool_calls': ['get_weather']},
                {'tool_calls': [], 'reasoning_content': 'Both done.'},
            ]
        ),
    ),
    AutoThinkingBackfillCase(
        id='no_thinking_field_sent',
        history=[
            _WEATHER_PROMPT,
            ModelResponse(parts=[_weather_call('Paris', 'c1')], provider_name='openai'),
            _weather_return('c1'),
        ],
        assistant_turns=snapshot([{'tool_calls': ['get_weather']}]),
    ),
    # Thinking from another provider goes back as tags in `content`, so the request carries no field to backfill.
    AutoThinkingBackfillCase(
        id='foreign_thinking_only',
        history=[
            _WEATHER_PROMPT,
            ModelResponse(
                parts=[ThinkingPart('Paris first.', provider_name='anthropic'), _weather_call('Paris', 'toolu_1')],
                provider_name='anthropic',
            ),
            _weather_return('toolu_1'),
        ],
        assistant_turns=snapshot([{'tool_calls': ['get_weather']}]),
    ),
    # An `OpenAIResponsesModel` reasoning item replayed through Chat: its id is not a Chat thinking field,
    # so it goes back as tags in `content` and the request carries no field to backfill.
    AutoThinkingBackfillCase(
        id='responses_reasoning_id',
        history=[
            _WEATHER_PROMPT,
            ModelResponse(
                parts=[_thinking('Paris first.', id='rs_0123abcd'), _weather_call('Paris', 'c1')],
                provider_name='openai',
            ),
            _weather_return('c1'),
            ModelResponse(parts=[_weather_call('London', 'c2')], provider_name='openai'),
            _weather_return('c2'),
        ],
        assistant_turns=snapshot(
            [
                {'tool_calls': ['get_weather']},
                {'tool_calls': ['get_weather']},
            ]
        ),
    ),
    AutoThinkingBackfillCase(
        id='two_thinking_fields_sent',
        history=[
            _WEATHER_PROMPT,
            ModelResponse(
                parts=[_thinking('Paris first.', id='reasoning'), _weather_call('Paris', 'c1')], provider_name='openai'
            ),
            _weather_return('c1'),
            ModelResponse(parts=[_thinking('London next.'), _weather_call('London', 'c2')], provider_name='openai'),
            _weather_return('c2'),
            ModelResponse(parts=[_weather_call('Rome', 'c3')], provider_name='openai'),
            _weather_return('c3'),
        ],
        assistant_turns=snapshot(
            [
                {'tool_calls': ['get_weather'], 'reasoning': 'Paris first.'},
                {'tool_calls': ['get_weather'], 'reasoning_content': 'London next.'},
                {'tool_calls': ['get_weather']},
            ]
        ),
    ),
]


@pytest.mark.vcr(ignore_hosts=['gateway.example'])
@pytest.mark.parametrize('case', AUTO_THINKING_BACKFILL_CASES, ids=lambda case: case.id)
async def test_auto_mode_thinking_backfill(allow_model_requests: None, case: AutoThinkingBackfillCase):
    """`'auto'` sends the one thinking field the request carries, empty, on current-turn tool calls that lack it.

    DeepSeek in thinking mode 400s on a tool-calling assistant turn after the last user message that omits
    `reasoning_content`, and a generic OpenAI-compatible provider leaves the mode at `'auto'`. The negative
    cases pin what stays unchanged: earlier user turns, and a request carrying no thinking field or two of
    them. Thinking whose id isn't a Chat thinking field goes back as tags in `content`, so those requests
    carry no field to backfill. A mock transport stands in for a cassette because the claim is
    the request each synthetic history produces, which no provider response affects;
    `test_deepseek.py::test_deepseek_auto_mode_thinking_backfill` is the live counterpart.
    """
    request_bodies: list[bytes] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        request_bodies.append(request.content)
        return httpx2.Response(
            200,
            json=completion_message(ChatCompletionMessage(content='Sunny.', role='assistant')).model_dump(mode='json'),
        )

    def get_weather(city: str) -> str:
        return 'sunny'  # pragma: no cover

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        model = OpenAIChatModel(
            'deepseek-v4-flash',
            provider=OpenAIProvider(base_url='https://gateway.example/v1', api_key='test', http_client=client),
            profile=OpenAIModelProfile(openai_chat_thinking_field=case.thinking_field) if case.thinking_field else None,
        )
        await Agent(model, tools=[get_weather]).run(message_history=case.history)

    body = TypeAdapter(dict[str, JsonValue]).validate_json(request_bodies[0])
    assistant_turns: list[dict[str, JsonValue]] = []
    for sent in json_objects(body['messages']):
        if sent['role'] == 'assistant':
            tool_names: list[JsonValue] = []
            for call in json_objects(sent.get('tool_calls', [])):
                function = call['function']
                assert isinstance(function, dict)
                tool_names.append(function['name'])
            extra = {key: value for key, value in sent.items() if key not in ('role', 'content', 'tool_calls')}
            assistant_turns.append({'tool_calls': tool_names, **extra})
    assert assistant_turns == case.assistant_turns


@pytest.mark.vcr(ignore_hosts=['gateway.example'])
@pytest.mark.parametrize(
    'thinking,profile,replayed',
    [
        pytest.param(
            _thinking('Paris first.', id='rs_0123abcd'),
            None,
            snapshot([{'role': 'assistant', 'content': '<think>\nParis first.\n</think>\n\nRain in Paris.'}]),
            id='summary',
        ),
        pytest.param(
            ThinkingPart(content='', id='rs_0123abcd', signature='<encrypted>', provider_name='openai'),
            None,
            snapshot([{'role': 'assistant', 'content': 'Rain in Paris.'}]),
            id='encrypted_only',
        ),
        pytest.param(
            _thinking('Paris first.', id='rs_0123abcd'),
            OpenAIModelProfile(openai_chat_thinking_field='reasoning_text'),
            snapshot([{'role': 'assistant', 'content': '<think>\nParis first.\n</think>\n\nRain in Paris.'}]),
            id='configured_field',
        ),
        pytest.param(
            _thinking('Paris first.', id='rs_0123abcd'),
            OpenAIModelProfile(mimics_assistant_message_formatting=True),
            snapshot(
                [
                    {'role': 'user', 'content': '<assistant_thinking>\nParis first.\n</assistant_thinking>'},
                    {'role': 'assistant', 'content': 'Rain in Paris.'},
                ]
            ),
            id='user_turn',
        ),
    ],
)
async def test_auto_mode_replayed_responses_reasoning(
    allow_model_requests: None,
    thinking: ThinkingPart,
    profile: OpenAIModelProfile | None,
    replayed: list[dict[str, JsonValue]],
):
    """`'auto'` sends a replayed `OpenAIResponsesModel` reasoning item back as tags, never as a field named by its id.

    Responses stores a reasoning item as a `ThinkingPart` whose id is the item id (`rs_...`), and both models share
    the `'openai'` system, but Chat Completions has no such field. A profile that names its own thinking field
    sends the item as tags too, because the id doesn't match that field, and a profile with
    `mimics_assistant_message_formatting` sends those tags in a user turn ahead of the assistant message. The assertion
    leaves out system messages and the two prompts. A mock transport stands in for a cassette
    for the reason `test_auto_mode_thinking_backfill` gives.
    """
    request_bodies: list[bytes] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        request_bodies.append(request.content)
        return httpx2.Response(
            200,
            json=completion_message(ChatCompletionMessage(content='Sunny.', role='assistant')).model_dump(mode='json'),
        )

    history: list[ModelMessage] = [
        _WEATHER_PROMPT,
        ModelResponse(parts=[thinking, TextPart('Rain in Paris.')], provider_name='openai'),
    ]

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        model = OpenAIChatModel(
            'deepseek-v4-flash',
            provider=OpenAIProvider(base_url='https://gateway.example/v1', api_key='test', http_client=client),
            profile=profile,
        )
        await Agent(model).run('What about London?', message_history=history)

    body = TypeAdapter(dict[str, JsonValue]).validate_json(request_bodies[0])
    assert [msg for msg in json_objects(body['messages']) if msg['role'] != 'system'][1:-1] == replayed


async def test_openai_custom_reasoning_field_not_sending(allow_model_requests: None):
    c = completion_message(
        ChatCompletionMessage.model_construct(content='response', reasoning_content='reasoning', role='assistant')
    )
    m = OpenAIChatModel(
        'foobar',
        provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(c)),
        profile=OpenAIModelProfile(
            openai_chat_thinking_field='reasoning_content',
            openai_chat_send_back_thinking_parts=False,
        ),
    )
    settings = ModelSettings()
    params = ModelRequestParameters()
    resp = await m.request(messages=[], model_settings=settings, model_request_parameters=params)
    assert m._map_model_response(resp) == snapshot(  # type: ignore[reportPrivateUsage]
        {'role': 'assistant', 'content': 'response'}
    )


async def test_openai_reasoning_in_thinking_tags(allow_model_requests: None):
    c = completion_message(
        ChatCompletionMessage.model_construct(content='<think>reasoning</think>response', role='assistant')
    )
    m = OpenAIChatModel(
        'foobar',
        provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(c)),
        profile=OpenAIModelProfile(openai_chat_send_back_thinking_parts='tags'),
    )
    settings = ModelSettings()
    params = ModelRequestParameters()
    resp = await m.request(messages=[], model_settings=settings, model_request_parameters=params)
    assert m._map_model_response(resp) == snapshot(  # type: ignore[reportPrivateUsage]
        {
            'role': 'assistant',
            'content': """\
<think>
reasoning
</think>

response\
""",
        }
    )


@pytest.mark.parametrize(
    'content, expected_output, expected_parts',
    [
        pytest.param(
            'Reasoning</think>Answer',
            'Answer',
            snapshot(
                [
                    ThinkingPart(content='Reasoning', id='content', provider_name='openai'),
                    TextPart(content='Answer'),
                ]
            ),
            id='with-close-tag',
        ),
        pytest.param(
            'Direct answer',
            'Direct answer',
            snapshot([TextPart(content='Direct answer')]),
            id='without-close-tag',
        ),
    ],
)
async def test_empty_start_thinking_tag_non_streaming(
    allow_model_requests: None, content: str, expected_output: str, expected_parts: list[ModelResponsePart]
):
    model = OpenAIChatModel(
        'test',
        provider=OpenAIProvider(
            openai_client=MockOpenAI.create_mock(
                completion_message(ChatCompletionMessage(role='assistant', content=content))
            )
        ),
        profile=OpenAIModelProfile(thinking_tags=('', '</think>')),
    )
    result = await Agent(model).run('Question')
    assert result.output == expected_output
    assert result.all_messages()[1].parts == expected_parts


@pytest.mark.parametrize(
    'chunks',
    [
        pytest.param(['Reason', 'ing</th', 'ink>Answer'], id='without-initial-empty-delta'),
        pytest.param(['', 'Reason', 'ing</th', 'ink>Answer'], id='with-initial-empty-delta'),
    ],
)
async def test_empty_start_thinking_tag_streaming(allow_model_requests: None, chunks: list[str]):
    model = OpenAIChatModel(
        'test',
        provider=OpenAIProvider(
            openai_client=MockOpenAI.create_mock_stream(
                [*(text_chunk(text) for text in chunks[:-1]), text_chunk(chunks[-1], finish_reason='stop')]
            )
        ),
        profile=OpenAIModelProfile(thinking_tags=('', '</think>')),
    )
    async with Agent(model).run_stream('Question') as result:
        assert await result.get_output() == 'Answer'
        assert result.all_messages()[1].parts == snapshot(
            [
                ThinkingPart(content='Reasoning', id='content', provider_name='openai'),
                TextPart(content='Answer'),
            ]
        )


async def test_empty_start_thinking_tag_streaming_without_close_tag(allow_model_requests: None):
    """Streaming without `</think>` keeps the already-started `ThinkingPart`, raising under default `str` output."""
    model = OpenAIChatModel(
        'test',
        provider=OpenAIProvider(
            openai_client=MockOpenAI.create_mock_stream(
                [text_chunk('Direct'), text_chunk(' answer', finish_reason='stop')]
            )
        ),
        profile=OpenAIModelProfile(thinking_tags=('', '</think>')),
    )
    with pytest.raises(UnexpectedModelBehavior, match=r'Exceeded maximum output retries \(1\)'):
        async with Agent(model).run_stream('Question'):
            pass
    async with Agent(model).run_stream('Question', output_type=str | None) as result:
        assert await result.get_output() is None
        assert result.all_messages()[1].parts == snapshot(
            [
                ThinkingPart(content='Direct answer', id='content', provider_name='openai'),
            ]
        )


async def test_openai_auto_mode_reasoning_field_sends_back_in_field(allow_model_requests: None):
    """Test that auto mode detects reasoning from field and sends back in field."""
    c = completion_message(
        ChatCompletionMessage.model_construct(content='response', reasoning_content='reasoning', role='assistant')
    )
    m = OpenAIChatModel(
        'foobar',
        provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(c)),
        profile=OpenAIModelProfile(
            openai_chat_thinking_field='reasoning_content',
            openai_chat_send_back_thinking_parts='auto',  # Auto mode
        ),
    )
    settings = ModelSettings()
    params = ModelRequestParameters()
    resp = await m.request(messages=[], model_settings=settings, model_request_parameters=params)
    # Auto mode should detect thinking came from 'reasoning_content' field and send back in same field
    assert m._map_model_response(resp) == snapshot(  # type: ignore[reportPrivateUsage]
        {'role': 'assistant', 'reasoning_content': 'reasoning', 'content': 'response'}
    )


async def test_openai_auto_mode_reasoning_field_different_provider_uses_tags(allow_model_requests: None):
    """Test that auto mode falls back to tags when provider_name doesn't match."""
    # This test verifies behavior by checking that when thinking comes from a different provider, auto mode falls back to tags.
    c1 = completion_message(ChatCompletionMessage.model_construct(content='response2', role='assistant'))
    m = OpenAIChatModel(
        'foobar',
        provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(c1)),
        profile=OpenAIModelProfile(
            openai_chat_thinking_field='reasoning_content',
            openai_chat_send_back_thinking_parts='auto',
        ),
    )

    messages = [
        ModelRequest(parts=[UserPromptPart(content='question')]),
        ModelResponse(
            parts=[
                ThinkingPart(
                    content='reasoning from different provider',
                    id='reasoning_content',
                    provider_name='different-provider',
                ),
            ]
        ),
    ]

    settings = ModelSettings()
    params = ModelRequestParameters()
    await m.request(messages=messages, model_settings=settings, model_request_parameters=params)

    mapped = m._map_model_response(messages[1])  # type: ignore[reportPrivateUsage]
    assert mapped == snapshot(
        {
            'role': 'assistant',
            'content': """<think>
reasoning from different provider
</think>""",
        }
    )


async def test_openai_auto_mode_tags_sends_back_in_tags(allow_model_requests: None):
    """Test that auto mode detects reasoning from tags and sends back in tags."""
    c = completion_message(
        ChatCompletionMessage.model_construct(content='<think>reasoning</think>response', role='assistant')
    )
    m = OpenAIChatModel(
        'foobar',
        provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(c)),
        profile=OpenAIModelProfile(openai_chat_send_back_thinking_parts='auto'),
    )
    settings = ModelSettings()
    params = ModelRequestParameters()
    resp = await m.request(messages=[], model_settings=settings, model_request_parameters=params)
    assert m._map_model_response(resp) == snapshot(  # type: ignore[reportPrivateUsage]
        {
            'role': 'assistant',
            'content': """\
<think>
reasoning
</think>

response\
""",
        }
    )


async def test_openai_auto_mode_no_thinking_field_uses_default_fields(allow_model_requests: None):
    """Test that auto mode with no thinking_field set checks default reasoning and reasoning_content fields."""
    c1 = completion_message(
        ChatCompletionMessage.model_construct(content='response', reasoning='thought', role='assistant')
    )
    m1 = OpenAIChatModel(
        'foobar',
        provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(c1)),
        profile=OpenAIModelProfile(
            openai_chat_send_back_thinking_parts='auto',
        ),
    )
    settings = ModelSettings()
    params = ModelRequestParameters()
    resp1 = await m1.request(messages=[], model_settings=settings, model_request_parameters=params)

    thinking_parts = [p for p in resp1.parts if isinstance(p, ThinkingPart)]
    assert len(thinking_parts) == 1
    assert thinking_parts[0].id == 'reasoning'
    mapped1 = m1._map_model_response(resp1)  # type: ignore[reportPrivateUsage]
    assert mapped1 == snapshot({'role': 'assistant', 'reasoning': 'thought', 'content': 'response'})

    c2 = completion_message(
        ChatCompletionMessage.model_construct(content='response', reasoning_content='thought', role='assistant')
    )
    m2 = OpenAIChatModel(
        'foobar',
        provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(c2)),
        profile=OpenAIModelProfile(
            openai_chat_send_back_thinking_parts='auto',
        ),
    )
    resp2 = await m2.request(messages=[], model_settings=settings, model_request_parameters=params)

    thinking_parts = [p for p in resp2.parts if isinstance(p, ThinkingPart)]
    assert len(thinking_parts) == 1
    assert thinking_parts[0].id == 'reasoning_content'
    mapped2 = m2._map_model_response(resp2)  # type: ignore[reportPrivateUsage]
    assert mapped2 == snapshot({'role': 'assistant', 'reasoning_content': 'thought', 'content': 'response'})


async def test_openai_non_string_reasoning_content_warns(allow_model_requests: None):
    """Malformed OpenAI-compatible responses where `reasoning_content` is a dict (e.g. via a buggy gateway)
    should not crash; they should emit a warning and be skipped."""
    dict_reasoning = {'reasoningContent': {'reasoningText': {'text': '', 'signature': 'CoAI...'}}}
    c = completion_message(
        ChatCompletionMessage.model_construct(content='response', reasoning_content=dict_reasoning, role='assistant')
    )
    m = OpenAIChatModel('foobar', provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(c)))
    settings = ModelSettings()
    params = ModelRequestParameters()

    with pytest.warns(UserWarning, match=r"Unexpected non-string value for 'reasoning_content': dict"):
        resp = await m.request(messages=[], model_settings=settings, model_request_parameters=params)

    assert [p for p in resp.parts if isinstance(p, ThinkingPart)] == []


async def test_openai_non_string_reasoning_content_warns_stream(allow_model_requests: None):
    """Streaming equivalent: dict `reasoning_content` deltas should warn instead of crashing."""
    dict_reasoning = {'reasoningContent': {'reasoningText': {'text': '', 'signature': 'CoAI...'}}}
    stream = [
        chunk([ChoiceDelta.model_construct(role='assistant', reasoning_content=dict_reasoning)]),
        chunk([ChoiceDelta(content='response')]),
        chunk([ChoiceDelta()], finish_reason='stop'),
    ]
    m = OpenAIChatModel('foobar', provider=OpenAIProvider(openai_client=MockOpenAI.create_mock_stream(stream)))
    agent = Agent(m)

    with pytest.warns(UserWarning, match=r"Unexpected non-string value for 'reasoning_content': dict"):
        async with agent.run_stream('') as result:
            await result.get_output()

    messages = result.all_messages()
    response = next(m for m in messages if isinstance(m, ModelResponse))
    assert [p for p in response.parts if isinstance(p, ThinkingPart)] == []


async def test_openai_auto_mode_mismatched_field_uses_tags(allow_model_requests: None):
    """Test that auto mode falls back to tags when configured field doesn't match where reasoning comes from."""
    # Configure thinking_field as 'reasoning_content', but reasoning comes in 'reasoning'
    c = completion_message(
        ChatCompletionMessage.model_construct(content='response', reasoning='thought', role='assistant')
    )
    m = OpenAIChatModel(
        'foobar',
        provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(c)),
        profile=OpenAIModelProfile(
            openai_chat_thinking_field='reasoning_content',
            openai_chat_send_back_thinking_parts='auto',
        ),
    )
    settings = ModelSettings()
    params = ModelRequestParameters()
    resp = await m.request(messages=[], model_settings=settings, model_request_parameters=params)

    thinking_parts = [p for p in resp.parts if isinstance(p, ThinkingPart)]
    assert len(thinking_parts) == 1
    assert thinking_parts[0].id == 'reasoning'

    # But when sending back, since id='reasoning' doesn't match configured 'reasoning_content', it should fall back to tags
    mapped = m._map_model_response(resp)  # type: ignore[reportPrivateUsage]
    assert mapped == snapshot(
        {
            'role': 'assistant',
            'content': """<think>
thought
</think>

response""",
        }
    )


async def test_openai_auto_mode_multiple_thinking_parts_same_field(allow_model_requests: None):
    """Test that auto mode correctly groups multiple thinking parts from the same field."""
    c1 = completion_message(
        ChatCompletionMessage.model_construct(content='response', reasoning='first thought', role='assistant')
    )

    m = OpenAIChatModel(
        'foobar',
        provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(c1)),
        profile=OpenAIModelProfile(
            openai_chat_thinking_field='reasoning',
            openai_chat_send_back_thinking_parts='auto',
        ),
    )

    settings = ModelSettings()
    params = ModelRequestParameters()
    resp1 = await m.request(messages=[], model_settings=settings, model_request_parameters=params)

    thinking_parts = [p for p in resp1.parts if isinstance(p, ThinkingPart)]
    assert len(thinking_parts) == 1
    assert thinking_parts[0].id == 'reasoning'
    assert thinking_parts[0].provider_name == 'openai'

    mapped = m._map_model_response(resp1)  # type: ignore[reportPrivateUsage]
    assert mapped == snapshot({'role': 'assistant', 'reasoning': 'first thought', 'content': 'response'})


def test_azure_prompt_filter_error(allow_model_requests: None) -> None:
    body = {
        'error': {
            'code': 'content_filter',
            'message': 'The content was filtered.',
            'innererror': {
                'code': 'ResponsibleAIPolicyViolation',
                'content_filter_result': {
                    'hate': {'filtered': True, 'severity': 'high'},
                    'self_harm': {'filtered': False, 'severity': 'safe'},
                    'sexual': {'filtered': False, 'severity': 'safe'},
                    'violence': {'filtered': False, 'severity': 'medium'},
                    'jailbreak': {'filtered': False, 'detected': False},
                    'profanity': {'filtered': False, 'detected': True},
                },
            },
        }
    }

    mock_client = MockOpenAI.create_mock(
        APIStatusError(
            'content filter',
            response=httpx2.Response(status_code=400, request=httpx2.Request('POST', 'https://example.com/v1')),
            body=body,
        )
    )

    m = OpenAIChatModel('gpt-5-mini', provider=AzureProvider(openai_client=cast(AsyncAzureOpenAI, mock_client)))
    agent = Agent(m)

    with pytest.raises(
        ContentFilterError, match=r"Content filter triggered. Finish reason: 'content_filter'"
    ) as exc_info:
        agent.run_sync('bad prompt')

    assert exc_info.value.body is not None

    assert json.loads(exc_info.value.body) == snapshot(
        [
            {
                'parts': [],
                'usage': {
                    'input_tokens': 0,
                    'cache_write_tokens': 0,
                    'cache_write_1h_tokens': 0,
                    'cache_read_tokens': 0,
                    'output_tokens': 0,
                    'output_reasoning_tokens': 0,
                    'input_audio_tokens': 0,
                    'cache_audio_read_tokens': 0,
                    'output_audio_tokens': 0,
                    'audio_seconds': 0.0,
                    'details': {},
                    'cost': '0.000',
                },
                'model_name': 'gpt-5-mini',
                'model_id': 'azure:gpt-5-mini',
                'timestamp': IsStr(),
                'request_timestamp': IsStr(),
                'duration': IsStr(),
                'kind': 'response',
                'provider_name': 'azure',
                'provider_url': None,
                'pricing_provider': None,
                'canonical_system': None,
                'provider_details': {
                    'finish_reason': 'content_filter',
                    'content_filter_result': {
                        'hate': {'filtered': True, 'severity': 'high'},
                        'self_harm': {'filtered': False, 'severity': 'safe'},
                        'sexual': {'filtered': False, 'severity': 'safe'},
                        'violence': {'filtered': False, 'severity': 'medium'},
                        'jailbreak': {'filtered': False, 'detected': False},
                        'profanity': {'filtered': False, 'detected': True},
                    },
                },
                'provider_response_id': None,
                'finish_reason': 'content_filter',
                'state': 'complete',
                'run_id': IsStr(),
                'conversation_id': IsStr(),
                'metadata': None,
                'history_digest': None,
                'failed_attempts': None,
                'workspace_ref': None,
            }
        ]
    )


@pytest.mark.parametrize('provider_name', ['azure', 'openai'])
@pytest.mark.parametrize('model_type', ['chat', 'responses'])
@pytest.mark.vcr(ignore_hosts=['example.openai.azure.com'])
async def test_openai_provider_with_azure_client_uses_azure_behavior(
    allow_model_requests: None,
    provider_name: Literal['azure', 'openai'],
    model_type: Literal['chat', 'responses'],
) -> None:
    error = {
        'code': 'content_filter',
        'message': 'The content was filtered.',
        'innererror': {
            'code': 'ResponsibleAIPolicyViolation',
            'content_filter_result': {'hate': {'filtered': True, 'severity': 'high'}},
        },
    }

    async with AsyncAzureOpenAI(
        api_version='2024-12-01-preview',
        azure_endpoint='https://example.openai.azure.com/',
        api_key='test',
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda request: httpx2.Response(400, json={'error': error}))
        ),
    ) as client:
        provider = (
            AzureProvider(openai_client=client) if provider_name == 'azure' else OpenAIProvider(openai_client=client)
        )
        model_class = OpenAIChatModel if model_type == 'chat' else OpenAIResponsesModel
        model = model_class('gpt-5-mini', provider=provider)

        assert model.system == provider_name
        if isinstance(model, OpenAIChatModel):
            assert model.profile.get('openai_chat_supports_document_input') is False
            # Only the documents the mapping inlines as text remain, so `FileUnderstanding` describes the rest.
            assert model.profile.get('supported_document_media_types') == snapshot(
                frozenset({'text/csv', 'text/html', 'text/markdown', 'text/plain'})
            )
            with pytest.raises(
                ModelFeatureUnsupportedError, match="Azure's Chat Completions API does not support document input"
            ) as exc_info:
                await Agent(model).run([BinaryContent(data=b'%PDF-1.4 test', media_type='application/pdf')])
            assert exc_info.value.feature == 'document_input'

            profiles: list[tuple[ModelProfile | Callable[[ModelProfile], ModelProfile], bool | None]] = [
                ({}, False),
                (OpenAIModelProfile(openai_chat_supports_document_input=False), False),
                (OpenAIModelProfile(openai_chat_supports_document_input=True), True),
                (lambda _default: OpenAIModelProfile(openai_chat_supports_document_input=True), True),
                (lambda _default: ModelProfile(), None),
            ]
            for profile, expected in profiles:
                configured = OpenAIChatModel('gpt-5-mini', provider=provider, profile=profile)
                assert configured.profile.get('openai_chat_supports_document_input') is expected

        with pytest.raises(
            ContentFilterError, match=r"Content filter triggered. Finish reason: 'content_filter'"
        ) as exc_info:
            await Agent(model).run('bad prompt')

    assert exc_info.value.body is not None
    response = json.loads(exc_info.value.body)[0]
    assert response['provider_name'] == provider_name
    assert response['provider_details'] == {
        'finish_reason': 'content_filter',
        'content_filter_result': {'hate': {'filtered': True, 'severity': 'high'}},
    }


def test_responses_azure_prompt_filter_error(allow_model_requests: None) -> None:
    mock_client = MockOpenAIResponses.create_mock(
        APIStatusError(
            'content filter',
            response=httpx2.Response(status_code=400, request=httpx2.Request('POST', 'https://example.com/v1')),
            body={'error': {'code': 'content_filter', 'message': 'The content was filtered.'}},
        )
    )

    m = OpenAIResponsesModel('gpt-5-mini', provider=AzureProvider(openai_client=cast(AsyncAzureOpenAI, mock_client)))
    agent = Agent(m)

    with pytest.raises(ContentFilterError, match=r"Content filter triggered. Finish reason: 'content_filter'"):
        agent.run_sync('bad prompt')


_AZURE_PROMPT_BLOCKED_MESSAGE = (
    "The response was filtered due to the prompt triggering Azure OpenAI's content management policy. "
    'Please modify your prompt and retry.'
)


@pytest.mark.parametrize(
    ('body', 'provider_details'),
    [
        pytest.param(
            {
                'message': _AZURE_PROMPT_BLOCKED_MESSAGE,
                'type': 'invalid_request_error',
                'param': 'prompt',
                'code': 'content_filter',
                'content_filters': [
                    {
                        'blocked': True,
                        'source_type': 'prompt',
                        'content_filter_results': {'hate': {'filtered': True, 'severity': 'high'}},
                    }
                ],
                'innererror': {'code': 'ContentFiltered'},
            },
            {
                'finish_reason': 'content_filter',
                'content_filters': [
                    {
                        'blocked': True,
                        'source_type': 'prompt',
                        'content_filter_results': {'hate': {'filtered': True, 'severity': 'high'}},
                    }
                ],
            },
            id='reported-body',
        ),
        pytest.param(
            {'error': {'code': 'content_filter', 'message': _AZURE_PROMPT_BLOCKED_MESSAGE, 'innererror': {}}},
            {'finish_reason': 'content_filter'},
            id='innererror-without-code',
        ),
        pytest.param(
            {'error': {'code': 'content_filter'}},
            {'finish_reason': 'content_filter'},
            id='code-only',
        ),
    ],
)
def test_responses_azure_prompt_filter_error_without_filter_result(
    allow_model_requests: None, body: dict[str, Any], provider_details: dict[str, Any]
) -> None:
    """Azure's Responses API can send an `innererror` without `content_filter_result` for a blocked prompt."""
    mock_client = MockOpenAIResponses.create_mock(
        APIStatusError(
            'content filter',
            response=httpx2.Response(status_code=400, request=httpx2.Request('POST', 'https://example.com/v1')),
            body=body,
        )
    )

    m = OpenAIResponsesModel('gpt-5-mini', provider=AzureProvider(openai_client=cast(AsyncAzureOpenAI, mock_client)))

    with pytest.raises(
        ContentFilterError, match=r"Content filter triggered. Finish reason: 'content_filter'"
    ) as exc_info:
        Agent(m).run_sync('bad prompt')

    assert exc_info.value.body is not None
    assert json.loads(exc_info.value.body)[0]['provider_details'] == provider_details


async def test_openai_response_filter_error(allow_model_requests: None):
    c = completion_message(
        ChatCompletionMessage(content=None, role='assistant'),
    )
    c.choices[0].finish_reason = 'content_filter'
    c.model = 'gpt-5-mini'

    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-5-mini', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    with pytest.raises(ContentFilterError, match=r"Content filter triggered. Finish reason: 'content_filter'"):
        await agent.run('hello')


async def test_openai_response_filter_with_partial_content(allow_model_requests: None):
    """Test that NO exception is raised if content is returned, even if finish_reason is content_filter."""
    c = completion_message(
        ChatCompletionMessage(content='Partial', role='assistant'),
    )
    c.choices[0].finish_reason = 'content_filter'

    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-5-mini', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    result = await agent.run('hello')
    assert result.output == 'Partial'


@pytest.mark.parametrize('model_type', ['chat', 'responses'])
@pytest.mark.vcr(ignore_hosts=['example.openai.azure.com'])
async def test_azure_prompt_filter_error_stream(
    allow_model_requests: None, model_type: Literal['chat', 'responses']
) -> None:
    """Azure rejects a filtered prompt with a 400 before a stream opens, which raises `ContentFilterError` as in `run()`."""
    error = {
        'code': 'content_filter',
        'message': 'The content was filtered.',
        'innererror': {
            'code': 'ResponsibleAIPolicyViolation',
            'content_filter_result': {'hate': {'filtered': True, 'severity': 'high'}},
        },
    }

    async with AsyncAzureOpenAI(
        api_version='2024-12-01-preview',
        azure_endpoint='https://example.openai.azure.com/',
        api_key='test',
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda request: httpx2.Response(400, json={'error': error}))
        ),
    ) as client:
        model_class = OpenAIChatModel if model_type == 'chat' else OpenAIResponsesModel
        agent = Agent(model_class('gpt-5-mini', provider=AzureProvider(openai_client=client)))

        with pytest.raises(
            ContentFilterError, match=r"Content filter triggered. Finish reason: 'content_filter'"
        ) as exc_info:
            # The error is raised while the stream is being opened, before an `async with` body would run.
            await agent.run_stream('bad prompt').__aenter__()

    assert exc_info.value.body is not None
    assert json.loads(exc_info.value.body)[0]['provider_details'] == {
        'finish_reason': 'content_filter',
        'content_filter_result': {'hate': {'filtered': True, 'severity': 'high'}},
    }


def test_azure_400_non_content_filter(allow_model_requests: None) -> None:
    """Test a 400 error from Azure that is NOT a content filter (different code)."""
    mock_client = MockOpenAI.create_mock(
        APIStatusError(
            'Bad Request',
            response=httpx2.Response(status_code=400, request=httpx2.Request('POST', 'https://example.com/v1')),
            body={'error': {'code': 'invalid_parameter', 'message': 'Invalid param.'}},
        )
    )
    m = OpenAIChatModel('gpt-5-mini', provider=AzureProvider(openai_client=cast(AsyncAzureOpenAI, mock_client)))
    agent = Agent(m)

    with pytest.raises(ModelHTTPError) as exc_info:
        agent.run_sync('hello')

    assert exc_info.value.status_code == 400


def test_azure_400_non_dict_body(allow_model_requests: None) -> None:
    """Test a 400 error from Azure where the body is not a dictionary."""
    mock_client = MockOpenAI.create_mock(
        APIStatusError(
            'Bad Request',
            response=httpx2.Response(status_code=400, request=httpx2.Request('POST', 'https://example.com/v1')),
            body='Raw string body',
        )
    )
    m = OpenAIChatModel('gpt-5-mini', provider=AzureProvider(openai_client=cast(AsyncAzureOpenAI, mock_client)))
    agent = Agent(m)

    with pytest.raises(ModelHTTPError) as exc_info:
        agent.run_sync('hello')

    assert exc_info.value.status_code == 400


def test_azure_400_malformed_error(allow_model_requests: None) -> None:
    """Test a 400 error from Azure where body matches dict but error structure is wrong."""
    mock_client = MockOpenAI.create_mock(
        APIStatusError(
            'Bad Request',
            response=httpx2.Response(status_code=400, request=httpx2.Request('POST', 'https://example.com/v1')),
            body={'something_else': 'foo'},  # No 'error' key
        )
    )
    m = OpenAIChatModel('gpt-5-mini', provider=AzureProvider(openai_client=cast(AsyncAzureOpenAI, mock_client)))
    agent = Agent(m)

    with pytest.raises(ModelHTTPError) as exc_info:
        agent.run_sync('hello')

    assert exc_info.value.status_code == 400


async def test_openai_chat_instructions_after_system_prompts(allow_model_requests: None):
    """Test that instructions are inserted after all system prompts in mapped messages."""
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='ok', role='assistant')))
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))

    messages: list[ModelRequest | ModelResponse] = [
        ModelRequest(
            parts=[
                SystemPromptPart(content='System prompt 1'),
                SystemPromptPart(content='System prompt 2'),
                UserPromptPart(content='Hello'),
            ],
        ),
    ]
    model_request_parameters = ModelRequestParameters(
        instruction_parts=[InstructionPart(content='Instructions content')],
    )

    openai_messages = await model._map_messages(messages, model_request_parameters)  # pyright: ignore[reportPrivateUsage]

    # Verify order: system1, system2, instructions, user
    assert len(openai_messages) == 4
    assert openai_messages == snapshot(
        [
            {'role': 'system', 'content': 'System prompt 1'},
            {'role': 'system', 'content': 'System prompt 2'},
            {'content': 'Instructions content', 'role': 'system'},
            {'role': 'user', 'content': 'Hello'},
        ]
    )


async def test_openai_chat_instructions_after_only_system_prompts(allow_model_requests: None):
    """Test that instructions are appended after a history made entirely of system prompts."""
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='ok', role='assistant')))
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))

    messages: list[ModelRequest | ModelResponse] = [
        ModelRequest(
            parts=[
                SystemPromptPart(content='System prompt 1'),
                SystemPromptPart(content='System prompt 2'),
            ],
        ),
    ]
    model_request_parameters = ModelRequestParameters(
        instruction_parts=[InstructionPart(content='Instructions content')],
    )

    openai_messages = await model._map_messages(messages, model_request_parameters)  # pyright: ignore[reportPrivateUsage]

    assert openai_messages == snapshot(
        [
            {'role': 'system', 'content': 'System prompt 1'},
            {'role': 'system', 'content': 'System prompt 2'},
            {'content': 'Instructions content', 'role': 'system'},
        ]
    )


async def test_openai_chat_instructions_with_no_mapped_messages(allow_model_requests: None):
    """Test that instructions are inserted even when there are no mapped messages yet."""
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='ok', role='assistant')))
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))

    messages: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[]),
    ]
    model_request_parameters = ModelRequestParameters(
        instruction_parts=[InstructionPart(content='Instructions content')],
    )

    openai_messages = await model._map_messages(messages, model_request_parameters)  # pyright: ignore[reportPrivateUsage]

    assert openai_messages == snapshot(
        [
            {'content': 'Instructions content', 'role': 'system'},
        ]
    )


async def test_openai_chat_instructions_do_not_split_tool_call_history(allow_model_requests: None):
    """Test that instructions are inserted before tool-call history when a later system prompt exists."""
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='ok', role='assistant')))
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))

    messages: list[ModelRequest | ModelResponse] = [
        ModelResponse(parts=[ToolCallPart(tool_name='my_tool', args='{}', tool_call_id='call_abc123')]),
        ModelRequest(parts=[ToolReturnPart(tool_name='my_tool', content='result', tool_call_id='call_abc123')]),
        ModelResponse(parts=[TextPart('Done.')]),
        ModelRequest(parts=[UserPromptPart(content='Next question?')]),
        ModelResponse(parts=[TextPart('Answer.')]),
        ModelRequest(parts=[SystemPromptPart(content='CONVERSATION SUMMARY:\n...')]),
        ModelRequest(
            parts=[UserPromptPart(content='New user message')],
        ),
    ]
    model_request_parameters = ModelRequestParameters(
        instruction_parts=[InstructionPart(content='You are a helpful assistant.')],
    )

    openai_messages = await model._map_messages(messages, model_request_parameters)  # pyright: ignore[reportPrivateUsage]

    assert [message['role'] for message in openai_messages] == [
        'system',
        'assistant',
        'tool',
        'assistant',
        'user',
        'assistant',
        'system',
        'user',
    ]
    assistant_message = cast(chat.ChatCompletionAssistantMessageParam, openai_messages[1])
    tool_message = cast(dict[str, Any], openai_messages[2])
    tool_calls = assistant_message.get('tool_calls')
    assert tool_calls is not None
    first_tool_call = cast(dict[str, Any], next(iter(tool_calls)))
    assert openai_messages[0] == {'role': 'system', 'content': 'You are a helpful assistant.'}
    assert first_tool_call['id'] == 'call_abc123'
    assert tool_message['tool_call_id'] == 'call_abc123'
    assert openai_messages[6] == {'role': 'system', 'content': 'CONVERSATION SUMMARY:\n...'}


async def test_openai_chat_instructions_with_developer_role(allow_model_requests: None):
    """Test that instruction parts use the developer role when configured."""
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='ok', role='assistant')))
    model = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(openai_client=mock_client),
        profile=OpenAIModelProfile(openai_system_prompt_role='developer'),
    )

    messages: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content='Hello')]),
    ]
    model_request_parameters = ModelRequestParameters(
        instruction_parts=[InstructionPart(content='Be helpful')],
    )

    openai_messages = await model._map_messages(messages, model_request_parameters)  # pyright: ignore[reportPrivateUsage]
    assert openai_messages == snapshot(
        [
            {'role': 'developer', 'content': 'Be helpful'},
            {'role': 'user', 'content': 'Hello'},
        ]
    )


async def test_openai_chat_instructions_with_user_role(allow_model_requests: None):
    """Test that instruction parts use the user role when configured (e.g. o1-mini)."""
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='ok', role='assistant')))
    model = OpenAIChatModel(
        'o1-mini',
        provider=OpenAIProvider(openai_client=mock_client),
        profile=OpenAIModelProfile(openai_system_prompt_role='user'),
    )

    messages: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content='Hello')]),
    ]
    model_request_parameters = ModelRequestParameters(
        instruction_parts=[InstructionPart(content='Be helpful')],
    )

    openai_messages = await model._map_messages(messages, model_request_parameters)  # pyright: ignore[reportPrivateUsage]
    # When role is 'user', instruction parts are inserted after all leading 'user' messages
    assert openai_messages == snapshot(
        [
            {'role': 'user', 'content': 'Hello'},
            {'role': 'user', 'content': 'Be helpful'},
        ]
    )


async def test_openai_chat_instructions_fallback_with_tool_return(allow_model_requests: None):
    """When the last ModelRequest has only tool-return parts, instructions from the previous request are used."""
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='ok', role='assistant')))
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))

    messages: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content='Hello')], instructions='Be helpful.'),
        ModelResponse(parts=[ToolCallPart(tool_name='my_tool', args='{}', tool_call_id='call_1')]),
        ModelRequest(parts=[ToolReturnPart(tool_name='my_tool', content='result', tool_call_id='call_1')]),
    ]

    # No instruction_parts on MRP — model should fall back to message history
    openai_messages = await model._map_messages(messages, ModelRequestParameters())  # pyright: ignore[reportPrivateUsage]

    # Instructions from the first request should appear as a system message
    assert openai_messages[0] == snapshot({'content': 'Be helpful.', 'role': 'system'})


def test_openai_chat_audio_default_base64(allow_model_requests: None):
    c = completion_message(ChatCompletionMessage(content='success', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    model = OpenAIChatModel('gpt-4o-audio-preview', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(model)

    # BinaryContent
    audio_data = b'fake_audio_data'
    binary_audio = BinaryContent(audio_data, media_type='audio/wav')

    agent.run_sync(['Process this audio', binary_audio])

    request_kwargs = get_mock_chat_completion_kwargs(mock_client)
    messages = request_kwargs[0]['messages']
    user_message = messages[0]

    # Find the input_audio part
    audio_part = next(part for part in user_message['content'] if part['type'] == 'input_audio')

    # Expect raw base64
    expected_data = base64.b64encode(audio_data).decode('utf-8')
    assert audio_part['input_audio']['data'] == expected_data
    assert audio_part['input_audio']['format'] == 'wav'


def test_openai_chat_audio_uri_encoding(allow_model_requests: None):
    c = completion_message(ChatCompletionMessage(content='success', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)

    # Set profile to use URI encoding
    profile = OpenAIModelProfile(openai_chat_audio_input_encoding='uri')
    model = OpenAIChatModel('gpt-4o-audio-preview', provider=OpenAIProvider(openai_client=mock_client), profile=profile)
    agent = Agent(model)

    # BinaryContent
    audio_data = b'fake_audio_data'
    binary_audio = BinaryContent(audio_data, media_type='audio/wav')

    agent.run_sync(['Process this audio', binary_audio])

    request_kwargs = get_mock_chat_completion_kwargs(mock_client)
    messages = request_kwargs[0]['messages']
    user_message = messages[0]

    # Find the input_audio part
    audio_part = next(part for part in user_message['content'] if part['type'] == 'input_audio')

    # Expect Data URI
    expected_data = f'data:audio/wav;base64,{base64.b64encode(audio_data).decode("utf-8")}'
    assert audio_part['input_audio']['data'] == expected_data
    assert audio_part['input_audio']['format'] == 'wav'


async def test_openai_chat_audio_url_default_base64(allow_model_requests: None):
    c = completion_message(ChatCompletionMessage(content='success', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    model = OpenAIChatModel('gpt-4o-audio-preview', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(model)

    audio_url = AudioUrl('https://example.com/audio.mp3')

    # Mock _download_item to return base64 data
    fake_base64_data = base64.b64encode(b'fake_downloaded_audio').decode('utf-8')

    with patch('pydantic_ai.models.openai._chat_model._download_item') as mock_download:
        mock_download.return_value = {'data': fake_base64_data, 'data_type': 'mp3'}

        await agent.run(['Process this audio url', audio_url])

    request_kwargs = get_mock_chat_completion_kwargs(mock_client)
    messages = request_kwargs[0]['messages']
    user_message = messages[0]

    # Find the input_audio part
    audio_part = next(part for part in user_message['content'] if part['type'] == 'input_audio')

    # Expect raw base64 (which is what _download_item returns in this mock)
    assert audio_part['input_audio']['data'] == fake_base64_data
    assert audio_part['input_audio']['format'] == 'mp3'


async def test_openai_chat_audio_url_uri_encoding(allow_model_requests: None):
    c = completion_message(ChatCompletionMessage(content='success', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)

    # Set profile to use URI encoding
    profile = OpenAIModelProfile(openai_chat_audio_input_encoding='uri')
    model = OpenAIChatModel('gpt-4o-audio-preview', provider=OpenAIProvider(openai_client=mock_client), profile=profile)
    agent = Agent(model)

    audio_url = AudioUrl('https://example.com/audio.mp3')

    # Mock _download_item to return Data URI (since we're calling with data_format='base64_uri')
    fake_base64_data = base64.b64encode(b'fake_downloaded_audio').decode('utf-8')
    data_uri = f'data:audio/mpeg;base64,{fake_base64_data}'

    with patch('pydantic_ai.models.openai._chat_model._download_item') as mock_download:
        mock_download.return_value = {'data': data_uri, 'data_type': 'mp3'}

        await agent.run(['Process this audio url', audio_url])

    request_kwargs = get_mock_chat_completion_kwargs(mock_client)
    messages = request_kwargs[0]['messages']
    user_message = messages[0]

    # Find the input_audio part
    audio_part = next(part for part in user_message['content'] if part['type'] == 'input_audio')

    # Expect Data URI with correct MIME type for mp3
    assert audio_part['input_audio']['data'] == data_uri
    assert audio_part['input_audio']['format'] == 'mp3'


async def test_openai_tool_choice_required_unsupported_raises_error(allow_model_requests: None):
    """OpenAI's `support_openai_tool_forcing` raises when the model profile disables tool forcing.

    Goes via `direct.model_request` so the agent-level baseline validator is bypassed and
    we actually exercise the OpenAI-specific error path.
    """
    c = completion_message(ChatCompletionMessage(content='result', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)

    profile = OpenAIModelProfile(supports_forced_tool_choice=False)
    model = OpenAIChatModel('custom-model', provider=OpenAIProvider(openai_client=mock_client), profile=profile)

    tool_def = ToolDefinition(name='get_weather', parameters_json_schema={'type': 'object', 'properties': {}})
    mrp = ModelRequestParameters(function_tools=[tool_def], allow_text_output=True)

    settings: ModelSettings = {'tool_choice': 'required'}
    with pytest.raises(
        UserError,
        match=re.escape("tool_choice='required' is not supported by model 'custom-model'"),
    ):
        await direct_model_request(
            model,
            [ModelRequest(parts=[UserPromptPart(content='What is the weather?')])],
            model_settings=settings,
            model_request_parameters=mrp,
        )


async def test_openai_chat_tool_choice_list_unsupported_raises_error(allow_model_requests: None):
    """tuple-resolved forcing (e.g. `tool_choice=['x']` with extra tools) must also be checked against `support_openai_tool_forcing`.

    Regression for https://github.com/pydantic/pydantic-ai/pull/3611#discussion_r3127128012 — the tuple
    branch in `_get_tool_choice` previously sent the forced tool choice without consulting the model
    profile, which would push an unsupported parameter to the API for models that have
    `supports_forced_tool_choice=False`. Registers two tools so `resolve_tool_choice` returns
    `('required', {chosen})` rather than collapsing to scalar `'required'`.
    """
    c = completion_message(ChatCompletionMessage(content='result', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)

    profile = OpenAIModelProfile(supports_forced_tool_choice=False)
    model = OpenAIChatModel('custom-model', provider=OpenAIProvider(openai_client=mock_client), profile=profile)

    tools = [
        ToolDefinition(name='get_weather', parameters_json_schema={'type': 'object', 'properties': {}}),
        ToolDefinition(name='get_time', parameters_json_schema={'type': 'object', 'properties': {}}),
    ]
    mrp = ModelRequestParameters(function_tools=tools, allow_text_output=True)

    settings: ModelSettings = {'tool_choice': ['get_weather']}
    with pytest.raises(
        UserError,
        match=re.escape("tool_choice=['get_weather'] is not supported by model 'custom-model'"),
    ):
        await direct_model_request(
            model,
            [ModelRequest(parts=[UserPromptPart(content='What is the weather?')])],
            model_settings=settings,
            model_request_parameters=mrp,
        )


def test_transformer_adds_properties_to_object_schemas():
    """OpenAI drops object schemas without a 'properties' key. The transformer must add it."""

    schema = {'type': 'object', 'additionalProperties': {'type': 'string'}}
    result = OpenAIJsonSchemaTransformer(schema, strict=None).walk()

    assert result['properties'] == {}


@pytest.mark.parametrize(
    'array_schema',
    [
        pytest.param({'type': 'array', 'items': {}}, id='empty-items'),
        pytest.param({'type': 'array'}, id='missing-items'),
        pytest.param({'type': 'array', 'items': True}, id='boolean-items'),
        pytest.param({'type': 'array', 'items': {'description': 'values'}}, id='metadata-only-items'),
    ],
)
def test_transformer_untyped_array_not_strict_compatible(array_schema: dict[str, Any]):
    """An untyped array isn't strict-compatible.

    This covers a bare `list` (`items: {}`), no `items` key at all, a boolean `items: true`
    (JSON Schema shape for `list[Any]`), and a metadata-only `items` node with no type-bearing
    keyword. OpenAI strict mode requires the `items` schema to have a `type`, so with `strict=None`
    we must infer that the schema can't be sent in strict mode.
    See https://github.com/pydantic/pydantic-ai/issues/4425
    """
    schema: dict[str, Any] = {
        'type': 'object',
        'properties': {'items': array_schema},
        'required': ['items'],
    }
    transformer = OpenAIJsonSchemaTransformer(schema, strict=None)
    transformer.walk()
    assert transformer.is_strict_compatible is False


@pytest.mark.parametrize(
    'items_schema',
    [
        pytest.param({'type': 'string'}, id='type'),
        pytest.param({'$ref': '#/$defs/Foo'}, id='ref'),
        pytest.param({'anyOf': [{'type': 'string'}, {'type': 'integer'}]}, id='anyOf'),
    ],
)
def test_transformer_typed_array_strict_compatible(items_schema: dict[str, Any]):
    """An array whose `items` carries a type-bearing keyword stays strict-compatible."""
    schema: dict[str, Any] = {
        'type': 'object',
        'properties': {'values': {'type': 'array', 'items': items_schema}},
        'required': ['values'],
        '$defs': {'Foo': {'type': 'object', 'properties': {'x': {'type': 'string'}}, 'required': ['x']}},
    }
    transformer = OpenAIJsonSchemaTransformer(schema, strict=None)
    transformer.walk()
    assert transformer.is_strict_compatible is True


def test_transformer_untyped_array_explicit_strict_raises():
    """With `strict=True` explicitly requested, an untyped array can't be repaired, so we raise a
    clear error instead of letting OpenAI reject the request with an opaque 400."""
    schema: dict[str, Any] = {
        'type': 'object',
        'properties': {'items': {'type': 'array', 'items': {}}},
        'required': ['items'],
    }
    with pytest.raises(UserError, match='OpenAI strict mode requires array items to have a type'):
        OpenAIJsonSchemaTransformer(schema, strict=True).walk()


@asynccontextmanager
async def _capturing_strict_model() -> AsyncGenerator[tuple[OpenAIChatModel, list[bytes]]]:
    """An `OpenAIChatModel` that records request bodies, so tests can inspect the tool schemas sent."""
    request_bodies: list[bytes] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        request_bodies.append(request.content)
        return httpx2.Response(
            200,
            json=completion_message(ChatCompletionMessage(content='Done.', role='assistant')).model_dump(mode='json'),
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        yield (
            OpenAIChatModel(
                'gpt-4o',
                provider=OpenAIProvider(base_url='https://gateway.example/v1', api_key='test', http_client=client),
            ),
            request_bodies,
        )


def _sent_tool_function(request_bodies: list[bytes], name: str) -> dict[str, JsonValue]:
    body = TypeAdapter(dict[str, JsonValue]).validate_json(request_bodies[0])
    tools = cast(list[dict[str, JsonValue]], body['tools'])
    (tool,) = (tool for tool in tools if cast(dict[str, JsonValue], tool['function'])['name'] == name)
    return cast(dict[str, JsonValue], tool['function'])


@pytest.mark.parametrize(
    'property_schema',
    [
        pytest.param({}, id='empty'),
        pytest.param(True, id='boolean'),
        pytest.param({'description': 'anything'}, id='metadata-only'),
    ],
)
def test_untyped_property_not_strict_compatible(property_schema: Any):
    """An object property without a type-bearing keyword isn't strict-compatible.

    A bare `Any` produces `{}`, a boolean node is untyped, and a metadata-only node like
    `{'description': ...}` has no type either. OpenAI strict mode rejects all of them, so with
    `strict=None` we must infer the schema can't be sent in strict mode.
    """
    schema: dict[str, Any] = {
        'type': 'object',
        'properties': {'value': property_schema},
        'required': ['value'],
    }
    transformer = OpenAIJsonSchemaTransformer(schema, strict=None)
    transformer.walk()
    assert transformer.is_strict_compatible is False


def test_untyped_property_explicit_strict_raises():
    """With `strict=True`, an untyped property can't be repaired, so we raise instead of letting OpenAI 400."""
    schema: dict[str, Any] = {
        'type': 'object',
        'properties': {'value': {}},
        'required': ['value'],
    }
    with pytest.raises(UserError, match="OpenAI strict mode requires property 'value' to have a type"):
        OpenAIJsonSchemaTransformer(schema, strict=True).walk()


@pytest.mark.parametrize(
    'property_schema',
    [
        pytest.param({'type': 'string'}, id='type'),
        pytest.param({'$ref': '#/$defs/Foo'}, id='ref'),
        pytest.param({'anyOf': [{'type': 'string'}, {'type': 'integer'}]}, id='anyOf'),
        pytest.param({'enum': ['a', 'b']}, id='enum'),
    ],
)
def test_transformer_typed_property_strict_compatible(property_schema: dict[str, Any]):
    """A property whose schema carries a type-bearing keyword stays strict-compatible."""
    schema: dict[str, Any] = {
        'type': 'object',
        'properties': {'value': property_schema},
        'required': ['value'],
        '$defs': {'Foo': {'type': 'object', 'properties': {'x': {'type': 'string'}}, 'required': ['x']}},
    }
    transformer = OpenAIJsonSchemaTransformer(schema, strict=None)
    transformer.walk()
    assert transformer.is_strict_compatible is True


class _AnyFieldPayload(BaseModel):
    value: Any


@pytest.mark.vcr(ignore_hosts=['gateway.example'])
async def test_model_parameter_untyped_field_not_strict_compatible(allow_model_requests: None):
    """A tool taking a model with an `Any` field sends the tool with strict mode disabled."""
    async with _capturing_strict_model() as (model, request_bodies):
        agent = Agent(model)

        @agent.tool_plain
        def echo(payload: _AnyFieldPayload) -> str:
            return 'ok'  # pragma: no cover

        await agent.run('Hello')

    function = _sent_tool_function(request_bodies, 'echo')
    assert 'strict' not in function
    parameters = cast(dict[str, JsonValue], function['parameters'])
    properties = cast(dict[str, JsonValue], parameters['properties'])
    # A single model argument is flattened into the tool's own properties.
    assert properties['value'] == {}
    assert parameters.get('additionalProperties') is False


@pytest.mark.vcr(ignore_hosts=['gateway.example'])
async def test_typed_property_stays_strict_compatible(allow_model_requests: None):
    """A tool whose argument has a type still sends `strict: true`."""
    async with _capturing_strict_model() as (model, request_bodies):
        agent = Agent(model)

        @agent.tool_plain
        def echo(value: str) -> str:
            return 'ok'  # pragma: no cover

        await agent.run('Hello')

    function = _sent_tool_function(request_bodies, 'echo')
    assert function['strict'] is True
    parameters = cast(dict[str, JsonValue], function['parameters'])
    properties = cast(dict[str, JsonValue], parameters['properties'])
    assert properties['value'] == {'type': 'string'}


@pytest.mark.vcr(ignore_hosts=['gateway.example'])
async def test_array_items_not_strict_compatible(allow_model_requests: None):
    """A tool taking `list[Any]` still sends the tool with strict mode disabled."""
    async with _capturing_strict_model() as (model, request_bodies):
        agent = Agent(model)

        @agent.tool_plain
        def echo(values: list[Any]) -> str:
            return 'ok'  # pragma: no cover

        await agent.run('Hello')

    function = _sent_tool_function(request_bodies, 'echo')
    assert 'strict' not in function


_PREFIX_ITEMS_SCHEMAS = [
    pytest.param(
        {
            'type': 'array',
            'prefixItems': [{'type': 'integer'}, {'type': 'integer'}],
            'minItems': 2,
            'maxItems': 2,
        },
        id='homogeneous',
    ),
    pytest.param(
        {
            'type': 'array',
            'prefixItems': [{'type': 'integer'}, {'type': 'string'}],
            'minItems': 2,
            'maxItems': 2,
        },
        id='heterogeneous',
    ),
    pytest.param(
        {'type': 'array', 'prefixItems': [{'type': 'integer'}, {'type': 'integer'}]},
        id='no-length-bounds',
    ),
    pytest.param(
        {'type': 'array', 'prefixItems': [{'type': 'integer'}], 'minItems': 1, 'maxItems': 1},
        id='single-item-tuple',
    ),
    pytest.param(
        {'type': 'array', 'prefixItems': [{'type': 'integer'}], 'items': {'type': 'string'}},
        id='typed-items-alongside',
    ),
]


@pytest.mark.parametrize('array_schema', _PREFIX_ITEMS_SCHEMAS)
@pytest.mark.parametrize('strict', [None, True, False], ids=['inferred', 'explicit-true', 'explicit-false'])
def test_transformer_preserves_prefix_items_for_shared_profiles(array_schema: dict[str, Any], strict: bool | None):
    """The shared transformer leaves tuple schemas unchanged for profiles that do not add tuple handling."""
    schema: dict[str, Any] = {
        'type': 'object',
        'properties': {'value': array_schema},
        'required': ['value'],
    }
    transformer = OpenAIJsonSchemaTransformer(schema, strict=strict)
    result = transformer.walk()

    assert result['properties']['value'] == array_schema
    assert transformer.is_strict_compatible is True


def chunk_with_usage(
    delta: list[ChoiceDelta],
    finish_reason: FinishReason | None = None,
    completion_tokens: int = 1,
    prompt_tokens: int = 2,
    total_tokens: int = 3,
) -> chat.ChatCompletionChunk:
    """Create a chunk with configurable usage stats for testing continuous_usage_stats."""
    return chat.ChatCompletionChunk(
        id='123',
        choices=[
            ChunkChoice(index=index, delta=delta, finish_reason=finish_reason) for index, delta in enumerate(delta)
        ],
        created=1704067200,  # 2024-01-01
        model='gpt-4o-123',
        object='chat.completion.chunk',
        usage=CompletionUsage(
            completion_tokens=completion_tokens, prompt_tokens=prompt_tokens, total_tokens=total_tokens
        ),
    )


@pytest.mark.parametrize('omit_final_usage', [False, True])
async def test_stream_with_continuous_usage_stats(allow_model_requests: None, omit_final_usage: bool):
    """Continuous usage replaces earlier cumulative counts and survives missing-usage chunks.

    The usage-less intermediate and optional terminal chunks must preserve the most recent cumulative usage.
    """
    final_chunk = chunk_with_usage([], finish_reason='stop', completion_tokens=15, prompt_tokens=10, total_tokens=25)
    if omit_final_usage:
        final_chunk.usage = None
    intermediate_chunk = chunk([ChoiceDelta(content=' more')])
    intermediate_chunk.usage = None
    stream: list[chat.ChatCompletionChunk] = [
        chunk_with_usage(
            [ChoiceDelta(content='hello ', role='assistant')],
            completion_tokens=5,
            prompt_tokens=10,
            total_tokens=15,
        ),
        chunk_with_usage([ChoiceDelta(content='world')], completion_tokens=10, prompt_tokens=10, total_tokens=20),
        chunk_with_usage([ChoiceDelta(content='!')], completion_tokens=15, prompt_tokens=10, total_tokens=25),
        intermediate_chunk,
        final_chunk,
    ]
    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    settings: OpenAIChatModelSettings = {'openai_continuous_usage_stats': True}
    async with agent.run_stream('', model_settings=settings) as result:
        # Verify usage is updated at each step via stream_response
        usage_at_each_step: list[RequestUsage] = []
        async for response in result.stream_response(debounce_by=None):
            usage_at_each_step.append(response.usage)

        # Usage-bearing chunks replace earlier cumulative counts; usage-less chunks preserve the latest count.
        assert usage_at_each_step == snapshot(
            [
                RequestUsage(input_tokens=10, output_tokens=5),
                RequestUsage(input_tokens=10, output_tokens=10),
                RequestUsage(input_tokens=10, output_tokens=15),
                RequestUsage(input_tokens=10, output_tokens=15),
                RequestUsage(input_tokens=10, output_tokens=15),
                RequestUsage(input_tokens=10, output_tokens=15),
            ]
        )

    assert result.usage == snapshot(RunUsage(requests=1, input_tokens=10, output_tokens=15))


async def test_openai_chat_refusal_non_streaming(allow_model_requests: None):
    """Test that a refusal field on ChatCompletionMessage triggers ContentFilterError."""
    c = completion_message(
        ChatCompletionMessage(content=None, refusal="I'm sorry, I can't help with that.", role='assistant'),
    )
    c.model = 'gpt-4o'

    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    with pytest.raises(
        ContentFilterError,
        match=re.escape('Content filter triggered. Refusal: "I\'m sorry, I can\'t help with that."'),
    ) as exc_info:
        await agent.run('harmful prompt')

    assert exc_info.value.body is not None
    body_json = json.loads(exc_info.value.body)
    response_msg = body_json[0]
    assert response_msg['parts'] == []
    assert response_msg['finish_reason'] == 'content_filter'
    assert response_msg['provider_details']['refusal'] == "I'm sorry, I can't help with that."


async def test_openai_chat_refusal_streaming(allow_model_requests: None):
    """Test that refusal deltas in streaming trigger ContentFilterError."""
    stream = [
        chunk([ChoiceDelta(refusal="I'm sorry, ", role='assistant')]),
        chunk([ChoiceDelta(refusal="I can't help with that.")]),
        chunk([ChoiceDelta()], finish_reason='stop'),
    ]
    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    with pytest.raises(ContentFilterError, match='Content filter triggered') as exc_info:
        async with agent.run_stream('harmful prompt'):
            pass

    assert exc_info.value.body is not None
    body_json = json.loads(exc_info.value.body)
    response_msg = body_json[0]
    assert response_msg['parts'] == []
    assert response_msg['finish_reason'] == 'content_filter'
    assert response_msg['provider_details']['refusal'] == "I'm sorry, I can't help with that."


async def test_openai_chat_refusal_falls_back_with_model_fallback(allow_model_requests: None):
    """`ModelFallback` falls back by default when the model refuses, and records the refused attempt."""
    c = completion_message(
        ChatCompletionMessage(content=None, refusal="I'm sorry, I can't help with that.", role='assistant'),
    )
    c.model = 'gpt-4o'
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=MockOpenAI.create_mock(c)))
    backup = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('from backup')]), model_name='backup')
    agent = Agent(m, capabilities=[ModelFallback(backup)])

    result = await agent.run('harmful prompt')

    assert result.output == 'from backup'
    assert [(a.model_name, a.outcome) for a in result.response.failed_attempts or []] == [('gpt-4o', 'rejected')]


@pytest.mark.parametrize('stream', [False, True])
async def test_openai_chat_cut_off_response_with_model_fallback(
    allow_model_requests: None, openai_api_key: str, stream: bool
):
    """`ModelFallback` falls back by default when a response reaches `max_tokens`; a streamed one is accepted as is."""
    m = OpenAIChatModel('gpt-4.1-mini', provider=OpenAIProvider(api_key=openai_api_key))
    backup = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('from backup')]), model_name='backup')
    agent = Agent(m, capabilities=[ModelFallback(backup)], model_settings=ModelSettings(max_tokens=5))
    prompt = 'Describe the history of Paris in three paragraphs.'

    if stream:
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            async with agent.run_stream(prompt) as result:
                output = await result.get_output()
        assert output == snapshot('Paris, the capital of')
        assert result.response.finish_reason == 'length'
    else:
        result = await agent.run(prompt)
        assert result.output == 'from backup'
        assert [(a.model_name, a.outcome) for a in result.response.failed_attempts or []] == [
            ('gpt-4.1-mini-2025-04-14', 'rejected')
        ]


async def test_openai_chat_streamed_refusal_with_model_fallback(allow_model_requests: None):
    """A streamed refusal is only known once it has been streamed, so it's accepted, without a warning."""
    stream = [
        chunk([ChoiceDelta(refusal="I'm sorry, ", role='assistant')]),
        chunk([ChoiceDelta(refusal="I can't help with that.")]),
        chunk([ChoiceDelta()], finish_reason='stop'),
    ]
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=MockOpenAI.create_mock_stream(stream)))
    backup = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('from backup')]), model_name='backup')
    agent = Agent(m, capabilities=[ModelFallback(backup)])

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(ContentFilterError, match='Content filter triggered'):
            async with agent.run_stream('harmful prompt'):
                pass


async def test_stream_cancel(allow_model_requests: None):
    stream = [text_chunk('hello '), text_chunk('world'), chunk([])]
    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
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
                usage=RequestUsage(input_tokens=2, output_tokens=1),
                model_name='gpt-4o-123',
                model_id='openai:gpt-4o',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1',
                canonical_system='openai',
                provider_details={'timestamp': IsDatetime()},
                provider_response_id='123',
                run_id=IsStr(),
                conversation_id=IsStr(),
                state='interrupted',
            ),
        ]
    )


async def test_extra_headers_not_mutated(allow_model_requests: None):
    """A user-supplied `extra_headers` dict is not mutated in place by the User-Agent setdefault.

    `merge_model_settings` is a shallow merge, so the dict the model receives can be the very
    object the caller passed to `Agent(..., model_settings=...)`. No-network: the assertion is
    on whether the caller's object gained a `User-Agent` key, which a cassette matcher wouldn't pin.
    """
    c = completion_message(ChatCompletionMessage(content='world', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    user_headers = {'X-Custom': 'value'}
    agent = Agent(m, model_settings=ModelSettings(extra_headers=user_headers))

    await agent.run('hello')

    # The caller's dict is unchanged: no User-Agent leaked into it.
    assert user_headers == {'X-Custom': 'value'}
    # But the User-Agent did reach the wire.
    assert get_mock_chat_completion_kwargs(mock_client)[0]['extra_headers'] == {
        'X-Custom': 'value',
        'User-Agent': IsStr(regex=r'pydantic-ai/.*'),
    }


async def test_openai_malformed_tool_args_degraded_on_the_wire(allow_model_requests: None):
    """Malformed tool-call args are sent to the Chat Completions API as the `INVALID_JSON` wrapper.

    Regression test for https://github.com/pydantic/pydantic-ai/issues/7042.

    OpenAI itself treats `arguments` as a free-form string, but an OpenAI-compatible gateway
    (e.g. OpenRouter) fronting an object-typed backend rejects the whole request with
    `tool_use.input: Input should be a valid dictionary`. Since the malformed part stays in the
    history, every subsequent request replays it and the run can never recover — including the
    retry the malformed args themselves triggered.

    No cassette: OpenAI accepts anything in `arguments`, so a live recording can't exercise the
    rejection — the party that rejects is a gateway we have no way to record against. The assertion
    is therefore on the outbound request body.
    """
    bad_args = '{"query": "bad query", "file_ids":[4556]</parameter>\n<parameter name="limit": 8}'

    c = completion_message(ChatCompletionMessage(content='Here is the corrected result.', role='assistant'))
    mock_client = MockOpenAI.create_mock(c)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    result = await agent.run(
        'Please fix the tool call and try again.',
        message_history=[
            ModelResponse(
                parts=[ToolCallPart(tool_name='search_knowledge', tool_call_id='call_123', args=bad_args)],
                timestamp=datetime(2025, 1, 1, tzinfo=UTC),
            ),
            ModelRequest(
                parts=[
                    legacy_retry_prompt_part(
                        tool_name='search_knowledge',
                        tool_call_id='call_123',
                        content='Invalid JSON: expected `,` or `}` at line 1 column 99',
                    )
                ]
            ),
        ],
    )
    assert result.output == 'Here is the corrected result.'

    # The raw malformed string never reaches the wire; the degraded object does.
    assistant_message = get_mock_chat_completion_kwargs(mock_client)[0]['messages'][0]
    assert assistant_message == snapshot(
        {
            'role': 'assistant',
            'content': None,
            'tool_calls': [
                {
                    'id': 'call_123',
                    'type': 'function',
                    'function': {
                        'name': 'search_knowledge',
                        'arguments': """\
{"INVALID_JSON":"{\\"query\\": \\"bad query\\", \\"file_ids\\":[4556]</parameter>\\n<parameter name=\\"limit\\": 8}"}\
""",
                    },
                }
            ],
        }
    )
    assert json.loads(assistant_message['tool_calls'][0]['function']['arguments']) == {INVALID_JSON_KEY: bad_args}


@pytest.mark.subprocess(reason='asserts what a fresh interpreter has imported after model construction')
def test_model_construction_preloads_lazy_dependencies():
    """Constructing a model resolves the deferred imports that stalled the first request's event loop (#7405).

    No cassette, and a subprocess: import state is process-global and the rest of the suite has
    already imported these modules, so only a fresh interpreter can observe what construction triggers.
    """
    script = textwrap.dedent(
        """
        import sys

        from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
        from pydantic_ai.providers.openai import OpenAIProvider

        assert 'openai.resources.chat.completions' not in sys.modules, 'chat resources loaded too early'
        assert 'genai_prices.data' not in sys.modules, 'pricing data loaded too early'

        OpenAIChatModel('gpt-5', provider=OpenAIProvider(api_key='test'))
        assert 'openai.resources.chat.completions' in sys.modules, 'chat resources not preloaded'
        assert 'genai_prices.data' in sys.modules, 'pricing data not preloaded'

        OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(api_key='test'))
        assert 'openai.resources.responses' in sys.modules, 'responses resources not preloaded'
        """
    )
    env = {key: value for key, value in os.environ.items() if not key.startswith('COVERAGE_')}
    process = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=120, env=env)
    assert process.returncode == 0, f'lazy-dependency preload check failed:\n{process.stderr}'


# Opted in, and the cassette was recorded with the described options in the request, so the recording only
# matches what the code sends while the enum keeps opting in.
class TicketPriority(UseEnumMemberDocstrings, str, Enum):  # noqa: UP042
    """How urgent the ticket is."""

    low = 'low'
    """Can wait a week."""
    high = 'high'
    """Needs attention today."""


@pytest.mark.vcr()
async def test_openai_enum_member_docstrings_reach_the_wire(
    allow_model_requests: None, openai_api_key: str, request_capture: RequestCapture
):
    """A documented enum goes to OpenAI as `anyOf` of `const`s with descriptions, and the model calls with one."""
    provider = OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
    agent = Agent(
        OpenAIResponsesModel('gpt-5.6-luna', provider=provider), instructions='Set the priority of the ticket.'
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
    body = request_capture.body('/responses')
    assert cast(list[dict[str, Any]], body['tools'])[0]['parameters'] == snapshot(
        {
            'additionalProperties': False,
            'properties': {'priority': {'$ref': '#/$defs/TicketPriority'}},
            'required': ['priority'],
            'type': 'object',
            '$defs': {
                'TicketPriority': {
                    'anyOf': [
                        {'const': 'low', 'description': 'Can wait a week.'},
                        {'const': 'high', 'description': 'Needs attention today.'},
                    ],
                    'description': 'How urgent the ticket is.',
                    'type': 'string',
                }
            },
        }
    )


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize(
    ('stream', 'content', 'content_type', 'cause'),
    [
        pytest.param(False, b'   ', 'application/json', json.JSONDecodeError, id='response'),
        pytest.param(False, b'{"a":"\xe2\x82', 'application/json', UnicodeDecodeError, id='non-utf8'),
        pytest.param(
            True,
            b'data: {"id":"1","object":"chat.completion.chunk","created":0,"model":"gpt-4o",'
            b'"choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}\n\n'
            b'data: {not json\n\n',
            'text/event-stream',
            json.JSONDecodeError,
            id='stream',
        ),
    ],
)
async def test_non_json_response_body_raises_model_api_error(
    allow_model_requests: None, stream: bool, content: bytes, content_type: str, cause: type[ValueError]
) -> None:
    """A 200 response body, or a streamed chunk, that can't be decoded as JSON surfaces as `ModelAPIError`, not the raw decode error.

    A mock transport stands in for a cassette because no real provider returns such a body on demand.
    https://github.com/pydantic/pydantic-ai/issues/8843
    """

    async def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=content, headers={'content-type': content_type})

    async with AsyncOpenAI(
        api_key='test',
        base_url='https://api.openai.com/v1',
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    ) as openai_client:
        model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model)

        with pytest.raises(ModelAPIError) as exc_info:
            if stream:
                async with agent.run_stream('Hello') as result:
                    await result.get_output()
            else:
                await agent.run('Hello')

    assert isinstance(exc_info.value.__cause__, cause)
    assert exc_info.value.message.startswith('Failed to decode response as JSON')
