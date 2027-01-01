from __future__ import annotations as _annotations

import json
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from functools import cached_property
from typing import Any, Literal, cast
from unittest.mock import AsyncMock, Mock, call, patch

import httpx
import pytest

from pydantic_ai import (
    Agent,
    AudioUrl,
    BinaryContent,
    CachePoint,
    DocumentUrl,
    ImageUrl,
    ModelAPIError,
    ModelConnectionError,
    ModelEmptyResponseError,
    ModelMessage,
    ModelOverloadedError,
    ModelRequest,
    ModelResponse,
    ModelRetry,
    ModelTimeoutError,
    RetryFeedbackPart,
    RetryInfo,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    TransportPhase,
    UploadedFile,
    UserPromptPart,
    VideoUrl,
)
from pydantic_ai.exceptions import ModelFeatureUnsupportedError, ModelHTTPError
from pydantic_ai.messages import PartDeltaEvent, PartStartEvent, ThinkingPartDelta
from pydantic_ai.models import ModelRequestParameters, ToolDefinition
from pydantic_ai.result import RunUsage
from pydantic_ai.run import AgentRunResult, AgentRunResultEvent
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RequestUsage

from .._inline_snapshot import snapshot
from ..conftest import IsDatetime, IsInstance, IsNow, IsStr, message, raise_if_exception, try_import
from .mock_async_stream import MockAsyncStream

with try_import() as imports_successful:
    import huggingface_hub.utils._http
    from huggingface_hub import (
        AsyncInferenceClient,
        ChatCompletionInputMessage,
        ChatCompletionOutput,
        ChatCompletionOutputComplete,
        ChatCompletionOutputFunctionDefinition,
        ChatCompletionOutputLogprobs,
        ChatCompletionOutputMessage,
        ChatCompletionOutputToolCall,
        ChatCompletionOutputUsage,
        ChatCompletionStreamOutput,
        ChatCompletionStreamOutputChoice,
        ChatCompletionStreamOutputDelta,
        ChatCompletionStreamOutputUsage,
    )
    from huggingface_hub.errors import GenerationError, HfHubHTTPError, OverloadedError

    from pydantic_ai.models.huggingface import HuggingFaceModel
    from pydantic_ai.providers.huggingface import HuggingFaceProvider

    MockChatCompletion = ChatCompletionOutput | Exception
    MockStreamEvent = ChatCompletionStreamOutput | Exception

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='huggingface_hub not installed'),
    pytest.mark.filterwarnings('ignore::ResourceWarning'),
]


def test_huggingface_hidden_tools_stay_off_the_wire():
    """Guard Hugging Face's single-line switch from `tool_defs` to `declared_tool_defs`."""
    model = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(provider_name='nebius', api_key='x'))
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

    tools, _ = model._get_tool_choice({}, prepared)  # pyright: ignore[reportPrivateUsage]
    assert [tool['function']['name'] for tool in tools] == ['visible']


@dataclass
class MockHuggingFace:
    completions: MockChatCompletion | Sequence[MockChatCompletion] | None = None
    stream: Sequence[MockStreamEvent] | Sequence[Sequence[MockStreamEvent]] | None = None
    index: int = 0
    chat_completion_kwargs: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    model: str = 'https://api-inference.huggingface.co'

    @cached_property
    def chat(self) -> Any:
        completions = type('Completions', (), {'create': self.chat_completions_create})
        return type('Chat', (), {'completions': completions})

    @classmethod
    def create_mock(cls, completions: MockChatCompletion | Sequence[MockChatCompletion]) -> AsyncInferenceClient:
        return cast(AsyncInferenceClient, cls(completions=completions))

    @classmethod
    def create_stream_mock(
        cls, stream: Sequence[MockStreamEvent] | Sequence[Sequence[MockStreamEvent]]
    ) -> AsyncInferenceClient:
        return cast(AsyncInferenceClient, cls(stream=stream))

    async def chat_completions_create(
        self, *_args: Any, stream: bool = False, **kwargs: Any
    ) -> ChatCompletionOutput | MockAsyncStream[MockStreamEvent]:
        self.chat_completion_kwargs.append(kwargs)
        if stream or self.stream:
            assert self.stream is not None, 'you can only use `stream=True` if `stream` is provided'
            if isinstance(self.stream[0], Sequence):
                response = MockAsyncStream(iter(cast(list[MockStreamEvent], self.stream[self.index])))
            else:
                response = MockAsyncStream(iter(cast(list[MockStreamEvent], self.stream)))
        else:
            assert self.completions is not None, 'you can only use `stream=False` if `completions` are provided'
            if isinstance(self.completions, Sequence):
                raise_if_exception(self.completions[self.index])
                response = cast(ChatCompletionOutput, self.completions[self.index])
            else:
                raise_if_exception(self.completions)
                response = cast(ChatCompletionOutput, self.completions)
        self.index += 1
        return response


def test_huggingface_client_property_delegates_to_provider():
    provider = HuggingFaceProvider(provider_name='nebius', api_key='test-key')
    model = HuggingFaceModel('Qwen/Qwen2.5-72B-Instruct', provider=provider)
    assert model.client is provider.client


def get_mock_chat_completion_kwargs(hf_client: AsyncInferenceClient) -> list[dict[str, Any]]:
    if isinstance(hf_client, MockHuggingFace):
        return hf_client.chat_completion_kwargs
    else:  # pragma: no cover
        raise RuntimeError('Not a MockHuggingFace instance')


def completion_message(
    message: ChatCompletionInputMessage | ChatCompletionOutputMessage,
    *,
    usage: ChatCompletionOutputUsage | None = None,
    logprobs: ChatCompletionOutputLogprobs | None = None,
) -> ChatCompletionOutput:
    choices = [ChatCompletionOutputComplete(finish_reason='stop', index=0, message=message, logprobs=logprobs)]  # pyright: ignore[reportArgumentType]
    return ChatCompletionOutput.parse_obj_as_instance(  # pyright: ignore[reportUnknownMemberType]
        {
            'id': '123',
            'choices': choices,
            'created': 1704067200,  # 2024-01-01
            'model': 'hf-model',
            'object': 'chat.completion',
            'usage': usage,
        }
    )


@pytest.mark.vcr()
async def test_simple_completion(allow_model_requests: None, huggingface_api_key: str):
    model = HuggingFaceModel(
        'deepseek-ai/DeepSeek-R1',
        provider=HuggingFaceProvider(provider_name='together', api_key=huggingface_api_key),
    )
    agent = Agent(model)

    result = await agent.run('hello')
    assert result.output == IsStr()
    messages = result.all_messages()
    request = messages[0]
    response = messages[1]
    assert request.parts[0].content == 'hello'  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]
    assert response == snapshot(
        ModelResponse(
            parts=[
                ThinkingPart(
                    content="""\

Hmm, the user just said "hello". That's a simple greeting, but I need to figure out how to respond appropriately.  \n\

First, I should acknowledge their greeting warmly since starting friendly sets a positive tone. Maybe "Hello!" with an exclamation to show enthusiasm.  \n\

I wonder if this is just a test message or if they have something specific in mind. The message is very short, so they might be:  \n\
- Checking if I'm active  \n\
- Unsure how to start  \n\
- Or just being polite before asking something else  \n\

Since they didn't follow up immediately, I'll keep it open-ended. Adding "How can I help you today?" invites them to share their actual need without pressure.  \n\

Also, no emojis yet--they didn't use any, so I'll match that tone unless they show preference later. Keeping it simple but friendly feels right here.
"""
                ),
                TextPart(
                    content="""\

Hello! 👋 How can I help you today?\
"""
                ),
            ],
            usage=RequestUsage(input_tokens=4, output_tokens=197, cost=Decimal('0.001391')),
            model_name='deepseek-ai/DeepSeek-R1',
            model_id='huggingface:deepseek-ai/DeepSeek-R1',
            timestamp=IsDatetime(),
            provider_name='huggingface',
            provider_url='https://router.huggingface.co/together',
            provider_details={'finish_reason': 'stop', 'timestamp': IsDatetime()},
            provider_response_id='oV1mmQk-28Eivz-9c4b14712ea45a45',
            finish_reason='stop',
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )


@pytest.mark.vcr()
@pytest.mark.parametrize(
    ('stream', 'expected_output'),
    [pytest.param(False, snapshot('Paris'), id='run'), pytest.param(True, snapshot('Paris'), id='stream')],
)
async def test_default_route_reports_the_router(
    allow_model_requests: None, huggingface_api_key: str, stream: bool, expected_output: str
):
    """Without `provider_name`, the router picks the provider, and the response reports the router as its URL."""
    agent = Agent(
        HuggingFaceModel('meta-llama/Llama-3.1-8B-Instruct', provider=HuggingFaceProvider(api_key=huggingface_api_key))
    )
    prompt = 'What is the capital of France? Answer with one word.'
    if stream:
        async with agent.run_stream(prompt) as result:
            output = await result.get_output()
        response = result.response
    else:
        run_result = await agent.run(prompt)
        output = run_result.output
        response = run_result.response

    assert output == expected_output
    assert response.provider_url == 'https://router.huggingface.co'


@pytest.mark.vcr()
async def test_request_simple_usage(allow_model_requests: None, huggingface_api_key: str):
    model = HuggingFaceModel(
        'deepseek-ai/DeepSeek-R1',
        provider=HuggingFaceProvider(provider_name='together', api_key=huggingface_api_key),
    )
    agent = Agent(model)

    result = await agent.run('Hello')
    assert result.output == IsStr()
    assert result.usage == snapshot(RunUsage(input_tokens=4, output_tokens=258, requests=1, cost=Decimal('0.001818')))


@pytest.mark.vcr()
async def test_request_structured_response(allow_model_requests: None, huggingface_api_key: str):
    model = HuggingFaceModel(
        'deepseek-ai/DeepSeek-R1',
        provider=HuggingFaceProvider(provider_name='together', api_key=huggingface_api_key),
    )
    agent = Agent(model, output_type=list[int])

    result = await agent.run('What are the first three prime numbers? Return them as a list of integers.')
    assert result.output == snapshot([2, 3, 5])
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What are the first three prime numbers? Return them as a list of integers.',
                        timestamp=IsNow(tz=UTC),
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
                        args='{"response":[2,3,5]}',
                        tool_call_id='call_7qxjvbuxpm6017n3jcq1uqwt',
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=19, output_tokens=29, cost=Decimal('0.000260')),
                model_name='deepseek-ai/DeepSeek-R1',
                model_id='huggingface:deepseek-ai/DeepSeek-R1',
                timestamp=IsDatetime(),
                provider_name='huggingface',
                provider_url='https://router.huggingface.co/together',
                provider_details={'finish_reason': 'tool_calls', 'timestamp': IsDatetime()},
                provider_response_id='oV1mqo1-28Eivz-9c4b14ce2f14c9b7',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id='call_7qxjvbuxpm6017n3jcq1uqwt',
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


async def test_stream_completion(allow_model_requests: None):
    stream = [text_chunk('hello '), text_chunk('world', finish_reason='stop')]
    mock_client = MockHuggingFace.create_stream_mock(stream)
    model = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(hf_client=mock_client))
    agent = Agent(model)

    async with agent.run_stream('') as result:
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(['hello ', 'hello world'])


async def test_multiple_stream_calls(allow_model_requests: None):
    stream = [
        [text_chunk('first '), text_chunk('call', finish_reason='stop')],
        [text_chunk('second '), text_chunk('call', finish_reason='stop')],
    ]
    mock_client = MockHuggingFace.create_stream_mock(stream)
    model = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(hf_client=mock_client))
    agent = Agent(model)

    async with agent.run_stream('first') as result:
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(['first ', 'first call'])

    async with agent.run_stream('second') as result:
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(['second ', 'second call'])


async def test_request_tool_call(allow_model_requests: None):
    tool_call_1 = ChatCompletionOutputToolCall.parse_obj_as_instance(  # pyright: ignore[reportUnknownMemberType]
        {
            'function': ChatCompletionOutputFunctionDefinition.parse_obj_as_instance(  # pyright: ignore[reportUnknownMemberType]
                {
                    'name': 'get_location',
                    'arguments': '{"loc_name": "San Fransisco"}',
                }
            ),
            'id': '1',
            'type': 'function',
        }
    )
    usage_1 = ChatCompletionOutputUsage.parse_obj_as_instance(  # pyright: ignore[reportUnknownMemberType]
        {
            'prompt_tokens': 1,
            'completion_tokens': 1,
            'total_tokens': 2,
        }
    )
    tool_call_2 = ChatCompletionOutputToolCall.parse_obj_as_instance(  # pyright: ignore[reportUnknownMemberType]
        {
            'function': ChatCompletionOutputFunctionDefinition.parse_obj_as_instance(  # pyright: ignore[reportUnknownMemberType]
                {
                    'name': 'get_location',
                    'arguments': '{"loc_name": "London"}',
                }
            ),
            'id': '2',
            'type': 'function',
        }
    )
    usage_2 = ChatCompletionOutputUsage.parse_obj_as_instance(  # pyright: ignore[reportUnknownMemberType]
        {
            'prompt_tokens': 2,
            'completion_tokens': 1,
            'total_tokens': 3,
        }
    )
    responses = [
        completion_message(
            ChatCompletionOutputMessage.parse_obj_as_instance(  # pyright: ignore[reportUnknownMemberType]
                {
                    'content': None,
                    'role': 'assistant',
                    'tool_calls': [tool_call_1],
                }
            ),
            usage=usage_1,
        ),
        completion_message(
            ChatCompletionOutputMessage.parse_obj_as_instance(  # pyright: ignore[reportUnknownMemberType]
                {
                    'content': None,
                    'role': 'assistant',
                    'tool_calls': [tool_call_2],
                }
            ),
            usage=usage_2,
        ),
        completion_message(
            ChatCompletionOutputMessage.parse_obj_as_instance(  # pyright: ignore[reportUnknownMemberType]
                {
                    'content': 'final response',
                    'role': 'assistant',
                }
            ),
        ),
    ]
    mock_client = MockHuggingFace.create_mock(responses)
    model = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(hf_client=mock_client))
    agent = Agent(model, system_prompt='this is the system prompt')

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
                    SystemPromptPart(content='this is the system prompt', timestamp=IsNow(tz=UTC)),
                    UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
                ],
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
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                model_name='hf-model',
                model_id='huggingface:hf-model',
                timestamp=IsNow(tz=UTC),
                provider_name='huggingface',
                provider_url='https://api-inference.huggingface.co',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': IsDatetime(),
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
                usage=RequestUsage(input_tokens=2, output_tokens=1),
                model_name='hf-model',
                model_id='huggingface:hf-model',
                timestamp=IsNow(tz=UTC),
                provider_name='huggingface',
                provider_url='https://api-inference.huggingface.co',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': IsDatetime(),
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
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='final response')],
                usage=RequestUsage(unmeasured_requests=1),
                model_name='hf-model',
                model_id='huggingface:hf-model',
                timestamp=IsNow(tz=UTC),
                provider_name='huggingface',
                provider_url='https://api-inference.huggingface.co',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': IsDatetime(),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


FinishReason = Literal['stop', 'length', 'tool_calls', 'content_filter', 'function_call']


def chunk(
    delta: list[ChatCompletionStreamOutputDelta], finish_reason: FinishReason | None = None
) -> ChatCompletionStreamOutput:
    return ChatCompletionStreamOutput.parse_obj_as_instance(  # pyright: ignore[reportUnknownMemberType]
        {
            'id': 'x',
            'choices': [
                ChatCompletionStreamOutputChoice(index=index, delta=delta, finish_reason=finish_reason)
                for index, delta in enumerate(delta)
            ],
            'created': 1704067200,  # 2024-01-01
            'model': 'hf-model',
            'object': 'chat.completion.chunk',
            'usage': ChatCompletionStreamOutputUsage(completion_tokens=1, prompt_tokens=2, total_tokens=3),
        }
    )


def text_chunk(text: str, finish_reason: FinishReason | None = None) -> ChatCompletionStreamOutput:
    return chunk([ChatCompletionStreamOutputDelta(content=text, role='assistant')], finish_reason=finish_reason)


async def test_stream_text(allow_model_requests: None):
    stream = [text_chunk('hello '), text_chunk('world'), chunk([])]
    mock_client = MockHuggingFace.create_stream_mock(stream)
    m = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(hf_client=mock_client))
    agent = Agent(m)

    async with agent.run_stream('') as result:
        assert not result.is_complete
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(['hello ', 'hello world'])
        assert result.is_complete
        assert result.usage == snapshot(RunUsage(requests=1, input_tokens=6, output_tokens=3))


async def test_stream_text_finish_reason(allow_model_requests: None):
    stream = [
        text_chunk('hello '),
        text_chunk('world'),
        text_chunk('.', finish_reason='stop'),
    ]
    mock_client = MockHuggingFace.create_stream_mock(stream)
    m = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(hf_client=mock_client))
    agent = Agent(m)

    async with agent.run_stream('') as result:
        assert not result.is_complete
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(
            ['hello ', 'hello world', 'hello world.']
        )
        assert result.is_complete


async def test_no_delta(allow_model_requests: None):
    stream = [
        chunk([]),
        text_chunk('hello '),
        text_chunk('world'),
    ]
    mock_client = MockHuggingFace.create_stream_mock(stream)
    m = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(hf_client=mock_client))
    agent = Agent(m)

    async with agent.run_stream('') as result:
        assert not result.is_complete
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(['hello ', 'hello world'])
        assert result.is_complete
        assert result.usage == snapshot(RunUsage(requests=1, input_tokens=6, output_tokens=3))


@pytest.mark.vcr()
async def test_image_url_input(allow_model_requests: None, huggingface_api_key: str):
    m = HuggingFaceModel(
        'Qwen/Qwen2.5-VL-72B-Instruct',
        provider=HuggingFaceProvider(provider_name='nebius', api_key=huggingface_api_key),
    )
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
                                url='https://t3.ftcdn.net/jpg/00/85/79/92/360_F_85799278_0BBGV9OAdQDTLnKwAPBCcg1J7QtiieJY.jpg'
                            ),
                        ],
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(
                        content='Hello! How can I assist you with the image of the potato? Do you have any specific questions or need information about it?'
                    )
                ],
                usage=RequestUsage(input_tokens=269, output_tokens=27, cost=Decimal('0.00008750')),
                model_name='Qwen/Qwen2.5-VL-72B-Instruct',
                model_id='huggingface:Qwen/Qwen2.5-VL-72B-Instruct',
                timestamp=IsNow(tz=UTC),
                provider_name='huggingface',
                provider_url='https://router.huggingface.co/nebius',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': IsDatetime(),
                },
                provider_response_id='chatcmpl-d68e3c40c98e4d3f8ab4ff4cbf81c544',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.vcr()
async def test_image_as_binary_content_input(
    allow_model_requests: None, image_content: BinaryContent, huggingface_api_key: str
):
    m = HuggingFaceModel(
        'Qwen/Qwen2.5-VL-72B-Instruct',
        provider=HuggingFaceProvider(provider_name='nebius', api_key=huggingface_api_key),
    )
    agent = Agent(m)
    result = await agent.run(['What fruit is in the image?', image_content])
    assert result.output == snapshot(
        'The fruit in the image is a kiwi. The distinctive green flesh, small black seeds arranged in a circular pattern, and the fuzzy brown skin are characteristic features of a kiwi.'
    )


class _StreamBreakingOff(httpx.AsyncByteStream):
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
    'model': 'm',
    'system_fingerprint': 'x',
    'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'Hello'}, 'finish_reason': None}],
}


def _connect_error(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError('connection refused', request=request)


def _timeout(request: httpx.Request) -> httpx.Response:
    # `huggingface_hub` converts `TimeoutError` to `InferenceTimeoutError`.
    raise TimeoutError


def _stream_breaking_off(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        headers={'content-type': 'text/event-stream'},
        stream=_StreamBreakingOff(f'data: {json.dumps(_TEXT_CHUNK)}\n\n'.encode(), httpx.ReadError('connection reset')),
    )


@pytest.mark.parametrize(
    ('handler', 'stream', 'cause_name', 'error_class', 'phase'),
    [
        pytest.param(_connect_error, False, 'ConnectError', ModelConnectionError, 'connect', id='connect'),
        pytest.param(_connect_error, True, 'ConnectError', ModelConnectionError, 'connect', id='stream-connect'),
        # `InferenceTimeoutError` doesn't say at which stage the request timed out.
        pytest.param(_timeout, False, 'InferenceTimeoutError', ModelTimeoutError, None, id='timeout'),
        pytest.param(_stream_breaking_off, True, 'ReadError', ModelConnectionError, 'read', id='mid-stream'),
    ],
)
async def test_model_transport_error(
    allow_model_requests: None,
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
    stream: bool,
    cause_name: str,
    error_class: type[ModelConnectionError],
    phase: TransportPhase | None,
) -> None:
    """`huggingface_hub` doesn't wrap transport failures; a cassette can't replay one, so a mock transport raises it."""
    monkeypatch.setattr(
        huggingface_hub.utils._http,
        '_GLOBAL_ASYNC_CLIENT_FACTORY',
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    hf_client = AsyncInferenceClient(base_url='http://localhost/v1', api_key='test-key')
    agent = Agent(HuggingFaceModel('m', provider=HuggingFaceProvider(hf_client=hf_client)))
    with pytest.raises(ModelAPIError) as exc_info:
        if stream:
            async with agent.run_stream('hello') as result:
                await result.get_output()
        else:
            await agent.run('hello')

    assert type(exc_info.value) is error_class
    assert exc_info.value.phase == phase
    assert type(exc_info.value.__cause__).__name__ == cause_name


def _completion_body(message: dict[str, Any]) -> dict[str, Any]:
    return {
        'id': '1',
        'object': 'chat.completion',
        'created': 0,
        'model': 'm',
        'system_fingerprint': 'x',
        'choices': [{'index': 0, 'message': message, 'finish_reason': 'stop'}],
        'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
    }


async def test_tool_call_arguments_sent_in_message_history(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tool call in the history goes back to the model with its `arguments`.

    `huggingface_hub` serializes the request body from its own types, so the body is read off a mock transport:
    the `MockHuggingFace` client skips that serialization, and a cassette match ignores the body.

    https://github.com/pydantic/pydantic-ai/issues/11125
    """
    tool_call = {'id': 'call_0', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{"q": "a"}'}}
    responses = iter(
        [
            _completion_body({'role': 'assistant', 'content': None, 'tool_calls': [tool_call]}),
            _completion_body({'role': 'assistant', 'content': 'done'}),
        ]
    )
    request_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        request_bodies.append(json.loads(request.content))
        return httpx.Response(200, json=next(responses))

    monkeypatch.setattr(
        huggingface_hub.utils._http,
        '_GLOBAL_ASYNC_CLIENT_FACTORY',
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    hf_client = AsyncInferenceClient(base_url='http://localhost/v1', api_key='test-key')
    agent = Agent(HuggingFaceModel('m', provider=HuggingFaceProvider(hf_client=hf_client)))

    @agent.tool_plain
    def lookup(q: str) -> str:
        return q

    result = await agent.run('Look it up')
    assert result.output == 'done'
    assert request_bodies[1]['messages'][1]['tool_calls'] == snapshot(
        [
            {
                'function': {'arguments': '{"q":"a"}', 'name': 'lookup', 'description': None},
                'id': 'call_0',
                'type': 'function',
            }
        ]
    )


def test_model_status_error(allow_model_requests: None) -> None:
    error = HfHubHTTPError(
        message='test_error',
        response=Mock(
            status_code=500, content=b'{"error": "test error"}', headers=httpx.Headers({'x-request-id': 'abc'})
        ),
    )
    mock_client = MockHuggingFace.create_mock(error)
    m = HuggingFaceModel('not_a_model', provider=HuggingFaceProvider(hf_client=mock_client))
    agent = Agent(m)
    with pytest.raises(ModelHTTPError) as exc_info:
        agent.run_sync('hello')
    exc = exc_info.value
    assert str(exc) == snapshot('status_code: 500, model_name: not_a_model, body: b\'{"error": "test error"}\'')
    assert exc.headers == {'x-request-id': 'abc'}


@pytest.mark.parametrize(
    ('error_kind', 'error_class'),
    [
        pytest.param('overloaded', ModelOverloadedError, id='overloaded'),
        pytest.param('generation', ModelAPIError, id='generation'),
    ],
)
@pytest.mark.parametrize('first_chunk', [True, False], ids=['first-chunk', 'mid-stream'])
async def test_stream_error_object_raises_model_api_error(
    allow_model_requests: None,
    first_chunk: bool,
    error_kind: Literal['overloaded', 'generation'],
    error_class: type[ModelAPIError],
) -> None:
    """An error object inside a 200 stream, which `huggingface_hub` raises as a `TextGenerationError`, surfaces with
    `in_stream` set: an overloaded server gets the 429 it answers with before a stream opens, other errors no status.

    https://github.com/pydantic/pydantic-ai/issues/8722
    """
    error = (OverloadedError if error_kind == 'overloaded' else GenerationError)('Model is overloaded')
    stream: list[MockStreamEvent] = [error] if first_chunk else [text_chunk('Hello'), error]
    mock_client = MockHuggingFace.create_stream_mock(stream)
    model = HuggingFaceModel('m', provider=HuggingFaceProvider(hf_client=mock_client))
    with pytest.raises(ModelAPIError) as exc_info:
        async with Agent(model).run_stream('hello') as result:
            await result.get_output()

    assert isinstance(exc_info.value, error_class)
    assert exc_info.value.in_stream is True
    if error_kind == 'overloaded':
        assert isinstance(exc_info.value, ModelHTTPError)
        assert exc_info.value.status_code == 429
        assert exc_info.value.body == 'Model is overloaded'
    else:
        assert type(exc_info.value) is ModelAPIError
        assert exc_info.value.message == 'Model is overloaded'
    assert exc_info.value.__cause__ is error


@pytest.mark.vcr()
async def test_hf_model_instructions(allow_model_requests: None, huggingface_api_key: str):
    m = HuggingFaceModel(
        'deepseek-ai/DeepSeek-R1',
        provider=HuggingFaceProvider(provider_name='together', api_key=huggingface_api_key),
    )

    def simple_instructions(ctx: RunContext):
        return 'You are a helpful assistant.'

    agent = Agent(m, instructions=simple_instructions)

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
                parts=[
                    ThinkingPart(
                        content="""\

Okay, the user is asking about the capital of France. That's a straightforward geography question. \n\

Hmm, I recall that Paris is the capital--it's one of those basic facts everyone learns in school. The user might be a student doing homework, a traveler planning a trip, or just someone confirming a trivia detail. Since the question is simple, they probably want a quick, clear answer without extra fluff. \n\

But wait--should I add more context? Like how Paris is also France's cultural and economic hub? Nah, the query doesn't hint at needing depth. Over-explaining might annoy them. Keep it concise: "Paris" plus a tiny assurance ("That's correct!") to sound friendly. \n\

...Though if they follow up, I could mention the Seine River or the Eiffel Tower. For now, brevity wins.
"""
                    ),
                    TextPart(
                        content="""\

The capital of France is **Paris**.  \n\

That's correct! Paris is not only the political center but also the cultural, economic, and historical heart of France. 🇫🇷\
"""
                    ),
                ],
                usage=RequestUsage(input_tokens=16, output_tokens=216, cost=Decimal('0.001560')),
                model_name='deepseek-ai/DeepSeek-R1',
                model_id='huggingface:deepseek-ai/DeepSeek-R1',
                timestamp=IsDatetime(),
                provider_name='huggingface',
                provider_url='https://router.huggingface.co/together',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': IsDatetime(),
                },
                provider_response_id='oV1mrRW-28Eivz-9c4b14db295620a5',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.vcr()
async def test_max_completion_tokens(allow_model_requests: None, huggingface_api_key: str):
    m = HuggingFaceModel(
        'deepseek-ai/DeepSeek-R1',
        provider=HuggingFaceProvider(provider_name='together', api_key=huggingface_api_key),
    )
    agent = Agent(m, model_settings=ModelSettings(max_tokens=100))

    result = await agent.run('hello')
    assert result.output == IsStr()
    assert result.usage.output_tokens is not None
    assert result.usage.output_tokens <= 100


def test_system_property():
    model = HuggingFaceModel('some-model', provider=HuggingFaceProvider(hf_client=Mock()))
    assert model.system == 'huggingface'


async def test_process_response_no_created_timestamp(allow_model_requests: None):
    c = completion_message(
        ChatCompletionOutputMessage.parse_obj_as_instance({'content': 'response', 'role': 'assistant'}),  # pyright: ignore[reportUnknownMemberType]
    )
    c.created = None  # pyright: ignore[reportAttributeAccessIssue]

    mock_client = MockHuggingFace.create_mock(c)
    model = HuggingFaceModel(
        'test-model',
        provider=HuggingFaceProvider(hf_client=mock_client),
    )
    agent = Agent(model)
    result = await agent.run('Hello')
    messages = result.all_messages()
    response_message = message(messages, ModelResponse, index=1)
    assert response_message.timestamp == IsNow(tz=UTC)


async def test_retry_feedback_without_inline_system_prompts(allow_model_requests: None):
    """A tool-less retry reaches the model in the harness's voice, not as something a person wrote.

    `'test-model'` is a bare name, so it gets no profile and no inline system prompt support — the
    rendered `SystemPromptPart` degrades to `<system>`-tagged user text rather than a system message.
    """
    responses = [
        completion_message(
            ChatCompletionOutputMessage.parse_obj_as_instance({'content': 'invalid-response', 'role': 'assistant'})  # pyright: ignore[reportUnknownMemberType]
        ),
        completion_message(
            ChatCompletionOutputMessage.parse_obj_as_instance({'content': 'final-response', 'role': 'assistant'})  # pyright: ignore[reportUnknownMemberType]
        ),
    ]

    mock_client = MockHuggingFace.create_mock(responses)
    model = HuggingFaceModel(
        'test-model',
        provider=HuggingFaceProvider(hf_client=mock_client),
    )
    agent = Agent(model)

    @agent.output_validator
    def response_validator(value: str) -> str:
        if value == 'invalid-response':
            raise ModelRetry('Response is invalid')
        return value

    result = await agent.run('Hello')
    assert result.output == 'final-response'
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='invalid-response')],
                usage=RequestUsage(unmeasured_requests=1),
                model_name='hf-model',
                model_id='huggingface:test-model',
                timestamp=IsNow(tz=UTC),
                provider_name='huggingface',
                provider_url='https://api-inference.huggingface.co',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': IsDatetime(),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    RetryFeedbackPart(
                        content='Response is invalid',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='final-response')],
                usage=RequestUsage(unmeasured_requests=1),
                model_name='hf-model',
                model_id='huggingface:test-model',
                timestamp=IsNow(tz=UTC),
                provider_name='huggingface',
                provider_url='https://api-inference.huggingface.co',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': IsDatetime(),
                },
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    kwargs = get_mock_chat_completion_kwargs(mock_client)[1]
    messages = kwargs['messages']
    assert {k: v for k, v in asdict(messages[-2]).items() if v is not None} == {
        'role': 'assistant',
        'content': 'invalid-response',
    }
    assert {k: v for k, v in asdict(messages[-1]).items() if v is not None} == snapshot(
        {
            'role': 'user',
            'content': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:retry_feedback>
Response is invalid
</pyai:retry_feedback>\
""",
        }
    )


async def test_thinking_part_in_history(allow_model_requests: None):
    c = completion_message(ChatCompletionOutputMessage(content='response', role='assistant'))
    mock_client = MockHuggingFace.create_mock(c)
    model = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(hf_client=mock_client))
    agent = Agent(model)
    messages = [
        ModelRequest(parts=[UserPromptPart(content='request')], timestamp=IsDatetime()),
        ModelResponse(
            parts=[
                TextPart(content='text 1'),
                ThinkingPart(content='let me do some thinking'),
                TextPart(content='text 2'),
            ],
            model_name='hf-model',
            timestamp=datetime.now(UTC),
        ),
    ]

    await agent.run('another request', message_history=messages)

    kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
    sent_messages = kwargs['messages']
    assert [{k: v for k, v in asdict(m).items() if v is not None} for m in sent_messages] == snapshot(
        [
            {'content': 'request', 'role': 'user'},
            {
                'content': """\
text 1

<think>
let me do some thinking
</think>

text 2\
""",
                'role': 'assistant',
            },
            {'content': 'another request', 'role': 'user'},
        ]
    )


@pytest.mark.parametrize(
    'content_item, error_message, feature',
    [
        (AudioUrl(url='url'), 'AudioUrl is not supported for Hugging Face', 'audio_input'),
        (DocumentUrl(url='url'), 'DocumentUrl is not supported for Hugging Face', 'document_input'),
        (VideoUrl(url='url'), 'VideoUrl is not supported for Hugging Face', 'video_input'),
        (
            UploadedFile(file_id='file-123', provider_name='anthropic'),
            'UploadedFile is not supported for Hugging Face',
            'uploaded_file_input',
        ),
    ],
)
async def test_unsupported_media_types(allow_model_requests: None, content_item: Any, error_message: str, feature: str):
    model = HuggingFaceModel(
        'Qwen/Qwen2.5-VL-72B-Instruct',
        provider=HuggingFaceProvider(api_key='x'),
    )
    agent = Agent(model)

    with pytest.raises(NotImplementedError, match=error_message) as exc_info:
        await agent.run(['hello', content_item])
    assert isinstance(exc_info.value, ModelFeatureUnsupportedError)
    assert exc_info.value.feature == feature


def test_unsupported_media_type_in_tool_return_is_replaced_by_a_note():
    """A document a tool returned is not silently dropped: the request names it in the tool result instead.

    Without an extension the URL says nothing of its media type, so the note leaves it out.
    """
    model = HuggingFaceModel(
        'Qwen/Qwen2.5-VL-72B-Instruct',
        provider=HuggingFaceProvider(api_key='x'),
    )
    document = DocumentUrl(url='url', identifier='report')
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='hello')]),
        ModelResponse(parts=[ToolCallPart(tool_name='get_file', args={}, tool_call_id='call_1')]),
        ModelRequest(parts=[ToolReturnPart(tool_name='get_file', content=['here', document], tool_call_id='call_1')]),
    ]

    prepared = model.prepare_messages(messages)

    tool_return = prepared[-1].parts[0]
    assert isinstance(tool_return, ToolReturnPart)
    assert tool_return.content == snapshot(['here', 'File report was not sent: this model cannot read documents.'])
    stored = messages[-1].parts[0]
    assert isinstance(stored, ToolReturnPart)
    assert stored.content == ['here', document]


async def test_image_tool_return_is_forwarded_as_user_message():
    model = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(api_key='x'))
    model_request = ModelRequest(
        parts=[
            ToolReturnPart(
                tool_name='get_image',
                content=ImageUrl(url='https://example.com/image.png'),
                tool_call_id='call_1',
            )
        ]
    )

    mapped_messages = [
        {k: v for k, v in asdict(mapped_message).items() if v is not None}
        async for mapped_message in model._map_user_message(model_request)  # pyright: ignore[reportPrivateUsage]
    ]

    assert mapped_messages == snapshot(
        [
            {'role': 'tool', 'content': 'See file 01a7df.', 'tool_call_id': 'call_1'},
            {
                'role': 'user',
                'content': [
                    {
                        'type': 'text',
                        'image_url': None,
                        'text': '<pyai:tool_result tool_name="get_image" tool_call_id="call_1" file_id="01a7df">',
                    },
                    {'type': 'image_url', 'image_url': {'url': 'https://example.com/image.png'}, 'text': None},
                    {'type': 'text', 'image_url': None, 'text': '</pyai:tool_result>'},
                ],
            },
        ]
    )


@pytest.mark.vcr()
async def test_hf_model_thinking_part(allow_model_requests: None, huggingface_api_key: str):
    m = HuggingFaceModel(
        'deepseek-ai/DeepSeek-R1',
        provider=HuggingFaceProvider(provider_name='together', api_key=huggingface_api_key),
    )
    agent = Agent(m)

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
                    IsInstance(ThinkingPart),
                    IsInstance(TextPart),
                ],
                usage=RequestUsage(input_tokens=10, output_tokens=995, cost=Decimal('0.006995')),
                model_name='deepseek-ai/DeepSeek-R1',
                model_id='huggingface:deepseek-ai/DeepSeek-R1',
                timestamp=IsDatetime(),
                provider_name='huggingface',
                provider_url='https://router.huggingface.co/together',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': IsDatetime(),
                },
                provider_response_id='oV1mwwj-28Eivz-9c4b154f3b427f82',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    result = await agent.run(
        'Considering the way to cross the street, analogously, how do I cross the river?',
        model=HuggingFaceModel(
            'deepseek-ai/DeepSeek-R1',
            provider=HuggingFaceProvider(provider_name='together', api_key=huggingface_api_key),
        ),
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
                parts=[
                    IsInstance(ThinkingPart),
                    TextPart(content=IsStr()),
                ],
                usage=RequestUsage(input_tokens=32, output_tokens=1425, cost=Decimal('0.010071')),
                model_name='deepseek-ai/DeepSeek-R1',
                model_id='huggingface:deepseek-ai/DeepSeek-R1',
                timestamp=IsDatetime(),
                provider_name='huggingface',
                provider_url='https://router.huggingface.co/together',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': IsDatetime(),
                },
                provider_response_id='oV1n6B7-zqrih-9c4b15fafffad6d3',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.vcr()
async def test_hf_model_thinking_part_iter(allow_model_requests: None, huggingface_api_key: str):
    m = HuggingFaceModel(
        'deepseek-ai/DeepSeek-R1',
        provider=HuggingFaceProvider(provider_name='together', api_key=huggingface_api_key),
    )
    agent = Agent(m)

    result: AgentRunResult | None = None
    async with agent.run_stream_events(user_prompt='How do I cross the street?') as event_stream:
        async for event in event_stream:
            if isinstance(event, AgentRunResultEvent):
                result = event.result

    assert result is not None
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='How do I cross the street?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(content=IsStr()),
                    TextPart(content=IsStr()),
                ],
                usage=RequestUsage(input_tokens=10, output_tokens=955, cost=Decimal('0.006715')),
                model_name='deepseek-ai/DeepSeek-R1',
                model_id='huggingface:deepseek-ai/DeepSeek-R1',
                timestamp=IsDatetime(),
                provider_name='huggingface',
                provider_url='https://router.huggingface.co/together',
                provider_details={
                    'finish_reason': 'stop',
                    'timestamp': IsDatetime(),
                },
                provider_response_id='oV1nHvx-28Eivz-9c4b16f37c27e605',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.vcr()
async def test_hf_model_reasoning_field_thinking_part(allow_model_requests: None, huggingface_api_key: str):
    """Groq returns `openai/gpt-oss-120b` reasoning in `message.reasoning`, which becomes a `ThinkingPart`."""
    m = HuggingFaceModel(
        'openai/gpt-oss-120b',
        provider=HuggingFaceProvider(provider_name='groq', api_key=huggingface_api_key),
    )
    agent = Agent(m)

    result = await agent.run('What is 6 times 7? Reply with just the number.')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='What is 6 times 7? Reply with just the number.', timestamp=IsDatetime())
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content="""\
The user asks: "What is 6 times 7? Reply with just the number."

We should comply: 42. Provide just the number.\
"""
                    ),
                    TextPart(content='42'),
                ],
                usage=RequestUsage(input_tokens=85, output_tokens=42, cost=Decimal('0.00004425')),
                model_name='openai/gpt-oss-120b',
                model_id='huggingface:openai/gpt-oss-120b',
                timestamp=IsDatetime(),
                provider_name='huggingface',
                provider_url='https://router.huggingface.co/groq',
                provider_details={'finish_reason': 'stop', 'timestamp': IsDatetime()},
                provider_response_id='chatcmpl-e8703237-1cff-4156-a873-2d1437e7a79b',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.vcr()
async def test_hf_model_reasoning_field_thinking_part_iter(allow_model_requests: None, huggingface_api_key: str):
    """Groq streams `openai/gpt-oss-120b` reasoning in `delta.reasoning`, which becomes thinking part deltas."""
    m = HuggingFaceModel(
        'openai/gpt-oss-120b',
        provider=HuggingFaceProvider(provider_name='groq', api_key=huggingface_api_key),
    )
    agent = Agent(m)

    part_events: list[PartStartEvent | PartDeltaEvent] = []
    result: AgentRunResult[str] | None = None
    async with agent.run_stream_events(user_prompt='What is 6 times 7? Reply with just the number.') as event_stream:
        async for event in event_stream:
            if isinstance(event, AgentRunResultEvent):
                result = event.result
            elif isinstance(event, PartStartEvent | PartDeltaEvent):
                part_events.append(event)

    assert result is not None
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='What is 6 times 7? Reply with just the number.', timestamp=IsDatetime())
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content='The user asks: "What is 6 times 7? Reply with just the number." So answer should be "42". Must be just the number.'
                    ),
                    TextPart(content='42'),
                ],
                usage=RequestUsage(input_tokens=85, output_tokens=43, cost=Decimal('0.00004500')),
                model_name='openai/gpt-oss-120b',
                model_id='huggingface:openai/gpt-oss-120b',
                timestamp=IsDatetime(),
                provider_name='huggingface',
                provider_url='https://router.huggingface.co/groq',
                provider_details={'timestamp': IsDatetime(), 'finish_reason': 'stop'},
                provider_response_id='chatcmpl-048ba2b0-af70-4072-bea0-e1161fd1deec',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    first_event = part_events[0]
    assert isinstance(first_event, PartStartEvent)
    assert isinstance(first_event.part, ThinkingPart)
    assert any(
        isinstance(event, PartDeltaEvent) and isinstance(event.delta, ThinkingPartDelta) for event in part_events
    )


async def test_hf_model_reasoning_field_and_think_tags_both_surfaces(allow_model_requests: None):
    """No recorded Hugging Face response carries both `reasoning` and `<think>` tags in `content`, so a mock client returns them together."""
    mock_client = MockHuggingFace.create_mock(
        completion_message(
            ChatCompletionOutputMessage(content='<think>hmm</think>42', reasoning='I computed it', role='assistant'),
            usage=ChatCompletionOutputUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )
    )
    m = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(hf_client=mock_client))
    agent = Agent(m)

    result = await agent.run('Hello')
    assert result.output == '42'
    assert result.all_messages()[-1].parts == [
        ThinkingPart(content='I computed it'),
        ThinkingPart(content='hmm'),
        TextPart(content='42'),
    ]


async def test_hf_model_reasoning_field_thinking_part_round_trip(allow_model_requests: None):
    """No live round trip is recorded, so a mock client returns `reasoning` and captures the `<think>` text the follow-up request sends back."""
    mock_client = MockHuggingFace.create_mock(
        [
            completion_message(
                ChatCompletionOutputMessage(content='42', reasoning='I computed it', role='assistant'),
                usage=ChatCompletionOutputUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            ),
            completion_message(
                ChatCompletionOutputMessage(content='43', role='assistant'),
                usage=ChatCompletionOutputUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            ),
        ]
    )
    m = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(hf_client=mock_client))
    agent = Agent(m)

    result = await agent.run('Hello')
    assert result.output == '42'

    second_result = await agent.run('And again?', message_history=result.all_messages())
    assert second_result.output == '43'

    assistant_messages = [
        sent for sent in get_mock_chat_completion_kwargs(mock_client)[1]['messages'] if sent['role'] == 'assistant'
    ]
    assert len(assistant_messages) == 1
    assert assistant_messages[0]['content'] == '<think>\nI computed it\n</think>\n\n42'


async def test_cache_point_filtering():
    """Test that CachePoint is filtered out in HuggingFace message mapping."""
    # Test the static method directly
    msg = await HuggingFaceModel._map_user_prompt(UserPromptPart(content=['text', CachePoint()]), model_name='hf')  # pyright: ignore[reportPrivateUsage]

    # CachePoint should be filtered out
    assert msg['role'] == 'user'
    assert len(msg['content']) == 1  # pyright: ignore[reportUnknownArgumentType]


async def test_map_user_prompt_with_text_content():
    """Test that UserPromptPart with text content is mapped correctly."""
    msg = await HuggingFaceModel._map_user_prompt(  # pyright: ignore[reportPrivateUsage]
        UserPromptPart(content=['hello', TextContent(content='there', metadata={'id': 'h01'})]), model_name='hf'
    )

    assert msg.content[0].text == snapshot('hello')  # pyright: ignore[reportAttributeAccessIssue, reportOptionalSubscript, reportUnknownMemberType]
    assert msg.content[1].text == snapshot('there')  # pyright: ignore[reportAttributeAccessIssue, reportOptionalSubscript, reportUnknownMemberType]


@pytest.mark.parametrize('stream', [False, True], ids=['request', 'stream'])
async def test_non_json_response_body_raises_model_api_error(allow_model_requests: None, stream: bool) -> None:
    """A 200 response body, or a streamed chunk, that `huggingface_hub` can't decode as JSON surfaces as `ModelAPIError`.

    https://github.com/pydantic/pydantic-ai/issues/9340
    """
    error = json.JSONDecodeError('Expecting value', '   ', 3)
    mock_client = (
        MockHuggingFace.create_stream_mock([text_chunk('Hello'), error])
        if stream
        else MockHuggingFace.create_mock(error)
    )
    agent = Agent(HuggingFaceModel('m', provider=HuggingFaceProvider(hf_client=mock_client)))
    with pytest.raises(ModelAPIError) as exc_info:
        if stream:
            async with agent.run_stream('Hello') as result:
                await result.get_output()
        else:
            await agent.run('Hello')

    assert exc_info.value.__cause__ is error
    assert exc_info.value.message.startswith('Failed to decode response as JSON')


async def test_empty_choices_raise_model_empty_response_error(allow_model_requests: None):
    """A completion without choices is a model error rather than an `IndexError`.

    Mocked because no provider returns a completion without choices on demand.
    """
    response = completion_message(
        ChatCompletionOutputMessage.parse_obj_as_instance({'content': 'unused', 'role': 'assistant'})  # pyright: ignore[reportUnknownMemberType]
    )
    response.choices = []
    model = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(hf_client=MockHuggingFace.create_mock(response)))

    with pytest.raises(ModelEmptyResponseError, match='Empty response from huggingface: no choices') as exc_info:
        await Agent(model).run('hello')
    assert exc_info.value.model_name == 'hf-model'
    assert exc_info.value.body == snapshot(
        {
            'choices': [],
            'created': 1704067200,
            'id': '123',
            'model': 'hf-model',
            'system_fingerprint': None,
            'usage': None,
            'object': 'chat.completion',
        }
    )


async def test_empty_stream_raises_model_empty_response_error(allow_model_requests: None):
    """Mocked because no provider sends an empty stream on demand."""
    mock_client = MockHuggingFace.create_stream_mock([[]])
    model = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(hf_client=mock_client))

    with pytest.raises(ModelEmptyResponseError, match='Streamed response ended without content or tool calls'):
        async with Agent(model).run_stream('hello'):
            pass


@pytest.mark.parametrize(
    ('stream', 'prompt_tokens_details', 'expected_cache_read_tokens'),
    [
        pytest.param(False, {'cached_tokens': 1920}, 1920, id='run-set'),
        pytest.param(True, {'cached_tokens': 1920}, 1920, id='stream-set'),
        pytest.param(False, {'cached_tokens': 0}, 0, id='run-zero'),
        pytest.param(True, {'cached_tokens': 0}, 0, id='stream-zero'),
        pytest.param(False, {'cached_tokens': None}, 0, id='run-null'),
        pytest.param(True, {'cached_tokens': None}, 0, id='stream-null'),
        pytest.param(False, None, 0, id='run-absent'),
        pytest.param(True, None, 0, id='stream-absent'),
        pytest.param(False, 'not-a-dict', 0, id='run-non-dict-details'),
        pytest.param(True, 'not-a-dict', 0, id='stream-non-dict-details'),
        pytest.param(False, {'cached_tokens': True}, 0, id='run-bool-cached-tokens'),
        pytest.param(True, {'cached_tokens': True}, 0, id='stream-bool-cached-tokens'),
        pytest.param(False, {'cached_tokens': -5}, 0, id='run-negative-cached-tokens'),
        pytest.param(True, {'cached_tokens': -5}, 0, id='stream-negative-cached-tokens'),
    ],
)
async def test_cache_read_tokens_from_prompt_tokens_details(
    allow_model_requests: None,
    stream: bool,
    prompt_tokens_details: dict[str, object] | None | str,
    expected_cache_read_tokens: int,
):
    """A backend reporting OpenAI-style `prompt_tokens_details.cached_tokens` surfaces it as `cache_read_tokens`.

    Mocked because the malformed variants (bool, negative, non-dict details) cannot be recorded from a real
    response; the nonzero shape is covered by a recorded router test.
    """
    usage: dict[str, object] = {'prompt_tokens': 1986, 'completion_tokens': 5, 'total_tokens': 1991}
    if prompt_tokens_details is not None:
        usage['prompt_tokens_details'] = prompt_tokens_details

    if stream:
        stream_chunk = ChatCompletionStreamOutput.parse_obj_as_instance(  # pyright: ignore[reportUnknownMemberType]
            {
                'id': '123',
                'model': 'hf-model',
                'object': 'chat.completion.chunk',
                'created': 0,
                'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'hello'}, 'finish_reason': 'stop'}],
                'usage': usage,
            }
        )
        mock_client = MockHuggingFace.create_stream_mock([stream_chunk])
        model = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(hf_client=mock_client))
        async with Agent(model).run_stream('hello') as result:
            assert await result.get_output() == 'hello'
            run_usage = result.usage
    else:
        output = ChatCompletionOutput.parse_obj_as_instance(  # pyright: ignore[reportUnknownMemberType]
            {
                'id': '123',
                'model': 'hf-model',
                'object': 'chat.completion',
                'created': 0,
                'choices': [
                    {
                        'index': 0,
                        'message': {'role': 'assistant', 'content': 'hello'},
                        'finish_reason': 'stop',
                    }
                ],
                'usage': usage,
            }
        )
        mock_client = MockHuggingFace.create_mock([output])
        model = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(hf_client=mock_client))
        result = await Agent(model).run('hello')
        assert result.output == 'hello'
        run_usage = result.usage

    assert run_usage.input_tokens == 1986
    assert run_usage.output_tokens == 5
    assert run_usage.cache_read_tokens == expected_cache_read_tokens


@pytest.mark.vcr()
async def test_cache_read_tokens_from_recorded_router_hit(allow_model_requests: None, huggingface_api_key: str):
    """A repeated prompt on the default router route reports recorded cache-read counts on run and stream, pinned exactly.

    Each asserted call follows a same-mode warm-up of the same prompt, so the router backend can cache the
    shared prefix first; which asserted calls hit still varies by route between recordings.
    """
    agent = Agent(HuggingFaceModel('openai/gpt-oss-20b', provider=HuggingFaceProvider(api_key=huggingface_api_key)))
    prompt = ('The capital of France is Paris. ' * 12) + 'What is the capital of France? Answer with one word.'

    await agent.run(prompt)  # warm-up so the router backend caches the shared prefix
    first_result = await agent.run(prompt)
    assert first_result.usage.cache_read_tokens == 64
    result = await agent.run(prompt)
    assert result.usage.cache_read_tokens == 64

    async with agent.run_stream(prompt) as stream_result:  # fresh warm-up for the stream path
        await stream_result.get_output()
    async with agent.run_stream(prompt) as stream_result:
        await stream_result.get_output()
        assert stream_result.usage.cache_read_tokens == 160
    async with agent.run_stream(prompt) as stream_result:
        await stream_result.get_output()
        assert stream_result.usage.cache_read_tokens == 160


@pytest.mark.parametrize(
    'force_download,sent_url,downloads',
    [
        (True, 'data:image/png;base64,aW1hZ2U=', 1),
        ('allow-local', 'data:image/png;base64,aW1hZ2U=', 1),
        (False, 'https://example.com/image.png', 0),
    ],
)
async def test_image_url_force_download(
    allow_model_requests: None,
    force_download: bool | Literal['allow-local'],
    sent_url: str,
    downloads: int,
):
    """Not a VCR test: it asserts the request body handed to the SDK, which cassette matching ignores."""
    mock_client = MockHuggingFace.create_mock(
        completion_message(ChatCompletionOutputMessage.parse_obj_as_instance({'content': 'ok', 'role': 'assistant'}))  # pyright: ignore[reportUnknownMemberType]
    )
    model = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(provider_name='nebius', hf_client=mock_client))
    image = ImageUrl('https://example.com/image.png', force_download=force_download)

    with patch('pydantic_ai.models.download_item', new_callable=AsyncMock) as download:
        download.return_value = {'data': 'data:image/png;base64,aW1hZ2U=', 'data_type': 'image/png'}
        await Agent(model).run([image])

    assert download.await_args_list == [call(image, 'base64_uri', 'mime')] * downloads
    [sent] = get_mock_chat_completion_kwargs(mock_client)[0]['messages']
    assert [chunk['image_url']['url'] for chunk in sent['content']] == [sent_url]


async def test_tool_return_image_url_force_download(allow_model_requests: None):
    """Not a VCR test: it asserts the request body handed to the SDK, which cassette matching ignores."""
    responses = [
        completion_message(
            ChatCompletionOutputMessage.parse_obj_as_instance(  # pyright: ignore[reportUnknownMemberType]
                {
                    'content': None,
                    'role': 'assistant',
                    'tool_calls': [
                        {'id': '1', 'type': 'function', 'function': {'name': 'get_image', 'arguments': '{}'}}
                    ],
                }
            )
        ),
        completion_message(ChatCompletionOutputMessage.parse_obj_as_instance({'content': 'ok', 'role': 'assistant'})),  # pyright: ignore[reportUnknownMemberType]
    ]
    mock_client = MockHuggingFace.create_mock(responses)
    model = HuggingFaceModel('hf-model', provider=HuggingFaceProvider(provider_name='nebius', hf_client=mock_client))
    agent = Agent(model)

    @agent.tool_plain
    def get_image() -> ImageUrl:
        return ImageUrl('https://example.com/image.png', force_download=True)

    with patch('pydantic_ai.models.download_item', new_callable=AsyncMock) as download:
        download.return_value = {'data': 'data:image/png;base64,aW1hZ2U=', 'data_type': 'image/png'}
        await agent.run('Get the image')

    sent = get_mock_chat_completion_kwargs(mock_client)[1]['messages'][-1]
    assert sent['role'] == 'user'
    assert [chunk['image_url']['url'] for chunk in sent['content'] if chunk['type'] == 'image_url'] == [
        'data:image/png;base64,aW1hZ2U='
    ]
