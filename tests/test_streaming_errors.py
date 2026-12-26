"""Tests for streaming error wrapping across all providers.

Mid-stream errors from provider SDKs should be wrapped in ModelHTTPError/ModelAPIError
to enable FallbackModel and consistent error handling. See #4729.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Literal, assert_never

import httpx
import httpx2
import pytest

from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelAPIError, ModelConnectionError, ModelHTTPError, ModelTimeoutError
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.providers.gateway import gateway_provider

from .conftest import try_import

with try_import() as anthropic_imports:
    from anthropic import APIConnectionError as AnthropicConnectionError, APIStatusError as AnthropicStatusError
    from anthropic.types.beta import BetaMessage, BetaRawMessageStartEvent, BetaUsage

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

    from .models.mock_anthropic import MockAnthropic

with try_import() as openai_imports:
    from openai import APIConnectionError as OpenAIConnectionError, APIStatusError as OpenAIStatusError
    from openai.types import responses
    from openai.types.chat import ChatCompletionChunk
    from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta

    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from .models.mock_openai import MockOpenAI, MockOpenAIResponses, response_message

with try_import() as groq_imports:
    from groq import APIConnectionError as GroqConnectionError, APIStatusError as GroqStatusError
    from groq.types.chat import ChatCompletionChunk as GroqChunk
    from groq.types.chat.chat_completion_chunk import Choice as GroqChoice, ChoiceDelta as GroqChoiceDelta

    from pydantic_ai.models.groq import GroqModel
    from pydantic_ai.providers.groq import GroqProvider

    from .models.test_groq import MockGroq

with try_import() as google_imports:
    from google.genai import errors as google_errors
    from google.genai.types import HttpRetryOptions

    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.models.google_interactions import GoogleInteractionsModel
    from pydantic_ai.providers.google import GoogleProvider

with try_import() as bedrock_imports:
    from botocore.config import Config
    from botocore.exceptions import ClientError
    from botocore.hooks import HierarchicalEmitter

    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.profiles import DEFAULT_PROFILE
    from pydantic_ai.providers import Provider

    class _StubBedrockClient:
        def __init__(self, error: ClientError):
            self._error = error
            self.meta = SimpleNamespace(
                endpoint_url='https://bedrock.stub', events=HierarchicalEmitter(), config=Config()
            )

        def converse(self, **_: Any) -> None:  # pragma: lax no cover
            raise self._error

        def converse_stream(self, **_: Any) -> None:
            raise self._error

    class _StubBedrockProvider(Provider[Any]):
        def __init__(self, client: Any):
            self._client = client

        @property
        def name(self) -> str:
            return 'bedrock-stub'

        @property
        def base_url(self) -> str:  # pragma: lax no cover
            return 'https://bedrock.stub'

        @property
        def client(self) -> Any:
            return self._client

        @staticmethod
        def model_profile(model_name: str):
            return DEFAULT_PROFILE

    def _bedrock_model_with_error(error: ClientError) -> BedrockConverseModel:
        return BedrockConverseModel(
            'us.amazon.nova-micro-v1:0',
            provider=_StubBedrockProvider(_StubBedrockClient(error)),
        )

    class _StubBedrockStreamClient:
        """Bedrock client that returns a stream yielding one event then raising."""

        def __init__(self, error: ClientError):
            self._error = error
            self.meta = SimpleNamespace(
                endpoint_url='https://bedrock.stub', events=HierarchicalEmitter(), config=Config()
            )

        def converse_stream(self, **_: Any) -> dict[str, Any]:
            def _stream():
                yield {'messageStart': {'role': 'assistant'}}
                raise self._error

            return {'stream': _stream(), 'ResponseMetadata': {'RequestId': 'stub'}}

    def _bedrock_model_with_midstream_error(error: ClientError) -> BedrockConverseModel:
        return BedrockConverseModel(
            'us.amazon.nova-micro-v1:0',
            provider=_StubBedrockProvider(_StubBedrockStreamClient(error)),
        )


with try_import() as huggingface_imports:
    from huggingface_hub import (
        ChatCompletionStreamOutput,
        ChatCompletionStreamOutputChoice,
        ChatCompletionStreamOutputDelta,
    )
    from huggingface_hub.errors import HfHubHTTPError

    from pydantic_ai.models.huggingface import HuggingFaceModel
    from pydantic_ai.providers.huggingface import HuggingFaceProvider

    from .models.test_huggingface import MockHuggingFace

with try_import() as mistral_imports:
    from mistralai.client.errors import SDKError
    from mistralai.client.models import (
        CompletionChunk as MistralCompletionChunk,
        CompletionEvent as MistralCompletionEvent,
        CompletionResponseStreamChoice as MistralCompletionResponseStreamChoice,
        DeltaMessage as MistralDeltaMessage,
        UsageInfo as MistralUsageInfo,
    )

    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.providers.mistral import MistralProvider

    from .models.test_mistral import MockMistralAI

with try_import() as xai_imports:
    import grpc

    from pydantic_ai.models.xai import XaiModel
    from pydantic_ai.providers.xai import XaiProvider

    from .models.mock_xai import MockXai, get_grok_text_chunk

    class _StubRpcError(grpc.RpcError):
        """Stub gRPC error with configurable code and details."""

        def __init__(self, code: grpc.StatusCode, details: str):
            self._code = code
            self._details = details

        def code(self) -> grpc.StatusCode:
            return self._code

        def details(self) -> str:
            return self._details


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _httpx_response(status_code: int, url: str = 'https://test.example.com') -> httpx.Response:
    return httpx.Response(status_code, request=httpx.Request('POST', url))


def _httpx2_response(status_code: int, url: str = 'https://test.example.com') -> httpx2.Response:
    return httpx2.Response(status_code, request=httpx2.Request('POST', url))


def _anthropic_start_event() -> BetaRawMessageStartEvent:
    return BetaRawMessageStartEvent(
        type='message_start',
        message=BetaMessage(
            id='msg_1',
            content=[],
            model='claude-haiku-4-5',
            role='assistant',
            stop_reason=None,
            type='message',
            usage=BetaUsage(input_tokens=1, output_tokens=0),
        ),
    )


def _openai_chunk() -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id='chatcmpl-1',
        choices=[Choice(delta=ChoiceDelta(content='hello'), index=0, finish_reason=None)],
        created=1234567890,
        model='gpt-4o',
        object='chat.completion.chunk',
    )


def _groq_chunk() -> GroqChunk:
    return GroqChunk(
        id='chatcmpl-1',
        choices=[GroqChoice(delta=GroqChoiceDelta(content='hello', role='assistant'), index=0, finish_reason=None)],
        created=1234567890,
        model='llama-3.3-70b-versatile',
        object='chat.completion.chunk',
        x_groq=None,
    )


# ---------------------------------------------------------------------------
# Anthropic Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not anthropic_imports(), reason='anthropic not installed')
async def test_anthropic_midstream_status_error(allow_model_requests: None):
    """APIStatusError during stream iteration is wrapped as ModelHTTPError."""
    error = AnthropicStatusError(
        message='Overloaded',
        response=_httpx2_response(529),
        body={'type': 'error', 'error': {'type': 'overloaded_error'}},
    )
    stream = [_anthropic_start_event(), error]
    mock_client = MockAnthropic.create_stream_mock(stream)
    m = AnthropicModel('claude-haiku-4-5', provider=AnthropicProvider(anthropic_client=mock_client))
    agent = Agent(m)

    with pytest.raises(ModelHTTPError) as exc_info:
        async with agent.run_stream('hello') as result:
            async for _ in result.stream_text():
                pass

    assert exc_info.value.status_code == 529
    assert exc_info.value.model_name == 'claude-haiku-4-5'


@pytest.mark.skipif(not anthropic_imports(), reason='anthropic not installed')
async def test_anthropic_midstream_connection_error(allow_model_requests: None):
    """APIConnectionError during stream iteration is wrapped as ModelAPIError."""
    error = AnthropicConnectionError(request=httpx2.Request('POST', 'https://api.anthropic.com'))
    stream = [_anthropic_start_event(), error]
    mock_client = MockAnthropic.create_stream_mock(stream)
    m = AnthropicModel('claude-haiku-4-5', provider=AnthropicProvider(anthropic_client=mock_client))
    agent = Agent(m)

    with pytest.raises(ModelAPIError) as exc_info:
        async with agent.run_stream('hello') as result:
            async for _ in result.stream_text():
                pass

    assert exc_info.value.model_name == 'claude-haiku-4-5'


@pytest.mark.skipif(not anthropic_imports(), reason='anthropic not installed')
async def test_anthropic_peek_error(allow_model_requests: None):
    """APIStatusError during peek is wrapped as ModelHTTPError."""
    error = AnthropicStatusError(
        message='Rate limited',
        response=_httpx2_response(429),
        body={'type': 'error', 'error': {'type': 'rate_limit_error'}},
    )
    stream = [error]
    mock_client = MockAnthropic.create_stream_mock(stream)
    m = AnthropicModel('claude-haiku-4-5', provider=AnthropicProvider(anthropic_client=mock_client))
    agent = Agent(m)

    with pytest.raises(ModelHTTPError) as exc_info:
        async with agent.run_stream('hello'):
            pass

    assert exc_info.value.status_code == 429


@pytest.mark.skipif(not anthropic_imports(), reason='anthropic not installed')
@pytest.mark.parametrize(
    'error_factory,expected_exc',
    [
        pytest.param(
            lambda: AnthropicStatusError(message='SSE error', response=_httpx2_response(200), body={'type': 'error'}),
            ModelAPIError,
            id='status_lt_400',
        ),
        pytest.param(
            lambda: AnthropicConnectionError(request=httpx2.Request('POST', 'https://api.anthropic.com')),
            ModelAPIError,
            id='connection',
        ),
    ],
)
async def test_anthropic_peek_non_http_error(
    allow_model_requests: None, error_factory: Any, expected_exc: type[Exception]
):
    """APIStatusError with status<400 or APIConnectionError during peek is wrapped as ModelAPIError."""
    stream = [error_factory()]
    mock_client = MockAnthropic.create_stream_mock(stream)
    m = AnthropicModel('claude-haiku-4-5', provider=AnthropicProvider(anthropic_client=mock_client))
    agent = Agent(m)

    with pytest.raises(expected_exc):
        async with agent.run_stream('hello'):
            pass


@pytest.mark.skipif(not anthropic_imports(), reason='anthropic not installed')
async def test_anthropic_midstream_sse_error_status_200(allow_model_requests: None):
    """Anthropic SSE error event arrives as APIStatusError with status_code=200 and is wrapped as ModelHTTPError.

    This is the specific bug from #4729: mid-stream overloaded_error comes as HTTP 200 + SSE error event. Its
    `type` identifies the 529 the same error has on a non-streaming request.
    """
    error = AnthropicStatusError(
        message='Overloaded',
        response=_httpx2_response(200),
        body={'type': 'error', 'error': {'type': 'overloaded_error'}},
    )
    stream = [_anthropic_start_event(), error]
    mock_client = MockAnthropic.create_stream_mock(stream)
    m = AnthropicModel('claude-haiku-4-5', provider=AnthropicProvider(anthropic_client=mock_client))
    agent = Agent(m)

    with pytest.raises(ModelHTTPError) as exc_info:
        async with agent.run_stream('hello') as result:
            async for _ in result.stream_text():
                pass

    assert exc_info.value.model_name == 'claude-haiku-4-5'
    assert exc_info.value.status_code == 529


# ---------------------------------------------------------------------------
# OpenAI Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
async def test_openai_midstream_status_error(allow_model_requests: None):
    """APIStatusError during stream iteration is wrapped as ModelHTTPError."""
    error = OpenAIStatusError(
        message='Server error',
        response=_httpx2_response(500),
        body={'error': {'message': 'Internal server error'}},
    )
    stream = [_openai_chunk(), error]
    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    with pytest.raises(ModelHTTPError) as exc_info:
        async with agent.run_stream('hello') as result:
            async for _ in result.stream_text():
                pass

    assert exc_info.value.status_code == 500
    assert exc_info.value.model_name == 'gpt-4o'


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
async def test_openai_midstream_connection_error(allow_model_requests: None):
    """APIConnectionError during stream iteration is wrapped as ModelAPIError."""
    error = OpenAIConnectionError(request=httpx2.Request('POST', 'https://api.openai.com'))
    stream = [_openai_chunk(), error]
    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    with pytest.raises(ModelAPIError) as exc_info:
        async with agent.run_stream('hello') as result:
            async for _ in result.stream_text():
                pass

    assert exc_info.value.model_name == 'gpt-4o'


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
async def test_openai_peek_error(allow_model_requests: None):
    """APIStatusError during peek is wrapped as ModelHTTPError."""
    error = OpenAIStatusError(
        message='Rate limited',
        response=_httpx2_response(429),
        body={'error': {'message': 'Rate limit exceeded'}},
    )
    stream = [error]
    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    with pytest.raises(ModelHTTPError) as exc_info:
        async with agent.run_stream('hello'):
            pass

    assert exc_info.value.status_code == 429


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    'error_factory,expected_exc',
    [
        pytest.param(
            lambda: OpenAIStatusError(message='SSE error', response=_httpx2_response(200), body={}),
            ModelAPIError,
            id='status_lt_400',
        ),
        pytest.param(
            lambda: OpenAIConnectionError(request=httpx2.Request('POST', 'https://api.openai.com')),
            ModelAPIError,
            id='connection',
        ),
    ],
)
async def test_openai_peek_non_http_error(
    allow_model_requests: None, error_factory: Any, expected_exc: type[Exception]
):
    """APIStatusError with status<400 or APIConnectionError during peek is wrapped as ModelAPIError."""
    stream = [error_factory()]
    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    with pytest.raises(expected_exc):
        async with agent.run_stream('hello'):
            pass


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
async def test_openai_midstream_non_http_error(allow_model_requests: None):
    """APIStatusError with status<400 during stream iteration is wrapped as ModelAPIError."""
    error = OpenAIStatusError(message='SSE error', response=_httpx2_response(200), body={})
    stream = [_openai_chunk(), error]
    mock_client = MockOpenAI.create_mock_stream(stream)
    m = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    with pytest.raises(ModelAPIError):
        async with agent.run_stream('hello') as result:
            async for _ in result.stream_text():
                pass


# ---------------------------------------------------------------------------
# OpenAI Responses Tests
# ---------------------------------------------------------------------------


def _openai_responses_created_event() -> responses.ResponseCreatedEvent:
    resp = response_message([])
    return responses.ResponseCreatedEvent(response=resp, type='response.created', sequence_number=0)


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    'error_factory,expected_exc,expected_status',
    [
        pytest.param(
            lambda: OpenAIStatusError(message='Server error', response=_httpx2_response(500), body={}),
            ModelHTTPError,
            500,
            id='http',
        ),
        pytest.param(
            lambda: OpenAIStatusError(message='SSE error', response=_httpx2_response(200), body={}),
            ModelAPIError,
            None,
            id='status_lt_400',
        ),
        pytest.param(
            lambda: OpenAIConnectionError(request=httpx2.Request('POST', 'https://api.openai.com')),
            ModelAPIError,
            None,
            id='connection',
        ),
    ],
)
async def test_openai_responses_peek_error(
    allow_model_requests: None, error_factory: Any, expected_exc: type[Exception], expected_status: int | None
):
    """Errors during peek on OpenAI Responses model are wrapped correctly."""
    stream = [error_factory()]
    mock_client = MockOpenAIResponses.create_mock_stream(stream)
    m = OpenAIResponsesModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    with pytest.raises(expected_exc) as exc_info:
        async with agent.run_stream('hello'):
            pass

    if expected_status is not None:
        assert isinstance(exc_info.value, ModelHTTPError)
        assert exc_info.value.status_code == expected_status


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    'error_factory,expected_exc',
    [
        pytest.param(
            lambda: OpenAIStatusError(message='Server error', response=_httpx2_response(500), body={}),
            ModelHTTPError,
            id='http',
        ),
        pytest.param(
            lambda: OpenAIStatusError(message='SSE error', response=_httpx2_response(200), body={}),
            ModelAPIError,
            id='status_lt_400',
        ),
        pytest.param(
            lambda: OpenAIConnectionError(request=httpx2.Request('POST', 'https://api.openai.com')),
            ModelAPIError,
            id='connection',
        ),
    ],
)
async def test_openai_responses_midstream_error(
    allow_model_requests: None, error_factory: Any, expected_exc: type[Exception]
):
    """Errors during stream iteration on OpenAI Responses model are wrapped correctly."""
    stream = [_openai_responses_created_event(), error_factory()]
    mock_client = MockOpenAIResponses.create_mock_stream(stream)
    m = OpenAIResponsesModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(m)

    with pytest.raises(expected_exc):
        async with agent.run_stream('hello') as result:
            async for _ in result.stream_text():
                pass


# ---------------------------------------------------------------------------
# Groq Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not groq_imports(), reason='groq not installed')
async def test_groq_midstream_status_error(allow_model_requests: None):
    """APIStatusError during stream iteration is wrapped as ModelHTTPError."""
    error = GroqStatusError(
        message='Service unavailable',
        response=_httpx_response(503),
        body={'error': {'message': 'Service unavailable'}},
    )
    stream = [_groq_chunk(), error]
    mock_client = MockGroq.create_mock_stream(stream)
    m = GroqModel('llama-3.3-70b-versatile', provider=GroqProvider(groq_client=mock_client))
    agent = Agent(m)

    with pytest.raises(ModelHTTPError) as exc_info:
        async with agent.run_stream('hello') as result:
            async for _ in result.stream_text():
                pass

    assert exc_info.value.status_code == 503
    assert exc_info.value.model_name == 'llama-3.3-70b-versatile'


@pytest.mark.skipif(not groq_imports(), reason='groq not installed')
@pytest.mark.parametrize(
    'error_factory,expected_exc',
    [
        pytest.param(
            lambda: GroqStatusError(
                message='Rate limited',
                response=_httpx_response(429),
                body={'error': {'message': 'Rate limited'}},
            ),
            ModelHTTPError,
            id='http',
        ),
        pytest.param(
            lambda: GroqStatusError(message='SSE error', response=_httpx_response(200), body={}),
            ModelAPIError,
            id='status_lt_400',
        ),
        pytest.param(
            lambda: GroqConnectionError(request=httpx.Request('POST', 'https://api.groq.com')),
            ModelAPIError,
            id='connection',
        ),
    ],
)
async def test_groq_peek_error(allow_model_requests: None, error_factory: Any, expected_exc: type[Exception]):
    """Errors during peek() are wrapped in ModelHTTPError/ModelAPIError."""
    stream = [error_factory()]
    mock_client = MockGroq.create_mock_stream(stream)
    m = GroqModel('llama-3.3-70b-versatile', provider=GroqProvider(groq_client=mock_client))
    agent = Agent(m)

    with pytest.raises(expected_exc) as exc_info:
        async with agent.run_stream('hello'):
            pass

    if isinstance(exc_info.value, ModelHTTPError):
        assert exc_info.value.status_code == 429


@pytest.mark.skipif(not groq_imports(), reason='groq not installed')
@pytest.mark.parametrize(
    'error_factory,expected_exc',
    [
        pytest.param(
            lambda: GroqStatusError(message='SSE error', response=_httpx_response(200), body={}),
            ModelAPIError,
            id='status_lt_400',
        ),
        pytest.param(
            lambda: GroqConnectionError(request=httpx.Request('POST', 'https://api.groq.com')),
            ModelAPIError,
            id='connection',
        ),
    ],
)
async def test_groq_midstream_non_http_error(
    allow_model_requests: None, error_factory: Any, expected_exc: type[Exception]
):
    """APIStatusError with status<400 or APIConnectionError during iteration is wrapped as ModelAPIError."""
    stream = [_groq_chunk(), error_factory()]
    mock_client = MockGroq.create_mock_stream(stream)
    m = GroqModel('llama-3.3-70b-versatile', provider=GroqProvider(groq_client=mock_client))
    agent = Agent(m)

    with pytest.raises(expected_exc):
        async with agent.run_stream('hello') as result:
            async for _ in result.stream_text():
                pass


# ---------------------------------------------------------------------------
# Bedrock Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not bedrock_imports(), reason='botocore not installed')
async def test_bedrock_stream_creation_error(allow_model_requests: None):
    """ClientError during stream creation is wrapped as ModelHTTPError."""
    error = ClientError(
        {
            'Error': {'Code': 'ThrottlingException', 'Message': 'Rate exceeded'},
            'ResponseMetadata': {
                'RequestId': '',
                'HostId': '',
                'HTTPStatusCode': 429,
                'HTTPHeaders': {},
                'RetryAttempts': 0,
            },
        },
        'converse_stream',
    )
    model = _bedrock_model_with_error(error)
    agent = Agent(model)

    with pytest.raises(ModelHTTPError) as exc_info:
        async with agent.run_stream('hello'):
            pass

    assert exc_info.value.status_code == 429
    assert exc_info.value.model_name == 'us.amazon.nova-micro-v1:0'


@pytest.mark.skipif(not bedrock_imports(), reason='botocore not installed')
async def test_bedrock_stream_non_http_error(allow_model_requests: None):
    """ClientError without HTTP status code is wrapped as ModelAPIError."""
    error = ClientError(
        {'Error': {'Code': 'TestException', 'Message': 'broken connection'}},
        'converse_stream',
    )
    model = _bedrock_model_with_error(error)
    agent = Agent(model)

    with pytest.raises(ModelAPIError) as exc_info:
        async with agent.run_stream('hello'):
            pass

    assert 'broken connection' in exc_info.value.message


@pytest.mark.skipif(not bedrock_imports(), reason='botocore not installed')
@pytest.mark.parametrize(
    'error_factory,expected_exc,check_status',
    [
        pytest.param(
            lambda: ClientError(
                {
                    'Error': {'Code': 'ThrottlingException', 'Message': 'Rate exceeded'},
                    'ResponseMetadata': {
                        'RequestId': '',
                        'HostId': '',
                        'HTTPStatusCode': 429,
                        'HTTPHeaders': {},
                        'RetryAttempts': 0,
                    },
                },
                'converse_stream',
            ),
            ModelHTTPError,
            429,
            id='http',
        ),
        pytest.param(
            lambda: ClientError({'Error': {'Code': 'TestException', 'Message': 'broken'}}, 'converse_stream'),
            ModelAPIError,
            None,
            id='non_http',
        ),
    ],
)
async def test_bedrock_midstream_error(
    allow_model_requests: None, error_factory: Any, expected_exc: type[Exception], check_status: int | None
):
    """ClientError during stream iteration is wrapped correctly."""
    model = _bedrock_model_with_midstream_error(error_factory())
    agent = Agent(model)

    with pytest.raises(expected_exc) as exc_info:
        async with agent.run_stream('hello') as result:
            async for _ in result.stream_text():
                pass

    if check_status is not None:
        assert isinstance(exc_info.value, ModelHTTPError)
        assert exc_info.value.status_code == check_status


GatewayStreamProvider = Literal['openai-chat', 'openai-responses', 'anthropic', 'google', 'groq', 'bedrock']


@pytest.mark.parametrize(
    ('provider_name', 'model_name', 'expected_suggestion'),
    [
        pytest.param(
            'openai-chat',
            'gpt-5.6-sool',
            'gateway/openai:gpt-5.6-sol',
            id='openai-chat',
            marks=pytest.mark.skipif(not openai_imports(), reason='openai not installed'),
        ),
        pytest.param(
            'openai-responses',
            'gpt-5.6-sool',
            'gateway/openai:gpt-5.6-sol',
            id='openai-responses',
            marks=pytest.mark.skipif(not openai_imports(), reason='openai not installed'),
        ),
        pytest.param(
            'anthropic',
            'claude-sonet-5-5',
            'gateway/anthropic:claude-sonnet-5-5',
            id='anthropic',
            marks=pytest.mark.skipif(not anthropic_imports(), reason='anthropic not installed'),
        ),
        pytest.param(
            'google',
            'gemini-3.8-flahs',
            'gateway/google-cloud:gemini-3.8-flash',
            id='google',
            marks=pytest.mark.skipif(not google_imports(), reason='google not installed'),
        ),
        pytest.param(
            'groq',
            'openai/gpt-oss-120bb',
            'gateway/groq:openai/gpt-oss-120b',
            id='groq',
            marks=pytest.mark.skipif(not groq_imports(), reason='groq not installed'),
        ),
        pytest.param(
            'bedrock',
            'us.amazon.nova-micro-v1:O',
            'gateway/bedrock:us.amazon.nova-premier-v1:0',
            id='bedrock',
            marks=pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed'),
        ),
    ],
)
async def test_gateway_model_name_suggestion_midstream(
    provider_name: GatewayStreamProvider,
    model_name: str,
    expected_suggestion: str,
    allow_model_requests: None,
    monkeypatch: pytest.MonkeyPatch,
):
    async with httpx.AsyncClient() as http_client, httpx2.AsyncClient() as httpx2_client:
        match provider_name:
            case 'openai-chat':
                provider = gateway_provider(
                    'openai',
                    api_key='test-key',
                    base_url='https://gateway.example.com/proxy',
                    http_client=httpx2_client,
                )
                error = OpenAIStatusError(
                    message='Model not found',
                    response=_httpx2_response(404),
                    body={'code': 'model_not_found'},
                )
                chunk = _openai_chunk()
                chunk.model = model_name
                monkeypatch.setattr(provider, '_client', MockOpenAI.create_mock_stream([chunk, error]))
                model: Model = OpenAIChatModel(model_name, provider=provider)
            case 'openai-responses':
                provider = gateway_provider(
                    'openai',
                    api_key='test-key',
                    base_url='https://gateway.example.com/proxy',
                    http_client=httpx2_client,
                )
                error = OpenAIStatusError(
                    message='Model not found',
                    response=_httpx2_response(404),
                    body={'code': 'model_not_found'},
                )
                created_event = _openai_responses_created_event()
                created_event.response.model = model_name
                monkeypatch.setattr(
                    provider,
                    '_client',
                    MockOpenAIResponses.create_mock_stream([created_event, error]),
                )
                model = OpenAIResponsesModel(model_name, provider=provider)
            case 'anthropic':
                provider = gateway_provider(
                    'anthropic',
                    api_key='test-key',
                    base_url='https://gateway.example.com/proxy',
                    http_client=httpx2_client,
                )
                error = AnthropicStatusError(
                    message='Model not found',
                    response=_httpx2_response(404),
                    body={'error': {'type': 'not_found_error', 'message': f'model: {model_name}'}},
                )
                start_event = _anthropic_start_event()
                start_event.message.model = model_name
                monkeypatch.setattr(provider, '_client', MockAnthropic.create_stream_mock([start_event, error]))
                model = AnthropicModel(model_name, provider=provider)
            case 'google':
                provider = gateway_provider(
                    'google-cloud',
                    api_key='test-key',
                    base_url='https://gateway.example.com/proxy',
                    http_client=httpx2_client,
                )

                async def google_stream() -> AsyncIterator[SimpleNamespace]:
                    yield SimpleNamespace(
                        candidates=[],
                        sdk_http_response=None,
                        usage_metadata=None,
                        prompt_feedback=None,
                        response_id=None,
                        model_version=model_name,
                        create_time=None,
                    )
                    raise google_errors.ClientError(
                        404,
                        {
                            'error': {
                                'code': 404,
                                'message': f'models/{model_name} is not found for API version v1beta.',
                                'status': 'NOT_FOUND',
                            }
                        },
                    )

                async def generate_content_stream(**_: object) -> AsyncIterator[SimpleNamespace]:
                    return google_stream()

                monkeypatch.setattr(provider.client.aio.models, 'generate_content_stream', generate_content_stream)
                model = GoogleModel(model_name, provider=provider)
            case 'groq':
                provider = gateway_provider(
                    'groq', api_key='test-key', base_url='https://gateway.example.com/proxy', http_client=http_client
                )
                error = GroqStatusError(
                    message='Model not found',
                    response=_httpx_response(404),
                    body={'error': {'code': 'model_not_found'}},
                )
                chunk = _groq_chunk()
                chunk.model = model_name
                monkeypatch.setattr(provider, '_client', MockGroq.create_mock_stream([chunk, error]))
                model = GroqModel(model_name, provider=provider)
            case 'bedrock':
                provider = gateway_provider('bedrock', api_key='test-key', base_url='https://gateway.example.com/proxy')
                error = ClientError(
                    {
                        'Error': {
                            'Code': 'ValidationException',
                            'Message': 'The provided model identifier is invalid.',
                        },
                        'ResponseMetadata': {
                            'RequestId': '',
                            'HostId': '',
                            'HTTPStatusCode': 400,
                            'HTTPHeaders': {},
                            'RetryAttempts': 0,
                        },
                    },
                    'converse_stream',
                )
                monkeypatch.setattr(provider, '_client', _StubBedrockStreamClient(error))
                model = BedrockConverseModel(model_name, provider=provider)
            case _:
                assert_never(provider_name)

        expected_namespace = expected_suggestion.split(':', maxsplit=1)[0]
        expected_system = expected_namespace.removeprefix('gateway/')
        assert provider.name == expected_system
        assert model.system == expected_system
        assert model.model_id == f'{expected_system}:{model_name}'
        with pytest.raises(ModelHTTPError) as exc_info:
            async with Agent(model).run_stream('hello') as result:
                async for _ in result.stream_text():
                    pass

    assert exc_info.value.suggested_model_id == expected_suggestion


# ---------------------------------------------------------------------------
# HuggingFace Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not huggingface_imports(), reason='huggingface_hub not installed')
async def test_huggingface_midstream_error(allow_model_requests: None):
    """HfHubHTTPError during stream iteration is wrapped as ModelHTTPError."""
    hf_chunk = ChatCompletionStreamOutput(
        id='x',
        choices=[
            ChatCompletionStreamOutputChoice(
                index=0, delta=ChatCompletionStreamOutputDelta(content='hi', role='assistant'), finish_reason=None
            )
        ],
        created=1704067200,
        model='hf-model',
        system_fingerprint='',
    )
    error = HfHubHTTPError(
        'Server error',
        response=httpx.Response(500, request=httpx.Request('POST', 'https://api.hf.co'), content=b'error'),
    )
    stream = [hf_chunk, error]
    mock_client = MockHuggingFace.create_stream_mock(stream)
    m = HuggingFaceModel('test-model', provider=HuggingFaceProvider(hf_client=mock_client, api_key='test'))
    agent = Agent(m)

    with pytest.raises(ModelHTTPError) as exc_info:
        async with agent.run_stream('hello') as result:
            async for _ in result.stream_text():
                pass

    assert exc_info.value.status_code == 500


# ---------------------------------------------------------------------------
# Mistral Tests
# ---------------------------------------------------------------------------


def _mistral_chunk() -> MistralCompletionEvent:
    return MistralCompletionEvent(
        data=MistralCompletionChunk(
            id='x',
            choices=[
                MistralCompletionResponseStreamChoice(
                    index=0, delta=MistralDeltaMessage(content='hi', role='assistant'), finish_reason=None
                )
            ],
            created=1704067200,
            model='mistral-large',
            object='chat.completion.chunk',
            usage=MistralUsageInfo(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )
    )


def _mistral_client_raising(error: Any) -> Any:
    """Create a minimal Mistral client mock where stream_async raises the given error."""

    async def _raise(**_: Any) -> None:
        raise error

    return SimpleNamespace(
        chat=SimpleNamespace(stream_async=_raise),
        sdk_configuration=SimpleNamespace(get_server_details=lambda: ('https://api.mistral.ai',)),
    )


def _mistral_sdk_error(status_code: int, message: str) -> SDKError:
    return SDKError(message, httpx2.Response(status_code, request=httpx2.Request('POST', 'https://api.mistral.ai')))


@pytest.mark.skipif(not mistral_imports(), reason='mistral not installed')
@pytest.mark.parametrize(
    'error_factory,expected_exc,check_status',
    [
        pytest.param(lambda: _mistral_sdk_error(500, 'Server error'), ModelHTTPError, 500, id='http'),
        pytest.param(lambda: _mistral_sdk_error(200, 'SSE error'), ModelAPIError, None, id='non_http'),
    ],
)
async def test_mistral_stream_creation_error(
    allow_model_requests: None, error_factory: Any, expected_exc: type[Exception], check_status: int | None
):
    """SDKError during stream creation is wrapped correctly."""
    mock_client = _mistral_client_raising(error_factory())
    m = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(m)

    with pytest.raises(expected_exc) as exc_info:
        async with agent.run_stream('hello'):
            pass

    if check_status is not None:
        assert isinstance(exc_info.value, ModelHTTPError)
        assert exc_info.value.status_code == check_status


@pytest.mark.skipif(not mistral_imports(), reason='mistral not installed')
@pytest.mark.parametrize(
    'error_factory,expected_exc,check_status',
    [
        pytest.param(lambda: _mistral_sdk_error(500, 'Server error'), ModelHTTPError, 500, id='http'),
        pytest.param(lambda: _mistral_sdk_error(200, 'SSE error'), ModelAPIError, None, id='non_http'),
    ],
)
async def test_mistral_midstream_error(
    allow_model_requests: None, error_factory: Any, expected_exc: type[Exception], check_status: int | None
):
    """SDKError during stream iteration is wrapped correctly."""
    mock_client = MockMistralAI.create_stream_mock([_mistral_chunk(), error_factory()])
    m = MistralModel('mistral-large-latest', provider=MistralProvider(mistral_client=mock_client))
    agent = Agent(m)

    with pytest.raises(expected_exc) as exc_info:
        async with agent.run_stream('hello') as result:
            async for _ in result.stream_text():
                pass

    if check_status is not None:
        assert isinstance(exc_info.value, ModelHTTPError)
        assert exc_info.value.status_code == check_status


# ---------------------------------------------------------------------------
# xAI Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not xai_imports(), reason='xai-sdk not installed')
@pytest.mark.parametrize(
    'grpc_code_name,expected_exc,expected_status',
    [
        pytest.param('UNAVAILABLE', ModelHTTPError, 503, id='http_mappable'),
        pytest.param('CANCELLED', ModelAPIError, None, id='unmapped'),
    ],
)
async def test_xai_peek_error(
    allow_model_requests: None, grpc_code_name: str, expected_exc: type[Exception], expected_status: int | None
):
    """gRPC errors during stream peek are wrapped correctly."""
    error = _StubRpcError(getattr(grpc.StatusCode, grpc_code_name), 'gRPC error')
    stream_data = [[error]]
    mock_client = MockXai.create_mock_stream(stream_data)  # pyright: ignore[reportArgumentType]
    m = XaiModel('grok-3-mini', provider=XaiProvider(xai_client=mock_client))
    agent = Agent(m)

    with pytest.raises(expected_exc) as exc_info:
        async with agent.run_stream('hello'):
            pass

    if expected_status is not None:
        assert isinstance(exc_info.value, ModelHTTPError)
        assert exc_info.value.status_code == expected_status


@pytest.mark.skipif(not xai_imports(), reason='xai-sdk not installed')
@pytest.mark.parametrize(
    'grpc_code_name,expected_exc,expected_status',
    [
        pytest.param('UNAVAILABLE', ModelHTTPError, 503, id='http_mappable'),
        pytest.param('CANCELLED', ModelAPIError, None, id='unmapped'),
    ],
)
async def test_xai_request_error(
    allow_model_requests: None, grpc_code_name: str, expected_exc: type[Exception], expected_status: int | None
):
    """gRPC errors during non-streaming request are wrapped correctly."""
    error = _StubRpcError(getattr(grpc.StatusCode, grpc_code_name), 'gRPC error')
    mock_client = MockXai.create_mock([error])
    m = XaiModel('grok-3-mini', provider=XaiProvider(xai_client=mock_client))
    agent = Agent(m)

    with pytest.raises(expected_exc) as exc_info:
        await agent.run('hello')

    if expected_status is not None:
        assert isinstance(exc_info.value, ModelHTTPError)
        assert exc_info.value.status_code == expected_status


@pytest.mark.skipif(not xai_imports(), reason='xai-sdk not installed')
@pytest.mark.parametrize(
    'grpc_code_name,expected_exc,expected_status',
    [
        pytest.param('UNAVAILABLE', ModelHTTPError, 503, id='http_mappable'),
        pytest.param('CANCELLED', ModelAPIError, None, id='unmapped'),
    ],
)
async def test_xai_midstream_error(
    allow_model_requests: None, grpc_code_name: str, expected_exc: type[Exception], expected_status: int | None
):
    """gRPC errors during stream iteration are wrapped correctly."""
    error = _StubRpcError(getattr(grpc.StatusCode, grpc_code_name), 'gRPC error')
    stream_data = [[get_grok_text_chunk('hello'), error]]
    mock_client = MockXai.create_mock_stream(stream_data)  # pyright: ignore[reportArgumentType]
    m = XaiModel('grok-3-mini', provider=XaiProvider(xai_client=mock_client))
    agent = Agent(m)

    with pytest.raises(expected_exc) as exc_info:
        async with agent.run_stream('hello') as result:
            async for _ in result.stream_text():
                pass

    if expected_status is not None:
        assert isinstance(exc_info.value, ModelHTTPError)
        assert exc_info.value.status_code == expected_status


# ---------------------------------------------------------------------------
# FallbackModel Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not anthropic_imports() or not openai_imports(), reason='anthropic+openai not installed')
async def test_fallback_model_streaming_error_triggers_fallback(allow_model_requests: None):
    """FallbackModel falls back to the next model when the first model errors during peek."""
    # First model: Anthropic that errors on peek (first event is the error)
    anthropic_error = AnthropicStatusError(
        message='Overloaded',
        response=_httpx2_response(529),
        body={'type': 'error', 'error': {'type': 'overloaded_error'}},
    )
    anthropic_stream = [anthropic_error]
    anthropic_mock = MockAnthropic.create_stream_mock(anthropic_stream)
    anthropic_model = AnthropicModel('claude-haiku-4-5', provider=AnthropicProvider(anthropic_client=anthropic_mock))

    # Second model: OpenAI that succeeds
    openai_finish_chunk = ChatCompletionChunk(
        id='chatcmpl-2',
        choices=[Choice(delta=ChoiceDelta(content=None), index=0, finish_reason='stop')],
        created=1234567890,
        model='gpt-4o',
        object='chat.completion.chunk',
    )
    openai_stream = [_openai_chunk(), openai_finish_chunk]
    openai_mock = MockOpenAI.create_mock_stream(openai_stream)
    openai_model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=openai_mock))

    fallback = FallbackModel(anthropic_model, openai_model)
    agent = Agent(fallback)

    async with agent.run_stream('hello') as result:
        text = await result.get_output()

    assert text == 'hello'


@dataclass
class _InteractionsErrorStream(httpx2.AsyncByteStream):
    phase: Literal['peek', 'midstream']
    kind: Literal['status', 'connection', 'timeout']
    request: httpx2.Request
    closed: bool = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self.phase == 'midstream':
            yield b'data: {"event_type":"step.start","index":0,"step":{"type":"model_output","content":[]}}\n\n'
            yield b'data: {"event_type":"step.delta","index":0,"delta":{"type":"text","text":"hello"}}\n\n'
        if self.kind == 'status':
            yield b'data: {"event_type":"error","error":{"code":"503","message":"unavailable"}}\n\n'
        elif self.kind == 'connection':
            raise httpx2.ReadError('connection lost', request=self.request)
        else:
            raise httpx2.ReadTimeout('read timed out', request=self.request)

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.skipif(not google_imports(), reason='google-genai not installed')
@pytest.mark.parametrize('phase', ['creation', 'peek', 'midstream'])
@pytest.mark.parametrize(
    ('kind', 'expected'),
    [('status', ModelHTTPError), ('connection', ModelConnectionError), ('timeout', ModelTimeoutError)],
)
async def test_google_interactions_stream_errors(
    allow_model_requests: None,
    phase: Literal['creation', 'peek', 'midstream'],
    kind: Literal['status', 'connection', 'timeout'],
    expected: type[ModelAPIError],
):
    """Transport failures and provider error events keep their categories before and after output starts.

    Not a VCR test: a live API returns none of these failures on demand, so the test injects them.
    """
    streams: list[_InteractionsErrorStream] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if phase == 'creation':
            if kind == 'status':
                return httpx2.Response(503, json={'error': {'code': 503, 'message': 'unavailable'}})
            elif kind == 'connection':
                raise httpx2.ConnectError('cannot connect', request=request)
            else:
                raise httpx2.ConnectTimeout('connection timed out', request=request)
        stream = _InteractionsErrorStream(phase, kind, request)
        streams.append(stream)
        return httpx2.Response(200, headers={'content-type': 'text/event-stream'}, stream=stream)

    # The Interactions SDK retries a 5xx with backoff; retrying only a status no case returns keeps the test off the clock.
    model = GoogleInteractionsModel(
        'gemini-3.8-flash',
        provider=GoogleProvider(
            api_key='test',
            base_url='http://localhost',
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
            retry_options=HttpRetryOptions(http_status_codes=[599]),
        ),
    )
    with pytest.raises(expected) as caught:
        async with Agent(model).run_stream('hello') as result:
            await result.get_output()
    if kind == 'status':
        assert isinstance(caught.value, ModelHTTPError)
        assert caught.value.status_code == 503
        assert caught.value.in_stream is (phase != 'creation')
    else:
        assert isinstance(caught.value, ModelConnectionError)
        assert caught.value.phase == ('connect' if phase == 'creation' else 'read')
    assert all(stream.closed for stream in streams)
