"""Provider errors are raised as the provider-neutral error categories from `pydantic_ai.exceptions`.

Not VCR tests: providers don't return rate limits, overloads, dropped connections, or context window overflows on
demand, so each case replays the error's wire shape (taken from a real response where one was recorded) through the
provider SDK, using a mock transport where the SDK has an HTTP one and a stub where it doesn't (Bedrock, xAI).
Mock transports use `localhost` base URLs, which VCR ignores. Exception: the `invalid_tool_name_hint` unit tests below pin matcher
negatives and its five-tool cap, which are not responses a provider can be made to return; the four positive wordings are recorded
live in the provider tests.
The serialized-error tests build their errors, and the tests for a Google response without a request or from `aiohttp`
patch it into the client, as neither can be recorded.
"""

from __future__ import annotations as _annotations

import binascii
import json
import pickle
import struct
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, Literal, NoReturn, cast

import httpx2
import pytest
from pytest_mock import MockerFixture

from pydantic_ai import (
    Agent,
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelContextWindowExceededError,
    ModelHTTPError,
    ModelNotFoundError,
    ModelOverloadedError,
    ModelQuotaExceededError,
    ModelRateLimitError,
    ModelRequestRejectedError,
    ModelServerError,
    ModelTimeoutError,
    ModelUnavailableError,
    Tool,
)
from pydantic_ai._model_errors import aws_credential_retrieval_errors, invalid_tool_name_hint
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.durable_exec._model_error_codec import decode_model_error, encode_model_error
from pydantic_ai.exceptions import UnsupportedSettingWarning
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.batch import Batch, BatchRequest
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import UsageLimits

from ..conftest import gave_up_on, retrying_client, try_import

with try_import() as imports_successful:
    import grpc
    import httpx
    from aiohttp import ClientResponse as AiohttpResponse
    from anthropic import AsyncAnthropic, AsyncAnthropicBedrock
    from botocore.exceptions import (
        BotoCoreError,
        ClientError,
        CredentialRetrievalError,
        EndpointConnectionError,
        EventStreamError,
        HTTPClientError,
        MetadataRetrievalError,
        ReadTimeoutError,
    )
    from cohere import AsyncClientV2
    from google.auth.exceptions import (
        ReauthFailError as GoogleAuthReauthFailError,
        RefreshError as GoogleAuthRefreshError,
        TransportError as GoogleAuthTransportError,
    )
    from google.genai import Client as GoogleClient, errors as google_errors
    from google.genai.types import HttpOptions, HttpRetryOptions
    from google.oauth2.credentials import Credentials as GoogleCredentials
    from groq import AsyncGroq
    from huggingface_hub import AsyncInferenceClient
    from huggingface_hub.errors import HfHubHTTPError
    from openai import AsyncOpenAI

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.cohere import CohereModel
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.models.google_interactions import GoogleInteractionsModel
    from pydantic_ai.models.groq import GroqModel
    from pydantic_ai.models.huggingface import HuggingFaceModel
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.models.ollama import OllamaModel
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.models.openrouter import OpenRouterModel
    from pydantic_ai.models.xai import XaiModel
    from pydantic_ai.models.zai import ZaiModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.azure import AzureProvider
    from pydantic_ai.providers.cohere import CohereProvider
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.google_cloud import GoogleCloudProvider
    from pydantic_ai.providers.groq import GroqProvider
    from pydantic_ai.providers.huggingface import HuggingFaceProvider
    from pydantic_ai.providers.litellm import LiteLLMProvider
    from pydantic_ai.providers.mistral import MistralProvider
    from pydantic_ai.providers.moonshotai import MoonshotAIProvider
    from pydantic_ai.providers.ollama import OllamaProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openrouter import OpenRouterProvider
    from pydantic_ai.providers.xai import XaiProvider
    from pydantic_ai.providers.zai import ZaiProvider

    from .mock_xai import MockXai, get_grok_text_chunk
    from .test_bedrock import _bedrock_model_with_error  # pyright: ignore[reportPrivateUsage]

pytestmark = pytest.mark.skipif(not imports_successful(), reason='provider SDKs not installed')

Handler = Callable[[Any], Any]
"""An `httpx` or `httpx2` mock transport handler: returns a response, or raises a transport error."""

_CATEGORIES: tuple[type[ModelAPIError], ...] = (
    ModelHTTPError,
    ModelRateLimitError,
    ModelQuotaExceededError,
    ModelUnavailableError,
    ModelOverloadedError,
    ModelServerError,
    ModelConnectionError,
    ModelTimeoutError,
    ModelContextWindowExceededError,
    ModelRequestRejectedError,
    ModelAuthenticationError,
    ModelNotFoundError,
)

_OVERLOADED: set[type[ModelAPIError]] = {ModelHTTPError, ModelUnavailableError, ModelOverloadedError}
"""An overloaded provider is also unavailable."""

_REJECTED: set[type[ModelAPIError]] = {ModelHTTPError, ModelRequestRejectedError}
_AUTHENTICATION: set[type[ModelAPIError]] = {ModelHTTPError, ModelRequestRejectedError, ModelAuthenticationError}
"""A rejected authentication is also a rejected request."""
_NOT_FOUND: set[type[ModelAPIError]] = {ModelHTTPError, ModelRequestRejectedError, ModelNotFoundError}
_CONTEXT_WINDOW: set[type[ModelAPIError]] = {ModelHTTPError, ModelRequestRejectedError, ModelContextWindowExceededError}
"""A context window overflow is also a rejected request."""


def _openai(handler: Handler) -> Model:
    client = AsyncOpenAI(
        api_key='test',
        base_url='http://localhost/v1',
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    return OpenAIChatModel('gpt-5.2', provider=OpenAIProvider(openai_client=client))


def _openai_responses(handler: Handler) -> Model:
    client = AsyncOpenAI(
        api_key='test',
        base_url='http://localhost/v1',
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    return OpenAIResponsesModel('gpt-5.2', provider=OpenAIProvider(openai_client=client))


def _openrouter(handler: Handler) -> Model:
    client = AsyncOpenAI(
        api_key='test',
        base_url='http://localhost/v1',
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    return OpenRouterModel('openai/gpt-5.2', provider=OpenRouterProvider(openai_client=client))


def _anthropic(handler: Handler) -> Model:
    client = AsyncAnthropic(
        api_key='test',
        base_url='http://localhost',
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    return AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(anthropic_client=client))


def _zai(handler: Handler) -> Model:
    client = AsyncOpenAI(
        api_key='test',
        base_url='http://localhost/v1',
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    return ZaiModel('glm-5.2', provider=ZaiProvider(openai_client=client))


def _moonshotai(handler: Handler) -> Model:
    client = AsyncOpenAI(
        api_key='test',
        base_url='http://localhost/v1',
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    return OpenAIChatModel('kimi-k2.5', provider=MoonshotAIProvider(openai_client=client))


def _anthropic_bedrock(handler: Handler) -> Model:
    client = AsyncAnthropicBedrock(
        aws_region='us-east-1',
        aws_access_key='test',
        aws_secret_key='test',
        base_url='http://localhost',
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    return AnthropicModel(
        'us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=AnthropicProvider(anthropic_client=client)
    )


def _bedrock_invoke_error(status_code: int, code: str, message: str) -> Handler:
    """A Bedrock InvokeModel error: the code is in the `x-amzn-errortype` header, the body has only a `message`."""
    return _json(
        status_code,
        {'message': message},
        headers={'X-Amzn-ErrorType': f'{code}:http://internal.amazon.com/coral/com.amazon.bedrock/'},
    )


def _bedrock_invoke_stream_exception(code: str, message: str) -> Handler:
    """A Bedrock InvokeModel stream that fails with an AWS event stream `exception` message, as Bedrock documents one.

    `AsyncAnthropicBedrock` raises it as a stream `error` event whose `type` is the code.
    """
    headers = b''
    header_values = {':exception-type': code, ':content-type': 'application/json', ':message-type': 'exception'}
    for name, value in header_values.items():
        headers += struct.pack('>B', len(name)) + name.encode() + struct.pack('>BH', 7, len(value)) + value.encode()
    payload = json.dumps({'message': message}).encode()
    prelude = struct.pack('>II', 16 + len(headers) + len(payload), len(headers))
    frame = prelude + struct.pack('>I', binascii.crc32(prelude)) + headers + payload
    content = frame + struct.pack('>I', binascii.crc32(frame))

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=content, headers={'content-type': 'application/vnd.amazon.eventstream'})

    return handler


def _groq(handler: Handler) -> Model:
    client = AsyncGroq(
        api_key='test',
        base_url='http://localhost',
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return GroqModel('llama-3.3-70b-versatile', provider=GroqProvider(groq_client=client))


def _google(handler: Handler) -> Model:
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    return GoogleModel(
        'gemini-2.5-flash',
        provider=GoogleProvider(api_key='test', http_client=http_client, base_url='http://localhost'),
    )


def _legacy_google(handler: Handler, api_key: str = 'test') -> Model:
    """`_google` on a deprecated legacy `httpx.AsyncClient`, whose errors `google.genai` lets through unwrapped."""
    client = GoogleClient(
        api_key=api_key,
        http_options=HttpOptions(
            base_url='http://localhost',
            httpx_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            # `google.genai` retries a transport error, waiting out its backoff, unless told to try once.
            retry_options=HttpRetryOptions(attempts=1),
        ),
    )
    return GoogleModel('gemini-2.5-flash', provider=GoogleProvider(client=client))


def _legacy_openai_client(handler: Handler) -> AsyncOpenAI:
    """An `openai` client on a deprecated legacy `httpx.AsyncClient`, which `openai` takes at runtime only."""
    return AsyncOpenAI(
        api_key='test',
        base_url='http://localhost/v1',
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),  # pyright: ignore[reportArgumentType]
    )


def _legacy_openai(handler: Handler) -> Model:
    return OpenAIChatModel('gpt-5.2', provider=OpenAIProvider(openai_client=_legacy_openai_client(handler)))


def _legacy_openai_responses(handler: Handler) -> Model:
    return OpenAIResponsesModel('gpt-5.2', provider=OpenAIProvider(openai_client=_legacy_openai_client(handler)))


def _google_interactions(handler: Handler | httpx2.AsyncClient) -> Model:
    if isinstance(handler, httpx2.AsyncClient):
        return GoogleInteractionsModel(
            'gemini-3.8-flash',
            provider=GoogleProvider(api_key='test', http_client=handler, base_url='http://localhost'),
        )
    # The Interactions SDK retries a 429 or 5xx and waits out its `Retry-After`, and `google-genai` won't take
    # `attempts=0`, so it retries only a status no case returns: the first response is the one classified.
    client = GoogleClient(
        api_key='test',
        http_options=HttpOptions(
            base_url='http://localhost',
            httpx_async_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
            retry_options=HttpRetryOptions(http_status_codes=[599]),
        ),
    )
    return GoogleInteractionsModel('gemini-3.8-flash', provider=GoogleProvider(client=client))


def _mistral(handler: Handler) -> Model:
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    return MistralModel(
        'mistral-large-latest',
        provider=MistralProvider(api_key='test', base_url='http://localhost', http_client=http_client),
    )


def _cohere(handler: Handler) -> Model:
    client = AsyncClientV2(
        api_key='test',
        base_url='http://localhost',
        httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=client))


def _ollama(handler: Handler) -> Model:
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    return OllamaModel(
        'gpt-oss:20b-cloud',
        provider=OllamaProvider(base_url='http://localhost/v1', api_key='test', http_client=http_client),
    )


def _json(status_code: int, body: Any, headers: dict[str, str] | None = None) -> Handler:
    def handler(request: Any) -> Any:
        response_class = httpx.Response if isinstance(request, httpx.Request) else httpx2.Response
        return response_class(status_code, content=json.dumps(body).encode(), headers=headers)

    return handler


def _sse(*events: tuple[str, dict[str, Any]]) -> Handler:
    content = b''.join(f'event: {event}\ndata: {json.dumps(data)}\n\n'.encode() for event, data in events)

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=content, headers={'content-type': 'text/event-stream'})

    return handler


def _sse_data(*data: dict[str, Any]) -> Handler:
    """An OpenAI-style SSE stream of `data:` events."""
    content = b''.join(f'data: {json.dumps(d)}\n\n'.encode() for d in data)

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=content, headers={'content-type': 'text/event-stream'})

    return handler


def _raise(kind: Literal['connect', 'timeout', 'pool']) -> Handler:
    def handler(request: Any) -> Any:
        if isinstance(request, httpx.Request):
            error_class = {'connect': httpx.ConnectError, 'timeout': httpx.ReadTimeout, 'pool': httpx.PoolTimeout}[kind]
            raise error_class('failed', request=request)
        error_class2 = {'connect': httpx2.ConnectError, 'timeout': httpx2.ReadTimeout, 'pool': httpx2.PoolTimeout}[kind]
        raise error_class2('failed', request=request)

    return handler


def _reject_header(request: httpx2.Request) -> NoReturn:
    """What the HTTP client raises for a header value it can't send, echoing the value, as for a key with a trailing newline."""
    raise httpx2.LocalProtocolError("Illegal header value b'Bearer sk-SECRET-KEY-1234\\n'")


class _ErrorBodyBreakingOff(httpx2.AsyncByteStream):
    def __init__(self, kind: Literal['protocol', 'timeout']) -> None:
        self.kind = kind

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'{"error": {"mess'
        raise (httpx2.RemoteProtocolError if self.kind == 'protocol' else httpx2.ReadTimeout)('failed')


def _legacy_body_breaking_off(first_chunk: bytes, error: Exception) -> httpx.AsyncByteStream:
    """A legacy `httpx` response body that breaks off with `error` after its first chunk.

    The class is defined on call, as legacy `httpx` is only importable with the provider SDKs.
    """

    class BreakingOff(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield first_chunk
            raise error

    return BreakingOff()


def _error_body_breaking_off(kind: Literal['protocol', 'timeout']) -> Handler:
    """A 503 whose body breaks off after its first chunk, as when a proxy cuts the connection.

    For a streamed request, `openai` reads an error status's body outside the code that wraps transport errors in
    `APIConnectionError`, so the raw `httpx2` error reaches the model.
    """

    def handler(request: Any) -> Any:
        if isinstance(request, httpx.Request):
            error = (httpx.RemoteProtocolError if kind == 'protocol' else httpx.ReadTimeout)('failed')
            stream = _legacy_body_breaking_off(b'{"error": {"mess', error)
            return httpx.Response(503, headers={'content-type': 'application/json'}, stream=stream)
        return httpx2.Response(503, headers={'content-type': 'application/json'}, stream=_ErrorBodyBreakingOff(kind))

    return handler


def _gave_up(
    status_code: int, headers: dict[str, str] | None = None, *, content: bytes | None = None, read: bool = True
) -> Handler:
    """What a retrying transport raises once its `validate_response` rejected the last attempt's status.

    With `read=False`, the response's body was never read, as when the transport failed to read the body of a response
    from the network that its `validate_response` rejected.
    """

    def handler(request: Any) -> Any:
        if isinstance(request, httpx.Request):
            stream = None if read else httpx.ByteStream(content or b'')
            response = httpx.Response(
                status_code, headers=headers, content=content if read else None, stream=stream, request=request
            )
            raise httpx.HTTPStatusError(f'Server error {status_code}', request=request, response=response)
        assert isinstance(request, httpx2.Request)
        stream2 = None if read else httpx2.ByteStream(content or b'')
        response2 = httpx2.Response(
            status_code, headers=headers, content=content if read else None, stream=stream2, request=request
        )
        raise httpx2.HTTPStatusError(f'Server error {status_code}', request=request, response=response2)

    return handler


@dataclass(frozen=True)
class Case:
    id: str
    model: Callable[[Handler], Model]
    handler: Handler
    categories: set[type[ModelAPIError]]
    """The exception's classes among `_CATEGORIES`: its error categories, plus `ModelHTTPError` if it has a status."""
    attrs: dict[str, Any] = field(default_factory=dict[str, Any])
    stream: bool = False
    has_cause: bool = True
    """Whether the error was raised from a provider SDK exception, which it is unless we parsed it from a 200 body."""


_ANTHROPIC_MESSAGE_START: tuple[str, dict[str, Any]] = (
    'message_start',
    {
        'type': 'message_start',
        'message': {
            'id': 'msg_1',
            'type': 'message',
            'role': 'assistant',
            'model': 'claude-sonnet-4-5',
            'content': [],
            'stop_reason': None,
            'stop_sequence': None,
            'usage': {'input_tokens': 1, 'output_tokens': 1},
        },
    },
)

# Recorded from the live API, which sends it for a request and a stream alike.
_MISTRAL_INVALID_MODEL: dict[str, object] = {
    'object': 'error',
    'message': 'Invalid model: mistral-nonexistent-xyz',
    'type': 'invalid_model',
    'param': None,
    'code': '1500',
    'raw_status_code': 400,
}

_GEMINI_FREE_TIER_RATE_LIMIT: dict[str, Any] = {
    'error': {
        'code': 429,
        'message': 'You exceeded your current quota, please check your plan and billing details. For more information '
        'on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: '
        'https://ai.dev/rate-limit. \n* Quota exceeded for metric: '
        'generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 5, model: gemini-3.8-flash, '
        'description: Generate content requests per minute limit exceeded on Free Tier. See '
        'https://aistudio.google.com/docs/rate-limits.\nPlease retry in 14.306944957s.',
        'status': 'RESOURCE_EXHAUSTED',
        'details': [
            {
                '@type': 'type.googleapis.com/google.rpc.Help',
                'links': [
                    {
                        'description': 'Learn more about Gemini API quotas',
                        'url': 'https://aistudio.google.com/docs/rate-limits',
                    }
                ],
            },
            {
                '@type': 'type.googleapis.com/google.rpc.QuotaFailure',
                'violations': [
                    {
                        'description': 'Generate content requests per minute limit exceeded on Free Tier. See '
                        'https://aistudio.google.com/docs/rate-limits.',
                        'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests',
                        'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier',
                        'quotaDimensions': {'model': 'gemini-3.8-flash', 'location': 'global'},
                        'quotaValue': '5',
                    }
                ],
            },
            {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '14s'},
        ],
    }
}
"""Gemini's 429 for the free tier's per-minute request quota, as a real response reported it in
https://github.com/pydantic/pydantic-ai/issues/12063#issuecomment-6769986854: no `Retry-After` header, and the wait
only in the body's `google.rpc.RetryInfo`."""


def _google_retry_info_body(retry_delay: object) -> dict[str, Any]:
    """A Gemini 429 whose only wait is the `RetryInfo` detail's `retryDelay`, which a protobuf `Duration` spells."""
    return {
        'error': {
            'code': 429,
            'message': 'Resource has been exhausted',
            'status': 'RESOURCE_EXHAUSTED',
            'details': [{'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': retry_delay}],
        }
    }


_UPSTREAM_OVERFLOW = "Input length (100000) exceeds the model's maximum context length (8192)."


_UPSTREAM_OVERFLOW_JSON = json.dumps({'error': {'message': _UPSTREAM_OVERFLOW}})
_DEEPLY_NESTED_RAW = '[' * 1_000 + ']' * 1_000
"""Past `pydantic_core.from_json`'s depth limit, and deep enough that `json.loads` raises `RecursionError` on Python 3.11."""


def _openrouter_metadata_raw_error(raw: object, code: int | str = 400, **metadata: object) -> dict[str, object]:
    """An OpenRouter error that forwards the upstream provider's error in `metadata.raw`."""
    return {'error': {'code': code, 'message': 'Provider returned error', 'metadata': {'raw': raw, **metadata}}}


_BEDROCK_STREAM_EXCEPTIONS: list[tuple[str, str, str, set[type[ModelAPIError]], int]] = [
    ('rate-limit', 'throttlingException', 'Too many tokens, please wait.', {ModelHTTPError, ModelRateLimitError}, 429),
    ('unavailable', 'serviceUnavailableException', 'Unavailable.', {ModelHTTPError, ModelUnavailableError}, 503),
    ('internal', 'internalServerException', 'Internal server error.', {ModelHTTPError, ModelServerError}, 500),
    ('validation', 'validationException', 'Malformed input request.', _REJECTED, 400),
    ('context-window', 'validationException', 'Input is too long for requested model.', _CONTEXT_WINDOW, 400),
    ('model-stream-error', 'modelStreamErrorException', 'Stream failed.', {ModelHTTPError, ModelServerError}, 424),
    (
        'model-timeout',
        'modelTimeoutException',
        'The model took too long.',
        {ModelHTTPError, ModelConnectionError, ModelTimeoutError},
        408,
    ),
]
"""Each exception Bedrock documents inside an InvokeModel stream, with the error it raises on `AsyncAnthropicBedrock`.

That's the status and category Bedrock documents for it, as `BedrockConverseModel` raises it (see
`test_bedrock_error_category`), not a bare `ModelAPIError`.
"""


CASES = [
    Case(
        id='openai-rate-limit',
        model=_openai,
        handler=_json(
            429,
            {'error': {'message': 'Rate limit reached', 'type': 'requests', 'code': 'rate_limit_exceeded'}},
            headers={'retry-after': '3'},
        ),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={
            'status_code': 429,
            'provider_error_code': 'rate_limit_exceeded',
            'provider_error_type': 'requests',
            'retry_after': 3.0,
        },
    ),
    Case(
        id='openai-insufficient-quota',
        model=_openai,
        handler=_json(
            429,
            {'error': {'message': 'Quota exceeded', 'type': 'insufficient_quota', 'code': 'insufficient_quota'}},
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 429, 'provider_error_code': 'insufficient_quota'},
    ),
    Case(
        id='openai-overloaded',
        model=_openai,
        handler=_json(503, {'error': {'message': 'The engine is currently overloaded', 'type': 'server_error'}}),
        categories=_OVERLOADED,
        attrs={'status_code': 503, 'provider_error_code': None, 'provider_error_type': 'server_error'},
    ),
    Case(
        id='openai-provider-timeout',
        model=_openai,
        handler=_json(408, {'error': {'message': 'Request timed out', 'type': 'timeout'}}),
        categories={ModelHTTPError, ModelConnectionError, ModelTimeoutError},
        attrs={'status_code': 408, 'provider_error_type': 'timeout', 'phase': None},
    ),
    Case(
        id='openai-context-window',
        model=_openai,
        handler=_json(
            400,
            {
                'error': {
                    'message': "This model's maximum context length is 128000 tokens. However, your messages "
                    'resulted in 150008 tokens. Please reduce the length of the messages.',
                    'type': 'invalid_request_error',
                    'param': 'messages',
                    'code': 'context_length_exceeded',
                }
            },
        ),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 400, 'provider_error_code': 'context_length_exceeded'},
    ),
    Case(
        id='openai-connection',
        model=_openai,
        handler=_raise('connect'),
        categories={ModelConnectionError},
        attrs={'phase': 'connect'},
    ),
    Case(
        id='openai-timeout',
        model=_openai,
        handler=_raise('timeout'),
        categories={ModelConnectionError, ModelTimeoutError},
        attrs={'phase': 'read'},
    ),
    Case(
        id='openai-pool-timeout',
        model=_openai,
        handler=_raise('pool'),
        categories={ModelConnectionError, ModelTimeoutError},
        attrs={'phase': 'pool'},
    ),
    Case(
        id='openai-stream-rate-limit',
        model=_openai,
        handler=_sse_data(
            {'error': {'message': 'Rate limit reached', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
        ),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={
            'status_code': 429,
            'in_stream': True,
            'provider_error_code': 'rate_limit_exceeded',
            'provider_error_type': 'tokens',
            'retry_after': None,
        },
        stream=True,
    ),
    Case(
        id='openai-stream-context-window',
        model=_openai,
        handler=_sse_data(
            {
                'error': {
                    'message': "This model's maximum context length is 128000 tokens.",
                    'type': 'invalid_request_error',
                    'code': 'context_length_exceeded',
                }
            }
        ),
        categories=_CONTEXT_WINDOW,
        attrs={
            'status_code': 400,
            'in_stream': True,
            'provider_error_code': 'context_length_exceeded',
            'body': {
                'message': "This model's maximum context length is 128000 tokens.",
                'type': 'invalid_request_error',
                'code': 'context_length_exceeded',
            },
        },
        stream=True,
    ),
    Case(
        id='openai-stream-numeric-code',
        model=_openai,
        # Gateways like OpenRouter send the HTTP status as the `code`.
        handler=_sse_data({'error': {'message': 'Rate limited', 'code': 429}}),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'in_stream': True, 'provider_error_code': '429'},
        stream=True,
    ),
    Case(
        id='openai-stream-unclassified',
        model=_openai,
        handler=_sse_data({'error': {'message': 'Something went wrong'}}),
        categories=set(),
        attrs={'in_stream': True, 'message': 'Something went wrong'},
        stream=True,
    ),
    Case(
        id='openai-stream-overloaded-type',
        model=_openai,
        handler=_sse_data({'error': {'message': 'Overloaded', 'type': 'overloaded'}}),
        categories=_OVERLOADED,
        attrs={'status_code': 503, 'in_stream': True, 'provider_error_code': None, 'provider_error_type': 'overloaded'},
        stream=True,
    ),
    Case(
        id='openai-stream-error-body-broken-off',
        model=_openai,
        handler=_error_body_breaking_off('protocol'),
        categories={ModelConnectionError},
        attrs={'phase': 'read', 'message': 'failed'},
        stream=True,
    ),
    Case(
        id='openai-stream-error-body-timeout',
        model=_openai,
        handler=_error_body_breaking_off('timeout'),
        categories={ModelConnectionError, ModelTimeoutError},
        attrs={'phase': 'read', 'message': 'failed'},
        stream=True,
    ),
    Case(
        id='openai-responses-stream-error-body-broken-off',
        model=_openai_responses,
        handler=_error_body_breaking_off('protocol'),
        categories={ModelConnectionError},
        attrs={'phase': 'read', 'message': 'failed'},
        stream=True,
    ),
    Case(
        id='openai-responses-stream-error-body-timeout',
        model=_openai_responses,
        handler=_error_body_breaking_off('timeout'),
        categories={ModelConnectionError, ModelTimeoutError},
        attrs={'phase': 'read', 'message': 'failed'},
        stream=True,
    ),
    Case(
        id='openrouter-http-context-window',
        model=_openrouter,
        handler=_json(
            400,
            {
                'error': {
                    'code': 400,
                    'message': "This endpoint's maximum context length is 128000 tokens. However, you requested "
                    'about 150008 tokens. Please reduce the length of either one.',
                }
            },
        ),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 400, 'provider_error_code': '400'},
    ),
    # OpenRouter forwards the upstream provider's overflow in `metadata.raw`, as JSON or plain text, behind a generic
    # message.
    Case(
        id='openrouter-http-metadata-raw-context-window-json',
        model=_openrouter,
        handler=_json(400, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON)),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 400, 'provider_error_code': '400'},
    ),
    Case(
        id='openrouter-http-metadata-raw-context-window-json-stream',
        model=_openrouter,
        handler=_json(400, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON)),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 400, 'provider_error_code': '400'},
        stream=True,
    ),
    Case(
        id='openrouter-http-metadata-raw-context-window-plain',
        model=_openrouter,
        handler=_json(400, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW)),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 400, 'provider_error_code': '400'},
    ),
    Case(
        id='openrouter-http-metadata-raw-context-window-plain-stream',
        model=_openrouter,
        handler=_json(400, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW)),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 400, 'provider_error_code': '400'},
        stream=True,
    ),
    # Any other error keeps its category whatever `metadata.raw` says: like `openai`, a status a retrying transport gave
    # up on is classified from the error's `message`, not from the whole body.
    Case(
        id='openrouter-http-metadata-raw-context-window-401',
        model=_openrouter,
        handler=_json(401, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON, 401)),
        categories=_AUTHENTICATION,
        attrs={'status_code': 401, 'provider_error_code': '401'},
    ),
    Case(
        id='openrouter-http-metadata-raw-context-window-401-stream',
        model=_openrouter,
        handler=_json(401, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON, 401)),
        categories=_AUTHENTICATION,
        attrs={'status_code': 401, 'provider_error_code': '401'},
        stream=True,
    ),
    Case(
        id='openrouter-http-metadata-raw-context-window-403',
        model=_openrouter,
        handler=_json(403, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON, 403)),
        categories=_AUTHENTICATION,
        attrs={'status_code': 403, 'provider_error_code': '403'},
    ),
    Case(
        id='openrouter-http-metadata-raw-context-window-403-flagged-input',
        model=_openrouter,
        handler=_json(
            403,
            _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON, 403, flagged_input='text', reasons=['violence']),
        ),
        categories=_REJECTED,
        attrs={'status_code': 403, 'provider_error_code': '403'},
    ),
    Case(
        id='openrouter-http-metadata-raw-context-window-403-flagged-input-stream',
        model=_openrouter,
        handler=_json(
            403,
            _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON, 403, flagged_input='text', reasons=['violence']),
        ),
        categories=_REJECTED,
        attrs={'status_code': 403, 'provider_error_code': '403'},
        stream=True,
    ),
    Case(
        id='openrouter-http-metadata-raw-context-window-404',
        model=_openrouter,
        handler=_json(404, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON, 404)),
        categories=_NOT_FOUND,
        attrs={'status_code': 404, 'provider_error_code': '404'},
    ),
    Case(
        id='openrouter-http-metadata-raw-context-window-404-stream',
        model=_openrouter,
        handler=_json(404, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON, 404)),
        categories=_NOT_FOUND,
        attrs={'status_code': 404, 'provider_error_code': '404'},
        stream=True,
    ),
    Case(
        id='openrouter-http-metadata-raw-context-window-402',
        model=_openrouter,
        handler=_json(402, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON, 402)),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 402, 'provider_error_code': '402'},
    ),
    Case(
        id='openrouter-http-metadata-raw-context-window-402-stream',
        model=_openrouter,
        handler=_json(402, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON, 402)),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 402, 'provider_error_code': '402'},
        stream=True,
    ),
    Case(
        id='openrouter-http-metadata-raw-context-window-429',
        model=_openrouter,
        handler=_json(429, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON, 429)),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'provider_error_code': '429'},
    ),
    Case(
        id='openrouter-http-metadata-raw-context-window-429-stream',
        model=_openrouter,
        handler=_json(429, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON, 429)),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'provider_error_code': '429'},
        stream=True,
    ),
    Case(
        id='openrouter-http-metadata-raw-context-window-503',
        model=_openrouter,
        handler=_json(503, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON, 503)),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503, 'provider_error_code': '503'},
    ),
    Case(
        id='openrouter-http-metadata-raw-context-window-503-stream',
        model=_openrouter,
        handler=_json(503, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON, 503)),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503, 'provider_error_code': '503'},
        stream=True,
    ),
    Case(
        id='openrouter-http-metadata-raw-context-window-model-not-found',
        model=_openrouter,
        handler=_json(400, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON, 'model_not_found')),
        categories=_NOT_FOUND,
        attrs={'status_code': 400, 'provider_error_code': 'model_not_found'},
    ),
    Case(
        id='openrouter-http-metadata-raw-object',
        model=_openrouter,
        handler=_json(400, _openrouter_metadata_raw_error({'error': {'message': _UPSTREAM_OVERFLOW}})),
        categories=_REJECTED,
        attrs={'status_code': 400, 'provider_error_code': '400'},
    ),
    Case(
        id='openrouter-http-metadata-raw-generic-nested-type',
        model=_openrouter,
        handler=_json(
            400, _openrouter_metadata_raw_error(json.dumps({'error': {'type': 'BadRequestError', 'code': 400}}))
        ),
        categories=_REJECTED,
        attrs={'status_code': 400, 'provider_error_code': '400'},
    ),
    Case(
        id='openrouter-http-metadata-raw-deeply-nested',
        model=_openrouter,
        handler=_json(400, _openrouter_metadata_raw_error(_DEEPLY_NESTED_RAW)),
        categories=_REJECTED,
        attrs={'status_code': 400, 'provider_error_code': '400'},
    ),
    Case(
        id='openrouter-http-metadata-raw-overloaded',
        model=_openrouter,
        handler=_json(
            503,
            _openrouter_metadata_raw_error(
                'litellm.InternalServerError: The provider is overloaded, please try again later.', 503
            ),
        ),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503, 'provider_error_code': '503'},
    ),
    Case(
        id='openai-http-metadata-raw-context-window-401',
        model=_openai,
        handler=_json(
            401,
            {'error': {'message': 'Invalid API key provided.', 'metadata': {'raw': _UPSTREAM_OVERFLOW_JSON}}},
        ),
        categories=_AUTHENTICATION,
        attrs={'status_code': 401},
    ),
    Case(
        id='openai-http-metadata-raw-context-window-403',
        model=_openai,
        handler=_json(
            403,
            {
                'error': {
                    'message': 'Your API key does not have access to this model.',
                    'metadata': {'raw': _UPSTREAM_OVERFLOW_JSON},
                }
            },
        ),
        categories=_AUTHENTICATION,
        attrs={'status_code': 403},
    ),
    Case(
        id='openai-http-metadata-raw-context-window-404',
        model=_openai,
        handler=_json(
            404,
            {
                'error': {
                    'code': 'model_not_found',
                    'message': 'No endpoints found matching your request.',
                    'metadata': {'raw': _UPSTREAM_OVERFLOW_JSON},
                }
            },
        ),
        categories=_NOT_FOUND,
        attrs={'status_code': 404, 'provider_error_code': 'model_not_found'},
    ),
    Case(
        id='openai-http-metadata-raw-context-window-model-not-found',
        model=_openai,
        handler=_json(
            400,
            {
                'error': {
                    'code': 'model_not_found',
                    'message': 'We could not route your request.',
                    'metadata': {'raw': _UPSTREAM_OVERFLOW_JSON},
                }
            },
        ),
        categories=_NOT_FOUND,
        attrs={'status_code': 400, 'provider_error_code': 'model_not_found'},
    ),
    Case(
        id='openrouter-body-rate-limit',
        model=_openrouter,
        handler=_json(200, {'error': {'code': 429, 'message': 'Rate limit exceeded'}}),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'provider_error_code': '429', 'body': 'Rate limit exceeded'},
        has_cause=False,
    ),
    Case(
        id='openrouter-body-context-window',
        model=_openrouter,
        handler=_json(
            200,
            {'error': {'code': 400, 'message': "This endpoint's maximum context length is 128000 tokens."}},
        ),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 400, 'provider_error_code': '400'},
        has_cause=False,
    ),
    Case(
        id='openrouter-body-metadata-raw-context-window',
        model=_openrouter,
        handler=_json(200, _openrouter_metadata_raw_error(_UPSTREAM_OVERFLOW_JSON)),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 400, 'provider_error_code': '400'},
        has_cause=False,
    ),
    Case(
        id='zai-insufficient-balance',
        model=_zai,
        handler=_json(
            429,
            {'error': {'code': '1113', 'message': 'Insufficient balance or no resource package. Please recharge.'}},
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 429, 'provider_error_code': '1113'},
    ),
    Case(
        id='zai-plan-limit',
        model=_zai,
        handler=_json(
            429,
            {
                'error': {
                    'code': '1310',
                    'message': 'Weekly/Monthly Limit Exhausted. Your limit will reset at 2026-11-02.',
                }
            },
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 429, 'provider_error_code': '1310'},
    ),
    Case(
        id='zai-rate-limit',
        model=_zai,
        handler=_json(429, {'error': {'code': '1302', 'message': 'Rate limit reached for requests'}}),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'provider_error_code': '1302'},
    ),
    Case(
        # Moonshot's body for an exhausted balance, from https://forum.moonshot.ai/t/429-insufficient-balance/244.
        id='moonshotai-exceeded-current-quota',
        model=_moonshotai,
        handler=_json(
            429,
            {
                'error': {
                    'message': 'Your account org-xxx <ak-xxx> is suspended due to insufficient balance, please '
                    'recharge your account or check your plan and billing details',
                    'type': 'exceeded_current_quota_error',
                }
            },
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 429, 'provider_error_type': 'exceeded_current_quota_error'},
    ),
    Case(
        id='moonshotai-rate-limit',
        model=_moonshotai,
        handler=_json(
            429,
            {
                'error': {
                    'message': 'Your account org-xxx <ak-xxx> request reached organization max RPM: 200',
                    'type': 'rate_limit_reached_error',
                }
            },
        ),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'provider_error_type': 'rate_limit_reached_error'},
    ),
    Case(
        # The type means something only from Moonshot, like Z.ai's numeric codes.
        id='openai-moonshot-quota-type-rate-limit',
        model=_openai,
        handler=_json(429, {'error': {'message': 'Too many requests', 'type': 'exceeded_current_quota_error'}}),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'provider_error_type': 'exceeded_current_quota_error'},
    ),
    Case(
        id='openai-numeric-code-rate-limit',
        model=_openai,
        handler=_json(429, {'error': {'code': '1113', 'message': 'Too many requests'}}),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'provider_error_code': '1113'},
    ),
    Case(
        id='anthropic-overloaded',
        model=_anthropic,
        handler=_json(529, {'type': 'error', 'error': {'type': 'overloaded_error', 'message': 'Overloaded'}}),
        categories=_OVERLOADED,
        attrs={'status_code': 529, 'provider_error_code': None, 'provider_error_type': 'overloaded_error'},
    ),
    Case(
        id='anthropic-rate-limit',
        model=_anthropic,
        handler=_json(
            429,
            {'type': 'error', 'error': {'type': 'rate_limit_error', 'message': 'Rate limited'}},
            headers={'retry-after': '12'},
        ),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'provider_error_type': 'rate_limit_error', 'retry_after': 12.0},
    ),
    Case(
        id='anthropic-context-window',
        model=_anthropic,
        handler=_json(
            400,
            {
                'type': 'error',
                'error': {
                    'type': 'invalid_request_error',
                    'message': 'prompt is too long: 200027 tokens > 200000 maximum',
                },
                'request_id': 'req_011CXsbVC34PujYNC6P8wAbP',
            },
        ),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 400, 'provider_error_type': 'invalid_request_error'},
    ),
    Case(
        id='anthropic-bedrock-context-window',
        model=_anthropic_bedrock,
        handler=_bedrock_invoke_error(400, 'ValidationException', 'prompt is too long: 210000 tokens > 200000 maximum'),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 400, 'provider_error_code': 'ValidationException'},
    ),
    Case(
        id='anthropic-bedrock-input-too-long',
        model=_anthropic_bedrock,
        handler=_bedrock_invoke_error(400, 'ValidationException', 'Input is too long for requested model.'),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 400, 'provider_error_code': 'ValidationException'},
    ),
    Case(
        id='anthropic-bedrock-quota',
        model=_anthropic_bedrock,
        handler=_bedrock_invoke_error(
            400, 'ServiceQuotaExceededException', 'Your request exceeds the service quota for your account.'
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 400, 'provider_error_code': 'ServiceQuotaExceededException'},
    ),
    Case(
        id='anthropic-bedrock-validation',
        model=_anthropic_bedrock,
        handler=_bedrock_invoke_error(400, 'ValidationException', 'Malformed input request, please reformat.'),
        categories=_REJECTED,
        attrs={'status_code': 400, 'provider_error_code': 'ValidationException'},
    ),
    *(
        Case(
            id=f'anthropic-bedrock-stream-{case_id}',
            model=_anthropic_bedrock,
            handler=_bedrock_invoke_stream_exception(code, message),
            categories=categories,
            attrs={'status_code': status_code, 'in_stream': True, 'provider_error_code': code},
            stream=True,
        )
        for case_id, code, message, categories, status_code in _BEDROCK_STREAM_EXCEPTIONS
    ),
    Case(
        id='anthropic-stream-overloaded',
        model=_anthropic,
        handler=_sse(
            _ANTHROPIC_MESSAGE_START,
            ('error', {'type': 'error', 'error': {'type': 'overloaded_error', 'message': 'Overloaded'}}),
        ),
        # The error event follows a 200, but `AnthropicModel` reports the status the same error has on a
        # non-streaming request, since it may stream a `run()` behind the scenes.
        categories=_OVERLOADED,
        attrs={
            'status_code': 529,
            'in_stream': True,
            'provider_error_type': 'overloaded_error',
            'body': {'type': 'error', 'error': {'type': 'overloaded_error', 'message': 'Overloaded'}},
            'retry_after': None,
        },
        stream=True,
    ),
    Case(
        id='anthropic-stream-api-error',
        model=_anthropic,
        handler=_sse(
            _ANTHROPIC_MESSAGE_START,
            ('error', {'type': 'error', 'error': {'type': 'api_error', 'message': 'Internal server error'}}),
        ),
        categories={ModelHTTPError, ModelServerError},
        attrs={'status_code': 500, 'in_stream': True, 'provider_error_type': 'api_error'},
        stream=True,
    ),
    Case(
        id='anthropic-timeout',
        model=_anthropic,
        handler=_raise('timeout'),
        categories={ModelConnectionError, ModelTimeoutError},
        attrs={'phase': 'read'},
    ),
    Case(
        id='groq-context-window-without-code',
        model=_groq,
        handler=_json(
            400,
            {
                'error': {
                    'message': 'Please reduce the length of the messages or completion.',
                    'type': 'invalid_request_error',
                    'param': 'messages',
                }
            },
        ),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 400, 'provider_error_code': None, 'provider_error_type': 'invalid_request_error'},
    ),
    Case(
        id='groq-context-window',
        model=_groq,
        handler=_json(
            400,
            {
                'error': {
                    'message': 'Please reduce the length of the messages or completion.',
                    'type': 'invalid_request_error',
                    'code': 'context_length_exceeded',
                }
            },
        ),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 400, 'provider_error_code': 'context_length_exceeded'},
    ),
    Case(
        id='groq-rate-limit',
        model=_groq,
        handler=_json(
            429, {'error': {'message': 'Rate limit reached', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
        ),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'provider_error_code': 'rate_limit_exceeded', 'provider_error_type': 'tokens'},
    ),
    Case(
        id='groq-connection',
        model=_groq,
        handler=_raise('connect'),
        categories={ModelConnectionError},
        attrs={'phase': 'connect'},
    ),
    Case(
        id='groq-timeout',
        model=_groq,
        handler=_raise('timeout'),
        categories={ModelConnectionError, ModelTimeoutError},
        attrs={'phase': 'read'},
    ),
    Case(
        # Groq's flex service tier is out of capacity.
        id='groq-flex-capacity',
        model=_groq,
        handler=_json(498, {'error': {'message': 'Flex tier capacity exceeded.', 'type': 'invalid_request_error'}}),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 498},
    ),
    Case(
        # Groq's remote MCP dependency failure is not a model failure.
        id='groq-mcp-dependency',
        model=_groq,
        handler=_json(424, {'error': {'message': 'Remote MCP server failed.', 'type': 'invalid_request_error'}}),
        categories={ModelHTTPError},
        attrs={'status_code': 424},
    ),
    Case(
        id='google-rate-limit',
        model=_google,
        handler=_json(
            429, {'error': {'code': 429, 'message': 'Resource has been exhausted', 'status': 'RESOURCE_EXHAUSTED'}}
        ),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'provider_error_code': 'RESOURCE_EXHAUSTED'},
    ),
    Case(
        # Gemini's body when the daily quota is used up, from https://github.com/google-gemini/gemini-cli/issues/8437:
        # it lists the per-minute quotas too, but the daily one won't reset until midnight Pacific time.
        id='google-daily-quota',
        model=_google,
        handler=_json(
            429,
            {
                'error': {
                    'code': 429,
                    'message': 'You exceeded your current quota, please check your plan and billing details. For more '
                    'information on this error, head to: https://ai.google.dev/gemini-api/docs/rate-limits.',
                    'status': 'RESOURCE_EXHAUSTED',
                    'details': [
                        {
                            '@type': 'type.googleapis.com/google.rpc.QuotaFailure',
                            'violations': [
                                {
                                    'quotaMetric': 'generativelanguage.googleapis.com/'
                                    'generate_content_free_tier_input_token_count',
                                    'quotaId': 'GenerateContentInputTokensPerModelPerMinute-FreeTier',
                                    'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash'},
                                },
                                {
                                    'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests',
                                    'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier',
                                    'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash'},
                                },
                                {
                                    'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests',
                                    'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier',
                                    'quotaDimensions': {'model': 'gemini-2.5-flash', 'location': 'global'},
                                },
                            ],
                        },
                        {
                            '@type': 'type.googleapis.com/google.rpc.Help',
                            'links': [
                                {
                                    'description': 'Learn more about Gemini API quotas',
                                    'url': 'https://ai.google.dev/gemini-api/docs/rate-limits',
                                }
                            ],
                        },
                        {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '55s'},
                    ],
                }
            },
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 429, 'provider_error_code': 'RESOURCE_EXHAUSTED', 'retry_after': 55.0},
    ),
    Case(
        # Only per-minute quotas exceeded: a rate limit, which waiting fixes.
        id='google-per-minute-quota',
        model=_google,
        handler=_json(
            429,
            {
                'error': {
                    'code': 429,
                    'message': 'You exceeded your current quota, please check your plan and billing details. For more '
                    'information on this error, head to: https://ai.google.dev/gemini-api/docs/rate-limits.',
                    'status': 'RESOURCE_EXHAUSTED',
                    'details': [
                        {
                            '@type': 'type.googleapis.com/google.rpc.QuotaFailure',
                            'violations': [
                                {
                                    'quotaMetric': 'generativelanguage.googleapis.com/generate_content_paid_tier_requests',
                                    'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel',
                                    'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash'},
                                    'quotaValue': '1000',
                                }
                            ],
                        },
                        {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '12s'},
                    ],
                }
            },
        ),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'provider_error_code': 'RESOURCE_EXHAUSTED', 'retry_after': 12.0},
    ),
    Case(
        # A real free-tier 429: no `Retry-After` header, the wait only in the body's `google.rpc.RetryInfo`.
        id='google-retry-info',
        model=_google,
        handler=_json(429, _GEMINI_FREE_TIER_RATE_LIMIT),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'provider_error_code': 'RESOURCE_EXHAUSTED', 'retry_after': 14.0},
    ),
    Case(
        # A response that carries `Retry-After` keeps it, and the body's `RetryInfo` is only the fallback.
        id='google-retry-info-after-header',
        model=_google,
        handler=_json(429, _GEMINI_FREE_TIER_RATE_LIMIT, headers={'retry-after': '7'}),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'retry_after': 7.0},
    ),
    Case(
        # An error chunk in a stream arrives with the open 200 stream's own headers, so only the body has the wait.
        id='google-stream-retry-info',
        model=_google,
        handler=_sse_data(_GEMINI_FREE_TIER_RATE_LIMIT),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'in_stream': True, 'retry_after': 14.0},
        stream=True,
    ),
    Case(
        # A `RetryInfo` that names no parsable protobuf `Duration` says nothing, and must not fail the mapping.
        id='google-retry-info-unparsable',
        model=_google,
        handler=_json(429, _google_retry_info_body('soon')),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'retry_after': None},
    ),
    Case(
        # A `Duration` that ends in `s` but holds no number before it is unparsable too.
        id='google-retry-info-non-numeric',
        model=_google,
        handler=_json(429, _google_retry_info_body('invalids')),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'retry_after': None},
    ),
    Case(
        # A protobuf `Duration` may carry a fraction of a second.
        id='google-retry-info-fractional-seconds',
        model=_google,
        handler=_json(429, _google_retry_info_body('0.5s')),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'retry_after': 0.5},
    ),
    Case(
        # Up to nine fractional digits, as a protobuf `Duration` allows.
        id='google-retry-info-nanoseconds',
        model=_google,
        handler=_json(429, _google_retry_info_body('1.000340012s')),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'retry_after': 1.000340012},
    ),
    Case(
        # A negative wait is meaningless, so it's dropped rather than reported.
        id='google-retry-info-negative',
        model=_google,
        handler=_json(429, _google_retry_info_body('-3s')),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'retry_after': None},
    ),
    Case(
        id='google-retry-info-infinite',
        model=_google,
        handler=_json(429, _google_retry_info_body('infs')),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'retry_after': None},
    ),
    Case(
        # A `Duration` always ends in `s`; a bare number is not one.
        id='google-retry-info-no-second-suffix',
        model=_google,
        handler=_json(429, _google_retry_info_body('14')),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'retry_after': None},
    ),
    Case(
        id='google-retry-info-not-a-string',
        model=_google,
        handler=_json(429, _google_retry_info_body(14)),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'retry_after': None},
    ),
    Case(
        # `retry-after-ms` and `Retry-After` outrank the body: only the fallback reads `RetryInfo`.
        id='google-retry-info-after-ms-header',
        model=_google,
        handler=_json(429, _google_retry_info_body('14s'), headers={'retry-after-ms': '7000'}),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'retry_after': 7.0},
    ),
    Case(
        # From https://github.com/ChatGPTNextWeb/NextChat/issues/5255.
        id='google-billing-not-enabled',
        model=_google,
        handler=_json(
            400,
            {
                'error': {
                    'code': 400,
                    'message': 'Gemini API free tier is not available in your country. Please enable billing on your '
                    'project in Google AI Studio.',
                    'status': 'FAILED_PRECONDITION',
                }
            },
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 400, 'provider_error_code': 'FAILED_PRECONDITION'},
    ),
    Case(
        id='google-overloaded',
        model=_google,
        handler=_json(503, {'error': {'code': 503, 'message': 'The model is overloaded.', 'status': 'UNAVAILABLE'}}),
        categories=_OVERLOADED,
        attrs={'status_code': 503, 'provider_error_code': 'UNAVAILABLE'},
    ),
    Case(
        id='google-context-window',
        model=_google,
        handler=_json(
            400,
            {
                'error': {
                    'code': 400,
                    'message': 'The input token count (1100010) exceeds the maximum number of tokens allowed (1048575).',
                    'status': 'INVALID_ARGUMENT',
                }
            },
        ),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 400, 'provider_error_code': 'INVALID_ARGUMENT'},
    ),
    Case(
        id='google-invalid-argument',
        model=_google,
        handler=_json(
            400, {'error': {'code': 400, 'message': 'Invalid value at `temperature`', 'status': 'INVALID_ARGUMENT'}}
        ),
        categories=_REJECTED,
        attrs={'status_code': 400, 'provider_error_code': 'INVALID_ARGUMENT'},
    ),
    Case(
        id='mistral-context-window',
        model=_mistral,
        handler=_json(
            400,
            {
                'object': 'error',
                'message': 'Prompt contains 150004 tokens and 0 draft tokens, too large for model with 131072 '
                'maximum context length',
                'type': 'invalid_request_invalid_args',
                'param': None,
                'code': '3051',
            },
        ),
        categories=_CONTEXT_WINDOW,
        attrs={
            'status_code': 400,
            'provider_error_code': '3051',
            'provider_error_type': 'invalid_request_invalid_args',
        },
    ),
    Case(
        id='mistral-context-window-prompt-too-long',
        model=_mistral,
        handler=_json(
            400,
            {
                'object': 'error',
                'message': 'Prompt 142251 > 131072 maximum context length',
                'type': 'invalid_request_prompt_too_long',
                'param': None,
                'code': '3059',
                'raw_status_code': 400,
            },
        ),
        categories=_CONTEXT_WINDOW,
        attrs={
            'status_code': 400,
            'provider_error_code': '3059',
            'provider_error_type': 'invalid_request_prompt_too_long',
        },
    ),
    Case(
        id='mistral-invalid-args',
        model=_mistral,
        handler=_json(
            400,
            {
                'object': 'error',
                'message': 'reasoning_effort none is not supported for this model, supported values: '
                "[<ReasoningEffort.high: 'high'>, <ReasoningEffort.low: 'low'>, <ReasoningEffort.medium: 'medium'>]",
                'type': 'invalid_request_invalid_args',
                'param': None,
                'code': '3051',
                'raw_status_code': 400,
            },
        ),
        categories=_REJECTED,
        attrs={
            'status_code': 400,
            'provider_error_code': '3051',
            'provider_error_type': 'invalid_request_invalid_args',
        },
    ),
    Case(
        id='mistral-invalid-args-structured-message',
        model=_mistral,
        handler=_json(
            422,
            {
                'object': 'error',
                'message': {'detail': [{'type': 'missing', 'loc': ['body', 'messages'], 'msg': 'Field required'}]},
                'type': 'invalid_request_invalid_args',
                'code': '3051',
            },
        ),
        categories=_REJECTED,
        attrs={'status_code': 422, 'provider_error_code': '3051'},
    ),
    Case(
        id='mistral-invalid-model',
        model=_mistral,
        handler=_json(400, _MISTRAL_INVALID_MODEL),
        categories=_NOT_FOUND,
        attrs={'status_code': 400, 'provider_error_code': '1500', 'provider_error_type': 'invalid_model'},
    ),
    Case(
        id='mistral-invalid-model-stream',
        model=_mistral,
        handler=_json(400, _MISTRAL_INVALID_MODEL),
        categories=_NOT_FOUND,
        attrs={'status_code': 400, 'provider_error_code': '1500', 'provider_error_type': 'invalid_model'},
        stream=True,
    ),
    Case(
        id='mistral-echoed-header-value-redacted',
        model=_mistral,
        handler=_reject_header,
        categories={ModelConnectionError},
        attrs={'message': "Illegal header value '[redacted]'"},
    ),
    Case(
        id='mistral-rate-limit',
        model=_mistral,
        handler=_json(429, {'object': 'error', 'message': 'Requests rate limit exceeded', 'type': 'rate_limited'}),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'provider_error_code': None, 'provider_error_type': 'rate_limited'},
    ),
    Case(
        id='mistral-context-window-token-budget-untouched',
        model=_mistral,
        handler=_json(
            429,
            {
                'object': 'error',
                'message': 'Rate limit exceeded',
                'type': 'rate_limited',
                'param': None,
                'code': '1300',
                'raw_status_code': 429,
            },
            headers={'x-ratelimit-limit-tokens-minute': '500000', 'x-ratelimit-remaining-tokens-minute': '500000'},
        ),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 429, 'provider_error_code': '1300', 'provider_error_type': 'rate_limited'},
    ),
    Case(
        id='mistral-rate-limit-token-budget-partly-used',
        model=_mistral,
        handler=_json(
            429,
            {
                'object': 'error',
                'message': 'Rate limit exceeded',
                'type': 'rate_limited',
                'param': None,
                'code': '1300',
                'raw_status_code': 429,
            },
            headers={'x-ratelimit-limit-tokens-minute': '500000', 'x-ratelimit-remaining-tokens-minute': '120000'},
        ),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'provider_error_code': '1300', 'provider_error_type': 'rate_limited'},
    ),
    Case(
        id='mistral-rate-limit-1300-without-headers',
        model=_mistral,
        handler=_json(
            429,
            {
                'object': 'error',
                'message': 'Rate limit exceeded',
                'type': 'rate_limited',
                'param': None,
                'code': '1300',
                'raw_status_code': 429,
            },
        ),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'provider_error_code': '1300', 'provider_error_type': 'rate_limited'},
    ),
    Case(
        id='mistral-non-json-error',
        model=_mistral,
        handler=lambda request: httpx2.Response(502, content=b'Bad Gateway', headers={'content-type': 'text/plain'}),
        categories={ModelHTTPError, ModelServerError},
        attrs={'status_code': 502, 'provider_error_code': None},
    ),
    Case(
        id='cohere-context-window',
        model=_cohere,
        handler=_json(
            400,
            {
                'id': 'bda42bf8-db3f-4c32-bb2c-f76466e42a1e',
                'message': 'too many tokens: size limit exceeded by 19296 tokens. Try using shorter or fewer inputs. '
                'The limit for this model is 132000 tokens.',
            },
        ),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 400},
    ),
    Case(
        id='ollama-cloud-context-window',
        model=_ollama,
        handler=_json(
            400,
            {
                'error': {
                    'message': 'prompt too long; exceeded max context length by 668997 tokens (ref: …)',
                    'type': 'invalid_request_error',
                    'param': None,
                    'code': None,
                }
            },
        ),
        categories=_CONTEXT_WINDOW,
        attrs={'status_code': 400, 'provider_error_code': None, 'provider_error_type': 'invalid_request_error'},
    ),
    Case(
        id='openai-unavailable',
        model=_openai,
        handler=_json(503, {'error': {'message': 'Service Unavailable', 'type': 'server_error'}}),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503},
    ),
    Case(
        id='openai-server-error',
        model=_openai,
        handler=_json(500, {'error': {'message': 'The server had an error', 'type': 'server_error'}}),
        categories={ModelHTTPError, ModelServerError},
        attrs={'status_code': 500, 'provider_error_type': 'server_error'},
    ),
    Case(
        id='openai-bad-gateway',
        model=_openai,
        handler=_json(502, {'error': {'message': 'Bad gateway', 'type': 'server_error'}}),
        categories={ModelHTTPError, ModelServerError},
        attrs={'status_code': 502},
    ),
    Case(
        id='openai-billing-hard-limit',
        model=_openai,
        handler=_json(
            400,
            {
                'error': {
                    'message': 'Billing hard limit has been reached',
                    'type': 'invalid_request_error',
                    'code': 'billing_hard_limit_reached',
                }
            },
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 400, 'provider_error_code': 'billing_hard_limit_reached'},
    ),
    Case(
        id='openai-stream-insufficient-quota',
        model=_openai,
        handler=_sse_data({'error': {'message': 'Quota exceeded', 'code': 'insufficient_quota'}}),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 429, 'in_stream': True, 'provider_error_code': 'insufficient_quota'},
        stream=True,
    ),
    Case(
        id='openai-credit-balance-exhausted',
        model=_openai,
        handler=_json(
            429,
            {'error': {'message': 'Limit reached', 'type': 'rate_limit_error', 'code': 'credit_balance_exhausted'}},
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 429, 'provider_error_code': 'credit_balance_exhausted'},
    ),
    Case(
        id='openai-organization-spend-limit-exceeded',
        model=_openai,
        handler=_json(
            429,
            {
                'error': {
                    'message': 'Limit reached',
                    'type': 'rate_limit_error',
                    'code': 'organization_spend_limit_exceeded',
                }
            },
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 429, 'provider_error_code': 'organization_spend_limit_exceeded'},
    ),
    Case(
        id='openai-project-spend-limit-exceeded',
        model=_openai,
        handler=_json(
            429,
            {
                'error': {
                    'message': 'Limit reached',
                    'type': 'rate_limit_error',
                    'code': 'project_spend_limit_exceeded',
                }
            },
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 429, 'provider_error_code': 'project_spend_limit_exceeded'},
    ),
    Case(
        id='openai-organization-usage-limit-exceeded',
        model=_openai,
        handler=_json(
            429,
            {
                'error': {
                    'message': 'Limit reached',
                    'type': 'rate_limit_error',
                    'code': 'organization_usage_limit_exceeded',
                }
            },
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 429, 'provider_error_code': 'organization_usage_limit_exceeded'},
    ),
    Case(
        id='openai-chatgpt-usage-limit-reached',
        model=_openai_responses,
        handler=_json(
            429,
            {
                'error': {
                    'type': 'usage_limit_reached',
                    'plan_type': 'plus',
                    'resets_at': 1796100000,
                    'limit_window_minutes': 300,
                }
            },
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 429, 'provider_error_type': 'usage_limit_reached'},
    ),
    Case(
        id='openai-too-many-requests',
        model=_openai,
        handler=_json(
            429,
            {
                'error': {
                    'message': 'No capacity',
                    'type': 'too_many_requests',
                    'code': 'no_capacity',
                }
            },
        ),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'provider_error_code': 'no_capacity'},
    ),
    Case(
        id='openai-stream-credit-balance-exhausted',
        model=_openai,
        handler=_sse_data({'error': {'message': 'No credits left', 'code': 'credit_balance_exhausted'}}),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 429, 'in_stream': True, 'provider_error_code': 'credit_balance_exhausted'},
        stream=True,
    ),
    Case(
        id='openai-stream-server-is-overloaded',
        model=_openai,
        handler=_sse_data(
            {
                'error': {
                    'message': 'Slow down',
                    'code': 'server_is_overloaded',
                    'type': 'service_unavailable_error',
                }
            }
        ),
        categories=_OVERLOADED,
        attrs={'status_code': 503, 'in_stream': True, 'provider_error_code': 'server_is_overloaded'},
        stream=True,
    ),
    Case(
        id='openai-stream-slow-down',
        model=_openai,
        handler=_sse_data({'error': {'message': 'Slow down', 'code': 'slow_down', 'type': 'rate_limit_error'}}),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'in_stream': True, 'provider_error_type': 'rate_limit_error'},
        stream=True,
    ),
    Case(
        id='openai-stream-too-many-requests',
        model=_openai,
        handler=_sse_data({'error': {'message': 'No capacity', 'type': 'too_many_requests', 'code': 'no_capacity'}}),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={
            'status_code': 429,
            'in_stream': True,
            'provider_error_code': 'no_capacity',
            'provider_error_type': 'too_many_requests',
        },
        stream=True,
    ),
    Case(
        id='openai-stream-server-error',
        model=_openai,
        handler=_sse_data({'error': {'message': 'The server had an error', 'code': 'server_error'}}),
        categories={ModelHTTPError, ModelServerError},
        attrs={'status_code': 500, 'in_stream': True, 'provider_error_code': 'server_error'},
        stream=True,
    ),
    Case(
        id='openai-stream-unavailable',
        model=_openai,
        handler=_sse_data({'error': {'message': 'Service unavailable', 'code': 'service_unavailable'}}),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503, 'in_stream': True, 'provider_error_code': 'service_unavailable'},
        stream=True,
    ),
    Case(
        id='openrouter-body-insufficient-credits',
        model=_openrouter,
        handler=_json(200, {'error': {'code': 402, 'message': 'Insufficient credits'}}),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 402, 'provider_error_code': '402'},
        has_cause=False,
    ),
    Case(
        id='openrouter-body-bad-gateway',
        model=_openrouter,
        handler=_json(200, {'error': {'code': 502, 'message': 'Provider returned error'}}),
        categories={ModelHTTPError, ModelServerError},
        attrs={'status_code': 502, 'provider_error_code': '502'},
        has_cause=False,
    ),
    Case(
        id='anthropic-billing-error',
        model=_anthropic,
        handler=_json(402, {'type': 'error', 'error': {'type': 'billing_error', 'message': 'Billing issue'}}),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 402, 'provider_error_type': 'billing_error'},
    ),
    Case(
        id='anthropic-credit-balance',
        model=_anthropic,
        handler=_json(
            400,
            {
                'type': 'error',
                'error': {
                    'type': 'invalid_request_error',
                    'message': 'Your credit balance is too low to access the Anthropic API. Please go to Plans & '
                    'Billing to upgrade or purchase credits.',
                },
            },
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 400, 'provider_error_type': 'invalid_request_error'},
    ),
    Case(
        id='anthropic-spend-cap',
        model=_anthropic,
        # The tier spend cap is a `rate_limit_error` without `retry-after` that lasts until the next month, as
        # https://platform.claude.com/docs/en/api/rate-limits#reaching-your-spend-cap documents it.
        handler=_json(
            429,
            {
                'type': 'error',
                'error': {
                    'type': 'rate_limit_error',
                    'message': 'You have reached your API usage limits: your organization has crossed its monthly API '
                    "usage threshold, set based on your organization's API tier. You will regain access on 2026-09-01 "
                    'at 00:00 UTC.',
                    'details': {'error_code': 'enforced_spend_limit_reached'},
                },
                'request_id': 'req_018EeWyXxfu5pfWkrYcMdjWG',
            },
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={
            'status_code': 429,
            'provider_error_type': 'rate_limit_error',
            'provider_error_code': None,
            'retry_after': None,
        },
    ),
    Case(
        id='anthropic-stream-spend-cap',
        model=_anthropic,
        handler=_sse(
            _ANTHROPIC_MESSAGE_START,
            (
                'error',
                {
                    'type': 'error',
                    'error': {
                        'type': 'rate_limit_error',
                        'message': 'You have reached your API usage limits.',
                        'details': {'error_code': 'enforced_spend_limit_reached'},
                    },
                },
            ),
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 429, 'in_stream': True, 'provider_error_type': 'rate_limit_error', 'retry_after': None},
        stream=True,
    ),
    Case(
        id='anthropic-ramp-limit',
        model=_anthropic,
        # Also a `rate_limit_error` with a `details.error_code`, but one that waiting lifts.
        handler=_json(
            429,
            {
                'type': 'error',
                'error': {
                    'type': 'rate_limit_error',
                    'message': 'Ramp limit exceeded',
                    'details': {'error_code': 'ramp_limit_exceeded'},
                },
            },
            headers={'retry-after': '5'},
        ),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={
            'status_code': 429,
            'provider_error_type': 'rate_limit_error',
            'provider_error_code': None,
            'retry_after': 5.0,
        },
    ),
    # https://platform.claude.com/docs/en/api/rate-limits#setting-your-own-spend-limit documents how the message of
    # a spend limit the user set starts.
    Case(
        id='anthropic-spend-limit',
        model=_anthropic,
        handler=_json(
            400,
            {
                'type': 'error',
                'error': {
                    'type': 'invalid_request_error',
                    'message': 'You have reached your specified API usage limits. You will regain access on '
                    '2026-12-01 at 00:00 UTC.',
                },
            },
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 400, 'provider_error_type': 'invalid_request_error'},
    ),
    Case(
        id='anthropic-workspace-spend-limit',
        model=_anthropic,
        handler=_json(
            400,
            {
                'type': 'error',
                'error': {
                    'type': 'invalid_request_error',
                    'message': 'You have reached your specified workspace API usage limits. You will regain access on '
                    '2026-12-01 at 00:00 UTC.',
                },
            },
        ),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 400, 'provider_error_type': 'invalid_request_error'},
    ),
    Case(
        id='anthropic-api-error',
        model=_anthropic,
        handler=_json(500, {'type': 'error', 'error': {'type': 'api_error', 'message': 'Internal server error'}}),
        categories={ModelHTTPError, ModelServerError},
        attrs={'status_code': 500, 'provider_error_type': 'api_error'},
    ),
    Case(
        id='anthropic-unavailable',
        model=_anthropic,
        handler=_json(503, {'type': 'error', 'error': {'type': 'api_error', 'message': 'Service unavailable'}}),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503},
    ),
    Case(
        id='anthropic-stream-rate-limit',
        model=_anthropic,
        handler=_sse(
            _ANTHROPIC_MESSAGE_START,
            ('error', {'type': 'error', 'error': {'type': 'rate_limit_error', 'message': 'Rate limited'}}),
        ),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'in_stream': True, 'provider_error_type': 'rate_limit_error'},
        stream=True,
    ),
    Case(
        id='groq-unavailable',
        model=_groq,
        handler=_json(503, {'error': {'message': 'Service Unavailable', 'type': 'internal_server_error'}}),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503},
    ),
    Case(
        id='groq-server-error',
        model=_groq,
        handler=_json(500, {'error': {'message': 'Internal Server Error', 'type': 'internal_server_error'}}),
        categories={ModelHTTPError, ModelServerError},
        attrs={'status_code': 500},
    ),
    Case(
        id='google-unavailable',
        model=_google,
        handler=_json(
            503, {'error': {'code': 503, 'message': 'The service is currently unavailable.', 'status': 'UNAVAILABLE'}}
        ),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503, 'provider_error_code': 'UNAVAILABLE'},
    ),
    Case(
        id='google-internal',
        model=_google,
        handler=_json(
            500, {'error': {'code': 500, 'message': 'An internal error has occurred.', 'status': 'INTERNAL'}}
        ),
        categories={ModelHTTPError, ModelServerError},
        attrs={'status_code': 500, 'provider_error_code': 'INTERNAL'},
    ),
    Case(
        id='google-deadline-exceeded',
        model=_google,
        handler=_json(
            504,
            {
                'error': {
                    'code': 504,
                    'message': 'Deadline expired before operation could complete.',
                    'status': 'DEADLINE_EXCEEDED',
                }
            },
        ),
        categories={ModelHTTPError, ModelServerError},
        attrs={'status_code': 504, 'provider_error_code': 'DEADLINE_EXCEEDED'},
    ),
    Case(
        id='google-stream-unavailable',
        model=_google,
        handler=_sse_data(
            {'error': {'code': 503, 'message': 'The service is currently unavailable.', 'status': 'UNAVAILABLE'}}
        ),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503, 'in_stream': True, 'provider_error_code': 'UNAVAILABLE'},
        stream=True,
    ),
    Case(
        id='google-stream-internal',
        model=_google,
        handler=_sse_data({'error': {'code': 500, 'message': 'An internal error has occurred.', 'status': 'INTERNAL'}}),
        categories={ModelHTTPError, ModelServerError},
        attrs={'status_code': 500, 'in_stream': True, 'provider_error_code': 'INTERNAL'},
        stream=True,
    ),
    Case(
        id='mistral-unavailable',
        model=_mistral,
        handler=_json(503, {'object': 'error', 'message': 'Service unavailable', 'type': 'service_unavailable'}),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503},
    ),
    Case(
        # A 529 is overloaded by its status alone, even when neither the body's type nor its message says so.
        id='mistral-status-529',
        model=_mistral,
        handler=_json(529, {'object': 'error', 'message': 'Please try again later', 'type': 'unknown_error'}),
        categories=_OVERLOADED,
        attrs={'status_code': 529},
    ),
    Case(
        id='mistral-payment-required',
        model=_mistral,
        handler=_json(402, {'object': 'error', 'message': 'Payment required', 'type': 'payment_required'}),
        categories={ModelHTTPError, ModelQuotaExceededError},
        attrs={'status_code': 402},
    ),
    Case(
        id='cohere-server-error',
        model=_cohere,
        handler=_json(500, {'id': 'x', 'message': 'internal server error'}),
        categories={ModelHTTPError, ModelServerError},
        attrs={'status_code': 500},
    ),
    Case(
        id='cohere-unavailable',
        model=_cohere,
        handler=_json(503, {'id': 'x', 'message': 'service unavailable'}),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503},
    ),
    Case(
        id='openai-invalid-api-key',
        model=_openai,
        handler=_json(
            401,
            {
                'error': {
                    'message': 'Incorrect API key provided: sk-test. You can find your API key at '
                    'https://platform.openai.com/account/api-keys.',
                    'type': 'invalid_request_error',
                    'param': None,
                    'code': 'invalid_api_key',
                }
            },
        ),
        categories=_AUTHENTICATION,
        attrs={'status_code': 401, 'provider_error_code': 'invalid_api_key'},
    ),
    Case(
        id='openai-unsupported-country',
        model=_openai,
        handler=_json(
            403,
            {
                'error': {
                    'message': 'Country, region, or territory not supported',
                    'type': 'request_forbidden',
                    'param': None,
                    'code': 'unsupported_country_region_territory',
                }
            },
        ),
        categories=_AUTHENTICATION,
        attrs={'status_code': 403, 'provider_error_code': 'unsupported_country_region_territory'},
    ),
    Case(
        id='openai-model-not-found',
        model=_openai,
        handler=_json(
            404,
            {
                'error': {
                    'message': 'The model `gpt-5.2` does not exist or you do not have access to it.',
                    'type': 'invalid_request_error',
                    'param': None,
                    'code': 'model_not_found',
                }
            },
        ),
        categories=_NOT_FOUND,
        attrs={'status_code': 404, 'provider_error_code': 'model_not_found'},
    ),
    Case(
        # Its code says what it is, whatever status it comes with.
        id='openai-model-not-found-400',
        model=_openai,
        handler=_json(
            400,
            {
                'error': {
                    'message': "The requested model 'gpt-5.2' does not exist.",
                    'type': 'invalid_request_error',
                    'param': 'model',
                    'code': 'model_not_found',
                }
            },
        ),
        categories=_NOT_FOUND,
        attrs={'status_code': 400, 'provider_error_code': 'model_not_found'},
    ),
    Case(
        id='openai-bad-request',
        model=_openai,
        handler=_json(
            400,
            {
                'error': {
                    'message': "Invalid value for 'temperature': expected a number.",
                    'type': 'invalid_request_error',
                    'param': 'temperature',
                    'code': None,
                }
            },
        ),
        categories=_REJECTED,
        attrs={'status_code': 400, 'provider_error_type': 'invalid_request_error'},
    ),
    Case(
        id='openai-unprocessable',
        model=_openai,
        handler=_json(422, {'error': {'message': 'Unprocessable entity', 'type': 'invalid_request_error'}}),
        categories=_REJECTED,
        attrs={'status_code': 422},
    ),
    Case(
        id='openai-conflict',
        model=_openai,
        handler=_json(409, {'error': {'message': 'Conflict', 'type': 'invalid_request_error'}}),
        categories={ModelHTTPError},
        attrs={'status_code': 409},
    ),
    Case(
        # An in-stream one gets no status, only the category.
        id='openai-stream-model-not-found',
        model=_openai,
        handler=_sse_data({'error': {'message': 'The model does not exist.', 'code': 'model_not_found'}}),
        categories={ModelRequestRejectedError, ModelNotFoundError},
        attrs={'in_stream': True, 'provider_error_code': 'model_not_found'},
        stream=True,
    ),
    Case(
        id='openrouter-body-unauthorized',
        model=_openrouter,
        handler=_json(200, {'error': {'code': 401, 'message': 'No auth credentials found'}}),
        categories=_AUTHENTICATION,
        attrs={'status_code': 401, 'provider_error_code': '401'},
        has_cause=False,
    ),
    Case(
        # OpenRouter sends flagged input as a 403 with the moderation result; it's not a credentials problem.
        id='openrouter-http-moderation',
        model=_openrouter,
        handler=_json(
            403,
            {
                'error': {
                    'code': 403,
                    'message': 'openai/gpt-5.2 requires moderation',
                    'metadata': {
                        'reasons': ['violence'],
                        'flagged_input': 'How do I...',
                        'provider_name': 'OpenAI',
                        'model_slug': 'openai/gpt-5.2',
                    },
                }
            },
        ),
        categories=_REJECTED,
        attrs={'status_code': 403},
    ),
    Case(
        id='openrouter-body-moderation',
        model=_openrouter,
        handler=_json(
            200,
            {
                'error': {
                    'code': 403,
                    'message': 'openai/gpt-5.2 requires moderation',
                    'metadata': {
                        'reasons': ['violence'],
                        'flagged_input': 'How do I...',
                        'provider_name': 'OpenAI',
                        'model_slug': 'openai/gpt-5.2',
                    },
                }
            },
        ),
        categories=_REJECTED,
        attrs={'status_code': 403, 'provider_error_code': '403'},
        has_cause=False,
    ),
    Case(
        id='openrouter-http-forbidden',
        model=_openrouter,
        handler=_json(403, {'error': {'code': 403, 'message': 'Forbidden'}}),
        categories=_AUTHENTICATION,
        attrs={'status_code': 403},
    ),
    Case(
        id='openrouter-http-bad-request',
        model=_openrouter,
        handler=_json(400, {'error': {'code': 400, 'message': 'Provider returned error'}}),
        categories=_REJECTED,
        attrs={'status_code': 400},
    ),
    Case(
        id='anthropic-authentication',
        model=_anthropic,
        handler=_json(
            401, {'type': 'error', 'error': {'type': 'authentication_error', 'message': 'invalid x-api-key'}}
        ),
        categories=_AUTHENTICATION,
        attrs={'status_code': 401, 'provider_error_type': 'authentication_error'},
    ),
    Case(
        id='anthropic-permission',
        model=_anthropic,
        handler=_json(
            403,
            {
                'type': 'error',
                'error': {
                    'type': 'permission_error',
                    'message': 'Your API key does not have permission to use the specified resource.',
                },
            },
        ),
        categories=_AUTHENTICATION,
        attrs={'status_code': 403, 'provider_error_type': 'permission_error'},
    ),
    Case(
        id='anthropic-not-found',
        model=_anthropic,
        handler=_json(
            404, {'type': 'error', 'error': {'type': 'not_found_error', 'message': 'model: claude-sonnet-4-5'}}
        ),
        categories=_NOT_FOUND,
        attrs={'status_code': 404, 'provider_error_type': 'not_found_error'},
    ),
    Case(
        id='anthropic-invalid-request',
        model=_anthropic,
        handler=_json(
            400,
            {
                'type': 'error',
                'error': {
                    'type': 'invalid_request_error',
                    'message': 'messages: text content blocks must be non-empty',
                },
            },
        ),
        categories=_REJECTED,
        attrs={'status_code': 400, 'provider_error_type': 'invalid_request_error'},
    ),
    Case(
        id='anthropic-request-too-large',
        model=_anthropic,
        handler=_json(
            413,
            {'type': 'error', 'error': {'type': 'request_too_large', 'message': 'Request exceeds the maximum size'}},
        ),
        categories=_REJECTED,
        attrs={'status_code': 413, 'provider_error_type': 'request_too_large'},
    ),
    Case(
        id='anthropic-stream-invalid-request',
        model=_anthropic,
        handler=_sse(
            _ANTHROPIC_MESSAGE_START,
            ('error', {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'Invalid request'}}),
        ),
        categories=_REJECTED,
        attrs={'status_code': 400, 'in_stream': True, 'provider_error_type': 'invalid_request_error'},
        stream=True,
    ),
    Case(
        id='groq-model-not-found',
        model=_groq,
        handler=_json(
            404,
            {
                'error': {
                    'message': 'The model `llama-3.3-70b-versatile` does not exist or you do not have access to it.',
                    'type': 'invalid_request_error',
                    'code': 'model_not_found',
                }
            },
        ),
        categories=_NOT_FOUND,
        attrs={'status_code': 404, 'provider_error_code': 'model_not_found'},
    ),
    Case(
        id='groq-invalid-api-key',
        model=_groq,
        handler=_json(
            401,
            {'error': {'message': 'Invalid API Key', 'type': 'invalid_request_error', 'code': 'invalid_api_key'}},
        ),
        categories=_AUTHENTICATION,
        attrs={'status_code': 401, 'provider_error_code': 'invalid_api_key'},
    ),
    Case(
        # Gemini sends an invalid API key as `INVALID_ARGUMENT`; the error's `reason` says what it is.
        id='google-api-key-invalid',
        model=_google,
        handler=_json(
            400,
            {
                'error': {
                    'code': 400,
                    'message': 'API key not valid. Please pass a valid API key.',
                    'status': 'INVALID_ARGUMENT',
                    'details': [
                        {
                            '@type': 'type.googleapis.com/google.rpc.ErrorInfo',
                            'reason': 'API_KEY_INVALID',
                            'domain': 'googleapis.com',
                            'metadata': {'service': 'generativelanguage.googleapis.com'},
                        }
                    ],
                }
            },
        ),
        categories=_AUTHENTICATION,
        attrs={'status_code': 400, 'provider_error_code': 'INVALID_ARGUMENT'},
    ),
    Case(
        id='google-permission-denied',
        model=_google,
        handler=_json(
            403,
            {
                'error': {
                    'code': 403,
                    'message': "Method doesn't allow unregistered callers.",
                    'status': 'PERMISSION_DENIED',
                    'details': [{'@type': 'type.googleapis.com/google.rpc.Help', 'links': []}],
                }
            },
        ),
        categories=_AUTHENTICATION,
        attrs={'status_code': 403, 'provider_error_code': 'PERMISSION_DENIED'},
    ),
    Case(
        id='google-unauthenticated',
        model=_google,
        handler=_json(
            401,
            {
                'error': {
                    'code': 401,
                    'message': 'Request had invalid authentication credentials.',
                    'status': 'UNAUTHENTICATED',
                }
            },
        ),
        categories=_AUTHENTICATION,
        attrs={'status_code': 401, 'provider_error_code': 'UNAUTHENTICATED'},
    ),
    Case(
        id='google-not-found',
        model=_google,
        handler=_json(
            404,
            {
                'error': {
                    'code': 404,
                    'message': 'models/gemini-2.5-flash is not found for API version v1beta, or is not supported for '
                    'generateContent.',
                    'status': 'NOT_FOUND',
                }
            },
        ),
        categories=_NOT_FOUND,
        attrs={'status_code': 404, 'provider_error_code': 'NOT_FOUND'},
    ),
    Case(
        id='google-failed-precondition',
        model=_google,
        handler=_json(
            400,
            {
                'error': {
                    'code': 400,
                    'message': 'User location is not supported for the API use.',
                    'status': 'FAILED_PRECONDITION',
                }
            },
        ),
        categories=_REJECTED,
        attrs={'status_code': 400, 'provider_error_code': 'FAILED_PRECONDITION'},
    ),
    Case(
        id='mistral-unauthorized',
        model=_mistral,
        handler=_json(401, {'detail': 'Unauthorized'}),
        categories=_AUTHENTICATION,
        attrs={'status_code': 401},
    ),
    Case(
        id='mistral-unprocessable',
        model=_mistral,
        handler=_json(
            422,
            {
                'object': 'error',
                'message': {'detail': [{'type': 'missing', 'loc': ['body', 'messages'], 'msg': 'Field required'}]},
                'type': 'invalid_request_message_order',
                'code': '3230',
            },
        ),
        categories=_REJECTED,
        attrs={'status_code': 422, 'provider_error_code': '3230'},
    ),
    Case(
        id='cohere-unauthorized',
        model=_cohere,
        handler=_json(401, {'id': 'x', 'message': 'invalid api token'}),
        categories=_AUTHENTICATION,
        attrs={'status_code': 401},
    ),
    Case(
        id='cohere-not-found',
        model=_cohere,
        handler=_json(404, {'id': 'x', 'message': "model 'command-r7b-12-2024' not found"}),
        categories=_NOT_FOUND,
        attrs={'status_code': 404},
    ),
    Case(
        id='cohere-bad-request',
        model=_cohere,
        handler=_json(400, {'id': 'x', 'message': 'invalid request: message must be at least 1 token long'}),
        categories=_REJECTED,
        attrs={'status_code': 400},
    ),
    Case(
        id='openai-transport-gave-up',
        model=_openai,
        handler=_gave_up(503),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503, 'body': None},
    ),
    Case(
        id='openai-transport-gave-up-stream',
        model=_openai,
        handler=_gave_up(503),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503},
        stream=True,
    ),
    Case(
        id='openrouter-transport-gave-up',
        model=_openrouter,
        handler=_gave_up(503),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503, 'body': None},
    ),
    Case(
        id='openrouter-transport-gave-up-stream',
        model=_openrouter,
        handler=_gave_up(503),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503},
        stream=True,
    ),
    Case(
        id='anthropic-transport-gave-up',
        model=_anthropic,
        handler=_gave_up(503),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503, 'body': None},
    ),
    Case(
        id='anthropic-transport-gave-up-stream',
        model=_anthropic,
        handler=_gave_up(503),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503},
        stream=True,
    ),
    Case(
        id='groq-transport-gave-up',
        model=_groq,
        handler=_gave_up(503),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503, 'body': None},
    ),
    Case(
        id='groq-transport-gave-up-stream',
        model=_groq,
        handler=_gave_up(503),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503},
        stream=True,
    ),
    Case(
        id='google-transport-gave-up',
        model=_google,
        handler=_gave_up(503),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503, 'body': None},
    ),
    Case(
        id='google-transport-gave-up-stream',
        model=_google,
        handler=_gave_up(503),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503},
        stream=True,
    ),
    Case(
        # The status a retrying transport gave up on still carries Gemini's body, and so its `RetryInfo` wait.
        id='google-transport-gave-up-retry-info',
        model=_google,
        handler=_gave_up(429, content=json.dumps(_GEMINI_FREE_TIER_RATE_LIMIT).encode()),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'retry_after': 14.0},
    ),
    Case(
        id='mistral-transport-gave-up',
        model=_mistral,
        handler=_gave_up(503),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503, 'body': None},
    ),
    Case(
        id='mistral-transport-gave-up-stream',
        model=_mistral,
        handler=_gave_up(503),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503},
        stream=True,
    ),
    Case(
        id='cohere-transport-gave-up',
        model=_cohere,
        handler=_gave_up(503),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503, 'body': None},
    ),
    Case(
        id='cohere-transport-gave-up-stream',
        model=_cohere,
        handler=_gave_up(503),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503, 'body': None},
        stream=True,
    ),
    Case(
        id='openai-transport-gave-up-unread-body',
        model=_openai,
        handler=_gave_up(503, content=b'{"error": "unavailable"}', read=False),
        categories={ModelHTTPError, ModelUnavailableError},
        attrs={'status_code': 503, 'body': None},
    ),
    Case(
        id='openai-transport-gave-up-text-body',
        model=_openai,
        handler=_gave_up(503, content=b'upstream overloaded'),
        categories=_OVERLOADED,
        attrs={'status_code': 503, 'body': 'upstream overloaded'},
    ),
    Case(
        id='openai-transport-gave-up-json-body',
        model=_openai,
        handler=_gave_up(500, content=b'{"error": "boom"}'),
        categories={ModelHTTPError, ModelServerError},
        attrs={'status_code': 500, 'body': {'error': 'boom'}},
    ),
    Case(
        id='openai-transport-gave-up-rate-limit',
        model=_openai,
        handler=_gave_up(429, headers={'retry-after': '3'}),
        categories={ModelHTTPError, ModelRateLimitError},
        attrs={'status_code': 429, 'retry_after': 3.0},
    ),
]


CASES.extend(
    replace(case, id=case.id.replace('google-', 'google-interactions-', 1), model=_google_interactions)
    for case in list(CASES)
    # The stream cases send GenerateContent's error chunk, which an Interactions stream never carries.
    if case.model is _google
    and case.id not in ('google-stream-unavailable', 'google-stream-internal', 'google-stream-retry-info')
)
CASES.extend(
    [
        Case(
            # Google's API layer answers an Interactions request it rejects, like this invalid key, with its error in a
            # list, as recorded in `tests/test_retrying_transport_error_categories.py`.
            id='google-interactions-api-key-invalid-in-list',
            model=_google_interactions,
            handler=_json(
                400,
                [
                    {
                        'error': {
                            'code': 400,
                            'message': 'API key not valid. Please pass a valid API key.',
                            'status': 'INVALID_ARGUMENT',
                            'details': [
                                {
                                    '@type': 'type.googleapis.com/google.rpc.ErrorInfo',
                                    'reason': 'API_KEY_INVALID',
                                    'domain': 'googleapis.com',
                                }
                            ],
                        }
                    }
                ],
            ),
            categories=_AUTHENTICATION,
            attrs={'status_code': 400, 'provider_error_code': 'INVALID_ARGUMENT'},
        ),
        Case(
            id='google-interactions-connection',
            model=_google_interactions,
            handler=_raise('connect'),
            categories={ModelConnectionError},
            attrs={'phase': 'connect'},
        ),
        Case(
            id='google-interactions-echoed-header-value-redacted',
            model=_google_interactions,
            handler=_reject_header,
            categories={ModelConnectionError},
            attrs={'message': "Illegal header value '[redacted]'"},
        ),
        Case(
            id='google-interactions-timeout',
            model=_google_interactions,
            handler=_raise('timeout'),
            categories={ModelConnectionError, ModelTimeoutError},
            attrs={'phase': 'read'},
        ),
        Case(
            id='google-interactions-stream-unavailable',
            model=_google_interactions,
            handler=_sse_data({'event_type': 'error', 'error': {'code': '503', 'message': 'Service unavailable'}}),
            categories={ModelHTTPError, ModelUnavailableError},
            attrs={'status_code': 503, 'in_stream': True, 'provider_error_code': '503'},
            stream=True,
            has_cause=False,
        ),
        Case(
            id='google-interactions-stream-internal',
            model=_google_interactions,
            handler=_sse_data(
                {'event_type': 'error', 'error': {'code': '500', 'message': 'An internal error occurred'}}
            ),
            categories={ModelHTTPError, ModelServerError},
            attrs={'status_code': 500, 'in_stream': True, 'provider_error_code': '500'},
            stream=True,
            has_cause=False,
        ),
    ]
)


_LEGACY_GOOGLE_TRANSPORT_ERRORS: list[tuple[Literal['connect', 'timeout'], set[type[ModelAPIError]], str]] = [
    ('connect', {ModelConnectionError}, 'connect'),
    ('timeout', {ModelConnectionError, ModelTimeoutError}, 'read'),
]
_LEGACY_ERROR_BODY_BREAKING_OFF: list[tuple[Literal['protocol', 'timeout'], set[type[ModelAPIError]]]] = [
    ('protocol', {ModelConnectionError}),
    ('timeout', {ModelConnectionError, ModelTimeoutError}),
]

# A deprecated legacy `httpx.AsyncClient` raises its own errors, which these SDKs let through unwrapped as they do
# `httpx2`'s: a status a retrying transport gave up on, and, on Google, a connection error or a timeout. On `openai`,
# a legacy connection error is wrapped in its `APIConnectionError`, except while it reads a streamed error's body.
CASES.extend(
    [
        *(
            Case(
                id=f'{name}-legacy-transport-gave-up-rate-limit{"-stream" if stream else ""}',
                model=model,
                handler=_gave_up(429, headers={'retry-after': '3'}),
                categories={ModelHTTPError, ModelRateLimitError},
                attrs={'status_code': 429, 'retry_after': 3.0},
                stream=stream,
            )
            for name, model in [
                ('google', _legacy_google),
                ('openai', _legacy_openai),
                ('openai-responses', _legacy_openai_responses),
            ]
            for stream in (False, True)
        ),
        *(
            Case(
                id=f'google-legacy-{kind}{"-stream" if stream else ""}',
                model=_legacy_google,
                handler=_raise(kind),
                categories=categories,
                attrs={'phase': phase},
                stream=stream,
            )
            for kind, categories, phase in _LEGACY_GOOGLE_TRANSPORT_ERRORS
            for stream in (False, True)
        ),
        *(
            Case(
                id=f'{name}-legacy-stream-error-body-{kind}',
                model=model,
                handler=_error_body_breaking_off(kind),
                categories=categories,
                attrs={'phase': 'read', 'message': 'failed'},
                stream=True,
            )
            for name, model in [('openai', _legacy_openai), ('openai-responses', _legacy_openai_responses)]
            for kind, categories in _LEGACY_ERROR_BODY_BREAKING_OFF
        ),
    ]
)


_MAX_GROUP_SIZE: dict[str, int] = {'cohere': 1}


def _group_cases_by_model(cases: list[Case], *, chunk_size: int = 8) -> list[tuple[str, tuple[Case, ...]]]:
    grouped: dict[str, list[Case]] = {}
    for case in cases:
        grouped.setdefault(case.model.__name__.lstrip('_'), []).append(case)
    result: list[tuple[str, tuple[Case, ...]]] = []
    for provider, group in grouped.items():
        limit = _MAX_GROUP_SIZE.get(provider, chunk_size)
        if len(group) <= limit:
            result.append((provider, tuple(group)))
        else:
            for idx in range(0, len(group), limit):
                result.append((f'{provider}-{idx // limit}', tuple(group[idx : idx + limit])))
    return result


_GROUPED_CASES = _group_cases_by_model(CASES)


@pytest.mark.parametrize(
    ('provider', 'cases'),
    _GROUPED_CASES,
    ids=[provider for provider, _ in _GROUPED_CASES],
)
async def test_http_provider_error_category(allow_model_requests: None, provider: str, cases: tuple[Case, ...]):
    del provider
    for case in cases:
        agent = Agent(case.model(case.handler))
        with pytest.raises(ModelAPIError) as exc_info:
            if case.stream:
                # The error arrives before the first output part, while the stream is being opened.
                async with agent.run_stream('hello'):
                    pass
            else:
                await agent.run('hello')

        exc = exc_info.value
        assert {cls for cls in _CATEGORIES if isinstance(exc, cls)} == case.categories, case.id
        for attr, expected in case.attrs.items():
            assert getattr(exc, attr) == expected, f'{case.id}: {attr}'
        assert (exc.__cause__ is not None) == case.has_cause, case.id


_LEGACY_GOOGLE_ERRORS = [
    pytest.param(_gave_up(429), ModelRateLimitError, 'HTTPStatusError', id='gave-up-rate-limit'),
    pytest.param(_raise('connect'), ModelConnectionError, 'ConnectError', id='connect'),
    pytest.param(_raise('timeout'), ModelTimeoutError, 'ReadTimeout', id='timeout'),
]
"""Each with the legacy `httpx` error it causes, by name: legacy `httpx` is only importable with the provider SDKs."""


@pytest.mark.parametrize(('handler', 'expected', 'cause'), _LEGACY_GOOGLE_ERRORS)
async def test_google_legacy_client_count_tokens_error_category(
    allow_model_requests: None, handler: Handler, expected: type[ModelAPIError], cause: str
):
    """`count_tokens` maps a legacy `httpx.AsyncClient`'s errors like a request does."""
    with pytest.raises(ModelAPIError) as exc_info:
        await _legacy_google(handler).count_tokens(
            [ModelRequest.user_text_prompt('hello')], None, ModelRequestParameters()
        )

    assert isinstance(exc_info.value, expected)
    assert isinstance(exc_info.value, ModelTimeoutError) == (expected is ModelTimeoutError)
    assert isinstance(exc_info.value.__cause__, getattr(httpx, cause))


async def test_google_legacy_client_error_mid_stream(allow_model_requests: None):
    """A legacy transport error raised while the streamed body is read is mapped too, not only on opening it."""

    chunk = {'candidates': [{'content': {'role': 'model', 'parts': [{'text': 'Hel'}]}, 'index': 0}]}

    def handler(request: httpx.Request) -> httpx.Response:
        stream = _legacy_body_breaking_off(f'data: {json.dumps(chunk)}\r\n\r\n'.encode(), httpx.ReadError('reset'))
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, stream=stream)

    with pytest.raises(ModelConnectionError) as exc_info:
        async with Agent(_legacy_google(handler)).run_stream('hello') as result:
            await result.get_output()

    assert isinstance(exc_info.value.__cause__, httpx.ReadError)


@pytest.mark.parametrize('model', [_legacy_google, _legacy_openai_responses], ids=['google', 'openai-responses'])
async def test_legacy_client_batch_status_error_category(allow_model_requests: None, model: Callable[[Handler], Model]):
    """Checking on a batch maps a status a legacy client's retrying transport gave up on like a request does."""
    batch_model = model(_gave_up(429))
    request = BatchRequest(custom_id='item', messages=[ModelRequest.user_text_prompt('hello')])
    batch = Batch(
        id='batches/item',
        model_name=batch_model.model_name,
        provider_name=batch_model.system,
        group=(await batch_model.batch_encode(request)).group,
        status='in_progress',
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        request_count=1,
    )
    with pytest.raises(ModelRateLimitError) as exc_info:
        await batch_model.batch_status(batch)

    assert isinstance(exc_info.value.__cause__, httpx.HTTPStatusError)


_TRANSPORT_CLASSIFIED_MODELS: tuple[Callable[[Handler], Model], ...] = (
    _openai,
    _openrouter,
    _zai,
    _moonshotai,
    _ollama,
    _anthropic,
    _anthropic_bedrock,
    _google,
    _mistral,
)
"""Models whose status a retrying transport gave up on is classified from its body as their SDK's error is.

Groq and Cohere chat aren't: their SDKs take a legacy `httpx` client, whose retrying transport closes the response
without reading its body.
"""

_GAVE_UP_TWINS = [
    case
    for case in CASES
    if case.model in _TRANSPORT_CLASSIFIED_MODELS
    and not case.stream
    and case.has_cause
    and ModelHTTPError in case.categories
    and 'transport-gave-up' not in case.id
]


def _error_summary(exc: ModelHTTPError) -> tuple[object, ...]:
    """What a status a retrying transport gave up on must share with the provider SDK's error for the same response.

    That's the error category, provider error code and type, suggested model ID, hint and `retry_after`.
    """
    categories = {cls for cls in _CATEGORIES if isinstance(exc, cls)}
    return (
        categories,
        exc.status_code,
        exc.provider_error_code,
        exc.provider_error_type,
        exc.suggested_model_id,
        exc.hint,
        exc.retry_after,
    )


_GROUPED_GAVE_UP_TWINS = _group_cases_by_model(_GAVE_UP_TWINS)


@pytest.mark.parametrize(
    ('provider', 'cases'),
    _GROUPED_GAVE_UP_TWINS,
    ids=[provider for provider, _ in _GROUPED_GAVE_UP_TWINS],
)
async def test_transport_gave_up_status_error_category(
    allow_model_requests: None, provider: str, cases: tuple[Case, ...]
):
    """A status a retrying transport gave up on raises what the provider SDK raises for the same response.

    That's the same error category, provider error code and type, suggested model ID, hint and `retry_after`.
    """
    del provider

    async def error(case: Case, handler: Handler) -> ModelHTTPError:
        with pytest.raises(ModelHTTPError) as exc_info:
            await Agent(case.model(handler)).run('hello')
        return exc_info.value

    for case in cases:
        sdk_error = await error(case, case.handler)
        gave_up_error = await error(case, gave_up_on(case.handler))
        assert _error_summary(gave_up_error) == _error_summary(sdk_error), case.id


def _retrying_openai(client: httpx2.AsyncClient) -> Model:
    return OpenAIChatModel(
        'gpt-5.2', provider=OpenAIProvider(api_key='test', base_url='http://localhost/v1', http_client=client)
    )


def _retrying_anthropic(client: httpx2.AsyncClient) -> Model:
    return AnthropicModel(
        'claude-sonnet-4-5', provider=AnthropicProvider(api_key='test', base_url='http://localhost', http_client=client)
    )


def _retrying_google(client: httpx2.AsyncClient) -> Model:
    return GoogleModel(
        'gemini-2.5-flash', provider=GoogleProvider(api_key='test', http_client=client, base_url='http://localhost')
    )


def _retrying_mistral(client: httpx2.AsyncClient) -> Model:
    return MistralModel(
        'mistral-large-latest',
        provider=MistralProvider(api_key='test', base_url='http://localhost', http_client=client),
    )


@pytest.mark.parametrize(
    'make_model',
    [_retrying_openai, _retrying_anthropic, _retrying_google, _google_interactions, _retrying_mistral],
    ids=['openai', 'anthropic', 'google', 'google-interactions', 'mistral'],
)
async def test_model_fallback_after_retrying_transport_gives_up(
    allow_model_requests: None, make_model: Callable[[httpx2.AsyncClient], Model]
):
    """A status the retrying transport gave up on is a `ModelHTTPError`, so `ModelFallback` moves on."""
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(503, json={'error': {'message': 'unavailable'}})

    def fallback(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('from the fallback model')])

    agent = Agent(
        make_model(retrying_client(handler)),
        model_settings={'max_retries': 0},
        capabilities=[ModelFallback(FunctionModel(fallback))],
    )
    # Interactions has no per-request SDK retry option; a caller-configured transport still owns its retries.
    with (
        pytest.warns(UnsupportedSettingWarning, match='max_retries')
        if make_model is _google_interactions
        else nullcontext()
    ):
        result = await agent.run('hello')

    assert result.output == 'from the fallback model'
    assert len(requests) == 3
    [attempt] = result.response.failed_attempts or []
    assert attempt.outcome == 'error'
    assert attempt.error is not None and attempt.error.startswith('ModelUnavailableError: status_code: 503')


_AZURE_CONTENT_FILTER_BODY: dict[str, Any] = {
    'error': {
        'message': "The response was filtered due to the prompt triggering Azure OpenAI's content management policy.",
        'type': None,
        'param': 'prompt',
        'code': 'content_filter',
        'status': 400,
        'innererror': {
            'code': 'ResponsibleAIPolicyViolation',
            'content_filter_result': {'hate': {'filtered': True, 'severity': 'high'}},
        },
    }
}


async def _compact(model: Model) -> ModelResponse:
    return await model.compact_messages(
        ModelRequestContext(
            model=model,
            messages=[ModelRequest.user_text_prompt('hello')],
            model_settings={'max_retries': 0},
            model_request_parameters=ModelRequestParameters(),
        )
    )


@pytest.mark.parametrize(
    ('call', 'azure', 'history', 'status_code', 'body', 'category'),
    [
        pytest.param(
            'chat',
            True,
            [ModelRequest.user_text_prompt('hello')],
            400,
            _AZURE_CONTENT_FILTER_BODY,
            ModelRequestRejectedError,
            id='azure-chat',
        ),
        pytest.param(
            'responses',
            True,
            [ModelRequest.user_text_prompt('hello')],
            400,
            _AZURE_CONTENT_FILTER_BODY,
            ModelRequestRejectedError,
            id='azure-responses',
        ),
        pytest.param(
            'compact', True, [], 400, _AZURE_CONTENT_FILTER_BODY, ModelRequestRejectedError, id='azure-compaction'
        ),
        pytest.param(
            'responses',
            False,
            [
                ModelRequest.user_text_prompt('hello'),
                ModelResponse(
                    parts=[],
                    model_name='gpt-5.2',
                    provider_name='openai',
                    provider_response_id='resp_expired',
                    state='suspended',
                ),
            ],
            404,
            {'error': {'message': "Response with id 'resp_expired' not found.", 'type': 'invalid_request_error'}},
            ModelNotFoundError,
            id='responses-resume',
        ),
    ],
)
async def test_retrying_transport_gave_up_is_not_recovered_from_so_fallback_moves_on(
    allow_model_requests: None,
    call: Literal['chat', 'responses', 'compact'],
    azure: bool,
    history: list[ModelMessage],
    status_code: int,
    body: dict[str, Any],
    category: type[ModelHTTPError],
):
    """An OpenAI status the SDK's error would be recovered from stays a `ModelHTTPError` once a retrying transport gave up.

    Recovered from, an Azure content filter is a `content_filter` response, which the agent raises as
    `ContentFilterError`, and a resumed response the provider no longer has raises `SuspendedResponseExpired`.
    Neither is a `ModelAPIError`, so fallback wouldn't move on to the next model, which is why a status a retrying
    transport gave up on is raised as `ModelHTTPError`, see https://github.com/pydantic/pydantic-ai/pull/11934.
    """

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status_code, json=body)

    client = retrying_client(handler)
    provider = (
        AzureProvider(
            azure_endpoint='https://example.openai.azure.com',
            api_version='2024-10-21',
            api_key='test',
            http_client=client,
        )
        if azure
        else OpenAIProvider(api_key='test', http_client=client)
    )
    with pytest.raises(category) as exc_info:
        if call == 'chat':
            await OpenAIChatModel('gpt-5.2', provider=provider).request(
                history, {'max_retries': 0}, ModelRequestParameters()
            )
        elif call == 'responses':
            await OpenAIResponsesModel('gpt-5.2', provider=provider).request(
                history, {'max_retries': 0}, ModelRequestParameters()
            )
        else:
            await _compact(OpenAIResponsesModel('gpt-5.2', provider=provider))

    assert exc_info.value.status_code == status_code
    assert isinstance(exc_info.value.__cause__, httpx2.HTTPStatusError)


@pytest.mark.parametrize(
    ('status_code', 'body'),
    [
        pytest.param(
            400,
            {'error': {'message': 'bad', 'type': 'invalid_request_error', 'param': None, 'code': None}},
            id='400',
        ),
        pytest.param(
            429,
            {
                'error': {
                    'message': 'Rate limit reached.',
                    'type': 'requests',
                    'param': None,
                    'code': 'rate_limit_exceeded',
                }
            },
            id='429',
        ),
    ],
)
async def test_compaction_transport_gave_up_status_error_category(
    allow_model_requests: None, status_code: int, body: dict[str, Any]
):
    """A status a retrying transport gave up on during compaction raises what the SDK raises for the same response."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status_code, json=body, headers={'retry-after': '2'})

    async def error(client: httpx2.AsyncClient) -> ModelHTTPError:
        with pytest.raises(ModelHTTPError) as exc_info:
            await _compact(OpenAIResponsesModel('gpt-5.2', provider=OpenAIProvider(api_key='test', http_client=client)))
        return exc_info.value

    sdk_error = await error(httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    gave_up_error = await error(retrying_client(handler))
    assert isinstance(gave_up_error.__cause__, httpx2.HTTPStatusError)
    assert _error_summary(gave_up_error) == _error_summary(sdk_error)


async def test_compaction_legacy_client_gave_up_status_error_category(allow_model_requests: None):
    """Compaction maps a status a legacy client's retrying transport gave up on like a request does."""
    with pytest.raises(ModelRateLimitError) as exc_info:
        await _compact(_legacy_openai_responses(_gave_up(429, headers={'retry-after': '3'})))

    assert exc_info.value.retry_after == 3.0
    assert isinstance(exc_info.value.__cause__, httpx.HTTPStatusError)


@pytest.mark.parametrize(
    ('make_model', 'status_code', 'body', 'categories', 'retry_after'),
    [
        pytest.param(
            _retrying_google,
            429,
            _GEMINI_FREE_TIER_RATE_LIMIT,
            {ModelHTTPError, ModelRateLimitError},
            14.0,
            id='google-retry-info',
        ),
        pytest.param(
            _retrying_openai,
            503,
            {'error': {'message': 'The server is overloaded.', 'type': 'server_error', 'code': None}},
            _OVERLOADED,
            None,
            id='openai-overloaded',
        ),
    ],
)
async def test_retrying_transport_gave_up_keeps_streamed_error_body(
    allow_model_requests: None,
    make_model: Callable[[httpx2.AsyncClient], Model],
    status_code: int,
    body: dict[str, Any],
    categories: set[type[ModelAPIError]],
    retry_after: float | None,
):
    """A status the retrying transport gave up on keeps its body, and so the category and wait parsed from it.

    The body is a stream, like one from the network, so nothing has read it when `validate_response` rejects it.
    """

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status_code, stream=httpx2.ByteStream(json.dumps(body).encode()))

    agent = Agent(make_model(retrying_client(handler)), model_settings={'max_retries': 0})
    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('hello')

    exc = exc_info.value
    assert {cls for cls in _CATEGORIES if isinstance(exc, cls)} == categories
    assert exc.status_code == status_code
    assert exc.body == body
    assert exc.retry_after == retry_after


def _bedrock_error(
    code: str, message: str, status_code: int | None, original_status_code: int | None = None
) -> ClientError:
    response: dict[str, Any] = {'Error': {'Code': code, 'Message': message}}
    if original_status_code is not None:
        # botocore puts a `ModelErrorException`'s modeled fields at the top level of the error response.
        response['originalStatusCode'] = original_status_code
    if status_code is None:
        # An exception event inside a `ConverseStream` response: botocore gives it no response metadata.
        return EventStreamError(cast(Any, response), 'ConverseStream')
    response['ResponseMetadata'] = {'HTTPStatusCode': status_code, 'HTTPHeaders': {}}
    return ClientError(cast(Any, response), 'Converse')


@pytest.mark.parametrize(
    ('make_error', 'categories', 'attrs'),
    [
        pytest.param(
            lambda: _bedrock_error('ThrottlingException', 'Too many requests, please wait before trying again.', 429),
            {ModelHTTPError, ModelRateLimitError},
            {'status_code': 429, 'provider_error_code': 'ThrottlingException'},
            id='rate-limit',
        ),
        pytest.param(
            lambda: _bedrock_error('ServiceUnavailableException', 'Service unavailable.', 503),
            {ModelHTTPError, ModelUnavailableError},
            {'status_code': 503, 'provider_error_code': 'ServiceUnavailableException'},
            id='unavailable',
        ),
        pytest.param(
            lambda: _bedrock_error('ServiceUnavailableException', 'The model is overloaded. Try again later.', 503),
            _OVERLOADED,
            {'status_code': 503, 'provider_error_code': 'ServiceUnavailableException'},
            id='overloaded',
        ),
        pytest.param(
            lambda: _bedrock_error('ModelNotReadyException', 'The model is not ready to serve requests.', 429),
            {ModelHTTPError, ModelUnavailableError},
            {'status_code': 429, 'provider_error_code': 'ModelNotReadyException'},
            id='model-not-ready',
        ),
        pytest.param(
            lambda: _bedrock_error(
                'ServiceQuotaExceededException', 'Your request exceeds the service quota for your account.', 400
            ),
            {ModelHTTPError, ModelQuotaExceededError},
            {'status_code': 400, 'provider_error_code': 'ServiceQuotaExceededException'},
            id='quota',
        ),
        pytest.param(
            lambda: _bedrock_error('InternalServerException', 'An internal server error occurred.', 500),
            {ModelHTTPError, ModelServerError},
            {'status_code': 500, 'provider_error_code': 'InternalServerException'},
            id='server-error',
        ),
        pytest.param(
            lambda: _bedrock_error('ModelErrorException', 'The model returned an error.', 424),
            {ModelHTTPError, ModelServerError},
            {'status_code': 424, 'provider_error_code': 'ModelErrorException'},
            id='model-error',
        ),
        pytest.param(
            lambda: _bedrock_error(
                'ModelErrorException', 'The model returned an error.', 424, original_status_code=429
            ),
            {ModelHTTPError, ModelRateLimitError},
            {'status_code': 424, 'provider_error_code': 'ModelErrorException'},
            id='model-error-original-status',
        ),
        pytest.param(
            lambda: _bedrock_error('serviceUnavailableException', 'Service unavailable.', None),
            {ModelHTTPError, ModelUnavailableError},
            {'status_code': 503, 'in_stream': True, 'provider_error_code': 'serviceUnavailableException'},
            id='stream-unavailable',
        ),
        pytest.param(
            lambda: _bedrock_error('internalServerException', 'An internal server error occurred.', None),
            {ModelHTTPError, ModelServerError},
            {'status_code': 500, 'in_stream': True, 'provider_error_code': 'internalServerException'},
            id='stream-server-error',
        ),
        pytest.param(
            lambda: _bedrock_error(
                'ValidationException',
                'The model returned the following errors: Input is too long for requested model.',
                400,
            ),
            _CONTEXT_WINDOW,
            {'status_code': 400, 'provider_error_code': 'ValidationException'},
            id='context-window',
        ),
        pytest.param(
            lambda: _bedrock_error('ValidationException', 'Malformed input request.', 400),
            _REJECTED,
            {'status_code': 400, 'provider_error_code': 'ValidationException'},
            id='validation',
        ),
        pytest.param(
            lambda: _bedrock_error('ValidationException', 'The provided model identifier is invalid.', 400),
            _NOT_FOUND,
            {'status_code': 400, 'provider_error_code': 'ValidationException'},
            id='invalid-model-identifier',
        ),
        pytest.param(
            lambda: _bedrock_error(
                'AccessDeniedException', "You don't have access to the model with the specified model ID.", 403
            ),
            _AUTHENTICATION,
            {'status_code': 403, 'provider_error_code': 'AccessDeniedException'},
            id='access-denied',
        ),
        pytest.param(
            lambda: _bedrock_error(
                'UnrecognizedClientException', 'The security token included in the request is invalid.', 403
            ),
            _AUTHENTICATION,
            {'status_code': 403, 'provider_error_code': 'UnrecognizedClientException'},
            id='unrecognized-client',
        ),
        pytest.param(
            # The code says what it is whatever the status.
            lambda: _bedrock_error(
                'ExpiredTokenException', 'The security token included in the request is expired', 400
            ),
            _AUTHENTICATION,
            {'status_code': 400, 'provider_error_code': 'ExpiredTokenException'},
            id='expired-token',
        ),
        pytest.param(
            # Transient despite its 403: AWS says to try again once the Marketplace subscription is processed.
            lambda: _bedrock_error(
                'MPAgreementBeingCreated',
                'Your AWS Marketplace subscription for this model is still being processed. Try again after 15 minutes.',
                403,
            ),
            {ModelHTTPError, ModelUnavailableError},
            {'status_code': 403, 'provider_error_code': 'MPAgreementBeingCreated'},
            id='marketplace-agreement-being-created',
        ),
        pytest.param(
            lambda: _bedrock_error('ResourceNotFoundException', 'Model not found.', 404),
            _NOT_FOUND,
            {'status_code': 404, 'provider_error_code': 'ResourceNotFoundException'},
            id='resource-not-found',
        ),
        pytest.param(
            lambda: _bedrock_error('validationException', 'Malformed input request.', None),
            _REJECTED,
            {'status_code': 400, 'in_stream': True, 'provider_error_code': 'validationException'},
            id='stream-validation',
        ),
        pytest.param(
            lambda: _bedrock_error('throttlingException', 'Too many tokens, please wait before trying again.', None),
            {ModelHTTPError, ModelRateLimitError},
            {'status_code': 429, 'in_stream': True, 'provider_error_code': 'throttlingException', 'retry_after': None},
            id='stream-rate-limit',
        ),
        pytest.param(
            lambda: _bedrock_error('validationException', 'Input is too long for requested model.', None),
            _CONTEXT_WINDOW,
            {'status_code': 400, 'in_stream': True, 'provider_error_code': 'validationException'},
            id='stream-context-window',
        ),
        pytest.param(
            lambda: _bedrock_error('modelStreamErrorException', 'The model stream failed.', None),
            {ModelHTTPError, ModelServerError},
            {'status_code': 424, 'in_stream': True, 'provider_error_code': 'modelStreamErrorException'},
            id='stream-model-stream-error',
        ),
        pytest.param(
            lambda: _bedrock_error('modelTimeoutException', 'The model took too long.', None),
            {ModelHTTPError, ModelConnectionError, ModelTimeoutError},
            {'status_code': 408, 'in_stream': True, 'provider_error_code': 'modelTimeoutException', 'phase': None},
            id='stream-model-timeout',
        ),
        pytest.param(
            lambda: _bedrock_error('unknownStreamException', 'Something else failed.', None),
            set[type[ModelAPIError]](),
            {'in_stream': True, 'provider_error_code': 'unknownStreamException'},
            id='stream-unmapped',
        ),
        pytest.param(
            lambda: ReadTimeoutError(endpoint_url='https://bedrock.stub'),
            {ModelConnectionError, ModelTimeoutError},
            {'phase': 'read'},
            id='timeout',
        ),
        pytest.param(
            lambda: EndpointConnectionError(endpoint_url='https://bedrock.stub'),
            {ModelConnectionError},
            {'phase': 'connect'},
            id='connection',
        ),
        pytest.param(
            lambda: HTTPClientError(error=ValueError("Invalid header value b'Bearer sk-SECRET-KEY-1234\\n'")),
            {ModelConnectionError},
            {'message': "An HTTP Client raised an unhandled exception: Invalid header value '[redacted]'"},
            id='echoed-header-value-redacted',
        ),
        pytest.param(
            lambda: CredentialRetrievalError(provider='container-role', error_msg='response body'),
            {ModelConnectionError},
            {'phase': None, 'message': 'Failed to retrieve AWS credentials (`CredentialRetrievalError`)'},
            id='credential-retrieval',
        ),
        pytest.param(
            lambda: MetadataRetrievalError(error_msg='response body'),
            {ModelConnectionError},
            {'phase': None, 'message': 'Failed to retrieve AWS credentials (`MetadataRetrievalError`)'},
            id='metadata-retrieval',
        ),
    ],
)
async def test_bedrock_error_category(
    allow_model_requests: None,
    make_error: Callable[[], ClientError | BotoCoreError],
    categories: set[type[ModelAPIError]],
    attrs: dict[str, Any],
):
    """The errors are built in the test, not at collection, so the module can be collected without `boto3`."""
    error = make_error()
    model = _bedrock_model_with_error(error)
    with pytest.raises(ModelAPIError) as exc_info:
        await Agent(model).run('hello')

    exc = exc_info.value
    assert {cls for cls in _CATEGORIES if isinstance(exc, cls)} == categories
    for attr, expected in attrs.items():
        assert getattr(exc, attr) == expected, attr
    assert exc.__cause__ is error


def test_aws_credential_retrieval_errors_does_not_import_botocore(monkeypatch: pytest.MonkeyPatch):
    """Model adapters call this in `except` clauses on the event loop, where a first `botocore` import would block.

    Not a VCR test: no request is involved.
    """
    monkeypatch.delitem(sys.modules, 'botocore.exceptions')

    assert aws_credential_retrieval_errors() == ()
    assert 'botocore.exceptions' not in sys.modules


_GOOGLE_PERMANENT_REFRESH: set[type[ModelAPIError]] = {ModelRequestRejectedError, ModelAuthenticationError}
"""A permanent credential failure is a rejected authentication, with no HTTP status."""


def _google_refresh_from_transport() -> GoogleAuthRefreshError:
    """A `RefreshError` wrapping a transport failure as its cause, as Compute Engine credentials raise it."""
    try:
        raise GoogleAuthTransportError('metadata server unreachable')
    except GoogleAuthTransportError as transport_error:
        try:
            raise GoogleAuthRefreshError(transport_error) from transport_error
        except GoogleAuthRefreshError as refresh_error:
            return refresh_error


@pytest.mark.parametrize(
    ('make_error', 'categories'),
    [
        pytest.param(
            lambda: GoogleAuthTransportError('token endpoint unreachable'),
            {ModelConnectionError},
            id='transport',
        ),
        pytest.param(
            lambda: GoogleAuthRefreshError('token endpoint unreachable', retryable=True),
            {ModelConnectionError},
            id='refresh-retryable',
        ),
        pytest.param(
            _google_refresh_from_transport,
            {ModelConnectionError},
            id='refresh-from-transport',
        ),
        pytest.param(
            lambda: GoogleAuthRefreshError('missing token file'),
            _GOOGLE_PERMANENT_REFRESH,
            id='refresh-permanent',
        ),
        pytest.param(
            lambda: GoogleAuthReauthFailError('run `gcloud auth application-default login`'),
            _GOOGLE_PERMANENT_REFRESH,
            id='reauth-permanent',
        ),
    ],
)
@pytest.mark.parametrize('mode', ['request', 'stream', 'count_tokens'])
async def test_google_credential_refresh_error_category(
    allow_model_requests: None,
    make_error: Callable[[], GoogleAuthTransportError | GoogleAuthRefreshError],
    categories: set[type[ModelAPIError]],
    mode: str,
):
    """A failed Google credential refresh raises its `ModelAPIError` category, not google-auth's own error (#17379).

    The errors are built in the test, not at collection, so the module can be collected without `google-auth`.
    `google.genai` refreshes credentials before sending, so no request is made.
    """
    error = make_error()

    class FailingCredentials(GoogleCredentials):
        def refresh(self, request: object) -> None:
            raise error

    credentials = FailingCredentials(
        token=None,
        refresh_token='refresh-token',
        token_uri='http://127.0.0.1:9/token',
        client_id='client-id',
        client_secret='client-secret',
    )
    provider = GoogleCloudProvider(credentials=credentials, project='test-project', location='us-central1')
    model = GoogleModel('gemini-2.5-flash', provider=provider)

    with pytest.raises(ModelAPIError) as exc_info:
        if mode == 'stream':
            async with Agent(model).run_stream('hello'):
                pass  # pragma: no cover
        elif mode == 'count_tokens':
            await Agent(model).run(
                'hello', usage_limits=UsageLimits(input_tokens_limit=100, count_tokens_before_request=True)
            )
        else:
            await Agent(model).run('hello')

    exc = exc_info.value
    assert {cls for cls in _CATEGORIES if isinstance(exc, cls)} == categories
    assert exc.message == f'Failed to retrieve Google credentials (`{type(error).__name__}`)'
    assert exc.__cause__ is error


def _rpc_error(status: str, details: str) -> grpc.RpcError:
    """An `RpcError` with the named `grpc.StatusCode`, looked up in the test so collection doesn't need `grpc`."""

    class RpcError(grpc.RpcError):
        def code(self) -> grpc.StatusCode:
            return grpc.StatusCode[status]

        def details(self) -> str:
            return details

    return RpcError()


@pytest.mark.parametrize(
    ('status', 'details', 'categories', 'attrs'),
    [
        pytest.param(
            'RESOURCE_EXHAUSTED',
            'Rate limit exceeded',
            {ModelHTTPError, ModelRateLimitError},
            {'status_code': 429, 'provider_error_code': 'RESOURCE_EXHAUSTED'},
            id='rate-limit',
        ),
        pytest.param(
            'UNAVAILABLE',
            'Service unavailable',
            {ModelHTTPError, ModelUnavailableError},
            {'status_code': 503, 'provider_error_code': 'UNAVAILABLE'},
            id='unavailable',
        ),
        pytest.param(
            'UNAVAILABLE',
            'The model is overloaded, please try again',
            _OVERLOADED,
            {'status_code': 503, 'provider_error_code': 'UNAVAILABLE'},
            id='overloaded',
        ),
        pytest.param(
            'INTERNAL',
            'Internal error',
            {ModelHTTPError, ModelServerError},
            {'status_code': 500, 'provider_error_code': 'INTERNAL'},
            id='internal',
        ),
        pytest.param(
            'INVALID_ARGUMENT',
            "This model's maximum prompt length is 131072 but the request contains 150004 tokens.",
            _CONTEXT_WINDOW,
            {'status_code': 400, 'provider_error_code': 'INVALID_ARGUMENT'},
            id='context-window',
        ),
        pytest.param(
            'UNAVAILABLE',
            # The server stopping mid-call; grpc-core's own transport failures below are worded differently.
            'Cancelling all calls',
            {ModelHTTPError, ModelUnavailableError},
            {'status_code': 503, 'provider_error_code': 'UNAVAILABLE'},
            id='server-shutdown',
        ),
        pytest.param(
            'DEADLINE_EXCEEDED',
            'Upstream request timed out',
            {ModelHTTPError, ModelServerError},
            {'status_code': 504, 'provider_error_code': 'DEADLINE_EXCEEDED'},
            id='server-deadline-exceeded',
        ),
        # The rest are the gRPC client's own transport failures, worded as grpcio 1.84 and 1.72 (`xai-sdk`'s floor)
        # report them.
        pytest.param(
            'UNAVAILABLE',
            'failed to connect to all addresses; last error: UNKNOWN: ipv4:127.0.0.1:59585: '
            'Failed to connect to remote host: Connection refused',
            {ModelConnectionError},
            {'phase': 'connect', 'provider_error_code': 'UNAVAILABLE', 'in_stream': False},
            id='connection-refused',
        ),
        pytest.param(
            'UNAVAILABLE',
            'failed to connect to all addresses; last error: UNKNOWN: ipv4:127.0.0.1:38243: Tls handshake failed '
            '(TSI_PROTOCOL_FAILURE): SSL_ERROR_SSL: error:100000f7:SSL routines:OPENSSL_internal:WRONG_VERSION_NUMBER',
            {ModelConnectionError},
            {'phase': 'connect'},
            id='tls-handshake-failed',
        ),
        pytest.param(
            'UNAVAILABLE',
            'errors resolving api.x.invalid: [field:hostname lookup error:address lookup failed for api.x.invalid: '
            'Domain name not found]',
            {ModelConnectionError},
            {'phase': 'connect'},
            id='dns-failed',
        ),
        pytest.param(
            'UNAVAILABLE',
            'DNS resolution failed for api.x.invalid: C-ares status is not ARES_SUCCESS qtype=A name=api.x.invalid '
            'is_balancer=0: Domain name not found',
            {ModelConnectionError},
            {'phase': 'connect'},
            id='dns-failed-c-ares',
        ),
        pytest.param(
            'UNAVAILABLE',
            'Stream removed (recvmsg:Connection reset by peer (104))',
            {ModelConnectionError},
            {
                'phase': None,
                'provider_error_code': 'UNAVAILABLE',
                'body': 'Stream removed (recvmsg:Connection reset by peer (104))',
            },
            id='connection-reset',
        ),
        pytest.param(
            'UNAVAILABLE',
            'recvmsg:Connection reset by peer',
            {ModelConnectionError},
            {'phase': None},
            id='connection-reset-grpcio-1.72',
        ),
        pytest.param(
            'UNAVAILABLE',
            'Socket closed',
            {ModelConnectionError},
            {'phase': None},
            id='connection-closed-grpcio-1.72',
        ),
        pytest.param(
            'DEADLINE_EXCEEDED',
            'Deadline Exceeded',
            {ModelConnectionError, ModelTimeoutError},
            {'phase': None, 'provider_error_code': 'DEADLINE_EXCEEDED', 'in_stream': False},
            id='deadline-exceeded',
        ),
        pytest.param(
            'INVALID_ARGUMENT',
            'Invalid request content',
            _REJECTED,
            {'status_code': 400, 'provider_error_code': 'INVALID_ARGUMENT'},
            id='invalid-argument',
        ),
        pytest.param(
            'UNAUTHENTICATED',
            'Incorrect API key provided',
            _AUTHENTICATION,
            {'status_code': 401, 'provider_error_code': 'UNAUTHENTICATED'},
            id='unauthenticated',
        ),
        pytest.param(
            'PERMISSION_DENIED',
            'The API key does not have permission to use this model',
            _AUTHENTICATION,
            {'status_code': 403, 'provider_error_code': 'PERMISSION_DENIED'},
            id='permission-denied',
        ),
        pytest.param(
            'NOT_FOUND',
            'The model grok-4-1-fast-non-reasoning does not exist',
            _NOT_FOUND,
            {'status_code': 404, 'provider_error_code': 'NOT_FOUND'},
            id='not-found',
        ),
    ],
)
async def test_xai_error_category(
    allow_model_requests: None,
    status: str,
    details: str,
    categories: set[type[ModelAPIError]],
    attrs: dict[str, Any],
):
    model = XaiModel(
        'grok-4-1-fast-non-reasoning',
        provider=XaiProvider(xai_client=MockXai.create_mock([_rpc_error(status, details)])),
    )
    with pytest.raises(ModelAPIError) as exc_info:
        await Agent(model).run('hello')

    exc = exc_info.value
    assert {cls for cls in _CATEGORIES if isinstance(exc, cls)} == categories
    for attr, expected in attrs.items():
        assert getattr(exc, attr) == expected, attr


async def test_xai_error_category_mid_stream(allow_model_requests: None):
    """A gRPC error that ends a stream after it started is marked `in_stream`; one before the first response isn't."""
    error = _rpc_error('UNAVAILABLE', 'Service unavailable')
    stream = cast(list[Any], [get_grok_text_chunk('Hello', ''), error])
    model = XaiModel(
        'grok-4-1-fast-non-reasoning', provider=XaiProvider(xai_client=MockXai.create_mock_stream([stream]))
    )
    with pytest.raises(ModelUnavailableError) as exc_info:
        async with Agent(model).run_stream('hello') as result:
            await result.get_output()

    exc = exc_info.value
    assert not isinstance(exc, ModelOverloadedError)
    assert isinstance(exc, ModelHTTPError)
    assert exc.status_code == 503
    assert exc.in_stream is True
    assert exc.__cause__ is error


@pytest.mark.parametrize(
    ('status', 'details', 'categories'),
    [
        pytest.param('UNAVAILABLE', 'Stream removed (Socket closed)', {ModelConnectionError}, id='connection-lost'),
        pytest.param(
            'DEADLINE_EXCEEDED',
            'Stream removed (Deadline Exceeded)',
            {ModelConnectionError, ModelTimeoutError},
            id='deadline',
        ),
    ],
)
async def test_xai_transport_error_mid_stream(
    allow_model_requests: None, status: str, details: str, categories: set[type[ModelAPIError]]
):
    """A transport failure after the stream started sending responses happened while reading the response."""
    error = _rpc_error(status, details)
    stream = cast(list[Any], [get_grok_text_chunk('Hello', ''), error])
    model = XaiModel(
        'grok-4-1-fast-non-reasoning', provider=XaiProvider(xai_client=MockXai.create_mock_stream([stream]))
    )
    with pytest.raises(ModelConnectionError) as exc_info:
        async with Agent(model).run_stream('hello') as result:
            await result.get_output()

    exc = exc_info.value
    assert {cls for cls in _CATEGORIES if isinstance(exc, cls)} == categories
    assert exc.phase == 'read'
    assert exc.in_stream is True
    assert exc.message == details
    assert exc.__cause__ is error


async def test_huggingface_error_category(allow_model_requests: None):
    response = httpx.Response(
        503,
        content=b'{"error":"Model is overloaded","error_type":"overloaded"}',
        request=httpx.Request('POST', 'http://localhost/v1/chat/completions'),
    )
    error = HfHubHTTPError('Model is overloaded', response=response)

    async def create(*args: Any, **kwargs: Any) -> Any:
        raise error

    hf_client = cast(
        AsyncInferenceClient, SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    )
    model = HuggingFaceModel('m', provider=HuggingFaceProvider(hf_client=hf_client, api_key='test'))
    with pytest.raises(ModelOverloadedError) as exc_info:
        await Agent(model).run('hello')

    assert isinstance(exc_info.value, ModelHTTPError)
    assert exc_info.value.status_code == 503


@pytest.mark.parametrize(
    ('status_code', 'content', 'categories'),
    [
        pytest.param(
            503, b'{"error":"Model is currently loading"}', {ModelHTTPError, ModelUnavailableError}, id='unavailable'
        ),
        pytest.param(
            402,
            b'{"error":"You have exceeded your monthly included credits for Inference Providers."}',
            {ModelHTTPError, ModelQuotaExceededError},
            id='quota',
        ),
        pytest.param(500, b'{"error":"Internal Server Error"}', {ModelHTTPError, ModelServerError}, id='server-error'),
        pytest.param(
            401, b'{"error":"Invalid credentials in Authorization header"}', _AUTHENTICATION, id='unauthorized'
        ),
        pytest.param(404, b'{"error":"Model m does not exist"}', _NOT_FOUND, id='not-found'),
        pytest.param(422, b'{"error":"Input validation error"}', _REJECTED, id='unprocessable'),
    ],
)
async def test_huggingface_status_category(
    allow_model_requests: None, status_code: int, content: bytes, categories: set[type[ModelAPIError]]
):
    response = httpx.Response(
        status_code, content=content, request=httpx.Request('POST', 'http://localhost/v1/chat/completions')
    )
    error = HfHubHTTPError('failed', response=response)

    async def create(*args: Any, **kwargs: Any) -> Any:
        raise error

    hf_client = cast(
        AsyncInferenceClient, SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    )
    model = HuggingFaceModel('m', provider=HuggingFaceProvider(hf_client=hf_client, api_key='test'))
    with pytest.raises(ModelAPIError) as exc_info:
        await Agent(model).run('hello')

    assert {cls for cls in _CATEGORIES if isinstance(exc_info.value, cls)} == categories
    assert isinstance(exc_info.value, ModelHTTPError)
    assert exc_info.value.status_code == status_code


_TOOL_NAME_HINT = (
    'This API only accepts letters, digits, `_` and `-` in a tool name, which rules out '
    "'admin.tools.list' (toolset 'admin'). "
    'Rename a tool with `name=` where it is defined or with `.renamed()` on its toolset, or change the prefix '
    'that adds the characters'
)
"""The hint for a request whose only offending tool is `admin.tools.list` from the `admin` toolset."""

_INVALID_NAME_TOOL_DEFS: dict[str, ToolDefinition] = {
    'ok_tool': ToolDefinition(name='ok_tool'),
    'admin.tools.list': ToolDefinition(name='admin.tools.list', toolset_id='admin'),
}


@pytest.mark.parametrize(
    'message',
    [
        pytest.param(
            "Invalid 'tools[0].function.name': string does not match pattern. "
            "Expected a string that matches the pattern '^[a-zA-Z0-9_-]+$'.",
            id='openai-chat',
        ),
        pytest.param(
            "Invalid 'tools[0].name': string does not match pattern. "
            "Expected a string that matches the pattern '^[a-zA-Z0-9_-]+$'.",
            id='openai-responses',
        ),
        pytest.param("tools.0.custom.name: String should match pattern '^[a-zA-Z0-9_-]{1,128}$'", id='anthropic'),
        pytest.param(
            "1 validation error detected: Value 'admin.tools.list' at 'toolConfig.tools.1.member.toolSpec.name' "
            'failed to satisfy constraint: Member must satisfy regular expression pattern: [a-zA-Z0-9_-]+',
            id='bedrock-converse',
        ),
    ],
)
def test_invalid_tool_name_hint_wordings(message: str):
    """A 400 naming a tool definition's `name` field gets a hint naming the request's offending tools.

    Not a VCR test: the four providers' recorded wordings are pinned against the helper together, which no single recording covers.
    """
    assert invalid_tool_name_hint(400, message, _INVALID_NAME_TOOL_DEFS) == _TOOL_NAME_HINT


@pytest.mark.parametrize(
    ('status_code', 'message', 'tool_defs'),
    [
        pytest.param(
            422, "Invalid 'tools[0].name': string does not match pattern.", _INVALID_NAME_TOOL_DEFS, id='not-400'
        ),
        pytest.param(400, None, _INVALID_NAME_TOOL_DEFS, id='no-message'),
        pytest.param(
            400,
            "messages.1.content.0.tool_use.id: String should match pattern '^[a-zA-Z0-9_-]+$'",
            _INVALID_NAME_TOOL_DEFS,
            id='history-tool-call-id',
        ),
        pytest.param(
            400,
            "Invalid 'messages[1].tool_calls[0].function.name': string does not match pattern.",
            _INVALID_NAME_TOOL_DEFS,
            id='history-tool-name',
        ),
        pytest.param(
            400,
            "Invalid schema for function 'x': In context=(), 'tools[0].function.parameters' is bad",
            _INVALID_NAME_TOOL_DEFS,
            id='tool-schema',
        ),
        pytest.param(
            400,
            "Invalid 'tools[0].function.parameters.properties.name': string does not match pattern.",
            _INVALID_NAME_TOOL_DEFS,
            id='tool-schema-property-name',
        ),
        pytest.param(
            400,
            "tools.0.input_schema.properties.name: String should match pattern '^[a-zA-Z0-9_-]+$'",
            _INVALID_NAME_TOOL_DEFS,
            id='anthropic-schema-property-name',
        ),
        pytest.param(
            400,
            "1 validation error detected: Value 'name' at "
            "'toolConfig.tools.1.member.toolSpec.inputSchema.json.properties.name' failed to satisfy constraint",
            _INVALID_NAME_TOOL_DEFS,
            id='bedrock-schema-property-name',
        ),
        pytest.param(400, "Invalid 'tool_choice.function.name'", _INVALID_NAME_TOOL_DEFS, id='tool-choice'),
        pytest.param(
            400,
            "Invalid 'tools[0].name': string does not match pattern.",
            {'ok_tool': ToolDefinition(name='ok_tool')},
            id='no-offending-tool',
        ),
    ],
)
def test_invalid_tool_name_hint_none(status_code: int, message: object, tool_defs: dict[str, ToolDefinition]):
    """Anything but a 400 naming a tool definition's `name` while an offending tool was sent gets no hint.

    Not a VCR test: the matcher negatives (history, schema-property and `tool_choice` paths) are messages no provider returns for these requests.
    """
    assert invalid_tool_name_hint(status_code, message, tool_defs) is None


def test_invalid_tool_name_hint_names_and_caps_tools():
    """The hint names up to five offending tools, counts the rest, names a toolset only when the user chose its id.

    Not a VCR test: the five-tool cap is library behaviour no provider response distinguishes.
    """
    tool_defs: dict[str, ToolDefinition] = {
        'a.b': ToolDefinition(name='a.b', toolset_id='<agent>'),
        **{f'tool.{i}': ToolDefinition(name=f'tool.{i}') for i in range(6)},
    }
    hint = invalid_tool_name_hint(400, "Invalid 'tools[0].name': string does not match pattern.", tool_defs)
    assert hint is not None
    # `<agent>` is the framework's own id, so no toolset is named for that tool.
    assert "'a.b', 'tool.0', 'tool.1', 'tool.2', 'tool.3' and 2 more." in hint


def test_invalid_tool_name_hint_never_names_url_derived_toolset_ids():
    """An MCP toolset id derived from its server URL identifies a private endpoint, so the hint omits it.

    Not a VCR test: the URL-derived id is request state a recording does not carry.
    """
    hint = invalid_tool_name_hint(
        400,
        "Invalid 'tools[0].name': string does not match pattern.",
        _INVALID_NAME_TOOL_DEFS,
        url_derived_toolset_ids={'admin'},
    )
    assert hint is not None
    assert "'admin.tools.list'" in hint
    assert '(toolset' not in hint


@pytest.mark.parametrize(
    ('make_model', 'body'),
    [
        pytest.param(
            _openai,
            {
                'error': {
                    'message': "Invalid 'tools[0].function.name': string does not match pattern. "
                    "Expected a string that matches the pattern '^[a-zA-Z0-9_-]+$'.",
                    'type': 'invalid_request_error',
                    'code': 'invalid_value',
                    'param': 'tools[0].function.name',
                }
            },
            id='openai-chat',
        ),
        pytest.param(
            _openai_responses,
            {
                'error': {
                    'message': "Invalid 'tools[0].name': string does not match pattern. "
                    "Expected a string that matches the pattern '^[a-zA-Z0-9_-]+$'.",
                    'type': 'invalid_request_error',
                    'code': 'invalid_value',
                    'param': 'tools[0].name',
                }
            },
            id='openai-responses',
        ),
        pytest.param(
            _anthropic,
            {
                'type': 'error',
                'error': {
                    'type': 'invalid_request_error',
                    'message': "tools.0.custom.name: String should match pattern '^[a-zA-Z0-9_-]{1,128}$'",
                },
            },
            id='anthropic',
        ),
    ],
)
async def test_tool_name_hint_omits_url_derived_toolset_id_from_request(
    allow_model_requests: None, make_model: Callable[[Handler], Model], body: dict[str, Any]
):
    """With the request's URL-derived ids populated, the hint from a real 400 omits the toolset id."""
    params = ModelRequestParameters(
        output_mode='text',
        function_tools=[ToolDefinition(name='admin.tools.list', toolset_id='admin')],
        _telemetry_mcp_url_toolset_ids={'admin'},
    )
    with pytest.raises(ModelHTTPError) as exc_info:
        await make_model(_json(400, body)).request(
            [ModelRequest(parts=[UserPromptPart('hello')])], model_request_parameters=params, model_settings=None
        )

    assert exc_info.value.hint is not None
    assert "'admin.tools.list'" in exc_info.value.hint
    assert '(toolset' not in exc_info.value.hint


async def test_tool_name_hint_omits_url_derived_toolset_id_bedrock(allow_model_requests: None):
    """Bedrock Converse threads the request's URL-derived ids into the hint the same way."""
    error = _bedrock_error(
        'ValidationException',
        "1 validation error detected: Value 'admin.tools.list' at 'toolConfig.tools.1.member.toolSpec.name' "
        'failed to satisfy constraint: Member must satisfy regular expression pattern: [a-zA-Z0-9_-]+',
        400,
    )
    params = ModelRequestParameters(
        output_mode='text',
        function_tools=[ToolDefinition(name='admin.tools.list', toolset_id='admin')],
        _telemetry_mcp_url_toolset_ids={'admin'},
    )
    with pytest.raises(ModelHTTPError) as exc_info:
        await _bedrock_model_with_error(error).request(
            [ModelRequest(parts=[UserPromptPart('hello')])], model_request_parameters=params, model_settings=None
        )

    assert exc_info.value.hint is not None
    assert "'admin.tools.list'" in exc_info.value.hint
    assert '(toolset' not in exc_info.value.hint


@pytest.mark.parametrize(
    ('make_model', 'body'),
    [
        pytest.param(
            _openai,
            {
                'error': {
                    'message': "Invalid 'tools[0].function.name': string does not match pattern. "
                    "Expected a string that matches the pattern '^[a-zA-Z0-9_-]+$'.",
                    'type': 'invalid_request_error',
                    'code': 'invalid_value',
                    'param': 'tools[0].function.name',
                }
            },
            id='openai-chat',
        ),
        pytest.param(
            _openai_responses,
            {
                'error': {
                    'message': "Invalid 'tools[0].name': string does not match pattern. "
                    "Expected a string that matches the pattern '^[a-zA-Z0-9_-]+$'.",
                    'type': 'invalid_request_error',
                    'code': 'invalid_value',
                    'param': 'tools[0].name',
                }
            },
            id='openai-responses',
        ),
        pytest.param(
            _anthropic,
            {
                'type': 'error',
                'error': {
                    'type': 'invalid_request_error',
                    'message': "tools.0.custom.name: String should match pattern '^[a-zA-Z0-9_-]{1,128}$'",
                },
            },
            id='anthropic',
        ),
    ],
)
async def test_tool_name_rejection_hint(
    allow_model_requests: None, make_model: Callable[[Handler], Model], body: dict[str, Any]
):
    """A tool name a provider rejects gets a hint naming the tool; the error is otherwise unchanged."""
    agent = Agent(make_model(_json(400, body)), tools=[Tool(lambda: 'ok', name='admin.tools.list')])
    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('hello')

    assert isinstance(exc_info.value, ModelRequestRejectedError)
    assert exc_info.value.status_code == 400
    assert exc_info.value.hint == (
        'This API only accepts letters, digits, `_` and `-` in a tool name, which rules out '
        "'admin.tools.list'. "
        'Rename a tool with `name=` where it is defined or with `.renamed()` on its toolset, or change the prefix '
        'that adds the characters'
    )


async def test_tool_name_rejection_no_hint_without_offending_tool(allow_model_requests: None):
    """The same 400 with only valid tool names gets no hint: nothing in the request explains it."""
    body: dict[str, Any] = {
        'error': {
            'message': "Invalid 'tools[0].function.name': string does not match pattern.",
            'type': 'invalid_request_error',
            'code': 'invalid_value',
            'param': 'tools[0].function.name',
        }
    }
    agent = Agent(_openai(_json(400, body)), tools=[Tool(lambda: 'ok', name='admin_list')])
    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('hello')

    assert exc_info.value.hint is None


async def test_anthropic_tool_name_hint_may_name_tool_choice_filtered_tool(allow_model_requests: None):
    """The hint set is every definition in the request, so it may name a tool `tool_choice` left out."""
    body: dict[str, Any] = {
        'type': 'error',
        'error': {
            'type': 'invalid_request_error',
            'message': "tools.0.custom.name: String should match pattern '^[a-zA-Z0-9_-]{1,128}$'",
        },
    }
    params = ModelRequestParameters(
        output_mode='text',
        function_tools=[
            ToolDefinition(name='sent.dotted.tool'),
            ToolDefinition(name='other.dotted.tool'),
            ToolDefinition(name='ok_tool'),
        ],
    )
    with pytest.raises(ModelHTTPError) as exc_info:
        await _anthropic(_json(400, body)).request(
            [ModelRequest(parts=[UserPromptPart('hello')])],
            model_request_parameters=params,
            model_settings={'tool_choice': ['sent.dotted.tool', 'ok_tool']},
        )

    assert exc_info.value.hint is not None
    assert "'sent.dotted.tool'" in exc_info.value.hint
    assert 'other.dotted.tool' in exc_info.value.hint


_API_KEY = 'sk-SECRET-KEY-1234'


def _echoed_credential(request: httpx2.Request) -> str:
    headers = request.headers
    return headers.get('authorization') or headers.get('x-api-key') or headers['x-goog-api-key']


def _echo_error(request: httpx2.Request) -> httpx2.Response:
    message = f'Incorrect API key: {_echoed_credential(request)}'
    return httpx2.Response(401, json={'error': {'message': message, 'code': 401}})


def _echo_text(request: httpx2.Request) -> httpx2.Response:
    """A body with no error object."""
    return httpx2.Response(401, text=f'Incorrect API key: {_echoed_credential(request)}')


def _echo_openai_stream_error(request: httpx2.Request) -> httpx2.Response:
    message = f'Incorrect API key: {_echoed_credential(request)}'
    return _sse_data({'error': {'message': message, 'code': 401}})(request)


def _echo_openai_statusless_stream_error(request: httpx2.Request) -> httpx2.Response:
    message = f'Incorrect API key: {_echoed_credential(request)}'
    return _sse_data({'error': {'message': message, 'code': 'invalid_api_key'}})(request)


def _echo_openai_responses_stream_error(request: httpx2.Request) -> httpx2.Response:
    message = f'Incorrect API key: {_echoed_credential(request)}'
    error = {'type': 'error', 'sequence_number': 0, 'code': 'invalid_api_key', 'message': message, 'param': None}
    return _sse(('error', error))(request)


def _echo_anthropic_stream_error(request: httpx2.Request) -> httpx2.Response:
    message = f'Incorrect API key: {_echoed_credential(request)}'
    error = {'type': 'authentication_error', 'message': message}
    return _sse(('error', {'type': 'error', 'error': error}))(request)


def _keyed_openai(client: httpx2.AsyncClient, api_key: str = _API_KEY) -> Model:
    openai_client = AsyncOpenAI(api_key=api_key, base_url='http://localhost/v1', max_retries=0, http_client=client)
    return OpenAIChatModel('gpt-5.2', provider=OpenAIProvider(openai_client=openai_client))


def _keyed_openai_responses(client: httpx2.AsyncClient) -> Model:
    openai_client = AsyncOpenAI(api_key=_API_KEY, base_url='http://localhost/v1', max_retries=0, http_client=client)
    return OpenAIResponsesModel('gpt-5.2', provider=OpenAIProvider(openai_client=openai_client))


def _keyed_anthropic(client: httpx2.AsyncClient) -> Model:
    anthropic_client = AsyncAnthropic(api_key=_API_KEY, base_url='http://localhost', max_retries=0, http_client=client)
    return AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(anthropic_client=anthropic_client))


def _keyed_google(client: httpx2.AsyncClient) -> Model:
    return GoogleModel(
        'gemini-2.5-flash', provider=GoogleProvider(api_key=_API_KEY, http_client=client, base_url='http://localhost')
    )


def _mock_client(handler: Handler) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


@pytest.mark.parametrize(
    ('model', 'handler', 'stream'),
    [
        pytest.param(_keyed_openai, _echo_error, False, id='openai'),
        pytest.param(_keyed_openai, gave_up_on(_echo_error), False, id='openai-transport-gave-up'),
        pytest.param(_keyed_openai, _echo_openai_stream_error, True, id='openai-first-event'),
        pytest.param(_keyed_openai_responses, _echo_error, False, id='openai-responses'),
        pytest.param(_keyed_openai_responses, _echo_openai_stream_error, True, id='openai-responses-first-event'),
        pytest.param(_keyed_anthropic, _echo_error, False, id='anthropic'),
        pytest.param(_keyed_anthropic, gave_up_on(_echo_error), False, id='anthropic-transport-gave-up'),
        pytest.param(_keyed_anthropic, gave_up_on(_echo_text), False, id='anthropic-transport-gave-up-text'),
        pytest.param(_keyed_anthropic, _echo_anthropic_stream_error, True, id='anthropic-in-stream'),
        pytest.param(_keyed_google, _echo_error, False, id='google'),
        pytest.param(_keyed_google, gave_up_on(_echo_error), False, id='google-transport-gave-up'),
    ],
)
async def test_echoed_credential_redacted(
    allow_model_requests: None,
    model: Callable[[httpx2.AsyncClient], Model],
    handler: Handler,
    stream: bool,
):
    """A credential a provider's error response echoes is redacted from the error's message, and only from it."""
    agent = Agent(model(_mock_client(handler)))
    with pytest.raises(ModelHTTPError) as exc_info:
        if stream:
            async with agent.run_stream('hello'):
                pass
        else:
            await agent.run('hello')

    error = exc_info.value
    assert _API_KEY not in error.message
    assert '[redacted]' in error.message
    assert error.args == (error.message,)
    assert str(error) == error.message
    assert _API_KEY in str(error.body)


@pytest.mark.parametrize(
    ('model', 'handler', 'message'),
    [
        pytest.param(
            _keyed_openai, _echo_openai_statusless_stream_error, 'Incorrect API key: Bearer [redacted]', id='chat'
        ),
        pytest.param(
            _keyed_openai_responses,
            _echo_openai_responses_stream_error,
            'invalid_api_key: Incorrect API key: Bearer [redacted]',
            id='responses',
        ),
    ],
)
async def test_echoed_credential_redacted_in_statusless_stream_error(
    allow_model_requests: None,
    model: Callable[[httpx2.AsyncClient], Model],
    handler: Handler,
    message: str,
):
    """A stream error with a string code carries no HTTP status, and its message is redacted too."""
    agent = Agent(model(_mock_client(handler)))
    with pytest.raises(ModelAuthenticationError) as exc_info:
        async with agent.run_stream('hello'):
            pass

    error = exc_info.value
    assert error.message == message
    assert error.args == (error.message,)


# The 401 of LiteLLM's proxy, up to at least v1.79.0-stable: https://github.com/BerriAI/litellm/blob/8d495f56a9cc46be4a8b475c76cf122f340aa138/litellm/proxy/auth/user_api_key_auth.py#L808-L812
async def test_echoed_credential_redacted_from_litellm_proxy(allow_model_requests: None):
    api_key = 'proxy-SECRET-KEY-1234'

    def body(key: str) -> dict[str, str]:
        message = f"Authentication Error, LiteLLM Virtual Key expected. Received={key}, expected to start with 'sk-'."
        return {'message': message, 'type': 'auth_error', 'param': 'None', 'code': '401'}

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, json={'error': body(request.headers['authorization'].removeprefix('Bearer '))})

    provider = LiteLLMProvider(api_key=api_key, api_base='http://localhost/v1', http_client=_mock_client(handler))
    with pytest.raises(ModelAuthenticationError) as exc_info:
        await Agent(OpenAIChatModel('gpt-5.2', provider=provider)).run('hello')

    assert exc_info.value.message == f'status_code: 401, model_name: gpt-5.2, body: {body("[redacted]")}'
    assert exc_info.value.body == body(api_key)


async def test_message_without_the_credential_is_unchanged(allow_model_requests: None):
    body = {'error': {'message': 'Incorrect API key: sk-SEC***1234', 'code': 'invalid_api_key'}}
    agent = Agent(_keyed_openai(_mock_client(_json(401, body))))
    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('hello')

    assert exc_info.value.message == f'status_code: 401, model_name: gpt-5.2, body: {body["error"]}'


@pytest.mark.parametrize('handler', [_echo_error, gave_up_on(_echo_error)], ids=['status', 'transport-gave-up'])
@pytest.mark.parametrize('api_key', ['ollama', '1234567'])
async def test_short_credential_is_not_redacted(allow_model_requests: None, handler: Handler, api_key: str):
    """A placeholder key, like a local server's, would match ordinary words."""
    agent = Agent(_keyed_openai(_mock_client(handler), api_key=api_key))
    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('hello')

    assert f'Bearer {api_key}' in exc_info.value.message


@pytest.mark.parametrize('handler', [_echo_error, gave_up_on(_echo_error)], ids=['status', 'transport-gave-up'])
async def test_eight_character_credential_is_redacted(allow_model_requests: None, handler: Handler):
    agent = Agent(_keyed_openai(_mock_client(handler), api_key='12345678'))
    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('hello')

    assert '12345678' not in exc_info.value.message
    assert '[redacted]' in exc_info.value.message


async def test_echoed_credential_redacted_on_legacy_google_client(allow_model_requests: None):
    def handler(request: httpx.Request) -> httpx.Response:
        message = f'Incorrect API key: {request.headers["x-goog-api-key"]}'
        return httpx.Response(401, json={'error': {'message': message, 'code': 401}})

    with pytest.raises(ModelAuthenticationError) as exc_info:
        await Agent(_legacy_google(handler, api_key=_API_KEY)).run('hello')

    assert _API_KEY not in exc_info.value.message
    assert '[redacted]' in exc_info.value.message


@pytest.mark.parametrize('status_code', [400, 401], ids=['category-400', 'category-401'])
async def test_redacted_message_survives_pickling(allow_model_requests: None, status_code: int):
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status_code, content=_echo_error(request).content)

    with pytest.raises(ModelHTTPError) as exc_info:
        await Agent(_keyed_openai(_mock_client(handler))).run('hello')
    error = exc_info.value

    restored = pickle.loads(pickle.dumps(pickle.loads(pickle.dumps(error))))

    assert type(restored) is type(error)
    assert restored.message == error.message
    assert restored.args == error.args
    assert str(restored) == str(error)
    assert _API_KEY not in str(restored)
    assert restored.body == error.body


# `encode_model_error(error)` of the error in `test_durable_record_of_unredacted_error_is_unchanged`, taken before the
# record could carry a redacted message. An older worker's record has this shape, and an older worker reads this shape.
_EARLIER_STATE: dict[str, object] = {
    'body': {'message': 'no such model'},
    'provider_error_code': None,
    'provider_error_type': None,
    'retry_after': None,
    'in_stream': False,
    'headers': None,
    'suggested_model_id': 'other',
    'hint': 'A hint.',
}
_EARLIER_RECORD: dict[str, object] = {
    'module': 'pydantic_ai.exceptions',
    'qualname': 'ModelHTTPError',
    'args': [404, 'my-model', {'message': 'no such model'}],
    'state': _EARLIER_STATE,
}


def test_durable_record_of_unredacted_error_is_unchanged():
    error = ModelHTTPError(404, 'my-model', {'message': 'no such model'}, suggested_model_id='other', hint='A hint.')

    assert encode_model_error(error) == _EARLIER_RECORD
    restored = decode_model_error(_EARLIER_RECORD)

    assert restored is not None
    assert restored.message == error.message
    assert restored.args == error.args


@pytest.mark.parametrize('status_code', [400, 401], ids=['category-400', 'category-401'])
async def test_redacted_message_survives_durable_record(allow_model_requests: None, status_code: int):
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status_code, content=_echo_error(request).content)

    with pytest.raises(ModelHTTPError) as exc_info:
        await Agent(_keyed_openai(_mock_client(handler))).run('hello')
    error = exc_info.value

    record = json.loads(json.dumps(encode_model_error(error)))
    restored = decode_model_error(record)

    assert restored is not None
    assert type(restored) is type(error)
    assert restored.message == error.message
    assert restored.args == error.args
    assert str(restored) == str(error)
    assert _API_KEY not in str(restored)
    # An older worker reads the same arguments and fields; the redacted message is one extra field to it.
    assert set(record['state']) - set(_EARLIER_STATE) == {'_pydantic_ai_redacted_message'}


async def test_google_error_response_without_a_request(allow_model_requests: None, mocker: MockerFixture):
    model = _keyed_google(_mock_client(_echo_error))
    assert isinstance(model, GoogleModel)
    body = {'error': {'code': 401, 'message': 'Bad credentials', 'status': 'UNAUTHENTICATED'}}
    error = google_errors.ClientError(401, body, httpx2.Response(401))
    mocker.patch.object(model.client.aio.models, 'generate_content', side_effect=error)

    with pytest.raises(ModelAuthenticationError) as exc_info:
        await Agent(model).run('hello')

    assert exc_info.value.message == f'status_code: 401, model_name: gemini-2.5-flash, body: {body}'


@pytest.mark.parametrize(
    'request_headers',
    [pytest.param({'X-Goog-Api-Key': _API_KEY}, id='with-request-info'), pytest.param(None, id='without-request-info')],
)
async def test_google_aiohttp_error_response(
    allow_model_requests: None, mocker: MockerFixture, request_headers: dict[str, str] | None
):
    """`google.genai` answers with an `aiohttp` response for a user's client that has no `httpx` one."""
    model = _keyed_google(_mock_client(_echo_error))
    assert isinstance(model, GoogleModel)
    response = mocker.MagicMock(spec=AiohttpResponse)
    response.headers = {}
    if request_headers is None:
        del response.request_info
    else:
        response.request_info.headers = request_headers
    body = {'error': {'code': 401, 'message': f'Incorrect API key: {_API_KEY}', 'status': 'UNAUTHENTICATED'}}
    error = google_errors.ClientError(401, body, response)
    mocker.patch.object(model.client.aio.models, 'generate_content', side_effect=error)

    with pytest.raises(ModelAuthenticationError) as exc_info:
        await Agent(model).run('hello')

    shown_key = '[redacted]' if request_headers else _API_KEY
    assert exc_info.value.message == (
        f'status_code: 401, model_name: gemini-2.5-flash, body: {body}'.replace(_API_KEY, shown_key)
    )


@pytest.mark.parametrize('provider', ['anthropic', 'openai'])
@pytest.mark.parametrize(
    'api_key',
    ['abcdefgh 12', 'sk-abcdefgh1234 ', 'proxy-SECRET\\KEY-1234'],
    ids=['space-inside', 'trailing-space', 'backslash'],
)
async def test_key_with_a_space_or_backslash_is_redacted(
    allow_model_requests: None, provider: Literal['anthropic', 'openai'], api_key: str
):
    """A key is redacted as the provider reads it: with a space inside it, and without one that trails it.

    A message that renders a `dict` body shows a backslash escaped, and the key is redacted in that form too.
    """
    client = _mock_client(_json(401, {'error': {'message': f'Incorrect API key: {api_key.strip()}', 'code': 401}}))
    if provider == 'anthropic':
        anthropic_client = AsyncAnthropic(
            api_key=api_key, base_url='http://localhost', max_retries=0, http_client=client
        )
        model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(anthropic_client=anthropic_client))
    else:
        model = _keyed_openai(client, api_key=api_key)
    with pytest.raises(ModelAuthenticationError) as exc_info:
        await Agent(model).run('hello')

    assert repr(api_key.strip())[1:-1] not in exc_info.value.message
    assert '[redacted]' in exc_info.value.message
