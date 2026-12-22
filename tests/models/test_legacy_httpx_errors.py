"""Errors a deprecated legacy `httpx.AsyncClient` raises are mapped like their `httpx2` counterparts.

Not VCR tests: a retrying transport that gave up on a status, a refused connection or a timeout raises before the
provider SDK sees a response, so there is nothing to record. A mock transport on a legacy client raises the error
instead.
"""

from __future__ import annotations as _annotations

import json
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime

import httpx
import pytest

from pydantic_ai import (
    Agent,
    ModelAPIError,
    ModelConnectionError,
    ModelHTTPError,
    ModelRateLimitError,
    ModelTimeoutError,
)
from pydantic_ai.messages import ModelRequest
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.batch import Batch, BatchRequest

from ..conftest import try_import

with try_import() as google_imports_successful:
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider

with try_import() as openai_imports_successful:
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = [
    # The providers warn that a legacy client is deprecated.
    pytest.mark.filterwarnings('ignore:`httpx.AsyncClient` support for'),
]

Handler = Callable[[httpx.Request], httpx.Response]

_GOOGLE_RATE_LIMIT: dict[str, object] = {'error': {'code': 429, 'message': 'slow down', 'status': 'RESOURCE_EXHAUSTED'}}
_OPENAI_RATE_LIMIT: dict[str, object] = {
    'error': {'message': 'Rate limit reached', 'type': 'requests', 'code': 'rate_limit_exceeded'}
}


def _gave_up(body: dict[str, object]) -> Handler:
    """What a retrying transport on a legacy client raises once it gave up on a 429."""

    def handler(request: httpx.Request) -> httpx.Response:
        response = httpx.Response(429, json=body, request=request)
        raise httpx.HTTPStatusError('Client error 429', request=request, response=response)

    return handler


def _refused(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError('connection refused', request=request)


def _timed_out(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout('timed out', request=request)


def _google_model(http_client: httpx.AsyncClient) -> GoogleModel:
    provider = GoogleProvider(api_key='test-key', http_client=http_client, base_url='http://localhost')
    return GoogleModel('gemini-2.5-flash', provider=provider)


def _openai_provider(http_client: httpx.AsyncClient) -> OpenAIProvider:
    return OpenAIProvider(api_key='test-key', http_client=http_client, base_url='http://localhost/v1')


async def _run(agent: Agent[None, str], stream: bool) -> None:
    if stream:
        async with agent.run_stream('hello') as result:
            # The error raises while the stream opens.
            await result.get_output()  # pragma: no cover
    else:
        await agent.run('hello')


async def _check_batch(model: Model) -> None:
    """Check on a batch the model encoded a request for, which makes its first HTTP request."""
    request = BatchRequest(custom_id='item', messages=[ModelRequest.user_text_prompt('hello')])
    batch = Batch(
        id='batches/item',
        model_name=model.model_name,
        provider_name=model.system,
        group=(await model.batch_encode(request)).group,
        status='in_progress',
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        request_count=1,
    )
    await model.batch_status(batch)


_GOOGLE_ERRORS = [
    pytest.param(_gave_up(_GOOGLE_RATE_LIMIT), ModelRateLimitError, httpx.HTTPStatusError, id='gave-up-status'),
    pytest.param(_refused, ModelConnectionError, httpx.ConnectError, id='connect'),
    pytest.param(_timed_out, ModelTimeoutError, httpx.ReadTimeout, id='timeout'),
]


@pytest.mark.skipif(not google_imports_successful(), reason='google-genai not installed')
@pytest.mark.parametrize('stream', [False, True], ids=['request', 'stream'])
@pytest.mark.parametrize(('handler', 'expected', 'cause'), _GOOGLE_ERRORS)
async def test_google_legacy_client_errors_are_mapped(
    allow_model_requests: None,
    handler: Handler,
    expected: type[ModelAPIError],
    cause: type[Exception],
    stream: bool,
) -> None:
    """`google.genai` lets a legacy client's status and transport errors through unwrapped, as it does `httpx2`'s."""
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        agent = Agent(_google_model(http_client))
        with pytest.raises(ModelAPIError) as exc_info:
            await _run(agent, stream)

    assert isinstance(exc_info.value, expected)
    assert isinstance(exc_info.value, ModelTimeoutError) == (expected is ModelTimeoutError)
    assert isinstance(exc_info.value.__cause__, cause)


class _BrokenOffStream(httpx.AsyncByteStream):
    """An SSE body whose connection breaks off after its first event."""

    async def __aiter__(self) -> AsyncIterator[bytes]:
        chunk = {'candidates': [{'content': {'role': 'model', 'parts': [{'text': 'Hel'}]}, 'index': 0}]}
        yield f'data: {json.dumps(chunk)}\r\n\r\n'.encode()
        raise httpx.ReadError('connection reset')


@pytest.mark.skipif(not google_imports_successful(), reason='google-genai not installed')
async def test_google_legacy_client_error_while_streaming_is_mapped(allow_model_requests: None) -> None:
    """A legacy client's transport error raised while the streamed body is read is mapped too, not only on the first."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={'content-type': 'text/event-stream'}, stream=_BrokenOffStream(), request=request
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        agent = Agent(_google_model(http_client))
        with pytest.raises(ModelConnectionError) as exc_info:
            async with agent.run_stream('hello') as result:
                await result.get_output()

    assert isinstance(exc_info.value.__cause__, httpx.ReadError)


@pytest.mark.skipif(not google_imports_successful(), reason='google-genai not installed')
@pytest.mark.parametrize(('handler', 'expected', 'cause'), _GOOGLE_ERRORS)
async def test_google_legacy_client_count_tokens_errors_are_mapped(
    allow_model_requests: None, handler: Handler, expected: type[ModelAPIError], cause: type[Exception]
) -> None:
    """`count_tokens` maps a legacy client's errors like the request does."""
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        model = _google_model(http_client)
        with pytest.raises(ModelAPIError) as exc_info:
            await model.count_tokens([ModelRequest.user_text_prompt('hello')], None, ModelRequestParameters())

    assert isinstance(exc_info.value, expected)
    assert isinstance(exc_info.value, ModelTimeoutError) == (expected is ModelTimeoutError)
    assert isinstance(exc_info.value.__cause__, cause)


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
@pytest.mark.parametrize('stream', [False, True], ids=['request', 'stream'])
@pytest.mark.parametrize('model_class', ['chat', 'responses'])
async def test_openai_legacy_client_gave_up_status_is_mapped(
    allow_model_requests: None, model_class: str, stream: bool
) -> None:
    """`openai` lets a legacy client's status error through unwrapped, as it does `httpx2`'s."""
    async with httpx.AsyncClient(transport=httpx.MockTransport(_gave_up(_OPENAI_RATE_LIMIT))) as http_client:
        provider = _openai_provider(http_client)
        model = (
            OpenAIChatModel('gpt-5.2', provider=provider)
            if model_class == 'chat'
            else OpenAIResponsesModel('gpt-5.2', provider=provider)
        )
        agent = Agent(model, model_settings={'max_retries': 0})
        with pytest.raises(ModelRateLimitError) as exc_info:
            await _run(agent, stream)

    assert isinstance(exc_info.value, ModelHTTPError)
    assert exc_info.value.status_code == 429
    assert isinstance(exc_info.value.__cause__, httpx.HTTPStatusError)


class _ErrorBodyBreakingOff(httpx.AsyncByteStream):
    """An error status's body that breaks off after its first chunk, as when a proxy cuts the connection."""

    def __init__(self, error: type[httpx.TransportError]) -> None:
        self.error = error

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'{"error": {"mess'
        raise self.error('failed')


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
@pytest.mark.parametrize('model_class', ['chat', 'responses'])
@pytest.mark.parametrize(
    ('error', 'expected'),
    [
        pytest.param(httpx.RemoteProtocolError, ModelConnectionError, id='protocol'),
        pytest.param(httpx.ReadTimeout, ModelTimeoutError, id='timeout'),
    ],
)
async def test_openai_legacy_client_error_body_breaking_off_is_mapped(
    allow_model_requests: None, model_class: str, error: type[httpx.TransportError], expected: type[ModelAPIError]
) -> None:
    """A legacy transport error raised while `openai` reads a streamed request's error body is mapped too.

    `openai` reads that body outside the code that wraps transport errors in its `APIConnectionError`.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503, headers={'content-type': 'application/json'}, stream=_ErrorBodyBreakingOff(error), request=request
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        provider = _openai_provider(http_client)
        model = (
            OpenAIChatModel('gpt-5.2', provider=provider)
            if model_class == 'chat'
            else OpenAIResponsesModel('gpt-5.2', provider=provider)
        )
        agent = Agent(model, model_settings={'max_retries': 0})
        with pytest.raises(ModelConnectionError) as exc_info:
            await _run(agent, stream=True)

    assert isinstance(exc_info.value, expected)
    assert isinstance(exc_info.value, ModelTimeoutError) == (expected is ModelTimeoutError)
    assert isinstance(exc_info.value.__cause__, error)


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
async def test_openai_responses_legacy_client_compaction_gave_up_status_is_mapped(allow_model_requests: None) -> None:
    """The Responses API's compaction request maps a legacy client's status error like a request does."""
    async with httpx.AsyncClient(transport=httpx.MockTransport(_gave_up(_OPENAI_RATE_LIMIT))) as http_client:
        model = OpenAIResponsesModel('gpt-5.2', provider=_openai_provider(http_client))
        with pytest.raises(ModelRateLimitError) as exc_info:
            await model.compact_messages(
                ModelRequestContext(
                    model=model,
                    messages=[ModelRequest.user_text_prompt('hello')],
                    model_settings={'max_retries': 0},
                    model_request_parameters=ModelRequestParameters(),
                )
            )

    assert isinstance(exc_info.value.__cause__, httpx.HTTPStatusError)


@pytest.mark.parametrize(
    'provider',
    [
        pytest.param(
            'google',
            marks=pytest.mark.skipif(not google_imports_successful(), reason='google-genai not installed'),
        ),
        pytest.param(
            'openai',
            marks=pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed'),
        ),
    ],
)
async def test_legacy_client_batch_status_error_is_mapped(allow_model_requests: None, provider: str) -> None:
    """A batch call maps a legacy client's status error like a request does."""
    body = _GOOGLE_RATE_LIMIT if provider == 'google' else _OPENAI_RATE_LIMIT
    async with httpx.AsyncClient(transport=httpx.MockTransport(_gave_up(body))) as http_client:
        model = (
            _google_model(http_client)
            if provider == 'google'
            else OpenAIResponsesModel('gpt-5.2', provider=_openai_provider(http_client))
        )
        with pytest.raises(ModelRateLimitError) as exc_info:
            await _check_batch(model)

    assert isinstance(exc_info.value.__cause__, httpx.HTTPStatusError)
