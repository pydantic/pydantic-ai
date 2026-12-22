"""Errors a deprecated legacy `httpx.AsyncClient` raises are mapped like their `httpx2` counterparts.

Not VCR tests: a retrying transport that gave up on a status, or a refused connection, raises before the provider SDK
sees a response, so there is nothing to record. A mock transport on a legacy client raises the error instead.
"""

from __future__ import annotations as _annotations

from collections.abc import Callable

import httpx
import pytest

from pydantic_ai import Agent, ModelAPIError, ModelConnectionError, ModelHTTPError, ModelRateLimitError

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


def _gave_up(body: dict[str, object]) -> Handler:
    """What a retrying transport on a legacy client raises once it gave up on a 429."""

    def handler(request: httpx.Request) -> httpx.Response:
        response = httpx.Response(429, json=body, request=request)
        raise httpx.HTTPStatusError('Client error 429', request=request, response=response)

    return handler


def _refused(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError('connection refused', request=request)


async def _run(agent: Agent[None, str], stream: bool) -> None:
    if stream:
        async with agent.run_stream('hello') as result:
            # The error raises while the stream opens.
            await result.get_output()  # pragma: no cover
    else:
        await agent.run('hello')


@pytest.mark.skipif(not google_imports_successful(), reason='google-genai not installed')
@pytest.mark.parametrize('stream', [False, True], ids=['request', 'stream'])
@pytest.mark.parametrize(
    ('handler', 'expected', 'cause'),
    [
        pytest.param(
            _gave_up({'error': {'code': 429, 'message': 'slow down', 'status': 'RESOURCE_EXHAUSTED'}}),
            ModelRateLimitError,
            httpx.HTTPStatusError,
            id='gave-up-status',
        ),
        pytest.param(_refused, ModelConnectionError, httpx.ConnectError, id='connect'),
    ],
)
async def test_google_legacy_client_errors_are_mapped(
    allow_model_requests: None,
    handler: Handler,
    expected: type[ModelAPIError],
    cause: type[Exception],
    stream: bool,
) -> None:
    """`google.genai` lets a legacy client's status and transport errors through unwrapped, as it does `httpx2`'s."""
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        provider = GoogleProvider(api_key='test-key', http_client=http_client, base_url='http://localhost')
        agent = Agent(GoogleModel('gemini-2.5-flash', provider=provider))
        with pytest.raises(ModelAPIError) as exc_info:
            await _run(agent, stream)

    assert type(exc_info.value) is expected
    assert isinstance(exc_info.value.__cause__, cause)


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
@pytest.mark.parametrize('stream', [False, True], ids=['request', 'stream'])
@pytest.mark.parametrize('model_class', ['chat', 'responses'])
async def test_openai_legacy_client_gave_up_status_is_mapped(
    allow_model_requests: None, model_class: str, stream: bool
) -> None:
    """`openai` lets a legacy client's status error through unwrapped, as it does `httpx2`'s.

    A legacy client's transport errors need nothing here: `openai` wraps them in its own `APIConnectionError`.
    """
    handler = _gave_up({'error': {'message': 'Rate limit reached', 'type': 'requests', 'code': 'rate_limit_exceeded'}})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        provider = OpenAIProvider(api_key='test-key', http_client=http_client, base_url='http://localhost/v1')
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
