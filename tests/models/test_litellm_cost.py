"""LiteLLM's reported cost on `RequestUsage.cost`.

LiteLLM reports a non-streaming request's cost in the `x-litellm-response-cost` header, and a streaming request's cost
as `usage.cost` in the final chunk (when `include_cost_in_streaming_usage` is on). These cases stub the HTTP layer
underneath the real provider SDK, as no recorded LiteLLM cassette carries those fields yet:
https://docs.litellm.ai/docs/proxy/response_headers and https://docs.litellm.ai/docs/completion/usage.
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import httpx2
import pytest

from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelInvalidResponseError

from ..conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.litellm import LiteLLMProvider
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='Providers not installed')


def _mock_httpx_client(body: dict[str, Any], headers: dict[str, str] | None = None) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(
        transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json=body, headers=headers))
    )


def _mock_sse_client(events: list[dict[str, Any]]) -> httpx2.AsyncClient:
    content = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [DONE]\n\n'
    return httpx2.AsyncClient(
        transport=httpx2.MockTransport(
            lambda _: httpx2.Response(200, content=content.encode(), headers={'content-type': 'text/event-stream'})
        )
    )


def _completion_body(model: str = 'gpt-4o') -> dict[str, Any]:
    return {
        'id': 'chatcmpl-1',
        'object': 'chat.completion',
        'created': 1704067200,
        'model': model,
        'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'hi'}, 'finish_reason': 'stop'}],
        'usage': {'prompt_tokens': 6, 'completion_tokens': 2, 'total_tokens': 8},
    }


def _stream_events(cost: object = ..., model: str = 'gpt-4o') -> list[dict[str, Any]]:
    chunk = {'id': 'chatcmpl-1', 'object': 'chat.completion.chunk', 'created': 1704067200, 'model': model}
    usage: dict[str, Any] = {'prompt_tokens': 6, 'completion_tokens': 2, 'total_tokens': 8}
    if cost is not ...:
        usage['cost'] = cost
    return [
        {**chunk, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'hi'}, 'finish_reason': 'stop'}]},
        {**chunk, 'choices': [], 'usage': usage},
    ]


def _litellm_model(model_name: str = 'openai/gpt-4o', *, http_client: httpx2.AsyncClient) -> OpenAIChatModel:
    provider = LiteLLMProvider(api_key='mock-api-key', api_base='http://litellm.test/v1', http_client=http_client)
    return OpenAIChatModel(model_name, provider=provider)


# The genai-prices estimate for gpt-4o with 6 input and 2 output tokens.
ESTIMATE = Decimal('0.000035')


@pytest.mark.parametrize(
    'headers, expected_cost',
    [
        pytest.param({'x-litellm-response-cost': '0.0042'}, Decimal('0.0042'), id='cost'),
        pytest.param({'x-litellm-response-cost': '0'}, Decimal('0'), id='zero'),
        pytest.param({}, ESTIMATE, id='missing'),
        pytest.param({'x-litellm-response-cost': 'abc'}, ESTIMATE, id='malformed'),
    ],
)
async def test_litellm_reported_cost_non_streaming(
    allow_model_requests: None, headers: dict[str, str], expected_cost: Decimal
):
    model = _litellm_model(http_client=_mock_httpx_client(_completion_body(), headers))
    result = await Agent(model).run('hello')
    assert result.usage.cost == expected_cost
    assert 'cost' not in result.response.usage.details


@pytest.mark.parametrize(
    'cost, expected_cost',
    [
        pytest.param(4.95e-06, Decimal('4.95e-06'), id='cost'),
        pytest.param(0, Decimal('0'), id='zero'),
        pytest.param(..., ESTIMATE, id='missing'),
        pytest.param('abc', ESTIMATE, id='malformed'),
    ],
)
async def test_litellm_reported_cost_streaming(allow_model_requests: None, cost: object, expected_cost: Decimal):
    model = _litellm_model(http_client=_mock_sse_client(_stream_events(cost)))
    async with Agent(model).run_stream('hello') as result:
        await result.get_output()
    assert result.usage.cost == expected_cost
    assert 'cost' not in result.response.usage.details


async def test_non_litellm_provider_ignores_litellm_header(allow_model_requests: None):
    provider = OpenAIProvider(
        api_key='mock-api-key',
        http_client=_mock_httpx_client(_completion_body(), {'x-litellm-response-cost': '0.0042'}),
    )
    result = await Agent(OpenAIChatModel('gpt-4o', provider=provider)).run('hello')
    assert result.usage.cost == ESTIMATE
    assert 'cost' not in result.response.usage.details


async def test_litellm_plain_text_response_with_header_is_rejected(allow_model_requests: None):
    """A non-JSON 200 carrying the cost header still reaches the normal invalid-response error."""
    client = httpx2.AsyncClient(
        transport=httpx2.MockTransport(
            lambda _: httpx2.Response(
                200,
                text='not json',
                headers={'content-type': 'text/plain', 'x-litellm-response-cost': '0.0042'},
            )
        )
    )
    model = _litellm_model(http_client=client)
    with pytest.raises(ModelInvalidResponseError):
        await Agent(model).run('hello')


def test_map_usage_keeps_unrelated_integer_cost_detail():
    """Without the LiteLLM flag, a flat integer `usage.cost` stays in `details` as it did before."""
    from openai.types.chat import ChatCompletion

    from pydantic_ai.models.openai._response_fields import map_usage

    response = ChatCompletion.model_validate(_completion_body() | {'usage': {**_completion_body()['usage'], 'cost': 7}})
    request_usage = map_usage(response, 'openai', 'https://api.openai.com/v1', 'gpt-4o')

    assert request_usage.details.get('cost') == 7
