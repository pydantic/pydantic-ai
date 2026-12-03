"""The run's `user_id` on requests to the Pydantic AI Gateway, as `X-Pydantic-End-User-Id`.

Stubbed HTTP, not VCR: what's asserted is the header the Gateway provider's request hook adds as each request
leaves, including a streamed request, which opens lazily while the caller iterates, and a redirect away from
the Gateway.
"""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

from ..conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.gateway import gateway_provider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')

GATEWAY_BASE_URL = 'https://gateway.pydantic.dev/proxy'


def _openai_gateway_transport(end_user_ids: list[str | None]) -> httpx2.MockTransport:
    """A Gateway that answers chat completions, streamed or not, and records each request's end-user header."""
    completion: dict[str, Any] = {'id': 'c', 'object': 'chat.completion', 'created': 0, 'model': 'gpt-5'}
    chunks: list[dict[str, Any]] = [
        {'index': 0, 'delta': {'role': 'assistant', 'content': 'hi'}, 'finish_reason': None},
        {'index': 0, 'delta': {}, 'finish_reason': 'stop'},
    ]
    stream_body = ''.join(
        f'data: {json.dumps({**completion, "object": "chat.completion.chunk", "choices": [chunk]})}\n\n'
        for chunk in chunks
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        end_user_ids.append(request.headers.get('X-Pydantic-End-User-Id'))
        if json.loads(request.content).get('stream'):
            return httpx2.Response(
                200, text=stream_body + 'data: [DONE]\n\n', headers={'content-type': 'text/event-stream'}
            )
        message = {'index': 0, 'message': {'role': 'assistant', 'content': 'hi'}, 'finish_reason': 'stop'}
        return httpx2.Response(200, json={**completion, 'choices': [message]})

    return httpx2.MockTransport(handler)


async def test_a_runs_user_id_goes_to_the_gateway_with_each_request(allow_model_requests: None) -> None:
    end_user_ids: list[str | None] = []
    async with httpx2.AsyncClient(transport=_openai_gateway_transport(end_user_ids)) as http_client:
        provider = gateway_provider('openai', http_client=http_client, api_key='gw-key', base_url=GATEWAY_BASE_URL)
        agent = Agent(OpenAIChatModel('gpt-5', provider=provider))
        await agent.run('hi', user_id='user-1')
        await agent.run('hi', user_id='alice@example.com')
        async with agent.run_stream('hi', user_id='u-3') as result:
            assert await result.get_output() == 'hi'
        await agent.run('hi')

    assert end_user_ids == ['user-1', 'alice@example.com', 'u-3', None]


@pytest.mark.parametrize('user_id', ['jürgen', 'user-1\r\nX-Injected: 1', 'pydantic:admin', 'x' * 129])
async def test_a_user_id_the_gateway_would_reject_is_not_sent(allow_model_requests: None, user_id: str) -> None:
    end_user_ids: list[str | None] = []
    async with httpx2.AsyncClient(transport=_openai_gateway_transport(end_user_ids)) as http_client:
        provider = gateway_provider('openai', http_client=http_client, api_key='gw-key', base_url=GATEWAY_BASE_URL)
        agent = Agent(OpenAIChatModel('gpt-5', provider=provider))
        with pytest.warns(UserWarning, match="isn't a valid Gateway end-user ID"):
            await agent.run('hi', user_id=user_id)

    assert end_user_ids == [None]


async def test_a_runs_user_id_stays_with_the_gateway() -> None:
    """Neither a request to another host on the same client nor a redirect away from the Gateway carries it."""
    sent: list[tuple[str, str | None]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append((request.url.host, request.headers.get('X-Pydantic-End-User-Id')))
        if request.url.host == 'gateway.pydantic.dev':
            return httpx2.Response(302, headers={'location': 'https://elsewhere.example.com/landing'})
        return httpx2.Response(200)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler), follow_redirects=True) as http_client:
        gateway_provider('openai', http_client=http_client, api_key='gw-key', base_url=GATEWAY_BASE_URL)
        agent = Agent(TestModel(call_tools=['fetch']))

        @agent.tool_plain
        async def fetch() -> str:
            await http_client.get('https://other.example.com/')
            await http_client.get(f'{GATEWAY_BASE_URL}/openai/models')
            return 'done'

        await agent.run('hi', user_id='user-1')

    assert sent == [
        ('other.example.com', None),
        ('gateway.pydantic.dev', 'user-1'),
        ('elsewhere.example.com', None),
    ]
