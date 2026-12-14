"""Redirect handling of the OAuth-credential providers: token requests and the headers sent to the provider's host."""

from __future__ import annotations

from functools import partial

import httpx2
import pytest
from pydantic import TypeAdapter

from pydantic_ai.exceptions import ModelAPIError

from ..conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai.providers._oauth_provider import post_token_request
    from pydantic_ai.providers.openai_chatgpt import OpenAIChatGPTCredentials, OpenAIChatGPTProvider
    from pydantic_ai.providers.openai_codex import OpenAICodexCredentials, OpenAICodexProvider

pytestmark = [pytest.mark.skipif(not imports_successful(), reason='OpenAI client not installed')]

PROVIDER_HEADERS = ('authorization', 'chatgpt-account-id', 'originator')


def redirecting_handler(seen: list[httpx2.Request], location: str):
    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if request.url.path == '/redirect':
            return httpx2.Response(307, headers={'location': location})
        return httpx2.Response(200, json={'ok': True})

    return handler


@pytest.mark.parametrize('own_client', [True, False])
async def test_token_request_does_not_follow_a_redirect(own_client: bool, monkeypatch: pytest.MonkeyPatch):
    """No recorded OpenAI exchange redirects, so the redirect comes from a `MockTransport`."""
    seen: list[httpx2.Request] = []
    transport = httpx2.MockTransport(redirecting_handler(seen, 'https://other.example.net/token'))
    http_client: httpx2.AsyncClient | None = None
    if own_client:
        monkeypatch.setattr(
            httpx2, 'AsyncClient', partial(httpx2.AsyncClient, transport=transport, follow_redirects=True)
        )
    else:
        http_client = httpx2.AsyncClient(transport=transport, follow_redirects=True)

    with pytest.raises(ModelAPIError, match='failed with status 307'):
        await post_token_request(
            'https://api.example.com/redirect',
            {'grant_type': 'refresh_token'},
            TypeAdapter(dict[str, bool]),
            provider_name='test',
            http_client=http_client,
        )

    assert [str(request.url) for request in seen] == ['https://api.example.com/redirect']


def make_provider(kind: str, client: httpx2.AsyncClient) -> OpenAICodexProvider | OpenAIChatGPTProvider:
    if kind == 'codex':
        return OpenAICodexProvider(
            credentials=OpenAICodexCredentials(access_token='access-1', refresh_token='refresh-1', account_id='acct-1'),
            base_url='https://api.example.com/v1',
            http_client=client,
        )
    return OpenAIChatGPTProvider(
        credentials=OpenAIChatGPTCredentials(
            client_id='client-1',
            access_token='access-1',
            refresh_token='refresh-1',
            scope='chatgpt.tokens.use.direct',
        ),
        base_url='https://api.example.com/v1',
        http_client=client,
    )


@pytest.mark.parametrize(
    'location',
    [
        'https://other.example.net/collect',
        'http://api.example.com/collect',
        'https://api.example.com:8443/collect',
    ],
)
@pytest.mark.parametrize('kind', ['codex', 'chatgpt'])
async def test_redirect_to_another_host_carries_no_provider_headers(kind: str, location: str):
    """No recorded OpenAI exchange redirects, so the redirect comes from a `MockTransport`."""
    seen: list[httpx2.Request] = []
    transport = httpx2.MockTransport(redirecting_handler(seen, location))
    async with httpx2.AsyncClient(transport=transport, follow_redirects=True) as client:
        make_provider(kind, client)
        await client.post('https://api.example.com/redirect', json={})

    first, redirected = seen
    assert first.headers['authorization'] == 'Bearer access-1'
    assert str(redirected.url) == location
    assert [name for name in PROVIDER_HEADERS if name in redirected.headers] == []


@pytest.mark.parametrize(
    'kind,expected',
    [
        ('codex', {'authorization': 'Bearer access-1', 'chatgpt-account-id': 'acct-1', 'originator': 'pydantic-ai'}),
        ('chatgpt', {'authorization': 'Bearer access-1'}),
    ],
)
async def test_redirect_within_the_provider_host_keeps_provider_headers(kind: str, expected: dict[str, str]):
    """No recorded OpenAI exchange redirects, so the redirect comes from a `MockTransport`."""
    seen: list[httpx2.Request] = []
    transport = httpx2.MockTransport(redirecting_handler(seen, 'https://api.example.com/collect'))
    async with httpx2.AsyncClient(transport=transport, follow_redirects=True) as client:
        make_provider(kind, client)
        await client.post('https://api.example.com/redirect', json={})
        await client.get('https://api.example.com/direct')

    sent = [{name: request.headers[name] for name in PROVIDER_HEADERS if name in request.headers} for request in seen]
    assert sent == [expected, expected, expected]


async def test_headers_set_by_the_caller_are_kept_on_a_request_to_another_host():
    """The client may be reused for other destinations: the provider only takes back what it injected.

    The request goes to a host the provider doesn't own, so no OpenAI exchange exists to record; the
    claim is about the client-side hook, with the redirect coming from a `MockTransport`.
    """
    seen: list[httpx2.Request] = []
    transport = httpx2.MockTransport(redirecting_handler(seen, 'https://other.example.net/collect'))
    async with httpx2.AsyncClient(transport=transport, follow_redirects=True) as client:
        make_provider('codex', client)
        await client.get('https://other.example.net/redirect', headers={'originator': 'my-app'})

    assert [request.headers['originator'] for request in seen] == ['my-app', 'my-app']
