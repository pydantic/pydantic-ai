from __future__ import annotations as _annotations

import re
from collections.abc import Callable
from functools import partial

import httpx
import httpx2
import pytest
from pydantic import JsonValue

from pydantic_ai import Agent
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.exceptions import UserError
from pydantic_ai.settings import ModelSettings

from .._inline_snapshot import snapshot
from ..conftest import TestEnv, try_import

with try_import() as imports_successful:
    from mistralai.client import Mistral

    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.providers.mistral import MistralProvider


pytestmark = pytest.mark.skipif(not imports_successful(), reason='mistral not installed')


async def test_mistral_provider():
    provider = MistralProvider(api_key='api-key')
    assert provider.name == 'mistral'
    assert provider.base_url == 'https://api.mistral.ai'
    assert isinstance(provider.client, Mistral)
    assert provider.client.sdk_configuration.security.api_key == 'api-key'  # pyright: ignore[reportFunctionMemberAccess, reportOptionalMemberAccess]
    assert isinstance(provider.client.sdk_configuration.async_client, httpx2.AsyncClient)

    async with provider:
        pass

    assert provider.client.sdk_configuration.async_client.is_closed


def test_mistral_provider_need_api_key(env: TestEnv) -> None:
    env.remove('MISTRAL_API_KEY')
    with pytest.raises(
        UserError,
        match=re.escape(
            'Set the `MISTRAL_API_KEY` environment variable or pass it via `MistralProvider(api_key=...)`'
            ' to use the Mistral provider.'
        ),
    ):
        MistralProvider()


async def test_mistral_provider_pass_httpx2_client() -> None:
    async with httpx2.AsyncClient() as http_client:
        provider = MistralProvider(http_client=http_client, api_key='api-key')
        assert provider.client.sdk_configuration.async_client is http_client

        async with provider:
            pass

        assert not http_client.is_closed


async def test_mistral_provider_deprecates_legacy_httpx_client() -> None:
    async with httpx.AsyncClient() as http_client:
        with pytest.warns(
            PydanticAIDeprecationWarning,
            match=r'`httpx\.AsyncClient`.*removed in v3.*`httpx2\.AsyncClient`',
        ) as warnings:
            provider = MistralProvider(http_client=http_client, api_key='api-key')

        assert warnings[0].filename == __file__
        assert provider.client.sdk_configuration.async_client is http_client
        async with provider:
            pass
        assert not http_client.is_closed


async def test_mistral_provider_pass_mistral_client() -> None:
    async with httpx2.AsyncClient() as http_client:
        mistral_client = Mistral(api_key='api-key', async_client=http_client)
        provider = MistralProvider(mistral_client=mistral_client)
        assert provider.client is mistral_client

        async with provider:
            pass

        assert provider.client.sdk_configuration.async_client is http_client
        assert not http_client.is_closed


_CHAT_COMPLETION: dict[str, JsonValue] = {
    'id': 'cmpl-1',
    'object': 'chat.completion',
    'created': 0,
    'model': 'mistral-small-latest',
    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'Paris'}, 'finish_reason': 'stop'}],
    'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
}


@pytest.fixture
def sent_timeouts(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, float | None]]:
    """Make both HTTPX families' transports record each request's timeouts and answer with a chat completion.

    The per-phase timeouts travel in `request.extensions`, which a cassette doesn't record, so these
    tests stop at the transport, the layer HTTPX hands them to, instead of replaying one.
    """
    sent: list[dict[str, float | None]] = []

    async def handle_httpx2(self: httpx2.AsyncHTTPTransport, request: httpx2.Request) -> httpx2.Response:
        sent.append(request.extensions['timeout'])
        return httpx2.Response(200, json=_CHAT_COMPLETION)

    async def handle_httpx(self: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        sent.append(request.extensions['timeout'])
        return httpx.Response(200, json=_CHAT_COMPLETION)

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, 'handle_async_request', handle_httpx2)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', handle_httpx)
    return sent


async def test_mistral_provider_client_timeout(
    allow_model_requests: None, sent_timeouts: list[dict[str, float | None]]
):
    """The client the provider creates sends its own read timeout in place of the Mistral SDK's, and keeps its connect timeout."""
    agent = Agent(MistralModel('mistral-small-latest', provider=MistralProvider(api_key='test')))

    async with agent:
        result = await agent.run('What is the capital of France?')

    assert result.output == 'Paris'
    assert sent_timeouts == snapshot([{'connect': 5, 'read': 600.0, 'write': 600.0, 'pool': 600.0}])


@pytest.mark.parametrize(
    'build_client,model_settings,expected',
    [
        pytest.param(
            httpx2.AsyncClient,
            {},
            snapshot({'connect': 300.0, 'read': 300.0, 'write': 300.0, 'pool': 300.0}),
            id='httpx-default-timeout-keeps-sdk-default',
        ),
        pytest.param(
            partial(httpx2.AsyncClient, timeout=30),
            {},
            snapshot({'connect': 30.0, 'read': 30.0, 'write': 30.0, 'pool': 30.0}),
            id='client-timeout',
        ),
        pytest.param(
            partial(httpx2.AsyncClient, timeout=httpx2.Timeout(60, connect=5)),
            {},
            snapshot({'connect': 60.0, 'read': 60.0, 'write': 60.0, 'pool': 60.0}),
            id='read-timeout-sets-every-phase',
        ),
        pytest.param(
            partial(httpx2.AsyncClient, timeout=30),
            {'timeout': 120},
            snapshot({'connect': 120.0, 'read': 120.0, 'write': 120.0, 'pool': 120.0}),
            id='model-settings-timeout-wins',
        ),
        pytest.param(
            partial(httpx2.AsyncClient, timeout=None),
            {},
            snapshot({'connect': 300.0, 'read': 300.0, 'write': 300.0, 'pool': 300.0}),
            id='no-read-timeout-keeps-sdk-default',
        ),
    ],
)
async def test_mistral_provider_custom_client_timeout(
    allow_model_requests: None,
    sent_timeouts: list[dict[str, float | None]],
    build_client: Callable[[], httpx2.AsyncClient],
    model_settings: ModelSettings,
    expected: dict[str, float | None],
):
    """The Mistral SDK sends a timeout with every request, so the provider hands it the read timeout of a client passed to it.

    A client that keeps httpx's default timeout was most likely passed for something else, such as a proxy,
    so it keeps the SDK's default rather than cutting requests off at 5 seconds.
    """
    async with build_client() as http_client:
        provider = MistralProvider(api_key='test', http_client=http_client)
        agent = Agent(MistralModel('mistral-small-latest', provider=provider))
        result = await agent.run('What is the capital of France?', model_settings=model_settings)

    assert result.output == 'Paris'
    assert sent_timeouts == [expected]


async def test_mistral_provider_legacy_client_with_httpx_default_timeout(
    allow_model_requests: None, sent_timeouts: list[dict[str, float | None]]
):
    """A legacy `httpx.AsyncClient` with httpx's default timeout keeps the SDK's default too."""
    async with httpx.AsyncClient() as http_client:
        with pytest.warns(PydanticAIDeprecationWarning, match=r'`httpx\.AsyncClient`'):
            provider = MistralProvider(api_key='test', http_client=http_client)
        agent = Agent(MistralModel('mistral-small-latest', provider=provider))
        result = await agent.run('What is the capital of France?')

    assert result.output == 'Paris'
    assert sent_timeouts == snapshot([{'connect': 300.0, 'read': 300.0, 'write': 300.0, 'pool': 300.0}])


def test_mistral_provider_with_base_url() -> None:
    # Test with environment variable for base_url
    provider = MistralProvider(
        mistral_client=Mistral(api_key='test-api-key', server_url='https://custom.mistral.com/v1'),
    )
    assert provider.base_url == 'https://custom.mistral.com/v1'


def test_mistral_provider_model_profile_sets_inline_flag():
    profile = MistralProvider.model_profile('mistral-large-latest')
    assert profile.get('supports_inline_system_prompts', False) is True
    assert profile.get('supports_thinking', False) is False

    magistral_profile = MistralProvider.model_profile('magistral-medium-2509')
    assert magistral_profile.get('supports_inline_system_prompts', False) is True
    assert magistral_profile.get('supports_thinking', False) is True
