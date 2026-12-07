from __future__ import annotations as _annotations

import httpx2
import pytest

from pydantic_ai.exceptions import UserError
from pydantic_ai.providers.deepgram import DeepgramProvider

from ..conftest import TestEnv


def test_deepgram_provider(env: TestEnv):
    env.set('DEEPGRAM_API_KEY', 'env-api-key')
    provider = DeepgramProvider()
    assert provider.name == 'deepgram'
    assert provider.base_url == 'https://api.deepgram.com'
    assert provider.api_key == 'env-api-key'
    assert isinstance(provider.client, httpx2.AsyncClient)


def test_deepgram_provider_needs_api_key(env: TestEnv) -> None:
    env.remove('DEEPGRAM_API_KEY')
    with pytest.raises(UserError, match='DEEPGRAM_API_KEY'):
        DeepgramProvider()


def test_deepgram_provider_explicit_key_and_base_url() -> None:
    provider = DeepgramProvider(api_key='api-key', base_url='https://api.eu.deepgram.com/')
    assert provider.api_key == 'api-key'
    assert provider.base_url == 'https://api.eu.deepgram.com'


async def test_deepgram_provider_passes_http_client_through() -> None:
    async with httpx2.AsyncClient() as http_client:
        provider = DeepgramProvider(api_key='api-key', http_client=http_client)
        assert provider.client is http_client
        assert provider._own_http_client is None  # pyright: ignore[reportPrivateUsage]


async def test_deepgram_provider_replaces_recreated_http_client() -> None:
    provider = DeepgramProvider(api_key='api-key')
    async with httpx2.AsyncClient() as replacement:
        provider._set_http_client(replacement)  # pyright: ignore[reportPrivateUsage]
        assert provider.client is replacement
