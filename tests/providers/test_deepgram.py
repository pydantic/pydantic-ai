from __future__ import annotations as _annotations

import httpx2
import pytest

from pydantic_ai.exceptions import UserError
from pydantic_ai.providers.deepgram import DeepgramProvider

from ..conftest import TestEnv


def test_deepgram_provider(env: TestEnv):
    """Not a VCR test: verifies local env-var API key resolution and default client setup with no API call."""
    env.set('DEEPGRAM_API_KEY', 'env-api-key')
    assert DeepgramProvider.credential_env_vars == ('DEEPGRAM_API_KEY',)
    provider = DeepgramProvider()
    assert provider.name == 'deepgram'
    assert provider.base_url == 'https://api.deepgram.com'
    assert provider.api_key == 'env-api-key'
    assert isinstance(provider.client, httpx2.AsyncClient)


def test_deepgram_provider_needs_api_key(env: TestEnv) -> None:
    """Not a VCR test: verifies local `UserError` before any network request when `DEEPGRAM_API_KEY` is unset."""
    env.remove('DEEPGRAM_API_KEY')
    with pytest.raises(UserError, match='DEEPGRAM_API_KEY'):
        DeepgramProvider()


def test_deepgram_provider_explicit_key_and_base_url() -> None:
    """Not a VCR test: verifies local constructor handling of explicit `api_key` and `base_url` normalization."""
    provider = DeepgramProvider(api_key='api-key', base_url='https://api.eu.deepgram.com/')
    assert provider.api_key == 'api-key'
    assert provider.base_url == 'https://api.eu.deepgram.com'


async def test_deepgram_provider_passes_http_client_through() -> None:
    """Not a VCR test: asserts injected `http_client` identity and ownership tracking without network I/O."""
    async with httpx2.AsyncClient() as http_client:
        provider = DeepgramProvider(api_key='api-key', http_client=http_client)
        assert provider.client is http_client
        assert provider._own_http_client is None  # pyright: ignore[reportPrivateUsage]


async def test_deepgram_provider_replaces_recreated_http_client() -> None:
    """Not a VCR test: exercises local async context re-entry and owned HTTP client replacement with no API exchange."""
    provider = DeepgramProvider(api_key='api-key')
    async with provider:
        first = provider.client
    assert first.is_closed
    async with provider:
        assert provider.client is not first
        assert not provider.client.is_closed
