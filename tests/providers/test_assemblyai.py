from __future__ import annotations as _annotations

import httpx2
import pytest

from pydantic_ai.exceptions import UserError
from pydantic_ai.providers.assemblyai import AssemblyAIProvider

from ..conftest import TestEnv


def test_assemblyai_provider(env: TestEnv):
    env.set('ASSEMBLYAI_API_KEY', 'env-api-key')
    provider = AssemblyAIProvider()
    assert provider.name == 'assemblyai'
    assert provider.base_url == 'https://api.assemblyai.com'
    assert provider.api_key == 'env-api-key'
    assert isinstance(provider.client, httpx2.AsyncClient)


def test_assemblyai_provider_needs_api_key(env: TestEnv) -> None:
    env.remove('ASSEMBLYAI_API_KEY')
    with pytest.raises(UserError, match='ASSEMBLYAI_API_KEY'):
        AssemblyAIProvider()


def test_assemblyai_provider_explicit_key_and_base_url() -> None:
    provider = AssemblyAIProvider(api_key='api-key', base_url='https://api.eu.assemblyai.com/')
    assert provider.api_key == 'api-key'
    assert provider.base_url == 'https://api.eu.assemblyai.com'


async def test_assemblyai_provider_passes_http_client_through() -> None:
    async with httpx2.AsyncClient() as http_client:
        provider = AssemblyAIProvider(api_key='api-key', http_client=http_client)
        assert provider.client is http_client
        assert provider._own_http_client is None  # pyright: ignore[reportPrivateUsage]


async def test_assemblyai_provider_replaces_recreated_http_client() -> None:
    provider = AssemblyAIProvider(api_key='api-key')
    async with httpx2.AsyncClient() as replacement:
        provider._set_http_client(replacement)  # pyright: ignore[reportPrivateUsage]
        assert provider.client is replacement
