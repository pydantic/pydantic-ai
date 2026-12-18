"""Unit tests for `FishAudioProvider` construction and HTTP client lifecycle (no HTTP requests are made, so no VCR cassettes are used)."""

from __future__ import annotations as _annotations

import httpx2
import pytest
from pydantic import SecretStr

from pydantic_ai.exceptions import UserError
from pydantic_ai.providers.fishaudio import FishAudioProvider

from ..conftest import TestEnv


def test_fishaudio_provider(env: TestEnv) -> None:
    env.set('FISH_API_KEY', 'env-api-key')
    provider = FishAudioProvider()
    assert provider.name == 'fishaudio'
    assert provider.base_url == 'https://api.fish.audio'
    assert provider.api_key == 'env-api-key'
    assert isinstance(provider.client, httpx2.AsyncClient)


def test_fishaudio_provider_needs_api_key(env: TestEnv) -> None:
    env.remove('FISH_API_KEY')
    with pytest.raises(UserError, match='FISH_API_KEY'):
        FishAudioProvider()


def test_fishaudio_provider_explicit_key_secret_and_base_url() -> None:
    provider = FishAudioProvider(api_key=SecretStr('secret-key'), base_url='https://fish.example.com/')
    assert provider.api_key == 'secret-key'
    assert provider.base_url == 'https://fish.example.com'


async def test_fishaudio_provider_passes_http_client_through() -> None:
    async with httpx2.AsyncClient() as http_client:
        provider = FishAudioProvider(api_key='api-key', http_client=http_client)
        async with provider:
            assert provider.client is http_client
            assert not http_client.is_closed
        assert not http_client.is_closed


async def test_fishaudio_provider_reentry_recreates_http_client() -> None:
    provider = FishAudioProvider(api_key='api-key')

    async with provider:
        first_client = provider.client
        assert not first_client.is_closed
    assert first_client.is_closed

    async with provider:
        second_client = provider.client
        assert not second_client.is_closed
        assert second_client is not first_client
    assert second_client.is_closed


def test_fishaudio_provider_leaves_the_realtime_profile_to_the_model() -> None:
    assert FishAudioProvider.realtime_model_profile('agent_123') is None
