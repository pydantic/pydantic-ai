from __future__ import annotations as _annotations

import os
from typing import Any
from unittest.mock import Mock, patch

import pytest

from pydantic_ai.exceptions import UserError
from pydantic_ai.providers import Provider, infer_provider, infer_provider_class
from pydantic_ai.providers.cloudflare import CloudflareProvider

from ..conftest import try_import

with try_import() as imports_successful:
    from google.auth.exceptions import DefaultCredentialsError, GoogleAuthError
    from openai import OpenAIError

    from pydantic_ai.providers._gateway_doubleword import DoublewordGatewayProvider
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.azure import AzureProvider
    from pydantic_ai.providers.bedrock import BedrockProvider
    from pydantic_ai.providers.cerebras import CerebrasProvider
    from pydantic_ai.providers.claude_agent import ClaudeAgentProvider
    from pydantic_ai.providers.cohere import CohereProvider
    from pydantic_ai.providers.crusoe import CrusoeProvider
    from pydantic_ai.providers.deepgram import DeepgramProvider
    from pydantic_ai.providers.deepseek import DeepSeekProvider
    from pydantic_ai.providers.elevenlabs import ElevenLabsProvider
    from pydantic_ai.providers.fireworks import FireworksProvider
    from pydantic_ai.providers.fishaudio import FishAudioProvider
    from pydantic_ai.providers.github import GitHubProvider  # pyright: ignore[reportDeprecated]
    from pydantic_ai.providers.github_copilot import GitHubCopilotProvider
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.google_cloud import GoogleCloudProvider
    from pydantic_ai.providers.groq import GroqProvider
    from pydantic_ai.providers.heroku import HerokuProvider
    from pydantic_ai.providers.litellm import LiteLLMProvider
    from pydantic_ai.providers.meta import MetaProvider
    from pydantic_ai.providers.mistral import MistralProvider
    from pydantic_ai.providers.moonshotai import MoonshotAIProvider
    from pydantic_ai.providers.nebius import NebiusProvider
    from pydantic_ai.providers.ollama import OllamaProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openrouter import OpenRouterProvider
    from pydantic_ai.providers.otari import OtariProvider
    from pydantic_ai.providers.ovhcloud import OVHcloudProvider
    from pydantic_ai.providers.sarvam import SarvamProvider
    from pydantic_ai.providers.snowflake import SnowflakeProvider
    from pydantic_ai.providers.stav import StavProvider
    from pydantic_ai.providers.together import TogetherProvider
    from pydantic_ai.providers.vercel import VercelProvider
    from pydantic_ai.providers.vllm import VLLMProvider
    from pydantic_ai.providers.xai import XaiProvider

    test_infer_provider_params = [
        ('anthropic', AnthropicProvider, 'ANTHROPIC_API_KEY'),
        # Runs the user's own signed-in Claude Code, so it needs no API key.
        ('claude-agent', ClaudeAgentProvider, None),
        ('cohere', CohereProvider, 'CO_API_KEY'),
        ('cloudflare', CloudflareProvider, 'CLOUDFLARE_API_TOKEN'),
        ('cloudflare-decisions', CloudflareProvider, 'CLOUDFLARE_API_TOKEN'),
        ('cloudflare-clairic', CloudflareProvider, 'CLOUDFLARE_API_TOKEN'),
        ('deepgram', DeepgramProvider, 'DEEPGRAM_API_KEY'),
        ('deepseek', DeepSeekProvider, 'DEEPSEEK_API_KEY'),
        ('elevenlabs', ElevenLabsProvider, 'ELEVENLABS_API_KEY'),
        ('fishaudio', FishAudioProvider, 'FISH_API_KEY'),
        ('openrouter', OpenRouterProvider, 'OPENROUTER_API_KEY'),
        ('vercel', VercelProvider, 'VERCEL_AI_GATEWAY_API_KEY'),
        ('openai', OpenAIProvider, 'OPENAI_API_KEY'),
        ('azure', AzureProvider, 'AZURE_OPENAI'),
        ('azure-responses', AzureProvider, 'AZURE_OPENAI'),
        ('google', GoogleProvider, 'GOOGLE_API_KEY'),
        ('google-cloud', GoogleCloudProvider, 'Your default credentials were not found'),
        ('groq', GroqProvider, 'GROQ_API_KEY'),
        ('mistral', MistralProvider, 'MISTRAL_API_KEY'),
        ('xai', XaiProvider, 'XAI_API_KEY'),
        ('moonshotai', MoonshotAIProvider, 'MOONSHOTAI_API_KEY'),
        ('meta', MetaProvider, 'META_API_KEY'),
        ('fireworks', FireworksProvider, 'FIREWORKS_API_KEY'),
        ('together', TogetherProvider, 'TOGETHER_API_KEY'),
        ('heroku', HerokuProvider, 'HEROKU_INFERENCE_KEY'),
        ('github', GitHubProvider, 'GITHUB_API_KEY'),  # pyright: ignore[reportDeprecated]
        ('github-copilot', GitHubCopilotProvider, 'GITHUB_COPILOT_API_KEY'),
        ('ollama', OllamaProvider, 'OLLAMA_BASE_URL'),
        ('litellm', LiteLLMProvider, None),
        ('vllm', VLLMProvider, 'VLLM_BASE_URL'),
        ('crusoe', CrusoeProvider, 'CRUSOE_API_KEY'),
        ('nebius', NebiusProvider, 'NEBIUS_API_KEY'),
        ('otari', OtariProvider, 'OTARI_API_KEY'),
        ('ovhcloud', OVHcloudProvider, 'OVHCLOUD_API_KEY'),
        ('sarvam', SarvamProvider, 'SARVAM_API_KEY'),
        ('snowflake', SnowflakeProvider, 'SNOWFLAKE_ACCOUNT'),
        ('stav', StavProvider, 'STAV_API_KEY'),
        ('gateway/chat', OpenAIProvider, 'PYDANTIC_AI_GATEWAY_API_KEY'),
        ('gateway/groq', GroqProvider, 'PYDANTIC_AI_GATEWAY_API_KEY'),
        ('gateway/google', GoogleCloudProvider, 'PYDANTIC_AI_GATEWAY_API_KEY'),
        ('gateway/anthropic', AnthropicProvider, 'PYDANTIC_AI_GATEWAY_API_KEY'),
        ('gateway/converse', BedrockProvider, 'PYDANTIC_AI_GATEWAY_API_KEY'),
        ('gateway/doubleword', DoublewordGatewayProvider, 'PYDANTIC_AI_GATEWAY_API_KEY'),
    ]
    default_url_providers = [
        CerebrasProvider,
        CrusoeProvider,
        DeepSeekProvider,
        FireworksProvider,
        GitHubProvider,  # pyright: ignore[reportDeprecated]
        MetaProvider,
        NebiusProvider,
        OpenRouterProvider,
        OtariProvider,
        OVHcloudProvider,
        SarvamProvider,
        StavProvider,
        TogetherProvider,
        VercelProvider,
    ]

if not imports_successful():
    test_infer_provider_params = []  # pragma: lax no cover
    default_url_providers = []  # pragma: lax no cover

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='need to install all extra packages'),
]


def test_provider_default_realtime_profile_is_unknown() -> None:
    assert Provider.realtime_model_profile('voice') is None


@pytest.fixture(autouse=True)
def empty_env():
    with patch.dict(os.environ, {}, clear=True):
        yield


@pytest.mark.filterwarnings('ignore:`GitHubProvider` is deprecated:pydantic_ai._warnings.PydanticAIDeprecationWarning')
@pytest.mark.parametrize(('provider', 'provider_cls', 'exception_has'), test_infer_provider_params)
def test_infer_provider(
    provider: str, provider_cls: type[Provider[Any]], exception_has: str | None, monkeypatch: pytest.MonkeyPatch
):
    """Validate provider construction and the mocked Google ADC guard without making provider API requests."""
    if provider == 'google-cloud':
        default_credentials = Mock(side_effect=DefaultCredentialsError('Your default credentials were not found'))
        monkeypatch.setattr('google.auth.default', default_credentials)
    else:
        default_credentials = None

    if exception_has is not None:
        with pytest.raises((UserError, OpenAIError, GoogleAuthError), match=rf'.*{exception_has}.*'):
            infer_provider(provider)
    else:
        assert isinstance(infer_provider(provider), provider_cls)

    if default_credentials is not None:
        default_credentials.assert_called_once()


@pytest.mark.parametrize(('provider', 'provider_cls', 'exception_has'), test_infer_provider_params)
def test_infer_provider_class(provider: str, provider_cls: type[Provider[Any]], exception_has: str | None):
    if provider.startswith('gateway/'):
        pytest.skip('Gateway providers are not supported for this test')

    assert infer_provider_class(provider) == provider_cls


@pytest.mark.filterwarnings('ignore:`GitHubProvider` is deprecated:pydantic_ai._warnings.PydanticAIDeprecationWarning')
@pytest.mark.parametrize('provider_cls', default_url_providers)
def test_provider_base_url_replaces_the_default(
    provider_cls: type[
        CerebrasProvider
        | CrusoeProvider
        | DeepSeekProvider
        | FireworksProvider
        | GitHubProvider  # pyright: ignore[reportDeprecated]
        | MetaProvider
        | NebiusProvider
        | OpenRouterProvider
        | OtariProvider
        | OVHcloudProvider
        | SarvamProvider
        | StavProvider
        | TogetherProvider
        | VercelProvider
    ],
):
    custom = provider_cls(api_key='api-key', base_url='https://gateway.example/v1')
    assert custom.base_url == 'https://gateway.example/v1' != provider_cls(api_key='api-key').base_url
    assert custom.client.base_url == 'https://gateway.example/v1/'
    with pytest.raises(AssertionError, match='Cannot provide both `openai_client` and `base_url`'):
        provider_cls(openai_client=custom.client, base_url='https://gateway.example/v1')  # pyright: ignore[reportCallIssue,reportArgumentType]


@pytest.mark.parametrize('removed_prefix', ['google-gla', 'google-vertex', 'vertexai'])
def test_infer_provider_rejects_removed_google_prefixes(removed_prefix: str):
    """The `google-gla:`, `google-vertex:`, and `vertexai:` provider prefixes were removed in v2.

    `google-vertex` only survives as an internal Gateway API route string (see `_gateway_route`),
    never as a user-facing prefix — `gateway/google-vertex:model` also raises (see
    `test_gateway_provider_unknown`).
    """
    with pytest.raises(ValueError, match=f'Unknown provider: {removed_prefix}'):
        infer_provider_class(removed_prefix)
    with pytest.raises(ValueError, match=f'Unknown provider: {removed_prefix}'):
        infer_provider(removed_prefix)
