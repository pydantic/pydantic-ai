import re

import httpx2
import pytest

from pydantic_ai._json_schema import InlineDefsJsonSchemaTransformer
from pydantic_ai.exceptions import UserError
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.profiles.amazon import amazon_model_profile
from pydantic_ai.profiles.anthropic import anthropic_model_profile
from pydantic_ai.profiles.cohere import cohere_model_profile
from pydantic_ai.profiles.deepseek import deepseek_model_profile
from pydantic_ai.profiles.google import GoogleJsonSchemaTransformer, google_cloud_model_profile, google_model_profile
from pydantic_ai.profiles.grok import grok_model_profile
from pydantic_ai.profiles.groq import groq_model_profile
from pydantic_ai.profiles.harmony import harmony_model_profile
from pydantic_ai.profiles.meta import meta_model_profile
from pydantic_ai.profiles.minimax import minimax_model_profile
from pydantic_ai.profiles.mistral import mistral_model_profile
from pydantic_ai.profiles.moonshotai import moonshotai_model_profile
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, openai_model_profile
from pydantic_ai.profiles.qwen import qwen_model_profile
from pydantic_ai.profiles.zai import _glm_5_3_schema_profile  # pyright: ignore[reportPrivateUsage]

from ..conftest import TestEnv, try_import

with try_import() as imports_successful:
    import openai

    from pydantic_ai.providers.vercel import VercelProvider


pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='openai not installed'),
    pytest.mark.vcr,
]


def test_vercel_provider():
    provider = VercelProvider(api_key='api-key')
    assert provider.name == 'vercel'
    assert provider.base_url == 'https://ai-gateway.vercel.sh/v1'
    assert isinstance(provider.client, openai.AsyncOpenAI)
    assert provider.client.api_key == 'api-key'


def test_vercel_provider_need_api_key(env: TestEnv) -> None:
    env.remove('VERCEL_AI_GATEWAY_API_KEY')
    env.remove('VERCEL_OIDC_TOKEN')
    with pytest.raises(
        UserError,
        match=re.escape(
            'Set the `VERCEL_AI_GATEWAY_API_KEY` or `VERCEL_OIDC_TOKEN` environment variable '
            'or pass the API key via `VercelProvider(api_key=...)` to use the Vercel provider.'
        ),
    ):
        VercelProvider()


def test_vercel_pass_openai_client() -> None:
    openai_client = openai.AsyncOpenAI(api_key='api-key')
    provider = VercelProvider(openai_client=openai_client)
    assert provider.client == openai_client


_ON_OPENAI_SCHEMA = ModelProfile(json_schema_transformer=OpenAIJsonSchemaTransformer)


def _vercel_profile(model_name: str) -> ModelProfile:
    """Vercel's profile for the name, with the fields it sets on top of the OpenAI transformer baseline."""
    profile = VercelProvider.model_profile(model_name)
    assert profile is not None
    return profile


def _family_fields(family_profile: ModelProfile | None) -> ModelProfile:
    """The fields the family profile sets, on top of the OpenAI transformer baseline Vercel starts from."""
    return {**_ON_OPENAI_SCHEMA, **(family_profile or ModelProfile())}


@pytest.mark.parametrize(
    ('model_name', 'family_profile', 'pinned'),
    [
        (
            'openai/gpt-4o',
            openai_model_profile('gpt-4o'),
            {'supports_image_output': True, 'supports_json_schema_output': True},
        ),
        (
            'openai/gpt-oss-120b',
            harmony_model_profile('gpt-oss-120b'),
            {'supports_forced_tool_choice': False, 'ignore_streamed_leading_whitespace': True},
        ),
        (
            'anthropic/claude-sonnet-4-5',
            anthropic_model_profile('claude-sonnet-4-5'),
            {'supports_thinking': True, 'anthropic_max_output_tokens': 64000},
        ),
        (
            'Anthropic/claude-sonnet-4-5',
            anthropic_model_profile('claude-sonnet-4-5'),
            {'supports_thinking': True, 'anthropic_max_output_tokens': 64000},
        ),
        (
            'bedrock/anthropic.claude-sonnet-4-5',
            amazon_model_profile('anthropic.claude-sonnet-4-5'),
            {'json_schema_transformer': InlineDefsJsonSchemaTransformer},
        ),
        (
            # A reasoning model: the Cohere family profile sets nothing for the others.
            'cohere/command-a-reasoning-08-2025',
            cohere_model_profile('command-a-reasoning-08-2025'),
            {'supports_thinking': True, 'thinking_always_enabled': True},
        ),
        (
            'deepseek/deepseek-chat',
            deepseek_model_profile('deepseek-chat'),
            {'ignore_streamed_leading_whitespace': False},
        ),
        # The suffix after the first `/` keeps its own `openai/gpt-oss` prefix, which is what `groq_model_profile` gates on
        (
            'groq/openai/gpt-oss-120b',
            groq_model_profile('openai/gpt-oss-120b'),
            {'supports_thinking': True, 'thinking_always_enabled': True},
        ),
        ('mistral/mistral-large', mistral_model_profile('mistral-large'), {'tool_call_id_length': 9}),
        (
            'moonshotai/kimi-k3',
            moonshotai_model_profile('kimi-k3'),
            {'supports_thinking': True, 'ignore_streamed_leading_whitespace': True},
        ),
        (
            'vertex/gemini-1.5-pro',
            google_cloud_model_profile('gemini-1.5-pro'),
            {'json_schema_transformer': GoogleJsonSchemaTransformer, 'supports_video_input': True},
        ),
        (
            'xai/grok-beta',
            grok_model_profile('grok-beta'),
            {'supports_json_schema_output': True, 'grok_supports_stop_sequences': False},
        ),
        (
            'zai/glm-5.3',
            _glm_5_3_schema_profile('glm-5.3'),
            {'json_schema_transformer': InlineDefsJsonSchemaTransformer},
        ),
        (
            'google/gemma-4-31b-it',
            google_model_profile('gemma-4-31b-it'),
            {'supports_thinking': True, 'google_supports_thinking_level': True},
        ),
        (
            'google/gemini-3-pro',
            google_model_profile('gemini-3-pro'),
            {'supports_thinking': True, 'supports_json_schema_output': True},
        ),
        (
            'amazon/nova-pro',
            amazon_model_profile('nova-pro'),
            {'json_schema_transformer': InlineDefsJsonSchemaTransformer, 'supports_video_input': True},
        ),
        (
            'alibaba/qwen3-max',
            qwen_model_profile('qwen3-max'),
            {'json_schema_transformer': InlineDefsJsonSchemaTransformer, 'ignore_streamed_leading_whitespace': True},
        ),
        (
            'minimax/minimax-m2',
            minimax_model_profile('minimax-m2'),
            {'supports_thinking': True, 'thinking_always_enabled': True},
        ),
        (
            'meta/llama-4-scout',
            meta_model_profile('llama-4-scout'),
            {'json_schema_transformer': InlineDefsJsonSchemaTransformer},
        ),
    ],
)
def test_vercel_provider_model_profile(model_name: str, family_profile: ModelProfile | None, pinned: ModelProfile):
    """A `vendor/model` name gets the family profile for that vendor, on top of Vercel's OpenAI transformer baseline.

    `pinned` holds fields the family profile sets differently from the unknown-vendor fallback, so a route that
    falls back fails even when the family helper itself changes.
    """
    profile = _vercel_profile(model_name)
    expected = _family_fields(family_profile)
    assert {key: profile.get(key) for key in expected} == expected
    assert {key: profile.get(key) for key in pinned} == pinned
    fallback = _vercel_profile('unknown/model')
    assert {key: fallback.get(key) for key in pinned} != pinned


def test_vercel_provider_family_transformers():
    assert _vercel_profile('vertex/gemini-1.5-pro').get('json_schema_transformer') == GoogleJsonSchemaTransformer
    assert _vercel_profile('google/gemini-3-pro').get('json_schema_transformer') == GoogleJsonSchemaTransformer
    assert _vercel_profile('bedrock/anthropic.claude-sonnet-4-5').get('json_schema_transformer') == (
        InlineDefsJsonSchemaTransformer
    )
    assert _vercel_profile('amazon/nova-pro').get('json_schema_transformer') == InlineDefsJsonSchemaTransformer
    assert _vercel_profile('alibaba/qwen3-max').get('json_schema_transformer') == InlineDefsJsonSchemaTransformer
    assert _vercel_profile('minimax/minimax-m2').get('json_schema_transformer') == InlineDefsJsonSchemaTransformer
    assert _vercel_profile('meta/llama-4-scout').get('json_schema_transformer') == InlineDefsJsonSchemaTransformer


def test_vercel_with_http_client():
    http_client = httpx2.AsyncClient()
    provider = VercelProvider(api_key='test-key', http_client=http_client)
    assert provider.client.api_key == 'test-key'
    assert str(provider.client.base_url) == 'https://ai-gateway.vercel.sh/v1/'


def test_vercel_provider_model_name_without_slash():
    profile = VercelProvider.model_profile('invalid-model-name')
    assert profile is not None
    assert profile.get('json_schema_transformer', None) == OpenAIJsonSchemaTransformer


def test_vercel_provider_unknown_provider():
    provider = VercelProvider(api_key='api-key')

    profile = provider.model_profile('unknown/gpt-4')
    assert profile is not None
    assert profile.get('json_schema_transformer', None) == OpenAIJsonSchemaTransformer
