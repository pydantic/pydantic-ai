import re

import httpx2
import pytest
from pydantic import SecretStr

from pydantic_ai import Agent
from pydantic_ai._json_schema import InlineDefsJsonSchemaTransformer
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import infer_model
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.profiles.anthropic import anthropic_model_profile
from pydantic_ai.profiles.deepseek import deepseek_model_profile
from pydantic_ai.profiles.google import google_model_profile
from pydantic_ai.profiles.grok import grok_model_profile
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

    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.nanogpt import NanoGPTProvider


pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')


def test_nanogpt_provider() -> None:
    provider = NanoGPTProvider(api_key='api-key')
    assert provider.name == 'nanogpt'
    assert provider.base_url == 'https://api.nano-gpt.com/api/v1'
    assert isinstance(provider.client, openai.AsyncOpenAI)
    assert provider.client.api_key == 'api-key'
    assert str(provider.client.base_url) == 'https://api.nano-gpt.com/api/v1/'


def test_nanogpt_provider_api_key_from_env(env: TestEnv) -> None:
    env.set('NANOGPT_API_KEY', 'env-api-key')
    provider = NanoGPTProvider()
    assert provider.client.api_key == 'env-api-key'


def test_nanogpt_provider_secret_str() -> None:
    provider = NanoGPTProvider(api_key=SecretStr('secret-api-key'))
    assert provider.client.api_key == 'secret-api-key'


def test_nanogpt_provider_need_api_key(env: TestEnv) -> None:
    env.remove('NANOGPT_API_KEY')
    with pytest.raises(
        UserError,
        match=re.escape(
            'Set the `NANOGPT_API_KEY` environment variable or pass it via `NanoGPTProvider(api_key=...)`'
            ' to use the NanoGPT provider.'
        ),
    ) as exc_info:
        NanoGPTProvider()
    assert "Agent('test')" in str(exc_info.value)


@pytest.mark.parametrize(
    'base_url',
    [
        'https://nano-gpt.com/api/v1',
        'https://nano-gpt.com/api/v1legacy',
    ],
)
def test_nanogpt_provider_custom_base_url(base_url: str) -> None:
    provider = NanoGPTProvider(api_key='api-key', base_url=base_url)
    assert provider.base_url == base_url
    assert str(provider.client.base_url) == f'{base_url}/'


def test_nanogpt_pass_openai_client(env: TestEnv) -> None:
    env.remove('NANOGPT_API_KEY')
    openai_client = openai.AsyncOpenAI(api_key='api-key', base_url='https://nano-gpt.com/api/v1')
    provider = NanoGPTProvider(openai_client=openai_client)
    assert provider.client is openai_client
    assert provider.base_url == 'https://nano-gpt.com/api/v1/'


def test_nanogpt_openai_client_with_base_url_raises() -> None:
    openai_client = openai.AsyncOpenAI(api_key='api-key', base_url='https://api.nano-gpt.com/api/v1')
    with pytest.raises(AssertionError, match='Cannot provide both `openai_client` and `base_url`'):
        NanoGPTProvider(openai_client=openai_client, base_url='https://nano-gpt.com/api/v1')  # pyright: ignore[reportCallIssue]


def test_nanogpt_with_http_client() -> None:
    http_client = httpx2.AsyncClient()
    provider = NanoGPTProvider(api_key='test-key', http_client=http_client)
    assert provider.client.api_key == 'test-key'
    assert str(provider.client.base_url) == 'https://api.nano-gpt.com/api/v1/'


def test_nanogpt_infer_model(env: TestEnv) -> None:
    env.set('NANOGPT_API_KEY', 'env-api-key')
    model = infer_model('nanogpt:deepseek/deepseek-v3')
    assert isinstance(model, OpenAIChatModel)
    assert model.model_name == 'deepseek/deepseek-v3'
    assert model.system == 'nanogpt'
    assert model.base_url == 'https://api.nano-gpt.com/api/v1/'


_ON_OPENAI_SCHEMA = ModelProfile(json_schema_transformer=OpenAIJsonSchemaTransformer)


def _nanogpt_profile(model_name: str) -> ModelProfile:
    profile = NanoGPTProvider.model_profile(model_name)
    assert profile is not None
    return profile


def _family_fields(family_profile: ModelProfile | None) -> ModelProfile:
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
            'deepseek/deepseek-chat',
            deepseek_model_profile('deepseek-chat'),
            {'ignore_streamed_leading_whitespace': False},
        ),
        (
            'deepseek-ai/deepseek-r1',
            deepseek_model_profile('deepseek-r1'),
            {'supports_thinking': True},
        ),
        (
            'google/gemini-3-pro',
            google_model_profile('gemini-3-pro'),
            {'supports_thinking': True, 'supports_json_schema_output': True},
        ),
        (
            'google/gemma-4-31b-it',
            google_model_profile('gemma-4-31b-it'),
            {'supports_thinking': True, 'google_supports_thinking_level': True},
        ),
        (
            'meta-llama/llama-4-scout',
            meta_model_profile('llama-4-scout'),
            {'json_schema_transformer': InlineDefsJsonSchemaTransformer},
        ),
        (
            'mistralai/mistral-large',
            mistral_model_profile('mistral-large'),
            {'tool_call_id_length': 9},
        ),
        (
            'moonshotai/kimi-k3',
            moonshotai_model_profile('kimi-k3'),
            {'supports_thinking': True, 'ignore_streamed_leading_whitespace': True},
        ),
        (
            'qwen/qwen3-max',
            qwen_model_profile('qwen3-max'),
            {'json_schema_transformer': InlineDefsJsonSchemaTransformer, 'ignore_streamed_leading_whitespace': True},
        ),
        (
            'x-ai/grok-beta',
            grok_model_profile('grok-beta'),
            {'supports_json_schema_output': True, 'grok_supports_stop_sequences': False},
        ),
        (
            'z-ai/glm-5.3',
            _glm_5_3_schema_profile('glm-5.3'),
            {'json_schema_transformer': InlineDefsJsonSchemaTransformer},
        ),
        (
            'minimax/minimax-m2',
            minimax_model_profile('minimax-m2'),
            {'supports_thinking': True, 'thinking_always_enabled': True},
        ),
    ],
)
def test_nanogpt_provider_model_profile(
    model_name: str, family_profile: ModelProfile | None, pinned: ModelProfile
) -> None:
    profile = _nanogpt_profile(model_name)
    expected = _family_fields(family_profile)
    assert {key: profile.get(key) for key in expected} == expected
    assert {key: profile.get(key) for key in pinned} == pinned
    fallback = _nanogpt_profile('unknown/model')
    assert {key: fallback.get(key) for key in pinned} != pinned


def test_nanogpt_provider_model_name_without_slash() -> None:
    profile = NanoGPTProvider.model_profile('chatgpt-4o-latest')
    assert profile is not None
    assert profile.get('json_schema_transformer') == OpenAIJsonSchemaTransformer


def test_nanogpt_provider_unknown_vendor() -> None:
    profile = NanoGPTProvider.model_profile('unknown/custom-model')
    assert profile is not None
    assert profile.get('json_schema_transformer') == OpenAIJsonSchemaTransformer


@pytest.mark.parametrize(
    ('model_name', 'expected'),
    [
        ('deepseek/deepseek-v3', True),
        ('qwen/qwen3-32b', True),
        ('openai/gpt-oss-120b', True),
        ('anthropic/claude-sonnet-4-5', False),
        ('openai/gpt-4o', False),
        ('google/gemini-3-pro', False),
        ('x-ai/grok-beta', False),
    ],
)
def test_nanogpt_special_token_route_profile(model_name: str, expected: bool) -> None:
    profile = _nanogpt_profile(model_name)
    assert profile.get('may_tokenize_special_tokens_in_content') is expected


async def test_nanogpt_chat_request_on_the_wire(allow_model_requests: None) -> None:
    seen: list[tuple[str, str | None]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append((request.url.path, request.headers.get('authorization')))
        return httpx2.Response(
            200,
            json={
                'id': 'chatcmpl-1',
                'object': 'chat.completion',
                'created': 0,
                'model': 'deepseek/deepseek-v3',
                'choices': [
                    {
                        'index': 0,
                        'message': {'role': 'assistant', 'content': 'Paris'},
                        'finish_reason': 'stop',
                    }
                ],
            },
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        provider = NanoGPTProvider(api_key='test-nanogpt-key', http_client=http_client)
        agent = Agent(OpenAIChatModel('deepseek/deepseek-v3', provider=provider))
        result = await agent.run('What is the capital of France?')

    assert result.output == 'Paris'
    assert seen == [('/api/v1/chat/completions', 'Bearer test-nanogpt-key')]
