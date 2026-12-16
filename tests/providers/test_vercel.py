import json
import re

import httpx2
import pytest

from pydantic_ai import Agent
from pydantic_ai._json_schema import InlineDefsJsonSchemaTransformer
from pydantic_ai.direct import model_request
from pydantic_ai.exceptions import ModelFeatureUnsupportedError, UserError
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.models import ModelRequestParameters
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
from pydantic_ai.tools import ToolDefinition

from ..conftest import TestEnv, try_import

with try_import() as imports_successful:
    import openai

    from pydantic_ai.models.openai import OpenAIChatModel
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
    """Vercel's resolved profile for the name, asserting there is one."""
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

    Not a VCR test: `model_profile` is a pure function of the model name and sends no request.
    """
    profile = _vercel_profile(model_name)
    expected = _family_fields(family_profile)
    assert {key: profile.get(key) for key in expected} == expected
    assert {key: profile.get(key) for key in pinned} == pinned
    fallback = _vercel_profile('unknown/model')
    assert {key: fallback.get(key) for key in pinned} != pinned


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


_GPT_OSS_COMPLETION = {
    'id': 'chatcmpl-1',
    'object': 'chat.completion',
    'created': 1700000000,
    'model': 'openai/gpt-oss-120b',
    'choices': [
        {
            'index': 0,
            'finish_reason': 'tool_calls',
            'message': {
                'role': 'assistant',
                'tool_calls': [
                    {
                        'id': 'call_1',
                        'type': 'function',
                        'function': {'name': 'final_result', 'arguments': '{"response": 1}'},
                    }
                ],
            },
        }
    ],
}


@pytest.mark.vcr(ignore_hosts=['ai-gateway.vercel.sh'])
async def test_vercel_gpt_oss_output_tool_forcing_falls_back_to_auto(allow_model_requests: None):
    """The Harmony family profile stops Vercel forcing `openai/gpt-oss-*`, so output-tool forcing goes out as `'auto'`.

    No Vercel key is available to record a cassette, so a mock transport answers and the request body is captured.
    """
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=_GPT_OSS_COMPLETION)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        provider = VercelProvider(api_key='test', http_client=http_client)
        agent = Agent(OpenAIChatModel('openai/gpt-oss-120b', provider=provider), output_type=int)
        result = await agent.run('hi')

    assert result.output == 1
    assert json.loads(requests[0].content)['tool_choice'] == 'auto'


@pytest.mark.vcr(ignore_hosts=['ai-gateway.vercel.sh'])
async def test_vercel_gpt_oss_explicit_tool_choice_required_is_unsupported(allow_model_requests: None):
    """An explicit forcing `tool_choice` raises instead of being silently downgraded, and sends no request.

    Not a VCR test: the guard raises before any request is sent, so there is no exchange to record.
    """
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:  # pragma: no cover
        requests.append(request)
        return httpx2.Response(200, json=_GPT_OSS_COMPLETION)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        provider = VercelProvider(api_key='test', http_client=http_client)
        model = OpenAIChatModel('openai/gpt-oss-120b', provider=provider)
        tool_def = ToolDefinition(name='get_weather', parameters_json_schema={'type': 'object', 'properties': {}})
        with pytest.raises(ModelFeatureUnsupportedError, match=re.escape("tool_choice='required' is not supported")):
            await model_request(
                model,
                [ModelRequest(parts=[UserPromptPart(content='hi')])],
                model_settings={'tool_choice': 'required'},
                model_request_parameters=ModelRequestParameters(function_tools=[tool_def], allow_text_output=True),
            )

    assert requests == []
