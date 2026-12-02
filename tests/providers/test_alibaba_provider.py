import json
from typing import Any

import httpx2
import pytest

from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import BinaryContent, DocumentUrl
from pydantic_ai.settings import ModelSettings

from ..conftest import TestEnv, try_import

with try_import() as imports_successful:
    import openai

    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
    from pydantic_ai.providers import infer_provider
    from pydantic_ai.providers.alibaba import AlibabaProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='openai not installed'),
]


def test_alibaba_provider_init():
    provider = AlibabaProvider(api_key='test-key')
    assert provider.name == 'alibaba'
    assert provider.base_url == 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1'
    assert isinstance(provider.client, openai.AsyncOpenAI)
    assert provider.client.api_key == 'test-key'


def test_alibaba_provider_env_key(env: TestEnv):
    env.set('ALIBABA_API_KEY', 'env-key')
    provider = AlibabaProvider()
    assert provider.client.api_key == 'env-key'


def test_alibaba_provider_dashscope_env_key(env: TestEnv):
    env.remove('ALIBABA_API_KEY')
    env.set('DASHSCOPE_API_KEY', 'dashscope-key')
    provider = AlibabaProvider()
    assert provider.client.api_key == 'dashscope-key'


def test_alibaba_provider_env_key_precedence(env: TestEnv):
    # ALIBABA_API_KEY takes precedence over DASHSCOPE_API_KEY
    env.set('ALIBABA_API_KEY', 'alibaba-key')
    env.set('DASHSCOPE_API_KEY', 'dashscope-key')
    provider = AlibabaProvider()
    assert provider.client.api_key == 'alibaba-key'


def test_alibaba_provider_missing_key(env: TestEnv):
    env.remove('ALIBABA_API_KEY')
    env.remove('DASHSCOPE_API_KEY')
    with pytest.raises(UserError, match='Set the `ALIBABA_API_KEY`'):
        AlibabaProvider()


def test_infer_provider(env: TestEnv):
    # infer_provider instantiates the class, so we need an env var or it raises UserError
    env.set('ALIBABA_API_KEY', 'key')
    provider = infer_provider('alibaba')
    assert isinstance(provider, AlibabaProvider)


def test_qwen_omni_profile_audio_uri():
    provider = AlibabaProvider(api_key='key')
    # Omni model -> expect 'uri' encoding
    profile = provider.model_profile('qwen-omni-turbo')
    assert isinstance(profile, dict)
    assert profile.get('openai_chat_audio_input_encoding', 'base64') == 'uri'
    # The document-input flag must survive the omni branch's merge_profile call.
    assert profile.get('openai_chat_supports_document_input') is False


def test_qwen_non_omni_profile_default():
    provider = AlibabaProvider(api_key='key')
    # Non-omni model -> expect default (base64)
    profile = provider.model_profile('qwen-max')
    assert isinstance(profile, dict)
    assert profile.get('openai_chat_audio_input_encoding', 'base64') == 'base64'


def test_alibaba_provider_with_openai_client():
    client = openai.AsyncOpenAI(api_key='foo')
    provider = AlibabaProvider(openai_client=client)
    assert provider.client is client


def test_alibaba_provider_with_http_client():
    http_client = httpx2.AsyncClient()
    provider = AlibabaProvider(api_key='foo', http_client=http_client)
    assert provider.client.api_key == 'foo'
    # The line `self._client = AsyncOpenAI(..., http_client=http_client)` is executed,
    # which is enough for coverage.


def test_alibaba_provider_custom_base_url():
    provider = AlibabaProvider(api_key='test-key', base_url='https://custom.endpoint.com/v1')
    assert provider.base_url == 'https://custom.endpoint.com/v1'
    assert str(provider.client.base_url).rstrip('/') == 'https://custom.endpoint.com/v1'


async def test_alibaba_document_input_not_supported(allow_model_requests: None):
    provider = AlibabaProvider(api_key='test-key')
    model = OpenAIChatModel(model_name='qwen-max', provider=provider)
    agent = Agent(model)

    with pytest.raises(UserError, match=r'alibaba.*does not support document input'):
        await agent.run(
            [
                'Summarize this document',
                BinaryContent(data=b'%PDF-1.4 test', media_type='application/pdf'),
            ]
        )


async def test_alibaba_document_url_input_not_supported(allow_model_requests: None):
    provider = AlibabaProvider(api_key='test-key')
    model = OpenAIChatModel(model_name='qwen-max', provider=provider)
    agent = Agent(model)

    with pytest.raises(UserError, match=r'alibaba.*does not support document input'):
        await agent.run(['Summarize this document', DocumentUrl(url='https://example.com/test.pdf')])


_COMPLETION = {
    'id': 'chatcmpl-1',
    'object': 'chat.completion',
    'created': 0,
    'model': 'qwen',
    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': '4'}, 'finish_reason': 'stop'}],
    'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
}


async def _request_body(model_name: str, model_settings: ModelSettings) -> dict[str, Any]:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=_COMPLETION)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        provider = AlibabaProvider(api_key='api-key', http_client=http_client)
        agent = Agent(OpenAIChatModel(model_name, provider=provider), model_settings=model_settings)
        await agent.run('What is 2+2?')
    [body] = bodies
    return body


@pytest.mark.parametrize(
    ('model_name', 'by_default', 'always_on'),
    [
        pytest.param('qwen3.5-plus', True, False, id='qwen3.5-plus'),
        pytest.param('qwen3.6-flash', True, False, id='qwen3.6-flash'),
        pytest.param('qwen3.7-max', True, False, id='qwen3.7-max'),
        pytest.param('qwen3.8-plus-2026-01-01', True, False, id='qwen3.8-plus-dated'),
        pytest.param('qwen-plus', False, False, id='qwen-plus'),
        pytest.param('qwen-flash', False, False, id='qwen-flash'),
        pytest.param('qwen3-235b-a22b-thinking-2507', True, True, id='thinking'),
    ],
)
def test_alibaba_thinking_profile(model_name: str, by_default: bool, always_on: bool):
    profile = AlibabaProvider.model_profile(model_name)
    assert isinstance(profile, dict)
    assert profile.get('supports_thinking') is True
    assert profile.get('thinking_enabled_by_default') is by_default
    assert profile.get('thinking_always_enabled', False) is always_on
    assert profile.get('openai_chat_thinking_on_body') == {'enable_thinking': True}
    if always_on:
        assert 'openai_chat_thinking_false_body' not in profile
    else:
        assert profile.get('openai_chat_thinking_false_body') == {'enable_thinking': False}


def test_alibaba_other_models_have_no_thinking_body():
    for model_name in ('qwen-max', 'qwen3-coder-plus', 'qwen-omni-turbo'):
        profile = AlibabaProvider.model_profile(model_name)
        assert isinstance(profile, dict)
        assert not profile.get('supports_thinking', False)
        assert 'openai_chat_thinking_on_body' not in profile
        assert 'openai_chat_thinking_false_body' not in profile


@pytest.mark.parametrize(
    ('model_name', 'model_settings', 'expected_fields'),
    [
        pytest.param('qwen3.7-flash', ModelSettings(thinking=True), {'enable_thinking': True}, id='hybrid-true'),
        pytest.param('qwen3.7-flash', ModelSettings(thinking=False), {'enable_thinking': False}, id='hybrid-false'),
        pytest.param('qwen3.7-flash', ModelSettings(thinking='high'), {'enable_thinking': True}, id='hybrid-level'),
        pytest.param('qwen-plus', ModelSettings(thinking=True), {'enable_thinking': True}, id='qwen-plus-true'),
        pytest.param('qwen-plus', ModelSettings(thinking=False), {'enable_thinking': False}, id='qwen-plus-false'),
        pytest.param('qwen-flash', ModelSettings(thinking='low'), {'enable_thinking': True}, id='qwen-flash-level'),
        pytest.param(
            'qwen3-235b-a22b-thinking-2507',
            ModelSettings(thinking=True),
            {'enable_thinking': True},
            id='always-on-true',
        ),
        pytest.param(
            'qwen3-235b-a22b-thinking-2507',
            ModelSettings(thinking='high'),
            {'enable_thinking': True},
            id='always-on-level',
        ),
        # An always-on model has no off body, so `thinking=False` sends nothing.
        pytest.param('qwen3-235b-a22b-thinking-2507', ModelSettings(thinking=False), {}, id='always-on-false'),
        # No thinking setting sends nothing.
        pytest.param('qwen3.7-flash', ModelSettings(), {}, id='unset'),
        # `thinking_budget` from the caller's `extra_body` reaches the request next to the body.
        pytest.param(
            'qwen3.7-flash',
            ModelSettings(thinking=True, extra_body={'thinking_budget': 512}),
            {'enable_thinking': True, 'thinking_budget': 512},
            id='extra-body-budget',
        ),
        # A key the caller sets in `extra_body` wins over the profile's body.
        pytest.param(
            'qwen3.7-flash',
            ModelSettings(thinking=True, extra_body={'enable_thinking': False}),
            {'enable_thinking': False},
            id='extra-body-wins',
        ),
        # An explicit `openai_reasoning_effort` wins over the body.
        pytest.param(
            'qwen3.7-flash',
            OpenAIChatModelSettings(thinking=True, openai_reasoning_effort='low'),
            {'reasoning_effort': 'low'},
            id='explicit-effort',
        ),
        # Models without the flags keep dropping `thinking`.
        pytest.param('qwen-max', ModelSettings(thinking=True), {}, id='other-model'),
    ],
)
async def test_alibaba_thinking_request_fields(
    allow_model_requests: None, model_name: str, model_settings: ModelSettings, expected_fields: dict[str, Any]
):
    """Mocked transport, not VCR: there's no DashScope API key at hand to record with. The wire shapes come from
    DashScope's docs and haven't been run live."""
    body = await _request_body(model_name, model_settings)
    keys = ('enable_thinking', 'thinking_budget', 'reasoning_effort')
    assert {key: body[key] for key in keys if key in body} == expected_fields
