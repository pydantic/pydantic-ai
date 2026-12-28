from __future__ import annotations as _annotations

import re
from typing import Literal
from unittest.mock import MagicMock, Mock, patch

import httpx
import pytest
from pydantic import SecretStr
from pytest_mock import MockerFixture

from pydantic_ai._json_schema import InlineDefsJsonSchemaTransformer
from pydantic_ai.exceptions import UserError
from pydantic_ai.profiles.deepseek import deepseek_model_profile
from pydantic_ai.profiles.google import GoogleJsonSchemaTransformer, google_model_profile
from pydantic_ai.profiles.meta import meta_model_profile
from pydantic_ai.profiles.mistral import mistral_model_profile
from pydantic_ai.profiles.qwen import qwen_model_profile

from ..conftest import TestEnv, try_import

with try_import() as imports_successful:
    from huggingface_hub import AsyncInferenceClient

    from pydantic_ai.models.huggingface import HuggingFaceModel
    from pydantic_ai.providers.huggingface import HuggingFaceProvider


pytestmark = pytest.mark.skipif(not imports_successful(), reason='huggingface_hub not installed')


def test_huggingface_provider():
    hf_client = AsyncInferenceClient(api_key='api-key')
    provider = HuggingFaceProvider(hf_client=hf_client)
    assert provider.name == 'huggingface'
    assert isinstance(provider.client, AsyncInferenceClient)
    assert provider.client.token == 'api-key'


@pytest.mark.parametrize('hf_token', [None, 'env-key'])
def test_huggingface_provider_hf_client_without_api_key(hf_token: str | None, env: TestEnv) -> None:
    """A passed-in client needs no API key, and `HF_TOKEN` neither is required nor conflicts with it.

    A unit test, as constructing the provider sends no request.
    """
    env.remove('HF_TOKEN')
    if hf_token is not None:
        env.set('HF_TOKEN', hf_token)
    hf_client = AsyncInferenceClient(api_key='client-key', provider='fireworks-ai')
    provider = HuggingFaceProvider(hf_client=hf_client)
    assert provider.client is hf_client
    assert provider.client.token == 'client-key'


@pytest.mark.parametrize('api_key', ['api-key', '', SecretStr('api-key')])
def test_huggingface_provider_hf_client_with_api_key(api_key: str | SecretStr) -> None:
    """An explicit `api_key`, even an empty one, is rejected, as the client carries its own.

    A unit test, as constructing the provider sends no request.
    """
    hf_client = AsyncInferenceClient(api_key='client-key')
    with pytest.raises(UserError, match=re.escape('Cannot provide both `hf_client` and `api_key`')):
        HuggingFaceProvider(hf_client=hf_client, api_key=api_key)  # pyright: ignore[reportArgumentType]


def test_huggingface_provider_need_api_key(env: TestEnv) -> None:
    env.remove('HF_TOKEN')
    with pytest.raises(
        UserError,
        match=re.escape(
            'Set the `HF_TOKEN` environment variable or pass it via `HuggingFaceProvider(api_key=...)`'
            ' to use the HuggingFace provider.'
        ),
    ):
        HuggingFaceProvider()


def test_huggingface_provider_pass_http_client() -> None:
    http_client = httpx.AsyncClient()
    with pytest.raises(
        ValueError,
        match=re.escape('`http_client` is ignored for HuggingFace provider, please use `hf_client` instead'),
    ):
        HuggingFaceProvider(http_client=http_client, api_key='api-key')  # pyright: ignore[reportCallIssue]


def test_huggingface_provider_pass_hf_client() -> None:
    hf_client = AsyncInferenceClient(api_key='api-key')
    provider = HuggingFaceProvider(hf_client=hf_client)
    assert provider.client == hf_client


def test_hf_provider_with_base_url() -> None:
    # Test with environment variable for base_url
    provider = HuggingFaceProvider(hf_client=AsyncInferenceClient(base_url='https://router.huggingface.co/nebius/v1'))
    assert provider.base_url == 'https://router.huggingface.co/nebius/v1'


def test_huggingface_provider_properties():
    mock_client = Mock(spec=AsyncInferenceClient)
    mock_client.model = 'test-model'
    provider = HuggingFaceProvider(hf_client=mock_client)
    assert provider.name == 'huggingface'
    assert provider.client is mock_client


def test_huggingface_provider_init_api_key_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv('HF_TOKEN', raising=False)
    with pytest.raises(UserError, match='Set the `HF_TOKEN` environment variable'):
        HuggingFaceProvider()


@patch('pydantic_ai.providers.huggingface.AsyncInferenceClient')
def test_huggingface_provider_init_api_key_from_env(
    MockAsyncInferenceClient: MagicMock, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv('HF_TOKEN', 'env-key')
    HuggingFaceProvider()
    MockAsyncInferenceClient.assert_called_with(api_key='env-key', provider=None, base_url=None)


@patch('pydantic_ai.providers.huggingface.AsyncInferenceClient')
def test_huggingface_provider_init_api_key_from_arg(
    MockAsyncInferenceClient: MagicMock, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv('HF_TOKEN', 'env-key')
    HuggingFaceProvider(api_key='arg-key')
    MockAsyncInferenceClient.assert_called_with(api_key='arg-key', provider=None, base_url=None)


def test_huggingface_provider_init_http_client_error():
    with pytest.raises(ValueError, match='`http_client` is ignored'):
        HuggingFaceProvider(api_key='key', http_client=Mock())  # type: ignore[call-overload]


def test_huggingface_provider_init_base_url_and_provider_name_error():
    with pytest.raises(ValueError, match='Cannot provide both `base_url` and `provider_name`'):
        HuggingFaceProvider(api_key='key', base_url='url', provider_name='provider')  # type: ignore[call-overload]


def test_huggingface_provider_init_with_hf_client():
    mock_client = Mock(spec=AsyncInferenceClient)
    provider = HuggingFaceProvider(hf_client=mock_client)
    assert provider.client is mock_client


@patch('pydantic_ai.providers.huggingface.AsyncInferenceClient')
def test_huggingface_provider_init_without_hf_client(MockAsyncInferenceClient: MagicMock):
    provider = HuggingFaceProvider(api_key='key')
    assert provider.client is MockAsyncInferenceClient.return_value
    MockAsyncInferenceClient.assert_called_with(api_key='key', provider=None, base_url=None)


@patch('pydantic_ai.providers.huggingface.AsyncInferenceClient')
def test_huggingface_provider_init_with_provider_name(MockAsyncInferenceClient: MagicMock):
    HuggingFaceProvider(api_key='key', provider_name='together')
    MockAsyncInferenceClient.assert_called_once_with(api_key='key', provider='together', base_url=None)


@patch('pydantic_ai.providers.huggingface.AsyncInferenceClient')
def test_huggingface_provider_init_with_base_url(MockAsyncInferenceClient: MagicMock):
    HuggingFaceProvider(api_key='key', base_url='test-url')
    MockAsyncInferenceClient.assert_called_once_with(api_key='key', provider=None, base_url='test-url')


def test_huggingface_provider_init_api_key_is_none(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv('HF_TOKEN', raising=False)
    with pytest.raises(UserError):
        HuggingFaceProvider(api_key=None)


def test_huggingface_provider_base_url():
    mock_client = Mock(spec=AsyncInferenceClient)
    mock_client.model = 'test-model'
    provider = HuggingFaceProvider(hf_client=mock_client)
    assert provider.base_url == 'test-model'


@pytest.mark.parametrize(
    ('provider_name', 'base_url'),
    [
        pytest.param(None, 'https://router.huggingface.co', id='default'),
        pytest.param('auto', 'https://router.huggingface.co', id='auto'),
        pytest.param('together', 'https://router.huggingface.co/together', id='named'),
    ],
)
def test_huggingface_provider_base_url_from_the_routed_provider(
    provider_name: Literal['auto', 'together'] | None, base_url: str
):
    """The default route and `'auto'` report the router's own endpoint; a named provider reports its router path.

    A unit test, because it pins the mapping for each routing mode without sending a request.
    """
    provider = HuggingFaceProvider(hf_client=AsyncInferenceClient(provider=provider_name, api_key='test-api-key'))
    assert provider.base_url == base_url


def test_huggingface_model_profile_without_base_url():
    mock_client = Mock(spec=AsyncInferenceClient, model=None, provider=None)
    model = HuggingFaceModel('unknown-model', provider=HuggingFaceProvider(hf_client=mock_client))
    assert model.profile.get('context_window') is None


def test_huggingface_provider_model_profile(mocker: MockerFixture):
    mock_client = Mock(spec=AsyncInferenceClient)
    provider = HuggingFaceProvider(hf_client=mock_client)

    ns = 'pydantic_ai.providers.huggingface'
    deepseek_model_profile_mock = mocker.patch(f'{ns}.deepseek_model_profile', wraps=deepseek_model_profile)
    meta_model_profile_mock = mocker.patch(f'{ns}.meta_model_profile', wraps=meta_model_profile)
    qwen_model_profile_mock = mocker.patch(f'{ns}.qwen_model_profile', wraps=qwen_model_profile)
    mistral_model_profile_mock = mocker.patch(f'{ns}.mistral_model_profile', wraps=mistral_model_profile)
    google_model_profile_mock = mocker.patch(f'{ns}.google_model_profile', wraps=google_model_profile)

    deepseek_profile = provider.model_profile('deepseek-ai/DeepSeek-R1')
    deepseek_model_profile_mock.assert_called_with('deepseek-r1')
    assert deepseek_profile is not None
    assert deepseek_profile.get('ignore_streamed_leading_whitespace', False) is True

    meta_profile = provider.model_profile('meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8')
    meta_model_profile_mock.assert_called_with('llama-4-maverick-17b-128e-instruct-fp8')
    assert meta_profile is not None
    assert meta_profile.get('json_schema_transformer', None) == InlineDefsJsonSchemaTransformer

    qwen_profile = provider.model_profile('Qwen/QwQ-32B')
    qwen_model_profile_mock.assert_called_with('qwq-32b')
    assert qwen_profile is not None
    assert qwen_profile.get('json_schema_transformer', None) == InlineDefsJsonSchemaTransformer
    assert qwen_profile.get('ignore_streamed_leading_whitespace', False) is True

    mistral_profile = provider.model_profile('mistralai/Devstral-Small-2505')
    mistral_model_profile_mock.assert_called_with('devstral-small-2505')
    assert mistral_profile is not None
    assert mistral_profile.get('supports_inline_system_prompts', False) is True

    google_profile = provider.model_profile('google/gemma-3-27b-it')
    google_model_profile_mock.assert_called_with('gemma-3-27b-it')
    assert google_profile is not None
    assert google_profile.get('json_schema_transformer', None) == GoogleJsonSchemaTransformer
    assert google_profile.get('supports_inline_system_prompts', False) is True

    unknown_profile = provider.model_profile('unknown/model')
    assert unknown_profile == {'may_tokenize_special_tokens_in_content': True}
