import re

import pytest

from pydantic_ai.exceptions import UserError

from ..conftest import TestEnv, try_import

with try_import() as imports_successful:
    import openai

    from pydantic_ai.embeddings import infer_embedding_model
    from pydantic_ai.embeddings.openai import OpenAIEmbeddingModel
    from pydantic_ai.providers.sarvam import SarvamProvider


pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')


def test_sarvam_provider():
    provider = SarvamProvider(api_key='api-key')
    assert provider.name == 'sarvam'
    assert provider.base_url == 'https://api.sarvam.ai/v2'
    assert isinstance(provider.client, openai.AsyncOpenAI)
    assert provider.client.api_key == 'api-key'


def test_sarvam_provider_api_key_from_env(env: TestEnv):
    env.set('SARVAM_API_KEY', 'env-api-key')
    assert SarvamProvider().client.api_key == 'env-api-key'


def test_sarvam_embedding_model_by_name(env: TestEnv):
    env.set('SARVAM_API_KEY', 'env-api-key')
    model = infer_embedding_model('sarvam:embeddinggemma-2')
    assert isinstance(model, OpenAIEmbeddingModel)
    assert model.model_name == 'embeddinggemma-2'
    assert model.system == 'sarvam'
    assert model.base_url == 'https://api.sarvam.ai/v2/'


def test_sarvam_provider_need_api_key(env: TestEnv):
    env.remove('SARVAM_API_KEY')
    with pytest.raises(
        UserError,
        match=re.escape(
            'Set the `SARVAM_API_KEY` environment variable or pass it via `SarvamProvider(api_key=...)` '
            'to use the Sarvam provider.'
        ),
    ):
        SarvamProvider()


def test_sarvam_provider_openai_client():
    """The provider reports the endpoint of the client it was given, not Sarvam's default."""
    client = openai.AsyncOpenAI(api_key='api-key', base_url='https://sarvam.example/v2')
    provider = SarvamProvider(openai_client=client)
    assert provider.client is client
    assert provider.base_url == 'https://sarvam.example/v2/'
