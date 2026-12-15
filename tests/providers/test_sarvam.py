import pytest

from pydantic_ai.exceptions import UserError
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer

from ..conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai.providers.sarvam import SarvamProvider


pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='openai not installed'),
]


def test_provider_defaults(env: object) -> None:
    provider = SarvamProvider(api_key='test-key')
    assert provider.name == 'sarvam'
    assert provider.base_url == 'https://api.sarvam.ai/v1'


def test_provider_sends_the_subscription_key_header() -> None:
    provider = SarvamProvider(api_key='test-key')
    # Sarvam authenticates with `api-subscription-key`, so the OpenAI client must
    # carry it on every request instead of relying on `Authorization`.
    assert provider.client.default_headers.get('api-subscription-key') == 'test-key'


def test_provider_reads_the_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SARVAM_API_KEY', 'env-key')
    provider = SarvamProvider()
    assert provider.client.default_headers.get('api-subscription-key') == 'env-key'


def test_missing_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('SARVAM_API_KEY', raising=False)
    with pytest.raises(UserError, match='SARVAM_API_KEY'):
        SarvamProvider()


def test_custom_base_url() -> None:
    provider = SarvamProvider(api_key='test-key', base_url='https://api.sarvam.ai/v2')
    assert provider.base_url == 'https://api.sarvam.ai/v2'


def test_model_profile_uses_the_openai_schema_transformer() -> None:
    profile = SarvamProvider.model_profile('sarvam-105b')
    assert profile is not None
    assert profile.get('json_schema_transformer') is OpenAIJsonSchemaTransformer
