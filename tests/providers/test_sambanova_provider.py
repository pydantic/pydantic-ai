import httpx2
import pytest
from pydantic import BaseModel

from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.output import NativeOutput, PromptedOutput

from ..conftest import TestEnv, try_import

with try_import() as imports_successful:
    import openai
    import openai.types.chat as openai_chat

    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers import infer_provider
    from pydantic_ai.providers.sambanova import SambaNovaProvider

    from ..models.mock_openai import MockOpenAI, completion_message, get_mock_chat_completion_kwargs

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')


class CityLocation(BaseModel):
    city: str
    country: str


def test_sambanova_provider_init():
    provider = SambaNovaProvider(api_key='test-key')
    assert provider.name == 'sambanova'
    assert provider.base_url == 'https://api.sambanova.ai/v1'
    assert isinstance(provider.client, openai.AsyncOpenAI)
    assert provider.client.api_key == 'test-key'


def test_sambanova_provider_env_key(env: TestEnv):
    env.set('SAMBANOVA_API_KEY', 'env-key')
    provider = SambaNovaProvider()
    assert provider.client.api_key == 'env-key'


def test_sambanova_provider_missing_key(env: TestEnv):
    env.remove('SAMBANOVA_API_KEY')
    with pytest.raises(UserError, match='Set the `SAMBANOVA_API_KEY`'):
        SambaNovaProvider()


def test_infer_provider(env: TestEnv):
    # infer_provider instantiates the class, so we need an env var or it raises UserError
    env.set('SAMBANOVA_API_KEY', 'key')
    provider = infer_provider('sambanova')
    assert isinstance(provider, SambaNovaProvider)


def test_meta_llama_profile():
    provider = SambaNovaProvider(api_key='key')
    # Meta Llama model -> expect meta profile wrapped in OpenAI compatibility
    profile = provider.model_profile('Meta-Llama-3.1-8B-Instruct')
    assert isinstance(profile, dict)
    assert profile is not None


def test_deepseek_profile():
    provider = SambaNovaProvider(api_key='key')
    # DeepSeek model -> expect deepseek profile wrapped in OpenAI compatibility
    profile = provider.model_profile('DeepSeek-R1-0528')
    assert isinstance(profile, dict)
    assert profile is not None


def test_qwen_profile():
    provider = SambaNovaProvider(api_key='key')
    # Qwen model -> expect qwen profile wrapped in OpenAI compatibility
    profile = provider.model_profile('Qwen3-32B')
    assert isinstance(profile, dict)
    assert profile is not None


def test_llama4_profile():
    provider = SambaNovaProvider(api_key='key')
    # Llama 4 model -> expect meta profile wrapped in OpenAI compatibility
    profile = provider.model_profile('Llama-4-Maverick-17B-128E-Instruct')
    assert isinstance(profile, dict)
    assert profile is not None


def test_mistral_profile():
    provider = SambaNovaProvider(api_key='key')
    # Mistral-based model -> expect mistral profile wrapped in OpenAI compatibility
    profile = provider.model_profile('E5-Mistral-7B-Instruct')
    assert isinstance(profile, dict)
    assert profile is not None


def test_unknown_model_profile():
    provider = SambaNovaProvider(api_key='key')
    # Unknown model -> should return OpenAI compatibility wrapper with None base profile
    profile = provider.model_profile('unknown-model')
    assert isinstance(profile, dict)


def test_sambanova_provider_with_openai_client():
    client = openai.AsyncOpenAI(api_key='foo', base_url='https://api.sambanova.ai/v1')
    provider = SambaNovaProvider(openai_client=client)
    assert provider.client is client


def test_sambanova_provider_with_http_client():
    http_client = httpx2.AsyncClient()
    provider = SambaNovaProvider(api_key='foo', http_client=http_client)
    assert provider.client.api_key == 'foo'
    # The line `self._client = AsyncOpenAI(..., http_client=http_client)` is executed,
    # which is enough for coverage.


def test_sambanova_provider_custom_base_url():
    provider = SambaNovaProvider(api_key='test-key', base_url='https://custom.endpoint.com/v1')
    assert provider.base_url == 'https://custom.endpoint.com/v1'
    assert str(provider.client.base_url).rstrip('/') == 'https://custom.endpoint.com/v1'


def test_sambanova_provider_env_base_url(env: TestEnv):
    env.set('SAMBANOVA_API_KEY', 'key')
    env.set('SAMBANOVA_BASE_URL', 'https://env.endpoint.com/v1')
    provider = SambaNovaProvider()
    assert provider.base_url == 'https://env.endpoint.com/v1'


def test_mixed_case_model_name_profile_flags():
    """Mixed-case model IDs — the canonical SambaNova spelling — must yield the
    same profile flags as their lowercase equivalents so thinking and streaming
    settings are not silently dropped."""
    provider = SambaNovaProvider(api_key='key')

    deepseek = provider.model_profile('DeepSeek-R1-0528')
    assert deepseek is not None
    assert deepseek.get('supports_thinking') is True
    assert deepseek.get('thinking_always_enabled') is True
    assert deepseek.get('ignore_streamed_leading_whitespace') is True

    qwen = provider.model_profile('Qwen3-32B')
    assert qwen is not None
    assert qwen.get('ignore_streamed_leading_whitespace') is True


def test_json_output_profile_flags():
    profile = SambaNovaProvider.model_profile('Meta-Llama-3.1-8B-Instruct')
    assert profile is not None
    assert profile.get('supports_json_schema_output') is True
    assert profile.get('supports_json_object_output') is True
    assert profile.get('openai_supports_strict_tool_definition') is False


async def test_native_output_omits_strict(allow_model_requests: None):
    """`NativeOutput` sends a `json_schema` `response_format` without `strict`, which SambaNova doesn't enforce.

    A unit test, not VCR: the claim is about the request body Pydantic AI builds, which the mocked client captures,
    and SambaNova's best-effort JSON output gives a recorded response nothing further to pin.
    """
    mock_client = MockOpenAI.create_mock(
        completion_message(
            openai_chat.ChatCompletionMessage(content='{"city": "Paris", "country": "France"}', role='assistant')
        )
    )
    model = OpenAIChatModel('Meta-Llama-3.3-70B-Instruct', provider=SambaNovaProvider(openai_client=mock_client))
    result = await Agent(model, output_type=NativeOutput(CityLocation)).run('Capital of France?')

    assert result.output == CityLocation(city='Paris', country='France')
    response_format = get_mock_chat_completion_kwargs(mock_client)[0]['response_format']
    assert response_format['type'] == 'json_schema'
    assert 'strict' not in response_format['json_schema']


async def test_strict_tool_definition_omits_strict(allow_model_requests: None):
    """A tool registered with `strict=True` is sent without `strict`, which SambaNova doesn't enforce.

    A unit test, not VCR: like the `NativeOutput` test, it asserts on the request body Pydantic AI builds.
    """
    mock_client = MockOpenAI.create_mock(
        completion_message(openai_chat.ChatCompletionMessage(content='Paris', role='assistant'))
    )
    model = OpenAIChatModel('Meta-Llama-3.3-70B-Instruct', provider=SambaNovaProvider(openai_client=mock_client))
    agent = Agent(model)

    @agent.tool_plain(strict=True)
    def capital(country: str) -> str:
        return 'Paris'  # pragma: no cover

    result = await agent.run('Capital of France?')

    assert result.output == 'Paris'
    function = get_mock_chat_completion_kwargs(mock_client)[0]['tools'][0]['function']
    assert function['name'] == 'capital'
    assert 'strict' not in function


async def test_prompted_output_uses_json_object(allow_model_requests: None):
    """`PromptedOutput` asks SambaNova for JSON with a `json_object` `response_format`.

    A unit test, not VCR: like the `NativeOutput` test, it asserts on the request body Pydantic AI builds.
    """
    mock_client = MockOpenAI.create_mock(
        completion_message(
            openai_chat.ChatCompletionMessage(content='{"city": "Paris", "country": "France"}', role='assistant')
        )
    )
    model = OpenAIChatModel('Meta-Llama-3.3-70B-Instruct', provider=SambaNovaProvider(openai_client=mock_client))
    result = await Agent(model, output_type=PromptedOutput(CityLocation)).run('Capital of France?')

    assert result.output == CityLocation(city='Paris', country='France')
    assert get_mock_chat_completion_kwargs(mock_client)[0]['response_format'] == {'type': 'json_object'}
