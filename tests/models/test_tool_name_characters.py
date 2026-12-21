"""A tool name outside `[a-zA-Z0-9_-]` fails locally, naming the tool, on the providers that reject it (#17155).

OpenAI (Chat Completions and Responses), the Claude API and Bedrock Converse accept only `a-z`, `A-Z`, `0-9`, `_`
and `-` in a tool name and answer anything else with a 400 that names neither the tool nor its server. MCP servers
may use dots (`admin.tools.list`) and `load_mcp_toolsets` prefixes may carry a dot, spaces and parentheses, so those
names reached the model unchanged. `ModelProfile.restricts_tool_name_characters` marks the providers whose APIs
reject such names; `Model.prepare_request` then raises `ModelFeatureUnsupportedError` before the request is sent,
which still lets `FallbackModel` fall back to a model that accepts the name. Providers that accept dots, such as
Google, are not marked and keep working.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from pydantic_ai import Agent, ModelProfile, Tool
from pydantic_ai.exceptions import ModelFeatureUnsupportedError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition

from ..conftest import try_import

with try_import() as imports_successful:
    from anthropic import AsyncAnthropicBedrock
    from openai.types.chat import ChatCompletionMessage

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.models.google import (
        GoogleModel,
        _function_declaration_from_tool as _google_function_declaration_from_tool,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers._gateway_doubleword import doubleword_model_profile
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.bedrock import BedrockProvider
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

    from .mock_openai import MockOpenAI, completion_message as openai_completion_message

pytestmark = pytest.mark.skipif(not imports_successful(), reason='one or more provider SDKs not installed')

DOTTED = 'admin.tools.list'


def _bedrock_provider() -> BedrockProvider:
    # Fake static credentials, as in tests/models/test_bedrock.py: without them boto3 falls back to the
    # instance metadata service at 169.254.169.254, and a test must never touch it.
    return BedrockProvider(
        region_name='us-east-1',
        aws_access_key_id='[REDACTED]',
        aws_secret_access_key='6666666666666666666666666666666666666666',
    )


def _restrictive_models() -> Iterator[tuple[str, Model]]:
    if not imports_successful():
        # The `parametrize` decorators below evaluate this at collection time, before the module skip applies.
        return
    yield 'openai-chat', OpenAIChatModel('gpt-5-mini', provider=OpenAIProvider(api_key='sk-test'))
    yield 'openai-responses', OpenAIResponsesModel('gpt-5-mini', provider=OpenAIProvider(api_key='sk-test'))
    yield 'anthropic', AnthropicModel('claude-haiku-4-5', provider=AnthropicProvider(api_key='sk-test'))
    yield 'bedrock', BedrockConverseModel('us.amazon.nova-lite-v1:0', provider=_bedrock_provider())


@pytest.mark.parametrize('family,model', list(_restrictive_models()))
def test_invalid_tool_name_raises_naming_tool_and_toolset(family: str, model: Model) -> None:
    """A unit test, not a VCR one: the guard raises before any request is sent, so no exchange exists to record."""
    params = ModelRequestParameters(
        function_tools=[ToolDefinition(name='github.com (work)_admin.tools.list', toolset_id='my-server')]
    )

    with pytest.raises(ModelFeatureUnsupportedError) as exc_info:
        model.prepare_request(None, params)

    message = str(exc_info.value)
    assert "'github.com (work)_admin.tools.list'" in message
    assert "'my-server'" in message
    assert 'a-z' in message and 'A-Z' in message and '0-9' in message
    assert 'renamed' in message
    assert exc_info.value.feature == 'function_tools'


@pytest.mark.parametrize('family,model', list(_restrictive_models()))
def test_invalid_tool_name_raises_without_toolset_id(family: str, model: Model) -> None:
    """A unit test, not a VCR one: the guard raises before any request is sent, so no exchange exists to record."""
    params = ModelRequestParameters(function_tools=[ToolDefinition(name=DOTTED)])

    with pytest.raises(ModelFeatureUnsupportedError) as exc_info:
        model.prepare_request(None, params)

    message = str(exc_info.value)
    assert DOTTED in message
    assert '`name=`' in message


@pytest.mark.parametrize('family,model', list(_restrictive_models()))
def test_valid_tool_name_passes(family: str, model: Model) -> None:
    """A unit test, not a VCR one: it only prepares the request, so no exchange exists to record."""
    params = ModelRequestParameters(function_tools=[ToolDefinition(name='admin_tools-list_1')])

    _, prepared = model.prepare_request(None, params)
    assert [t.name for t in prepared.function_tools] == ['admin_tools-list_1']


def test_openai_provider_profile_restricts() -> None:
    """A unit test, not a VCR one: it pins the resolved profile, which a recording can't distinguish from the shared defaults."""
    profile = OpenAIProvider.model_profile('gpt-5-mini')
    assert profile is not None
    assert profile.get('restricts_tool_name_characters') is True


def test_bedrock_provider_profile_restricts_for_every_family() -> None:
    """A unit test, not a VCR one: it pins the resolved profile, which a recording can't distinguish from the shared defaults."""
    # `ai21.…` is outside the provider table: the Converse `ToolName` limit covers it anyway.
    for model_name in ('us.amazon.nova-lite-v1:0', 'us.anthropic.claude-haiku-4-5-20251001-v1:0', 'ai21.jamba-v1:0'):
        profile = BedrockProvider.model_profile(model_name)
        assert profile is not None
        assert profile.get('restricts_tool_name_characters') is True


def test_anthropic_profile_restricts_only_for_plain_client() -> None:
    """A unit test, not a VCR one: it pins the resolved profile, which a recording can't distinguish from the shared defaults."""
    plain = AnthropicModel('claude-haiku-4-5', provider=AnthropicProvider(api_key='sk-test'))
    assert plain.profile.get('restricts_tool_name_characters') is True

    bedrock = AnthropicModel(
        'claude-haiku-4-5',
        provider=AnthropicProvider(anthropic_client=AsyncAnthropicBedrock(api_key='x', aws_region='us-east-1')),
    )
    assert bedrock.profile.get('restricts_tool_name_characters', False) is False


def test_anthropic_profile_opt_in_raises() -> None:
    """A unit test, not a VCR one: the guard raises before any request is sent, so no exchange exists to record."""
    model = AnthropicModel(
        'claude-haiku-4-5',
        provider=AnthropicProvider(anthropic_client=AsyncAnthropicBedrock(api_key='x', aws_region='us-east-1')),
        profile=ModelProfile(restricts_tool_name_characters=True),
    )
    with pytest.raises(ModelFeatureUnsupportedError, match=r'admin\.tools\.list'):
        model.prepare_request(None, ModelRequestParameters(function_tools=[ToolDefinition(name=DOTTED)]))


def test_anthropic_provider_profile_wins_over_client_default() -> None:
    """A provider profile that already sets the flag wins over the plain-client default.

    A unit test, not a VCR one: it pins the resolved profile, which a recording can't distinguish from the shared defaults.
    """

    class KeepsToolNamesProvider(AnthropicProvider):
        @staticmethod
        def model_profile(model_name: str) -> ModelProfile | None:
            return {'restricts_tool_name_characters': False}

    model = AnthropicModel('claude-haiku-4-5', provider=KeepsToolNamesProvider(api_key='sk-test'))
    assert model.profile.get('restricts_tool_name_characters') is False


def test_google_dotted_name_still_maps_unchanged() -> None:
    """A unit test, not a VCR one: it checks what `prepare_request` and the Google mapper pass through, without sending a request."""
    model = GoogleModel('gemini-2.5-flash', provider=GoogleProvider(api_key='test'))
    assert model.profile.get('restricts_tool_name_characters', False) is False

    _, prepared = model.prepare_request(None, ModelRequestParameters(function_tools=[ToolDefinition(name=DOTTED)]))
    assert [t.name for t in prepared.function_tools] == [DOTTED]
    assert _google_function_declaration_from_tool(ToolDefinition(name=DOTTED)).get('name') == DOTTED


def test_gateway_doubleword_route_unaffected() -> None:
    """A unit test, not a VCR one: it pins the resolved profile, which a recording can't distinguish from the shared defaults."""
    # Doubleword is a third-party upstream the live evidence does not cover, so OpenAI's flag does not carry over.
    assert doubleword_model_profile('deepseek-ai/DeepSeek-V4.1-Flash').get('restricts_tool_name_characters') is False


def test_openai_compatible_provider_unaffected() -> None:
    """A unit test, not a VCR one: it only prepares the request, so no exchange exists to record."""
    model = OpenAIChatModel(
        'some-model',
        provider=OpenAICompatibleProvider('test-gateway', base_url='https://example.com/v1', api_key='x'),
    )
    assert model.profile.get('restricts_tool_name_characters', False) is False

    _, prepared = model.prepare_request(None, ModelRequestParameters(function_tools=[ToolDefinition(name=DOTTED)]))
    assert [t.name for t in prepared.function_tools] == [DOTTED]


async def test_fallback_model_falls_back_on_invalid_tool_name(allow_model_requests: None) -> None:
    """A unit test, not a VCR one: the guard raises before any request is sent, and `FunctionModel` answers the fallback without a recording."""

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('ok')])

    agent = Agent(
        FallbackModel(
            OpenAIChatModel(
                'gpt-5-mini',
                provider=OpenAIProvider(
                    openai_client=MockOpenAI.create_mock(
                        openai_completion_message(ChatCompletionMessage(role='assistant', content='ok'))
                    )
                ),
            ),
            FunctionModel(answer),
        ),
        tools=[Tool(lambda: 'x', name=DOTTED)],
    )

    result = await agent.run('Reply with: ok')
    assert result.output == 'ok'

    # The fallback moved past OpenAI on the unsupported-feature error, before any request was sent:
    # without the check the attempt error is the provider's HTTP error instead.
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.failed_attempts is not None
    assert len(response.failed_attempts) == 1
    error = response.failed_attempts[0].error
    assert error is not None
    assert error.startswith('ModelFeatureUnsupportedError:')
    assert DOTTED in error
