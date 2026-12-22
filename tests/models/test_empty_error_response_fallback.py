"""An empty response a provider ended with an error falls back in `ModelFallback`, whatever the provider calls it.

Each provider has its own way to end a response with an error, which its adapter maps to `finish_reason='error'`:
Anthropic's `schema_enforcement_failed`, Mistral's and OpenRouter's `"error"`, Bedrock's `malformed_model_output` and
`malformed_tool_use`, and Gemini's `MALFORMED_FUNCTION_CALL`. Not VCR tests: providers don't send these responses on
demand, so each case replays the response's shape through the provider SDK with a mocked client.
"""

from __future__ import annotations as _annotations

from collections.abc import Callable
from dataclasses import dataclass
from unittest.mock import AsyncMock

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.models import Model
from pydantic_ai.models.test import TestModel

from .._inline_snapshot import snapshot
from ..conftest import try_import

with try_import() as imports_successful:
    import boto3
    from anthropic.types.beta import BetaMessage, BetaTextBlock, BetaUsage
    from botocore.stub import Stubber
    from google.genai.types import FinishReason as GoogleFinishReason, GenerateContentResponse
    from mistralai.client.models import AssistantMessage as MistralAssistantMessage
    from mypy_boto3_bedrock_runtime import BedrockRuntimeClient
    from openai.types.chat import ChatCompletion
    from openai.types.chat.chat_completion import Choice
    from openai.types.chat.chat_completion_message import ChatCompletionMessage

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.models.openrouter import OpenRouterModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.bedrock import BedrockProvider
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.mistral import MistralProvider
    from pydantic_ai.providers.openrouter import OpenRouterProvider

    from .mock_openai import MockOpenAI
    from .test_anthropic import MockAnthropic
    from .test_mistral import MockMistralAI, completion_message

pytestmark = pytest.mark.skipif(not imports_successful(), reason='provider SDKs not installed')


def _anthropic(monkeypatch: pytest.MonkeyPatch) -> Model:
    response = BetaMessage.model_construct(
        id='msg_schema_failed',
        content=[BetaTextBlock(text='{"x": }', type='text')],
        model='claude-opus-5-6',
        role='assistant',
        stop_reason='schema_enforcement_failed',
        stop_sequence=None,
        type='message',
        usage=BetaUsage(input_tokens=10, output_tokens=2),
    )
    return AnthropicModel(
        'claude-opus-5-6', provider=AnthropicProvider(anthropic_client=MockAnthropic.create_mock(response))
    )


def _mistral(monkeypatch: pytest.MonkeyPatch) -> Model:
    response = completion_message(MistralAssistantMessage(content=''))
    response.choices[0].finish_reason = 'error'
    return MistralModel(
        'mistral-large-latest', provider=MistralProvider(mistral_client=MockMistralAI.create_mock(response))
    )


def _bedrock(stop_reason: str) -> Callable[[pytest.MonkeyPatch], Model]:
    def build(monkeypatch: pytest.MonkeyPatch) -> Model:
        client: BedrockRuntimeClient = boto3.client(  # pyright: ignore[reportUnknownMemberType]
            'bedrock-runtime', region_name='us-east-1', aws_access_key_id='test', aws_secret_access_key='test'
        )
        # A stub answers in place of the API, as no model returns an empty response with this stop reason on demand.
        stubber = Stubber(client)
        stubber.add_response(
            'converse',
            {
                'output': {'message': {'role': 'assistant', 'content': []}},
                'stopReason': stop_reason,
                'usage': {'inputTokens': 10, 'outputTokens': 0, 'totalTokens': 10},
                'metrics': {'latencyMs': 1},
            },
        )
        stubber.activate()
        return BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=BedrockProvider(bedrock_client=client))

    return build


def _openrouter(monkeypatch: pytest.MonkeyPatch) -> Model:
    # Built without validation, as the OpenAI SDK's types don't allow `finish_reason: "error"`. There's no top-level
    # `error`, which OpenRouter raises as an HTTP error instead.
    choice = Choice.model_construct(
        index=0,
        message=ChatCompletionMessage.model_construct(role='assistant', content=None),
        finish_reason='error',
        native_finish_reason='error',
    )
    completion = ChatCompletion.model_construct(
        id='gen-123',
        choices=[choice],
        created=1704067200,
        model='google/gemini-3.5-flash',
        object='chat.completion',
        provider='Google',
    )
    return OpenRouterModel(
        'google/gemini-3.5-flash', provider=OpenRouterProvider(openai_client=MockOpenAI.create_mock(completion))
    )


def _google(monkeypatch: pytest.MonkeyPatch) -> Model:
    model = GoogleModel('gemini-3.5-flash', provider=GoogleProvider(api_key='test'))
    response = GenerateContentResponse.model_validate(
        {
            'response_id': 'resp-123',
            'model_version': 'gemini-3.5-flash',
            'candidates': [{'finish_reason': GoogleFinishReason.MALFORMED_FUNCTION_CALL, 'content': None}],
        }
    )
    monkeypatch.setattr(model.client.aio.models, 'generate_content', AsyncMock(return_value=response))
    return model


@dataclass
class Case:
    id: str
    build: Callable[[pytest.MonkeyPatch], Model]
    """The provider's model, with a mocked client that answers with an empty response it ended with an error."""
    expected_attempts: list[tuple[str, str]]
    """The `(model_name, outcome)` of each attempt the answering response lists."""


CASES = [
    Case(
        'anthropic-schema-enforcement-failed',
        _anthropic,
        expected_attempts=snapshot([('claude-opus-5-6', 'rejected')]),
    ),
    Case('mistral', _mistral, expected_attempts=snapshot([('mistral-large-123', 'rejected')])),
    Case(
        'bedrock-malformed-model-output',
        _bedrock('malformed_model_output'),
        expected_attempts=snapshot([('us.amazon.nova-micro-v1:0', 'rejected')]),
    ),
    Case(
        'bedrock-malformed-tool-use',
        _bedrock('malformed_tool_use'),
        expected_attempts=snapshot([('us.amazon.nova-micro-v1:0', 'rejected')]),
    ),
    Case('openrouter', _openrouter, expected_attempts=snapshot([('google/gemini-3.5-flash', 'rejected')])),
    Case('google-malformed-function-call', _google, expected_attempts=snapshot([('gemini-3.5-flash', 'rejected')])),
]


@pytest.mark.parametrize('case', [pytest.param(c, id=c.id) for c in CASES])
async def test_empty_error_response_falls_back(
    case: Case, allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = Agent(case.build(monkeypatch), capabilities=[ModelFallback(TestModel(custom_output_text='fallback used'))])

    result = await agent.run('hello')

    assert result.output == 'fallback used'
    assert [(a.model_name, a.outcome) for a in result.response.failed_attempts or []] == case.expected_attempts
