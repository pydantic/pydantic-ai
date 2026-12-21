"""Claude is sent no reasoning it can't verify: it refuses it as `reasoning_extraction` (#18793) or `content_filtered` (#13233)."""

from __future__ import annotations as _annotations

import json
from collections.abc import Awaitable, Callable

import pytest

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.profiles import ModelProfile

from ...conftest import try_import

with try_import() as imports_successful:
    from anthropic.types.beta import BetaTextBlock, BetaUsage
    from openai.types.chat import ChatCompletionMessage

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.bedrock import BedrockProvider
    from pydantic_ai.providers.litellm import LiteLLMProvider
    from pydantic_ai.providers.openai import OpenAIProvider

    from ..mock_openai import MockOpenAI, completion_message as openai_completion_message
    from ..test_anthropic import (
        MockAnthropic,
        completion_message as anthropic_completion_message,
        get_mock_chat_completion_kwargs as get_mock_anthropic_kwargs,
    )

pytestmark = pytest.mark.skipif(not imports_successful(), reason='anthropic, openai or boto3 not installed')

_FOREIGN = 'Planning the refactor: rename the helper first.'
_OWN = 'Claude checked the helper.'


def _history() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart('Refactor the helper.')]),
        ModelResponse(
            parts=[
                ThinkingPart(_FOREIGN, id='rs_1', signature='enc', provider_name='openai'),
                TextPart('Renaming it.'),
                ToolCallPart('rename', {'to': 'helper2'}, tool_call_id='call_1'),
            ],
            provider_name='openai',
        ),
        ModelRequest(parts=[ToolReturnPart('rename', 'done', tool_call_id='call_1')]),
        ModelResponse(
            parts=[ThinkingPart(_OWN, signature='sig', provider_name='anthropic'), TextPart('Done.')],
            provider_name='anthropic',
        ),
        ModelRequest(parts=[UserPromptPart('Now the tests.')]),
    ]


async def _anthropic(profile: ModelProfile | None, messages: list[ModelMessage]) -> str:
    model = AnthropicModel('claude-opus-4-8', provider=AnthropicProvider(api_key='x'), profile=profile)
    params = ModelRequestParameters()
    _, wire = await model._map_message(model.prepare_messages(messages, params), params, {})  # pyright: ignore[reportPrivateUsage]
    return json.dumps(wire)


async def _bedrock(profile: ModelProfile | None, messages: list[ModelMessage]) -> str:
    model = BedrockConverseModel(
        'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
        provider=BedrockProvider(api_key='x', region_name='us-east-1'),
        profile=profile,
    )
    params = ModelRequestParameters()
    _, wire = await model._map_messages(model.prepare_messages(messages, params), params, {})  # pyright: ignore[reportPrivateUsage]
    return json.dumps(wire, default=repr)


async def _openai_chat(profile: ModelProfile | None, messages: list[ModelMessage]) -> str:
    model = OpenAIChatModel('anthropic/claude-sonnet-4-5', provider=LiteLLMProvider(api_key='x'), profile=profile)
    params = ModelRequestParameters()
    return json.dumps(await model._map_messages(model.prepare_messages(messages, params), params))  # pyright: ignore[reportPrivateUsage]


async def _openai_responses(profile: ModelProfile | None, messages: list[ModelMessage]) -> str:
    model = OpenAIResponsesModel('anthropic/claude-sonnet-4-5', provider=LiteLLMProvider(api_key='x'), profile=profile)
    params = ModelRequestParameters()
    _, wire = await model._map_messages(model.prepare_messages(messages, params), {}, params)  # pyright: ignore[reportPrivateUsage]
    return json.dumps(wire)


_Wire = Callable[[ModelProfile | None, list[ModelMessage]], Awaitable[str]]
_CLAUDE_ROUTES = [
    pytest.param(_anthropic, id='anthropic'),
    pytest.param(_bedrock, id='bedrock'),
    pytest.param(_openai_chat, id='openai-chat'),
    pytest.param(_openai_responses, id='openai-responses'),
]


@pytest.mark.parametrize('wire_of', _CLAUDE_ROUTES)
async def test_foreign_thinking_is_not_sent_to_claude(wire_of: _Wire):
    history = _history()
    stored = [list(m.parts) for m in history]

    wire = await wire_of(None, history)

    assert _FOREIGN not in wire
    assert 'assistant_thinking' not in wire
    for kept in ('Renaming it.', 'helper2', 'done', 'Done.', 'Now the tests.'):
        assert kept in wire
    assert [list(m.parts) for m in history] == stored


@pytest.mark.parametrize('wire_of', _CLAUDE_ROUTES)
async def test_claude_carries_foreign_thinking_when_the_drop_is_off(wire_of: _Wire):
    wire = await wire_of(ModelProfile(drops_carried_thinking=False), _history())

    assert _FOREIGN in wire


async def test_claudes_own_signed_thinking_is_still_sent():
    wire = json.loads(await _anthropic(None, _history()))

    blocks = [block for message in wire for block in message['content']]
    assert {'thinking': _OWN, 'signature': 'sig', 'type': 'thinking'} in blocks


async def test_a_reply_with_only_foreign_thinking_leaves_no_empty_turn():
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('a')]),
        ModelResponse(parts=[ThinkingPart(_FOREIGN, provider_name='openai')], provider_name='openai'),
        ModelRequest(parts=[UserPromptPart('b')]),
    ]

    wire = json.loads(await _anthropic(None, history))

    assert wire == [
        {'role': 'user', 'content': [{'text': 'a', 'type': 'text'}]},
        {'role': 'user', 'content': [{'text': 'b', 'type': 'text'}]},
    ]


async def test_fallback_to_claude_drops_openai_reasoning(allow_model_requests: None):
    """A fallback chain switches providers mid-run, so the drop can't live in a per-run capability."""
    openai_client = MockOpenAI.create_mock(
        [
            openai_completion_message(
                ChatCompletionMessage.model_validate(
                    {'role': 'assistant', 'content': 'Renaming it.', 'reasoning_content': _FOREIGN}
                )
            ),
            ModelAPIError('gpt-5', 'temporary failure'),
        ]
    )
    anthropic_client = MockAnthropic.create_mock(
        anthropic_completion_message(
            [BetaTextBlock(text='ok', type='text')], BetaUsage(input_tokens=1, output_tokens=1)
        )
    )
    agent = Agent(
        FallbackModel(
            OpenAIChatModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client)),
            AnthropicModel('claude-opus-4-8', provider=AnthropicProvider(anthropic_client=anthropic_client)),
        )
    )
    first = await agent.run('Refactor the helper.')
    assert ThinkingPart(_FOREIGN, id='reasoning_content', provider_name='openai') in first.all_messages()[1].parts

    await agent.run('Now the tests.', message_history=first.all_messages())

    wire = json.dumps(get_mock_anthropic_kwargs(anthropic_client)[0]['messages'])
    assert _FOREIGN not in wire
    assert 'assistant_thinking' not in wire
    assert 'Renaming it.' in wire
