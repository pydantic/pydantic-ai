"""Open-weight models under the names self-hosted servers such as oMLX and Rapid-MLX give them.

These are unit tests on a mocked client rather than VCR tests: the models only run on a self-hosted server, so there's
no hosted API to record, and the claim is about the request Pydantic AI builds from the profile.
"""

from __future__ import annotations as _annotations

from typing import Any

import pytest

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, SystemPromptPart, TextPart, UserPromptPart
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings, ThinkingLevel

from ..conftest import try_import

with try_import() as imports_successful:
    from openai.types.chat.chat_completion_message import ChatCompletionMessage

    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

    from ..models.mock_openai import MockOpenAI, completion_message, get_mock_chat_completion_kwargs

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')

FLASH_NEXT = 'Qwen3.8-Flash-Next-oQ4e-mtp'
QWEN4 = 'Qwen4-35B-A3B-8bit'
MUSE = 'Muse-Glimmer-1.5-30B-8bit'
DEEPSEEK = 'DeepSeek-V4.1-Flash-1214-oQ2.5e-mtp'


async def sent_request(
    name: str,
    profile: ModelProfile | None = None,
    *,
    thinking: ThinkingLevel | None = None,
    message_history: list[ModelMessage] | None = None,
) -> dict[str, Any]:
    """The Chat Completions request an agent run sends for the model on a self-hosted server."""
    client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='ok', role='assistant')))
    provider = OpenAICompatibleProvider('local', openai_client=client, profile=profile)
    model_settings = ModelSettings() if thinking is None else ModelSettings(thinking=thinking)
    agent = Agent(OpenAIChatModel(name, provider=provider))
    await agent.run(None if message_history else 'Hi', message_history=message_history, model_settings=model_settings)
    return get_mock_chat_completion_kwargs(client)[0]


@pytest.mark.parametrize(
    ('name', 'thinking', 'effort'),
    [
        (FLASH_NEXT, False, 'none'),
        (FLASH_NEXT, 'medium', 'medium'),
        (FLASH_NEXT, 'high', 'xhigh'),
        (QWEN4, False, 'none'),
        (QWEN4, 'medium', 'high'),
        (MUSE, False, 'low'),
        (MUSE, 'high', 'high'),
        (DEEPSEEK, 'medium', 'high'),
        (DEEPSEEK, 'max', 'max'),
        ('some-other-model', 'high', None),
        (f'some-gateway/{QWEN4}', 'high', None),
    ],
)
async def test_thinking_resolves_to_an_effort_the_template_accepts(
    allow_model_requests: None, name: str, thinking: ThinkingLevel, effort: str | None
):
    request = await sent_request(name, thinking=thinking)
    assert request.get('reasoning_effort') == effort


LATER_HISTORY: list[ModelMessage] = [
    ModelRequest(parts=[SystemPromptPart('FIRST'), UserPromptPart('Hi')]),
    ModelResponse(parts=[TextPart('Hello')]),
    ModelRequest(parts=[SystemPromptPart('LATER'), UserPromptPart('Go on')]),
]


def later_message(request: dict[str, Any]) -> dict[str, Any]:
    """The message that carries the later system prompt."""
    (message,) = [m for m in request['messages'] if 'LATER' in str(m['content'])]
    return message


@pytest.mark.parametrize(('name', 'native'), [(FLASH_NEXT, False), (QWEN4, True), (MUSE, False), (DEEPSEEK, True)])
async def test_later_system_message_is_native_only_where_the_model_follows_it(
    allow_model_requests: None, name: str, native: bool
):
    request = await sent_request(name, message_history=LATER_HISTORY)
    assert (later_message(request)['role'] == 'system') is native


@pytest.mark.parametrize(
    ('name', 'profile', 'sealed'),
    [
        (MUSE, None, True),
        # Qwen4 takes a native later system message, so its sealed blocks apply where that's turned off.
        (QWEN4, ModelProfile(supports_inline_system_prompts=False), True),
        (FLASH_NEXT, None, False),
    ],
)
async def test_later_system_block_is_sealed_where_that_was_followed_best(
    allow_model_requests: None, name: str, profile: ModelProfile | None, sealed: bool
):
    request = await sent_request(name, profile, message_history=LATER_HISTORY)
    message = later_message(request)
    assert message['role'] == 'user'
    assert ('<system verified>' in str(message['content'])) is sealed


@pytest.mark.parametrize('name', ['qwen4-35b-a3bx', 'muse-glimmer-1.0-30b', 'muse-spark-1', 'qwen3.8-27b'])
async def test_only_releases_whose_template_was_read_match(allow_model_requests: None, name: str):
    request = await sent_request(name, thinking='high')
    assert 'reasoning_effort' not in request
