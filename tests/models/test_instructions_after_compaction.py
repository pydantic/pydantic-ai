"""The current instructions are sent again right after a provider's compaction item."""

from __future__ import annotations

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent
from pydantic_ai.messages import (
    CompactionPart,
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters

from ..conftest import try_import
from .mock_openai import MockOpenAIResponses, get_mock_responses_kwargs, response_message

with try_import() as imports_successful:
    from openai.types import responses
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    from pydantic_ai.models.openai import OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')


def _reply() -> responses.Response:
    return response_message(
        [
            ResponseOutputMessage(
                id='msg_1',
                content=[ResponseOutputText(text='Hola.', type='output_text', annotations=[])],
                role='assistant',
                status='completed',
                type='message',
            )
        ]
    )


def _compacted_history(compaction: CompactionPart) -> list[ModelMessage]:
    """A history whose earlier window said to answer in French, compacted by the provider."""
    return [
        ModelRequest(parts=[SystemPromptPart(content='Be brief.'), UserPromptPart(content='hi')]),
        ModelResponse(parts=[TextPart(content='Bonjour.')], provider_name='openai'),
        ModelResponse(parts=[compaction], provider_name=compaction.provider_name),
    ]


async def test_the_current_instructions_follow_the_compaction_item(allow_model_requests: None):
    """An instruction changed since a compaction loses to the one in the item unless it's restated after it.

    A mock, not a recording: the case needs a hand-built history with a synthetic encrypted compaction item, and it
    checks the request body, which the recordings' default matchers don't compare.
    """
    client = MockOpenAIResponses.create_mock(_reply())
    agent = Agent(
        OpenAIResponsesModel('gpt-5.2', provider=OpenAIProvider(openai_client=client)),
        instructions='Answer in Spanish.',
    )
    compaction = CompactionPart(
        content=None,
        provider_name='openai',
        provider_details={'encrypted_content': 'answer-in-french'},
    )

    await agent.run('Which flight?', message_history=_compacted_history(compaction))

    sent = get_mock_responses_kwargs(client)[0]
    assert sent['instructions'] == 'Answer in Spanish.'
    assert sent['input'] == snapshot(
        [
            {'role': 'system', 'content': 'Be brief.'},
            {'id': None, 'encrypted_content': 'answer-in-french', 'type': 'compaction'},
            {'role': 'system', 'content': 'Answer in Spanish.'},
            {'role': 'user', 'content': 'Which flight?'},
        ]
    )


async def test_a_compaction_this_model_cant_read_isnt_followed_by_a_restatement(allow_model_requests: None):
    """Another provider's compaction isn't sent, so nothing restates the instructions after it.

    A mock for the same reason: a hand-built history, with the request body checked.
    """
    client = MockOpenAIResponses.create_mock(_reply())
    agent = Agent(
        OpenAIResponsesModel('gpt-5.2', provider=OpenAIProvider(openai_client=client)),
        instructions='Answer in Spanish.',
    )
    compaction = CompactionPart(content='Answer in French.', provider_name='anthropic')

    await agent.run('Which flight?', message_history=_compacted_history(compaction))

    sent = get_mock_responses_kwargs(client)[0]
    assert {'role': 'system', 'content': 'Answer in Spanish.'} not in sent['input']


async def test_a_history_ending_in_its_compaction_is_sent_as_it_is(allow_model_requests: None):
    """With no request after the compaction item, there's nowhere to restate the instructions, so nothing changes.

    Checked on `prepare_messages` directly: every `Agent` run appends a request after the history, so a history that
    ends in its compaction item can't be sent through a recorded exchange.
    """
    client = MockOpenAIResponses.create_mock(_reply())
    model = OpenAIResponsesModel('gpt-5.2', provider=OpenAIProvider(openai_client=client))
    compaction = CompactionPart(
        content=None,
        provider_name='openai',
        provider_details={'encrypted_content': 'answer-in-french'},
    )
    history = _compacted_history(compaction)
    parameters = model.customize_request_parameters(
        ModelRequestParameters(instruction_parts=[InstructionPart('Answer in Spanish.')])
    )

    prepared = model.prepare_messages(history, parameters)

    assert not any(
        isinstance(part, SystemPromptPart) and part.content == 'Answer in Spanish.'
        for message in prepared
        if isinstance(message, ModelRequest)
        for part in message.parts
    )
