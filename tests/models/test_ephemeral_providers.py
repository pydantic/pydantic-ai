"""Provider-specific `AbstractAgent.run_ephemeral()` wire and pre-request behavior.

Offline unit tests rather than VCR recordings:
- `test_openai_conversation_id_rejected_during_run_ephemeral` pins a pre-request guard that rejects before I/O.
- `test_openai_codex_session_affinity_preserved_during_run_ephemeral` pins the exact rendered headers and
  `prompt_cache_key` sent to Codex, which cassette matching does not verify.
"""

from __future__ import annotations

from typing import Any

import pytest

from pydantic_ai import Agent, UserError

from ..conftest import try_import

with try_import() as openai_imports_successful:
    from openai.types import responses as resp

    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.models.openai_codex import OpenAICodexModel
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openai_codex import OpenAICodexProvider

    from .mock_openai import MockOpenAIResponses, get_mock_responses_kwargs


_MINIMAL_CODEX_RESPONSE: dict[str, Any] = {
    'id': 'resp_123',
    'object': 'response',
    'created_at': 0,
    'status': 'completed',
    'model': 'gpt-5.6-luna',
    'parallel_tool_calls': True,
    'tool_choice': 'auto',
    'tools': [],
    'output': [
        {
            'type': 'message',
            'id': 'm1',
            'status': 'completed',
            'role': 'assistant',
            'content': [{'type': 'output_text', 'text': 'hi there', 'annotations': []}],
        }
    ],
    'usage': {
        'input_tokens': 3,
        'input_tokens_details': {'cached_tokens': 0, 'cache_write_tokens': 0},
        'output_tokens': 2,
        'output_tokens_details': {'reasoning_tokens': 0},
        'total_tokens': 5,
    },
}


def _codex_stream() -> list[resp.ResponseStreamEvent]:
    completed = resp.Response.model_validate(_MINIMAL_CODEX_RESPONSE)
    in_progress = completed.model_copy(update={'status': 'in_progress', 'usage': None, 'output': []})
    completed = completed.model_copy(update={'output': []})
    message_done = resp.ResponseOutputMessage(
        id='m1',
        type='message',
        role='assistant',
        status='completed',
        content=[resp.ResponseOutputText(type='output_text', text='hi there', annotations=[])],
    )
    return [
        resp.ResponseCreatedEvent(type='response.created', response=in_progress, sequence_number=0),
        resp.ResponseInProgressEvent(type='response.in_progress', response=in_progress, sequence_number=1),
        resp.ResponseOutputItemAddedEvent(
            type='response.output_item.added',
            item=message_done.model_copy(update={'status': 'in_progress', 'content': []}),
            output_index=0,
            sequence_number=2,
        ),
        resp.ResponseContentPartAddedEvent(
            type='response.content_part.added',
            part=resp.ResponseOutputText(type='output_text', text='', annotations=[]),
            item_id='m1',
            output_index=0,
            content_index=0,
            sequence_number=3,
        ),
        resp.ResponseTextDeltaEvent(
            type='response.output_text.delta',
            delta='hi there',
            item_id='m1',
            output_index=0,
            content_index=0,
            logprobs=[],
            sequence_number=4,
        ),
        resp.ResponseContentPartDoneEvent(
            type='response.content_part.done',
            part=resp.ResponseOutputText(type='output_text', text='hi there', annotations=[]),
            item_id='m1',
            output_index=0,
            content_index=0,
            sequence_number=5,
        ),
        resp.ResponseOutputItemDoneEvent(
            type='response.output_item.done', item=message_done, output_index=0, sequence_number=6
        ),
        resp.ResponseCompletedEvent(type='response.completed', response=completed, sequence_number=7),
    ]


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
async def test_openai_conversation_id_rejected_during_run_ephemeral(allow_model_requests: None) -> None:
    """`OpenAIResponsesModel` rejects `openai_conversation_id` during `run_ephemeral()`."""
    mock_client = MockOpenAIResponses.create_mock([])
    model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_server'))

    with pytest.raises(UserError, match=r'`openai_conversation_id` cannot be used during `run_ephemeral\(\)`'):
        await agent.run_ephemeral('Side question')

    auto_agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='auto'))
    with pytest.raises(UserError, match=r'`openai_conversation_id` cannot be used during `run_ephemeral\(\)`'):
        await auto_agent.run_ephemeral('Side question')


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
async def test_openai_codex_session_affinity_preserved_during_run_ephemeral(allow_model_requests: None) -> None:
    """Grounded ephemeral side turns keep the parent conversation's Codex session headers and prompt cache key."""
    events = [_codex_stream() for _ in range(3)]
    mock_client = MockOpenAIResponses.create_mock_stream(events)
    model = OpenAICodexModel('gpt-5.6-luna', provider=OpenAICodexProvider(openai_client=mock_client))
    agent = Agent(model)

    turn1 = await agent.run('main prompt', conversation_id='conv-1')
    side = await agent.run_ephemeral('side check', conversation=turn1.conversation, tools='all')
    standalone = await agent.run_ephemeral('standalone', tools='all')

    assert side.side_conversation_id != 'conv-1'
    main_kwargs, side_kwargs, standalone_kwargs = get_mock_responses_kwargs(mock_client)
    for kwargs in (main_kwargs, side_kwargs):
        assert kwargs['extra_headers']['session-id'] == 'conv-1'
        assert kwargs['extra_headers']['thread-id'] == 'conv-1'
        assert kwargs['extra_headers']['x-client-request-id'] == 'conv-1'
        assert kwargs['prompt_cache_key'] == 'conv-1'

    assert standalone_kwargs['extra_headers']['session-id'] == standalone.side_conversation_id
    assert standalone_kwargs['prompt_cache_key'] == standalone.side_conversation_id
    assert standalone_kwargs['prompt_cache_key'] != 'conv-1'
