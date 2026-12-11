from __future__ import annotations as _annotations

from typing import Any, cast

import pytest

from pydantic_ai import (
    ModelRequest,
    NativeToolCallPart,
    NativeToolReturnPart,
    ThinkingPart,
    UserError,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters

from ..conftest import try_import
from .mock_openai import MockOpenAIResponses, get_mock_responses_kwargs, response_message, response_stream

with try_import() as imports_successful:
    from openai._models import construct_type
    from openai.types import responses

    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')

TIMING = [
    {'type': 'reasoning_deadline', 'id': 'rd', 'deadline': '2026-12-12T12:00:00Z', 'reason': 'activated'},
    {'type': 'current_time_reminder', 'id': 'ctr', 'current_time': '2026-12-11T12:00:00Z'},
    {'type': 'clock_call', 'id': 'cc', 'call_id': 'call'},
    {'type': 'clock_call_output', 'id': 'cco', 'call_id': 'call', 'output': '2026-12-11T12:01:00Z'},
]
REASONING = {'experimental': {'persistent': {'deadline': '24h'}}}


@pytest.mark.parametrize('stream', [False, True])
async def test_persistent_history(allow_model_requests: None, stream: bool):
    items = [construct_type(type_=responses.ResponseOutputItem, value=data) for data in TIMING]
    response = response_message([])
    response.model = 'gpt-6.3-astra'
    response.output = cast(list[responses.ResponseOutputItem], items)
    response.status = 'incomplete'
    response.incomplete_details = responses.response.IncompleteDetails.model_construct(
        reason='reasoning_deadline_exceeded'
    )
    if stream:
        events: list[responses.ResponseStreamEvent] = []
        for item in items:
            events.extend(
                [
                    responses.ResponseOutputItemAddedEvent.model_construct(
                        type='response.output_item.added', item=item
                    ),
                    responses.ResponseOutputItemDoneEvent.model_construct(type='response.output_item.done', item=item),
                ]
            )
        events = response_stream(events)
        events[-1] = responses.ResponseIncompleteEvent.model_construct(
            type='response.incomplete', response=response, sequence_number=len(events)
        )
        client = MockOpenAIResponses.create_mock_stream(events)
    else:
        client = MockOpenAIResponses.create_mock(response)
    model = OpenAIResponsesModel('gpt-6.3-astra', provider=OpenAIProvider(openai_client=client))
    settings = OpenAIResponsesModelSettings(
        openai_reasoning_deadline='24h', openai_store=True, openai_previous_response_id='auto'
    )
    request = ModelRequest(parts=[UserPromptPart('start')])
    params = ModelRequestParameters(thinking='high')
    if stream:
        async with model.request_stream([request], settings, params) as streamed:
            async for _ in streamed:
                pass
            result = streamed.get()
    else:
        result = await model.request([request], settings, params)
    sent = get_mock_responses_kwargs(client)[0]
    assert sent['reasoning']['experimental'] == REASONING['experimental']
    assert 'effort' not in sent['reasoning']
    assert sent['tools'] == [{'type': 'clock'}]
    assert 'reasoning.encrypted_content' in sent['include']
    assert result.finish_reason == 'length'
    assert (result.provider_details or {})['finish_reason'] == 'reasoning_deadline_exceeded'
    assert [type(p) for p in result.parts] == [ThinkingPart, ThinkingPart, NativeToolCallPart, NativeToolReturnPart]
    call, output = result.parts[2:]
    assert isinstance(call, NativeToolCallPart) and isinstance(output, NativeToolReturnPart)
    assert call.tool_call_id == output.tool_call_id == 'call'
    replay = MockOpenAIResponses.create_mock([response_message([])] * 3)
    model = OpenAIResponsesModel('gpt-6.3-astra', provider=OpenAIProvider(openai_client=replay))
    follow = ModelRequest(parts=[UserPromptPart('continue')], metadata={'openai_renew_reasoning_deadline': True})
    await model.request(
        [request, result, follow],
        OpenAIResponsesModelSettings(openai_reasoning_deadline='24h', openai_store=False),
        params,
    )
    sent = get_mock_responses_kwargs(replay)[0]
    assert sent['input'][1:5] == TIMING
    assert sent['input'][-1] == {'type': 'configuration_update', 'reasoning': REASONING}
    await model.request([request, result, follow], None, ModelRequestParameters())
    assert len(get_mock_responses_kwargs(replay)[1]['input']) == 2
    await model.request(
        [request, result, follow],
        OpenAIResponsesModelSettings(openai_reasoning_deadline='24h', openai_previous_response_id='auto'),
        params,
    )
    sent = get_mock_responses_kwargs(replay)[2]
    assert sent['previous_response_id'] == result.provider_response_id
    assert len(sent['input']) == 2


@pytest.mark.parametrize(
    'extra',
    [
        {'openai_reasoning_effort': 'low'},
        {'openai_conversation_id': 'conv'},
        {'openai_truncation': 'auto'},
        {'openai_reasoning_mode': 'pro'},
        {'openai_reasoning_deadline': '1h'},
        {'openai_send_reasoning_ids': False},
    ],
)
async def test_persistent_conflicts(allow_model_requests: None, extra: dict[str, Any]):
    client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-6.3-astra', provider=OpenAIProvider(openai_client=client))
    with pytest.raises(UserError, match='openai_'):
        await model.request(
            [ModelRequest(parts=[UserPromptPart('start')])],
            cast(OpenAIResponsesModelSettings, {'openai_reasoning_deadline': '24h', **extra}),
            ModelRequestParameters(),
        )
