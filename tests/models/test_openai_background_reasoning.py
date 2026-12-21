"""Background Responses responses whose reasoning item has no summary or encrypted content (issue #15815).

A polled background response is retrieved rather than streamed, so it never carries encrypted
content; when it also has no reasoning summary, its reasoning item must still be kept and sent
back by ID, or OpenAI rejects the next request.
"""

from __future__ import annotations as _annotations

from collections.abc import Sequence
from typing import Any, cast

import pytest
from cassetter import Cassette, RecordMode

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters

from .._inline_snapshot import snapshot
from ..conftest import try_import
from .mock_openai import (
    MockOpenAIResponses,
    get_mock_responses_kwargs,
    response_message,
    with_history_digests,
)
from .test_openai_responses import _function_call_item, _text_response, _tracking_sleep  # pyright: ignore[reportPrivateUsage]

with try_import() as imports_successful:
    from openai import AsyncOpenAI
    from openai.types import responses as resp
    from openai.types.responses import ResponseFunctionWebSearch
    from openai.types.responses.response_function_web_search import ActionSearch
    from openai.types.responses.response_output_message import Content, ResponseOutputMessage
    from openai.types.responses.response_output_text import ResponseOutputText
    from openai.types.responses.response_reasoning_item import ResponseReasoningItem

    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='openai not installed'),
    pytest.mark.vcr,
]


@pytest.mark.vcr()
async def test_background_empty_reasoning_with_tool_vcr(allow_model_requests: None, openai_api_key: str, vcr: Cassette):
    """Live regression for issue #15815: polled background, empty reasoning item, then a function call.

    The recorded response must hold a reasoning item with an empty summary and no encrypted
    content; the run's history keeps it as an empty `ThinkingPart` with its ID, so the follow-up
    request inside the same run sends it back by ID instead of failing with a 400.
    """
    model = OpenAIResponsesModel('gpt-6.2-sol', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(model=model, instructions='Be brief.')

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return f'sunny in {city}'

    _, sleep = _tracking_sleep(real_sleep=vcr.record_mode != RecordMode.NONE)
    with Agent.using_sleep(sleep):
        result = await agent.run(
            'Work out carefully which three South American capitals lie closest to the equator, '
            'then call get_weather for each of them in parallel.',
            model_settings=OpenAIResponsesModelSettings(openai_background=True, openai_reasoning_effort='high'),
        )

    assert result.output
    messages = result.all_messages()
    first_response = messages[1]
    assert isinstance(first_response, ModelResponse)
    thinking_parts = [part for part in first_response.parts if isinstance(part, ThinkingPart)]
    assert len(thinking_parts) == 1
    assert thinking_parts[0].content == ''
    assert thinking_parts[0].signature is None
    assert thinking_parts[0].id is not None and thinking_parts[0].id.startswith('rs_')


def _empty_background_reasoning_item(item_id: str = 'rs_1') -> ResponseReasoningItem:
    return ResponseReasoningItem(id=item_id, summary=[], type='reasoning')


def _background_completed(output_items: list[Any]) -> resp.Response:
    r = response_message(output_items)
    r.background = True
    r.status = 'completed'
    return r


def _reasoning_inputs(input_items: Any) -> list[Any]:
    return [
        item for item in input_items if isinstance(item, dict) and cast(dict[str, Any], item).get('type') == 'reasoning'
    ]


def _empty_thinking_part(item_id: str = 'rs_1') -> ThinkingPart:
    return ThinkingPart(content='', id=item_id, provider_name='openai')


def _history_with_empty_thinking(
    parts: Sequence[ModelResponsePart], *, background: bool = True, **response_fields: Any
) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(content='q')]),
        ModelResponse(
            parts=list(parts),
            model_name='gpt-5.6-sol',
            provider_name=response_fields.pop('provider_name', 'openai'),
            provider_url=response_fields.pop('provider_url', 'https://api.openai.com/v1'),
            provider_response_id='resp_1',
            provider_details={'background': True} if background else {'finish_reason': 'completed'},
            **response_fields,
        ),
        ModelRequest(parts=[UserPromptPart(content='again')]),
    ]


async def test_background_empty_reasoning_replayed_for_function_calls(allow_model_requests: None):
    """Issue #15815: a polled background response with an empty reasoning item and a function call.

    The follow-up request inside the same run must send the reasoning item back by ID, before the
    function call it was paired with; OpenAI rejects the call without it.
    """
    mock_client = MockOpenAIResponses(
        response=[
            _text_response('', status='queued', background=True),
            _background_completed(
                [
                    ResponseOutputMessage(
                        id='msg_1',
                        content=cast(
                            list[Content], [ResponseOutputText(text='sunny', type='output_text', annotations=[])]
                        ),
                        role='assistant',
                        status='completed',
                        type='message',
                    )
                ]
            ),
        ],
        retrieve_responses=[
            _background_completed(
                [
                    _empty_background_reasoning_item(),
                    _function_call_item('fc_1', '{"city":"Quito"}', name='get_weather'),
                ]
            )
        ],
    )
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, mock_client)))
    agent = Agent(model=model)

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return f'sunny in {city}'

    _, sleep = _tracking_sleep()
    with Agent.using_sleep(sleep):
        result = await agent.run(
            'Weather in Quito?',
            model_settings=OpenAIResponsesModelSettings(openai_background=True),
        )

    assert result.output == 'sunny'
    first_response = result.all_messages()[1]
    assert isinstance(first_response, ModelResponse)
    assert first_response.parts[0] == ThinkingPart(content='', id='rs_1', provider_name='openai')

    second_input = get_mock_responses_kwargs(cast(AsyncOpenAI, mock_client))[1]['input']
    reasoning = _reasoning_inputs(second_input)
    assert reasoning == [snapshot({'id': 'rs_1', 'summary': [], 'encrypted_content': None, 'type': 'reasoning'})]
    types = [cast(dict[str, Any], item).get('type') for item in second_input if isinstance(item, dict)]
    assert types.index('reasoning') < types.index('function_call')


async def test_background_empty_reasoning_replayed_for_plain_message(allow_model_requests: None):
    """A background turn whose output is a reasoning item followed by a plain message, then another turn."""
    mock_client = MockOpenAIResponses(
        response=[
            _text_response('', status='queued', background=True),
            _text_response('second answer', background=True),
        ],
        retrieve_responses=[
            _background_completed(
                [
                    _empty_background_reasoning_item(),
                    ResponseOutputMessage(
                        id='msg_1',
                        content=cast(
                            list[Content], [ResponseOutputText(text='first answer', type='output_text', annotations=[])]
                        ),
                        role='assistant',
                        status='completed',
                        type='message',
                    ),
                ]
            )
        ],
    )
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, mock_client)))
    agent = Agent(model=model)
    settings = OpenAIResponsesModelSettings(openai_background=True)
    _, sleep = _tracking_sleep()
    with Agent.using_sleep(sleep):
        first = await agent.run('first question', model_settings=settings)
        second = await agent.run('again', model_settings=settings, message_history=first.all_messages())

    assert second.output == 'second answer'
    assert first.all_messages()[1].parts[0] == ThinkingPart(content='', id='rs_1', provider_name='openai')

    second_input = get_mock_responses_kwargs(cast(AsyncOpenAI, mock_client))[1]['input']
    assert _reasoning_inputs(second_input) == [
        snapshot({'id': 'rs_1', 'summary': [], 'encrypted_content': None, 'type': 'reasoning'})
    ]
    assert [cast(dict[str, Any], item).get('id') for item in second_input if isinstance(item, dict)] == [
        None,
        'rs_1',
        'msg_1',
        None,
    ]


async def test_background_empty_reasoning_replayed_for_web_search(allow_model_requests: None):
    """A background response with web search: the follow-up sends the reasoning item back by ID."""
    mock_client = MockOpenAIResponses(
        response=[
            _text_response('', status='queued', background=True),
            _text_response('second answer', background=True),
        ],
        retrieve_responses=[
            _background_completed(
                [
                    _empty_background_reasoning_item(),
                    ResponseFunctionWebSearch(
                        id='ws_1',
                        action=ActionSearch(type='search', query='Quito population'),
                        status='completed',
                        type='web_search_call',
                    ),
                    ResponseOutputMessage(
                        id='msg_1',
                        content=cast(
                            list[Content], [ResponseOutputText(text='first answer', type='output_text', annotations=[])]
                        ),
                        role='assistant',
                        status='completed',
                        type='message',
                    ),
                ]
            )
        ],
    )
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, mock_client)))
    agent = Agent(model=model)
    settings = OpenAIResponsesModelSettings(openai_background=True)
    _, sleep = _tracking_sleep()
    with Agent.using_sleep(sleep):
        first = await agent.run('search then answer', model_settings=settings)
        await agent.run('again', model_settings=settings, message_history=first.all_messages())

    second_input = get_mock_responses_kwargs(cast(AsyncOpenAI, mock_client))[1]['input']
    assert _reasoning_inputs(second_input) == [
        snapshot({'id': 'rs_1', 'summary': [], 'encrypted_content': None, 'type': 'reasoning'})
    ]
    types = [cast(dict[str, Any], item).get('type') for item in second_input if isinstance(item, dict)]
    assert types.index('reasoning') < types.index('web_search_call')


async def test_background_empty_reasoning_replayed_when_store_disabled(allow_model_requests: None):
    """`openai_store=False` follow-up: the empty background reasoning item still goes back by ID."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            ToolCallPart(tool_name='lookup', args='{}', tool_call_id='call_1', id='fc_1', provider_name='openai'),
        ]
    )
    history.append(ModelRequest(parts=[ToolReturnPart(tool_name='lookup', content='ok', tool_call_id='call_1')]))

    await model.request(
        history,
        OpenAIResponsesModelSettings(openai_background=True, openai_store=False),
        ModelRequestParameters(),
    )

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == [
        snapshot({'id': 'rs_1', 'summary': [], 'encrypted_content': None, 'type': 'reasoning'})
    ]


async def test_background_empty_reasoning_previous_response_id_auto_unchanged(allow_model_requests: None):
    """`openai_previous_response_id='auto'` chains to the stored response and replays no reasoning item."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = with_history_digests(
        _history_with_empty_thinking(
            [
                _empty_thinking_part(),
                ToolCallPart(tool_name='lookup', args='{}', tool_call_id='call_1', id='fc_1', provider_name='openai'),
            ]
        )
    )

    await model.request(
        history,
        OpenAIResponsesModelSettings(openai_background=True, openai_previous_response_id='auto'),
        ModelRequestParameters(),
    )

    sent = get_mock_responses_kwargs(mock_client)[0]
    assert sent.get('previous_response_id') == 'resp_1'
    assert _reasoning_inputs(sent['input']) == []
    assert sent['input'] == snapshot([{'role': 'user', 'content': 'again'}])


async def test_background_empty_reasoning_not_sent_when_send_reasoning_ids_false(allow_model_requests: None):
    """`openai_send_reasoning_ids=False` is the opt-out: no reasoning item is sent."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            ToolCallPart(tool_name='lookup', args='{}', tool_call_id='call_1', id='fc_1', provider_name='openai'),
        ]
    )
    history.append(ModelRequest(parts=[ToolReturnPart(tool_name='lookup', content='ok', tool_call_id='call_1')]))

    await model.request(
        history,
        OpenAIResponsesModelSettings(openai_background=True, openai_send_reasoning_ids=False),
        ModelRequestParameters(),
    )

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == []
    function_calls: list[Any] = [
        item
        for item in sent_input
        if isinstance(item, dict) and cast(dict[str, Any], item).get('type') == 'function_call'
    ]
    assert function_calls == snapshot(
        [{'name': 'lookup', 'arguments': '{}', 'call_id': 'call_1', 'type': 'function_call'}]
    )


async def test_background_only_reasoning_item_replayed(allow_model_requests: None):
    """A background response holding only the empty reasoning item: the follow-up sends it by ID."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking([_empty_thinking_part()])

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == [
        snapshot({'id': 'rs_1', 'summary': [], 'encrypted_content': None, 'type': 'reasoning'})
    ]


async def test_background_empty_reasoning_from_other_endpoint_not_sent(allow_model_requests: None):
    """A history from another endpoint or provider sends no reasoning item for the empty part."""
    mock_client = MockOpenAIResponses.create_mock([response_message([]), response_message([])])
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    parts = [
        _empty_thinking_part(),
        ToolCallPart(tool_name='lookup', args='{}', tool_call_id='call_1', id='fc_1', provider_name='openai'),
    ]
    other_endpoint = _history_with_empty_thinking(parts, provider_url='https://gateway-a.example/v1')
    other_endpoint.append(ModelRequest(parts=[ToolReturnPart(tool_name='lookup', content='ok', tool_call_id='call_1')]))
    other_provider = _history_with_empty_thinking(
        [
            ThinkingPart(content='', id='rs_1', provider_name='anthropic'),
            ToolCallPart(tool_name='lookup', args='{}', tool_call_id='call_1', id='fc_1', provider_name='anthropic'),
        ],
        provider_name='anthropic',
        provider_url=None,
    )

    await model.request(other_endpoint, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())
    await model.request(other_provider, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    for sent in get_mock_responses_kwargs(mock_client):
        assert _reasoning_inputs(sent['input']) == []


async def test_non_background_empty_reasoning_dropped_as_on_main(allow_model_requests: None):
    """A response not marked `background` keeps main's behavior: the empty item is dropped at mapping and replay."""
    completed = response_message([_empty_background_reasoning_item(), _function_call_item('fc_1', '{}')])
    completed.background = False
    completed.status = 'completed'
    producer_client = MockOpenAIResponses.create_mock(completed)
    producer = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=producer_client))

    response = await producer.request(
        [ModelRequest(parts=[UserPromptPart(content='q')])],
        OpenAIResponsesModelSettings(openai_background=True),
        ModelRequestParameters(),
    )
    assert [type(part).__name__ for part in response.parts] == ['ToolCallPart']

    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            ToolCallPart(tool_name='lookup', args='{}', tool_call_id='call_1', id='fc_1', provider_name='openai'),
        ],
        background=False,
    )
    history.append(ModelRequest(parts=[ToolReturnPart(tool_name='lookup', content='ok', tool_call_id='call_1')]))

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == []
    assert snapshot(
        [t for item in sent_input if isinstance(item, dict) and (t := cast(dict[str, Any], item).get('type'))]
    ) == [
        'function_call',
        'function_call_output',
    ]


async def test_background_empty_reasoning_replay_after_json_round_trip(allow_model_requests: None):
    """A JSON round-tripped history gives the same follow-up request, reasoning item included."""
    mock_client = MockOpenAIResponses.create_mock([response_message([]), response_message([])])
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            TextPart(content='done', id='msg_1', provider_name='openai'),
        ]
    )
    settings = OpenAIResponsesModelSettings(openai_background=True)

    await model.request(history, settings, ModelRequestParameters())
    round_tripped = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(history))
    await model.request(round_tripped, settings, ModelRequestParameters())

    direct, replayed = (kwargs['input'] for kwargs in get_mock_responses_kwargs(mock_client))
    assert replayed == direct
    assert _reasoning_inputs(replayed) == [
        snapshot({'id': 'rs_1', 'summary': [], 'encrypted_content': None, 'type': 'reasoning'})
    ]
