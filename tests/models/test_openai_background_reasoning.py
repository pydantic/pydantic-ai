"""Background responses whose reasoning item has no summary or encrypted content (https://github.com/pydantic/pydantic-ai/issues/15815).

A polled background response is retrieved rather than streamed, so it never carries encrypted
content; when it also has no reasoning summary, its reasoning item must still be kept and sent
back by ID while the stored response is young, or OpenAI rejects the next request. Once the
response may be gone, replay drops item IDs instead.

The mocked cases pin the outgoing input the adapter builds directly; the live cases capture
the outgoing request with `request_capture`, which cassette replay alone does not compare.
"""

from __future__ import annotations as _annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest
from cassetter import Cassette, RecordMode

from pydantic_ai import Agent
from pydantic_ai._utils import is_str_dict
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
    NativeToolCallPart,
    NativeToolReturnPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.native_tools import CodeExecutionTool
from pydantic_ai.usage import RequestUsage

from .._inline_snapshot import snapshot
from ..conftest import RequestCapture, try_import
from .mock_openai import (
    MockOpenAIResponses,
    get_mock_responses_kwargs,
    response_message,
    with_history_digests,
)
from .test_openai_responses import _function_call_item, _text_response, _tracking_sleep  # pyright: ignore[reportPrivateUsage]

with try_import() as imports_successful:
    from openai import AsyncAzureOpenAI
    from openai.types import responses as resp
    from openai.types.responses import ResponseFunctionWebSearch
    from openai.types.responses.response_function_web_search import ActionSearch
    from openai.types.responses.response_output_message import ResponseOutputMessage
    from openai.types.responses.response_output_text import ResponseOutputText
    from openai.types.responses.response_reasoning_item import ResponseReasoningItem

    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.profiles.openai import OpenAIModelProfile
    from pydantic_ai.providers.azure import AzureProvider
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='openai not installed'),
    pytest.mark.vcr,
]


@pytest.mark.vcr()
async def test_background_empty_reasoning_with_tool_vcr(
    allow_model_requests: None,
    openai_api_key: str,
    vcr: Cassette,
    request_capture: RequestCapture,
    monkeypatch: pytest.MonkeyPatch,
):
    """Live regression (https://github.com/pydantic/pydantic-ai/issues/15815): polled background, empty reasoning item, then a function call.

    The recorded response must hold a reasoning item with an empty summary and no encrypted
    content; the run's history keeps it as an empty `ThinkingPart` with its ID, so the follow-up
    request inside the same run sends it back by ID instead of failing with a 400. The captured
    second request pins that wire shape, which cassette replay alone does not compare.
    """
    if vcr.record_mode == RecordMode.NONE:  # pragma: no branch
        # Playback runs long after the recorded completion, so pin "now" just after it to keep
        # replay on the under-5-minutes path the cassette was recorded on (completed_at
        # 1797878513 in this cassette).
        monkeypatch.setattr(
            'pydantic_ai.models.openai._responses_model._now_utc',
            lambda: datetime.fromtimestamp(1797878513, tz=UTC) + timedelta(seconds=30),
        )
    model = OpenAIResponsesModel(
        'gpt-6.2-sol', provider=OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
    )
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

    bodies = request_capture.bodies('/responses')
    assert len(bodies) == 2
    second_input = bodies[1]['input']
    assert isinstance(second_input, list)
    assert _reasoning_inputs(second_input) == snapshot(
        [
            {
                'summary': [],
                'encrypted_content': None,
                'type': 'reasoning',
                'id': 'rs_06a67cee4c061703006b2972ed010487d2a739bf3c71a04267',
            }
        ]
    )
    assert [(item.get('type'), item.get('id')) for item in _input_dicts(second_input) if item.get('type')] == snapshot(
        [
            ('reasoning', 'rs_06a67cee4c061703006b2972ed010487d2a739bf3c71a04267'),
            ('function_call', 'fc_06a67cee4c061703006b2972ef19e887d28b165d1900a5b9bf'),
            ('function_call', 'fc_06a67cee4c061703006b2972ef19fc87d29fac44038bbaa342'),
            ('function_call', 'fc_06a67cee4c061703006b2972ef1a0c87d2881d5d998afdaad4'),
            ('function_call_output', None),
            ('function_call_output', None),
            ('function_call_output', None),
        ]
    )


def _empty_background_reasoning_item(item_id: str = 'rs_1') -> ResponseReasoningItem:
    return ResponseReasoningItem(id=item_id, summary=[], type='reasoning')


def _background_completed(output_items: Sequence[resp.ResponseOutputItem]) -> resp.Response:
    r = response_message(output_items)
    r.background = True
    r.status = 'completed'
    r.completed_at = datetime.now(UTC).timestamp()
    return r


def _input_dicts(input_items: Sequence[object]) -> list[dict[str, Any]]:
    return [item for item in input_items if is_str_dict(item)]


def _reasoning_inputs(input_items: Sequence[object]) -> list[dict[str, Any]]:
    return [item for item in _input_dicts(input_items) if item.get('type') == 'reasoning']


def _empty_thinking_part(item_id: str = 'rs_1') -> ThinkingPart:
    return ThinkingPart(content='', id=item_id, provider_name='openai')


def _history_with_empty_thinking(
    parts: Sequence[ModelResponsePart],
    *,
    background: bool = True,
    completed_at: datetime | str | None = 'recent',
    provider_name: str = 'openai',
    provider_url: str | None = 'https://api.openai.com/v1',
    usage: RequestUsage | None = None,
) -> list[ModelMessage]:
    """A history whose response is marked `background`, completed just now unless told otherwise.

    `completed_at` may be a datetime, an ISO string, `None` (omitted), or `'recent'` (the default).
    """
    provider_details: dict[str, Any] = {'background': True} if background else {'finish_reason': 'completed'}
    if background:
        if completed_at == 'recent':
            provider_details['completed_at'] = datetime.now(UTC)
        elif completed_at is not None:
            provider_details['completed_at'] = completed_at
    return [
        ModelRequest(parts=[UserPromptPart(content='q')]),
        ModelResponse(
            parts=list(parts),
            model_name='gpt-5.6-sol',
            provider_name=provider_name,
            provider_url=provider_url,
            provider_response_id='resp_1',
            provider_details=provider_details,
            usage=usage or RequestUsage(),
        ),
        ModelRequest(parts=[UserPromptPart(content='again')]),
    ]


async def test_background_empty_reasoning_replayed_for_function_calls(allow_model_requests: None):
    """A polled background response with an empty reasoning item and a function call (https://github.com/pydantic/pydantic-ai/issues/15815).

    The follow-up request inside the same run must send the reasoning item back by ID, before the
    function call it was paired with; OpenAI rejects the call without it.
    """
    mock_client = MockOpenAIResponses.create_mock(
        [
            _text_response('', status='queued', background=True),
            _background_completed(
                [
                    ResponseOutputMessage(
                        id='msg_1',
                        content=[ResponseOutputText(text='sunny', type='output_text', annotations=[])],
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
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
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

    second_input = get_mock_responses_kwargs(mock_client)[1]['input']
    reasoning = _reasoning_inputs(second_input)
    assert reasoning == [snapshot({'id': 'rs_1', 'summary': [], 'encrypted_content': None, 'type': 'reasoning'})]
    types = [item.get('type') for item in second_input if is_str_dict(item)]
    assert types.index('reasoning') < types.index('function_call')


async def test_background_empty_reasoning_replayed_for_plain_message(allow_model_requests: None):
    """A background turn whose output is a reasoning item followed by a plain message, then another turn."""
    mock_client = MockOpenAIResponses.create_mock(
        [
            _text_response('', status='queued', background=True),
            _text_response('second answer', background=True),
        ],
        retrieve_responses=[
            _background_completed(
                [
                    _empty_background_reasoning_item(),
                    ResponseOutputMessage(
                        id='msg_1',
                        content=[ResponseOutputText(text='first answer', type='output_text', annotations=[])],
                        role='assistant',
                        status='completed',
                        type='message',
                    ),
                ]
            )
        ],
    )
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(model=model)
    settings = OpenAIResponsesModelSettings(openai_background=True)
    _, sleep = _tracking_sleep()
    with Agent.using_sleep(sleep):
        first = await agent.run('first question', model_settings=settings)
        second = await agent.run('again', model_settings=settings, message_history=first.all_messages())

    assert second.output == 'second answer'
    assert first.all_messages()[1].parts[0] == ThinkingPart(content='', id='rs_1', provider_name='openai')

    second_input = get_mock_responses_kwargs(mock_client)[1]['input']
    assert _reasoning_inputs(second_input) == [
        snapshot({'id': 'rs_1', 'summary': [], 'encrypted_content': None, 'type': 'reasoning'})
    ]
    assert [item.get('id') for item in second_input if is_str_dict(item)] == [
        None,
        'rs_1',
        'msg_1',
        None,
    ]


async def test_background_empty_reasoning_replayed_for_web_search(allow_model_requests: None):
    """A background response with web search: the follow-up sends the reasoning item back by ID."""
    mock_client = MockOpenAIResponses.create_mock(
        [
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
                        content=[ResponseOutputText(text='first answer', type='output_text', annotations=[])],
                        role='assistant',
                        status='completed',
                        type='message',
                    ),
                ]
            )
        ],
    )
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(model=model)
    settings = OpenAIResponsesModelSettings(openai_background=True)
    _, sleep = _tracking_sleep()
    with Agent.using_sleep(sleep):
        first = await agent.run('search then answer', model_settings=settings)
        await agent.run('again', model_settings=settings, message_history=first.all_messages())

    second_input = get_mock_responses_kwargs(mock_client)[1]['input']
    assert _reasoning_inputs(second_input) == [
        snapshot({'id': 'rs_1', 'summary': [], 'encrypted_content': None, 'type': 'reasoning'})
    ]
    types = [item.get('type') for item in second_input if is_str_dict(item)]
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


async def test_expired_background_previous_response_id_auto_does_not_chain(allow_model_requests: None):
    """Past 5 minutes, `openai_previous_response_id='auto'` must not chain to the dropped response."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = with_history_digests(
        _history_with_empty_thinking(
            [
                _empty_thinking_part(),
                ToolCallPart(tool_name='lookup', args='{}', tool_call_id='call_1', id='fc_1', provider_name='openai'),
            ],
            completed_at=datetime.now(UTC) - timedelta(minutes=6),
        )
    )

    await model.request(
        history,
        OpenAIResponsesModelSettings(openai_background=True, openai_previous_response_id='auto'),
        ModelRequestParameters(),
    )

    sent = get_mock_responses_kwargs(mock_client)[0]
    assert 'previous_response_id' not in sent
    assert _reasoning_inputs(sent['input']) == snapshot([])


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
    function_calls = [item for item in sent_input if is_str_dict(item) and item.get('type') == 'function_call']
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


async def test_non_background_empty_reasoning_not_replayed(allow_model_requests: None):
    """A response not marked `background`: the empty item is dropped at mapping and not replayed."""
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
    assert [t for item in sent_input if is_str_dict(item) and (t := item.get('type'))] == snapshot(
        [
            'function_call',
            'function_call_output',
        ]
    )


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
    assert _reasoning_inputs(replayed) == snapshot(
        [{'id': 'rs_1', 'summary': [], 'encrypted_content': None, 'type': 'reasoning'}]
    )


async def test_expired_background_replay_after_json_round_trip(allow_model_requests: None):
    """A JSON round-tripped expired history gives the same no-ID follow-up as the direct one."""
    mock_client = MockOpenAIResponses.create_mock([response_message([]), response_message([])])
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            TextPart(content='done', id='msg_1', provider_name='openai'),
        ],
        completed_at=datetime.now(UTC) - timedelta(minutes=6),
    )
    settings = OpenAIResponsesModelSettings(openai_background=True)

    await model.request(history, settings, ModelRequestParameters())
    round_tripped = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(history))
    await model.request(round_tripped, settings, ModelRequestParameters())

    direct, replayed = (kwargs['input'] for kwargs in get_mock_responses_kwargs(mock_client))
    assert replayed == direct
    assert _reasoning_inputs(replayed) == snapshot([])


async def test_expired_background_web_search_and_code_dropped_when_send_item_ids_false(allow_model_requests: None):
    """Expired with `openai_send_reasoning_ids=False`: web search and code calls are not sent at all."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            NativeToolCallPart(
                tool_name='web_search',
                args={'type': 'search', 'query': 'quito'},
                tool_call_id='ws_1',
                id='ws_1',
                provider_name='openai',
            ),
            NativeToolCallPart(
                tool_name='code_execution',
                args={'container_id': 'cntr_1', 'code': 'print(1)'},
                tool_call_id='ci_1',
                id='ci_1',
                provider_name='openai',
            ),
        ],
        completed_at=datetime.now(UTC) - timedelta(minutes=6),
    )

    await model.request(
        history,
        OpenAIResponsesModelSettings(openai_background=True, openai_send_reasoning_ids=False),
        ModelRequestParameters(),
    )

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    sent_types = [item.get('type') for item in _input_dicts(sent_input)]
    assert 'web_search_call' not in sent_types
    assert 'code_interpreter_call' not in sent_types
    assert 'function_call' not in sent_types


async def test_expired_background_other_native_kinds_dropped(allow_model_requests: None):
    """Past 5 minutes, file search, image generation and MCP calls are dropped, not replayed by ID."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            NativeToolCallPart(
                tool_name='file_search',
                args={'type': 'file_search', 'queries': ['quito']},
                tool_call_id='fs_1',
                id='fs_1',
                provider_name='openai',
            ),
            NativeToolCallPart(
                tool_name='image_generation',
                args={'type': 'image_generation'},
                tool_call_id='ig_1',
                id='ig_1',
                provider_name='openai',
            ),
            NativeToolCallPart(
                tool_name='mcp_server',
                args={'type': 'mcp_call'},
                tool_call_id='mcp_1',
                id='mcp_1',
                provider_name='openai',
            ),
        ],
        completed_at=datetime.now(UTC) - timedelta(minutes=6),
    )

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    sent_types = [item.get('type') for item in _input_dicts(sent_input)]
    assert 'file_search_call' not in sent_types
    assert 'image_generation_call' not in sent_types
    assert 'mcp_call' not in sent_types
    assert _reasoning_inputs(sent_input) == snapshot([])


async def test_expired_background_store_true_same_cutoff(allow_model_requests: None):
    """`openai_store=True` gets the same 5-minute cutoff: history does not record the setting."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            NativeToolCallPart(
                tool_name='web_search',
                args={'type': 'search', 'query': 'quito'},
                tool_call_id='ws_1',
                id='ws_1',
                provider_name='openai',
            ),
        ],
        completed_at=datetime.now(UTC) - timedelta(minutes=6),
    )

    await model.request(
        history,
        OpenAIResponsesModelSettings(openai_background=True, openai_store=True),
        ModelRequestParameters(),
    )

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == snapshot([])
    web_search_items = [item for item in _input_dicts(sent_input) if item.get('type') == 'web_search_call']
    assert web_search_items == snapshot(
        [{'action': {'type': 'search', 'query': 'quito'}, 'status': 'completed', 'type': 'web_search_call'}]
    )


async def test_bogus_completed_at_string_counts_as_past_the_limit(allow_model_requests: None):
    """An unparsable `completed_at` string counts as missing: the response replays as expired."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    call, tool_return = _tool_call_and_return()
    history = _history_with_empty_thinking([_empty_thinking_part(), call], completed_at='not-a-date')
    history.insert(2, tool_return)

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == snapshot([])
    assert all(item.get('id') is None for item in _input_dicts(sent_input))


def _tool_call_and_return() -> tuple[ToolCallPart, ModelRequest]:
    return (
        ToolCallPart(tool_name='lookup', args='{}', tool_call_id='call_1', id='fc_1', provider_name='openai'),
        ModelRequest(parts=[ToolReturnPart(tool_name='lookup', content='ok', tool_call_id='call_1')]),
    )


async def test_expired_background_reasoning_sent_without_item_ids(allow_model_requests: None):
    """Past 5 minutes: the whole response replays without item IDs and without the reasoning."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    call, tool_return = _tool_call_and_return()
    history = _history_with_empty_thinking(
        [_empty_thinking_part(), call, TextPart(content='done', id='msg_1', provider_name='openai')],
        completed_at=datetime.now(UTC) - timedelta(minutes=6),
    )
    history.insert(2, tool_return)

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == snapshot([])
    assert sent_input == snapshot(
        [
            {'role': 'user', 'content': 'q'},
            {'name': 'lookup', 'arguments': '{}', 'call_id': 'call_1', 'type': 'function_call'},
            {'role': 'assistant', 'content': 'done'},
            {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'ok'},
            {'role': 'user', 'content': 'again'},
        ]
    )


async def test_background_reasoning_completed_at_string_form(allow_model_requests: None):
    """`completed_at` as an ISO string (the JSON round-trip form) drives the same 5-minute cut."""
    mock_client = MockOpenAIResponses.create_mock([response_message([]), response_message([])])
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    call, tool_return = _tool_call_and_return()
    settings = OpenAIResponsesModelSettings(openai_background=True)

    recent_string = _history_with_empty_thinking(
        [_empty_thinking_part(), call], completed_at=datetime.now(UTC).isoformat()
    )
    recent_string.append(tool_return)
    await model.request(recent_string, settings, ModelRequestParameters())

    old_string = _history_with_empty_thinking(
        [_empty_thinking_part(), call], completed_at=(datetime.now(UTC) - timedelta(minutes=6)).isoformat()
    )
    old_string.append(tool_return)
    await model.request(old_string, settings, ModelRequestParameters())

    recent_input, old_input = (kwargs['input'] for kwargs in get_mock_responses_kwargs(mock_client))
    assert _reasoning_inputs(recent_input) == snapshot(
        [{'id': 'rs_1', 'summary': [], 'encrypted_content': None, 'type': 'reasoning'}]
    )
    assert _reasoning_inputs(old_input) == snapshot([])


async def test_expired_background_reasoning_missing_completed_at(allow_model_requests: None):
    """No `completed_at` recorded: treated as expired, so no reasoning item is sent."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    call, tool_return = _tool_call_and_return()
    history = _history_with_empty_thinking([_empty_thinking_part(), call], completed_at=None)
    history.append(tool_return)

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == snapshot([])
    function_calls = [item for item in sent_input if is_str_dict(item) and item.get('type') == 'function_call']
    assert function_calls == snapshot(
        [{'name': 'lookup', 'arguments': '{}', 'call_id': 'call_1', 'type': 'function_call'}]
    )


async def test_pre_fix_background_history_without_thinking_part(allow_model_requests: None):
    """A history saved before empty items were kept: reasoning tokens spent, but no thinking part.

    It is sent exactly as before, function call by ID: a background response can report
    reasoning tokens without holding a reasoning item, so this history is not repaired.
    """
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    call, tool_return = _tool_call_and_return()
    history = _history_with_empty_thinking(
        [call], completed_at=None, usage=RequestUsage(details={'reasoning_tokens': 120})
    )
    history.append(tool_return)

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    calls = [i for i in sent_input if is_str_dict(i) and i.get('type') == 'function_call']
    assert calls == snapshot(
        [{'name': 'lookup', 'arguments': '{}', 'call_id': 'call_1', 'type': 'function_call', 'id': 'fc_1'}]
    )


async def test_background_without_reasoning_unchanged(allow_model_requests: None):
    """A background response that never reasoned replays unchanged, IDs included."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [TextPart(content='done', id='msg_1', provider_name='openai')],
        completed_at=None,
        usage=RequestUsage(details={'reasoning_tokens': 0}),
    )

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert sent_input == snapshot(
        [
            {'role': 'user', 'content': 'q'},
            {
                'role': 'assistant',
                'id': 'msg_1',
                'content': [{'text': 'done', 'type': 'output_text', 'annotations': []}],
                'type': 'message',
                'status': 'completed',
            },
            {'role': 'user', 'content': 'again'},
        ]
    )


async def test_expired_background_web_search_sent_without_id(allow_model_requests: None):
    """Past 5 minutes, a web search call is sent without its ID rather than dropped."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            NativeToolCallPart(
                tool_name='web_search',
                args={'type': 'search', 'query': 'Quito population'},
                tool_call_id='ws_1',
                id='ws_1',
                provider_name='openai',
            ),
            NativeToolReturnPart(
                tool_name='web_search',
                tool_call_id='ws_1',
                content={'status': 'completed'},
                provider_name='openai',
            ),
        ],
        completed_at=datetime.now(UTC) - timedelta(minutes=6),
    )

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == snapshot([])
    web_search_items = [i for i in sent_input if is_str_dict(i) and i.get('type') == 'web_search_call']
    assert web_search_items == snapshot(
        [{'action': {'type': 'search', 'query': 'Quito population'}, 'status': 'completed', 'type': 'web_search_call'}]
    )


async def test_expired_background_web_search_without_return_sent_without_id(allow_model_requests: None):
    """Past 5 minutes with no recorded return, a web search call keeps the default completed status."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            NativeToolCallPart(
                tool_name='web_search',
                args={'type': 'search', 'query': 'Quito population'},
                tool_call_id='ws_1',
                id='ws_1',
                provider_name='openai',
            ),
        ],
        completed_at=datetime.now(UTC) - timedelta(minutes=6),
    )

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == snapshot([])
    web_search_items = [i for i in sent_input if is_str_dict(i) and i.get('type') == 'web_search_call']
    assert web_search_items == snapshot(
        [{'action': {'type': 'search', 'query': 'Quito population'}, 'status': 'completed', 'type': 'web_search_call'}]
    )


async def test_expired_code_interpreter_sent_as_function_call(allow_model_requests: None):
    """Past 5 minutes, a code interpreter call replays as a function call plus its output."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            NativeToolCallPart(
                tool_name='code_execution',
                args={'container_id': 'cntr_1', 'code': 'print(1)'},
                tool_call_id='ci_1',
                id='ci_1',
                provider_name='openai',
            ),
            NativeToolReturnPart(
                tool_name='code_execution',
                tool_call_id='ci_1',
                content={'status': 'completed', 'logs': ['1']},
                provider_name='openai',
            ),
        ],
        completed_at=datetime.now(UTC) - timedelta(minutes=6),
    )

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == snapshot([])
    assert [i for i in sent_input if is_str_dict(i) and i.get('type') == 'code_interpreter_call'] == []
    calls = [i for i in sent_input if is_str_dict(i) and i.get('type') == 'function_call']
    outputs = [i for i in sent_input if is_str_dict(i) and i.get('type') == 'function_call_output']
    assert (calls, outputs) == snapshot(
        (
            [
                {
                    'name': 'code_execution',
                    'arguments': '{"code":"print(1)"}',
                    'call_id': 'ci_1',
                    'type': 'function_call',
                }
            ],
            [{'type': 'function_call_output', 'call_id': 'ci_1', 'output': '{"status":"completed"}'}],
        )
    )


async def test_non_openai_provider_does_not_keep_empty_background_reasoning(allow_model_requests: None):
    """The provider gate: an Azure model's background response drops the empty item."""
    completed = _background_completed([_empty_background_reasoning_item(), _function_call_item('fc_1', '{}')])
    producer_client = MockOpenAIResponses.create_mock(completed)
    producer = OpenAIResponsesModel(
        'gpt-5.6-sol', provider=AzureProvider(openai_client=cast(AsyncAzureOpenAI, producer_client))
    )

    response = await producer.request(
        [ModelRequest(parts=[UserPromptPart(content='q')])],
        OpenAIResponsesModelSettings(openai_background=True),
        ModelRequestParameters(),
    )
    assert [type(part).__name__ for part in response.parts] == ['ToolCallPart']

    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel(
        'gpt-5.6-sol', provider=AzureProvider(openai_client=cast(AsyncAzureOpenAI, mock_client))
    )
    call, tool_return = _tool_call_and_return()
    history = _history_with_empty_thinking([_empty_thinking_part(), call])
    history.append(tool_return)

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == snapshot([])


async def test_stream_fallback_retrieve_keeps_empty_background_reasoning(allow_model_requests: None):
    """The non-streamed retrieve fallback keeps the empty item through the shared mapping."""
    initial_response = ModelResponse(
        parts=[],
        model_name='gpt-5.6-sol',
        provider_name='openai',
        provider_response_id='resp_bg_123',
        state='suspended',
        provider_details={'background': True},
    )
    retrieved = _background_completed([_empty_background_reasoning_item(), _function_call_item('fc_1', '{}')])
    retrieved.id = 'resp_bg_123'
    mock_client = MockOpenAIResponses.create_mock([], retrieve_responses=[retrieved])
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))

    async with model.request_stream(
        messages=[
            ModelRequest(parts=[UserPromptPart(content='test')]),
            initial_response,
        ],
        model_settings=OpenAIResponsesModelSettings(openai_background=True),
        model_request_parameters=ModelRequestParameters(),
    ) as request_stream:
        streamed_response = request_stream.get()

    assert streamed_response.parts[0] == ThinkingPart(content='', id='rs_1', provider_name='openai')
    assert (
        streamed_response.provider_details is not None
        and streamed_response.provider_details.get('completed_at') is not None
    )


async def test_expired_web_search_with_recorded_results_sends_results(allow_model_requests: None):
    """Past 5 minutes with recorded results: recorded results win over the bare call form."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            NativeToolCallPart(
                tool_name='web_search',
                args={'type': 'search', 'query': 'quito', 'queries': ['quito']},
                tool_call_id='ws_1',
                id='ws_1',
                provider_name='openai',
            ),
            NativeToolReturnPart(
                tool_name='web_search',
                tool_call_id='ws_1',
                content={
                    'status': 'completed',
                    'results': [
                        {
                            'type': 'text_result',
                            'url': 'https://example.com',
                            'title': 'Dummy',
                            'snippet': 'Quito has 2.7M people',
                        }
                    ],
                },
                provider_name='openai',
            ),
        ],
        completed_at=datetime.now(UTC) - timedelta(minutes=6),
    )

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == snapshot([])
    assert [i for i in sent_input if is_str_dict(i) and i.get('type') == 'web_search_call'] == []
    outputs = [i for i in sent_input if is_str_dict(i) and i.get('type') == 'function_call_output']
    assert outputs == snapshot(
        [
            {
                'type': 'function_call_output',
                'call_id': 'ws_1',
                'output': '[{"type":"text_result","url":"https://example.com","title":"Dummy","snippet":"Quito has 2.7M people"}]',
            }
        ]
    )


async def test_expired_background_from_other_endpoint_sends_only_text(allow_model_requests: None):
    """Past 5 minutes from another endpoint: no search or code call is sent, only text."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            NativeToolCallPart(
                tool_name='web_search',
                args={'type': 'search', 'query': 'quito'},
                tool_call_id='ws_1',
                id='ws_1',
                provider_name='openai',
            ),
            NativeToolCallPart(
                tool_name='code_execution',
                args={'container_id': 'cntr_1', 'code': 'print(1)'},
                tool_call_id='ci_1',
                id='ci_1',
                provider_name='openai',
            ),
            NativeToolReturnPart(
                tool_name='code_execution',
                tool_call_id='ci_1',
                content={'status': 'completed', 'logs': ['1']},
                provider_name='openai',
            ),
            TextPart(content='done', id='msg_1', provider_name='openai'),
        ],
        completed_at=datetime.now(UTC) - timedelta(minutes=6),
        provider_url='https://proxy.example/v1/',
    )

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == snapshot([])
    types = [i.get('type') for i in sent_input if is_str_dict(i)]
    assert 'web_search_call' not in types
    assert 'function_call' not in types
    assert {'role': 'assistant', 'content': 'done'} in sent_input


async def test_signed_empty_reasoning_not_sent_by_id_at_any_age(allow_model_requests: None):
    """A signed empty part whose signature the receiving model cannot use is left out, at any age.

    A streamed background response can hold such a part; sending it by ID with no encrypted
    content is rejected once OpenAI has dropped the response, so it is left out instead.
    """
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel(
        'custom-model',
        provider=OpenAIProvider(openai_client=mock_client),
        profile=OpenAIModelProfile(openai_supports_encrypted_reasoning_content=False),
    )
    history = _history_with_empty_thinking(
        [
            ThinkingPart(content='', id='rs_1', signature='sig123', provider_name='openai'),
            TextPart(content='done', id='msg_1', provider_name='openai'),
        ]
    )

    await model.request(
        history,
        OpenAIResponsesModelSettings(openai_background=True, openai_send_reasoning_ids=True),
        ModelRequestParameters(),
    )

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == snapshot([])


async def test_expired_failed_web_search_keeps_failed_status(allow_model_requests: None):
    """Past 5 minutes, a failed web search goes back with its recorded `failed` status, without its ID."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            NativeToolCallPart(
                tool_name='web_search',
                args={'type': 'search', 'query': 'quito'},
                tool_call_id='ws_1',
                id='ws_1',
                provider_name='openai',
            ),
            NativeToolReturnPart(
                tool_name='web_search',
                tool_call_id='ws_1',
                content={'status': 'failed'},
                provider_name='openai',
            ),
        ],
        completed_at=datetime.now(UTC) - timedelta(minutes=6),
    )

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    web_search_items = [i for i in sent_input if is_str_dict(i) and i.get('type') == 'web_search_call']
    assert web_search_items == snapshot(
        [{'action': {'type': 'search', 'query': 'quito'}, 'status': 'failed', 'type': 'web_search_call'}]
    )


async def test_expired_web_search_with_unknown_recorded_status_defaults_completed(allow_model_requests: None):
    """Past 5 minutes, a recorded status outside the web search statuses is not sent back."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            NativeToolCallPart(
                tool_name='web_search',
                args={'type': 'search', 'query': 'quito'},
                tool_call_id='ws_1',
                id='ws_1',
                provider_name='openai',
            ),
            NativeToolReturnPart(
                tool_name='web_search',
                tool_call_id='ws_1',
                content={'status': 'bogus'},
                provider_name='openai',
            ),
        ],
        completed_at=datetime.now(UTC) - timedelta(minutes=6),
    )

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    web_search_items = [i for i in sent_input if is_str_dict(i) and i.get('type') == 'web_search_call']
    assert web_search_items == snapshot(
        [{'action': {'type': 'search', 'query': 'quito'}, 'status': 'completed', 'type': 'web_search_call'}]
    )


async def test_young_web_search_with_unknown_recorded_status_keeps_default(allow_model_requests: None):
    """Young replay, bogus recorded status: the web search item keeps its mapped default status."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            NativeToolCallPart(
                tool_name='web_search',
                args={'type': 'search', 'query': 'quito'},
                tool_call_id='ws_1',
                id='ws_1',
                provider_name='openai',
            ),
            NativeToolReturnPart(
                tool_name='web_search', tool_call_id='ws_1', content={'status': 'bogus'}, provider_name='openai'
            ),
        ]
    )

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    web_search_items = [item for item in _input_dicts(sent_input) if item.get('type') == 'web_search_call']
    assert [item.get('status') for item in web_search_items] == ['completed']


async def test_young_code_interpreter_with_unknown_recorded_status_keeps_default(allow_model_requests: None):
    """Young replay, bogus recorded status: the code interpreter item keeps its mapped default status."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            NativeToolCallPart(
                tool_name='code_execution',
                args={'container_id': 'cntr_1', 'code': 'print(1)'},
                tool_call_id='ci_1',
                id='ci_1',
                provider_name='openai',
            ),
            NativeToolReturnPart(
                tool_name='code_execution', tool_call_id='ci_1', content={'status': 'bogus'}, provider_name='openai'
            ),
        ]
    )

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    code_items = [item for item in _input_dicts(sent_input) if item.get('type') == 'code_interpreter_call']
    assert [item.get('status') for item in code_items] == ['completed']


async def test_young_file_search_with_unknown_recorded_status_keeps_default(allow_model_requests: None):
    """Young replay, bogus recorded status: the file search item keeps its mapped default status."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    history = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            NativeToolCallPart(
                tool_name='file_search',
                args={'type': 'file_search', 'queries': ['quito']},
                tool_call_id='fs_1',
                id='fs_1',
                provider_name='openai',
            ),
            NativeToolReturnPart(
                tool_name='file_search', tool_call_id='fs_1', content={'status': 'bogus'}, provider_name='openai'
            ),
        ]
    )

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    file_items = [item for item in _input_dicts(sent_input) if item.get('type') == 'file_search_call']
    assert [item.get('status') for item in file_items] == ['completed']


async def test_mixed_summary_and_empty_reasoning_expires_as_a_whole(allow_model_requests: None):
    """One response with a summarized and an empty reasoning item: expiry applies to the whole response.

    Past 5 minutes neither reasoning item goes back as reasoning: the summary travels as text
    and the function call without its ID. Under 5 minutes both go back by ID.
    """
    mock_client = MockOpenAIResponses.create_mock([response_message([]), response_message([])])
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    parts = [
        ThinkingPart(content='partial summary', id='rs_1', provider_name='openai'),
        _empty_thinking_part('rs_2'),
        ToolCallPart(tool_name='lookup', args='{}', tool_call_id='call_1', id='fc_1', provider_name='openai'),
    ]
    settings = OpenAIResponsesModelSettings(openai_background=True)

    young = _history_with_empty_thinking(parts)
    young.append(ModelRequest(parts=[ToolReturnPart(tool_name='lookup', content='ok', tool_call_id='call_1')]))
    await model.request(young, settings, ModelRequestParameters())

    expired = _history_with_empty_thinking(parts, completed_at=datetime.now(UTC) - timedelta(minutes=6))
    expired.append(ModelRequest(parts=[ToolReturnPart(tool_name='lookup', content='ok', tool_call_id='call_1')]))
    await model.request(expired, settings, ModelRequestParameters())

    young_input, expired_input = (kwargs['input'] for kwargs in get_mock_responses_kwargs(mock_client))
    assert _reasoning_inputs(young_input) == snapshot(
        [
            {
                'summary': [{'text': 'partial summary', 'type': 'summary_text'}],
                'encrypted_content': None,
                'type': 'reasoning',
                'id': 'rs_1',
            },
            {'id': 'rs_2', 'summary': [], 'encrypted_content': None, 'type': 'reasoning'},
        ]
    )
    assert _reasoning_inputs(expired_input) == snapshot([])
    assert {'role': 'assistant', 'content': '<think>\npartial summary\n</think>'} in expired_input


async def test_azure_client_under_openai_provider_does_not_keep_empty_background_reasoning(
    allow_model_requests: None,
):
    """An Azure client under `OpenAIProvider` is not OpenAI's API: the empty item is dropped."""
    completed = _background_completed([_empty_background_reasoning_item(), _function_call_item('fc_1', '{}')])
    mock_client = MockOpenAIResponses.create_mock(completed)
    azure_client = AsyncAzureOpenAI(
        api_key='not-used', api_version='2024-10-21', azure_endpoint='https://example.openai.azure.com'
    )
    setattr(azure_client, 'responses', mock_client.responses)
    producer = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=azure_client))

    response = await producer.request(
        [ModelRequest(parts=[UserPromptPart(content='q')])],
        OpenAIResponsesModelSettings(openai_background=True),
        ModelRequestParameters(),
    )
    assert [type(part).__name__ for part in response.parts] == ['ToolCallPart']


async def test_expired_code_interpreter_status_from_return_part(allow_model_requests: None):
    """Past 5 minutes, the synthesized output carries the recorded status; no return part means completed."""
    mock_client = MockOpenAIResponses.create_mock([response_message([]), response_message([])])
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    settings = OpenAIResponsesModelSettings(openai_background=True)
    call = NativeToolCallPart(
        tool_name='code_execution',
        args={'container_id': 'cntr_1', 'code': 'print(1)'},
        tool_call_id='ci_1',
        id='ci_1',
        provider_name='openai',
    )

    failed = _history_with_empty_thinking(
        [
            _empty_thinking_part(),
            call,
            NativeToolReturnPart(
                tool_name='code_execution',
                tool_call_id='ci_1',
                content={'status': 'failed', 'logs': []},
                provider_name='openai',
            ),
        ],
        completed_at=datetime.now(UTC) - timedelta(minutes=6),
    )
    await model.request(failed, settings, ModelRequestParameters())

    no_return = _history_with_empty_thinking(
        [_empty_thinking_part(), call], completed_at=datetime.now(UTC) - timedelta(minutes=6)
    )
    await model.request(no_return, settings, ModelRequestParameters())

    failed_input, no_return_input = (kwargs['input'] for kwargs in get_mock_responses_kwargs(mock_client))
    failed_outputs = [i for i in failed_input if is_str_dict(i) and i.get('type') == 'function_call_output']
    no_return_outputs = [i for i in no_return_input if is_str_dict(i) and i.get('type') == 'function_call_output']
    assert failed_outputs == snapshot(
        [{'type': 'function_call_output', 'call_id': 'ci_1', 'output': '{"status":"failed"}'}]
    )
    assert no_return_outputs == snapshot(
        [{'type': 'function_call_output', 'call_id': 'ci_1', 'output': '{"status":"completed"}'}]
    )


@pytest.mark.vcr()
async def test_background_expired_web_search_and_code_interpreter_vcr(
    allow_model_requests: None,
    openai_api_key: str,
    vcr: Cassette,
    request_capture: RequestCapture,
    monkeypatch: pytest.MonkeyPatch,
):
    """Live past-the-limit follow-up (https://github.com/pydantic/pydantic-ai/issues/15815): web search and code interpreter in one background response.

    The recorded first response holds both native calls; the follow-up, moved past 5 minutes,
    sends no reasoning item and no item IDs: web search as a bare call (or its recorded results
    as a function call), code interpreter as a function call with its status.
    """
    model = OpenAIResponsesModel(
        'gpt-6.2-sol', provider=OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
    )
    agent = Agent(
        model=model,
        capabilities=[NativeTool(CodeExecutionTool())],
        model_settings=OpenAIResponsesModelSettings(
            openai_background=True,
            openai_reasoning_effort='high',
            openai_native_tools=[{'type': 'web_search'}],
        ),
    )
    _, sleep = _tracking_sleep(real_sleep=vcr.record_mode != RecordMode.NONE)
    with Agent.using_sleep(sleep):
        first = await agent.run(
            'Search the web for the current population of Quito, then use the python tool to '
            'multiply that population by 3. Think carefully about both steps. Answer with the product only.'
        )

    first_response = first.all_messages()[1]
    assert isinstance(first_response, ModelResponse)
    native_kinds = {part.tool_name for part in first_response.parts if isinstance(part, NativeToolCallPart)}
    assert native_kinds == snapshot({'web_search', 'code_execution'})
    empty_thinking = [
        part
        for part in first_response.parts
        if isinstance(part, ThinkingPart) and part.id and not part.content and not part.signature
    ]
    assert len(empty_thinking) == 1

    # Move the clock past the limit instead of waiting, reading the completion time from the
    # recorded response itself.
    completed_at = (first_response.provider_details or {})['completed_at']
    monkeypatch.setattr(
        'pydantic_ai.models.openai._responses_model._now_utc', lambda: completed_at + timedelta(minutes=6)
    )
    with Agent.using_sleep(sleep):
        await agent.run('again', message_history=first.all_messages())

    bodies = request_capture.bodies('/responses')
    assert len(bodies) == 2
    follow_up_input = bodies[1]['input']
    assert isinstance(follow_up_input, list)
    assert _reasoning_inputs(follow_up_input) == snapshot([])
    input_items = _input_dicts(follow_up_input)
    types = [item.get('type') for item in input_items]
    assert 'code_interpreter_call' not in types
    assert all(item.get('id') is None for item in input_items)
    code_calls = [
        item for item in input_items if item.get('type') == 'function_call' and item.get('name') == 'code_execution'
    ]
    assert len(code_calls) == 1
    code_outputs = [
        item
        for item in input_items
        if item.get('type') == 'function_call_output' and item.get('call_id') == code_calls[0].get('call_id')
    ]
    assert len(code_outputs) == 1
    code_output = code_outputs[0].get('output')
    assert isinstance(code_output, str) and json.loads(code_output) == {'status': 'completed'}
    bare_web_search = [item for item in input_items if item.get('type') == 'web_search_call']
    web_search_results = [
        item for item in input_items if item.get('type') == 'function_call' and item.get('name') == 'web_search'
    ]
    assert bare_web_search or web_search_results
    assert all('id' not in item for item in bare_web_search)


async def test_timing_parts_do_not_trigger_expiry(allow_model_requests: None):
    """Timing items are not empty reasoning: a summarized response with one replays by ID at any age."""
    mock_client = MockOpenAIResponses.create_mock([response_message([]), response_message([])])
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    parts = [
        ThinkingPart(content='partial summary', id='rs_1', provider_name='openai'),
        ThinkingPart(
            content='',
            id='timing_1',
            provider_name='openai',
            provider_details={'timing_item': {'id': 'timing_1', 'type': 'reasoning_deadline'}},
        ),
        ToolCallPart(tool_name='lookup', args='{}', tool_call_id='call_1', id='fc_1', provider_name='openai'),
    ]
    settings = OpenAIResponsesModelSettings(openai_background=True, openai_reasoning_deadline='24h')

    young = _history_with_empty_thinking(parts)
    young.append(ModelRequest(parts=[ToolReturnPart(tool_name='lookup', content='ok', tool_call_id='call_1')]))
    await model.request(young, settings, ModelRequestParameters())

    expired = _history_with_empty_thinking(parts, completed_at=datetime.now(UTC) - timedelta(minutes=6))
    expired.append(ModelRequest(parts=[ToolReturnPart(tool_name='lookup', content='ok', tool_call_id='call_1')]))
    await model.request(expired, settings, ModelRequestParameters())

    young_input, expired_input = (kwargs['input'] for kwargs in get_mock_responses_kwargs(mock_client))
    assert expired_input == young_input
    assert _reasoning_inputs(expired_input) == snapshot(
        [
            {
                'summary': [{'text': 'partial summary', 'type': 'summary_text'}],
                'encrypted_content': None,
                'type': 'reasoning',
                'id': 'rs_1',
            }
        ]
    )


async def test_naive_completed_at_counts_as_past_the_limit(allow_model_requests: None):
    """A `completed_at` without a timezone counts as missing, so the response replays without IDs."""
    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-5.6-sol', provider=OpenAIProvider(openai_client=mock_client))
    call, tool_return = _tool_call_and_return()
    history = _history_with_empty_thinking([_empty_thinking_part(), call], completed_at=datetime(2026, 12, 21, 19, 0))
    history.append(tool_return)

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == snapshot([])


async def test_background_items_expire_flag_off_drops_empty_reasoning(allow_model_requests: None):
    """With the flag off, the empty item is dropped at mapping and the call replays by ID."""
    completed = _background_completed([_empty_background_reasoning_item(), _function_call_item('fc_1', '{}')])
    producer_client = MockOpenAIResponses.create_mock(completed)
    producer = OpenAIResponsesModel(
        'gpt-5.6-sol',
        provider=OpenAIProvider(openai_client=producer_client),
        profile=OpenAIModelProfile(openai_responses_background_items_expire=False),
    )

    response = await producer.request(
        [ModelRequest(parts=[UserPromptPart(content='q')])],
        OpenAIResponsesModelSettings(openai_background=True),
        ModelRequestParameters(),
    )
    assert [type(part).__name__ for part in response.parts] == ['ToolCallPart']

    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel(
        'gpt-5.6-sol',
        provider=OpenAIProvider(openai_client=mock_client),
        profile=OpenAIModelProfile(openai_responses_background_items_expire=False),
    )
    call, tool_return = _tool_call_and_return()
    history = _history_with_empty_thinking([_empty_thinking_part(), call])
    history.append(tool_return)

    await model.request(history, OpenAIResponsesModelSettings(openai_background=True), ModelRequestParameters())

    sent_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert _reasoning_inputs(sent_input) == snapshot([])
    calls = [i for i in sent_input if is_str_dict(i) and i.get('type') == 'function_call']
    assert calls == snapshot(
        [{'name': 'lookup', 'arguments': '{}', 'call_id': 'call_1', 'type': 'function_call', 'id': 'fc_1'}]
    )
