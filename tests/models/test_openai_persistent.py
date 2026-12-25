"""Persistent reasoning on OpenAI Responses: `openai_reasoning_deadline`, the hosted clock and timing item replay.

The tests marked `vcr` record GPT-6.3 Astra. The others are mocked: they pin the item shapes from
https://developers.openai.com/api/docs/guides/persistent-reasoning and the paths a recording can't reach, such as expiry
and the refused settings.
"""

from __future__ import annotations as _annotations

import asyncio
from typing import cast

import pytest
from cassetter import Cassette, RecordMode
from inline_snapshot import snapshot
from pydantic import BaseModel, Field

from pydantic_ai import (
    Agent,
    ModelHTTPError,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    OutputTokenLimitExceeded,
    ReasoningDeadlineExceeded,
    TextPart,
    ThinkingPart,
    UserError,
    UserPromptPart,
    capture_run_messages,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models._continuation import merge_responses
from pydantic_ai.models.function import FunctionModel

from ..cassette_utils import request_json
from ..conftest import RequestCapture, try_import
from .conftest import json_objects
from .mock_openai import MockOpenAIResponses, get_mock_responses_kwargs, response_message, response_stream

with try_import() as imports_successful:
    from openai import AsyncOpenAI
    from openai._models import construct_type
    from openai.types import responses

    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')

TIMING: list[dict[str, str]] = [
    {'type': 'reasoning_deadline', 'id': 'rd', 'deadline': '2026-12-12T12:00:00Z', 'reason': 'activated'},
    {'type': 'current_time_reminder', 'id': 'ctr', 'current_time': '2026-12-11T12:00:00Z'},
    {'type': 'clock_call', 'id': 'cc', 'call_id': 'call'},
    {'type': 'clock_call_output', 'id': 'cco', 'call_id': 'call', 'output': '2026-12-11T12:01:00Z'},
]
REASONING: dict[str, object] = {'type': 'reasoning', 'id': 'rs', 'summary': [], 'encrypted_content': 'sealed'}
TIMING_TYPES = {item['type'] for item in TIMING}
DEADLINE: OpenAIResponsesModelSettings = {'openai_reasoning_deadline': '24h'}
START = ModelRequest(parts=[UserPromptPart('start')])
FOLLOW = ModelRequest(parts=[UserPromptPart('continue')])


class ClockReading(BaseModel):
    utc_time: str = Field(description='The current UTC time as HH:MM:SS.')


def _output() -> list[responses.ResponseOutputItem]:
    # `ResponseOutputItem` is an annotated union, which `construct_type` returns as `object`.
    return [
        cast(responses.ResponseOutputItem, construct_type(type_=responses.ResponseOutputItem, value=data))
        for data in [REASONING, *TIMING]
    ]


def _answer(text: str) -> responses.ResponseOutputMessage:
    return responses.ResponseOutputMessage(
        id='msg_1',
        content=[responses.ResponseOutputText(text=text, type='output_text', annotations=[])],
        role='assistant',
        status='completed',
        type='message',
    )


def _expired() -> responses.Response:
    response = response_message(_output())
    response.model = 'gpt-6.3-astra'
    response.status = 'incomplete'
    response.incomplete_details = responses.response.IncompleteDetails.model_construct(
        reason='reasoning_deadline_exceeded'
    )
    return response


def _model(client: AsyncOpenAI) -> OpenAIResponsesModel:
    return OpenAIResponsesModel('gpt-6.3-astra', provider=OpenAIProvider(openai_client=client))


async def _first_response(settings: OpenAIResponsesModelSettings = DEADLINE) -> ModelResponse:
    return await _model(MockOpenAIResponses.create_mock(_expired())).request(
        [START], settings, ModelRequestParameters()
    )


async def _replayed_input(
    history: list[ModelMessage], settings: OpenAIResponsesModelSettings
) -> list[dict[str, object]]:
    client = MockOpenAIResponses.create_mock(response_message([]))
    await _model(client).request(history, settings, ModelRequestParameters())
    return get_mock_responses_kwargs(client)[0]['input']


@pytest.mark.parametrize('stream', [False, True])
async def test_persistent_reasoning_request(allow_model_requests: None, stream: bool):
    """The deadline replaces unified `thinking` effort, adds the clock, and maps timing items and expiry."""
    response = _expired()
    if stream:
        events: list[responses.ResponseStreamEvent] = []
        for item in response.output:
            events.append(
                responses.ResponseOutputItemAddedEvent.model_construct(type='response.output_item.added', item=item)
            )
            events.append(
                responses.ResponseOutputItemDoneEvent.model_construct(type='response.output_item.done', item=item)
            )
        events = response_stream(events)
        events[-1] = responses.ResponseIncompleteEvent.model_construct(
            type='response.incomplete', response=response, sequence_number=len(events)
        )
        client = MockOpenAIResponses.create_mock_stream(events)
    else:
        client = MockOpenAIResponses.create_mock(response)
    params = ModelRequestParameters(thinking='high')
    if stream:
        async with _model(client).request_stream([START], DEADLINE, params) as streamed:
            async for _ in streamed:
                pass
        result = streamed.get()
    else:
        result = await _model(client).request([START], DEADLINE, params)

    sent = get_mock_responses_kwargs(client)[0]
    assert sent['reasoning']['experimental'] == {'persistent': {'deadline': '24h'}}
    assert 'effort' not in sent['reasoning']
    assert sent['tools'] == [{'type': 'clock'}]
    assert result.finish_reason == 'length'
    assert (result.provider_details or {})['finish_reason'] == 'reasoning_deadline_exceeded'
    timing = result.parts[1:]
    assert [type(p) for p in timing] == [ThinkingPart, ThinkingPart, NativeToolCallPart, NativeToolReturnPart]
    assert [(p.provider_details or {})['timing_item'] for p in timing] == TIMING


async def test_persistent_reasoning_stateless_replay(allow_model_requests: None):
    """Without a stored response, signed reasoning and timing items go back in order."""
    result = await _first_response()
    sent = await _replayed_input([START, result, FOLLOW], DEADLINE | {'openai_store': False})
    assert sent[1] == {'type': 'reasoning', 'id': 'rs', 'summary': [], 'encrypted_content': 'sealed'}
    assert sent[2:6] == TIMING


async def test_persistent_reasoning_stored_continuation(allow_model_requests: None):
    """Continuing a stored response sends only the new input."""
    result = await _first_response(DEADLINE | {'openai_store': True, 'openai_previous_response_id': 'auto'})
    client = MockOpenAIResponses.create_mock(response_message([]))
    await _model(client).request(
        [START, result, FOLLOW], DEADLINE | {'openai_previous_response_id': 'auto'}, ModelRequestParameters()
    )
    sent = get_mock_responses_kwargs(client)[0]
    assert sent['previous_response_id'] == result.provider_response_id
    assert sent['input'] == [{'role': 'user', 'content': 'continue'}]


async def test_timing_items_not_replayed_without_deadline(allow_model_requests: None):
    """A request without the deadline drops the timing items, so the model doesn't see a stale clock."""
    result = await _first_response()
    sent = await _replayed_input([START, result, FOLLOW], OpenAIResponsesModelSettings())
    assert all(item.get('type') not in TIMING_TYPES for item in sent)


async def test_persistent_reasoning_background(allow_model_requests: None):
    """Timing items of a background turn survive its suspension and retrieval, and replay afterwards."""
    queued = response_message([])
    queued.status = 'queued'
    queued.background = True
    done = response_message(_output())
    done.background = True
    client = MockOpenAIResponses.create_mock(queued, retrieve_responses=[done])
    model = _model(client)
    settings = DEADLINE | {'openai_background': True}

    suspended = await model.request([START], settings, ModelRequestParameters())
    assert suspended.state == 'suspended'
    resumed = await model.request(
        [START, suspended], settings | {'openai_previous_response_id': 'auto'}, ModelRequestParameters()
    )
    merged = merge_responses(suspended, resumed)

    sent = await _replayed_input([START, merged, FOLLOW], DEADLINE | {'openai_store': False})
    assert [item for item in sent if item.get('type') in TIMING_TYPES] == TIMING


async def test_persistent_reasoning_overrides_unified_thinking(allow_model_requests: None):
    """An agent-level deadline beats a run's unified `thinking`, with a warning, and no effort is sent."""
    client = MockOpenAIResponses.create_mock(response_message([_answer('ok')]))
    agent = Agent(_model(client), model_settings=DEADLINE)
    with pytest.warns(UserWarning, match='`openai_reasoning_deadline` from .* takes precedence over `thinking=.high.`'):
        await agent.run('start', model_settings={'thinking': 'high'})
    reasoning = get_mock_responses_kwargs(client)[0]['reasoning']
    assert reasoning['experimental'] == {'persistent': {'deadline': '24h'}}
    assert 'effort' not in reasoning


@pytest.mark.parametrize('output_type', [str, str | None])
async def test_persistent_reasoning_expiry_in_agent_run(allow_model_requests: None, output_type: type[str | None]):
    """`Agent.run` stops at an expired turn with no output, and keeps the expired response in the run's messages."""
    client = MockOpenAIResponses.create_mock(_expired())
    agent = Agent(_model(client), output_type=output_type, model_settings=DEADLINE)
    with (
        capture_run_messages() as messages,
        pytest.raises(ReasoningDeadlineExceeded, match='reasoning deadline passed') as exc_info,
    ):
        await agent.run('start')
    assert isinstance(exc_info.value, OutputTokenLimitExceeded)
    assert 'max_tokens' not in str(exc_info.value)
    assert len(get_mock_responses_kwargs(client)) == 1
    expired = messages[1]
    assert isinstance(expired, ModelResponse)
    assert expired.finish_reason == 'length'
    assert (expired.provider_details or {})['finish_reason'] == 'reasoning_deadline_exceeded'
    assert _timing_items(messages[:2]) == TIMING


async def test_token_limit_after_native_tool_is_retried():
    """Only an expired deadline stops the run: a response `max_tokens` cut off after a native tool can still succeed."""
    cut_off = ModelResponse(
        parts=[
            NativeToolCallPart('web_search', {}, tool_call_id='call'),
            NativeToolReturnPart('web_search', 'found', tool_call_id='call'),
        ],
        finish_reason='length',
        provider_details={'finish_reason': 'max_output_tokens'},
    )
    replies = iter([cut_off, ModelResponse(parts=[TextPart('done')])])
    result = await Agent(FunctionModel(lambda messages, info: next(replies))).run('start')
    assert result.output == 'done'


async def test_persistent_reasoning_expiry_after_text(allow_model_requests: None):
    """Text from before the deadline is the run's output, as with any `'length'` response."""
    response = _expired()
    response.output.extend(response_message([_answer('partial')]).output)
    agent = Agent(_model(MockOpenAIResponses.create_mock(response)), model_settings=DEADLINE)
    result = await agent.run('start')
    assert (result.output, result.response.finish_reason) == ('partial', 'length')


@pytest.mark.parametrize(
    ('extra', 'match'),
    [
        ({'openai_reasoning_effort': 'low'}, 'openai_reasoning_effort'),
        ({'openai_send_reasoning_ids': False}, 'openai_send_reasoning_ids'),
    ],
)
async def test_persistent_reasoning_rejects(
    allow_model_requests: None, extra: OpenAIResponsesModelSettings, match: str
):
    """Settings the deadline would otherwise silently drop or break raise before the request is sent."""
    client = MockOpenAIResponses.create_mock(response_message([]))
    with pytest.raises(UserError, match=match):
        await _model(client).request([START], DEADLINE | extra, ModelRequestParameters())
    assert get_mock_responses_kwargs(client) == []


@pytest.mark.vcr
@pytest.mark.parametrize('stream', [False, True])
async def test_persistent_reasoning_live(allow_model_requests: None, openai_api_key: str, vcr: Cassette, stream: bool):
    """GPT-6.3 Astra with the hosted clock and a function tool, then a stateless continuation.

    With `openai_store=False`, every request replays the full history, so the second request of the first run
    and the continuation must send back each timing item in the order the API returned them.
    """
    model = OpenAIResponsesModel('gpt-6.3-astra', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(model, model_settings=DEADLINE | {'openai_store': False})

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return f'Sunny and 21C in {city}.'

    prompt = 'Check the clock, then call get_weather for Paris. Reply in one short sentence with the UTC time and the weather.'
    if stream:
        async with agent.run_stream(prompt) as streamed:
            await streamed.get_output()
        messages = streamed.all_messages()
    else:
        messages = (await agent.run(prompt)).all_messages()

    first_run = _timing_items(messages)
    assert {item['type'] for item in first_run} >= {'reasoning_deadline', 'clock_call', 'clock_call_output'}

    follow = await agent.run(
        'Check the clock again. How many seconds passed? One short sentence.', message_history=messages
    )
    assert follow.output

    bodies = [request_json(r) for r in vcr.requests]
    assert all(body['reasoning']['experimental'] == {'persistent': {'deadline': '24h'}} for body in bodies)
    assert all('effort' not in body['reasoning'] for body in bodies)
    assert all({'type': 'clock'} in body['tools'] for body in bodies)
    assert all(body['store'] is False for body in bodies)
    for body, history in [(bodies[1], messages[:2]), (bodies[-1], messages)]:
        assert [item for item in body['input'] if item.get('type') in TIMING_TYPES] == _timing_items(history)


@pytest.mark.vcr
async def test_persistent_reasoning_background_live(allow_model_requests: None, openai_api_key: str, vcr: Cassette):
    """A background persistent turn keeps its timing items through suspension and retrieval."""
    model = OpenAIResponsesModel('gpt-6.3-astra', provider=OpenAIProvider(api_key=openai_api_key))
    agent = Agent(model)

    async def sleep(delay: float) -> None:
        if vcr.record_mode != RecordMode.NONE:  # pragma: no cover
            await asyncio.sleep(delay)

    with Agent.using_sleep(sleep):
        result = await agent.run(
            'Check the clock, then reply with only the current UTC hour as two digits.',
            model_settings=DEADLINE | {'openai_background': True},
        )
    assert result.output == '21'
    assert [item['type'] for item in _timing_items(result.all_messages())] == [
        'reasoning_deadline',
        'current_time_reminder',
        'clock_call',
        'clock_call_output',
        'current_time_reminder',
    ]
    [body] = [request_json(r) for r in vcr.requests if r.method == 'POST']
    assert body['background'] is True
    assert body['reasoning']['experimental'] == {'persistent': {'deadline': '24h'}}
    assert {'type': 'clock'} in body['tools']


def _clock_agent(api_key: str, capture: RequestCapture) -> Agent[None, ClockReading]:
    provider = OpenAIProvider(api_key=api_key, http_client=capture.client)
    model = OpenAIResponsesModel('gpt-6.3-astra', provider=provider)
    agent = Agent(model, output_type=ClockReading, model_settings=DEADLINE | {'openai_store': False})

    # Without a function tool, `tool_choice='none'` is sent as `'required'`, which leaves the clock callable.
    @agent.tool_plain
    def get_weather(city: str) -> str:  # pragma: no cover
        return f'Sunny and 21C in {city}.'

    return agent


@pytest.mark.vcr
async def test_persistent_reasoning_restricted_tool_choice(
    allow_model_requests: None, openai_api_key: str, request_capture: RequestCapture
):
    """With the clock left out of `tool_choice`, the turn answers from the time in a `current_time_reminder`.

    `'none'` with a function tool and only tool output forces `final_result`, so the clock can't be called.
    """
    result = await _clock_agent(openai_api_key, request_capture).run(
        'Check the clock, then report the current UTC time.', model_settings={'tool_choice': 'none'}
    )

    body = request_capture.body('/v1/responses')
    assert body['tool_choice'] == {'type': 'function', 'name': 'final_result'}
    assert {'type': 'clock'} in json_objects(body['tools'])
    timing = _timing_items(result.all_messages())
    assert [item['type'] for item in timing] == ['reasoning_deadline', 'current_time_reminder']
    assert result.output.utc_time in str(timing[1]['current_time'])


@pytest.mark.vcr
async def test_openai_rejects_clock_in_allowed_tools(
    allow_model_requests: None, openai_api_key: str, request_capture: RequestCapture
):
    tool_choice = {
        'type': 'allowed_tools',
        'mode': 'required',
        'tools': [{'type': 'function', 'name': 'final_result'}, {'type': 'clock'}],
    }
    with pytest.raises(ModelHTTPError, match="Invalid value: 'clock'") as exc_info:
        await _clock_agent(openai_api_key, request_capture).run(
            'start',
            model_settings=OpenAIResponsesModelSettings(extra_body={'tool_choice': tool_choice}),
        )
    assert exc_info.value.status_code == 400
    assert request_capture.body('/v1/responses')['tool_choice'] == tool_choice


def _timing_items(messages: list[ModelMessage]) -> list[dict[str, object]]:
    return [
        (part.provider_details or {})['timing_item']
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if (part.provider_details or {}).get('timing_item')
    ]


@pytest.mark.vcr
async def test_persistent_reasoning_count_tokens(allow_model_requests: None, openai_api_key: str, vcr: Cassette):
    """The count endpoint accepts the `clock` tool of a persistent reasoning request, though the SDK doesn't type it."""
    model = OpenAIResponsesModel('gpt-6.3-astra', provider=OpenAIProvider(api_key=openai_api_key))

    result = await model.count_tokens([START], DEADLINE, ModelRequestParameters())

    assert result.input_tokens == snapshot(266)
    (body,) = [request_json(r) for r in vcr.requests]
    assert (body['input'], body['tools']) == snapshot(([{'role': 'user', 'content': 'start'}], [{'type': 'clock'}]))
