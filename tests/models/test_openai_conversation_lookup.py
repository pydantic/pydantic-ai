"""Continuing server-side state past a response that was cut off: an `openai_conversation_id` conversation that may
be missing it, and an `openai_previous_response_id='auto'` chain, which doesn't continue from it.

OpenAI adds a response to its conversation only once the response completes. A response whose stream dropped, was
cancelled, or ended before its terminal event is looked up among the conversation's newest items before the history
is trimmed through it.
"""

from __future__ import annotations as _annotations

import json
from collections.abc import AsyncGenerator, AsyncIterable
from dataclasses import dataclass, field, replace
from typing import Any

import httpx2
import pytest

from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    ModelAPIError,
    ModelResponse,
    PartStartEvent,
    RunContext,
    ToolCallPart,
    UsageLimitExceeded,
    capture_run_messages,
)
from pydantic_ai.usage import UsageLimits

from .._inline_snapshot import snapshot
from ..conftest import IsStr, RequestCapture, message, try_import
from .test_openai_responses import _failed_response_json, _sse  # pyright: ignore[reportPrivateUsage]

with try_import() as imports_successful:
    from openai import AsyncOpenAI

    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.profiles.openai import OpenAIModelProfile, openai_model_profile
    from pydantic_ai.providers.azure import AzureProvider
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='openai not installed'),
    pytest.mark.vcr,
]


class _ToolCallStarted(Exception):
    """Raised from an event stream handler to stop reading a response once a function call starts."""


async def _stop_at_tool_call(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
    """Stop at the response's first event, which starts its function call."""
    event = await anext(aiter(events))
    assert isinstance(event, PartStartEvent) and isinstance(event.part, ToolCallPart)
    raise _ToolCallStarted


async def test_openai_conversation_id_continues_from_cut_off_response_the_conversation_holds(
    allow_model_requests: None, openai_api_key: str, request_capture: RequestCapture
):
    """A run that stops reading its stream once a function call starts leaves an `'interrupted'` response with no
    finish reason, so the continuation looks its output items up in the conversation.

    While recording, the cassette reads the whole stream before the client sees it, so OpenAI completes the
    response and the conversation holds it, as when OpenAI completes a response after the client stopped reading.
    The lookup finds the function call by its item ID in the recorded items list, so the continuation sends only
    the synthesized result and the new prompt. A recording can't leave the response out of the conversation; the
    mock-transport tests further down cover that case.
    """
    async with AsyncOpenAI(api_key=openai_api_key, http_client=request_capture.client) as async_client:
        conversation_id = (await async_client.conversations.create()).id
        try:
            model = OpenAIResponsesModel('gpt-4.1', provider=OpenAIProvider(openai_client=async_client))
            agent = Agent(
                model=model,
                instructions='Call the lookup tool, then reply with exactly what it returns.',
                model_settings=OpenAIResponsesModelSettings(openai_conversation_id=conversation_id),
            )

            @agent.tool_plain
            def lookup() -> str:
                return 'known value'  # pragma: no cover

            with capture_run_messages() as history, pytest.raises(_ToolCallStarted):
                await agent.run('Look up the value.', event_stream_handler=_stop_at_tool_call)

            interrupted = message(history, ModelResponse, index=-1)
            assert (interrupted.state, interrupted.finish_reason) == ('interrupted', None)
            [call] = interrupted.parts
            assert isinstance(call, ToolCallPart)
            assert call.id == IsStr(regex=r'fc_.+')

            result = await agent.run(
                'Reply exactly: done',
                message_history=history,
                model_settings=OpenAIResponsesModelSettings(tool_choice='none'),
            )
        finally:
            await async_client.conversations.delete(conversation_id)

    assert result.output == snapshot('done')
    assert request_capture.paths.count(f'/v1/conversations/{conversation_id}/items') == 1
    assert request_capture.bodies('/v1/responses')[-1]['input'] == snapshot(
        [
            {
                'type': 'function_call_output',
                'call_id': 'call_el4OOogk86jLrKpyKJgtcDdg',
                'output': 'The tool call was interrupted before a result was produced.',
            },
            {'role': 'user', 'content': 'Reply exactly: done'},
        ]
    )


async def test_openai_conversation_id_continues_after_usage_limit_without_lookup(
    allow_model_requests: None, openai_api_key: str, request_capture: RequestCapture
):
    """A response that crossed a usage limit is `'interrupted'` too, but it arrived complete, with its finish reason,
    so the conversation holds it: the continuation sends only what came after it, without looking it up."""
    async with AsyncOpenAI(api_key=openai_api_key, http_client=request_capture.client) as async_client:
        conversation_id = (await async_client.conversations.create()).id
        try:
            model = OpenAIResponsesModel('gpt-4.1', provider=OpenAIProvider(openai_client=async_client))
            agent = Agent(
                model=model,
                instructions='Call the lookup tool, then reply with exactly what it returns.',
                model_settings=OpenAIResponsesModelSettings(openai_conversation_id=conversation_id),
            )

            @agent.tool_plain
            def lookup() -> str:
                return 'known value'  # pragma: no cover

            with capture_run_messages() as history, pytest.raises(UsageLimitExceeded):
                await agent.run('Look up the value.', usage_limits=UsageLimits(output_tokens_limit=1))

            stopped = message(history, ModelResponse, index=-1)
            assert (stopped.state, stopped.finish_reason) == ('interrupted', 'stop')

            result = await agent.run(
                'Reply exactly: done',
                message_history=history,
                model_settings=OpenAIResponsesModelSettings(tool_choice='none'),
            )
        finally:
            await async_client.conversations.delete(conversation_id)

    assert result.output == snapshot('done')
    assert f'/v1/conversations/{conversation_id}/items' not in request_capture.paths
    assert request_capture.bodies('/v1/responses')[-1]['input'] == snapshot(
        [
            {
                'type': 'function_call_output',
                'call_id': 'call_pHM9qKPawhs34fqF0arG2DAH',
                'output': 'The tool call was interrupted before a result was produced.',
            },
            {'role': 'user', 'content': 'Reply exactly: done'},
        ]
    )


def _lookup_call_events(response_id: str, call_id: str, *, completed: bool) -> bytes:
    """A streamed turn in conversation `conv_1` that calls `lookup`, ending in `response.completed` if `completed`."""
    item = {
        'type': 'function_call',
        'id': f'fc_{call_id}',
        'call_id': call_id,
        'name': 'lookup',
        'arguments': '',
        'status': 'in_progress',
    }
    done_item = {**item, 'arguments': '{}', 'status': 'completed'}
    response = {
        **_failed_response_json(None),
        'id': response_id,
        'status': 'in_progress',
        'conversation': {'id': 'conv_1'},
    }
    events: list[dict[str, Any]] = [
        {'type': 'response.created', 'response': response},
        {'type': 'response.output_item.added', 'output_index': 0, 'item': item},
        {'type': 'response.output_item.done', 'output_index': 0, 'item': done_item},
    ]
    if completed:
        events.append(
            {'type': 'response.completed', 'response': {**response, 'status': 'completed', 'output': [done_item]}}
        )
    return _sse(*({**event, 'sequence_number': index} for index, event in enumerate(events)))


class _DroppedStream(httpx2.AsyncByteStream):
    """Server-sent events whose connection drops before `response.completed`."""

    def __init__(self, content: bytes) -> None:
        self.content = content

    async def __aiter__(self) -> AsyncGenerator[bytes]:
        yield self.content
        raise httpx2.ReadError('connection dropped before `response.completed`')


_FINAL_MESSAGE_JSON: dict[str, Any] = {
    **_failed_response_json(None),
    'id': 'resp_final',
    'status': 'completed',
    'conversation': {'id': 'conv_1'},
    'output': [
        {
            'type': 'message',
            'id': 'msg_final',
            'role': 'assistant',
            'status': 'completed',
            'content': [{'type': 'output_text', 'text': 'done', 'annotations': []}],
        }
    ],
}


@dataclass
class _ConversationTransport:
    """Serves scripted Responses turns, and the items of conversation `conv_1`, recording what was asked."""

    turns: list[httpx2.Response]
    conversation_items: list[dict[str, Any]]
    retrieved: httpx2.Response | None = None
    """What retrieving a response returns, a 404 by default."""
    bodies: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    retrievals: list[str] = field(default_factory=list[str])
    item_lookups: list[str] = field(default_factory=list[str])

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == 'GET' and request.url.path.startswith('/v1/responses/'):
            self.retrievals.append(request.url.path)
            return self.retrieved or httpx2.Response(404, json={'error': {'message': 'Response not found.'}})
        if request.method == 'GET':
            self.item_lookups.append(str(request.url))
            return httpx2.Response(
                200,
                json={
                    'object': 'list',
                    'data': self.conversation_items,
                    'first_id': None,
                    'last_id': None,
                    'has_more': False,
                },
            )
        self.bodies.append(json.loads(request.content))
        return self.turns[len(self.bodies) - 1]

    def openai_client(self) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key='test',
            base_url='https://api.openai.com/v1',
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle)),
        )


_COMMITTED_LOOKUP_CALL: list[dict[str, Any]] = [
    {'type': 'function_call', 'id': 'fc_call_1', 'call_id': 'call_1', 'name': 'lookup', 'arguments': '{}'},
    {
        'type': 'message',
        'id': 'msg_prompt',
        'role': 'user',
        'status': 'completed',
        'content': [{'type': 'input_text', 'text': 'Look up a value'}],
    },
]


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('continuation_setting', ['conv_1', 'auto'])
@pytest.mark.parametrize('committed', [False, True], ids=['missing', 'committed'])
async def test_openai_conversation_id_continues_after_interrupted_stream(
    allow_model_requests: None, committed: bool, continuation_setting: str
):
    """OpenAI adds a response to its conversation only once it completes, and one whose stream dropped before then
    may have completed anyway, or not. The continuation looks its output items up in the conversation: when they're
    missing, it sends the turn again, function call included, to the same conversation; when they're there, only
    what came after it. Either way, the interrupted tool call gets its synthesized result and the tool doesn't run.

    A mock transport stands in for a cassette: recording reads the whole stream, so OpenAI always completes the
    response and the conversation holds it, and no real provider drops a stream on demand.
    """
    transport = _ConversationTransport(
        turns=[
            httpx2.Response(
                200,
                stream=_DroppedStream(_lookup_call_events('resp_001', 'call_1', completed=False)),
                headers={'content-type': 'text/event-stream'},
            ),
            httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
        ],
        conversation_items=_COMMITTED_LOOKUP_CALL if committed else [],
    )
    executed: list[str] = []
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_1'))

        @agent.tool_plain
        def lookup() -> str:
            executed.append('lookup')  # pragma: no cover
            return 'known value'  # pragma: no cover

        with capture_run_messages() as history, pytest.raises(ModelAPIError):
            async with agent.run_stream('Look up a value') as result:
                await result.get_output()  # pragma: no cover

        interrupted = message(history, ModelResponse, index=-1)
        assert (interrupted.state, interrupted.finish_reason) == ('interrupted', None)

        await agent.run(
            'Continue',
            message_history=history,
            model_settings=OpenAIResponsesModelSettings(openai_conversation_id=continuation_setting),
        )

    assert executed == []
    assert transport.item_lookups == snapshot(
        ['https://api.openai.com/v1/conversations/conv_1/items?limit=100&order=desc']
    )
    continuation = transport.bodies[1]
    assert continuation['conversation'] == 'conv_1'
    expected_input = {
        False: snapshot(
            [
                {'role': 'user', 'content': 'Look up a value'},
                {'name': 'lookup', 'arguments': '{}', 'call_id': 'call_1', 'type': 'function_call', 'id': 'fc_call_1'},
                {
                    'type': 'function_call_output',
                    'call_id': 'call_1',
                    'output': 'The tool call was interrupted before a result was produced.',
                },
                {'role': 'user', 'content': 'Continue'},
            ]
        ),
        True: snapshot(
            [
                {
                    'type': 'function_call_output',
                    'call_id': 'call_1',
                    'output': 'The tool call was interrupted before a result was produced.',
                },
                {'role': 'user', 'content': 'Continue'},
            ]
        ),
    }
    assert continuation['input'] == expected_input[committed]


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_conversation_id_resends_tool_result_before_missing_response(allow_model_requests: None):
    """When a dropped response is missing from the conversation, so is the tool result it was sent with: the
    continuation goes back to the last response the conversation holds and sends that result again, rather than
    running the tool again.

    A mock transport stands in for a cassette: recording reads the whole stream, so OpenAI always completes the
    response and the conversation holds it, and no real provider drops a stream on demand.
    """
    transport = _ConversationTransport(
        turns=[
            httpx2.Response(
                200,
                content=_lookup_call_events('resp_001', 'call_1', completed=True),
                headers={'content-type': 'text/event-stream'},
            ),
            httpx2.Response(
                200,
                stream=_DroppedStream(_lookup_call_events('resp_002', 'call_2', completed=False)),
                headers={'content-type': 'text/event-stream'},
            ),
            httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
        ],
        conversation_items=_COMMITTED_LOOKUP_CALL,
    )
    executed: list[str] = []
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_1'))

        @agent.tool_plain
        def lookup() -> str:
            executed.append('lookup')
            return 'known value'

        with capture_run_messages() as history, pytest.raises(ModelAPIError):
            async with agent.run_stream('Look up a value') as result:
                await result.get_output()  # pragma: no cover

        await agent.run('Continue', message_history=history)

    assert executed == ['lookup']
    assert len(transport.item_lookups) == 1
    continuation = transport.bodies[2]
    assert continuation['conversation'] == 'conv_1'
    assert continuation['input'] == snapshot(
        [
            {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'known value'},
            {'name': 'lookup', 'arguments': '{}', 'call_id': 'call_2', 'type': 'function_call', 'id': 'fc_call_2'},
            {
                'type': 'function_call_output',
                'call_id': 'call_2',
                'output': 'The tool call was interrupted before a result was produced.',
            },
            {'role': 'user', 'content': 'Continue'},
        ]
    )


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_conversation_id_resends_prompt_when_stream_drops_before_output(allow_model_requests: None):
    """A response whose stream dropped before any output item has no item to look up in the conversation, so it's
    taken as missing and the prompt that started it is sent again.

    A mock transport stands in for a cassette: recording reads the whole stream, so OpenAI always completes the
    response and the conversation holds it, and no real provider drops a stream on demand.
    """
    created = {
        'type': 'response.created',
        'response': {**_failed_response_json(None), 'status': 'in_progress', 'conversation': {'id': 'conv_1'}},
        'sequence_number': 0,
    }
    transport = _ConversationTransport(
        turns=[
            httpx2.Response(200, stream=_DroppedStream(_sse(created)), headers={'content-type': 'text/event-stream'}),
            httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
        ],
        conversation_items=[],
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_1'))

        with capture_run_messages() as history, pytest.raises(ModelAPIError):
            async with agent.run_stream('Look up a value') as result:
                await result.get_output()  # pragma: no cover

        await agent.run('Continue', message_history=history)

    assert transport.item_lookups == []
    continuation = transport.bodies[1]
    assert continuation['conversation'] == 'conv_1'
    assert continuation['input'] == snapshot(
        [{'role': 'user', 'content': 'Look up a value'}, {'role': 'user', 'content': 'Continue'}]
    )


_FINAL_MESSAGE_EVENTS = _sse(
    {
        'type': 'response.created',
        'response': {**_FINAL_MESSAGE_JSON, 'status': 'in_progress', 'output': []},
        'sequence_number': 0,
    },
    {
        'type': 'response.output_text.delta',
        'item_id': 'msg_final',
        'output_index': 0,
        'content_index': 0,
        'delta': 'done',
        'logprobs': [],
        'sequence_number': 1,
    },
    {'type': 'response.completed', 'response': _FINAL_MESSAGE_JSON, 'sequence_number': 2},
)


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize(
    ('committed', 'expected_input'),
    [
        pytest.param(
            False,
            snapshot(
                [
                    {'role': 'user', 'content': 'Look up a value'},
                    {
                        'name': 'lookup',
                        'arguments': '{}',
                        'call_id': 'call_1',
                        'type': 'function_call',
                        'id': 'fc_call_1',
                    },
                    {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'known value'},
                ]
            ),
            id='missing',
        ),
        pytest.param(
            True,
            snapshot([{'type': 'function_call_output', 'call_id': 'call_1', 'output': 'known value'}]),
            id='committed',
        ),
    ],
)
async def test_openai_conversation_id_looks_up_stream_that_ended_before_completed(
    allow_model_requests: None, committed: bool, expected_input: list[dict[str, str]]
):
    """A stream that ends cleanly before `response.completed` leaves an `'incomplete'` response with no finish reason,
    which OpenAI may or may not have added to the conversation. The run still calls the tool, and the next request
    looks the response's output items up in the conversation: when they're missing, it sends the turn again,
    function call included, rather than a tool result OpenAI can't pair with its call; when they're there, only the
    tool result.

    A mock transport stands in for a cassette: recording reads the whole stream, so OpenAI always completes the
    response and the conversation holds it, and no real provider ends a stream early on demand.
    """
    transport = _ConversationTransport(
        turns=[
            httpx2.Response(
                200,
                content=_lookup_call_events('resp_001', 'call_1', completed=False),
                headers={'content-type': 'text/event-stream'},
            ),
            httpx2.Response(200, content=_FINAL_MESSAGE_EVENTS, headers={'content-type': 'text/event-stream'}),
        ],
        conversation_items=_COMMITTED_LOOKUP_CALL if committed else [],
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_1'))

        @agent.tool_plain
        def lookup() -> str:
            return 'known value'

        async with agent.run_stream('Look up a value') as result:
            assert await result.get_output() == 'done'

    cut_off = message(result.all_messages(), ModelResponse, index=1)
    assert (cut_off.state, cut_off.finish_reason) == ('incomplete', None)
    assert transport.item_lookups == snapshot(
        ['https://api.openai.com/v1/conversations/conv_1/items?limit=100&order=desc']
    )
    continuation = transport.bodies[1]
    assert continuation['conversation'] == 'conv_1'
    assert continuation['input'] == expected_input


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_conversation_id_trims_through_stream_that_ended_before_output(allow_model_requests: None):
    """A stream that ends cleanly before any output item leaves an `'incomplete'` response with no item to look up in
    the conversation. OpenAI may still have completed it and added its prompt to the conversation, so it's taken as
    held without a lookup: the retry request sends only what came after it, rather than the prompt a second time.

    A mock transport stands in for a cassette: recording reads the whole stream, so OpenAI always completes the
    response, and no real provider ends a stream early on demand.
    """
    created = {
        'type': 'response.created',
        'response': {**_failed_response_json(None), 'status': 'in_progress', 'conversation': {'id': 'conv_1'}},
        'sequence_number': 0,
    }
    transport = _ConversationTransport(
        turns=[
            httpx2.Response(200, content=_sse(created), headers={'content-type': 'text/event-stream'}),
            httpx2.Response(200, content=_FINAL_MESSAGE_EVENTS, headers={'content-type': 'text/event-stream'}),
        ],
        conversation_items=[],
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_1'))

        async with agent.run_stream('Look up a value') as result:
            assert await result.get_output() == 'done'

    cut_off = message(result.all_messages(), ModelResponse, index=1)
    assert (cut_off.state, cut_off.finish_reason, cut_off.parts) == ('incomplete', None, [])
    assert transport.item_lookups == []
    continuation = transport.bodies[1]
    assert continuation['conversation'] == 'conv_1'
    assert continuation['input'] == snapshot([{'role': 'system', 'content': 'Please return text.'}])


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_conversation_id_trims_through_pending_non_streamed_response(allow_model_requests: None):
    """A non-streamed foreground response that reports a pending status is `'incomplete'` with no finish reason too,
    but it did report its status, which a stream that ended before its terminal event never got, so the next request
    takes it as held without a lookup.

    A mock transport stands in for a cassette: OpenAI answers a non-streamed request only once the response finishes.
    """
    pending: dict[str, object] = {
        **_failed_response_json(None),
        'status': 'in_progress',
        'conversation': {'id': 'conv_1'},
        'output': [_COMMITTED_LOOKUP_CALL[0]],
    }
    transport = _ConversationTransport(
        turns=[httpx2.Response(200, json=pending), httpx2.Response(200, json=_FINAL_MESSAGE_JSON)],
        conversation_items=[],
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_1'))

        @agent.tool_plain
        def lookup() -> str:
            return 'known value'

        result = await agent.run('Look up a value')

    pending_response = message(result.all_messages(), ModelResponse, index=1)
    assert (pending_response.state, pending_response.finish_reason) == ('incomplete', None)
    assert transport.item_lookups == []
    assert transport.bodies[1]['input'] == snapshot(
        [{'type': 'function_call_output', 'call_id': 'call_1', 'output': 'known value'}]
    )


@dataclass
class _PagedConversationTransport(_ConversationTransport):
    """A `_ConversationTransport` that lists only the newest `limit` items of the conversation, as OpenAI pages them."""

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == 'GET' and request.url.path.endswith('/items'):
            self.item_lookups.append(str(request.url))
            limit = int(request.url.params['limit'])
            return httpx2.Response(
                200,
                json={
                    'object': 'list',
                    'data': self.conversation_items[:limit],
                    'first_id': None,
                    'last_id': None,
                    'has_more': len(self.conversation_items) > limit,
                },
            )
        return await super().handle(request)


def _other_writer_items(count: int) -> list[dict[str, Any]]:
    """Messages something else added to conversation `conv_1`, newest first."""
    return [
        {
            'type': 'message',
            'id': f'msg_other_{index}',
            'role': 'user',
            'status': 'completed',
            'content': [{'type': 'input_text', 'text': f'other writer {index}'}],
        }
        for index in range(count)
    ]


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize(
    'conversation_items',
    [
        pytest.param([*_other_writer_items(100), *_COMMITTED_LOOKUP_CALL], id='held'),
        pytest.param(_other_writer_items(101), id='missing'),
    ],
)
async def test_openai_conversation_id_trims_through_stream_that_ended_before_completed_behind_full_page(
    allow_model_requests: None, conversation_items: list[dict[str, Any]]
):
    """Only the newest 100 conversation items are read. When that page is full and lacks the output items of a
    response whose stream ended before `response.completed`, the response is taken as held and the history is trimmed
    through it. Sending a held response again would fail, as OpenAI rejects its items as duplicates. That's the
    lookup's one-page limit: a missing response behind a full page still draws OpenAI's 400 for a tool result without
    its call.

    A mock transport stands in for a cassette: recording reads the whole stream, so OpenAI always completes the
    response and the conversation holds it, and no real provider ends a stream early on demand.
    """
    transport = _PagedConversationTransport(
        turns=[
            httpx2.Response(
                200,
                content=_lookup_call_events('resp_001', 'call_1', completed=False),
                headers={'content-type': 'text/event-stream'},
            ),
            httpx2.Response(200, content=_FINAL_MESSAGE_EVENTS, headers={'content-type': 'text/event-stream'}),
        ],
        conversation_items=conversation_items,
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_1'))

        @agent.tool_plain
        def lookup() -> str:
            return 'known value'

        async with agent.run_stream('Look up a value') as result:
            assert await result.get_output() == 'done'

    cut_off = message(result.all_messages(), ModelResponse, index=1)
    assert (cut_off.state, cut_off.finish_reason) == ('incomplete', None)
    assert transport.item_lookups == snapshot(
        ['https://api.openai.com/v1/conversations/conv_1/items?limit=100&order=desc']
    )
    assert transport.bodies[1]['input'] == snapshot(
        [{'type': 'function_call_output', 'call_id': 'call_1', 'output': 'known value'}]
    )


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_conversation_id_resends_interrupted_stream_behind_full_page(allow_model_requests: None):
    """A response whose stream dropped is taken as missing when the newest page of 100 conversation items is full and
    lacks its output items, and it's sent again: trimming through one the conversation lacks would send a tool result
    OpenAI can't pair with its call.

    A mock transport stands in for a cassette: recording reads the whole stream, so OpenAI always completes the
    response and the conversation holds it, and no real provider drops a stream on demand.
    """
    transport = _PagedConversationTransport(
        turns=[
            httpx2.Response(
                200,
                stream=_DroppedStream(_lookup_call_events('resp_001', 'call_1', completed=False)),
                headers={'content-type': 'text/event-stream'},
            ),
            httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
        ],
        conversation_items=_other_writer_items(101),
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_1'))

        @agent.tool_plain
        def lookup() -> str:
            return 'known value'  # pragma: no cover

        with capture_run_messages() as history, pytest.raises(ModelAPIError):
            async with agent.run_stream('Look up a value') as result:
                await result.get_output()  # pragma: no cover

        interrupted = message(history, ModelResponse, index=-1)
        assert (interrupted.state, interrupted.finish_reason) == ('interrupted', None)

        await agent.run('Continue', message_history=history)

    assert transport.item_lookups == snapshot(
        ['https://api.openai.com/v1/conversations/conv_1/items?limit=100&order=desc']
    )
    assert transport.bodies[1]['input'] == snapshot(
        [
            {'role': 'user', 'content': 'Look up a value'},
            {'name': 'lookup', 'arguments': '{}', 'call_id': 'call_1', 'type': 'function_call', 'id': 'fc_call_1'},
            {
                'type': 'function_call_output',
                'call_id': 'call_1',
                'output': 'The tool call was interrupted before a result was produced.',
            },
            {'role': 'user', 'content': 'Continue'},
        ]
    )


_REASONING_ITEM: dict[str, Any] = {'type': 'reasoning', 'id': 'rs_cut', 'summary': []}
_CUT_OFF_ITEMS: dict[str, list[dict[str, Any]]] = {
    'reasoning-summary': [
        {'type': 'response.output_item.added', 'output_index': 0, 'item': _REASONING_ITEM},
        {
            'type': 'response.reasoning_summary_part.added',
            'output_index': 0,
            'item_id': 'rs_cut',
            'summary_index': 0,
            'part': {'type': 'summary_text', 'text': ''},
        },
        {
            'type': 'response.reasoning_summary_text.delta',
            'output_index': 0,
            'item_id': 'rs_cut',
            'summary_index': 0,
            'delta': 'Thinking',
        },
    ],
    'text': [
        {
            'type': 'response.output_item.added',
            'output_index': 0,
            'item': {'type': 'message', 'id': 'msg_cut', 'role': 'assistant', 'content': [], 'status': 'in_progress'},
        },
        {
            'type': 'response.output_text.delta',
            'output_index': 0,
            'item_id': 'msg_cut',
            'content_index': 0,
            'delta': 'Partial',
            'logprobs': [],
        },
    ],
    'first-function-call': [
        {
            'type': 'response.output_item.added',
            'output_index': 0,
            'item': {
                'type': 'function_call',
                'id': 'fc_cut',
                'call_id': 'call_cut',
                'name': 'lookup',
                'arguments': '{}',
                'status': 'in_progress',
            },
        }
    ],
}
_RESENT_AFTER_CUT_OFF: dict[str, list[dict[str, Any]]] = {
    'reasoning-summary': [{'role': 'assistant', 'content': IsStr(regex=r'(?s).*Thinking.*')}],
    'text': [
        {
            'role': 'assistant',
            'id': 'msg_cut',
            'content': [{'type': 'output_text', 'text': 'Partial', 'annotations': []}],
            'type': 'message',
            'status': 'completed',
        }
    ],
    'first-function-call': [
        {'name': 'lookup', 'arguments': '{}', 'call_id': 'call_cut', 'type': 'function_call', 'id': 'fc_cut'},
        {
            'type': 'function_call_output',
            'call_id': 'call_cut',
            'output': 'The tool call was interrupted before a result was produced.',
        },
    ],
}


@pytest.mark.parametrize(
    'provider_sets_it',
    [True, False],
    ids=['openai', 'openai-compatible'],
)
def test_openai_responses_rejects_cut_off_previous_response_is_set_by_openai_only(provider_sets_it: bool):
    """`OpenAIProvider` sets the flag; the profile OpenAI-compatible providers share and an Azure client don't."""
    provider = (
        OpenAIProvider(api_key='test')
        if provider_sets_it
        else AzureProvider(
            azure_endpoint='https://example.openai.azure.com', api_version='2025-04-01-preview', api_key='test'
        )
    )
    model = OpenAIResponsesModel('gpt-5', provider=provider)

    assert model.profile.get('openai_responses_rejects_cut_off_previous_response', False) is provider_sets_it
    assert 'openai_responses_rejects_cut_off_previous_response' not in openai_model_profile('gpt-5')


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('cut_off', ['reasoning-summary', 'text', 'first-function-call'])
@pytest.mark.parametrize('after_completed_turn', [False, True], ids=['first-response', 'after-completed-turn'])
async def test_openai_previous_response_id_auto_skips_cut_off_response(
    allow_model_requests: None, after_completed_turn: bool, cut_off: str
):
    """OpenAI may never store a cut-off response, or finish it with more tool calls than the history holds, so the
    next request doesn't continue from it: it continues from the last completed response, or from none, and sends the
    cut-off turn as input.

    A mock transport stands in for a cassette: recording reads the whole stream, and no real provider drops a stream
    on demand.
    """
    response = {**_failed_response_json(None), 'id': 'resp_cut', 'status': 'in_progress'}
    events: list[dict[str, Any]] = [{'type': 'response.created', 'response': response}, *_CUT_OFF_ITEMS[cut_off]]
    turns = [
        httpx2.Response(
            200,
            stream=_DroppedStream(_sse(*({**event, 'sequence_number': i} for i, event in enumerate(events)))),
            headers={'content-type': 'text/event-stream'},
        ),
        httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
    ]
    if after_completed_turn:
        turns.insert(0, httpx2.Response(200, json=_FINAL_MESSAGE_JSON))
    transport = _ConversationTransport(turns=turns, conversation_items=[])
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'))

        @agent.tool_plain
        def lookup() -> str:
            return 'known value'  # pragma: no cover

        completed = (await agent.run('First turn')).all_messages() if after_completed_turn else []

        with capture_run_messages() as history, pytest.raises(ModelAPIError):
            async with agent.run_stream('Look up a value', message_history=completed) as result:
                await result.get_output()  # pragma: no cover

        await agent.run('Continue', message_history=history)

    continuation = transport.bodies[-1]
    if after_completed_turn:
        # The completed response is still continued from, both by the cut-off request and by the one after it.
        assert transport.bodies[1]['previous_response_id'] == 'resp_final'
        assert transport.bodies[1]['input'] == [{'role': 'user', 'content': 'Look up a value'}]
        assert continuation['previous_response_id'] == 'resp_final'
    else:
        assert 'previous_response_id' not in continuation
    assert continuation['input'] == [
        {'role': 'user', 'content': 'Look up a value'},
        *_RESENT_AFTER_CUT_OFF[cut_off],
        {'role': 'user', 'content': 'Continue'},
    ]


def _function_call_json(call_id: str) -> dict[str, Any]:
    return {
        'type': 'function_call',
        'id': f'fc_{call_id}',
        'call_id': call_id,
        'name': 'lookup',
        'arguments': '{}',
        'status': 'completed',
    }


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('retrievable', [True, False], ids=['retrieved', 'not-found'])
async def test_openai_conversation_id_answers_calls_the_history_lacks(allow_model_requests: None, retrievable: bool):
    """OpenAI can finish a response after its stream was cut off, with more function calls than the history holds, and
    rejects the next request until each has an output. Each missing call gets an interrupted one, found by retrieving
    the response. When that fails, the request goes out with what the history holds. A completed response isn't
    retrieved.

    A mock transport stands in for a cassette: no real provider drops a stream on demand.
    """
    completed = {
        **_FINAL_MESSAGE_JSON,
        'id': 'resp_001',
        'output': [_function_call_json('call_1'), _function_call_json('call_2'), _function_call_json('call_3')],
    }
    transport = _ConversationTransport(
        turns=[
            httpx2.Response(
                200,
                stream=_DroppedStream(_lookup_call_events('resp_001', 'call_1', completed=False)),
                headers={'content-type': 'text/event-stream'},
            ),
            httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
            httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
        ],
        conversation_items=_COMMITTED_LOOKUP_CALL,
        retrieved=httpx2.Response(200, json=completed) if retrievable else None,
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_1'))

        @agent.tool_plain
        def lookup() -> str:
            return 'known value'  # pragma: no cover

        with capture_run_messages() as history, pytest.raises(ModelAPIError):
            async with agent.run_stream('Look up a value') as result:
                await result.get_output()  # pragma: no cover

        continued = await agent.run('Continue', message_history=history)
        await agent.run('Again', message_history=continued.all_messages())

    interrupted_outputs = [
        {
            'type': 'function_call_output',
            'call_id': call_id,
            'output': 'The tool call was interrupted before a result was produced.',
        }
        for call_id in (['call_1', 'call_2', 'call_3'] if retrievable else ['call_1'])
    ]
    assert transport.bodies[1]['input'] == [*interrupted_outputs, {'role': 'user', 'content': 'Continue'}]
    assert transport.bodies[2]['input'] == [{'role': 'user', 'content': 'Again'}]
    assert transport.retrievals == ['/v1/responses/resp_001']
    assert 'The tool call was interrupted' not in str(history[-1])


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_previous_response_id_auto_continues_from_a_response_whose_stream_ended_early(
    allow_model_requests: None,
):
    """A stream that ends without its terminal event leaves an `'incomplete'` response the run still acts on, and the
    next request continues from it.

    A mock transport stands in for a cassette: no real provider ends a stream early on demand.
    """
    transport = _ConversationTransport(
        turns=[
            httpx2.Response(
                200,
                content=_lookup_call_events('resp_001', 'call_1', completed=False),
                headers={'content-type': 'text/event-stream'},
            ),
            httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
        ],
        conversation_items=[],
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'))

        @agent.tool_plain
        def lookup() -> str:
            return 'known value'

        with capture_run_messages() as history, pytest.raises(UsageLimitExceeded):
            async with agent.run_stream('Look up a value', usage_limits=UsageLimits(request_limit=1)) as result:
                await result.get_output()  # pragma: no cover

        assert message(history, ModelResponse, index=-2).state == 'incomplete'
        await agent.run('Continue', message_history=history)

    assert transport.bodies[1]['previous_response_id'] == 'resp_001'
    assert transport.bodies[1]['input'] == [
        {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'known value'},
        {'role': 'user', 'content': 'Continue'},
    ]


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_previous_response_id_auto_continues_from_cut_off_response_with_the_flag_off(
    allow_model_requests: None,
):
    """With `openai_responses_rejects_cut_off_previous_response` off, a cut-off response is continued from.

    A mock transport stands in for a cassette: no real provider drops a stream on demand.
    """
    transport = _ConversationTransport(
        turns=[
            httpx2.Response(
                200,
                stream=_DroppedStream(_lookup_call_events('resp_001', 'call_1', completed=False)),
                headers={'content-type': 'text/event-stream'},
            ),
            httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
        ],
        conversation_items=[],
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel(
            'gpt-5',
            provider=OpenAIProvider(openai_client=openai_client),
            profile=OpenAIModelProfile(openai_responses_rejects_cut_off_previous_response=False),
        )
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'))

        @agent.tool_plain
        def lookup() -> str:
            return 'known value'  # pragma: no cover

        with capture_run_messages() as history, pytest.raises(ModelAPIError):
            async with agent.run_stream('Look up a value') as result:
                await result.get_output()  # pragma: no cover

        await agent.run('Continue', message_history=history)

    assert transport.bodies[1]['previous_response_id'] == 'resp_001'


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_conversation_id_answers_no_lost_calls_where_unpaired_calls_are_accepted(
    allow_model_requests: None,
):
    """With the profile's `rejects_unpaired_tool_calls` off, the cut-off response isn't retrieved, and the request
    holds only what the history does.

    A mock transport stands in for a cassette: no real provider drops a stream on demand.
    """
    transport = _ConversationTransport(
        turns=[
            httpx2.Response(
                200,
                stream=_DroppedStream(_lookup_call_events('resp_001', 'call_1', completed=False)),
                headers={'content-type': 'text/event-stream'},
            ),
            httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
        ],
        conversation_items=_COMMITTED_LOOKUP_CALL,
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel(
            'gpt-5',
            provider=OpenAIProvider(openai_client=openai_client),
            profile=OpenAIModelProfile(rejects_unpaired_tool_calls=False),
        )
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_1'))

        @agent.tool_plain
        def lookup() -> str:
            return 'known value'  # pragma: no cover

        with capture_run_messages() as history, pytest.raises(ModelAPIError):
            async with agent.run_stream('Look up a value') as result:
                await result.get_output()  # pragma: no cover

        await agent.run('Continue', message_history=history)

    assert transport.retrievals == []
    assert transport.bodies[1]['input'] == [
        {
            'type': 'function_call_output',
            'call_id': 'call_1',
            'output': 'The tool call was interrupted before a result was produced.',
        },
        {'role': 'user', 'content': 'Continue'},
    ]


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize(
    'created_with', [{'background': True}, {'transport': 'websocket', 'store': True}], ids=['background', 'websocket']
)
async def test_openai_previous_response_id_auto_continues_from_cut_off_websocket_and_background_responses(
    allow_model_requests: None, created_with: dict[str, Any]
):
    """A cut-off response created over a WebSocket or in the background is continued from.

    The history of a dropped HTTP stream is marked as created that way.
    """
    transport = _ConversationTransport(
        turns=[
            httpx2.Response(
                200,
                stream=_DroppedStream(_lookup_call_events('resp_001', 'call_1', completed=False)),
                headers={'content-type': 'text/event-stream'},
            ),
            httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
        ],
        conversation_items=[],
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'))

        @agent.tool_plain
        def lookup() -> str:
            return 'known value'  # pragma: no cover

        with capture_run_messages() as history, pytest.raises(ModelAPIError):
            async with agent.run_stream('Look up a value') as result:
                await result.get_output()  # pragma: no cover

        cut_off = message(history, ModelResponse, index=-1)
        assert cut_off.state == 'interrupted'
        marked = replace(cut_off, provider_details={**(cut_off.provider_details or {}), **created_with})
        await agent.run('Continue', message_history=[*history[:-1], marked])

    assert transport.bodies[1]['previous_response_id'] == 'resp_001'
