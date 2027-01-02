"""Continuing server-side state past a response that was cut off: an `openai_conversation_id` conversation that may
be missing it, and an `openai_previous_response_id='auto'` chain, which is sent again without it if the API refuses it.

OpenAI adds a response to its conversation only once the response completes. A response whose stream dropped, was
cancelled, or ended before its terminal event is looked up among the conversation's newest items before the history
is trimmed through it.
"""

from __future__ import annotations as _annotations

import json
from collections.abc import AsyncGenerator, AsyncIterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import Any

import httpx2
import pytest

from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    BinaryImage,
    DocumentUrl,
    FinishReason,
    ImageGenerationTool,
    ModelAPIError,
    ModelHTTPError,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    PartStartEvent,
    RunContext,
    TextPart,
    ToolCallPart,
    UsageLimitExceeded,
    capture_run_messages,
)
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import UsageLimits

from .._inline_snapshot import snapshot
from ..conftest import IsStr, RequestCapture, message, try_import
from .mock_openai import with_history_digests
from .test_openai_responses import _failed_response_json, _sse  # pyright: ignore[reportPrivateUsage]

with try_import() as imports_successful:
    from openai import AsyncAzureOpenAI, AsyncOpenAI

    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.profiles.openai import OpenAIModelProfile
    from pydantic_ai.providers.azure import AzureProvider
    from pydantic_ai.providers.ollama import OllamaProvider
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
    bodies: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    item_lookups: list[str] = field(default_factory=list[str])

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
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
        if request.method == 'GET':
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


_REASONING_ITEM: dict[str, object] = {'type': 'reasoning', 'id': 'rs_cut', 'summary': []}
_CUT_OFF_ITEMS: dict[str, list[dict[str, object]]] = {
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
_RESENT_AFTER_CUT_OFF: dict[str, list[dict[str, object]]] = {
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


_REFUSALS: dict[str, tuple[int, dict[str, object]]] = {
    'not-stored': (
        400,
        {
            'message': "Previous response with id 'resp_cut' not found.",
            'type': 'invalid_request_error',
            'param': 'previous_response_id',
            'code': 'previous_response_not_found',
        },
    ),
    'more-calls': (
        400,
        {
            'message': 'No tool output found for function call call_extra.',
            'type': 'invalid_request_error',
            'param': 'input',
        },
    ),
}


def _refusal(kind: str) -> httpx2.Response:
    status_code, error = _REFUSALS[kind]
    return httpx2.Response(status_code, json={'error': error})


def _cut_off_turn(
    cut_off: str, response_id: str = 'resp_cut', item_ids: Sequence[tuple[str, str]] = ()
) -> httpx2.Response:
    """A streamed turn that drops after the items `cut_off` names, with each `(old, new)` of `item_ids` swapped in."""
    response = {**_failed_response_json(None), 'id': response_id, 'status': 'in_progress'}
    events: list[dict[str, object]] = [{'type': 'response.created', 'response': response}, *_CUT_OFF_ITEMS[cut_off]]
    content = _sse(*({**event, 'sequence_number': i} for i, event in enumerate(events)))
    for old, new in item_ids:
        content = content.replace(old.encode(), new.encode())
    return httpx2.Response(
        200,
        stream=_DroppedStream(content),
        headers={'content-type': 'text/event-stream'},
    )


async def _continue_after_cut_off(
    transport: _ConversationTransport,
    *,
    cut_off_settings: OpenAIResponsesModelSettings | None = None,
    continuation_settings: OpenAIResponsesModelSettings | None = None,
    after_completed_turn: bool = False,
    stream: bool = False,
    model_name: str = 'gpt-5',
) -> str:
    """Run a turn whose stream is cut off, then another on its history, and return the second one's output."""
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel(model_name, provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'))

        @agent.tool_plain
        def lookup() -> str:
            return 'known value'  # pragma: no cover

        completed = (await agent.run('First turn')).all_messages() if after_completed_turn else []

        with capture_run_messages() as history, pytest.raises(ModelAPIError):
            async with agent.run_stream(
                'Look up a value', message_history=completed, model_settings=cut_off_settings
            ) as result:
                await result.get_output()

        if stream:
            async with agent.run_stream('Continue', message_history=history) as result:
                return await result.get_output()
        continued = await agent.run('Continue', message_history=history, model_settings=continuation_settings)
        assert continued.usage.requests == 1
        return continued.output


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('refusal', ['not-stored', 'more-calls'])
@pytest.mark.parametrize('cut_off', ['reasoning-summary', 'text', 'first-function-call'])
@pytest.mark.parametrize('after_completed_turn', [False, True], ids=['first-response', 'after-completed-turn'])
async def test_openai_previous_response_id_auto_resends_when_the_cut_off_response_is_refused(
    allow_model_requests: None, after_completed_turn: bool, cut_off: str, refusal: str
):
    """OpenAI may never store a cut-off response, or finish it with more tool calls than the history holds, and then
    refuses to continue from it. The request is sent once more: it continues from the last completed response, or
    from none, and sends the cut-off turn as input.

    A mock transport stands in for a cassette: recording reads the whole stream, and no real provider drops a stream
    on demand.
    """
    turns = [_cut_off_turn(cut_off), _refusal(refusal), httpx2.Response(200, json=_FINAL_MESSAGE_JSON)]
    if after_completed_turn:
        turns.insert(0, httpx2.Response(200, json=_FINAL_MESSAGE_JSON))
    transport = _ConversationTransport(turns=turns, conversation_items=[])

    await _continue_after_cut_off(transport, after_completed_turn=after_completed_turn)

    refused, resent = transport.bodies[-2:]
    assert refused['previous_response_id'] == 'resp_cut'
    if after_completed_turn:
        assert resent['previous_response_id'] == 'resp_final'
    else:
        assert 'previous_response_id' not in resent
    assert resent['input'] == [
        {'role': 'user', 'content': 'Look up a value'},
        *_RESENT_AFTER_CUT_OFF[cut_off],
        {'role': 'user', 'content': 'Continue'},
    ]


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_previous_response_id_auto_resends_a_refused_streamed_request(allow_model_requests: None):
    """A refused streamed request is sent once more too, and only the second one's events reach the run.

    A mock transport stands in for a cassette: no real provider drops a stream on demand.
    """
    message_item = _FINAL_MESSAGE_JSON['output'][0]
    events: list[dict[str, object]] = [
        {'type': 'response.created', 'response': {**_FINAL_MESSAGE_JSON, 'status': 'in_progress', 'output': []}},
        {'type': 'response.output_item.added', 'output_index': 0, 'item': {**message_item, 'content': []}},
        {
            'type': 'response.output_text.delta',
            'output_index': 0,
            'item_id': message_item['id'],
            'content_index': 0,
            'delta': 'done',
            'logprobs': [],
        },
        {'type': 'response.output_item.done', 'output_index': 0, 'item': message_item},
        {'type': 'response.completed', 'response': _FINAL_MESSAGE_JSON},
    ]
    final_message_stream = httpx2.Response(
        200,
        content=_sse(*({**event, 'sequence_number': i} for i, event in enumerate(events))),
        headers={'content-type': 'text/event-stream'},
    )
    transport = _ConversationTransport(
        turns=[_cut_off_turn('text'), _refusal('not-stored'), final_message_stream], conversation_items=[]
    )

    assert await _continue_after_cut_off(transport, stream=True) == 'done'

    assert [body.get('previous_response_id') for body in transport.bodies] == [None, 'resp_cut', None]


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('cut_off', ['reasoning-summary', 'text', 'first-function-call'])
async def test_openai_previous_response_id_auto_continues_from_a_cut_off_response_openai_holds(
    allow_model_requests: None, cut_off: str
):
    """A cut-off response OpenAI accepts is continued from, in one request.

    A mock transport stands in for a cassette: no real provider drops a stream on demand.
    """
    transport = _ConversationTransport(
        turns=[_cut_off_turn(cut_off), httpx2.Response(200, json=_FINAL_MESSAGE_JSON)], conversation_items=[]
    )

    await _continue_after_cut_off(transport)

    assert [body.get('previous_response_id') for body in transport.bodies] == [None, 'resp_cut']


class _ScriptedTransport(httpx2.AsyncHTTPTransport):
    """Answers one request with `response`, and sends nothing.

    Subclasses the network transport, not `httpx2.MockTransport`, so that the cassette doesn't record the answer.
    """

    def __init__(self, response: httpx2.Response) -> None:
        super().__init__()
        self.responses = [response]

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        return self.responses.pop()


_ISSUED_MESSAGE_ID = 'msg_0f3a9c1e7b5d2a4800695c1e2c9f7481969e0a1b2c3d4e5f60'
_ISSUED_FUNCTION_CALL_ID = 'fc_0f3a9c1e7b5d2a4800695c1e2d1a8c81969e0a1b2c3d4e5f60'
_ISSUED_CALL_ID = 'call_Q7mZ2xK9vLp4sT6wY8bN3dRf'

_RESENT_WITH_ISSUED_IDS: dict[str, list[dict[str, object]]] = {
    'text': [
        {
            'role': 'assistant',
            'id': _ISSUED_MESSAGE_ID,
            'content': [{'type': 'output_text', 'text': 'Partial', 'annotations': list[object]()}],
            'type': 'message',
            'status': 'completed',
        }
    ],
    'first-function-call': [
        {
            'name': 'lookup',
            'arguments': '{}',
            'call_id': _ISSUED_CALL_ID,
            'type': 'function_call',
            'id': _ISSUED_FUNCTION_CALL_ID,
        },
        {
            'type': 'function_call_output',
            'call_id': _ISSUED_CALL_ID,
            'output': 'The tool call was interrupted before a result was produced.',
        },
    ],
}


@pytest.mark.parametrize(
    'cut_off,item_ids',
    [
        pytest.param('text', [('msg_cut', _ISSUED_MESSAGE_ID)], id='text'),
        pytest.param(
            'first-function-call',
            [('fc_cut', _ISSUED_FUNCTION_CALL_ID), ('call_cut', _ISSUED_CALL_ID)],
            id='first-function-call',
        ),
    ],
)
async def test_openai_previous_response_id_auto_resends_after_openai_refuses_the_response(
    allow_model_requests: None,
    openai_api_key: str,
    request_capture: RequestCapture,
    cut_off: str,
    item_ids: list[tuple[str, str]],
):
    """OpenAI refuses to continue from a response it doesn't hold, and accepts the request sent once more with the
    cut-off turn, and its item IDs, as input.

    The cut-off turn is scripted, with IDs OpenAI never issued, since no real provider drops a stream on demand. Only
    the two requests after it are in the cassette.
    """
    response_id = 'resp_0f3a9c1e7b5d2a4800695c1e2b3d4c81969e0a1b2c3d4e5f60'
    scripted = httpx2.AsyncClient(transport=_ScriptedTransport(_cut_off_turn(cut_off, response_id, item_ids)))
    agent = Agent(model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'))

    @agent.tool_plain
    def lookup() -> str:
        return 'known value'  # pragma: no cover

    async with AsyncOpenAI(api_key='test', http_client=scripted, max_retries=0) as client:
        model = OpenAIResponsesModel('gpt-6.1-sol', provider=OpenAIProvider(openai_client=client))
        with capture_run_messages() as history, pytest.raises(ModelAPIError):
            async with agent.run_stream('Look up a value', model=model) as result:
                await result.get_output()

    async with AsyncOpenAI(api_key=openai_api_key, http_client=request_capture.client, max_retries=0) as client:
        model = OpenAIResponsesModel('gpt-6.1-sol', provider=OpenAIProvider(openai_client=client))
        continued = await agent.run(
            'Reply with the single word: done.',
            model=model,
            message_history=history,
            # A new tool call would take a further request.
            model_settings=OpenAIResponsesModelSettings(tool_choice='none'),
        )

    refused, resent = request_capture.bodies('/responses')
    assert refused['previous_response_id'] == response_id
    assert 'previous_response_id' not in resent
    assert resent['input'] == [
        {'role': 'user', 'content': 'Look up a value'},
        *_RESENT_WITH_ISSUED_IDS[cut_off],
        {'role': 'user', 'content': 'Reply with the single word: done.'},
    ]
    assert continued.output == snapshot('done')


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize(
    'second_failure',
    [
        _refusal('more-calls'),
        httpx2.Response(500, json={'error': {'message': 'Server error.'}}, headers={'x-should-retry': 'false'}),
    ],
    ids=['refused', 'server-error'],
)
async def test_openai_previous_response_id_auto_raises_the_first_refusal_when_the_resend_fails(
    allow_model_requests: None, second_failure: httpx2.Response
):
    """The request is sent once more, not until it succeeds, and the caller gets the first refusal.

    A mock transport stands in for a cassette: no real provider drops a stream on demand.
    """
    transport = _ConversationTransport(
        turns=[_cut_off_turn('text'), _refusal('not-stored'), second_failure], conversation_items=[]
    )

    with pytest.raises(ModelHTTPError) as exc_info:
        await _continue_after_cut_off(transport)

    assert exc_info.value.status_code == 400
    assert exc_info.value.body == _REFUSALS['not-stored'][1]
    assert len(transport.bodies) == 3


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_previous_response_id_auto_raises_the_first_refusal_when_a_file_is_gone_for_the_resend(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
):
    """The resend holds the cut-off turn's file, which the refused request left out, so it's downloaded again. When
    that fails, the caller gets the refusal, and a `FallbackModel` moves on.

    Not a VCR test: no real provider drops a stream on demand, or expires a file link between two requests.
    """
    downloads: list[DocumentUrl] = []

    async def download_once(item: DocumentUrl, **kwargs: object) -> dict[str, str]:
        downloads.append(item)
        if len(downloads) > 1:
            request = httpx2.Request('GET', item.url)
            raise httpx2.HTTPStatusError('Link expired', request=request, response=httpx2.Response(403))
        return {'data': 'data:text/plain;base64,aGk=', 'data_type': 'txt'}

    monkeypatch.setattr('pydantic_ai.models.openai._responses_model._download_item', download_once)
    transport = _ConversationTransport(
        turns=[_cut_off_turn('text'), _refusal('not-stored'), _refusal('not-stored')], conversation_items=[]
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5.5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'))
        prompt = ['Summarize this', DocumentUrl('https://example.com/notes.txt', force_download=True)]
        with capture_run_messages() as history, pytest.raises(ModelAPIError):
            async with agent.run_stream(prompt, model=model) as result:
                await result.get_output()

        with pytest.raises(ModelHTTPError) as exc_info:
            await agent.run('Continue', model=model, message_history=history)
        fallback = FallbackModel(model, TestModel(custom_output_text='fell back'))
        continued = await agent.run('Continue', model=fallback, message_history=history)

    assert exc_info.value.body == _REFUSALS['not-stored'][1]
    assert continued.output == 'fell back'
    assert len(downloads) == 3
    assert [body.get('previous_response_id') for body in transport.bodies] == [None, 'resp_cut', 'resp_cut']


@pytest.mark.vcr(ignore_hosts=['test.openai.azure.com'])
@pytest.mark.parametrize('mode', ['run', 'stream', 'fallback'])
async def test_openai_previous_response_id_auto_raises_the_first_refusal_when_azure_filters_the_resend(
    allow_model_requests: None, mode: str
):
    """With the resend turned on for Azure, an Azure content filter refusal of the resend is returned as a response,
    not raised. The caller still gets the first refusal, so a `FallbackModel` moves on to its next model.

    A mock transport stands in for a cassette: no real provider drops a stream on demand.
    """
    content_filter = httpx2.Response(400, json={'error': {'code': 'content_filter', 'message': 'Filtered.'}})
    transport = _ConversationTransport(
        turns=[_cut_off_turn('text'), _refusal('not-stored'), content_filter], conversation_items=[]
    )
    async with AsyncAzureOpenAI(
        api_key='test',
        azure_endpoint='https://test.openai.azure.com',
        api_version='v1',
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(transport.handle)),
    ) as azure_client:
        model = OpenAIResponsesModel(
            'gpt-5',
            provider=AzureProvider(openai_client=azure_client),
            profile=OpenAIModelProfile(openai_responses_rejects_cut_off_previous_response=True),
        )
        settings = OpenAIResponsesModelSettings(openai_previous_response_id='auto')
        agent = Agent(model, model_settings=settings)
        with capture_run_messages() as history, pytest.raises(ModelAPIError):
            async with agent.run_stream('Look up a value') as result:
                await result.get_output()

        if mode == 'fallback':
            fallback = FallbackModel(model, TestModel(custom_output_text='fallback'))
            continued = await agent.run('Continue', message_history=history, model=fallback)
            assert continued.output == 'fallback'
        else:
            with pytest.raises(ModelHTTPError) as exc_info:
                if mode == 'stream':
                    async with agent.run_stream('Continue', message_history=history) as result:
                        await result.get_output()  # pragma: no cover
                else:
                    await agent.run('Continue', message_history=history)
            assert exc_info.value.body == _REFUSALS['not-stored'][1]

    assert len(transport.bodies) == 3


@pytest.mark.vcr(ignore_hosts=['test.openai.azure.com', 'compatible.example.com'])
@pytest.mark.parametrize('fallback', [False, True], ids=['run', 'fallback'])
@pytest.mark.parametrize('endpoint', ['azure', 'compatible'])
async def test_openai_previous_response_id_auto_does_not_resend_outside_openai(
    allow_model_requests: None, endpoint: str, fallback: bool
):
    """The refusal is only known to happen on OpenAI, so elsewhere it is raised after one request, and a
    `FallbackModel` moves on to its next model.

    A mock transport stands in for a cassette: no real provider drops a stream on demand.
    """
    transport = _ConversationTransport(turns=[_cut_off_turn('text'), _refusal('not-stored')], conversation_items=[])
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(transport.handle))
    openai_client = (
        AsyncAzureOpenAI(
            api_key='test',
            azure_endpoint='https://test.openai.azure.com',
            api_version='v1',
            http_client=http_client,
        )
        if endpoint == 'azure'
        else AsyncOpenAI(api_key='test', base_url='https://compatible.example.com/v1', http_client=http_client)
    )
    async with openai_client:
        provider = (
            AzureProvider(openai_client=openai_client)
            if isinstance(openai_client, AsyncAzureOpenAI)
            else OllamaProvider(openai_client=openai_client)
        )
        model = OpenAIResponsesModel('gpt-5', provider=provider)
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'))
        with capture_run_messages() as history, pytest.raises(ModelAPIError):
            async with agent.run_stream('Look up a value') as result:
                await result.get_output()

        if fallback:
            fallback_model = FallbackModel(model, TestModel(custom_output_text='fallback'))
            continued = await agent.run('Continue', message_history=history, model=fallback_model)
            assert continued.output == 'fallback'
        else:
            with pytest.raises(ModelHTTPError) as exc_info:
                await agent.run('Continue', message_history=history)
            assert exc_info.value.body == _REFUSALS['not-stored'][1]

    assert [body.get('previous_response_id') for body in transport.bodies] == [None, 'resp_cut']


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('after_completed_turn', [False, True], ids=['first-response', 'after-completed-turn'])
async def test_openai_previous_response_id_auto_resends_without_any_cut_off_response(
    allow_model_requests: None, after_completed_turn: bool
):
    """When the resend is cut off too, the next one leaves out both responses, not only the one just refused.

    A mock transport stands in for a cassette: no real provider drops a stream on demand.
    """
    turns = [
        _cut_off_turn('text', 'resp_cut_1'),
        _refusal('not-stored'),
        _cut_off_turn('text', 'resp_cut_2'),
        _refusal('not-stored'),
        httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
    ]
    if after_completed_turn:
        turns.insert(0, httpx2.Response(200, json=_FINAL_MESSAGE_JSON))
    transport = _ConversationTransport(turns=turns, conversation_items=[])
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'))
        history = (await agent.run('First turn')).all_messages() if after_completed_turn else []

        for prompt in ['Second turn', 'Third turn']:
            with capture_run_messages() as messages, pytest.raises(ModelAPIError):
                async with agent.run_stream(prompt, message_history=history) as result:
                    await result.get_output()
            history = list(messages)

        await agent.run('Fourth turn', message_history=history)

    refused, resent = transport.bodies[-2:]
    assert refused['previous_response_id'] == 'resp_cut_2'
    assert resent.get('previous_response_id') == ('resp_final' if after_completed_turn else None)


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize(
    ('extra_body', 'named_id'),
    [
        ({'previous_response_id': 'resp_seed'}, 'resp_seed'),
        ({'input': 'Continue'}, 'resp_cut'),
        ({'conversation': 'conv_1'}, 'resp_cut'),
    ],
    ids=['previous-response-id', 'input', 'conversation'],
)
async def test_openai_previous_response_id_auto_does_not_resend_over_extra_body(
    allow_model_requests: None, extra_body: dict[str, str], named_id: str
):
    """An ID in `extra_body` replaces the chain's, and an `input` there replaces the request's, so a resend would name
    the ID all the same or lose the history. A `conversation` there can't be combined with the chain's ID, and a resend
    without the ID would write into it. The refusal is raised after one request.

    A mock transport stands in for a cassette: no real provider drops a stream on demand.
    """
    transport = _ConversationTransport(
        turns=[_cut_off_turn('text'), _refusal('not-stored'), httpx2.Response(200, json=_FINAL_MESSAGE_JSON)],
        conversation_items=[],
    )

    with pytest.raises(ModelHTTPError):
        await _continue_after_cut_off(
            transport, continuation_settings=OpenAIResponsesModelSettings(extra_body=extra_body)
        )

    assert [body.get('previous_response_id') for body in transport.bodies] == [None, named_id]


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_previous_response_id_auto_resends_when_another_endpoint_shares_the_id(allow_model_requests: None):
    """The cut-off response looked up is the one the chain continued from, not a later one from another endpoint
    with the same ID.

    A mock transport stands in for a cassette: no real provider drops a stream on demand.
    """
    transport = _ConversationTransport(
        turns=[_cut_off_turn('text'), _refusal('not-stored'), httpx2.Response(200, json=_FINAL_MESSAGE_JSON)],
        conversation_items=[],
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'))
        with capture_run_messages() as history, pytest.raises(ModelAPIError):
            async with agent.run_stream('Look up a value') as result:
                await result.get_output()
        foreign = ModelResponse(
            parts=[TextPart('From elsewhere')],
            provider_name='openai',
            provider_url='https://compatible.example.com/v1',
            provider_response_id='resp_cut',
            finish_reason='stop',
        )

        await agent.run('Continue', message_history=[*history, foreign])

    assert [body.get('previous_response_id') for body in transport.bodies] == [None, 'resp_cut', None]


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('response_id', ['resp_cut', 'resp_seed'], ids=['the-cut-off-response', 'another-response'])
async def test_openai_previous_response_id_set_by_the_caller_is_not_resent(
    allow_model_requests: None, response_id: str
):
    """With a response ID the caller set, a refusal is raised.

    A mock transport stands in for a cassette: no real provider drops a stream on demand.
    """
    transport = _ConversationTransport(turns=[_cut_off_turn('text'), _refusal('not-stored')], conversation_items=[])

    with pytest.raises(ModelHTTPError):
        await _continue_after_cut_off(
            transport, continuation_settings=OpenAIResponsesModelSettings(openai_previous_response_id=response_id)
        )

    # A concrete ID is only a seed: the response in the history is continued from either way.
    assert [body.get('previous_response_id') for body in transport.bodies] == [None, 'resp_cut']


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_previous_response_id_auto_does_not_resend_without_a_response_to_continue_from(
    allow_model_requests: None,
):
    """A refused request that continued from no response is raised.

    A mock transport stands in for a cassette: the refusal is scripted.
    """
    transport = _ConversationTransport(turns=[_refusal('not-stored')], conversation_items=[])
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'))

        with pytest.raises(ModelHTTPError):
            await agent.run('First turn')

    assert len(transport.bodies) == 1


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('after_completed_turn', [False, True], ids=['first-response', 'after-completed-turn'])
async def test_openai_previous_response_id_auto_resend_does_not_compare_against_the_cut_off_response(
    allow_model_requests: None, after_completed_turn: bool
):
    """Prompt cache diagnostics name a response too, so the resent request leaves the cut-off one out of them.

    A mock transport stands in for a cassette: no real provider drops a stream on demand.
    """
    turns = [_cut_off_turn('text'), _refusal('not-stored'), httpx2.Response(200, json=_FINAL_MESSAGE_JSON)]
    if after_completed_turn:
        turns.insert(0, httpx2.Response(200, json=_FINAL_MESSAGE_JSON))
    transport = _ConversationTransport(turns=turns, conversation_items=[])

    await _continue_after_cut_off(transport, after_completed_turn=after_completed_turn, model_name='gpt-5.6-sol')

    refused, resent = transport.bodies[-2:]
    assert refused['prompt_cache_options']['comparison_response_id'] == 'resp_cut'
    compared = resent.get('prompt_cache_options', {}).get('comparison_response_id')
    assert compared == ('resp_final' if after_completed_turn else None)


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_previous_response_id_auto_does_not_resend_other_failures(allow_model_requests: None):
    """Only a 400 is a refusal.

    A mock transport stands in for a cassette: no real provider drops a stream on demand.
    """
    transport = _ConversationTransport(
        turns=[_cut_off_turn('text'), httpx2.Response(422, json={'error': {'message': 'Invalid.'}})],
        conversation_items=[],
    )

    with pytest.raises(ModelHTTPError):
        await _continue_after_cut_off(transport)

    assert len(transport.bodies) == 2


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('refused', [False, True], ids=['accepted', 'refused'])
async def test_openai_previous_response_id_auto_continues_from_a_response_whose_stream_ended_early(
    allow_model_requests: None, refused: bool
):
    """A stream that ends without its terminal event leaves an `'incomplete'` response the run still acts on, and the
    next request continues from it. A refusal of that request, other than for a response OpenAI no longer has, is raised.

    A mock transport stands in for a cassette: no real provider ends a stream early on demand.
    """
    transport = _ConversationTransport(
        turns=[
            httpx2.Response(
                200,
                content=_lookup_call_events('resp_001', 'call_1', completed=False),
                headers={'content-type': 'text/event-stream'},
            ),
            _refusal('more-calls') if refused else httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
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
        with pytest.raises(ModelHTTPError) if refused else nullcontext():
            await agent.run('Continue', message_history=history)

    assert len(transport.bodies) == 2
    assert transport.bodies[1]['previous_response_id'] == 'resp_001'
    assert transport.bodies[1]['input'] == [
        {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'known value'},
        {'role': 'user', 'content': 'Continue'},
    ]


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_conversation_id_sends_only_the_history_after_a_cut_off_response(allow_model_requests: None):
    """A conversation that holds a cut-off response gets what the history holds: only the conversation's items are
    looked up, the response itself isn't retrieved, and a refusal is raised.

    A mock transport stands in for a cassette: no real provider drops a stream on demand.
    """
    transport = _ConversationTransport(
        turns=[
            httpx2.Response(
                200,
                stream=_DroppedStream(_lookup_call_events('resp_001', 'call_1', completed=False)),
                headers={'content-type': 'text/event-stream'},
            ),
            _refusal('more-calls'),
        ],
        conversation_items=_COMMITTED_LOOKUP_CALL,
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

        with pytest.raises(ModelHTTPError):
            await agent.run('Continue', message_history=history)

    # The transport records every GET here, so this also shows that the response wasn't retrieved.
    assert transport.item_lookups == snapshot(
        ['https://api.openai.com/v1/conversations/conv_1/items?limit=100&order=desc']
    )
    assert len(transport.bodies) == 2
    assert transport.bodies[1]['input'] == [
        {
            'type': 'function_call_output',
            'call_id': 'call_1',
            'output': 'The tool call was interrupted before a result was produced.',
        },
        {'role': 'user', 'content': 'Continue'},
    ]


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('refused', [False, True], ids=['accepted', 'refused'])
@pytest.mark.parametrize(
    ('created_with', 'finish_reason'),
    [({'background': True}, None), ({'transport': 'websocket', 'store': True}, None), ({}, 'stop')],
    ids=['background', 'websocket', 'finished'],
)
async def test_openai_previous_response_id_auto_does_not_resend_for_other_interrupted_responses(
    allow_model_requests: None, created_with: dict[str, object], finish_reason: FinishReason | None, refused: bool
):
    """A cut-off response created over a WebSocket or in the background, or one that reported a finish reason, is
    continued from, and a refusal, other than for a response OpenAI no longer has, is raised.

    The history of a dropped HTTP stream is marked that way. A mock transport stands in for a cassette: no real
    provider drops a stream on demand.
    """
    transport = _ConversationTransport(
        turns=[
            httpx2.Response(
                200,
                stream=_DroppedStream(_lookup_call_events('resp_001', 'call_1', completed=False)),
                headers={'content-type': 'text/event-stream'},
            ),
            _refusal('more-calls') if refused else httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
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
        details = {**(cut_off.provider_details or {}), **created_with}
        marked = replace(cut_off, provider_details=details, finish_reason=finish_reason)
        with pytest.raises(ModelHTTPError) if refused else nullcontext():
            await agent.run('Continue', message_history=[*history[:-1], marked])

    assert [body.get('previous_response_id') for body in transport.bodies] == [None, 'resp_001']


_IMAGE_CALL_ITEM: dict[str, object] = {
    'type': 'image_generation_call',
    'id': 'ig_gone',
    'status': 'completed',
    'result': 'aW1hZ2U=',
}
_IMAGE_TURN_JSON: dict[str, object] = {
    **_FINAL_MESSAGE_JSON,
    'id': 'resp_image',
    'output': [_IMAGE_CALL_ITEM, *_FINAL_MESSAGE_JSON['output']],
}


def _turn(response: Mapping[str, object], *, stream: bool) -> httpx2.Response:
    """`response` as a completed turn, as a server-sent event stream if `stream`."""
    if not stream:
        return httpx2.Response(200, json=response)
    message_item = _FINAL_MESSAGE_JSON['output'][0]
    events: list[dict[str, object]] = [
        {'type': 'response.created', 'response': {**response, 'status': 'in_progress', 'output': []}},
        {'type': 'response.output_item.added', 'output_index': 0, 'item': {**message_item, 'content': []}},
        {
            'type': 'response.output_text.delta',
            'output_index': 0,
            'item_id': message_item['id'],
            'content_index': 0,
            'delta': 'done',
            'logprobs': [],
        },
        {'type': 'response.output_item.done', 'output_index': 0, 'item': message_item},
        {'type': 'response.completed', 'response': response},
    ]
    return httpx2.Response(
        200,
        content=_sse(*({**event, 'sequence_number': i} for i, event in enumerate(events))),
        headers={'content-type': 'text/event-stream'},
    )


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('stream', [False, True], ids=['run', 'stream'])
async def test_openai_previous_response_id_auto_resends_the_history_when_the_response_is_gone(
    allow_model_requests: None, stream: bool
):
    """A response OpenAI no longer has is answered by sending the whole history once, without image generation
    calls, which OpenAI would look up by ID. The next request continues from the new response as usual.

    Not a VCR test: a scripted refusal stands in for OpenAI deleting a response.
    """
    new_response = {**_FINAL_MESSAGE_JSON, 'id': 'resp_new'}
    transport = _ConversationTransport(
        turns=[
            httpx2.Response(200, json=_IMAGE_TURN_JSON),
            _refusal('not-stored'),
            _turn(new_response, stream=stream),
            httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
            httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
        ],
        conversation_items=[],
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'))
        first = await agent.run('First turn')
        if stream:
            async with agent.run_stream('Second turn', message_history=first.all_messages()) as second:
                assert await second.get_output() == 'done'
        else:
            second = await agent.run('Second turn', message_history=first.all_messages())
        await agent.run('Third turn', message_history=second.all_messages())
        # The same model still sends image generation calls in a request that isn't a resend.
        await Agent(model).run('Third turn', message_history=first.all_messages())

    assert [body.get('previous_response_id') for body in transport.bodies] == [
        None,
        'resp_image',
        None,
        'resp_new',
        None,
    ]
    resent, unrelated = transport.bodies[2], transport.bodies[4]
    assert [item.get('type', item.get('role')) for item in resent['input']] == ['user', 'message', 'user']
    assert 'image_generation_call' in [item.get('type') for item in unrelated['input']]


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize(
    'second_failure',
    [
        _refusal('more-calls'),
        _refusal('not-stored'),
        httpx2.Response(500, json={'error': {'message': 'Server error.'}}, headers={'x-should-retry': 'false'}),
    ],
    ids=['refused', 'not-found', 'server-error'],
)
async def test_openai_previous_response_id_auto_raises_the_first_error_when_the_full_resend_fails(
    allow_model_requests: None, second_failure: httpx2.Response
):
    """Not a VCR test: a scripted refusal stands in for OpenAI deleting a response."""
    transport = _ConversationTransport(
        turns=[httpx2.Response(200, json=_FINAL_MESSAGE_JSON), _refusal('not-stored'), second_failure],
        conversation_items=[],
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'))
        history = (await agent.run('First turn')).all_messages()
        with pytest.raises(ModelHTTPError) as exc_info:
            await agent.run('Second turn', message_history=history)

    assert exc_info.value.body == _REFUSALS['not-stored'][1]
    assert len(transport.bodies) == 3


@pytest.mark.vcr(ignore_hosts=['test.openai.azure.com'])
async def test_openai_previous_response_id_auto_raises_the_first_error_when_azure_filters_the_full_resend(
    allow_model_requests: None,
):
    """Not a VCR test: a scripted refusal stands in for OpenAI deleting a response."""
    content_filter = httpx2.Response(400, json={'error': {'code': 'content_filter', 'message': 'Filtered.'}})
    transport = _ConversationTransport(
        turns=[httpx2.Response(200, json=_FINAL_MESSAGE_JSON), _refusal('not-stored'), content_filter],
        conversation_items=[],
    )
    async with AsyncAzureOpenAI(
        api_key='test',
        azure_endpoint='https://test.openai.azure.com',
        api_version='v1',
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(transport.handle)),
    ) as azure_client:
        model = OpenAIResponsesModel(
            'gpt-5',
            provider=AzureProvider(openai_client=azure_client),
            profile=OpenAIModelProfile(openai_responses_rejects_cut_off_previous_response=True),
        )
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'))
        history = (await agent.run('First turn')).all_messages()
        with pytest.raises(ModelHTTPError) as exc_info:
            await agent.run('Second turn', message_history=history)

    assert exc_info.value.body == _REFUSALS['not-stored'][1]
    assert len(transport.bodies) == 3


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('case', ['concrete-id', 'extra-body', 'input-in-extra-body', 'flag-off', 'other-400'])
async def test_openai_previous_response_id_does_not_resend_the_history(allow_model_requests: None, case: str):
    """Not a VCR test: a scripted refusal stands in for OpenAI deleting a response."""
    transport = _ConversationTransport(
        turns=[
            httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
            _refusal('more-calls' if case == 'other-400' else 'not-stored'),
            httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
        ],
        conversation_items=[],
    )
    settings = OpenAIResponsesModelSettings(openai_previous_response_id='auto')
    if case == 'concrete-id':
        settings['openai_previous_response_id'] = 'resp_seed'
    elif case == 'extra-body':
        settings['extra_body'] = {'previous_response_id': 'resp_seed'}
    elif case == 'input-in-extra-body':
        settings['extra_body'] = {'input': 'Second turn'}
    profile = (
        OpenAIModelProfile(openai_responses_rejects_cut_off_previous_response=False) if case == 'flag-off' else None
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client), profile=profile)
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'))
        history = (await agent.run('First turn')).all_messages()
        with pytest.raises(ModelHTTPError):
            await agent.run('Second turn', message_history=history, model_settings=settings)

    assert len(transport.bodies) == 2
    assert transport.bodies[1]['previous_response_id'] == ('resp_seed' if case == 'extra-body' else 'resp_final')


def _image_gone(image_id: str = 'ig_gone') -> httpx2.Response:
    error = {'message': f"Item with id '{image_id}' not found.", 'type': 'invalid_request_error', 'param': 'input'}
    return httpx2.Response(404, json={'error': error})


_REASONING_IMAGE_TURN_JSON: dict[str, object] = {
    **_IMAGE_TURN_JSON,
    'output': [
        {'type': 'reasoning', 'id': 'rs_image', 'summary': [], 'encrypted_content': 'opaque'},
        _IMAGE_CALL_ITEM,
        *_FINAL_MESSAGE_JSON['output'],
    ],
}


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('stream', [False, True], ids=['run', 'stream'])
async def test_openai_responses_resends_without_a_deleted_image_generation_call(
    allow_model_requests: None, stream: bool
):
    """A request refused for an image generation call OpenAI no longer has is sent once more without image calls,
    and every later request that holds the image is sent twice.

    Not a VCR test: a scripted refusal stands in for OpenAI deleting a response.
    """
    transport = _ConversationTransport(
        turns=[
            httpx2.Response(200, json=_REASONING_IMAGE_TURN_JSON),
            _image_gone(),
            _turn(_FINAL_MESSAGE_JSON, stream=stream),
            _image_gone(),
            httpx2.Response(200, json=_FINAL_MESSAGE_JSON),
        ],
        conversation_items=[],
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model)
        first = await agent.run('First turn')
        if stream:
            async with agent.run_stream('Second turn', message_history=first.all_messages()) as second:
                assert await second.get_output() == 'done'
        else:
            second = await agent.run('Second turn', message_history=first.all_messages())
        await agent.run('Third turn', message_history=second.all_messages())

    sent_images = ['image_generation_call' in [item.get('type') for item in body['input']] for body in transport.bodies]
    assert sent_images == [False, True, False, True, False]
    assert [item.get('type', item.get('role')) for item in transport.bodies[2]['input']] == [
        'user',
        'reasoning',
        'message',
        'user',
    ]


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_responses_resend_without_image_calls_keeps_the_previous_response_id(allow_model_requests: None):
    """Not a VCR test: a scripted refusal stands in for OpenAI deleting a response."""
    transport = _ConversationTransport(
        turns=[_image_gone(), httpx2.Response(200, json=_FINAL_MESSAGE_JSON)], conversation_items=[]
    )
    history = with_history_digests(
        [
            ModelRequest.user_text_prompt('First turn'),
            ModelResponse(
                parts=[
                    NativeToolCallPart(tool_name='image_generation', tool_call_id='ig_gone', provider_name='openai')
                ],
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
            ),
        ]
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='resp_seed'))
        await agent.run('Second turn', message_history=history)

    assert [body.get('previous_response_id') for body in transport.bodies] == ['resp_seed', 'resp_seed']


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize(
    'case',
    [
        'id-not-sent',
        'other-404',
        'flag-off',
        'input-in-extra-body',
        'conversation-in-extra-body',
        'previous-response-id-in-extra-body',
        'conversation',
    ],
)
async def test_openai_responses_does_not_resend_without_image_calls(allow_model_requests: None, case: str):
    """Not a VCR test: a scripted refusal stands in for OpenAI deleting a response."""
    refusals = {
        'id-not-sent': _image_gone('ig_other'),
        'other-404': httpx2.Response(404, json={'error': {'message': 'No such model.'}}),
    }
    transport = _ConversationTransport(
        turns=[httpx2.Response(200, json=_IMAGE_TURN_JSON), refusals.get(case, _image_gone())],
        conversation_items=[],
    )
    settings = OpenAIResponsesModelSettings()
    if case == 'input-in-extra-body':
        settings['extra_body'] = {'input': 'Second turn'}
    elif case == 'conversation-in-extra-body':
        settings['extra_body'] = {'conversation': 'conv_1'}
    elif case == 'previous-response-id-in-extra-body':
        settings['extra_body'] = {'previous_response_id': 'resp_mine'}
    elif case == 'conversation':
        settings['openai_conversation_id'] = 'conv_1'
    profile = (
        OpenAIModelProfile(openai_responses_rejects_cut_off_previous_response=False) if case == 'flag-off' else None
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client), profile=profile)
        agent = Agent(model)
        history = (await agent.run('First turn')).all_messages()
        with pytest.raises(ModelHTTPError):
            await agent.run('Second turn', message_history=history, model_settings=settings)

    assert len(transport.bodies) == 2


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize(
    'second_failure',
    [
        _refusal('more-calls'),
        _refusal('not-stored'),
        _image_gone(),
        httpx2.Response(500, json={'error': {'message': 'Server error.'}}, headers={'x-should-retry': 'false'}),
    ],
    ids=['refused', 'response-not-found', 'image-not-found', 'server-error'],
)
async def test_openai_responses_raises_the_first_error_when_the_resend_without_image_calls_fails(
    allow_model_requests: None, second_failure: httpx2.Response
):
    """Not a VCR test: a scripted refusal stands in for OpenAI deleting a response."""
    transport = _ConversationTransport(
        turns=[httpx2.Response(200, json=_IMAGE_TURN_JSON), _image_gone(), second_failure], conversation_items=[]
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client))
        agent = Agent(model)
        history = (await agent.run('First turn')).all_messages()
        with pytest.raises(ModelHTTPError) as exc_info:
            await agent.run('Second turn', message_history=history)

    assert exc_info.value.status_code == 404
    assert 'ig_gone' in str(exc_info.value.body)
    assert len(transport.bodies) == 3


@pytest.mark.vcr(ignore_hosts=['test.openai.azure.com'])
async def test_openai_responses_raises_the_first_error_when_azure_filters_the_resend_without_image_calls(
    allow_model_requests: None,
):
    """Not a VCR test: a scripted refusal stands in for OpenAI deleting a response."""
    content_filter = httpx2.Response(400, json={'error': {'code': 'content_filter', 'message': 'Filtered.'}})
    transport = _ConversationTransport(
        turns=[httpx2.Response(200, json=_IMAGE_TURN_JSON), _image_gone(), content_filter], conversation_items=[]
    )
    async with AsyncAzureOpenAI(
        api_key='test',
        azure_endpoint='https://test.openai.azure.com',
        api_version='v1',
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(transport.handle)),
    ) as azure_client:
        model = OpenAIResponsesModel(
            'gpt-5',
            provider=AzureProvider(openai_client=azure_client),
            profile=OpenAIModelProfile(openai_responses_rejects_cut_off_previous_response=True),
        )
        agent = Agent(model)
        history = (await agent.run('First turn')).all_messages()
        with pytest.raises(ModelHTTPError) as exc_info:
            await agent.run('Second turn', message_history=history)

    assert exc_info.value.status_code == 404
    assert len(transport.bodies) == 3


@pytest.mark.moves_cache_prefix(reason='the resend leaves out an image generation call OpenAI no longer has')
async def test_openai_responses_resends_a_generated_image_turn_after_the_response_is_deleted(
    allow_model_requests: None, openai_api_key: str, request_capture: RequestCapture
):
    """OpenAI refuses a generated image's ID once the response that made it is deleted, and accepts the request sent
    once more without the image generation call.
    """
    async with AsyncOpenAI(
        api_key=openai_api_key, http_client=request_capture.client, max_retries=0, timeout=300
    ) as client:
        model = OpenAIResponsesModel('gpt-6-luna', provider=OpenAIProvider(openai_client=client))
        agent = Agent(
            model,
            # The model sometimes replies to an image request with no text, which only an image output accepts.
            output_type=[str, BinaryImage],
            capabilities=[
                NativeTool(
                    ImageGenerationTool(
                        size='1024x1024',
                        output_format='jpeg',
                        output_compression=10,
                        provider_settings={'openai': {'quality': 'low'}},
                    )
                )
            ],
            model_settings=OpenAIResponsesModelSettings(max_retries=0),
        )
        first = await agent.run(
            'Generate an image of a red circle, then reply with the single word: done.',
            usage_limits=UsageLimits(request_limit=1),
        )
        [image_call] = [
            part
            for part in first.response.parts
            if isinstance(part, NativeToolCallPart) and part.tool_name == ImageGenerationTool.kind
        ]
        response_id = first.response.provider_response_id
        assert response_id is not None
        await client.responses.delete(response_id)

        second = await agent.run(
            'Reply with the single word: done.',
            message_history=first.all_messages(),
            usage_limits=UsageLimits(request_limit=1),
        )

    _, refused, resent = request_capture.bodies('/responses')
    refused_input, resent_input = refused['input'], resent['input']
    assert isinstance(refused_input, list) and isinstance(resent_input, list)
    assert 'previous_response_id' not in refused
    assert [
        item.get('id')
        for item in refused_input
        if isinstance(item, dict) and item.get('type') == 'image_generation_call'
    ] == [image_call.tool_call_id]
    assert [
        item for item in resent_input if isinstance(item, dict) and item.get('type') == 'image_generation_call'
    ] == []
    assert second.output == snapshot('done')


@pytest.mark.moves_cache_prefix(reason='the resend replaces a response OpenAI no longer has with the history')
async def test_openai_previous_response_id_auto_resends_the_history_after_the_response_is_deleted(
    allow_model_requests: None, openai_api_key: str, request_capture: RequestCapture
):
    """OpenAI answers `previous_response_not_found` for a deleted response, and accepts the whole history.

    A deleted response stands in for one OpenAI no longer keeps.
    """
    async with AsyncOpenAI(
        api_key=openai_api_key, http_client=request_capture.client, max_retries=0, timeout=300
    ) as client:
        model = OpenAIResponsesModel('gpt-6-luna', provider=OpenAIProvider(openai_client=client))
        agent = Agent(
            model,
            model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto', max_retries=0),
        )
        first = await agent.run('Reply with the single word: one.', usage_limits=UsageLimits(request_limit=1))
        response_id = first.response.provider_response_id
        assert response_id is not None
        await client.responses.delete(response_id)

        second = await agent.run(
            'Reply with the single word: done.',
            message_history=first.all_messages(),
            usage_limits=UsageLimits(request_limit=1),
        )

    _, refused, resent = request_capture.bodies('/responses')
    resent_input = resent['input']
    assert isinstance(resent_input, list)
    assert refused['previous_response_id'] == response_id
    assert 'previous_response_id' not in resent
    assert [item.get('type', item.get('role')) for item in resent_input if isinstance(item, dict)] == [
        'user',
        'reasoning',
        'message',
        'user',
    ]
    assert second.output == snapshot('done')
