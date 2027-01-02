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
from pydantic import TypeAdapter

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
from pydantic_ai.messages import (
    INTERRUPTED_TOOL_RETURN_CONTENT,
    ModelMessage,
    ModelRequestPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDefinition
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


@pytest.mark.moves_cache_prefix(reason='the resend puts outputs before the new prompt of a refused request')
async def test_openai_conversation_id_answers_calls_the_history_lost(
    allow_model_requests: None, openai_api_key: str, request_capture: RequestCapture
):
    """A run that stops reading its stream at the first of three parallel calls holds that one only, and OpenAI
    refuses the continuation until the other two have outputs. It accepts the request sent once more with them.

    While recording, the cassette reads the whole stream before the client sees it, so OpenAI completes the response.
    """

    async def stop_at_first_call(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:  # pragma: no branch
            # The first event starts the first call, as the model replies with calls only.
            if isinstance(event, PartStartEvent) and isinstance(event.part, ToolCallPart):  # pragma: no branch
                raise _ToolCallStarted

    async with AsyncOpenAI(api_key=openai_api_key, http_client=request_capture.client, max_retries=0) as client:
        conversation_id = (await client.conversations.create()).id
        try:
            agent = Agent(
                OpenAIResponsesModel('gpt-6-luna', provider=OpenAIProvider(openai_client=client)),
                instructions='Look up alpha, beta and gamma with three `lookup` calls in parallel, before you answer.',
                model_settings=OpenAIResponsesModelSettings(
                    openai_conversation_id=conversation_id, openai_reasoning_effort='none'
                ),
            )

            @agent.tool_plain
            def lookup(name: str) -> str:
                return 'known value'  # pragma: no cover

            with capture_run_messages() as history, pytest.raises(_ToolCallStarted):
                await agent.run('Look them up.', event_stream_handler=stop_at_first_call)

            interrupted = message(history, ModelResponse, index=-1)
            assert (interrupted.state, interrupted.finish_reason) == ('interrupted', None)
            [call] = [part for part in interrupted.parts if isinstance(part, ToolCallPart)]

            result = await agent.run(
                'Reply exactly: done',
                message_history=history,
                # A new tool call would take a further request.
                model_settings=OpenAIResponsesModelSettings(tool_choice='none'),
            )
        finally:
            await client.conversations.delete(conversation_id)

    assert result.output == snapshot('done')
    assert request_capture.paths.count(f'/v1/conversations/{conversation_id}/items') == 2
    assert request_capture.paths.count(f'/v1/responses/{interrupted.provider_response_id}') == 1
    _, refused, resent = request_capture.bodies('/v1/responses')
    returned, prompt = _ITEMS.validate_python(refused['input'])
    first_output, *added_outputs, last = _ITEMS.validate_python(resent['input'])
    assert (first_output, last) == (returned, prompt)
    assert returned['call_id'] == call.tool_call_id
    assert [item['output'] for item in added_outputs] == [INTERRUPTED_TOOL_RETURN_CONTENT] * 2
    assert len({returned['call_id'], *(item['call_id'] for item in added_outputs)}) == 3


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
    """A conversation that holds a cut-off response gets what the history holds. Once refused, its items are listed
    again, and with no call left to answer, the response itself isn't retrieved and the refusal is raised.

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
        [
            'https://api.openai.com/v1/conversations/conv_1/items?limit=100&order=desc',
            'https://api.openai.com/v1/conversations/conv_1/items?limit=100&order=desc',
        ]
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


_ITEM: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])
_ITEMS: TypeAdapter[list[dict[str, object]]] = TypeAdapter(list[dict[str, object]])


def _call_item(call_id: str) -> dict[str, object]:
    return {
        'type': 'function_call',
        'id': f'fc_{call_id}',
        'call_id': call_id,
        'name': 'lookup',
        'arguments': '{}',
        'status': 'completed',
    }


def _output_item(call_id: str) -> dict[str, object]:
    return {
        'type': 'function_call_output',
        'id': f'fco_{call_id}',
        'call_id': call_id,
        'output': 'another client',
        'status': 'completed',
    }


def _message_item(text: str, item_id: str = 'msg_final') -> dict[str, object]:
    return {
        'type': 'message',
        'id': item_id,
        'role': 'assistant',
        'status': 'completed',
        'content': [{'type': 'output_text', 'text': text, 'annotations': list[object]()}],
    }


_SEARCH_ITEM: dict[str, object] = {
    'type': 'web_search_call',
    'id': 'ws_1',
    'status': 'completed',
    'action': {'type': 'search', 'query': 'q'},
}


@dataclass
class _Turn:
    output: list[dict[str, object]]
    response_id: str | None = None
    read: int | None = None
    """How many output items the client reads before the stream drops; `None` reads the whole response."""
    stored: bool = True
    """Whether the server completes the response and adds it to the conversation."""


@dataclass
class _WaitingCallServer:
    """The Responses and Conversations endpoints, keeping what each conversation holds.

    A response's input and output join its conversation only once it completes. A request is refused with a 400 while
    a function call of the conversation or the input has no output, unless `rejects_waiting_calls` is off.
    """

    rejects_waiting_calls: bool = True
    turns: list[_Turn] = field(default_factory=list[_Turn])
    conversations: dict[str, list[dict[str, object]]] = field(default_factory=dict[str, list[dict[str, object]]])
    responses: dict[str, dict[str, object]] = field(default_factory=dict[str, dict[str, object]])
    retrieve_reply: httpx2.Response | None = None
    listing_reply_after_refusal: httpx2.Response | None = None
    refuse_every_request: str | None = None
    status_for_every_create: int | None = None
    refusals: list[str] = field(default_factory=list[str])
    requests: list[str] = field(default_factory=list[str])
    bodies: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    response_count: int = 0

    def client(self) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key='test',
            base_url='https://api.openai.com/v1',
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle)),
        )

    def forget_requests(self) -> None:
        self.requests.clear()
        self.bodies.clear()
        self.refusals.clear()

    def _refuse(self, message: str) -> httpx2.Response:
        self.refusals.append(message)
        return httpx2.Response(400, json={'error': {'message': message, 'type': 'invalid_request_error'}})

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if request.method == 'GET':
            return self._list(request) if '/conversations/' in path else self._retrieve(path.split('/')[-1])

        body = _ITEM.validate_json(request.content)
        self.bodies.append(body)
        if path.endswith('/input_tokens'):
            self.requests.append('count')
            return httpx2.Response(200, json={'object': 'response.input_tokens', 'input_tokens': 7})
        self.requests.append('create')
        return self._create(body)

    def _list(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append('list')
        if self.refusals and self.listing_reply_after_refusal:
            return self.listing_reply_after_refusal
        items = list(reversed(self.conversations.get(request.url.path.split('/')[-2], [])))
        limit = int(request.url.params['limit'])
        page: dict[str, object] = {'object': 'list', 'data': items[:limit], 'first_id': None, 'last_id': None}
        return httpx2.Response(200, json={**page, 'has_more': len(items) > limit})

    def _retrieve(self, response_id: str) -> httpx2.Response:
        self.requests.append('retrieve')
        return self.retrieve_reply or httpx2.Response(200, json=self.responses[response_id])

    def _refusal_message(self, everything: list[dict[str, object]]) -> str | None:
        if self.refuse_every_request:
            return self.refuse_every_request
        answered = {item['call_id'] for item in everything if item.get('type') == 'function_call_output'}
        for item in everything:
            if self.rejects_waiting_calls and item.get('type') == 'function_call' and item['call_id'] not in answered:
                return f'No tool output found for function call {item["call_id"]}.'
        return None

    def _create(self, body: dict[str, object]) -> httpx2.Response:
        if self.status_for_every_create:
            return httpx2.Response(self.status_for_every_create, json={'error': {'message': 'Rate limit reached'}})
        conversation_id = body.get('conversation')
        assert isinstance(conversation_id, str)
        conversation = self.conversations.setdefault(conversation_id, [])
        sent = _ITEMS.validate_python(body['input'])
        if refusal := self._refusal_message([*conversation, *sent]):
            return self._refuse(refusal)

        turn = self.turns.pop(0) if self.turns else _Turn([_message_item('done')])
        self.response_count += 1
        response_id = turn.response_id or f'resp_{self.response_count}'
        response: dict[str, object] = {
            **_failed_response_json(None),
            'id': response_id,
            'status': 'completed',
            'output': turn.output,
            'conversation': {'id': conversation_id},
        }
        if turn.stored:
            self.responses[response_id] = response
            for index, item in enumerate(sent):
                held: dict[str, object] = {
                    'type': 'message',
                    'id': f'item_{self.response_count}_{index}',
                    'status': 'completed',
                }
                conversation.append({**held, **item})
            conversation.extend(turn.output)
        if not body.get('stream'):
            return httpx2.Response(200, json=response)
        return _stream_turn(turn, response)


def _stream_turn(turn: _Turn, response: dict[str, object]) -> httpx2.Response:
    in_progress: dict[str, object] = {**response, 'status': 'in_progress', 'output': list[object]()}
    events: list[dict[str, object]] = [{'type': 'response.created', 'response': in_progress}]
    for index, item in enumerate(turn.output[: turn.read]):
        added = item
        if item['type'] == 'message':
            added = {**item, 'content': list[object]()}
        events.append({'type': 'response.output_item.added', 'output_index': index, 'item': added})
        if item['type'] == 'message':
            events.append(
                {
                    'type': 'response.output_text.delta',
                    'output_index': index,
                    'item_id': item['id'],
                    'content_index': 0,
                    'delta': 'done',
                    'logprobs': list[object](),
                }
            )
        events.append({'type': 'response.output_item.done', 'output_index': index, 'item': item})
    headers: dict[str, str] = {'content-type': 'text/event-stream'}
    if turn.read is None:
        events.append({'type': 'response.completed', 'response': response})
    content = _sse(*({**event, 'sequence_number': i} for i, event in enumerate(events)))
    if turn.read is None:
        return httpx2.Response(200, content=content, headers=headers)
    return httpx2.Response(200, stream=_DroppedStream(content), headers=headers)


_CONVERSATION: OpenAIResponsesModelSettings = {'openai_conversation_id': 'conv_1'}
_LOOKUP_PARAMETERS = ModelRequestParameters(function_tools=[ToolDefinition(name='lookup')])


def _server_model(client: AsyncOpenAI, profile: OpenAIModelProfile | None = None) -> OpenAIResponsesModel:
    return OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=client), profile=profile)


def _lookup_agent(model: OpenAIResponsesModel | FallbackModel) -> Agent[None, str]:
    agent = Agent(model, model_settings=_CONVERSATION)

    @agent.tool_plain
    def lookup() -> str:
        return 'known value'  # pragma: no cover

    return agent


async def _cut_off_history(
    server: _WaitingCallServer,
    model: OpenAIResponsesModel,
    *output: dict[str, object],
    read: int = 1,
    response_id: str = 'resp_cut',
    stored: bool = True,
    history: list[ModelMessage] | None = None,
) -> list[ModelMessage]:
    """A history whose last response's stream dropped after `read` items, while the server got `output` whole."""
    server.turns.append(_Turn(list(output), response_id=response_id, read=read, stored=stored))
    with capture_run_messages() as messages, pytest.raises(ModelAPIError):
        async with _lookup_agent(model).run_stream('Look up a value', message_history=history) as result:
            await result.get_output()
    server.forget_requests()
    return list(messages)


def _returned(call_id: str, content: str = INTERRUPTED_TOOL_RETURN_CONTENT) -> ToolReturnPart:
    return ToolReturnPart(tool_name='lookup', content=content, tool_call_id=call_id)


def _continue(*parts: ModelRequestPart) -> ModelRequest:
    return ModelRequest(parts=[*parts, UserPromptPart('Continue')])


def _sent(body: dict[str, object]) -> list[str]:
    """Each input item of a request in short: `call:`, `out:` with `=real` unless interrupted, or a role."""
    summary: list[str] = []
    for item in _ITEMS.validate_python(body['input']):
        if item.get('type') == 'function_call_output':
            real = '' if item['output'] == INTERRUPTED_TOOL_RETURN_CONTENT else '=real'
            summary.append(f'out:{item["call_id"]}{real}')
        elif item.get('type') == 'function_call':
            summary.append(f'call:{item["call_id"]}')
        else:
            summary.append(str(item['role']))
    return summary


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('how', ['run', 'run-stream', 'auto', 'request'])
@pytest.mark.parametrize('rejects_waiting_calls', [True, False], ids=['rejecting-server', 'accepting-server'])
async def test_openai_conversation_id_answers_calls_the_history_lacks(
    allow_model_requests: None, rejects_waiting_calls: bool, how: str
):
    """OpenAI finished the cut-off response with more calls than the history holds. Once it refuses the continuation,
    those calls are answered as interrupted and the request is sent once more. A server that accepts the request gets
    it as before.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer(rejects_waiting_calls=rejects_waiting_calls)
    async with server.client() as client:
        model = _server_model(client)
        history = await _cut_off_history(
            server, model, _call_item('call_1'), _call_item('call_2'), _call_item('call_3')
        )
        agent = _lookup_agent(model)
        if how == 'run':
            result = await agent.run('Continue', message_history=history)
            assert (result.output, result.usage.requests) == ('done', 1)
        elif how == 'run-stream':
            server.turns.append(_Turn([_message_item('done')]))
            async with agent.run_stream('Continue', message_history=history) as streamed:
                assert await streamed.get_output() == 'done'
        elif how == 'auto':
            settings = OpenAIResponsesModelSettings(openai_conversation_id='auto')
            assert (await agent.run('Continue', message_history=history, model_settings=settings)).output == 'done'
        else:
            await model.request([*history, _continue(_returned('call_1'))], _CONVERSATION, _LOOKUP_PARAMETERS)

    unchanged = ['out:call_1', 'user']
    if rejects_waiting_calls:
        assert server.requests == ['list', 'create', 'list', 'retrieve', 'create']
        assert [_sent(body) for body in server.bodies] == [
            unchanged,
            ['out:call_1', 'out:call_2', 'out:call_3', 'user'],
        ]
    else:
        assert server.requests == ['list', 'create']
        assert [_sent(body) for body in server.bodies] == [unchanged]


@dataclass(frozen=True)
class _LostCalls:
    output: list[dict[str, object]]
    expected: list[str]
    read: int = 1
    returned: Sequence[str] = ('call_1',)
    deleted: str | None = None
    added: Sequence[dict[str, object]] = ()
    status: str | None = None


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize(
    'case',
    [
        pytest.param(
            _LostCalls(
                [_call_item(f'call_{i}') for i in range(1, 8)],
                read=2,
                returned=('call_1', 'call_2'),
                expected=['out:call_1', 'out:call_2', *(f'out:call_{i}' for i in range(3, 8)), 'user'],
            ),
            id='five-of-seven',
        ),
        pytest.param(
            _LostCalls(
                [_message_item('Looking', 'msg_pre'), _call_item('call_1'), _call_item('call_2')],
                returned=(),
                expected=['out:call_1', 'out:call_2', 'user'],
            ),
            id='cut-before-first-call',
        ),
        pytest.param(
            _LostCalls(
                [_call_item('call_1'), _SEARCH_ITEM, _call_item('call_2')],
                expected=['out:call_1', 'out:call_2', 'user'],
            ),
            id='native-tool-item',
        ),
        pytest.param(
            _LostCalls(
                [_call_item('call_1'), _call_item('call_2'), _call_item('call_3')],
                deleted='call_3',
                expected=['out:call_1', 'out:call_2', 'user'],
            ),
            id='sibling-deleted',
        ),
        pytest.param(
            _LostCalls(
                [_call_item('call_1'), _call_item('call_2'), _call_item('call_3')],
                added=[_output_item('call_2')],
                expected=['out:call_1', 'out:call_3', 'user'],
            ),
            id='another-client-answered-one',
        ),
        pytest.param(
            _LostCalls(
                [_call_item('call_1'), _call_item('call_2')],
                status='incomplete',
                expected=['out:call_1', 'out:call_2', 'user'],
            ),
            id='retrieved-as-incomplete',
        ),
    ],
)
async def test_openai_conversation_id_answers_the_waiting_calls_of_the_cut_off_response(
    allow_model_requests: None, case: _LostCalls
):
    """Each call of the cut-off response that still waits is answered, after the results sent for its own calls.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer()
    async with server.client() as client:
        model = _server_model(client)
        history = await _cut_off_history(server, model, *case.output, read=case.read)
        conversation = server.conversations['conv_1']
        conversation[:] = [item for item in conversation if case.deleted is None or item.get('call_id') != case.deleted]
        conversation.extend(case.added)
        if case.status:
            server.responses['resp_cut']['status'] = case.status
        request = _continue(*(_returned(call_id) for call_id in case.returned))
        await model.request([*history, request], _CONVERSATION, _LOOKUP_PARAMETERS)

    assert _sent(server.bodies[-1]) == case.expected


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('known_output_held', [False, True], ids=['sent', 'held'])
async def test_openai_conversation_id_answers_calls_behind_a_later_cut_off_response(
    allow_model_requests: None, known_output_held: bool
):
    """A later response the conversation lacks is sent again, and the lost call of the earlier one is answered after
    that one's own result, ahead of the replayed turn.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer(rejects_waiting_calls=False)
    async with server.client() as client:
        model = _server_model(client)
        history = await _cut_off_history(server, model, _call_item('call_1'), _call_item('call_2'))
        history = await _cut_off_history(
            server,
            model,
            _call_item('call_9'),
            response_id='resp_later',
            stored=False,
            history=[*history, ModelRequest(parts=[_returned('call_1')])],
        )
        if known_output_held:
            server.conversations['conv_1'].append(_output_item('call_1'))
        server.rejects_waiting_calls = True
        await model.request([*history, _continue(_returned('call_9'))], _CONVERSATION, _LOOKUP_PARAMETERS)

    # An output the conversation already holds for one of that response's calls isn't sent again.
    own_output = [] if known_output_held else ['out:call_1']
    assert _sent(server.bodies[-1]) == [*own_output, 'out:call_2', 'user', 'call:call_9', 'out:call_9', 'user']


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize(
    'shape',
    ['not-stored', 'no-more-calls', 'answered-by-another-client', 'later-return', 'later-retry', 'native-item-only'],
)
async def test_openai_conversation_id_leaves_an_accepted_request_as_it_is(allow_model_requests: None, shape: str):
    """A request OpenAI accepts after a cut-off response is sent once, with nothing retrieved.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer()
    output = [_call_item('call_1'), _call_item('call_2')]
    if shape in ('not-stored', 'no-more-calls'):
        output = [_call_item('call_1')]
    elif shape == 'native-item-only':
        output = [_call_item('call_1'), _SEARCH_ITEM]
    parts: list[ModelRequestPart] = [_returned('call_1')]
    if shape == 'later-return':
        parts.append(_returned('call_2', 'late result'))
    elif shape == 'later-retry':
        parts.append(ToolReturnPart('lookup', 'try again', 'call_2', outcome='retried'))
    async with server.client() as client:
        model = _server_model(client)
        history = await _cut_off_history(server, model, *output, stored=shape != 'not-stored')
        if shape == 'answered-by-another-client':
            server.conversations['conv_1'].append(_output_item('call_2'))
        await model.request([*history, _continue(*parts)], _CONVERSATION, _LOOKUP_PARAMETERS)

    assert server.requests == ['list', 'create']


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_conversation_id_count_tokens_adds_no_outputs(allow_model_requests: None):
    """Token counting is left as it is: nothing is retrieved, and no output is added.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer()
    async with server.client() as client:
        model = _server_model(client)
        history = await _cut_off_history(server, model, _call_item('call_1'), _call_item('call_2'))
        await model.count_tokens([*history, _continue(_returned('call_1'))], _CONVERSATION, _LOOKUP_PARAMETERS)

    assert server.requests == ['list', 'count']
    assert _sent(server.bodies[0]) == ['out:call_1', 'user']


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('shape', ['incomplete', 'websocket', 'background', 'gate-off', 'no-cut-off', 'not-a-400'])
async def test_openai_conversation_id_raises_a_refusal_it_does_not_recover_from(allow_model_requests: None, shape: str):
    """Outside an HTTP stream that was cut off, on a profile with the gate off, or for another status, the failure is
    raised with no further request.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer()
    profile = OpenAIModelProfile(openai_responses_rejects_cut_off_previous_response=shape != 'gate-off')
    async with server.client() as client:
        model = _server_model(client, profile)
        history = await _cut_off_history(server, model, _call_item('call_1'), _call_item('call_2'))
        cut_off = message(history, ModelResponse, index=-1)
        details = cut_off.provider_details or {}
        if shape == 'incomplete':
            history[-1] = replace(cut_off, state='incomplete')
        elif shape == 'websocket':
            history[-1] = replace(cut_off, provider_details={**details, 'transport': 'websocket', 'store': True})
        elif shape == 'background':
            history[-1] = replace(cut_off, provider_details={**details, 'background': True})
        elif shape == 'no-cut-off':
            history[-1] = replace(cut_off, state='complete', finish_reason='tool_call')
        elif shape == 'not-a-400':
            server.status_for_every_create = 429
        request = _continue(_returned('call_1'))
        with pytest.raises(ModelHTTPError):
            await model.request([*history, request], _CONVERSATION, _LOOKUP_PARAMETERS)

    assert server.requests.count('create') == 1
    assert 'retrieve' not in server.requests
    assert server.requests.count('list') <= 1


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_conversation_id_resend_does_not_follow_the_stored_items_flag(allow_model_requests: None):
    """Not a VCR test: no provider drops a stream on demand."""
    server = _WaitingCallServer()
    async with server.client() as client:
        model = _server_model(client, OpenAIModelProfile(openai_responses_stored_items_expire=False))
        history = await _cut_off_history(server, model, _call_item('call_1'), _call_item('call_2'))
        await model.request([*history, _continue(_returned('call_1'))], _CONVERSATION, _LOOKUP_PARAMETERS)

    assert server.requests.count('create') == 2


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_conversation_id_leaves_a_refusal_alone_when_continuing_from_an_incomplete_response(
    allow_model_requests: None,
):
    """The request continued from an `'incomplete'` response, so an earlier cut-off stream doesn't start a recovery.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer()
    async with server.client() as client:
        model = _server_model(client)
        history = await _cut_off_history(server, model, _call_item('call_0'), response_id='resp_old', stored=False)
        history = await _cut_off_history(
            server,
            model,
            _call_item('call_1'),
            _call_item('call_2'),
            history=[*history, ModelRequest(parts=[_returned('call_0')])],
        )
        history[-1] = replace(message(history, ModelResponse, index=-1), state='incomplete')
        with pytest.raises(ModelHTTPError):
            await model.request([*history, _continue(_returned('call_1'))], _CONVERSATION, _LOOKUP_PARAMETERS)

    assert server.requests == ['list', 'create']


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_conversation_id_auto_ignores_the_cut_off_response_of_another_conversation(
    allow_model_requests: None,
):
    """With `'auto'`, a cut-off response of another Pydantic AI conversation doesn't start a recovery.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer()
    async with server.client() as client:
        model = _server_model(client)
        history = await _cut_off_history(server, model, _call_item('call_1'), _call_item('call_2'))
        cut_off = message(history, ModelResponse, index=-1)
        own = replace(cut_off, state='complete', finish_reason='tool_call', conversation_id='mine')
        other = replace(cut_off, conversation_id='other')
        request = replace(_continue(_returned('call_1')), conversation_id='mine')
        settings: OpenAIResponsesModelSettings = {'openai_conversation_id': 'auto'}
        with pytest.raises(ModelHTTPError):
            await model.request([*history[:-1], own, other, request], settings, _LOOKUP_PARAMETERS)

    assert server.requests == ['create']


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize(
    'extra_body',
    [
        {'conversation': 'conv_2'},
        {'input': [{'type': 'function_call', 'call_id': 'call_x', 'name': 'lookup', 'arguments': '{}'}]},
    ],
    ids=['conversation', 'input'],
)
async def test_openai_conversation_id_does_not_recover_when_extra_body_overrides_the_request(
    allow_model_requests: None, extra_body: dict[str, object]
):
    """An `extra_body` that replaces the conversation or the input is sent once, and its refusal is raised.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer()
    async with server.client() as client:
        model = _server_model(client)
        history = await _cut_off_history(server, model, _call_item('call_1'), _call_item('call_2'))
        server.conversations['conv_2'] = [_call_item('call_other')]
        settings: OpenAIResponsesModelSettings = {**_CONVERSATION, 'extra_body': extra_body}
        with pytest.raises(ModelHTTPError):
            await model.request([*history, _continue(_returned('call_1'))], settings, _LOOKUP_PARAMETERS)

    assert server.requests == ['list', 'create']


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_conversation_id_raises_the_error_of_an_accepted_resend(allow_model_requests: None):
    """Once the resend is accepted, its stream's errors are raised like any other request's.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer()
    async with server.client() as client:
        model = _server_model(client)
        history = await _cut_off_history(server, model, _call_item('call_1'), _call_item('call_2'))
        server.turns.append(_Turn([_message_item('done')], read=0))
        with pytest.raises(ModelAPIError) as exc_info:
            async with _lookup_agent(model).run_stream('Continue', message_history=history) as result:
                await result.get_output()  # pragma: no cover

    assert not isinstance(exc_info.value, ModelHTTPError)
    assert server.requests.count('create') == 2


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize('conversation', [{'id': 'conv_2'}, None], ids=['other', 'missing'])
async def test_openai_conversation_id_requires_the_response_to_belong_to_the_conversation(
    allow_model_requests: None, conversation: dict[str, str] | None
):
    """The response has to belong to the conversation.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer()
    async with server.client() as client:
        model = _server_model(client)
        history = await _cut_off_history(server, model, _call_item('call_1'), _call_item('call_2'))
        server.retrieve_reply = httpx2.Response(
            200, json={**server.responses['resp_cut'], 'conversation': conversation}
        )
        with pytest.raises(ModelHTTPError) as exc_info:
            await model.request([*history, _continue(_returned('call_1'))], _CONVERSATION, _LOOKUP_PARAMETERS)

    assert exc_info.value.body == {'message': server.refusals[0], 'type': 'invalid_request_error'}
    assert server.requests == ['list', 'create', 'list', 'retrieve']


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_conversation_id_does_not_retrieve_a_response_without_an_id(allow_model_requests: None):
    """For a response without an ID, the first refusal is raised and no retrieve is sent.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer()
    async with server.client() as client:
        model = _server_model(client)
        history = await _cut_off_history(server, model, _call_item('call_1'), _call_item('call_2'))
        history[-1] = replace(message(history, ModelResponse, index=-1), provider_response_id=None)
        with pytest.raises(ModelHTTPError) as exc_info:
            await model.request([*history, _continue(_returned('call_1'))], _CONVERSATION, _LOOKUP_PARAMETERS)

    assert exc_info.value.body == {'message': server.refusals[0], 'type': 'invalid_request_error'}
    assert server.requests == ['list', 'create', 'list']


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_conversation_id_leaves_out_held_outputs_of_the_responses_calls(allow_model_requests: None):
    """An output the conversation holds for a call of the response isn't sent again, whether or not the history holds
    the call. Outputs for other calls stay in the request.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer()
    async with server.client() as client:
        model = _server_model(client)
        history = await _cut_off_history(
            server, model, _call_item('call_1'), _call_item('call_2'), _call_item('call_3')
        )
        server.conversations['conv_1'] += [_output_item('call_2'), _call_item('call_other'), _output_item('call_other')]
        request = _continue(_returned('call_1'), _returned('call_2'), _returned('call_other'))
        await model.request([*history, request], _CONVERSATION, _LOOKUP_PARAMETERS)

    assert _sent(server.bodies[-1]) == ['out:call_1', 'out:call_3', 'out:call_other', 'user']


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize(
    'failure',
    [
        'retrieve-not-found',
        'retrieve-text',
        'retrieve-no-output',
        'listing-fails',
        'unrelated-refusal',
        'another-clients-call-waits',
        'resend-refused',
    ],
)
async def test_openai_conversation_id_raises_the_first_refusal_when_recovery_fails(
    allow_model_requests: None, failure: str
):
    """Whatever stops the recovery, the caller gets the refusal of the request they made.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer()
    output = [_call_item('call_1'), _call_item('call_2')]
    if failure in ('unrelated-refusal', 'another-clients-call-waits'):
        output = [_call_item('call_1')]
    async with server.client() as client:
        model = _server_model(client)
        history = await _cut_off_history(server, model, *output)
        if failure == 'retrieve-not-found':
            server.retrieve_reply = httpx2.Response(404, json={'error': {'message': 'Response not found.'}})
        elif failure == 'retrieve-text':
            server.retrieve_reply = httpx2.Response(200, text='hi', headers={'content-type': 'text/plain'})
        elif failure == 'retrieve-no-output':
            server.retrieve_reply = httpx2.Response(200, json={**server.responses['resp_cut'], 'output': None})
        elif failure == 'listing-fails':
            server.listing_reply_after_refusal = httpx2.Response(500, json={'error': {'message': 'Server error'}})
        elif failure == 'unrelated-refusal':
            server.refuse_every_request = 'Unsupported parameter.'
        else:  # 'another-clients-call-waits' and 'resend-refused'
            server.conversations['conv_1'].append(_call_item('call_other'))
        with pytest.raises(ModelHTTPError) as exc_info:
            await model.request([*history, _continue(_returned('call_1'))], _CONVERSATION, _LOOKUP_PARAMETERS)

    assert exc_info.value.body == {'message': server.refusals[0], 'type': 'invalid_request_error'}
    assert server.requests.count('create') == (2 if failure == 'resend-refused' else 1)


@pytest.mark.vcr(ignore_hosts=['test.openai.azure.com'])
async def test_openai_conversation_id_raises_the_first_refusal_when_azure_filters_the_resend(
    allow_model_requests: None,
):
    """A profile can turn the gate on for an Azure client, whose content filter answers with a response rather than
    an error. The caller still gets the first refusal.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer()

    async def filter_the_resend(request: httpx2.Request) -> httpx2.Response:
        if request.method == 'POST' and len(server.refusals) == 1:
            server.requests.append('create')
            return httpx2.Response(400, json={'error': {'code': 'content_filter', 'message': 'Filtered'}})
        return await server.handle(request)

    async with AsyncAzureOpenAI(
        api_key='test',
        api_version='2025-03-01-preview',
        azure_endpoint='https://test.openai.azure.com',
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(filter_the_resend)),
    ) as client:
        model = _server_model(client, OpenAIModelProfile(openai_responses_rejects_cut_off_previous_response=True))
        history = await _cut_off_history(server, model, _call_item('call_1'), _call_item('call_2'))
        with pytest.raises(ModelHTTPError) as exc_info:
            await model.request([*history, _continue(_returned('call_1'))], _CONVERSATION, _LOOKUP_PARAMETERS)

    assert exc_info.value.body == {'message': server.refusals[0], 'type': 'invalid_request_error'}
    assert server.requests.count('create') == 2


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_conversation_id_recovery_keeps_a_fallback_model_on_the_first_model(allow_model_requests: None):
    """`FallbackModel` sees the outcome of the resend, not the refusal before it.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer()
    async with server.client() as client:
        model = _server_model(client)
        history = await _cut_off_history(server, model, _call_item('call_1'), _call_item('call_2'))
        agent = _lookup_agent(FallbackModel(model, TestModel(custom_output_text='from the fallback')))
        result = await agent.run('Continue', message_history=history)

    assert result.output == 'done'


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
async def test_openai_conversation_id_recovered_run_can_pause_for_approval(allow_model_requests: None):
    """The recovered request's own call can wait for approval, and the resumed run continues.

    Not a VCR test: no provider drops a stream on demand.
    """
    server = _WaitingCallServer()
    async with server.client() as client:
        model = _server_model(client)
        history = await _cut_off_history(server, model, _call_item('call_1'), _call_item('call_2'))
        agent = Agent(model, model_settings=_CONVERSATION, output_type=[str, DeferredToolRequests])

        @agent.tool_plain(requires_approval=True)
        def lookup() -> str:
            return 'approved value'

        server.turns.append(_Turn([_call_item('call_7')]))
        paused = await agent.run('Continue', message_history=history)
        assert isinstance(paused.output, DeferredToolRequests)
        resumed = await agent.run(
            message_history=paused.all_messages(),
            deferred_tool_results=DeferredToolResults(approvals={'call_7': True}),
        )

    assert resumed.output == 'done'
    assert _sent(server.bodies[-1]) == ['out:call_7=real']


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
            profile=OpenAIModelProfile(openai_responses_stored_items_expire=True),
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
    profile = OpenAIModelProfile(openai_responses_stored_items_expire=False) if case == 'flag-off' else None
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client), profile=profile)
        agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'))
        history = (await agent.run('First turn')).all_messages()
        with pytest.raises(ModelHTTPError):
            await agent.run('Second turn', message_history=history, model_settings=settings)

    assert len(transport.bodies) == 2
    assert transport.bodies[1]['previous_response_id'] == ('resp_seed' if case == 'extra-body' else 'resp_final')


@pytest.mark.vcr(ignore_hosts=['api.openai.com'])
@pytest.mark.parametrize(
    'flag_off', ['openai_responses_rejects_cut_off_previous_response', 'openai_responses_stored_items_expire']
)
@pytest.mark.parametrize('resend', ['history', 'image-calls', 'cut-off', 'cut-off-not-found'])
async def test_openai_responses_each_resend_has_its_own_profile_flag(
    allow_model_requests: None, resend: str, flag_off: str
):
    """The resend after a cut-off response and the resends for state OpenAI no longer has are turned off separately.

    Not a VCR test: a scripted refusal stands in for each failure, and no provider drops a stream on demand.
    """
    refusals = {
        'history': _refusal('not-stored'),
        'image-calls': _image_gone(),
        'cut-off': _refusal('more-calls'),
        'cut-off-not-found': _refusal('not-stored'),
    }
    turns = [refusals[resend], httpx2.Response(200, json=_FINAL_MESSAGE_JSON)]
    transport = _ConversationTransport(turns=turns, conversation_items=[])
    profile = OpenAIModelProfile()
    if flag_off == 'openai_responses_rejects_cut_off_previous_response':
        profile['openai_responses_rejects_cut_off_previous_response'] = False
    else:
        profile['openai_responses_stored_items_expire'] = False
    history = with_history_digests(
        [
            ModelRequest.user_text_prompt('First turn'),
            ModelResponse(
                parts=[NativeToolCallPart(tool_name='image_generation', tool_call_id='ig_gone', provider_name='openai')]
                if resend == 'image-calls'
                else [TextPart('answer', id='msg_seed', provider_name='openai')],
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                provider_response_id=None if resend == 'image-calls' else 'resp_cut',
                provider_details={'store': True},
                state='interrupted' if resend.startswith('cut-off') else 'complete',
            ),
        ]
    )
    owner = (
        'openai_responses_rejects_cut_off_previous_response'
        if resend.startswith('cut-off')
        else 'openai_responses_stored_items_expire'
    )
    async with transport.openai_client() as openai_client:
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client), profile=profile)
        agent = Agent(
            model,
            model_settings=OpenAIResponsesModelSettings(
                openai_previous_response_id='auto', openai_send_reasoning_ids=True
            ),
        )
        if flag_off == owner:
            with pytest.raises(ModelHTTPError):
                await agent.run('Second turn', message_history=history)
        else:
            await agent.run('Second turn', message_history=history)

    assert len(transport.bodies) == (1 if flag_off == owner else 2)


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
    profile = OpenAIModelProfile(openai_responses_stored_items_expire=False) if case == 'flag-off' else None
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
            profile=OpenAIModelProfile(openai_responses_stored_items_expire=True),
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
    refused_cache_options, resent_cache_options = (
        refused['prompt_cache_options'],
        resent.get('prompt_cache_options', {}),
    )
    assert isinstance(refused_cache_options, dict) and isinstance(resent_cache_options, dict)
    assert refused_cache_options['comparison_response_id'] == response_id
    assert 'comparison_response_id' not in resent_cache_options
    assert [item.get('type', item.get('role')) for item in resent_input if isinstance(item, dict)] == [
        'user',
        'reasoning',
        'message',
        'user',
    ]
    assert second.output == snapshot('done')
