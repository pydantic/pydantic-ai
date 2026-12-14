"""Token usage in Vercel AI message metadata, with `VercelAIAdapter(include_usage=True)`.

Not VCR tests: they assert what the adapter streams and dumps to the client, which has no provider API response
to record. `FunctionModel` and `TestModel` report fixed usage, so the expected counts are exact.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, MutableMapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import DeferredToolRequests
from pydantic_ai.usage import RequestUsage

from ._inline_snapshot import snapshot
from .conftest import IsStr, try_import

with try_import() as starlette_import_successful:
    from starlette.requests import Request
    from starlette.responses import StreamingResponse

    from pydantic_ai.ui.vercel_ai import VercelAIAdapter
    from pydantic_ai.ui.vercel_ai.request_types import SubmitMessage, TextUIPart, UIMessage

pytestmark = pytest.mark.skipif(not starlette_import_successful(), reason='starlette not installed')


_Output = str | DeferredToolRequests
"""The output type of the agent `_lookup_then_email` builds."""


def _lookup_then_email() -> Agent[None, _Output]:
    """An agent that looks the weather up, then asks to send an email, which needs approval, then answers.

    Its first run makes two model calls and ends on the approval; the run that continues after it makes one.
    """

    async def stream_function(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        answered = {
            part.tool_name for message in messages for part in message.parts if isinstance(part, ToolReturnPart)
        }
        if 'lookup' not in answered:
            yield {0: DeltaToolCall(name='lookup', json_args='{}', tool_call_id='lookup-1')}
        elif 'send_email' not in answered:
            yield {0: DeltaToolCall(name='send_email', json_args='{}', tool_call_id='email-1')}
        else:
            yield 'Sent.'

    agent: Agent[None, _Output] = Agent(
        FunctionModel(stream_function=stream_function), output_type=[str, DeferredToolRequests]
    )

    @agent.tool_plain
    def lookup() -> str:
        return 'Sunny'

    @agent.tool_plain(requires_approval=True)
    def send_email() -> str:
        return 'Email sent'

    return agent


@dataclass
class _Runs:
    """Gives each response the next usage in `usages`, and keeps each run.

    `on_complete` runs before the stream sends the run's message metadata, so the stream reports these
    usages rather than the estimates `FunctionModel` makes.
    """

    usages: list[RequestUsage]
    results: list[AgentRunResult[_Output]] = field(default_factory=list[AgentRunResult[_Output]])

    def on_complete(self, result: AgentRunResult[_Output]) -> None:
        for message in result.new_messages():
            if isinstance(message, ModelResponse):
                message.usage = self.usages.pop(0)
        self.results.append(result)


def _submit(text: str) -> SubmitMessage:
    return SubmitMessage(id='chat', messages=[UIMessage(id='user-1', role='user', parts=[TextUIPart(text=text)])])


async def _events(adapter: VercelAIAdapter[None, _Output], runs: _Runs | None = None) -> list[str]:
    """The SSE events the adapter's run streams."""
    on_complete = runs.on_complete if runs is not None else None
    return [event async for event in adapter.encode_stream(adapter.run_stream(on_complete=on_complete))]


def _message_metadata(events: list[str]) -> dict[str, Any]:
    """The `messageMetadata` of the one `message-metadata` chunk among `events`."""
    chunks = [json.loads(event.removeprefix('data: ')) for event in events if event.startswith('data: {')]
    [metadata] = [chunk['messageMetadata'] for chunk in chunks if chunk['type'] == 'message-metadata']
    return metadata


def _run_usage(metadata: dict[str, Any] | None) -> dict[str, dict[str, int]]:
    """The `run_usage` entries of a message's metadata, or none."""
    return (metadata or {}).get('pydantic_ai', {}).get('run_usage', {})


async def test_usage_is_not_sent_by_default():
    """Without `include_usage` the message metadata carries only the timestamp, whatever the run used."""
    adapter = VercelAIAdapter(_lookup_then_email(), _submit('Email the forecast'), sdk_version=6)

    assert _message_metadata(await _events(adapter)) == snapshot({'pydantic_ai': {'timestamp': IsStr()}})


async def test_usage_reports_the_model_calls_of_the_run():
    """The run's entry sums the token counts of its model calls, leaves zero counts out, and counts the calls.

    The entry is keyed by a token derived from the run's id rather than the id itself, which the stream doesn't send.
    """
    runs = _Runs(
        [
            RequestUsage(input_tokens=10, output_tokens=2, cache_read_tokens=3, output_reasoning_tokens=1),
            RequestUsage(input_tokens=5, output_tokens=1, cache_write_tokens=5),
        ]
    )
    adapter = VercelAIAdapter(_lookup_then_email(), _submit('Email the forecast'), sdk_version=6, include_usage=True)
    events = await _events(adapter, runs)

    run_usage = _run_usage(_message_metadata(events))
    assert list(run_usage.values()) == snapshot(
        [
            {
                'input_tokens': 15,
                'output_tokens': 3,
                'total_tokens': 18,
                'cache_read_tokens': 3,
                'cache_write_tokens': 5,
                'output_reasoning_tokens': 1,
                'requests': 2,
            }
        ]
    )
    [run] = runs.results
    assert run.run_id not in ''.join(events)


async def test_usage_is_left_out_when_the_run_reports_no_tokens():
    """A run whose model calls report no tokens has no entry, so a frontend can tell "not reported" from zero."""
    runs = _Runs([RequestUsage(), RequestUsage()])
    adapter = VercelAIAdapter(_lookup_then_email(), _submit('Email the forecast'), sdk_version=6, include_usage=True)

    assert _message_metadata(await _events(adapter, runs)) == snapshot({'pydantic_ai': {'timestamp': IsStr()}})


async def test_usage_leaves_out_the_history_the_run_was_given():
    """Only the run's own model calls count: the responses in the history it was sent were reported by earlier runs."""

    async def stream_function(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'Again.'

    def on_complete(result: AgentRunResult[str]) -> None:
        # The client's history carries no usage, so give the reloaded response some to prove it is left out.
        history_response, new_response = (m for m in result.all_messages() if isinstance(m, ModelResponse))
        history_response.usage = RequestUsage(input_tokens=10, output_tokens=1)
        new_response.usage = RequestUsage(input_tokens=20, output_tokens=2)

    request = SubmitMessage(
        id='chat',
        messages=[
            UIMessage(id='user-1', role='user', parts=[TextUIPart(text='Hi')]),
            UIMessage(id='assistant-1', role='assistant', parts=[TextUIPart(text='Hello.', state='done')]),
            UIMessage(id='user-2', role='user', parts=[TextUIPart(text='Again')]),
        ],
    )
    adapter = VercelAIAdapter(Agent(FunctionModel(stream_function=stream_function)), request, include_usage=True)
    events = [event async for event in adapter.encode_stream(adapter.run_stream(on_complete=on_complete))]

    assert list(_run_usage(_message_metadata(events)).values()) == snapshot(
        [{'input_tokens': 20, 'output_tokens': 2, 'total_tokens': 22, 'requests': 1}]
    )


async def test_a_run_that_continues_a_message_adds_its_own_entry():
    """A run resumed after a tool approval continues the assistant message the approval is on.

    The AI SDK merges the new run's message metadata into that message's, so the run sends an entry of its
    own under its own key, and the merge keeps the first run's entry beside it. The entries the client sends
    back with the message are never read: a forged one changes nothing.
    """
    agent = _lookup_then_email()
    first = _Runs([RequestUsage(input_tokens=10, output_tokens=2), RequestUsage(input_tokens=15, output_tokens=3)])
    adapter = VercelAIAdapter(agent, _submit('Email the forecast'), sdk_version=6, include_usage=True)
    first_metadata = _message_metadata(await _events(adapter, first))
    [first_key] = _run_usage(first_metadata)

    echoed = {**first_metadata['pydantic_ai'], 'run_usage': {**_run_usage(first_metadata), 'forged': {'requests': 9}}}
    continuation = SubmitMessage.model_validate(
        {
            'id': 'chat',
            'messages': [
                {'id': 'user-1', 'role': 'user', 'parts': [{'type': 'text', 'text': 'Email the forecast'}]},
                {
                    'id': 'assistant-1',
                    'role': 'assistant',
                    'metadata': {'pydantic_ai': echoed},
                    'parts': [
                        {'type': 'step-start'},
                        {
                            'type': 'tool-lookup',
                            'toolCallId': 'lookup-1',
                            'state': 'output-available',
                            'input': {},
                            'output': 'Sunny',
                        },
                        {'type': 'step-start'},
                        {
                            'type': 'tool-send_email',
                            'toolCallId': 'email-1',
                            'state': 'approval-responded',
                            'input': {},
                            'approval': {'id': 'email-1', 'approved': True},
                        },
                    ],
                },
            ],
        }
    )
    second = _Runs([RequestUsage(input_tokens=30, output_tokens=4)])
    adapter = VercelAIAdapter(agent, continuation, sdk_version=6, include_usage=True)
    second_metadata = _message_metadata(await _events(adapter, second))

    [second_key] = _run_usage(second_metadata)
    assert second_key != first_key
    assert _run_usage(second_metadata)[second_key] == snapshot(
        {'input_tokens': 30, 'output_tokens': 4, 'total_tokens': 34, 'requests': 1}
    )


@pytest.mark.parametrize(
    'run_usage',
    [
        pytest.param('not a mapping', id='not-a-mapping'),
        pytest.param({'run': {'input_tokens': 'many'}}, id='malformed-entry'),
        pytest.param({'run': {'input_tokens': 10, 'output_tokens': 2}}, id='well-formed'),
    ],
)
async def test_run_usage_sent_back_by_the_client_is_never_loaded(run_usage: object):
    """The client sends `run_usage` back with the message it is on. Loading ignores it, whatever its shape, and still
    restores the timestamp beside it: the server's usage is never taken from the client."""
    timestamp = datetime(2026, 4, 15, 12, 0, 45, tzinfo=UTC)
    message = UIMessage(
        id='assistant-1',
        role='assistant',
        metadata={'pydantic_ai': {'timestamp': timestamp.isoformat(), 'run_usage': run_usage}},
        parts=[TextUIPart(text='Hello.', state='done')],
    )

    [response] = VercelAIAdapter.load_messages([message])

    assert isinstance(response, ModelResponse)
    assert response.timestamp == timestamp
    assert not response.usage.has_values()
    assert response.metadata == snapshot({'__pydantic_ai__': {'ui_message_id': 'assistant-1'}})


async def test_dump_messages_writes_what_the_stream_sent():
    """`dump_messages` writes one message per response, each with its own calls' usage under its run's key, so a page
    reloaded from stored history adds up to what was streamed. Without `include_usage` it writes none."""
    runs = _Runs([RequestUsage(input_tokens=10, output_tokens=2), RequestUsage(input_tokens=15, output_tokens=3)])
    adapter = VercelAIAdapter(_lookup_then_email(), _submit('Email the forecast'), sdk_version=6, include_usage=True)
    [run_key] = _run_usage(_message_metadata(await _events(adapter, runs)))
    [run] = runs.results

    dumped = VercelAIAdapter.dump_messages(run.all_messages(), sdk_version=6, include_usage=True)

    assert [_run_usage(message.metadata) for message in dumped if message.role == 'assistant'] == [
        {run_key: {'input_tokens': 10, 'output_tokens': 2, 'total_tokens': 12, 'requests': 1}},
        {run_key: {'input_tokens': 15, 'output_tokens': 3, 'total_tokens': 18, 'requests': 1}},
    ]
    assert [_run_usage(message.metadata) for message in VercelAIAdapter.dump_messages(run.all_messages())] == [
        {},
        {},
        {},
    ]


async def test_dump_messages_has_no_usage_for_a_response_without_a_run():
    """A response with no `run_id`, such as one stored before runs had ids, has no run to key its usage by."""
    response = ModelResponse(
        parts=[TextPart(content='Hello.')],
        usage=RequestUsage(input_tokens=4, output_tokens=2),
        timestamp=datetime(2026, 4, 15, 12, 0, 45, tzinfo=UTC),
    )

    [message] = VercelAIAdapter.dump_messages([response], include_usage=True)

    assert message.metadata == snapshot({'pydantic_ai': {'timestamp': '2026-04-15T12:00:45Z'}})


async def test_dump_messages_has_no_usage_for_a_response_the_client_is_sent_nothing_of():
    """A response holding only a `'private'` tool call gets no message, so it has nothing to carry its usage on.

    The stream counted it in the run's entry, so a page reloaded from this history shows less than was streamed.
    """
    call = ToolCallPart('lookup_secret', {}, tool_call_id='secret-1', ui_visibility='private')
    result = ToolReturnPart('lookup_secret', 'hidden', tool_call_id='secret-1', ui_visibility='private')
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Hi')], run_id='run-1'),
        ModelResponse(parts=[call], usage=RequestUsage(input_tokens=10, output_tokens=2), run_id='run-1'),
        ModelRequest(parts=[result], run_id='run-1'),
        ModelResponse(parts=[TextPart('Done.')], usage=RequestUsage(input_tokens=20, output_tokens=3), run_id='run-1'),
    ]

    dumped = VercelAIAdapter.dump_messages(history, include_usage=True)

    assert [(message.role, list(_run_usage(message.metadata).values())) for message in dumped] == snapshot(
        [('user', []), ('assistant', [{'input_tokens': 20, 'output_tokens': 3, 'total_tokens': 23, 'requests': 1}])]
    )


def _http_request(request: SubmitMessage) -> Request:
    body = request.model_dump_json().encode('utf-8')

    async def receive() -> dict[str, Any]:
        return {'type': 'http.request', 'body': body}

    headers = [(b'content-type', b'application/json')]
    return Request(scope={'type': 'http', 'method': 'POST', 'headers': headers}, receive=receive)


async def test_from_request_forwards_include_usage():
    adapter = await VercelAIAdapter[None, str | DeferredToolRequests].from_request(
        _http_request(_submit('Hi')), agent=_lookup_then_email(), include_usage=True
    )

    assert adapter.include_usage


async def test_dispatch_request_forwards_include_usage():
    response = await VercelAIAdapter.dispatch_request(
        _http_request(_submit('Email the forecast')), agent=_lookup_then_email(), sdk_version=6, include_usage=True
    )
    assert isinstance(response, StreamingResponse)
    events: list[str] = []

    async def send(message: MutableMapping[str, Any]) -> None:
        events.extend(message.get('body', b'').decode('utf-8').split('\n\n'))

    await response.stream_response(send)

    [entry] = _run_usage(_message_metadata(events)).values()
    assert entry['requests'] == 2
