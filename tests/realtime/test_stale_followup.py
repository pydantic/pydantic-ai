"""A tool batch's held-back follow-up is skipped when nothing joined the conversation since the last `response.create`.

The rule lives in the shared OpenAI-protocol connection, so it runs on every dialect that inherits it: OpenAI, Azure
OpenAI, xAI and Eleven Realtime. These are unit tests over scripted frames rather than recorded sessions: the race
they pin (a tool result landing before or after the calling response ends) can't be produced on demand against a
provider. xAI's manual-turn commit holding is covered in `test_xai.py`.
"""

from __future__ import annotations as _annotations

import asyncio
import json
from typing import Any, Literal

import anyio
import pytest
from _pytest.mark import ParameterSet

from pydantic_ai.messages import ModelResponse

from .._timeouts import READINESS_WAIT_TIMEOUT
from ..conftest import try_import
from .test_session import FakeRealtimeModel, make_tool_manager

# Filled once the optional imports succeed, so the module still collects (and is skipped) without them.
CONNECTION_TYPES: list[ParameterSet] = []

with try_import() as imports_successful:
    from pydantic_ai.realtime import RealtimeSession
    from pydantic_ai.realtime.azure import AzureRealtimeConnection
    from pydantic_ai.realtime.codec import CommitAudio, CreateResponse, TextContext, ToolResult
    from pydantic_ai.realtime.elevenlabs import ElevenLabsRealtimeConnection
    from pydantic_ai.realtime.openai import OpenAIRealtimeConnection
    from pydantic_ai.realtime.xai import XaiRealtimeConnection

    from .test_openai import PushWebSocket, QueuedWebSocket, drain, response_frames, settle

    CONNECTION_TYPES.extend(
        [
            pytest.param(OpenAIRealtimeConnection, id='openai'),
            pytest.param(AzureRealtimeConnection, id='azure'),
            pytest.param(XaiRealtimeConnection, id='xai'),
            pytest.param(ElevenLabsRealtimeConnection, id='eleven-realtime'),
        ]
    )

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai / websockets not installed')


def _tool_call_frames(response_id: str, call_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """A response's `function_call_arguments.done` for `call_id`, and the output item its `response.done` carries."""
    arguments = {
        'type': 'response.function_call_arguments.done',
        'response_id': response_id,
        'item_id': f'item-{call_id}',
        'output_index': 0,
        'call_id': call_id,
        'name': 'get_weather',
        'arguments': '{}',
    }
    item = {
        'id': f'item-{call_id}',
        'type': 'function_call',
        'call_id': call_id,
        'name': 'get_weather',
        'arguments': '{}',
        'status': 'completed',
    }
    return arguments, item


async def _wait_for_output(ws: QueuedWebSocket, call_id: str) -> None:
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        while not any('function_call_output' in frame and call_id in frame for frame in ws.sent):
            ws.sent_changed.clear()
            await ws.sent_changed.wait()


@pytest.mark.parametrize('connection_type', CONNECTION_TYPES)
@pytest.mark.parametrize('tool_answers_before_response_ends', [True, False])
async def test_a_follow_up_held_back_with_nothing_new_in_the_conversation_is_skipped(
    tool_answers_before_response_ends: bool,
    connection_type: type[OpenAIRealtimeConnection],
) -> None:
    """A tool batch's follow-up goes out only if something joined the conversation since the last `response.create`.

    Two back-to-back turns, one tool: when the first call's result lands before the calling response ends,
    the follow-up to the second call's batch is held behind the one for the first, which had already seen
    the second call's result. Sent anyway, it started a response with nothing new, which repeated its last tool call.
    When the second result lands only after the first follow-up went out, that one hadn't seen it: it is sent.
    """
    ws = QueuedWebSocket()
    connection = connection_type(ws)  # type: ignore[arg-type]
    release = {'call-1': asyncio.Event(), 'call-2': asyncio.Event()}

    async def runner(name: str, args: dict[str, Any], call_id: str) -> str:
        await release[call_id].wait()
        return 'added'

    session = RealtimeSession(
        connection, model=FakeRealtimeModel(connection, system='openai'), tool_manager=make_tool_manager(runner)
    )
    async with session:
        await session.send('Add milk')
        await session.send('Add eggs')  # held back behind the first response
        ws.push({'type': 'response.created', 'response': {'id': 'resp-1', 'status': 'in_progress', 'output': []}})
        arguments, item = _tool_call_frames('resp-1', 'call-1')
        ws.push(arguments)
        if tool_answers_before_response_ends:
            release['call-1'].set()
            await _wait_for_output(ws, 'call-1')
        ws.push({'type': 'response.done', 'response': {'id': 'resp-1', 'status': 'completed', 'output': [item]}})
        await ws.wait_for_creates(2)  # the held-back request for "Add eggs"
        release['call-1'].set()
        ws.push({'type': 'response.created', 'response': {'id': 'resp-2', 'status': 'in_progress', 'output': []}})
        arguments, item = _tool_call_frames('resp-2', 'call-2')
        ws.push(arguments)
        if tool_answers_before_response_ends:
            release['call-2'].set()
            await _wait_for_output(ws, 'call-2')
        ws.push({'type': 'response.done', 'response': {'id': 'resp-2', 'status': 'completed', 'output': [item]}})
        await ws.wait_for_creates(3)  # the first call's follow-up, which has the second's result when it can
        release['call-2'].set()
        for frame in response_frames('resp-3', 'Done.'):
            ws.push(frame)
        if not tool_answers_before_response_ends:
            await ws.wait_for_creates(4)  # it hadn't seen the second result: that one is answered too
            for frame in response_frames('resp-4', 'Both added.'):
                ws.push(frame)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await session.wait_for_reply()

    creates = [frame for frame in ws.sent if json.loads(frame)['type'] == 'response.create']
    assert len(creates) == (3 if tool_answers_before_response_ends else 4)


# Eleven Realtime has its own path: a response of ours that starts once the results are in claims the held request
# then (`ElevenLabsRealtimeConnection._answer_held_request`), before its ending is known.
@pytest.mark.parametrize('connection_type', [p for p in CONNECTION_TYPES if p.id != 'eleven-realtime'])
@pytest.mark.parametrize('status', ['incomplete', 'failed'])
async def test_a_held_back_follow_up_is_sent_after_a_response_that_did_not_complete(
    status: str, connection_type: type[OpenAIRealtimeConnection]
) -> None:
    """Only a completed response answered the conversation: after one that ended otherwise, the follow-up is sent."""
    ws = QueuedWebSocket()
    connection = connection_type(ws)  # type: ignore[arg-type]

    async def runner(name: str, args: dict[str, Any], call_id: str) -> str:
        return 'added'

    session = RealtimeSession(
        connection, model=FakeRealtimeModel(connection, system='openai'), tool_manager=make_tool_manager(runner)
    )
    async with session:
        await session.send('Add milk')
        await session.send('Add eggs')  # held back behind the first response
        ws.push({'type': 'response.created', 'response': {'id': 'resp-1', 'status': 'in_progress', 'output': []}})
        arguments, item = _tool_call_frames('resp-1', 'call-1')
        ws.push(arguments)
        await _wait_for_output(ws, 'call-1')
        ws.push({'type': 'response.done', 'response': {'id': 'resp-1', 'status': 'completed', 'output': [item]}})
        await ws.wait_for_creates(2)  # the held-back request for "Add eggs"
        ws.push({'type': 'response.created', 'response': {'id': 'resp-2', 'status': 'in_progress', 'output': []}})
        arguments, item = _tool_call_frames('resp-2', 'call-2')
        ws.push(arguments)
        await _wait_for_output(ws, 'call-2')
        ws.push({'type': 'response.done', 'response': {'id': 'resp-2', 'status': 'completed', 'output': [item]}})
        await ws.wait_for_creates(3)  # the first call's follow-up, which has the second's result
        ws.push({'type': 'response.created', 'response': {'id': 'resp-3', 'status': 'in_progress', 'output': []}})
        ws.push({'type': 'response.done', 'response': {'id': 'resp-3', 'status': status, 'output': []}})
        await ws.wait_for_creates(4)  # it didn't answer: the second call's follow-up goes out
        for frame in response_frames('resp-4', 'Both added.'):
            ws.push(frame)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await session.wait_for_reply()

    creates = [frame for frame in ws.sent if json.loads(frame)['type'] == 'response.create']
    assert len(creates) == 4


@pytest.mark.parametrize('connection_type', CONNECTION_TYPES)
async def test_a_skipped_follow_up_settles_its_tool_round(connection_type: type[OpenAIRealtimeConnection]) -> None:
    """The response that answered a skipped follow-up's results counts as answering them, as a merged request would."""
    ws = QueuedWebSocket()
    connection = connection_type(ws)  # type: ignore[arg-type]

    async def runner(name: str, args: dict[str, Any], call_id: str) -> str:
        return 'added'

    session = RealtimeSession(
        connection, model=FakeRealtimeModel(connection, system='openai'), tool_manager=make_tool_manager(runner)
    )
    async with session:
        await session.send('Add milk')
        await session.send('Add eggs')
        ws.push({'type': 'response.created', 'response': {'id': 'resp-1', 'status': 'in_progress', 'output': []}})
        arguments, item = _tool_call_frames('resp-1', 'call-1')
        ws.push(arguments)
        await _wait_for_output(ws, 'call-1')
        ws.push({'type': 'response.done', 'response': {'id': 'resp-1', 'status': 'completed', 'output': [item]}})
        await ws.wait_for_creates(2)
        ws.push({'type': 'response.created', 'response': {'id': 'resp-2', 'status': 'in_progress', 'output': []}})
        arguments, item = _tool_call_frames('resp-2', 'call-2')
        ws.push(arguments)
        await _wait_for_output(ws, 'call-2')
        ws.push({'type': 'response.done', 'response': {'id': 'resp-2', 'status': 'completed', 'output': [item]}})
        await ws.wait_for_creates(3)
        for frame in response_frames('resp-3', 'Done.'):
            ws.push(frame)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await session.wait_for_reply()

    responses = [message for message in session.all_messages() if isinstance(message, ModelResponse)]
    assert [[type(part).__name__ for part in response.parts] for response in responses] == [
        ['ToolCallPart'],
        ['ToolCallPart'],
        ['SpeechPart'],
    ]


@pytest.mark.parametrize('connection_type', CONNECTION_TYPES)
@pytest.mark.parametrize('new_input', [None, 'spoken_turn', 'committed_turn', 'text_context', 'create_response'])
async def test_a_held_back_follow_up_is_sent_if_something_joined_the_conversation_since_the_last_create(
    new_input: Literal['spoken_turn', 'committed_turn', 'text_context', 'create_response'] | None,
    connection_type: type[OpenAIRealtimeConnection],
) -> None:
    """A message of ours, a turn we committed, or one server VAD committed, since the last `response.create`, is new.

    A request the caller made (`create_response()`) is sent even when nothing is: it may ask for a greeting.
    """
    ws = PushWebSocket()
    conn = connection_type(ws)  # type: ignore[arg-type]
    task = asyncio.create_task(drain(conn))

    def creates() -> int:
        return ws.sent_types().count('response.create')

    await conn.send('Add milk')
    await conn.send('Add eggs')  # held back behind the first response
    ws.push({'type': 'response.created', 'response': {'id': 'resp-1'}})
    arguments, item = _tool_call_frames('resp-1', 'call-1')
    ws.push(arguments)
    await settle()
    await conn.send(ToolResult(tool_call_id='call-1', output='added'))
    ws.push({'type': 'response.done', 'response': {'id': 'resp-1', 'status': 'completed', 'output': [item]}})
    await settle()
    assert creates() == 2  # "Add eggs", with the first call's follow-up held back behind it

    ws.push({'type': 'response.created', 'response': {'id': 'resp-2'}})
    arguments, item = _tool_call_frames('resp-2', 'call-2')
    ws.push(arguments)
    await settle()
    await conn.send(ToolResult(tool_call_id='call-2', output='added'))
    ws.push({'type': 'response.done', 'response': {'id': 'resp-2', 'status': 'completed', 'output': [item]}})
    await settle()
    assert creates() == 3  # the first follow-up, which the second result joined the conversation after

    # The second call's follow-up is now held back behind it, and that one has seen the second result.
    ws.push({'type': 'response.created', 'response': {'id': 'resp-3'}})
    await settle()
    if new_input == 'spoken_turn':
        ws.push({'type': 'input_audio_buffer.committed', 'item_id': 'item_u1', 'previous_item_id': None})
    elif new_input == 'committed_turn':
        await conn.send(CommitAudio())
    elif new_input == 'text_context':
        await conn.send(TextContext('The user is at the store.'))
    elif new_input == 'create_response':
        await conn.send(CreateResponse())
    ws.push({'type': 'response.done', 'response': {'id': 'resp-3', 'status': 'completed', 'output': []}})
    await settle()
    # Eleven Realtime lets the response that starts meanwhile answer the held-back request (its `_answer_held_request`),
    # so by the time the new input joins, nothing is held back: only a request the caller makes is sent.
    held_back_until_done = connection_type is not ElevenLabsRealtimeConnection or new_input == 'create_response'
    assert creates() == (4 if new_input is not None and held_back_until_done else 3)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.parametrize('connection_type', CONNECTION_TYPES)
async def test_an_explicit_response_request_is_sent_when_nothing_is_new_in_the_conversation(
    connection_type: type[OpenAIRealtimeConnection],
) -> None:
    """`create_response()` behind an active response goes out even with nothing new, e.g. to ask for a greeting."""
    ws = PushWebSocket()
    conn = connection_type(ws)  # type: ignore[arg-type]
    task = asyncio.create_task(drain(conn))

    await conn.send(CreateResponse())
    ws.push({'type': 'response.created', 'response': {'id': 'resp-1'}})
    await settle()
    await conn.send(CreateResponse())  # nothing joined the conversation since the first one
    assert ws.sent_types().count('response.create') == 1
    ws.push({'type': 'response.done', 'response': {'id': 'resp-1', 'status': 'completed', 'output': []}})
    await settle()
    assert ws.sent_types().count('response.create') == 2

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
