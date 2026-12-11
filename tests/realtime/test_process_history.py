"""History processors over a realtime session's records.

They run after each exchange and as the session closes, as a standard run's do before each request, and follow what
the session records around them: barge-in cuts, evicted images, and tool results that land behind messages a run
already processed.
"""

from __future__ import annotations as _annotations

import asyncio
import copy
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from typing import Literal

import anyio
import pytest

from pydantic_ai import Agent
from pydantic_ai._framing import SYSTEM_TAG, wrap
from pydantic_ai.capabilities import (
    Hooks,
    ProcessHistory,
)
from pydantic_ai.messages import (
    BinaryContent,
    BinaryImage,
    FunctionToolResultEvent,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SpeechPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.realtime import (
    RealtimeSession,
)
from pydantic_ai.realtime._processed_history import ProcessedHistory
from pydantic_ai.realtime._utils import InstructionChangeContext
from pydantic_ai.realtime.codec import (
    InputRejected,
    OutputTranscript,
    RealtimeCodecEvent,
    ResponseDone,
    ToolCall,
)
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import RunContext
from tests._timeouts import READINESS_WAIT_TIMEOUT

from .test_capabilities import _SECRET_HISTORY  # pyright: ignore[reportPrivateUsage]
from .test_session import (
    _CHUNK,  # pyright: ignore[reportPrivateUsage]
    FakeRealtimeConnection,
    FakeRealtimeModel,
    _consume_until,  # pyright: ignore[reportPrivateUsage]
    _GatedRealtimeConnection,  # pyright: ignore[reportPrivateUsage]
    _is_turn_complete,  # pyright: ignore[reportPrivateUsage]
    _speech,  # pyright: ignore[reportPrivateUsage]
    _until,  # pyright: ignore[reportPrivateUsage]
)


class _Exchanges(FakeRealtimeConnection):
    """Replays each batch of events once the one before it is released, then stays open until the session closes."""

    def __init__(self, *batches: list[RealtimeCodecEvent]) -> None:
        super().__init__([])
        self._batches = batches
        self.releases = [asyncio.Event() for _ in batches[1:]]

    async def codec_events(self) -> AsyncIterator[RealtimeCodecEvent]:
        for index, batch in enumerate(self._batches):
            if index:
                await self.releases[index - 1].wait()
            for event in batch:
                yield event
        await asyncio.Event().wait()


def _said(text: str) -> list[RealtimeCodecEvent]:
    return [OutputTranscript(text=text, is_final=True), ResponseDone()]


def _redact(messages: list[ModelMessage]) -> list[ModelMessage]:
    """Each message that mentions a secret, rebuilt without it."""
    return [
        message
        if 'secret' not in str(message.parts)
        else replace(message, parts=[UserPromptPart('[redacted]')])
        if isinstance(message, ModelRequest)
        else replace(message, parts=[TextPart('[redacted]')])
        for message in messages
    ]


def _processed(session: RealtimeSession) -> bool:
    """Whether the history processors are done with what the session handed them."""
    task = session._history_processing  # pyright: ignore[reportPrivateUsage]
    return task is not None and task.done()


def _replies(messages: Sequence[ModelMessage]) -> list[str]:
    return [message.text or '' for message in messages if isinstance(message, ModelResponse)]


async def test_process_history_runs_over_what_the_session_records() -> None:
    """The history processors run after each exchange, over what the session recorded, as a standard run's do.

    A redaction applies to what the model said during the session: `all_messages()` shows it once the exchange is
    over, and the run result and its `new_messages()` hold it.
    """
    conn = _Exchanges(_said('Your code is secret-7.'))
    agent = Agent(capabilities=[ProcessHistory(_redact)], deps_type=type(None))
    async with agent.realtime(FakeRealtimeModel(conn)).session() as session:
        await _consume_until(aiter(session), _is_turn_complete)
        await _until(lambda: 'secret' not in str(session.all_messages()))
        assert _replies(session.new_messages()) == ['[redacted]']

    assert session.result is not None
    assert 'secret' not in str(session.result.all_messages())
    assert session.result.new_messages() == session.new_messages() == session.all_messages()
    # The output is what the model said, as a standard run's is: the processors only change the history.
    assert session.result.output == 'Your code is secret-7.'


async def test_process_history_gets_its_previous_output() -> None:
    """Each run gets what the processors made of the history before, followed by what was recorded since.

    As a standard run feeds its processed history into the next request, rather than processing the raw history
    again. Processors get a copy of the run context, whose `messages` is what they process, and copies of the messages,
    so editing one in place doesn't edit the session's records. With nothing new recorded, they don't run again as the
    session closes.
    """
    inputs: list[list[ModelMessage]] = []
    outputs: list[list[ModelMessage]] = []

    def copy_responses(ctx: RunContext[None], messages: list[ModelMessage]) -> list[ModelMessage]:
        assert ctx.messages == messages
        assert ctx.messages is not messages
        inputs.append(messages)
        outputs.append(
            [
                replace(message, provider_name='processed') if isinstance(message, ModelResponse) else message
                for message in messages
            ]
        )
        return outputs[-1]

    conn = _Exchanges(_said('One.'), _said('Two.'))
    agent = Agent(capabilities=[ProcessHistory(copy_responses)], deps_type=type(None))
    async with agent.realtime(FakeRealtimeModel(conn)).session() as session:
        events = aiter(session)
        await _consume_until(events, _is_turn_complete)
        await _until(lambda: len(outputs) == 1)
        conn.releases[0].set()
        await _consume_until(events, _is_turn_complete)
        await _until(lambda: len(outputs) == 2)

    assert len(inputs) == 2
    assert len(inputs[1]) == len(outputs[0]) + 1
    assert inputs[1][: len(outputs[0])] == outputs[0]
    assert not any(seen is made for seen, made in zip(inputs[1], outputs[0]))
    assert session.all_messages() == outputs[1]
    assert [message.provider_name for message in session.all_messages() if isinstance(message, ModelResponse)] == [
        'processed',
        'processed',
    ]
    assert not any(
        isinstance(message, ModelResponse) and message.provider_name == 'processed'
        for message in session._core.all_messages()  # pyright: ignore[reportPrivateUsage]
    )


async def test_new_messages_follow_processors_that_trim_the_history() -> None:
    """`new_messages()` start at the first message the session recorded, as a standard run's do.

    So a processor that trims what came before them doesn't move the boundary into the session's own messages.
    """
    agent = Agent(capabilities=[ProcessHistory(lambda messages: messages[-2:])], deps_type=type(None))
    conn = _Exchanges(_said('One.'))
    async with agent.realtime(FakeRealtimeModel(conn), message_history=_SECRET_HISTORY).session() as session:
        await _consume_until(aiter(session), _is_turn_complete)
        await _until(lambda: _processed(session))
        assert session.all_messages()[0] is _SECRET_HISTORY[1]
        assert session.new_messages() == session.all_messages()[1:]
        assert _replies(session.new_messages()) == ['One.']

    assert session.result is not None
    assert session.result.new_messages() == session.result.all_messages()[1:]
    assert _replies(session.result.new_messages()) == ['One.']


class _Uncopyable:
    """A tool return value that can't be copied and has no `__eq__`, like one holding a client or a lock."""

    def __deepcopy__(self, memo: dict[int, object]) -> _Uncopyable:
        # The session never copies what a tool returned.
        raise TypeError('cannot copy')  # pragma: no cover


async def test_an_image_evicted_from_a_turn_the_processors_rebuilt_goes_from_the_processed_history() -> None:
    """An image `retain_images_max` evicts goes from the processed history too, even from a copy an earlier run made.

    So the cap still bounds what the session keeps when the processors rebuild the turns that hold images.
    """
    first = BinaryImage(data=b'first-frame', media_type='image/png')
    second = BinaryImage(data=b'second-frame', media_type='image/png')

    def rebuild(messages: list[ModelMessage]) -> list[ModelMessage]:
        return [replace(message, parts=list(message.parts)) for message in messages]

    conn = _Exchanges(_said('One.'), _said('Two.'), _said('Three.'))
    agent = Agent(capabilities=[ProcessHistory(rebuild)], deps_type=type(None))
    async with agent.realtime(FakeRealtimeModel(conn)).session(retain_images_max=1) as session:
        events = aiter(session)
        await session.send(first, respond=False)
        await _consume_until(events, _is_turn_complete)
        await _until(lambda: _processed(session))
        # Two more exchanges, so that the run before the latest one rebuilt the image's turn.
        for release in conn.releases:
            release.set()
            await _consume_until(events, _is_turn_complete)
            await _until(lambda: _processed(session))
        assert 'first-frame' in str(session.all_messages())

        await session.send(second, respond=False)
        await _until(lambda: _processed(session) and 'first-frame' not in str(session.all_messages()))
        assert 'second-frame' in str(session.all_messages())

    assert session.result is not None
    assert 'first-frame' not in str(session.result.all_messages())


async def test_process_history_hands_out_tool_return_values_uncopied() -> None:
    """The processors' copies hold what the messages hold, so a tool's return value needn't be copyable or comparable.

    And a message holding one that the processors return untouched is still passed through.
    """
    returned = _Uncopyable()
    seeded: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Look it up.')]),
        ModelResponse(parts=[ToolCallPart('lookup', {}, tool_call_id='call-1')]),
        ModelRequest(parts=[ToolReturnPart('lookup', returned, tool_call_id='call-1')]),
    ]
    runs: list[list[ModelMessage]] = []

    def record(messages: list[ModelMessage]) -> list[ModelMessage]:
        runs.append(messages)
        return messages

    agent = Agent(capabilities=[ProcessHistory(record)], deps_type=type(None))
    conn = _Exchanges(_said('Found it.'))
    async with agent.realtime(FakeRealtimeModel(conn), message_history=seeded).session() as session:
        await _consume_until(aiter(session), _is_turn_complete)
        await _until(lambda: _processed(session))
        assert session.all_messages()[2] is seeded[2]

    assert len(runs) >= 2
    assert session.result is not None


async def test_process_history_runs_as_the_session_closes() -> None:
    """What the session recorded after its last exchange is processed as it closes, before the run result is built.

    Until then, `all_messages()` holds it as recorded.
    """
    conn = _Exchanges(_said('Hello.'))
    agent = Agent(capabilities=[ProcessHistory(_redact)], deps_type=type(None))
    async with agent.realtime(FakeRealtimeModel(conn)).session() as session:
        await _consume_until(aiter(session), _is_turn_complete)
        await session.send('My code is secret-7.', respond=False)
        await _until(lambda: 'secret' in str(session.all_messages()))

    assert session.result is not None
    assert 'secret' not in str(session.result.all_messages())
    assert 'secret' not in str(session.all_messages())


@pytest.mark.parametrize('on_close', [False, True], ids=['after-an-exchange', 'as-the-session-closes'])
async def test_history_processor_can_close_the_session(on_close: bool) -> None:
    """A processor that closes the session through `ctx.realtime_session` doesn't wait on the teardown waiting on it.

    Whether it runs after an exchange, or in the last run, which the teardown runs itself.
    """
    closed: list[bool] = []

    async def close(ctx: RunContext[None], messages: list[ModelMessage]) -> list[ModelMessage]:
        session = ctx.realtime_session
        assert session is not None
        closed.append(True)
        await session.close()
        return messages

    conn = _Exchanges([] if on_close else _said('Hello.'))
    agent = Agent(capabilities=[ProcessHistory(close)], deps_type=type(None))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with agent.realtime(FakeRealtimeModel(conn)).session() as session:
            if on_close:
                await session.send('Goodbye.', respond=False)
            else:
                await _consume_until(aiter(session), _is_turn_complete)
                await _until(lambda: session.closed)
    assert closed == [True]
    assert session.result is not None


async def test_session_records_while_history_processors_run() -> None:
    """The session goes on recording while a processor awaits, and the processors run one at a time.

    What was recorded while they ran is processed in another run once they're done.
    """
    release = asyncio.Event()
    running: list[int] = []
    inputs: list[list[ModelMessage]] = []

    async def slow(messages: list[ModelMessage]) -> list[ModelMessage]:
        running.append(len(running) + 1)
        inputs.append(messages)
        await release.wait()
        assert running.pop() == 1
        return messages

    conn = _Exchanges(_said('One.'), _said('Two.'))
    agent = Agent(capabilities=[ProcessHistory(slow)], deps_type=type(None))
    async with agent.realtime(FakeRealtimeModel(conn)).session() as session:
        events = aiter(session)
        await _consume_until(events, _is_turn_complete)
        await _until(lambda: len(inputs) == 1)
        conn.releases[0].set()
        await _consume_until(events, _is_turn_complete)
        assert _replies(session.all_messages()) == ['One.', 'Two.']
        assert running == [1]
        release.set()
        await _until(lambda: len(inputs) == 2)
        assert _replies(inputs[1]) == ['One.', 'Two.']

    assert len(inputs) == 2


async def test_tools_and_reconnects_get_the_processed_history() -> None:
    """A tool's `ctx.messages` and the history a reconnect replays are what the processors made of the history."""
    seen: list[ModelMessage] = []
    resolved_over: list[str] = []
    agent = Agent(capabilities=[ProcessHistory(_redact)], deps_type=type(None))

    @agent.tool
    async def recall(ctx: RunContext[None]) -> str:
        seen.extend(ctx.messages)
        return 'ok'

    @agent.instructions(name='history')
    async def history(ctx: RunContext[None]) -> str:
        resolved_over.append(str(ctx.messages))
        return 'Be brief.'

    conn = _Exchanges(
        _said('Your code is secret-7.'), [ToolCall(tool_call_id='t1', tool_name='recall', args='{}'), ResponseDone()]
    )
    async with agent.realtime(FakeRealtimeModel(conn)).session() as session:
        events = aiter(session)
        await _consume_until(events, _is_turn_complete)
        await _until(lambda: 'secret' not in str(session.all_messages()))
        replayed = session._replayable_messages()  # pyright: ignore[reportPrivateUsage]
        conn.releases[0].set()
        await _consume_until(events, lambda event: isinstance(event, FunctionToolResultEvent))

    assert _replies(replayed) == ['[redacted]']
    assert _replies(seen) == ['[redacted]', '']
    # The instructions resolved before the tool's result asks for the next response read the processed history too.
    assert any('[redacted]' in messages and 'secret' not in messages for messages in resolved_over)


def _cuts(messages: Sequence[ModelMessage]) -> list[tuple[str, list[int | None]]]:
    return [
        (message.state, [part.interrupted_at_ms for part in message.parts if isinstance(part, SpeechPart)])
        for message in messages
        if isinstance(message, ModelResponse)
    ]


@pytest.mark.parametrize('change', ['passed-through', 'rebuilt', 'edited-in-place'])
@pytest.mark.parametrize('during_a_run', [False, True], ids=['after-the-run', 'during-a-run'])
async def test_barge_in_cut_after_the_exchange_reaches_the_processed_history(
    change: Literal['passed-through', 'rebuilt', 'edited-in-place'], during_a_run: bool
) -> None:
    """A barge-in cuts off a reply that already finished, often once its exchange is over and being processed.

    A reply the processors passed through is swapped for its cut copy, as the session's own history swaps it. One they
    rebuilt, or edited in place, is processed again, from the history before it: the cut copy doesn't bring back what
    they changed. A cut made while they run reaches what they return.
    """
    release = asyncio.Event()
    inputs: list[list[ModelMessage]] = []
    rebuilds = change != 'passed-through'

    async def process(messages: list[ModelMessage]) -> list[ModelMessage]:
        inputs.append(messages)
        if during_a_run and len(inputs) == 1:
            await release.wait()
        for message in messages:
            if change == 'edited-in-place' and isinstance(message, ModelResponse):
                message.provider_name = 'edited'
        return [
            replace(message) if change == 'rebuilt' and isinstance(message, ModelResponse) else message
            for message in messages
        ]

    conn = _GatedRealtimeConnection([*_speech('item-a', 2), ResponseDone()], [])
    agent = Agent(capabilities=[ProcessHistory(process)], deps_type=type(None))
    runs = 2 if rebuilds else 1
    async with agent.realtime(FakeRealtimeModel(conn)).session() as session:
        stream = session.stream_audio()
        events = aiter(session)
        await _consume_until(events, _is_turn_complete)
        await _until(lambda: len(inputs) == 1 and (during_a_run or _processed(session)))
        await anext(stream)  # the second chunk stays buffered and unheard
        assert await session.interrupt(played_bytes=_CHUNK) is True
        release.set()
        await _until(lambda: len(inputs) == runs and _processed(session))
        assert _cuts(session.all_messages()) == [('interrupted', [100])]
        edited = [
            message.provider_name for message in session.all_messages() if isinstance(message, ModelResponse)
        ] == ['edited']
        assert edited == (change == 'edited-in-place')
        # The session's own records are left as recorded.
        assert not any(
            isinstance(message, ModelResponse) and message.provider_name == 'edited'
            for message in session._core.all_messages()  # pyright: ignore[reportPrivateUsage]
        )
        conn.release.set()
        _ = [event async for event in events]

    assert len(inputs) == runs
    assert _cuts(inputs[-1]) == ([('interrupted', [100])] if rebuilds else [('complete', [None])])


async def test_history_processor_failing_mid_session_fails_the_session() -> None:
    """A processor failing after an exchange is the session's failure, as a failing tool's is.

    The session keeps what the processors made of its history before. They don't run again, even as it closes: a
    standard run doesn't retry a processor that raised, and the failure isn't raised a second time from `close()`.
    """
    calls = 0

    def flaky(messages: list[ModelMessage]) -> list[ModelMessage]:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise RuntimeError('history rejected')
        return _redact(messages)

    conn = _Exchanges(_said('Your code is secret-7.'), _said('Two.'))
    agent = Agent(capabilities=[ProcessHistory(flaky)], deps_type=type(None))
    async with agent.realtime(FakeRealtimeModel(conn)).session() as session:
        events = aiter(session)
        await _consume_until(events, _is_turn_complete)
        await _until(lambda: 'secret' not in str(session.all_messages()))
        conn.releases[0].set()
        with pytest.raises(RuntimeError, match='history rejected'):
            async for _ in events:
                pass
        assert _replies(session.all_messages()) == ['[redacted]', 'Two.']

    assert calls == 2
    assert session.result is not None
    assert _replies(session.result.all_messages()) == ['[redacted]', 'Two.']


async def test_history_processor_failing_as_the_session_closes_goes_through_on_run_error() -> None:
    """A processor failing as the session closes fails the session's run, through `on_run_error`, as one at connect does."""
    errors: list[BaseException] = []
    calls: list[int] = []
    hooks = Hooks[None]()

    @hooks.on.process_history
    async def fail_last(ctx: RunContext[None], messages: list[ModelMessage]) -> list[ModelMessage]:
        calls.append(len(messages))
        if len(calls) > 1:
            raise RuntimeError('history rejected')
        return messages

    @hooks.on.run_error
    async def record(ctx: RunContext[None], *, error: BaseException) -> AgentRunResult[str]:
        errors.append(error)
        raise error

    conn = _Exchanges(_said('Hello.'))
    agent = Agent(capabilities=[hooks], deps_type=type(None))
    with pytest.raises(RuntimeError, match='history rejected'):
        async with agent.realtime(FakeRealtimeModel(conn)).session() as session:
            await _consume_until(aiter(session), _is_turn_complete)
            await _until(lambda: len(calls) == 1 and _processed(session))
            await session.send('Goodbye.', respond=False)
    # The exchange's run went through; the last one, over what was recorded after it, raised from `close()`.
    assert len(calls) == 2
    assert [str(error) for error in errors] == ['history rejected']


@pytest.mark.parametrize('processing', [False, True], ids=['idle', 'processing'])
async def test_cancelled_session_stops_processing_history(processing: bool) -> None:
    """A session closed by cancellation stops its history processors rather than running them again, as a cancelled
    run does."""
    started = asyncio.Event()
    calls: list[str] = []

    async def process(messages: list[ModelMessage]) -> list[ModelMessage]:
        calls.append('started')
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            calls.append('stopped')
        return messages  # pragma: no cover

    conn = _Exchanges(_said('Hello.') if processing else [])
    agent = Agent(system_prompt='Be brief.', capabilities=[ProcessHistory(process)], deps_type=type(None))
    sessions: list[RealtimeSession] = []
    with anyio.CancelScope() as scope:
        async with agent.realtime(FakeRealtimeModel(conn)).session() as session:
            sessions.append(session)
            if processing:
                await _consume_until(aiter(session), _is_turn_complete)
                await started.wait()
            scope.cancel()
            await asyncio.Event().wait()

    assert sessions[0].closed
    assert calls == (['started', 'stopped'] if processing else [])


def _copy_all(messages: list[ModelMessage]) -> list[ModelMessage]:
    return copy.deepcopy(messages)


async def test_a_processors_copy_of_a_change_the_provider_later_refused_is_not_replayed() -> None:
    """A change the provider refuses after a processor copied it never reached the model, so a reconnect leaves it out.

    Until the processors run again without it, the copy is still in what they made of the history.
    """
    state = {'mood': 'cheerful'}
    rerun_started, release_rerun = asyncio.Event(), asyncio.Event()
    calls = 0

    async def copy_all(messages: list[ModelMessage]) -> list[ModelMessage]:
        nonlocal calls
        calls += 1
        if calls == 3:
            rerun_started.set()
            await release_rerun.wait()
        return _copy_all(messages)

    agent = Agent(
        instructions='You are a voice assistant.', capabilities=[ProcessHistory(copy_all)], deps_type=type(None)
    )

    @agent.instructions(name='mood')
    async def mood() -> str:
        return f'Be {state["mood"]}.'

    conn = _Exchanges(_said('Reply 0.'), _said('Reply 1.'), [InputRejected(0, refused='content')])
    releases = iter(conn.releases)
    async with agent.realtime(FakeRealtimeModel(conn)).session() as session:
        events = aiter(session)
        changes = session._instruction_changes  # pyright: ignore[reportPrivateUsage]
        state['mood'] = 'calm'
        await _consume_until(events, _is_turn_complete)
        await session._await_instruction_refresh()  # pyright: ignore[reportPrivateUsage]
        assert changes
        next(releases).set()
        await _consume_until(events, _is_turn_complete)
        await _until(
            lambda: any(message == changes[0] and message is not changes[0] for message in session.all_messages())
        )
        next(releases).set()
        await rerun_started.wait()
        assert not any(message is changes[0] for message in session._core.all_messages())  # pyright: ignore[reportPrivateUsage]
        assert any(message == changes[0] for message in session.all_messages())
        replayed = session._replayable_messages()  # pyright: ignore[reportPrivateUsage]
        release_rerun.set()

    # Only the change the session sent again once the first was refused, where it was sent: after both replies.
    assert _replies(replayed) == ['Reply 0.', 'Reply 1.']
    assert isinstance(replayed[0], ModelResponse) and isinstance(replayed[1], ModelResponse)
    resent = replayed[2]
    assert isinstance(resent, ModelRequest) and len(replayed) == 3
    (part,) = resent.parts
    assert isinstance(part, UserPromptPart)
    assert part.content == wrap(SYSTEM_TAG, '<pyai:context id="agent:mood">\nBe calm.\n</pyai:context>')


async def test_a_processors_copy_of_an_instruction_change_is_still_the_change() -> None:
    """A processor that copies the history copies the instruction changes the session delivered too.

    The copy is still taken for the change: a reconnect replays it as the system prompt it was sent as, rather than as
    what the request holds, and the change isn't delivered again.
    """
    state = {'mood': 'cheerful'}
    agent = Agent(
        instructions='You are a voice assistant.',
        capabilities=[ProcessHistory(_copy_all)],
        deps_type=type(None),
    )

    @agent.instructions(name='mood')
    async def mood() -> str:
        return f'Be {state["mood"]}.'

    conn = _Exchanges(*(_said(f'Reply {number}.') for number in range(4)))
    releases = iter(conn.releases)
    async with agent.realtime(FakeRealtimeModel(conn)).session() as session:
        events = aiter(session)
        changes = session._instruction_changes  # pyright: ignore[reportPrivateUsage]

        def copied() -> bool:
            return any(message == changes[0] and message is not changes[0] for message in session.all_messages())

        state['mood'] = 'calm'
        await _consume_until(events, _is_turn_complete)
        await session._await_instruction_refresh()  # pyright: ignore[reportPrivateUsage]
        assert changes
        # The provider adds the change to its conversation with the next response.
        next(releases).set()
        await _consume_until(events, _is_turn_complete)
        assert any(message is changes[0] for message in session._core.all_messages())  # pyright: ignore[reportPrivateUsage]
        next(releases).set()
        await _consume_until(events, _is_turn_complete)
        await _until(copied)
        next(releases).set()
        await _consume_until(events, _is_turn_complete)
        await session._await_instruction_refresh()  # pyright: ignore[reportPrivateUsage]
        replayed = session._replayable_messages()  # pyright: ignore[reportPrivateUsage]

    (change,) = [content for content in conn.sent if isinstance(content, InstructionChangeContext)]
    assert not any(isinstance(part, InstructionDeltaPart) for message in replayed for part in message.parts)
    assert any(
        isinstance(part, UserPromptPart) and part.content == wrap(SYSTEM_TAG, change.system_prompt)
        for message in replayed
        for part in message.parts
    )


async def test_sessions_without_history_processors_read_history_as_recorded() -> None:
    """Without history processors, the session reads its history straight off what it recorded, and starts no runs."""
    conn = _Exchanges(_said('Hello.'))
    async with Agent(deps_type=type(None)).realtime(FakeRealtimeModel(conn)).session() as session:
        await _consume_until(aiter(session), _is_turn_complete)
        recorded = session._core.all_messages()  # pyright: ignore[reportPrivateUsage]
        assert all(message is kept for message, kept in zip(session.all_messages(), recorded, strict=True))
        assert session._history_processing is None  # pyright: ignore[reportPrivateUsage]


# --- the processed history's bookkeeping --------------------------------------------------------------
# Unit tests: a session reaches each of these orderings only when a processing run, which runs in the background,
# starts or finishes at a particular point relative to what the session records: a tool's result recorded behind
# messages a run already processed, a cut or eviction landing while a run is under way, or one landing on a copy that a
# run before the latest one rebuilt. A session test can't schedule that deterministically. The session tests in
# `test_capabilities.py` cover the orderings a session can be driven into.


def _request(text: str) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(text)])


def _response(text: str) -> ModelResponse:
    return ModelResponse(parts=[TextPart(text)])


def test_processed_history_reprocesses_a_message_recorded_ahead_of_processed_ones() -> None:
    """A tool's result recorded after messages already processed runs the processors over the session again.

    Until it's processed, readers get it right after the processors' output.
    """
    seed, call, later = _request('seed'), _response('call'), _request('later')
    history = ProcessedHistory([seed])
    run = history.start_run([seed, call, later])
    assert run is not None
    assert run.messages == [seed, call, later]
    rebuilt = replace(call)
    assert history.finish_run(run, [seed, rebuilt, later]) is False
    assert history.start_run([seed, call, later]) is None

    result = _request('result')
    recorded = [seed, call, result, later]
    assert history.view(recorded) == [seed, rebuilt, later, result]
    run = history.start_run(recorded)
    assert run is not None
    assert run.messages == recorded


def test_processed_history_puts_a_late_tool_result_after_its_passed_through_call() -> None:
    """Until the processors run again, a tool's result recorded late follows its call, where they passed the call through.

    So a history read meanwhile still has each result right after its call, as a standard run's history must.
    """
    seed, call, later = _request('seed'), _response('call'), _request('later')
    history = ProcessedHistory([seed])
    run = history.start_run([seed, call, later])
    assert run is not None
    summary = _request('summary')
    history.finish_run(run, [seed, call, later, summary])

    result = _request('result')
    assert history.view([seed, call, result, later]) == [seed, call, result, later, summary]
    reply = _response('reply')
    assert history.view([seed, call, result, later, reply]) == [seed, call, result, later, summary, reply]


def test_processed_history_takes_swaps_made_during_a_run() -> None:
    """A message swapped while the processors run is swapped in their output, or processed again if they rebuilt it."""
    seed, reply = _request('seed'), _response('reply')
    cut = replace(reply, state='interrupted')

    history = ProcessedHistory([seed])
    run = history.start_run([seed, reply])
    assert run is not None
    assert history.swapped(reply, cut) is False
    assert history.view([seed, cut]) == [seed, cut]
    assert history.finish_run(run, [seed, reply]) is False
    assert history.view([seed, cut]) == [seed, cut]

    history = ProcessedHistory([seed])
    run = history.start_run([seed, reply])
    assert run is not None
    history.swapped(reply, cut)
    assert history.finish_run(run, [seed, replace(reply)]) is True
    run = history.start_run([seed, cut])
    assert run is not None
    assert run.messages == [seed, cut]


def test_processed_history_leaves_a_message_an_earlier_run_rebuilt_as_it_made_it() -> None:
    """A late change to a message an earlier run rebuilt doesn't run the processors over the session again."""
    seed, first, second = _request('seed'), _response('first'), _response('second')
    history = ProcessedHistory([seed])
    run = history.start_run([seed, first])
    assert run is not None
    rebuilt = replace(first)
    history.finish_run(run, [seed, rebuilt])
    run = history.start_run([seed, first, second])
    assert run is not None
    assert run.messages == [seed, rebuilt, second]
    history.finish_run(run, run.messages)

    cut = replace(first, state='interrupted')
    assert history.swapped(first, cut) is False
    assert history.view([seed, cut, second]) == [seed, rebuilt, second]
    assert history.start_run([seed, cut, second]) is None


def test_processed_history_reruns_when_the_latest_run_rebuilt_what_the_run_before_passed_through() -> None:
    """A late change to a message the latest run rebuilt runs it again, even if a run before passed the message through.

    A processor that rewrites messages once they've aged (a sliding window, say) rebuilds them in a later run.
    """
    seed, first, second = _request('seed'), _response('first'), _response('second')
    history = ProcessedHistory([seed])
    run = history.start_run([seed, first])
    assert run is not None
    history.finish_run(run, run.messages)
    run = history.start_run([seed, first, second])
    assert run is not None
    assert run.messages == [seed, first, second]
    summary = _request('summary')
    history.finish_run(run, [seed, summary, second])

    cut = replace(first, state='interrupted')
    assert history.swapped(first, cut) is True
    run = history.start_run([seed, cut, second])
    assert run is not None
    assert run.messages == [seed, cut, second]


def test_processed_history_drops_evicted_audio_from_a_rebuilt_copy() -> None:
    """Audio the retained-audio budget evicts goes from the processors' copy too, even one an earlier run rebuilt.

    So processed history stays within the budget, and the copy keeps the transcript the processors made.
    """
    seed = _request('seed')
    audio = BinaryContent(data=b'\x00\x01' * 8, media_type='audio/pcm')
    turn = ModelRequest(
        parts=[SpeechPart(speaker='user', transcript='my code is 7', audio=audio), UserPromptPart('typed too')]
    )
    history = ProcessedHistory([seed])
    run = history.start_run([seed, turn])
    assert run is not None
    redacted = replace(turn, parts=[replace(turn.parts[0], transcript='[redacted]'), turn.parts[1]])
    history.finish_run(run, [seed, redacted])
    reply = _response('reply')
    run = history.start_run([seed, turn, reply])
    assert run is not None
    history.finish_run(run, run.messages)

    evicted = replace(turn, parts=[replace(turn.parts[0], audio=None), turn.parts[1]])
    assert history.swapped(turn, evicted) is False
    view = history.view([seed, evicted, reply])
    assert view[0] is seed and view[2] is reply
    assert view[1].parts == [SpeechPart(speaker='user', transcript='[redacted]'), turn.parts[1]]


def test_processed_history_follows_a_message_taken_out() -> None:
    """A recorded message taken out of history (an image evicted, say) goes from the processors' output too."""
    seed, image, reply = _request('seed'), _request('image'), _response('reply')
    history = ProcessedHistory([seed])
    run = history.start_run([seed, image, reply])
    assert run is not None
    history.finish_run(run, [seed, image, reply])
    assert history.swapped(image, None) is False
    assert history.view([seed, reply]) == [seed, reply]
    assert history.start_run([seed, reply]) is None


def test_processed_history_keeps_its_output_when_a_run_fails() -> None:
    """A failed run leaves the processors' last output, and swaps after it aren't held for it."""
    seed, reply = _request('seed'), _response('reply')
    history = ProcessedHistory([seed])
    run = history.start_run([seed, reply])
    assert run is not None
    history.abandon_run()
    cut = replace(reply, state='interrupted')
    assert history.swapped(reply, cut) is False
    assert history.view([seed, cut]) == [seed, cut]
