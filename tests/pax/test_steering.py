"""Busy input steers the running turn at its next checkpoint by default, through core delivery; a follow-up after
the turn is the explicit alternative.

These tests pin Pax's local editor and session state machine and the order of its events, driven by `TestModel`
and `ProcessHistory` gates. They make no provider request, so there is nothing for a cassette to record.
"""

from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from io import StringIO
from itertools import takewhile
from pathlib import Path

import anyio
import pytest
from rich.console import Console
from rich.text import Text

from pydantic_ai import (
    Agent,
    AgentRunResult,
    AgentStreamEvent,
    DeferredToolRequests,
    FinalResultEvent,
    ModelRequestNode,
    ModelRetry,
    PartStartEvent,
    RunContext,
)
from pydantic_ai.capabilities import AbstractCapability, AgentNode, ProcessHistory
from pydantic_ai.messages import (
    BinaryContent,
    EnqueuedMessagesEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness.peers import PeerMessagePart
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import TurnStart
from pydantic_ai_pax.runtime import session as session_module
from pydantic_ai_pax.runtime.peer_input import peer_message
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt, PromptWakeup
from pydantic_ai_pax.ui.rendering.rendering import StreamRenderer
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.conftest import no_leaked_tasks
from tests.pax.test_live_prompt import editor


def _headless_shell(
    agent: Agent[None, str], tmp_path: Path, transcript: StringIO, *, width: int | None = None
) -> SessionRuntime[None, str]:
    return create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=transcript, width=width),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )


async def test_checkpoint_refusal_queues_the_draft_once_after_the_turn() -> None:
    """A draft the run refuses is queued once after older entries, with a notice that the next key clears (#18334).

    No delivery choice opens and nothing is dropped; the queued draft runs as its own turn later.
    """
    started, release = anyio.Event(), anyio.Event()
    agent = Agent(TestModel())

    @agent.tool_plain
    async def work() -> str:
        started.set()
        await release.wait()
        return 'done'

    session = Session(agent, deps=None)
    async with editor() as (live, _, _):
        live.busy_delivery = lambda: 'next-checkpoint'
        live.steer = session.steer
        async with running(live):
            # The editor can still be busy after the session stops accepting.
            live.submit('older')
            live.buffer.replace('correction')
            live.feed('enter')
            assert live.notice == 'Run not accepting steering; queued after this turn.'
            assert live.buffer.text == '' and live.queued_messages == ('older', 'correction')
            assert Text.from_ansi(live.frame()[-1]).plain.startswith('Run not accepting')
            # The notice is not sticky: the next key brings the model/status footer back.
            live.feed('x')
            assert live.notice == '' and Text.from_ansi(live.frame()[-1]).plain.startswith('ready')
            live.buffer.replace('')
            live.interrupts.cancel()
        assert [await live.read(), await live.read()] == ['older', 'correction']
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(session.prompt, 'next')
            await started.wait()
            async with running(live):
                live.buffer.replace('steer me')
                live.feed('enter')
                assert live.buffer.text == '' and not live.queued_messages
                assert session.steering_status() == 'Steering at next checkpoint: 1'
                release.set()
                live.feed('escape')
        assert session.steering_status() == ''


@pytest.mark.parametrize('retry', [False, True])
async def test_checkpoint_between_tool_and_request(retry: bool) -> None:
    preparing, release = anyio.Event(), anyio.Event()
    calls = 0

    async def pause(messages: list[ModelMessage]) -> list[ModelMessage]:
        if calls == 1:
            preparing.set()
            await release.wait()
        return messages

    requests: list[list[ModelMessage]] = []

    class RecordingModel(TestModel):
        def _request(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            requests.append(list(messages))
            return super()._request(messages, model_settings, model_request_parameters)

    agent = Agent(RecordingModel(), capabilities=[ProcessHistory(pause)])

    @agent.tool_plain
    async def work() -> str:
        nonlocal calls
        calls += 1
        if retry and calls == 1:
            raise ModelRetry('try again')
        return 'done'

    session = Session(agent, deps=None)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(session.prompt, 'start')
            await preparing.wait()
            assert len(requests) == 1
            assert session.steer('correction')
            assert session.steering_status() == 'Steering at next checkpoint: 1'
            release.set()
    assert calls == (2 if retry else 1)
    assert [
        sum(isinstance(p, UserPromptPart) and p.content == 'correction' for m in request for p in m.parts)
        for request in requests
    ] == ([0, 1, 1] if retry else [0, 1])
    assert session.steering_status() == ''
    assert session.unread_steering == []
    assert [
        part.content for message in session.messages for part in message.parts if isinstance(part, UserPromptPart)
    ] == ['start', 'correction']


@pytest.mark.parametrize('supplied_handler', [False, True])
async def test_enter_during_run_teardown_queues_follow_up(supplied_handler: bool) -> None:
    finishing, release = anyio.Event(), anyio.Event()

    class PauseAfterRun(AbstractCapability[None]):
        async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
            finishing.set()
            await release.wait()
            return result

    async def handler(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in events:
            pass
        finishing.set()
        await release.wait()

    class ObservedAgent(Agent[None, str]):
        @property
        def event_stream_handler(self):
            return handler if supplied_handler else None

    session = Session(ObservedAgent(TestModel(), deps_type=type(None), capabilities=[PauseAfterRun()]), deps=None)
    async with editor() as (live, _, _):
        live.steer = session.steer
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(session.prompt, 'start')
            await finishing.wait()
            live.buffer.replace('follow up during teardown')
            live.feed('enter')
            assert await live.read() == 'follow up during teardown'
            release.set()
        assert not session.steer('finished')


@pytest.mark.parametrize('sequence', ['\x1b\r', '\x1b[13;3u', '\x1b[27;3;13~'])
async def test_enter_queues_alt_enter_steers_oldest(sequence: str) -> None:
    accepted: list[str] = []

    delivered = anyio.Event()

    def steer(text: str) -> bool:
        accepted.append(text)
        delivered.set()
        return True

    async with editor() as (live, pipe, _):
        live.steer = steer
        live.buffer.replace('change direction')
        live.feed('enter')
        assert accepted == []
        assert live.queued_messages == ('change direction',)
        assert live.buffer.text == ''
        live.buffer.replace('follow up')
        live.feed('enter')
        pipe.send_text(sequence)
        await delivered.wait()
        assert accepted == ['change direction']
        assert live.queued_messages == ('follow up',)
        assert await live.read() == 'follow up'
        live.buffer.replace('/help')
        live.feed('enter')
        assert await live.read() == '/help'
        assert accepted == ['change direction']
        assert Text.from_ansi(live.frame()[-1]).plain == 'ready'

        def idle(text: str) -> bool:
            return False  # pragma: no cover

        live.steer = idle
        live.buffer.replace('idle prompt')
        live.feed('enter')
        assert await live.read() == 'idle prompt'


@pytest.mark.parametrize('sequence', ['\x1b\r', '\x1b[13;3u', '\x1b[27;3;13~'])
async def test_alt_enter_steers_the_typed_draft_ahead_of_the_queue(sequence: str) -> None:
    accepted: list[str] = []
    delivered = anyio.Event()

    def steer(text: str) -> bool:
        accepted.append(text)
        delivered.set()
        return True

    async with editor() as (live, pipe, _):
        live.steer = steer
        queue(live, 'queued follow up')
        live.buffer.replace('  change direction  ')
        pipe.send_text(sequence)
        await delivered.wait()
        assert accepted == ['change direction']
        assert live.buffer.text == ''
        assert live.buffer.history[-1] == live.history.get_strings()[-1] == 'change direction'
        assert live.queued_messages == ('queued follow up',)
        assert await live.read() == 'queued follow up'


# Without the kitty/CSI-u protocol, terminals send Ctrl+N as the raw `\x0e` byte.
@pytest.mark.parametrize('sequence', ['\x0e', '\x1b[110;5u'])
async def test_ctrl_n_promotes_oldest_queued_with_nonempty_draft(sequence: str) -> None:
    accepted: list[str] = []
    delivered = anyio.Event()

    def steer(text: str) -> bool:
        accepted.append(text)
        delivered.set()
        return True

    async with editor() as (live, pipe, _):
        live.steer = steer
        queue(live, 'first', 'second')
        live.buffer.replace('preserve this draft')
        pipe.send_text(sequence)
        await delivered.wait()
        assert accepted == ['first']
        assert live.buffer.text == 'preserve this draft'
        assert live.queued_messages == ('second',)


@pytest.mark.parametrize('head', ['/help', '!git status', KeyboardInterrupt(), EOFError(), 'follow up'])
@pytest.mark.parametrize('available', [False, True])
async def test_ctrl_n_respects_steering_eligibility_rules(
    head: str | KeyboardInterrupt | EOFError, available: bool
) -> None:
    attempted: list[str] = []

    def steer(text: str) -> bool:
        attempted.append(text)
        return True

    async with editor() as (live, _, _):
        live.steer = steer if available else None
        live.submit(head)
        live.submit('second')
        live.feed('ctrl-n')
        assert attempted == (['follow up'] if available and head == 'follow up' else [])
        if isinstance(head, str):
            expected = 'second' if available and head == 'follow up' else head
            assert await live.read() == expected
        else:
            with pytest.raises(type(head)):
                await live.read()


async def test_steering_an_edited_queued_prompt_takes_it_out_of_the_queue() -> None:
    accepted: list[str] = []

    def steer(text: str) -> bool:
        accepted.append(text)
        return True

    async with editor() as (live, _, _):
        live.steer = steer
        queue(live, 'first', 'second')
        live.feed('up')
        live.buffer.insert(' now')
        live.feed('alt-enter')
        assert accepted == ['second now']
        assert live.queued_messages == ('first',)
        live.feed('up')
        live.buffer.insert(' again')
        live.feed('alt-enter')
        assert accepted == ['second now', 'first again']
        assert live.queued_messages == ()
        live.submit('later')
        assert await live.read() == 'later'


@pytest.mark.parametrize('draft', ['/help', '!git status', 'clear', 'idle prompt'])
async def test_alt_enter_on_a_draft_that_cannot_steer_acts_as_enter(draft: str) -> None:
    attempted: list[str] = []

    def idle(text: str) -> bool:
        attempted.append(text)
        return False

    async with editor() as (live, _, _):
        live.steer = idle
        live.buffer.replace(draft)
        live.feed('alt-enter')
        assert live.buffer.text == ''
        assert await live.read() == ('/clear' if draft == 'clear' else draft)
        live.steer = None
        live.buffer.replace('no run')
        live.feed('alt-enter')
        assert await live.read() == 'no run'
    # Only plain prompts reach the run; commands and shell lines take their turn like Enter.
    assert attempted == (['idle prompt'] if draft == 'idle prompt' else [])


async def test_bare_clear_queues_as_a_command_that_steering_skips() -> None:
    attempted: list[str] = []

    def steer(text: str) -> bool:
        attempted.append(text)  # pragma: no cover
        return True  # pragma: no cover

    async with editor() as (live, _, _):
        live.steer = steer
        live.buffer.replace(' Clear ')
        live.feed('enter')
        assert live.queued_messages == ('/clear',)
        live.feed('alt-enter')
        assert attempted == []
        assert await live.read() == '/clear'


@pytest.mark.parametrize('head', ['/help', '!git status', KeyboardInterrupt(), EOFError(), 'follow up'])
@pytest.mark.parametrize('available', [False, True])
async def test_unavailable_steering_preserves_queue(head: str | KeyboardInterrupt | EOFError, available: bool) -> None:
    attempted: list[str] = []

    def idle(text: str) -> bool:
        attempted.append(text)
        return False

    async with editor() as (live, _, _):
        live.steer = idle if available else None
        live.feed('alt-enter')
        live.submit(head)
        live.submit('second')
        live.feed('alt-enter')
        assert attempted == (['follow up'] if available and head == 'follow up' else [])
        if isinstance(head, str):
            assert await live.read() == head
        else:
            with pytest.raises(type(head)):
                await live.read()
        assert await live.read() == 'second'


async def test_steering_last_message_clears_queue_and_whitespace_draft() -> None:
    accepted: list[str] = []

    def steer(text: str) -> bool:
        accepted.append(text)
        return True

    async with editor() as (live, _, _):
        live.steer = steer
        live.buffer.replace('queued')
        live.feed('enter')
        # A blank draft has nothing of its own to send, so the queue is steered instead.
        live.buffer.replace('   ')
        live.feed('alt-enter')
        assert live.queued_messages == ()
        live.feed('alt-enter')
        assert accepted == ['queued']
        assert live.buffer.text == '   '


async def test_steering_reaches_running_agent_and_is_cleared() -> None:
    started = anyio.Event()
    release = anyio.Event()
    agent = Agent(TestModel())

    @agent.tool_plain
    async def wait_for_input() -> str:
        started.set()
        await release.wait()
        return 'done'

    session = Session(agent, deps=None)
    image = BinaryContent(data=b'alone', media_type='image/png')
    assert not session.steer('idle')
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(session.prompt, 'start')
        await started.wait()
        assert session.steer('change direction')
        assert session.typed_prompt == ['start', 'change direction'], 'the reviewer sees what the user steered with'
        assert session.steer('image direction', images=[BinaryContent(data=b'image', media_type='image/png')])
        assert session.steer('', images=[image])
        release.set()
    assert session.typed_prompt is None
    prompts = [
        part.content
        for message in session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]
    assert 'change direction' in prompts
    assert [image] in prompts, 'no empty text block beside an image alone'
    assert not session.steer('finished')


@pytest.mark.parametrize('cancel', [False, True])
async def test_steering_before_model_resolution_and_cancellation(cancel: bool) -> None:
    started = anyio.Event()
    release = anyio.Event()
    model = TestModel(custom_output_text='answer')
    session = Session(Agent(model), deps=None)
    session.model = 'test'

    async def resolve(name: str) -> Model:
        started.set()
        await release.wait()
        return model

    session.resolve_model = resolve
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(session.prompt, 'start')
        await started.wait()
        assert session.steer('early direction')
        assert session.steer('early image', images=[BinaryContent(data=b'image', media_type='image/png')])
        assert session.steering_status() == 'Steering at next checkpoint: 2'
        if cancel:
            tasks.cancel_scope.cancel()
        else:
            release.set()
    assert not session.steer('finished')
    if cancel:
        assert session.steering_status() == 'Steering held for your next prompt: 2'
    session.model = None
    await session.prompt('next turn')
    assert session.steering_status() == ''
    prompts = [
        part.content
        for message in session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]
    assert 'early direction' in prompts, 'a cancelled turn holds it for the next prompt'


async def test_shell_routes_steering_and_reports_expired_images(tmp_path: Path) -> None:
    agent = Agent(TestModel())
    started, release = anyio.Event(), anyio.Event()

    @agent.tool_plain
    async def wait_for_input() -> str:
        started.set()
        await release.wait()
        return 'done'

    transcript = StringIO()
    shell = _headless_shell(agent, tmp_path, transcript)
    async with editor() as (live, _, _):
        live.steer = shell.steer
        live.buffer.replace('idle')
        live.feed('enter')
        live.feed('alt-enter')
        assert live.queued_messages == ('idle',)
        assert await live.read() == 'idle'
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.session.prompt, 'start')
            await started.wait()
            live.buffer.replace('new direction')
            live.feed('enter')
            assert live.queued_messages == ('new direction',)
            live.feed('alt-enter')
            assert shell.images.notice == ''
            assert '> new direction' in transcript.getvalue()
            assert live.queued_messages == ()
            release.set()
        before_invalid = transcript.getvalue()
        live.buffer.replace('[image:12345678]')
        live.feed('enter')
        live.feed('alt-enter')
        assert 'expired' in shell.images.notice
        assert live.queued_messages == ()
        assert transcript.getvalue() == before_invalid


def queue(live: LivePrompt, *texts: str) -> None:
    for text in texts:
        live.buffer.replace(text)
        live.feed('enter')


def queue_rows(live: LivePrompt) -> list[str]:
    """The queue's rows, which lead the frame; an unexpected row among them ends the list, so assertions see it."""
    rows = [Text.from_ansi(row).plain for row in live.frame()]
    return list(takewhile(lambda row: row.startswith(('Follow-up', 'Command', 'Editing -')), rows))


async def test_up_walks_queue_newest_first_then_history() -> None:
    async with editor() as (live, _, _):
        live.buffer.history = ['old']
        queue(live, 'first', 'second')
        live.buffer.replace('draft')
        walk = [live.feed('up') or live.buffer.text for _ in range(4)]
        # History already holds the queued prompts; the walk skips those copies.
        assert walk == ['second', 'first', 'old', 'old']
        walk = [live.feed('down') or live.buffer.text for _ in range(4)]
        assert walk == ['first', 'second', 'draft', 'draft']
        assert live.queued_messages == ('first', 'second')


async def test_up_moves_within_a_multiline_draft_before_reaching_the_queue() -> None:
    async with editor() as (live, _, _):
        queue(live, 'queued')
        live.buffer.replace('one\ntwo')
        live.feed('up')
        assert (live.buffer.text, live.buffer.cursor, live.buffer.recall_offset) == ('one\ntwo', 3, None)
        live.feed('up')
        assert live.buffer.text == 'queued'
        live.feed('down')
        assert live.buffer.text == 'one\ntwo'


async def test_enter_rewrites_recalled_queued_prompt_in_place() -> None:
    async with editor() as (live, _, _):
        queue(live, 'a', 'b', 'c')
        live.feed('up')
        live.feed('up')
        assert queue_rows(live) == [
            "Editing - won't send while you edit it",
            'Follow-up: a',
            'Follow-up: c',
        ]
        # Plugins still list the prompt being edited at its place; the pending count leaves it out.
        assert live.queued_messages == ('a', 'b', 'c')
        assert Text.from_ansi(live.frame()[-1]).plain.endswith(' | queued: 2')
        live.feed('ctrl-u')
        live.buffer.insert('b2')
        live.feed('enter')
        assert live.queued_messages == ('a', 'b2', 'c')
        assert live.buffer.text == ''
        assert live.buffer.history[-1] == 'b2'
        assert queue_rows(live) == [
            'Follow-up: a',
            'Follow-up: b2',
            'Follow-up: c',
        ]
        live.feed('up')
        live.feed('enter')
        assert live.queued_messages == ('a', 'b2', 'c')
        assert live.buffer.history[-1] == 'b2'
        # The replaced draft stays in history; only the queued prompts' own copies are skipped.
        walk = [live.feed('up') or live.buffer.text for _ in range(5)]
        assert walk == ['c', 'b2', 'a', 'b', 'b']


async def test_walk_skips_only_the_history_copy_of_each_queued_prompt() -> None:
    async with editor() as (live, _, _):
        live.buffer.history = ['deploy']
        queue(live, 'deploy', 'clear')
        walk = [live.feed('up') or (live.buffer.text, live.buffer.recall_offset) for _ in range(4)]
        # The older `deploy` stays reachable, and raw `clear` is not shown beside its `/clear` expansion.
        assert walk == [('/clear', -1), ('deploy', -2), ('deploy', -3), ('deploy', -3)]


async def test_edited_queued_draft_survives_a_second_walk() -> None:
    async with editor() as (live, _, _):
        queue(live, 'a', 'b')
        live.feed('up')
        live.buffer.insert('x')
        live.feed('up')
        assert live.buffer.text == 'b'
        live.feed('down')
        assert live.buffer.text == 'bx'
        live.feed('enter')
        assert live.queued_messages == ('a', 'bx')


async def test_deleting_from_a_recalled_queued_prompt_survives_navigation() -> None:
    async with editor() as (live, _, _):
        queue(live, 'a', 'bc')
        live.feed('up')
        live.feed('backspace')
        live.feed('up')
        assert live.buffer.text == 'bc'
        live.feed('down')
        assert live.buffer.text == 'b'
        live.feed('enter')
        assert live.queued_messages == ('a', 'b')


@pytest.mark.parametrize('key', ['x', 'backspace', 'ctrl-w', 'ctrl-u'])
async def test_restored_nonempty_draft_does_not_rewrite_the_recalled_queue(key: str) -> None:
    async with editor() as (live, _, _):
        queue(live, 'queued word')
        live.buffer.insert('draft')
        live.feed('up')
        live.feed(key)
        edited = live.buffer.text
        live.feed('down')
        assert live.buffer.text == 'draft'
        assert queue_rows(live) == ['Follow-up: queued word']
        live.feed('ctrl-z')
        assert live.buffer.text == edited
        live.feed('ctrl-y')
        assert live.buffer.text == 'draft'
        live.feed('enter')
        assert live.queued_messages == ('queued word', 'draft')


async def test_restoring_a_queued_edit_draft_restores_its_own_target() -> None:
    async with editor() as (live, _, _):
        queue(live, 'first', 'second')
        for key in ('up', 'x', 'up', 'up', 'y', 'down', 'down'):
            live.feed(key)
        assert live.buffer.text == 'secondx'
        assert queue_rows(live) == ["Editing - won't send while you edit it", 'Follow-up: first']
        live.feed('enter')
        assert live.queued_messages == ('first', 'secondx')


@pytest.mark.parametrize(('key', 'expected'), [('x', 'queued wordx'), ('backspace', 'queued wor'), ('ctrl-u', '')])
async def test_enter_on_edited_queue_with_nonempty_original_draft(key: str, expected: str) -> None:
    async with editor() as (live, _, _):
        queue(live, 'queued word')
        live.buffer.insert('draft')
        live.feed('up')
        live.feed(key)
        live.feed('enter')
        assert live.queued_messages == ((expected,) if expected else ())
        assert live.buffer.text == 'draft'
        # Enter brings back the draft Up set aside; undo and redo step over that, never back to the saved edit.
        live.feed('ctrl-z')
        assert live.buffer.text == ''
        live.feed('ctrl-y')
        assert live.buffer.text == 'draft'


async def test_history_search_from_a_recalled_queued_prompt() -> None:
    async with editor() as (live, _, _):
        live.buffer.history = ['old']
        queue(live, 'b')
        live.feed('up')
        for key in ('ctrl-r', 'o', 'enter', 'enter'):
            live.feed(key)
        # A picked history match is a new follow-up; the recalled queued prompt stays as it was.
        assert live.queued_messages == ('b', 'old')
        live.feed('up')
        live.feed('up')
        live.buffer.insert('x')
        for key in ('ctrl-r', 'o', 'ctrl-g'):
            live.feed(key)
        assert live.buffer.text == 'bx'
        live.feed('enter')
        # Cancelling the search keeps editing the queued prompt it started from.
        assert live.queued_messages == ('bx', 'old')


async def test_clearing_a_recalled_queued_prompt_removes_it() -> None:
    async with editor() as (live, _, _):
        queue(live, 'only')
        live.feed('up')
        live.feed('ctrl-u')
        live.feed('enter')
        assert live.queued_messages == ()
        live.submit('later')
        assert await live.read() == 'later'


async def test_recalling_history_leaves_the_queued_prompt_alone() -> None:
    async with editor() as (live, _, _):
        live.buffer.history = ['old']
        queue(live, 'queued')
        live.feed('up')
        live.feed('up')
        assert live.buffer.text == 'old'
        assert queue_rows(live) == ['Follow-up: queued']
        live.feed('enter')
        assert live.queued_messages == ('queued', 'old')


async def test_a_queued_prompt_being_edited_waits_while_the_queue_runs() -> None:
    async with editor() as (live, _, _):
        queue(live, 'a', 'b', 'c')
        live.feed('up')
        live.feed('up')
        # `b` is out of the queue while it is edited, so the run takes the others around it.
        assert await live.read() == 'a'
        assert queue_rows(live) == ["Editing - won't send while you edit it", 'Follow-up: c']
        assert await live.read() == 'c'
        live.buffer.insert('2')
        live.feed('enter')
        assert await live.read() == 'b2'


async def test_walking_onto_a_prompt_the_run_took_edits_a_new_follow_up() -> None:
    async with editor() as (live, _, _):
        queue(live, 'a', 'b')
        live.feed('up')
        assert await live.read() == 'a'
        live.feed('up')
        # The walk still shows `a`, but the run took it: `b` is back in the queue and `a` is a new follow-up.
        assert live.buffer.text == 'a'
        assert queue_rows(live) == ['Follow-up: b']
        live.buffer.insert(' again')
        live.feed('enter')
        assert live.queued_messages == ('b', 'a again')


async def test_a_queued_prompt_being_edited_becomes_the_draft_once_idle() -> None:
    async with editor() as (live, _, _):
        queue(live, 'only')
        live.feed('up')
        live.wake()
        with pytest.raises(PromptWakeup):
            await live.read()
        # Nothing is queued any more: Esc leaves the draft alone and Enter sends it like any other.
        live.feed('escape')
        assert (live.buffer.text, live.queued_messages) == ('only', ())
        live.buffer.insert(' again')
        live.feed('enter')
        assert await live.read() == 'only again'


@pytest.mark.parametrize(
    ('edit', 'keys', 'expected'),
    [(' again', (), 'only again'), ('', (), 'only'), (' again', ('ctrl-z', 'ctrl-y'), 'only again\ndraft')],
)
async def test_an_edit_left_once_idle_keeps_the_draft_up_set_aside(
    edit: str, keys: tuple[str, ...], expected: str
) -> None:
    async with editor() as (live, _, _):
        queue(live, 'only')
        live.buffer.replace('draft')
        live.feed('up')
        live.buffer.insert(edit)
        # Undo and redo end the recall walk.
        for key in keys:
            live.feed(key)
        live.wake()
        with pytest.raises(PromptWakeup):
            await live.read()
        assert (live.buffer.text, live.queued_messages) == (expected, ())
        # Still walking, the draft is where Down finds it, not added to the input as well.
        if not keys:
            live.feed('down')
            assert live.buffer.text == 'draft'


@asynccontextmanager
async def running(live: LivePrompt) -> AsyncGenerator[list[bool]]:
    """Run an operation Esc and Ctrl+C can cancel, yielding whether it completed once it ends."""
    started = anyio.Event()
    completed: list[bool] = []

    async def operation() -> None:
        started.set()
        await anyio.sleep_forever()

    async def run_operation() -> None:
        completed.append(await live.interrupts.run(operation()))

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(run_operation)
        await started.wait()
        yield completed


async def test_esc_stops_editing_a_queued_prompt_before_it_interrupts() -> None:
    async with editor() as (live, _, _):
        async with running(live) as completed:
            queue(live, 'follow up')
            live.buffer.replace('draft')
            live.feed('up')
            live.buffer.insert(' changed')
            live.feed('escape')
            # The edit is dropped, the queued prompt and the draft are as they were, and the turn runs on.
            assert live.interrupts.active
            assert (live.buffer.text, live.queued_messages) == ('draft', ('follow up',))
            assert queue_rows(live) == ['Follow-up: follow up']
            live.feed('escape')
        assert completed == [False]
        # The interrupt leaves the queued prompt to run next, and the draft where it was.
        assert (live.buffer.text, live.queued_messages) == ('draft', ('follow up',))
        assert await live.read() == 'follow up'


async def test_esc_on_a_cleared_queued_prompt_removes_it() -> None:
    async with editor() as (live, _, _):
        async with running(live):
            queue(live, 'a', 'b')
            live.feed('up')
            live.feed('ctrl-u')
            live.feed('escape')
            assert live.interrupts.active
            assert live.queued_messages == ('a',)
            assert live.buffer.text == ''
            assert Text.from_ansi(live.frame()[-1]).plain == 'Removed the queued message. | queued: 1'
            live.feed('escape')
        assert (live.buffer.text, live.queued_messages) == ('', ('a',))


async def test_a_draft_set_aside_to_edit_a_queued_prompt_keeps_its_images() -> None:
    async with editor() as (live, _, _):
        queue(live, 'queued')
        marker = live.images.attach([BinaryContent(data=b'image', media_type='image/png')])
        live.buffer.replace(f'look {marker}')
        live.feed('up')
        # Pasting while the draft is set aside releases the images nothing holds any more.
        live.feed('paste', ' more')
        live.feed('escape')
        assert live.images.resolve(live.buffer.text) == ('look', [BinaryContent(data=b'image', media_type='image/png')])


async def test_a_draft_down_restores_after_the_queue_runs_keeps_its_images() -> None:
    image = BinaryContent(data=b'image', media_type='image/png')
    async with editor() as (live, _, _):
        queue(live, 'queued')
        marker = live.images.attach([image])
        live.buffer.replace(f'look {marker}')
        live.feed('up')
        live.wake()
        with pytest.raises(PromptWakeup):
            await live.read()
        # As the session's read loop does before each read.
        live.images.retain(live.drafts)
        # The walk still holds the draft from before Up, so Down brings it back with its image.
        live.feed('down')
        assert live.images.resolve(live.buffer.text) == ('look', [image])


@pytest.mark.parametrize('key', ['escape', 'ctrl-c'])
async def test_interrupt_leaves_the_queue_to_run_in_order(key: str) -> None:
    async with editor() as (live, _, _):
        async with running(live) as completed:
            queue(live, 'first', '!pwd', 'second')
            live.submit(EOFError())
            live.buffer.replace('draft')
            live.feed(key)
        assert completed == [False]
        # Nothing moves into the input: prompts, shell lines and exit signals run next, in the order queued.
        assert live.buffer.text == 'draft'
        assert [await live.read() for _ in range(3)] == ['first', '!pwd', 'second']
        with pytest.raises(EOFError):
            await live.read()


@pytest.mark.parametrize(('queued', 'ups'), [(('b',), 1), (('a', 'b'), 1), (('a', 'b', 'c'), 2)])
async def test_ctrl_c_while_editing_a_queued_prompt_runs_it_unchanged_and_keeps_the_draft(
    queued: tuple[str, ...], ups: int
) -> None:
    async with editor() as (live, _, _):
        async with running(live):
            queue(live, *queued)
            live.buffer.replace('draft')
            for _ in range(ups):
                live.feed('up')
            live.buffer.insert('2')
            live.feed('ctrl-c')
        # Only Enter saves the edit: the queue runs as it was, the draft from before Up comes back, and Up finds the edit.
        assert (live.buffer.text, live.queued_messages, live.buffer.history[-1]) == ('draft', queued, 'b2')
        assert [await live.read() for _ in queued] == list(queued)


async def test_ctrl_c_on_an_unchanged_edit_adds_nothing_to_history() -> None:
    async with editor() as (live, _, _):
        async with running(live):
            queue(live, '/help')
            live.feed('up')
            history = list(live.buffer.history)
            live.feed('ctrl-c')
        assert (live.buffer.history, live.queued_messages) == (history, ('/help',))


async def test_recalled_queued_prompt_edited_into_immediate_command_leaves_queue() -> None:
    ran: list[str] = []

    def run_now(text: str) -> bool:
        ran.append(text)
        return text == '/now'

    async with editor() as (live, _, _):
        queue(live, 'keep', 'swap')
        live.run_now = run_now
        live.feed('up')
        live.buffer.replace('/now')
        live.feed('enter')
        live.feed('up')
        live.buffer.replace('changed')
        live.feed('enter')
        assert ran == ['/now', 'changed']
        assert live.queued_messages == ('changed',)


@pytest.mark.parametrize('route', ['draft', 'queued'])
@pytest.mark.parametrize('attachments', [False, True])
@pytest.mark.parametrize('blocked', ['tool', 'model'])
@pytest.mark.parametrize('cancel', [False, True])
async def test_shell_echoes_steering_while_run_blocked(
    tmp_path: Path, route: str, attachments: bool, blocked: str, cancel: bool
) -> None:
    started, release, echoed = anyio.Event(), anyio.Event(), anyio.Event()
    agent = Agent(TestModel())

    @agent.tool_plain
    async def wait_for_input() -> str:
        started.set()
        await release.wait()
        return 'done'

    class Transcript(StringIO):
        def write(self, text: str) -> int:
            result = super().write(text)
            if '> change direction' in self.getvalue():
                echoed.set()
            return result

    transcript = Transcript()
    shell = _headless_shell(agent, tmp_path, transcript)
    if blocked == 'model':

        async def resolve(name: str) -> Model:
            started.set()
            await release.wait()
            return TestModel()

        shell.session.model = 'test'
        shell.session.resolve_model = resolve
    image = BinaryContent(data=b'image', media_type='image/png')
    marker = shell.images.attach([image]) if attachments else ''
    direction = f'change direction {marker}'.strip()
    with no_leaked_tasks():
        async with editor() as (live, _, _):
            live.steer = shell.steer
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(shell.run_turn, TurnStart(text='start'))
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await started.wait()
                live.buffer.replace(direction)
                if route == 'queued':
                    live.feed('enter')
                live.feed('alt-enter')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await echoed.wait()
                assert not release.is_set()
                assert transcript.getvalue().count(f'> {direction}') == 1
                assert shell.images.notice == ''
                assert live.buffer.text == ''
                assert live.queued_messages == ()
                if cancel:
                    tasks.cancel_scope.cancel()
                else:
                    release.set()
    assert not shell.steer('after turn')
    prompts = [
        part.content
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]
    expected = ['change direction', image] if attachments else 'change direction'
    assert (expected in prompts) is not cancel


@pytest.mark.parametrize('fail', [False, True])
async def test_turn_drains_accepted_steering_before_finishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    model_done, echo_started, release, completed = (anyio.Event() for _ in range(4))
    tool_started, model_release = anyio.Event(), anyio.Event()
    echo_prompt = StreamRenderer.echo_prompt

    async def paused_echo(renderer: StreamRenderer, text: str) -> None:
        echo_started.set()
        await release.wait()
        await echo_prompt(renderer, text)

    monkeypatch.setattr(StreamRenderer, 'echo_prompt', paused_echo)

    transcript = StringIO()
    shell = _headless_shell(Agent(TestModel(custom_output_text='answer')), tmp_path, transcript)

    async def prompt(
        text: str | None,
        *,
        images: Sequence[BinaryContent] = (),
        extra_prompts: Sequence[tuple[str, Sequence[BinaryContent]]] = (),
        model: str | None = None,
        model_settings: ModelSettings | None = None,
    ) -> AgentRunResult[str]:
        tool_started.set()
        await model_release.wait()
        model_done.set()
        if fail:
            raise ValueError('final hook failed')
        return await Agent(TestModel(custom_output_text='answer')).run('start')

    # Isolate turn-owned feedback draining from model event rendering's shared lock.
    monkeypatch.setattr(shell.session, 'prompt', prompt)

    def steer(text: str, *, images: Sequence[BinaryContent] = ()) -> bool:
        return True

    monkeypatch.setattr(shell.session, 'steer', steer)

    async def run() -> None:
        result = await shell.run_turn(TurnStart(text='start'))
        assert result.outcome == ('failed' if fail else 'completed'), transcript.getvalue()
        completed.set()

    with no_leaked_tasks():
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await tool_started.wait()
            assert shell.steer('first')
            assert shell.steer('second')
            model_release.set()
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await model_done.wait()
                await echo_started.wait()
            assert not completed.is_set()
            release.set()
        assert completed.is_set()
    output = transcript.getvalue()
    assert output.count('> first') == output.count('> second') == 1
    assert output.index('> first') < output.index('> second')
    if fail:
        assert output.index('> second') < output.index('ValueError: final hook failed')
    monkeypatch.undo()
    assert not shell.steer('after turn')


async def test_removing_the_prompt_before_the_one_being_edited_keeps_its_place() -> None:
    async with editor() as (live, _, _):
        async with running(live):
            queue(live, 'a', 'b', 'c')
            live.feed('up')
            # As the web UI removes a queued prompt while the terminal edits the one after it.
            b = live.queued_prompts()[1]
            live.discard(b)
            live.feed('escape')
            assert live.queued_messages == ('a', 'c')
            live.feed('ctrl-c')
        assert (live.buffer.text, live.queued_messages) == ('', ('a', 'c'))


@pytest.mark.parametrize('edit', ['!printf injected', '!'])
async def test_ctrl_c_never_queues_an_edit_that_was_not_sent(edit: str) -> None:
    async with editor() as (live, _, _):
        async with running(live):
            queue(live, 'follow up')
            live.feed('up')
            live.buffer.replace(edit)
            live.feed('ctrl-c')
        # Only Enter makes an edit runnable: the queued prompt returns unchanged, and Up finds the edit in history.
        assert (live.buffer.text, live.queued_messages) == ('', ('follow up',))
        assert live.buffer.history[-1] == edit


@pytest.mark.parametrize(('queued', 'expected'), [(('b',), ()), (('a', 'b'), ('a',))])
async def test_ctrl_c_removes_a_queued_prompt_whose_edit_was_cleared(
    queued: tuple[str, ...], expected: tuple[str, ...]
) -> None:
    async with editor() as (live, _, _):
        async with running(live):
            queue(live, *queued)
            live.buffer.replace('draft')
            live.feed('up')
            live.buffer.replace('')
            live.feed('ctrl-c')
        # As Esc on a cleared edit does, and the draft from before Up comes back.
        assert (live.buffer.text, live.queued_messages, live.notice) == (
            'draft',
            expected,
            'Removed the queued message.',
        )


async def test_removing_the_prompt_being_edited_keeps_the_edit_as_the_draft() -> None:
    async with editor() as (live, _, _):
        async with running(live):
            queue(live, 'a', 'b')
            live.buffer.replace('draft')
            live.feed('up')
            live.buffer.insert('2')
            # As the web UI removes the queued prompt the terminal is editing.
            live.discard(live.queued_prompts()[1])
            # The edit stays in the input, as when it becomes the draft once idle, and Down still finds the draft.
            assert (live.buffer.text, live.queued_messages) == ('b2', ('a',))
            live.feed('down')
            assert live.buffer.text == 'draft'
            # No edit remains, so Enter queues the draft as a new prompt.
            live.feed('enter')
            assert live.queued_messages == ('a', 'draft')
            live.feed('ctrl-c')


async def test_removing_the_front_prompt_returns_the_one_edited_after_it_to_the_front() -> None:
    async with editor() as (live, _, _):
        async with running(live):
            queue(live, 'a', 'b', 'c')
            live.feed('up')
            live.feed('up')
            # As the web UI removes the first queued prompt while the terminal edits the second.
            live.discard(live.queued_prompts()[0])
            live.feed('escape')
            assert live.queued_messages == ('b', 'c')
            live.feed('ctrl-c')


@pytest.mark.parametrize(('edit', 'queued'), [('a2', ('a2',)), ('a', ('a',)), ('', ())])
async def test_enter_on_an_edited_queued_prompt_brings_back_the_draft(edit: str, queued: tuple[str, ...]) -> None:
    async with editor() as (live, _, _):
        async with running(live):
            queue(live, 'a')
            live.buffer.replace('draft')
            live.feed('up')
            live.buffer.replace(edit)
            live.feed('enter')
            # Saved, unchanged, or removed: the draft set aside by Up comes back, as Esc brings it back.
            assert (live.buffer.text, live.queued_messages) == ('draft', queued)
            live.feed('ctrl-c')


async def test_steering_an_edited_queued_prompt_brings_back_the_draft() -> None:
    accepted: list[str] = []

    def steer(text: str) -> bool:
        accepted.append(text)
        return True

    async with editor() as (live, _, _):
        live.steer = steer
        queue(live, 'b')
        live.buffer.replace('x')
        live.feed('up')
        live.buffer.insert('2')
        live.feed('alt-enter')
        assert (accepted, live.buffer.text, live.queued_messages) == (['b2'], 'x', ())


async def test_a_draft_a_search_hides_keeps_its_images() -> None:
    image = BinaryContent(data=b'image', media_type='image/png')
    async with editor() as (live, _, _):
        live.buffer.history = ['old']
        marker = live.images.attach([image])
        live.buffer.replace(f'look {marker}')
        for key in ('ctrl-r', 'o', 'l'):
            live.feed(key)
        assert live.buffer.text == 'old'
        # As the session's read loop does before each read.
        live.images.retain(live.drafts)
        # Ctrl+G cancels the search, bringing back the draft it hid.
        live.feed('ctrl-g')
        assert live.images.resolve(live.buffer.text) == ('look', [image])


@pytest.mark.parametrize(
    ('draft', 'edit'),
    [
        ('printf injected', '!'),
        ('please explain', '!git status'),
        ('more', '/help'),
        ('!git status', 'only2'),
        ('/help', 'only2'),
        ('clear', 'only2'),
        ('more', 'clear'),
    ],
)
async def test_a_command_never_joins_the_edit_and_the_draft_up_set_aside(draft: str, edit: str) -> None:
    async with editor() as (live, _, _):
        queue(live, 'only')
        live.buffer.replace(draft)
        live.feed('up')
        live.feed('ctrl-u')
        live.buffer.insert(edit)
        # Undo and redo end the recall walk, which would otherwise keep the draft for Down.
        live.feed('ctrl-z')
        live.feed('ctrl-y')
        live.wake()
        with pytest.raises(PromptWakeup):
            await live.read()
        # Joined, one would turn the other into part of a command, or a command into prompt text: the edit stays
        # alone and Up finds the draft.
        assert (live.buffer.text, live.buffer.history[-1]) == (edit, draft)


async def test_a_cleared_edit_left_once_idle_brings_back_a_command_draft() -> None:
    async with editor() as (live, _, _):
        queue(live, 'only')
        live.buffer.replace('!ls')
        live.feed('up')
        live.feed('ctrl-u')
        # Undo and redo end the recall walk, which would otherwise keep the draft for Down.
        live.feed('ctrl-z')
        live.feed('ctrl-y')
        live.wake()
        with pytest.raises(PromptWakeup):
            await live.read()
        assert live.buffer.text == '!ls'


async def test_closing_names_the_held_steering_and_the_queued_input(tmp_path: Path) -> None:
    """Steering the model never read is held for the next prompt, not reported when its turn ends; closing first lists
    it once with the input still queued, so neither is lost silently."""
    agent = Agent(TestModel())
    started = anyio.Event()

    @agent.tool_plain
    async def wait_for_input() -> str:
        started.set()
        await anyio.sleep_forever()
        raise AssertionError('cancelled')  # pragma: no cover

    transcript = StringIO()
    shell = _headless_shell(agent, tmp_path, transcript, width=200)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(shell.session.prompt, 'start')
        await started.wait()
        assert shell.steer('also the parser')
        shell.send_input('then the\x1bc lexer\nand tests')
        tasks.cancel_scope.cancel()
    await shell.close('exit')
    dropped = transcript.getvalue().partition('Input that never ran is dropped:\n')[2]
    assert 'Steering not delivered' not in transcript.getvalue()
    assert dropped.count('also the parser (steering)') == 1 and 'then the\\x1bc lexer and tests' in dropped
    assert '\x1b' not in dropped, 'queued text is made inert'


async def test_failed_steering_echo_keeps_acceptance_and_close_warning(tmp_path: Path) -> None:
    class BrokenOutput(StringIO):
        broken = False

        def write(self, text: str, /) -> int:
            if self.broken:
                raise OSError('terminal unavailable')
            return super().write(text)

    reached = anyio.Event()

    async def hold(messages: list[ModelMessage]) -> list[ModelMessage]:
        reached.set()
        await anyio.sleep_forever()
        raise AssertionError('cancelled')  # pragma: no cover

    transcript = BrokenOutput()
    shell = _headless_shell(Agent(TestModel(), capabilities=[ProcessHistory(hold)]), tmp_path, transcript, width=200)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(shell.session.prompt, 'start')
        await reached.wait()
        transcript.broken = True
        assert shell.steer('early')
        tasks.cancel_scope.cancel()
    assert shell.session.unread_steering == ['early']
    transcript.broken = False
    await shell.close('exit')
    assert transcript.getvalue().count('early (steering)') == 1


async def test_steering_held_before_the_first_request_waits_for_the_next_prompt(tmp_path: Path) -> None:
    """Steering Pax holds until the turn's first request waits for the next prompt when the turn ends before it.

    Closing first lists it once, with `[image]` for each image.
    """
    reached = anyio.Event()

    async def hold(messages: list[ModelMessage]) -> list[ModelMessage]:
        reached.set()
        await anyio.sleep_forever()
        raise AssertionError('cancelled')  # pragma: no cover

    transcript = StringIO()
    shell = _headless_shell(Agent(TestModel(), capabilities=[ProcessHistory(hold)]), tmp_path, transcript, width=200)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(shell.session.prompt, 'start')
        await reached.wait()
        assert shell.steer('early')
        assert shell.session.steer('', images=[BinaryContent(b'png', media_type='image/png')])
        tasks.cancel_scope.cancel()
    assert 'Steering not delivered' not in transcript.getvalue()
    assert shell.session.steering_status() == 'Steering held for your next prompt: 2'
    await shell.close('exit')
    assert transcript.getvalue().count('early (steering)') == 1
    assert transcript.getvalue().count('[image] (steering)') == 1


async def test_the_next_prompt_sends_the_steering_an_interrupted_turn_never_read_first(tmp_path: Path) -> None:
    """Steering shown as sent is never dropped: the next prompt's request has it first, in order, with its image,
    as new input that leaves the saved history as it was, and nothing reports it as not delivered (#19673). The
    approval reviewer's `typed_prompt` holds it too."""
    reached = anyio.Event()
    requests: list[list[ModelMessage]] = []
    typed: list[object] = []

    async def hold_first(messages: list[ModelMessage]) -> list[ModelMessage]:
        if not reached.is_set():
            reached.set()
            await anyio.sleep_forever()
        requests.append(list(messages))
        typed.append(shell.session.typed_prompt)
        return messages

    image = BinaryContent(b'png', media_type='image/png')
    transcript = StringIO()
    shell = _headless_shell(
        Agent(TestModel(), capabilities=[ProcessHistory(hold_first)]), tmp_path, transcript, width=200
    )
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(shell.session.prompt, 'start')
        await reached.wait()
        assert shell.steer('unread')
        assert shell.session.steer('see this', images=[image])
        tasks.cancel_scope.cancel()
    assert shell.session.unread_steering == ['unread', 'see this [image]']
    assert shell.session.steering_status() == 'Steering held for your next prompt: 2'
    saved = list(shell.session.messages)
    await shell.session.prompt('next')
    # New input: the saved history is unchanged, and the next prompt's request holds the steering first.
    assert shell.session.messages[: len(saved)] == saved
    opening = shell.session.messages[len(saved)]
    assert isinstance(opening, ModelRequest)
    assert [part.content for part in opening.parts if isinstance(part, UserPromptPart)] == [
        'unread',
        ['see this', image],
        'next',
    ]
    prompts = [part.content for message in requests[-1] for part in message.parts if isinstance(part, UserPromptPart)]
    assert prompts[-3:] == ['unread', ['see this', image], 'next']
    assert typed == [['unread', 'see this', image, 'next']]
    assert shell.session.unread_steering == [] and shell.session.steering_status() == ''
    await shell.close('exit')
    assert 'Steering not delivered' not in transcript.getvalue()
    assert 'unread (steering)' not in transcript.getvalue()


@pytest.mark.parametrize('gate', ['before_node_run', 'history_processor'])
async def test_steering_a_cancelled_run_took_off_its_queue_reaches_the_next_prompt_once(gate: str) -> None:
    """Steering sent during the final response is taken off the queue as the run ends, for the request that answers
    it. A cancel before that request is saved holds it, whether or not its delivery was seen, so the next prompt
    sends it exactly once, before the prompt."""
    requests: list[list[ModelMessage]] = []
    gated = anyio.Event()
    model_requests = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        requests.append(list(messages))
        yield 'answer'

    async def block_second(messages: list[ModelMessage]) -> list[ModelMessage]:
        nonlocal model_requests
        model_requests += 1
        if model_requests == 2:
            gated.set()
            await anyio.sleep_forever()
        return messages

    class GateRedirect(AbstractCapability[None]):
        nodes = 0

        async def before_node_run(self, ctx: RunContext[None], *, node: 'AgentNode[None]') -> 'AgentNode[None]':
            if isinstance(node, ModelRequestNode):
                self.nodes += 1
                if self.nodes == 2:
                    gated.set()
                    await anyio.sleep_forever()
            return node

    capability: AbstractCapability[None] = GateRedirect() if gate == 'before_node_run' else ProcessHistory(block_second)
    agent = Agent(FunctionModel(stream_function=respond), deps_type=type(None), capabilities=[capability])
    steered: list[bool] = []

    async def observe(event: AgentStreamEvent) -> None:
        if not steered and isinstance(event, PartStartEvent):
            steered.append(session.steer('late'))

    session = Session(agent, deps=None, on_stream_event=observe)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(session.prompt, 'start')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await gated.wait()
        tasks.cancel_scope.cancel()
    assert steered == [True]
    await session.prompt('next')
    sent = [part.content for message in requests[-1] for part in message.parts if isinstance(part, UserPromptPart)]
    assert sent.count('late') == 1 and sent.index('late') < sent.index('next')
    assert session.unread_steering == []


async def test_a_completed_turn_never_sends_its_delivered_steering_again() -> None:
    """A completed turn saved everything its run delivered, even when a capability rebuilt the parts after delivery,
    as compaction does: its steering is not held, so the next prompt doesn't send it again."""
    started, release = anyio.Event(), anyio.Event()
    requests: list[list[ModelMessage]] = []

    class RecordingModel(TestModel):
        def _request(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            requests.append(list(messages))
            return super()._request(messages, model_settings, model_request_parameters)

    async def copy_prompts(messages: list[ModelMessage]) -> list[ModelMessage]:
        return [
            replace(message, parts=[replace(p) if isinstance(p, UserPromptPart) else p for p in message.parts])
            if isinstance(message, ModelRequest)
            else message
            for message in messages
        ]

    agent = Agent(RecordingModel(), capabilities=[ProcessHistory(copy_prompts)])

    @agent.tool_plain
    async def work() -> str:
        started.set()
        await release.wait()
        return 'done'

    session = Session(agent, deps=None)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(session.prompt, 'start')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await started.wait()
        assert session.steer('mid')
        release.set()
    assert session.unread_steering == [] and session.steering_status() == ''
    await session.prompt('next')
    sent = [part.content for message in requests[-1] for part in message.parts if isinstance(part, UserPromptPart)]
    assert sent.count('mid') == 1


async def test_a_prompt_that_fails_outright_keeps_the_steering_it_carried() -> None:
    """Without a conversation store a prompt that fails before any response keeps nothing of its turn, so the
    steering it carried stays held for the prompt after."""
    reached = anyio.Event()
    calls = 0
    requests: list[list[ModelMessage]] = []

    async def hold_then_fail(messages: list[ModelMessage]) -> list[ModelMessage]:
        nonlocal calls
        calls += 1
        if calls == 1:
            reached.set()
            await anyio.sleep_forever()
        if calls == 2:
            raise RuntimeError('provider down')
        requests.append(list(messages))
        return messages

    session = Session(Agent(TestModel(), capabilities=[ProcessHistory(hold_then_fail)]), deps=None)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(session.prompt, 'start')
        await reached.wait()
        assert session.steer('keep this')
        tasks.cancel_scope.cancel()
    with pytest.raises(RuntimeError, match='provider down'):
        await session.prompt('next')
    assert session.unread_steering == ['keep this']
    await session.prompt('again')
    sent = [part.content for message in requests[-1] for part in message.parts if isinstance(part, UserPromptPart)]
    assert sent[-2:] == ['keep this', 'again']
    assert session.unread_steering == []


async def test_a_long_unread_steering_report_names_the_first_ones_and_counts_the_rest(tmp_path: Path) -> None:
    """Dropping held steering names at most `_DROPPED_SHOWN` messages, so the report stays one readable line."""
    reached = anyio.Event()

    async def hold(messages: list[ModelMessage]) -> list[ModelMessage]:
        reached.set()
        await anyio.sleep_forever()
        return messages  # pragma: no cover

    transcript = StringIO()
    shell = _headless_shell(Agent(TestModel(), capabilities=[ProcessHistory(hold)]), tmp_path, transcript, width=2000)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(shell.session.prompt, 'start')
        await reached.wait()
        for number in range(22):
            assert shell.steer(f'note {number}')
        tasks.cancel_scope.cancel()
    await shell.session.clear()
    await shell.close('exit')
    assert 'note 19 (+2 more)' in transcript.getvalue()
    assert 'note 20,' not in transcript.getvalue()


@pytest.mark.parametrize('switch', ['clear', 'fork', 'resume', 'turn'])
async def test_a_new_conversation_drops_the_steering_held_for_the_last(tmp_path: Path, switch: str) -> None:
    """Clearing, forking or resuming drops the held steering with a notice, so it never reaches the model and nothing
    lists it again at close; the next turn in the same conversation sends it instead."""
    hold, reached = False, anyio.Event()
    requests: list[list[ModelMessage]] = []

    async def hold_once(messages: list[ModelMessage]) -> list[ModelMessage]:
        if hold and not reached.is_set():
            reached.set()
            await anyio.sleep_forever()
        requests.append(list(messages))
        return messages

    transcript = StringIO()
    shell = _headless_shell(Agent(TestModel(), capabilities=[ProcessHistory(hold_once)]), tmp_path, transcript)
    await shell.session.prompt('hi')
    saved = shell.session.conversation_id
    if switch == 'resume':
        await shell.session.clear()
    hold = True
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(shell.session.prompt, 'start')
        await reached.wait()
        assert shell.steer('stale')
        tasks.cancel_scope.cancel()
    assert shell.session.unread_steering == ['stale']
    shell.session.peer_input.put(peer_message('stale peer', sender='bob', recipient='x'), steer=False)
    if switch == 'clear':
        await shell.session.clear()
    elif switch == 'fork':
        await shell.session.fork()
    elif switch == 'turn':
        await shell.session.prompt('again')
    else:
        await shell.session.resume(saved)
    if switch != 'turn':
        await shell.session.prompt('again')
    assert shell.session.unread_steering == [] and shell.session.steering_status() == ''
    assert not shell.session.peer_input.pending
    sent = [part.content for message in requests[-1] for part in message.parts if isinstance(part, UserPromptPart)]
    assert ('stale' in sent) is (switch == 'turn')
    if switch == 'turn':
        assert any(isinstance(part, PeerMessagePart) for message in shell.session.messages for part in message.parts)
    await shell.close('exit')
    if switch == 'turn':
        assert 'Steering not delivered' not in transcript.getvalue()
    else:
        assert transcript.getvalue().count('Steering not delivered: stale') == 1
        assert 'stale (steering)' not in transcript.getvalue() and 'stale peer' not in transcript.getvalue()


async def test_closing_names_unread_peer_messages(tmp_path: Path) -> None:
    """A peer message no run read is listed with its sender, its terminal controls inert, when the session closes.

    Not a VCR test: it asserts local console output when a session closes and makes no model request.
    """
    transcript = StringIO()
    shell = _headless_shell(Agent(TestModel()), tmp_path, transcript, width=200)
    shell.session.peer_input.put(peer_message('please look', sender='bob', recipient='x'), steer=False)
    shell.session.peer_input.put(peer_message('copy', sender='eve\x1b]52;c;aGk=\x07', recipient='x'), steer=False)
    await shell.close('exit')
    dropped = transcript.getvalue().partition('Input that never ran is dropped:\n')[2]
    assert 'please look (from bob)' in dropped
    assert 'copy (from eve\\x1b]52;c;aGk=\\x07)' in dropped
    assert '\x1b' not in dropped


async def test_closing_with_nothing_queued_says_nothing(tmp_path: Path) -> None:
    transcript = StringIO()
    shell = _headless_shell(Agent(TestModel()), tmp_path, transcript)
    await shell.session.prompt('start')
    await shell.close('exit')
    assert 'dropped' not in transcript.getvalue()


@pytest.mark.parametrize(
    ('window', 'key', 'older'),
    [
        ('finishing', 'enter', False),
        ('finishing', 'enter', True),
        ('finishing', 'alt-enter', True),
        ('after_run', 'enter', False),
        ('after_run', 'alt-enter', True),
    ],
)
async def test_a_checkpoint_draft_after_the_run_ended_runs_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, window: str, key: str, older: bool
) -> None:
    """The run-ending race (#18334): a run past its last checkpoint has none left, so the next prompt is the earliest.

    The draft runs once, as the next prompt, after older queued entries, with no delivery choice a sender that only
    types could not answer, and the footer shows status again once the turn is over.
    """
    finishing, release = anyio.Event(), anyio.Event()

    class PauseAfterRun(AbstractCapability[None]):
        async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
            if window == 'after_run' and not release.is_set():
                finishing.set()
                await release.wait()
            return result

    finish = StreamRenderer.finish

    async def paused_finish(renderer: StreamRenderer) -> None:
        if window == 'finishing' and not release.is_set():
            finishing.set()
            await release.wait()
        await finish(renderer)

    monkeypatch.setattr(StreamRenderer, 'finish', paused_finish)
    agent = Agent(TestModel(custom_output_text='answer'), deps_type=type(None), capabilities=[PauseAfterRun()])
    shell = _headless_shell(agent, tmp_path, StringIO())

    async def turn(text: str) -> None:
        await shell.run_turn(TurnStart(text=text))

    with no_leaked_tasks():
        async with editor() as (live, _, _):
            live.steer = shell.steer
            live.busy_delivery = lambda: 'next-checkpoint'
            live.run_ending = lambda: shell.run_ending
            live.steering_status = shell.session.steering_status
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(live.interrupts.run, turn('start'))
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await finishing.wait()
                try:
                    if older:
                        live.submit('older')
                    live.buffer.replace('late correction')
                    live.feed(key)
                    # The steer key is the explicit follow-up after the turn, so it has nothing to explain.
                    assert live.notice == ('Run was ending; queued to run after it.' if key == 'enter' else '')
                    assert live.buffer.text == ''
                    assert live.queued_messages == (*(['older'] if older else []), 'late correction')
                finally:
                    release.set()
            assert not live.interrupts.active
            follow_ups = [await live.read() for _ in live.queued_messages]
            assert follow_ups == [*(['older'] if older else []), 'late correction']
            # Idle again: the model/status footer is back, with no stale checkpoint notice above it.
            rows = [Text.from_ansi(row).plain for row in live.frame()]
            assert rows[-1].startswith('ready') and rows[-2].strip('─') == ''
            for text in follow_ups:
                await turn(text)
    prompts = [
        part.content
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]
    assert prompts == ['start', *follow_ups]


@pytest.mark.parametrize('where', ['final_result_event', 'after_model_request', 'output_validator'])
async def test_steering_accepted_at_the_end_of_a_run_is_delivered_in_that_run(where: str) -> None:
    """Steering the run accepted after its last model request gets one more request, rather than waiting for a prompt."""
    accepted: list[bool] = []
    requests: list[list[ModelMessage]] = []

    class RecordingModel(TestModel):
        def _request(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            requests.append(list(messages))
            return super()._request(messages, model_settings, model_request_parameters)

    def steer_once(at: str) -> None:
        if where == at and not accepted:
            accepted.append(session.steer('late'))

    class SteerAfterResponse(AbstractCapability[None]):
        async def after_model_request(
            self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
        ) -> ModelResponse:
            steer_once('after_model_request')
            return response

    agent = Agent(RecordingModel(call_tools=[]), deps_type=type(None), capabilities=[SteerAfterResponse()])

    @agent.output_validator
    def validate(output: str) -> str:
        steer_once('output_validator')
        return output

    async def observe(event: AgentStreamEvent) -> None:
        if isinstance(event, FinalResultEvent):
            steer_once('final_result_event')

    session = Session(agent, deps=None, on_stream_event=observe)
    await session.prompt('start')
    assert accepted == [True]
    assert len(requests) == 2
    assert [
        part.content for message in session.messages for part in message.parts if isinstance(part, UserPromptPart)
    ] == ['start', 'late']
    assert session.unread_steering == [] and not session.steering_closed
    assert session.steering_status() == ''


async def test_steering_at_a_deferred_tool_pause_is_recorded_and_counted_delivered() -> None:
    """Steering a run takes as it pauses for deferred tools is recorded at the pause and counted delivered (#19144).

    `drain_pending_messages_at_end` drains the accepted steering into history marked as part of the pause, emitting the
    `EnqueuedMessagesEvent` that makes the footer read 'Steering delivered' even though the paused run never sends the
    steering to the model. So the steering lands once in the turn's history, after the paused response, and is not held
    for the next prompt; the delivered count clears when the turn ends. Whether a resume from the saved pause then sends
    that steering to the model is tracked in #19972: the `pending_deferred` row is written before the pause drain, so
    it does not carry the recorded steering.
    """
    seen_typed: list[list[object]] = []
    started, release = anyio.Event(), anyio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        seen_typed.append(
            [
                part.content
                for m in messages
                if isinstance(m, ModelRequest)
                for part in m.parts
                if isinstance(part, UserPromptPart)
            ]
        )
        started.set()
        await release.wait()
        yield {0: DeltaToolCall(name='need_approval', json_args='{}', tool_call_id='a1')}

    agent = Agent(FunctionModel(stream_function=stream), output_type=[str, DeferredToolRequests], deps_type=type(None))

    @agent.tool_plain(requires_approval=True)
    def need_approval() -> str:
        return 'approved'  # pragma: no cover

    session = Session(agent, deps=None)
    delivered_status: list[str] = []

    async def capture(event: AgentStreamEvent) -> None:
        if isinstance(event, EnqueuedMessagesEvent):
            delivered_status.append(session.steering_status())

    session.on_stream_event = capture

    result: AgentRunResult[str | DeferredToolRequests] | None = None

    async def run_until_pause() -> None:
        nonlocal result
        result = await session.prompt('go')

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(run_until_pause)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await started.wait()
        # The run takes the steering while it is streaming the response that pauses it.
        assert session.steer('mid')
        release.set()

    assert result is not None
    assert isinstance(result.output, DeferredToolRequests)
    # The pause drained the steering into history and counted it delivered, though the model never read it: the one
    # model request the paused run made carried only the prompt.
    assert delivered_status == ['Steering delivered: 1']
    assert seen_typed == [['go']]
    # The steering is recorded after the paused response, not held for the next prompt; the count clears at turn end.
    assert session.unread_steering == []
    assert session.steering_status() == ''
    response_index = next(i for i, m in enumerate(session.messages) if isinstance(m, ModelResponse))
    steering = [
        i
        for i, m in enumerate(session.messages)
        if isinstance(m, ModelRequest) and any(isinstance(p, UserPromptPart) and p.content == 'mid' for p in m.parts)
    ]
    assert len(steering) == 1 and steering[0] > response_index


@pytest.mark.parametrize('parallel', [False, True])


async def test_interrupting_a_run_keeps_the_steering_it_never_read(tmp_path: Path) -> None:
    """An interrupt holds accepted steering the model never read for the next prompt; it never runs on its own."""
    started = anyio.Event()
    agent = Agent(TestModel())

    @agent.tool_plain
    async def wait_for_input() -> str:
        started.set()
        await anyio.sleep_forever()
        raise AssertionError('cancelled')  # pragma: no cover

    transcript = StringIO()
    shell = _headless_shell(agent, tmp_path, transcript, width=200)

    async def turn() -> None:
        await shell.run_turn(TurnStart(text='start'))

    with no_leaked_tasks():
        async with editor() as (live, _, _):
            live.steer = shell.steer
            live.busy_delivery = lambda: 'next-checkpoint'
            live.run_ending = lambda: shell.run_ending
            live.steering_status = shell.session.steering_status
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(live.interrupts.run, turn())
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await started.wait()
                live.buffer.replace('change direction')
                live.feed('enter')
                assert shell.session.steering_status() == 'Steering at next checkpoint: 1'
                assert live.interrupts.cancel(exit_on_repeat=False)
            assert live.queued_messages == ()
            assert 'Steering not delivered' not in transcript.getvalue()
            assert shell.session.steering_status() == 'Steering held for your next prompt: 1'
            rows = [Text.from_ansi(row).plain for row in live.frame()]
            assert rows[-1].startswith('ready')


async def test_steering_delivered_clears_after_a_few_seconds_and_when_the_turn_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 0.0
    monkeypatch.setattr(session_module, 'monotonic', lambda: now)
    started = [anyio.Event() for _ in range(3)]
    release = [anyio.Event() for _ in range(3)]

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        step = sum(isinstance(m, ModelResponse) for m in messages)
        yield {0: DeltaToolCall(name='work', json_args=f'{{"step": {step}}}')} if step < 3 else 'done'

    agent = Agent(FunctionModel(stream_function=respond))

    @agent.tool_plain
    async def work(step: int) -> str:
        started[step].set()
        await release[step].wait()
        return 'done'

    session = Session(agent, deps=None)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(session.prompt, 'start')
            for step, now in enumerate((0.0, 4.0)):
                await started[step].wait()
                assert session.steer('correction')
                release[step].set()
                await started[step + 1].wait()
                assert session.steering_status() == f'Steering delivered: {step + 1}'
            now = 8.9
            assert session.steering_status() == 'Steering delivered: 2'
            now = 9.0
            assert session.steering_status() == ''
            now = 4.0
            assert session.steering_status() == 'Steering delivered: 2'
            release[2].set()
    assert session.steering_status() == ''
