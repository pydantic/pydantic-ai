"""`pax sessions send` and the `send` frame: another process's message reaches a live session as peer data."""

import io
import sys
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import anyio
import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.peers import MAX_MESSAGE_BYTES, MAX_PENDING, PeerMessagePart
from pydantic_ai_pax.builtin_plugins.web.host_session import HostSession
from pydantic_ai_pax.cli import cli
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.plugins import PluginHost
from pydantic_ai_pax.plugins.process_plugins import LiveRuntime
from pydantic_ai_pax.runtime.live_registry import (
    ControlProtocolError,
    LiveEntry,
    LiveProcess,
    SendRequest,
    listing,
    request,
)
from pydantic_ai_pax.runtime.peer_input import NO_MESSAGES, PeerInput, peer_message
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.test_live_runtimes import Fleet, until


def peer_parts(messages: Sequence[ModelMessage]) -> list[tuple[str, object]]:
    return [
        (part.sender, part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, PeerMessagePart)
    ]


def prompts(messages: Sequence[ModelMessage]) -> list[object]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if type(part) is UserPromptPart
    ]


async def socket() -> Path:
    (record,) = await listing()
    return Path(record.socket)


async def test_cli_send_starts_an_idle_session_on_peer_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `/command` sent from another process is the peer's words for the model, never a command or your prompt."""
    seen: list[list[ModelMessage]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(messages)
        yield 'ok'

    fleet = Fleet(tmp_path)
    fleet.agents['home'] = Agent(FunctionModel(stream_function=stream), instructions='Be brief.')
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with fleet.live.serving():
            home = await fleet.live.new(workspace=fleet.folder('home'))
            monkeypatch.setattr(sys, 'argv', ['pax', 'sessions', 'send', home.id[:8], '--as', 'bob', '/clear'])
            await anyio.to_thread.run_sync(cli.run)
            assert capsys.readouterr().out == 'started\n'
            await until(fleet.live, lambda: bool(seen) and fleet.runtimes[home.id].idle)
            monkeypatch.setattr(sys, 'argv', ['pax', 'sessions', 'send', home.session_id or '', '-'])
            monkeypatch.setattr(sys, 'stdin', io.StringIO('from stdin\n'))
            await anyio.to_thread.run_sync(cli.run)
            assert capsys.readouterr().out == 'started\n'
            await until(fleet.live, lambda: len(seen) == 2 and fleet.runtimes[home.id].idle)
            history = fleet.runtimes[home.id].session.messages
    assert peer_parts(history) == [('bob', '/clear'), ('cli', 'from stdin')]
    assert prompts(history) == []


async def test_a_running_session_queues_or_steers_without_touching_its_prompt(tmp_path: Path) -> None:
    """Messages to a running or waiting session wait for its run, never for its typed queue or the open question."""
    started, release = anyio.Event(), anyio.Event()
    seen: list[list[ModelMessage]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(messages)
        started.set()
        await release.wait()
        yield 'ok'

    fleet = Fleet(tmp_path)
    fleet.agents['home'] = Agent(FunctionModel(stream_function=stream), instructions='Be brief.')
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with fleet.live.serving():
            home = await fleet.live.new(workspace=fleet.folder('home'))
            home.send_input('go')
            await started.wait()
            path = await socket()
            queued = await request(path, SendRequest(session=home.id, text='later', sender='bob'))
            steered = await request(path, SendRequest(session=home.id, text='now', sender='bob', steer=True))
            assert (queued.delivered, queued.status, steered.delivered) == ('queued', 'running', 'steered')
            finished = home.wait_for_user('a question')
            waiting = await request(path, SendRequest(session=home.id, text='also', sender='bob'))
            assert (waiting.delivered, waiting.status, waiting.waiting_for) == ('queued', 'waiting', 'a question')
            assert home.waiting_for == 'a question' and home.queued == 0
            finished()
            release.set()
            await until(fleet.live, lambda: len(seen) == 2 and fleet.runtimes[home.id].idle)
            history = fleet.runtimes[home.id].session.messages
    assert prompts(history) == ['go']
    assert peer_parts(history) == [('bob', 'now'), ('bob', 'later'), ('bob', 'also')], 'steering goes first'


@pytest.mark.parametrize(
    ('session', 'text', 'match'),
    [
        ('nobody', 'hi', 'No live session nobody'),
        (None, ' ', 'A message needs text'),
        (None, 'x' * (MAX_MESSAGE_BYTES + 1), f'at most {MAX_MESSAGE_BYTES}'),
    ],
)
async def test_unknown_sessions_and_bad_messages_are_refused(
    tmp_path: Path, session: str | None, text: str, match: str
) -> None:
    fleet = Fleet(tmp_path)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with fleet.live.serving():
            home = await fleet.live.new(workspace=fleet.folder('home'))
            with pytest.raises(ControlProtocolError, match=match):
                await request(await socket(), SendRequest(session=session or home.id, text=text, sender='bob'))
            assert fleet.runtimes[home.id].idle


@pytest.mark.parametrize('cause', ['setting', 'sole group'])
async def test_a_session_that_takes_no_messages_refuses_them(tmp_path: Path, cause: str) -> None:
    """With `sessions.accept_messages` off, or runs whose sole group core would flatten (#16708), messages are refused."""
    fleet = Fleet(tmp_path)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with fleet.live.serving():
            home = await fleet.live.new(workspace=fleet.folder('home'))
            runtime = fleet.runtimes[home.id]
            if cause == 'setting':
                runtime.context.settings = Settings(model=None, session_accept_messages=False)
            else:
                runtime.session.reads_peer_input = False
            with pytest.raises(ControlProtocolError, match=NO_MESSAGES):
                await request(await socket(), SendRequest(session=home.id, text='hi', sender='bob'))


@pytest.mark.parametrize(
    ('target', 'match'), [('', 'No live session matches'), ('zz', 'No live session matches'), ('0', 'Several')]
)
def test_cli_needs_one_matching_session(monkeypatch: pytest.MonkeyPatch, target: str, match: str) -> None:
    def entry(identifier: str) -> LiveEntry:
        return LiveEntry(
            id=identifier, name='a', conversation_id='c', title='', workspace='/a', model='test', status='idle'
        )

    async def two() -> list[LiveProcess]:
        return [LiveProcess(pid=1, instance='i', socket='/none', sessions=[entry('0a'), entry('0b')])]

    monkeypatch.setattr('pydantic_ai_pax.runtime.live_registry.listing', two)
    monkeypatch.setattr(sys, 'argv', ['pax', 'sessions', 'send', target, 'hi'])
    with pytest.raises(SystemExit, match=match):
        cli.run()


def test_cli_send_requires_unix_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'platform', 'win32')
    monkeypatch.setattr(sys, 'argv', ['pax', 'sessions', 'send', 'abc', 'hi'])
    with pytest.raises(SystemExit, match='requires Unix sockets'):
        cli.run()


def test_sessions_without_a_prompt_take_no_messages() -> None:
    host = PluginHost[None](name='peer', console=Console(file=io.StringIO()), settings={})
    for session in (LiveRuntime(live_id='x', host=host, running=lambda: False), HostSession(host)):
        with pytest.raises(RuntimeError, match=NO_MESSAGES):
            session.send_message('hi', sender='bob')


def test_a_full_queue_refuses_more() -> None:
    assert PeerInput.get_serialization_name() is None, 'it holds a live queue'
    peers = PeerInput[None]()
    for _ in range(MAX_PENDING):
        peers.put(peer_message('hi', sender='bob', recipient='x'), steer=False)
    with pytest.raises(ValueError, match='unread messages'):
        peers.put(peer_message('hi', sender='bob', recipient='x'), steer=False)


async def test_a_failed_run_keeps_undelivered_messages() -> None:
    """A message taken after a request but never delivered waits for the next run, which delivers it first."""
    peers = PeerInput[None]()
    seen: list[list[ModelMessage]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        seen.append(messages)
        if len(seen) == 1:
            peers.put(peer_message('late', sender='bob', recipient='x'), steer=False)
            yield {0: DeltaToolCall(name='fail', json_args='{}')}
        else:
            yield 'ok'

    agent = Agent(FunctionModel(stream_function=stream), deps_type=type(None), capabilities=[peers])

    @agent.tool_plain
    def fail() -> str:
        raise RuntimeError('boom')

    with pytest.raises(RuntimeError, match='boom'):
        await agent.run('go')
    assert len(peers.pending) == 1
    result = await agent.run('again')
    assert peer_parts(result.all_messages()) == [('bob', 'late')]
    assert not peers.pending


async def test_a_message_too_late_for_a_completed_run_starts_the_next(tmp_path: Path) -> None:
    """One sent after the run's last request, before its turn ends, reports `queued` and runs a turn of its own."""
    fleet = Fleet(tmp_path)
    replies: list[str] = []
    agent = Agent(TestModel(custom_output_text='ok'), instructions='Be brief.')

    @agent.output_validator
    def too_late(output: str) -> str:
        if not replies:
            live = next(iter(fleet.runtimes.values()))
            replies.append(live.send_message('after', sender='bob'))
        return output

    fleet.agents['home'] = agent
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with fleet.live.serving():
            home = await fleet.live.new(workspace=fleet.folder('home'))
            runtime = fleet.runtimes[home.id]
            home.send_input('go')
            await until(fleet.live, lambda: peer_parts(runtime.session.messages) != [] and runtime.idle)
    assert replies == ['queued']
    assert peer_parts(runtime.session.messages) == [('bob', 'after')]
