"""`pax sessions send` and the `send` frame: another process's message reaches a live session as peer data.

Not VCR tests: `FunctionModel` and `TestModel` drive the runs, and what is pinned is local socket and queue behavior.
"""

import io
import logging
import sys
from collections.abc import AsyncIterable, AsyncIterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import anyio
import pytest
from rich.console import Console
from rich.text import Text

from pydantic_ai import Agent, AgentRunResult, AgentStreamEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability, CombinedCapability, Hooks
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelSource,
    TextContent,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel, StreamFunctionDef
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import LocalWorkspaceBackend, WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness.peers import (
    MAX_MESSAGE_BYTES,
    MAX_PENDING,
    PeerMessage,
    PeerMessagePart,
    Peers,
    PeerSender,
)
from pydantic_ai_pax.cli import cli
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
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
from pydantic_ai_pax.runtime.peer_input import NO_MESSAGES, PeerInbox
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.rendering import StreamRenderer, peer_message_row
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.test_host_input import remote_shell
from tests.pax.test_live_runtimes import RECORDER, Fleet, Gate, until


def peer_part(text: str, *, sender: str) -> PeerMessagePart:
    message = PeerMessage(
        id='m', sender=PeerSender(id=sender, handle=sender), recipient='x', text=text, sent_at=datetime.now(UTC)
    )
    return PeerMessagePart(content=text, source=ModelSource(sender), sender=sender, id='m', message=message)


def peer_agent(peers: PeerInbox, stream: StreamFunctionDef) -> Agent[None, str]:
    return Agent(
        FunctionModel(stream_function=stream),
        deps_type=type(None),
        instructions='Be brief.',
        capabilities=[Peers(peers, address='session', tools=())],
    )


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
            home = await fleet.live.new(directory=fleet.folder('home'))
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


async def test_a_running_session_queues_or_steers_without_touching_its_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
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
            home = await fleet.live.new(directory=fleet.folder('home'))
            home.send_input('go')
            await started.wait()
            path = await socket()
            queued = await request(path, SendRequest(session=home.id, text='later', sender='bob'))
            assert (queued.delivered, queued.status) == ('queued', 'running')
            monkeypatch.setattr(sys, 'argv', ['pax', 'sessions', 'send', '--steer', '--as', 'bob', home.id, 'now'])
            await anyio.to_thread.run_sync(cli.run)
            assert capsys.readouterr().out == 'steered\n'
            # Steering is the default for a busy target; `--steer` only says so explicitly.
            monkeypatch.setattr(sys, 'argv', ['pax', 'sessions', 'send', '--as', 'bob', home.id, 'by default'])
            await anyio.to_thread.run_sync(cli.run)
            assert capsys.readouterr().out == 'steered\n'
            finished = home.wait_for_user('a question')
            monkeypatch.setattr(sys, 'argv', ['pax', 'sessions', 'send', '--when-idle', '--as', 'bob', home.id, 'also'])
            await anyio.to_thread.run_sync(cli.run)
            assert capsys.readouterr().out == 'queued, waiting for a question\n'
            waiting = await request(path, SendRequest(session=home.id, text='more', sender='bob'))
            assert (waiting.delivered, waiting.status, waiting.waiting_for) == ('queued', 'waiting', 'a question')
            assert home.waiting_for == 'a question' and home.queued == 0
            finished()
            release.set()
            await until(fleet.live, lambda: len(seen) == 2 and fleet.runtimes[home.id].idle)
            history = fleet.runtimes[home.id].session.messages
    assert prompts(history) == ['go']
    assert peer_parts(history) == [
        ('bob', 'now'),
        ('bob', 'by default'),
        ('bob', 'later'),
        ('bob', 'also'),
        ('bob', 'more'),
    ], 'steering first'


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
    """Not a VCR test: each refusal comes before any model request."""
    fleet = Fleet(tmp_path)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with fleet.live.serving():
            home = await fleet.live.new(directory=fleet.folder('home'))
            with pytest.raises(ControlProtocolError, match=match):
                await request(await socket(), SendRequest(session=session or home.id, text=text, sender='bob'))
            assert fleet.runtimes[home.id].idle


async def test_sessions_accept_messages_off_refuses_them(tmp_path: Path) -> None:
    """Not a VCR test: the refusal comes before any model request."""
    fleet = Fleet(tmp_path)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with fleet.live.serving():
            home = await fleet.live.new(directory=fleet.folder('home'))
            fleet.runtimes[home.id].context.settings = Settings(model=None, session_accept_messages=False)
            with pytest.raises(ControlProtocolError, match=NO_MESSAGES):
                await request(await socket(), SendRequest(session=home.id, text='hi', sender='bob'))


@pytest.mark.parametrize(
    ('target', 'match'), [('', 'No live session matches'), ('zz', 'No live session matches'), ('0', 'Several')]
)
def test_cli_needs_one_matching_session(monkeypatch: pytest.MonkeyPatch, target: str, match: str) -> None:
    """Not a VCR test: the listing is faked and no session is reached."""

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


async def test_a_closing_session_refuses_messages(tmp_path: Path) -> None:
    """Once a session starts closing, its run will never read a message, so it takes none.

    Not a VCR test: the refusal comes before any model request.
    """
    Gate.ending, Gate.release = anyio.Event(), anyio.Event()
    fleet = Fleet(tmp_path, builtin=(RECORDER, PluginSettings(id='gate', factory='tests.pax.test_live_runtimes:Gate')))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with fleet.live.serving():
            held = await fleet.live.new(directory=fleet.folder('held'))
            runtime = fleet.runtimes[held.id]
            async with anyio.create_task_group() as group:
                group.start_soon(fleet.live.close, held.id)
                await Gate.ending.wait()
                with pytest.raises(RuntimeError, match=NO_MESSAGES):
                    runtime.send_message('hi', sender='bob')
                Gate.release.set()


async def test_a_line_mode_session_refuses_messages(tmp_path: Path) -> None:
    """A shell reading standard input line by line takes no peer messages, as it takes no plugin input.

    Not a VCR test: the refusal comes before any model request.
    """
    shell = remote_shell(tmp_path, Agent(TestModel()), output=io.StringIO(), headless=False)
    await shell.loader.load_all()
    with pytest.raises(RuntimeError, match=NO_MESSAGES):
        shell.send_message('hi', sender='bob')
    await shell.loader.close('exit')


async def test_a_sole_group_session_reads_no_peer_messages(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A run whose only capability is a group core would flatten under an append (#16708) gets no `Peers`,
    so its session refuses messages.

    Not a VCR test: `TestModel` answers, and what is pinned is the run's capability list and the refusal.
    """
    sandbox = tmp_path / 'sandbox'
    sandbox.mkdir()

    class SandboxGroup(CombinedCapability[None]):
        def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
            return LocalWorkspaceBackend(sandbox)

    agent = Agent(TestModel(), deps_type=type(None))
    shell = create_shell(
        agent,
        deps=None,
        plugins=[SandboxGroup([AbstractCapability[None]()])],
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=tmp_path,
    )
    with pytest.raises(RuntimeError, match=NO_MESSAGES):
        shell.send_message('hi', sender='bob')
    await shell.close('exit')
    session = Session(agent, deps=None, workspace=tmp_path, plugins=[SandboxGroup([AbstractCapability[None]()])])
    assert not session.reads_peer_input
    # One taken while an earlier run with other plugins could read it is dropped, never held for a run that won't.
    session.peer_input.put('late', sender='bob', recipient='x', steer=False)
    with patch.object(agent, 'run', wraps=agent.run) as run, caplog.at_level(logging.WARNING):
        await session.prompt('hi')
    assert not session.peer_input.pending and 'Dropped 1 peer message(s)' in caplog.text
    assert not session.reads_peer_input
    assert not any(isinstance(capability, Peers) for capability in run.call_args.kwargs['capabilities'])
    plain = Session(agent, deps=None, workspace=tmp_path)
    with patch.object(agent, 'run', wraps=agent.run) as run:
        await plain.prompt('hi')
    assert plain.reads_peer_input
    assert any(
        isinstance(capability, Peers) and capability.network is plain.peer_input
        for capability in run.call_args.kwargs['capabilities']
    )


@pytest.mark.parametrize('sender', ['', 'x' * 65])
def test_cli_refuses_a_sender_name_out_of_bounds(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], sender: str
) -> None:
    """Not a VCR test: the CLI refuses the name before any socket or model request."""
    monkeypatch.setattr(sys, 'argv', ['pax', 'sessions', 'send', '--as', sender, 'abc', 'hi'])
    with pytest.raises(SystemExit):
        cli.run()
    assert 'a sender name is 1-64 characters' in capsys.readouterr().err


def test_cli_send_requires_unix_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: the CLI stops before any socket or model request."""
    monkeypatch.setattr(sys, 'platform', 'win32')
    monkeypatch.setattr(sys, 'argv', ['pax', 'sessions', 'send', 'abc', 'hi'])
    with pytest.raises(SystemExit, match='requires Unix sockets'):
        cli.run()


def test_sessions_without_a_prompt_take_no_messages() -> None:
    """Not a VCR test: local live-session objects refuse with no model request."""
    host = PluginHost[None](name='peer', console=Console(file=io.StringIO()), settings={})
    with pytest.raises(RuntimeError, match=NO_MESSAGES):
        LiveRuntime(live_id='x', host=host).send_message('hi', sender='bob')


def test_a_full_queue_refuses_more() -> None:
    """Not a VCR test: pure queue bounds, with no model request."""
    peers = PeerInbox()
    for _ in range(MAX_PENDING):
        peers.put('hi', sender='bob', recipient='x', steer=False)
    with pytest.raises(ValueError, match='unread messages'):
        peers.put('hi', sender='bob', recipient='x', steer=False)


async def test_the_inbox_is_receive_only() -> None:
    """Not a VCR test: the endpoint lists and reaches no other session, with no model request."""
    endpoint = PeerInbox().endpoint('session')
    assert await endpoint.list_peers() == []
    with pytest.raises(LookupError, match="No peer 'bob'"):
        await endpoint.send('bob', 'hi', idempotency_key='k')


async def test_checkpoint_and_peer_reply_arrive_before_deferred_work(tmp_path: Path) -> None:
    started, release = anyio.Event(), anyio.Event()
    seen: list[list[ModelMessage]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        seen.append(list(messages))
        if len(seen) <= 2:
            yield {0: DeltaToolCall(name='work', json_args='{}')}
        else:
            yield 'ok'

    agent = Agent(FunctionModel(stream_function=stream), instructions='Be brief.')

    @agent.tool_plain
    async def work() -> str:
        started.set()
        await release.wait()
        return 'done'

    fleet = Fleet(tmp_path)
    fleet.agents['home'] = agent
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with fleet.live.serving():
            home = await fleet.live.new(directory=fleet.folder('home'))
            runtime = fleet.runtimes[home.id]
            for _ in range(3):
                assert (await listing())[0].sessions[0].status == 'idle'
            assert not seen
            home.send_input('go')
            await started.wait()
            home.send_input('first')
            home.send_input('second')
            assert runtime.send_message('later', sender='bob') == 'queued'
            assert runtime.send_message('reply', sender='bob', steer=True) == 'steered'
            assert runtime.steer('correction')
            assert len(seen) == 1 and runtime.session.steering_status() == 'Steering at next checkpoint: 1'
            release.set()
            await until(fleet.live, lambda: runtime.idle and not home.queued)
    initial, checkpoint, continued, deferred, first, second = seen
    assert prompts(initial) == ['go'] and not peer_parts(initial)
    assert any(isinstance(p, ToolReturnPart) and p.content == 'done' for m in checkpoint for p in m.parts)

    # The model sees rendered peer frames. Only the session history retains typed peer parts.
    def replies(messages: Sequence[ModelMessage]) -> list[str]:
        return [
            item.content
            for m in messages
            for part in m.parts
            if isinstance(part, UserPromptPart) and not isinstance(part.content, str)
            for item in part.content
            if isinstance(item, TextContent) and item.content in ('reply', 'later')
        ]

    assert replies(checkpoint) == replies(continued) == ['reply']
    assert replies(deferred) == ['reply', 'later']
    assert prompts(checkpoint).count('correction') == prompts(deferred).count('correction') == 1
    assert prompts(first)[-1:] == ['first'] and prompts(second)[-2:] == ['first', 'second']
    assert peer_parts(runtime.session.messages) == [('bob', 'reply'), ('bob', 'later')]
    assert prompts(runtime.session.messages) == ['go', 'correction', 'first', 'second']


async def test_a_failed_run_keeps_undelivered_messages() -> None:
    """A message taken after a request but never delivered waits for the next run, which delivers it first."""
    peers = PeerInbox()
    seen: list[list[ModelMessage]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        seen.append(messages)
        if len(seen) == 1:
            peers.put('late', sender='bob', recipient='x', steer=False)
            yield {0: DeltaToolCall(name='fail', json_args='{}')}
        else:
            yield 'ok'

    agent = peer_agent(peers, stream)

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
            home = await fleet.live.new(directory=fleet.folder('home'))
            runtime = fleet.runtimes[home.id]
            home.send_input('go')
            await until(fleet.live, lambda: peer_parts(runtime.session.messages) != [] and runtime.idle)
    assert replies == ['queued']
    assert peer_parts(runtime.session.messages) == [('bob', 'after')]


async def test_a_message_sent_during_a_failed_run_waits_for_the_next_prompt(tmp_path: Path) -> None:
    """One sent during a run that fails stays pending, starts no turn, and reaches the next prompt's run."""
    fleet = Fleet(tmp_path)
    agent = Agent(TestModel(custom_output_text='ok'), instructions='Be brief.')
    failed: list[bool] = []

    @agent.output_validator
    def fail_once(output: str) -> str:
        if not failed:
            failed.append(True)
            next(iter(fleet.runtimes.values())).send_message('during', sender='bob')
            raise RuntimeError('boom')
        return output

    fleet.agents['home'] = agent
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with fleet.live.serving():
            home = await fleet.live.new(directory=fleet.folder('home'))
            runtime = fleet.runtimes[home.id]
            home.send_input('go')
            await until(fleet.live, lambda: failed != [] and runtime.idle)
            await anyio.wait_all_tasks_blocked()
            assert runtime.idle
            assert len(runtime.session.peer_input.pending) == 1
            assert peer_parts(runtime.session.messages) == []
            home.send_input('next')
            await until(fleet.live, lambda: peer_parts(runtime.session.messages) != [] and runtime.idle)
    assert peer_parts(runtime.session.messages) == [('bob', 'during')]
    assert not runtime.session.peer_input.pending


@pytest.mark.parametrize(
    ('interrupt', 'delivered'),
    [pytest.param({}, 'queued', id='holds'), pytest.param({'hold': False}, 'started', id='hold-false')],
)
async def test_an_interrupt_holds_peer_messages_unless_told_not_to(
    tmp_path: Path, interrupt: dict[str, bool], delivered: str
) -> None:
    """After `interrupt()`, as after Esc, a message waits for the next prompt; after `interrupt(hold=False)` it runs."""
    started = anyio.Event()
    seen: list[list[ModelMessage]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(messages)
        if len(seen) == 1:
            started.set()
            await anyio.sleep_forever()
        yield 'ok'

    fleet = Fleet(tmp_path)
    fleet.agents['home'] = Agent(FunctionModel(stream_function=stream), instructions='Be brief.')
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with fleet.live.serving():
            home = await fleet.live.new(directory=fleet.folder('home'))
            runtime = fleet.runtimes[home.id]
            home.send_input('go')
            await started.wait()
            assert home.interrupt(**interrupt)
            await until(fleet.live, lambda: runtime.idle)
            assert home.send_message('after', sender='bob') == delivered
            if delivered == 'queued':
                await anyio.wait_all_tasks_blocked()
                assert len(seen) == 1 and not runtime.idle, 'held for the user, and kept open for them'
                home.send_input('next')
            await until(fleet.live, lambda: peer_parts(runtime.session.messages) != [] and runtime.idle)
    assert peer_parts(runtime.session.messages) == [('bob', 'after')]
    # The model gets the message as prepared for it, not as the stored `PeerMessagePart`.
    assert len(seen) == 2 and 'after' in str(seen[-1][-1]), 'one turn after the interrupt read it'


async def test_a_message_after_the_run_s_last_read_starts_the_next_turn(tmp_path: Path) -> None:
    """A message that comes as the run completes, after `Peers` last read, isn't left waiting for the user."""
    calls = 0
    deliveries: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        yield 'ok'

    hooks = Hooks[None]()

    @hooks.on.after_run
    async def send(ctx: RunContext[None], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
        if not deliveries:
            deliveries.append(home.send_message('look', sender='bob'))
        return result

    fleet = Fleet(tmp_path)
    fleet.agents['home'] = Agent(
        FunctionModel(stream_function=stream), deps_type=type(None), instructions='Be brief.', capabilities=[hooks]
    )
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with fleet.live.serving():
            home = await fleet.live.new(directory=fleet.folder('home'))
            runtime = fleet.runtimes[home.id]
            home.send_input('typed')
            await until(fleet.live, lambda: calls == 2 and runtime.idle)
    assert deliveries == ['queued']
    assert peer_parts(runtime.session.messages) == [('bob', 'look')]


async def test_a_message_read_by_an_interrupted_run_is_not_read_again(tmp_path: Path) -> None:
    """The history keeps the message an interrupted request sent, so it neither waits for the user nor runs twice."""
    started = anyio.Event()
    calls = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await anyio.sleep_forever()
        yield 'ok'

    fleet = Fleet(tmp_path)
    fleet.agents['home'] = Agent(FunctionModel(stream_function=stream), instructions='Be brief.')
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with fleet.live.serving():
            home = await fleet.live.new(directory=fleet.folder('home'))
            runtime = fleet.runtimes[home.id]
            home.send_input('typed')
            await until(fleet.live, lambda: runtime.turning)
            assert home.send_message('look', sender='bob') == 'queued'
            await started.wait()
            assert home.interrupt()
            await until(fleet.live, lambda: runtime.idle)
            assert not runtime.session.peer_input.pending
            home.send_input('next')
            await until(fleet.live, lambda: calls == 2 and runtime.idle)
    assert peer_parts(runtime.session.messages) == [('bob', 'look')]


async def test_the_transcript_shows_each_delivered_message_with_its_sender() -> None:
    """Messages starting a run, steered into it, or read as it ends each print one muted row, cut to fit."""
    peers = PeerInbox()
    peers.put('first\nlook ' + 'x' * 100, sender='reviewer', recipient='x', steer=False)
    calls = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal calls
        calls += 1
        if calls == 1:
            peers.put('then this', sender='bob', recipient='x', steer=True)
            peers.put('at the end', sender='carol', recipient='x', steer=False)
            yield {0: DeltaToolCall(name='noop', json_args='{}')}
        else:
            yield 'ok'

    output = io.StringIO()
    renderer = StreamRenderer(Console(file=output, width=80), stop_loading=lambda: None, smooth=False)

    async def handler(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            await renderer.on_stream_event(event)

    agent = peer_agent(peers, stream)

    @agent.tool_plain
    def noop() -> str:
        return 'done'

    await agent.run(None, event_stream_handler=handler)
    await renderer.finish()
    rows = [line for line in Text.from_ansi(output.getvalue()).plain.splitlines() if line.startswith('message')]
    assert rows == [
        'message from reviewer: first look ' + 'x' * 45 + '…',
        'message from bob: then this',
        'message from carol: at the end',
    ]
    (row,) = peer_message_row(peer_part('hi', sender='bob')).renderables
    assert isinstance(row, Text) and row.style == theme.color(theme.MUTED)
