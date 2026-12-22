"""Several live sessions in one Pax process: `LiveRuntimes` opens, runs, and closes them, each in its own folder."""

import gc
import io
import json
import os
import re
import sys
import weakref
from collections.abc import AsyncIterator, Callable
from datetime import datetime, timedelta, tzinfo
from pathlib import Path
from typing import ClassVar, cast

import anyio
import anyio.lowlevel
import httpx
import pytest
from pydantic import TypeAdapter
from rich.console import Console

from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, RunContext, Tool, ToolApproved
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.openai_codex import OpenAICodexProvider
from pydantic_ai_harness.ask_user import AskUser, AskUserAnswer, AskUserRequest, AskUserResponse
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary
from pydantic_ai_pax.auth import CodexAuth
from pydantic_ai_pax.builtin_plugins.web import WebPlugin
from pydantic_ai_pax.builtin_plugins.web.app import HEADER
from pydantic_ai_pax.cli import cli, web as web_module
from pydantic_ai_pax.cli.web import run_web
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore, state_dir
from pydantic_ai_pax.plugins import LiveSession, LiveSessions, Plugin, PluginHost, SessionEnd, SessionEndReason
from pydantic_ai_pax.plugins.process_plugins import JoinedSessions, LiveRuntime, handling
from pydantic_ai_pax.runtime import session_runtime
from pydantic_ai_pax.runtime.live_registry import (
    ControlProtocolError,
    Hello,
    LiveProcess,
    LiveRegistry,
    SessionsStatus,
    SessionStatusEntry,
    discovery_directories,
    listing as live_listing,
)
from pydantic_ai_pax.runtime.live_runtimes import LiveRuntimes
from pydantic_ai_pax.runtime.permissions import TOOL_APPROVAL_WAIT
from pydantic_ai_pax.runtime.process import PaxProcess
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.test_permissions import COMMAND, removing_agent
from tests.pax.test_plugin_flag import PROBE
from tests.pax.test_tasks import task


class Recorder(Plugin):
    """Records how each session's plugins ended, by the session's folder name."""

    ended: ClassVar[list[tuple[str, SessionEndReason]]] = []

    async def on_session_end(self, event: SessionEnd) -> None:
        Recorder.ended.append((self.host.directory.name, event.reason))


RECORDER = PluginSettings(id='recorder', factory=f'{__name__}:Recorder')


class Gate(Plugin):
    """Holds the end of the session in a folder named `held` until `release` is set."""

    ending: ClassVar[anyio.Event] = anyio.Event()
    release: ClassVar[anyio.Event] = anyio.Event()

    async def on_session_end(self, event: SessionEnd) -> None:
        if self.host.directory.name == 'held':
            Gate.ending.set()
            await Gate.release.wait()


class _Output(io.StringIO):
    """Console output that tells when `pax --web` is ready for its user."""

    def __init__(self) -> None:
        super().__init__()
        self.ready = anyio.Event()

    def write(self, s: str) -> int:
        if 'Press Ctrl+C to quit.' in s:
            self.ready.set()
        return super().write(s)


class Fleet:
    """One process whose `live.build` makes a runtime per folder, with that folder's agent, project, and console."""

    def __init__(
        self, root: Path, *, builtin: tuple[PluginSettings, ...] = (RECORDER,), load_plugins: bool = True
    ) -> None:
        Recorder.ended.clear()
        self.root = root
        self.load_plugins = load_plugins
        self.process = PaxProcess[None].open(SettingsStore(root / 'config.db'), builtin_plugins=builtin)
        self.agents: dict[str, Agent[None, str]] = {}
        self.projects: dict[str, ProjectSettings] = {}
        self.runtimes: dict[str, SessionRuntime[None, str]] = {}
        """By live session ID."""
        self.outputs: dict[str, io.StringIO] = {}
        """By folder name."""
        self.built: list[str] = []
        self.process.live.build = self.build

    @property
    def live(self) -> LiveRuntimes:
        return self.process.live

    def folder(self, name: str) -> Path:
        directory = self.root / name
        directory.mkdir(exist_ok=True)
        return directory

    def build(self, directory: Path | None) -> SessionRuntime[None, str]:
        directory = directory or self.folder('home')
        output = self.outputs[directory.name] = io.StringIO()
        runtime = create_shell(
            self.agents.get(directory.name) or Agent(TestModel()),
            deps=None,
            plugins=(),
            usage_limits=None,
            console=Console(file=output, force_terminal=False, width=200),
            settings=None,
            store=None,
            builtin_plugins=(),
            project=self.projects.get(directory.name, ProjectSettings()),
            headless=True,
            workspace=directory,
            process=self.process,
            signals=False,
            load_plugins=self.load_plugins,
        )
        self.runtimes[runtime.live_session.id] = runtime
        self.built.append(directory.name)
        return runtime


async def until(live: LiveSessions, check: Callable[[], bool]) -> None:
    """Wait, without polling, until `check` holds after a change `live` announces."""
    reached = anyio.Event()

    def listener() -> None:
        if check():
            reached.set()

    unsubscribe = live.subscribe(listener)
    try:
        listener()
        await reached.wait()
    finally:
        unsubscribe()


def blocked(
    name: str, started: dict[str, anyio.Event], release: dict[str, anyio.Event], calls: dict[str, int]
) -> Agent[None, str]:
    """An agent whose turns wait for `release[name]`, counting them in `calls`."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        calls[name] += 1
        started[name].set()
        await release[name].wait()
        yield f'{name} answered'

    return Agent(FunctionModel(stream_function=stream))


async def test_registry_tracks_open_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The real session lifecycle advertises fresh sessions without rewriting process discovery metadata."""
    fleet = Fleet(tmp_path)
    async with fleet.live.serving():
        home = await fleet.live.new(directory=fleet.folder('home'))
        records = await live_listing()
        assert len(records) == 1
        assert [(session.id, session.name) for session in records[0].sessions] == [(home.id, 'home')]
        record = fleet.live.registry.directory / f'{os.getpid()}.json'
        metadata = record.read_bytes()
        metadata_stat = record.stat()
        started = records[0].sessions[0].status_since
        assert started is not None
        transition = started + timedelta(seconds=1)
        clock = [transition]

        class Clock:
            @staticmethod
            def now(tz: tzinfo | None = None) -> datetime:
                return clock[0]

        monkeypatch.setattr('pydantic_ai_pax.runtime.live_registry.datetime', Clock)
        monkeypatch.setattr(sys, 'argv', ['pax', 'sessions'])
        await anyio.to_thread.run_sync(cli.run)
        assert (
            capsys.readouterr().out
            == f'ID\tName\tStatus\tTitle\tWorkspace\n{home.id[:8]}\thome\tidle\t\t{home.directory}\n'
        )
        host = PluginHost[None](name='observer', console=Console(file=io.StringIO()), settings={}, live=fleet.live)
        live = host.live
        assert live is not None
        observed: list[str | None] = []
        unsubscribe = live.subscribe(lambda: observed.append(live.get(home.id).waiting_for))
        with pytest.raises(ValueError, match='must not be empty'):
            live.get(home.id).wait_for_user('')
        finished = live.get(home.id).wait_for_user('approval')
        assert home.waiting_for == 'approval'
        clock[0] = transition + timedelta(seconds=1)
        waiting = fleet.live.registry.snapshot().sessions[0]
        assert waiting.status == 'waiting'
        assert waiting.status_since == transition, 'the transition was recorded before a lister requested it'
        second = home.wait_for_user('a question')
        assert home.waiting_for == 'a question'
        second()
        second()  # Releasing a wait twice leaves the earlier one intact.
        assert home.waiting_for == 'approval'
        finished()
        assert home.waiting_for is None
        assert observed == ['approval', 'a question', 'approval', None]
        assert live.listing()[0].waiting_for is None
        unsubscribe()
        assert record.read_bytes() == metadata
        assert (record.stat().st_ino, record.stat().st_mtime_ns) == (metadata_stat.st_ino, metadata_stat.st_mtime_ns)
        await fleet.live.close(home.id)
        await until(fleet.live, lambda: not fleet.live.listing())
        await anyio.to_thread.run_sync(cli.run)
        assert capsys.readouterr().out == 'No live sessions.\n'
    assert await live_listing() == []


@pytest.mark.parametrize('name', ['home', '\u001b]52;c;ZXZpbA==\u0007home'])
async def test_cli_session_id_prefixes_are_unique_across_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    def session(identifier: str) -> LiveRuntime:
        host = PluginHost[None](
            name='peer', console=Console(file=io.StringIO()), settings={}, directory=lambda: tmp_path / name
        )
        return LiveRuntime(live_id=identifier, host=host, running=lambda: False)

    first = LiveRegistry(lambda: [session('deadbeef0' + '0' * 23)])
    second = LiveRegistry(lambda: [session('deadbeef1' + '0' * 23)])
    second.pid = os.getppid()  # A second live process identity, without spawning a subprocess.
    monkeypatch.setattr(sys, 'argv', ['pax', 'sessions'])
    async with first.serving(lambda callback: lambda: None), second.serving(lambda callback: lambda: None):
        await anyio.to_thread.run_sync(cli.run)
        output = capsys.readouterr().out
        assert '\u001b' not in output and '\u0007' not in output
        lines = output.splitlines()
        assert lines[0] == 'ID\tName\tStatus\tTitle\tWorkspace'
        assert {line.split('\t')[0] for line in lines[1:]} == {'deadbeef0', 'deadbeef1'}
        expected_name = name.replace('\u001b', '\\x1b').replace('\u0007', '\\x07')
        assert {line.split('\t')[1] for line in lines[1:]} == {expected_name}


def test_a_hello_from_an_older_build_reads_its_queue_as_unknown() -> None:
    """An older build's `hello` reply has no `queued`; `pax sessions --json` prints it as `null` (unknown), not `0`.

    Not a VCR test: it makes no model request; it pins how a control frame from an older build is read.
    """
    reply = {
        'op': 'hello_reply',
        'instance': 'older',
        'sessions': [
            {
                'id': 'a' * 32,
                'name': 'home',
                'conversation_id': 'c',
                'title': '',
                'workspace': '/w',
                'model': 'test',
                'status': 'idle',
            }
        ],
    }
    [entry] = TypeAdapter(Hello).validate_python(reply).sessions
    assert entry.queued is None
    record = json.loads(SessionsStatus(sessions=[SessionStatusEntry.from_live(entry)]).dump_json())
    assert record['sessions'][0]['queued'] is None


async def test_cli_json_status_follows_the_session_and_clears_an_ended_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`pax sessions --json` reports each session's status, model, open wait and queue, and drops a wait once it ends.

    Not a VCR test: it makes no model request; it drives the live registry and the CLI in-process.
    """
    queued = [0]
    host = PluginHost[None](name='peer', console=Console(file=io.StringIO()), settings={}, directory=lambda: tmp_path)
    session = LiveRuntime(live_id='a' * 32, host=host, running=lambda: True, queued=lambda: queued[0])
    registry = LiveRegistry(lambda: [session])
    monkeypatch.setattr(sys, 'argv', ['pax', 'sessions', '--json'])

    async def status() -> dict[str, object]:
        await anyio.to_thread.run_sync(cli.run)
        record = json.loads(capsys.readouterr().out)
        assert record['version'] == 1
        [entry] = record['sessions']
        assert sorted(entry) == [
            'conversation_id',
            'id',
            'model',
            'name',
            'queued',
            'status',
            'status_since',
            'title',
            'waiting_for',
            'workspace',
        ]
        assert {key: entry[key] for key in ('id', 'name', 'conversation_id', 'title', 'workspace', 'model')} == {
            'id': 'a' * 32,
            'name': tmp_path.name,
            'conversation_id': session.conversation.conversation_id,
            'title': '',
            'workspace': str(tmp_path),
            'model': host.status.model,
        }
        assert datetime.fromisoformat(entry['status_since']).tzinfo is not None
        return {key: entry[key] for key in ('status', 'waiting_for', 'queued')}

    async with registry.serving(lambda callback: lambda: None):
        assert await status() == {'status': 'running', 'waiting_for': None, 'queued': 0}
        finished = session.wait_for_user(TOOL_APPROVAL_WAIT)
        queued[0] = 2
        assert await status() == {'status': 'waiting', 'waiting_for': TOOL_APPROVAL_WAIT, 'queued': 2}
        finished()
        queued[0] = 0
        assert await status() == {'status': 'running', 'waiting_for': None, 'queued': 0}


def test_cli_unsafe_registry_error_is_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    directory = state_dir() / 'live'
    directory.mkdir(parents=True, mode=0o755)
    directory.chmod(0o755)
    monkeypatch.setattr(sys, 'argv', ['pax', 'sessions'])
    with pytest.raises(SystemExit, match='Unsafe Pax directory'):
        cli.run()


@pytest.mark.parametrize('message', ['Live-session response is too large', '\u001b]52;c;ZXZpbA==\u0007too large'])
def test_cli_listing_errors_are_visible(monkeypatch: pytest.MonkeyPatch, message: str) -> None:
    async def failed_listing() -> list[LiveProcess]:
        raise ControlProtocolError(message)

    monkeypatch.setattr('pydantic_ai_pax.runtime.live_registry.listing', failed_listing)
    monkeypatch.setattr(sys, 'argv', ['pax', 'sessions'])
    with pytest.raises(SystemExit, match='too large') as error:
        cli.run()
    assert '\u001b' not in str(error.value) and '\u0007' not in str(error.value)


async def test_unsafe_socket_folder_does_not_stop_chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unsafe runtime path disables discovery rather than preventing the session from starting."""
    runtime = tmp_path / 'runtime'
    runtime.mkdir(mode=0o700)
    (runtime / f'pydantic-clai2-{os.getuid()}').mkdir(mode=0o755)
    (runtime / f'pydantic-clai2-{os.getuid()}').chmod(0o755)
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(runtime))
    fleet = Fleet(tmp_path)
    async with fleet.live.serving():
        home = await fleet.live.new(directory=fleet.folder('home'))
        assert home.id in [session.id for session in fleet.live.listing()]
        await fleet.live.close(home.id)


async def test_no_unix_sockets_serves_silently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without Unix sockets, sessions run unpublished and nothing warns about it."""
    fleet = Fleet(tmp_path)
    monkeypatch.setattr(os, 'name', 'nt')
    async with fleet.live.serving():
        assert fleet.live.registry.socket_path is None
        assert not (fleet.live.registry.directory / f'{os.getpid()}.json').exists()
        assert await live_listing(directory=fleet.live.registry.directory) == []
        assert discovery_directories() is None
    monkeypatch.undo()
    assert caplog.records == []
    assert capsys.readouterr() == ('', '')


@pytest.mark.parametrize('cancel', [False, True])
async def test_question_status_follows_answer_and_turn_end(tmp_path: Path, cancel: bool) -> None:
    """The runtime tracks real ask_user events through the public waiting-status contract."""
    started = anyio.Event()
    release = anyio.Event()

    async def answer(request: AskUserRequest) -> AskUserResponse:
        started.set()
        await release.wait()
        return AskUserResponse(cancelled=True)

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            questions = {
                'questions': [{'header': 'Choice', 'question': 'Pick one', 'options': [{'label': 'A'}, {'label': 'B'}]}]
            }
            yield {0: DeltaToolCall(name='ask_user_question', json_args=json.dumps(questions))}
        else:
            yield 'done'

    fleet = Fleet(tmp_path)
    fleet.agents['home'] = Agent(FunctionModel(stream_function=respond), capabilities=[AskUser(answerer=answer)])
    with anyio.fail_after(20):
        async with fleet.live.serving():
            home = await fleet.live.new(directory=fleet.folder('home'))
            home.send_input('go')
            await until(fleet.live, lambda: home.running)
            await started.wait()
            assert fleet.live.registry.snapshot().sessions[0].status == 'waiting'
            if cancel:
                assert home.interrupt()
            else:
                release.set()
            await until(fleet.live, lambda: not home.running)
            assert home.waiting_for is None
            assert fleet.live.registry.snapshot().sessions[0].status == 'idle'


async def test_programmatic_approval_does_not_report_a_user_wait(tmp_path: Path) -> None:
    """A programmatic deferred-tool handler does not report a user wait through `waiting_for`."""
    started = anyio.Event()
    release = anyio.Event()

    async def approve(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
        del ctx
        started.set()
        await release.wait()
        return DeferredToolResults(approvals={call.tool_call_id: ToolApproved() for call in requests.approvals})

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='run_command', json_args=json.dumps({'command': 'rm -rf doomed'}))}
        else:
            yield 'done'

    fleet = Fleet(tmp_path)
    tool = Tool[None](lambda command: command, name='run_command', requires_approval=True)
    fleet.agents['home'] = Agent(
        FunctionModel(stream_function=respond),
        deps_type=type(None),
        tools=[tool],
        capabilities=[HandleDeferredToolCalls(approve)],
    )
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with fleet.live.serving():
            home = await fleet.live.new(directory=fleet.folder('home'))
            home.send_input('go')
            await until(fleet.live, lambda: home.running)
            await started.wait()
            assert home.waiting_for is None
            assert fleet.live.registry.snapshot().sessions[0].status == 'running'
            release.set()
            await until(fleet.live, lambda: not home.running)
            assert home.waiting_for is None
            assert fleet.live.registry.snapshot().sessions[0].status == 'idle'


@pytest.mark.parametrize('cancel', [False, True])
async def test_asked_approval_status_follows_decision_and_turn_end(tmp_path: Path, cancel: bool) -> None:
    """A Pax-asked tool approval reports `waiting_for` and clears it on answer or cancellation."""
    ran: list[str] = []
    web_plugin = PluginSettings(id='web', factory='pydantic_ai_pax.builtin_plugins.web')
    fleet = Fleet(tmp_path, builtin=(RECORDER, web_plugin))
    fleet.agents['home'] = removing_agent(tmp_path, ran)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with fleet.live.serving():
            home = await fleet.live.new(directory=fleet.folder('home'))
            runtime = fleet.runtimes[home.id]
            (web,) = [entry.loaded.plugin for entry in runtime.loader.entries() if entry.loaded and entry.name == 'web']
            assert isinstance(web, WebPlugin)
            answerer = web.service.answerer
            home.send_input('/permissions auto')
            await until(fleet.live, lambda: runtime.idle)
            home.send_input('clean up')
            await until(fleet.live, lambda: bool(answerer.questions))
            assert home.waiting_for == TOOL_APPROVAL_WAIT
            assert fleet.live.registry.snapshot().sessions[0].status == 'waiting'
            if cancel:
                assert home.interrupt()
            else:
                (card,) = answerer.questions
                question = answerer.request(card.id).questions[0]
                answerer.reply(card.id, [AskUserAnswer(header=question.header, selected=(question.options[0].label,))])
            await until(fleet.live, lambda: not home.running)
            assert home.waiting_for is None
            assert fleet.live.registry.snapshot().sessions[0].status == 'idle'
            assert ran == ([] if cancel else [COMMAND])


async def test_sessions_stream_at_once_and_an_interrupt_stops_only_its_own(tmp_path: Path) -> None:
    """Two turns overlap; input sent meanwhile is queued; interrupting A leaves B running to completion."""
    fleet = Fleet(tmp_path)
    started = {name: anyio.Event() for name in 'ab'}
    release = {name: anyio.Event() for name in 'ab'}
    calls = {'a': 0, 'b': 0}
    fleet.agents = {name: blocked(name, started, release, calls) for name in 'ab'}
    launched_in = Path.cwd()
    with anyio.fail_after(20):
        async with fleet.live.serving():
            a = await fleet.live.new(directory=fleet.folder('a'))
            b = await fleet.live.new(directory=fleet.folder('b'))
            assert [session.id for session in fleet.live.listing()] == [a.id, b.id]
            assert fleet.live.get(b.id) is b
            assert (a.directory, b.directory) == ((tmp_path / 'a').resolve(), (tmp_path / 'b').resolve())
            a.send_input('go')
            b.send_input('go')
            await started['a'].wait()
            await started['b'].wait()
            assert a.running and b.running, 'both turns run at once'
            finished = b.wait_for_user('a question')
            assert fleet.live.registry.snapshot().sessions[1].status == 'waiting'
            finished()
            assert fleet.live.registry.snapshot().sessions[1].status == 'running'
            b.send_input('and then')
            assert (a.queued, b.queued) == (0, 1)
            assert a.interrupt()
            await until(fleet.live, lambda: not a.running)
            assert b.running and b.queued == 1
            release['b'].set()
            second = fleet.runtimes[b.id]
            await until(fleet.live, lambda: calls['b'] == 2 and second.idle)
    assert 'Interrupted. Type what to do instead.' in fleet.outputs['a'].getvalue()
    assert 'a answered' not in fleet.outputs['a'].getvalue()
    assert fleet.outputs['b'].getvalue().count('b answered') == 2
    assert not fleet.live.listing()
    # Leaving `serving` closed both, as idle closing does.
    assert sorted(Recorder.ended) == [('a', 'exit'), ('b', 'exit')]
    assert Path.cwd() == launched_in


async def test_a_conversation_is_live_in_one_session(tmp_path: Path) -> None:
    """Opening a conversation twice, at once too, returns one session; another session cannot resume it."""
    fleet = Fleet(tmp_path)
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('hi')]),
        ModelResponse(parts=[TextPart('hello')]),
    ]
    saved = await fleet.process.conversations.save(
        summary=ConversationSummary(workspace=str(fleet.folder('a').resolve()), title='Saved'), messages=history
    )
    with anyio.fail_after(20):
        async with fleet.live.serving():
            opened: list[LiveSession] = []

            async def open_it(conversation_id: str = saved.id) -> None:
                opened.append(await fleet.live.open(conversation_id))

            async with anyio.create_task_group() as group:
                group.start_soon(open_it)
                group.start_soon(open_it)
            first = opened[0]
            assert opened == [first, first] and fleet.built == ['a']
            assert await fleet.live.open(saved.id) is first
            assert fleet.live.holding(saved.id) is first
            assert first.conversation.conversation_id == saved.id
            assert first.directory == (tmp_path / 'a').resolve()
            assert fleet.runtimes[first.id].session.messages == history

            other = await fleet.live.new()
            with pytest.raises(ValueError, match='is open in another live session'):
                await fleet.runtimes[other.id].sessions.resume(saved.id)
            # Plugins resume through `host.conversation`, which refuses it too.
            with pytest.raises(ValueError, match='is open in another live session'):
                await fleet.runtimes[other.id].session.resume(saved.id)
            # Nor may another session delete or archive it.
            with pytest.raises(ValueError, match='is open in another live session'):
                await fleet.runtimes[other.id].sessions.delete(saved.id)
            with pytest.raises(ValueError, match='is open in another live session'):
                await fleet.runtimes[other.id].sessions.archive(saved.id)
            # The session holding it may restore it again.
            assert 'Resumed Saved' in await fleet.runtimes[first.id].sessions.resume(saved.id)
            # While one session resumes a conversation, `open` waits for it, and no other session may take it.
            later = await fleet.process.conversations.save(
                summary=ConversationSummary(workspace=str(fleet.folder('home').resolve()), title='Later'),
                messages=history,
            )
            async with anyio.create_task_group() as group:
                with fleet.live.claim(later.id, holder=other):
                    with pytest.raises(ValueError, match='is open in another live session'):
                        await fleet.runtimes[first.id].sessions.resume(later.id)
                    group.start_soon(open_it, later.id)
                    await anyio.lowlevel.checkpoint()
                    assert len(opened) == 2
                    await fleet.runtimes[other.id].session.resume(later.id)
            assert opened[2] is other and fleet.built == ['a', 'home']
            # Commands that restart Pax belong to the session Pax started with.
            other.send_input('/reload')
            other.send_input('/update')
            await until(fleet.live, lambda: fleet.outputs['home'].getvalue().count('restart Pax.') == 2)
            assert other in fleet.live.listing()
            # `/exit` closes only the session it is entered in.
            other.send_input('/exit')
            await until(fleet.live, lambda: other not in fleet.live.listing())
            assert Recorder.ended == [('home', 'exit')]

            # Opening it while it closes waits for the close, then resumes it in a new session.
            async with anyio.create_task_group() as group:
                group.start_soon(fleet.live.close, first.id)
                await anyio.lowlevel.checkpoint()
                # Closing, it still holds the conversation: nothing else may resume it yet.
                assert fleet.live.holding(saved.id) is first
                opened.append(await fleet.live.open(saved.id))
                reopened = opened[-1]
                assert reopened is not first and fleet.built == ['a', 'home', 'a']
                with pytest.raises(LookupError):
                    fleet.live.get(first.id)
                assert fleet.runtimes[reopened.id].session.messages == history

            # While a session switches away from a conversation, `open` waits, then opens it anew.
            reopened = opened[-1]
            third = await fleet.process.conversations.save(
                summary=ConversationSummary(workspace=str(fleet.folder('a').resolve()), title='Third'),
                messages=history,
            )
            async with anyio.create_task_group() as group:
                with fleet.live.claim(third.id, holder=reopened):
                    with pytest.raises(ValueError, match='already switching'):
                        fleet.live.claim('x', holder=reopened).__enter__()
                    group.start_soon(open_it, saved.id)
                    await anyio.wait_all_tasks_blocked()
                    assert len(opened) == 4
                    await fleet.runtimes[reopened.id].session.resume(third.id)
            assert opened[4] is not reopened and opened[4].conversation.conversation_id == saved.id
            assert fleet.live.holding(third.id) is reopened
    assert Recorder.ended.count(('a', 'exit')) == 3


async def test_opening_and_closing_refuse_what_they_cannot_do(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    fleet = Fleet(tmp_path)
    gone = await fleet.process.conversations.save(
        summary=ConversationSummary(workspace=str(tmp_path / 'gone'), title='Gone'), messages=[]
    )
    held = fleet.build(fleet.folder('held'))
    with pytest.raises(RuntimeError, match='opens no other live sessions'):
        await fleet.live.new()
    async with fleet.live.serving():
        with pytest.raises(LookupError):
            await fleet.live.open('unknown')
        with pytest.raises(ValueError, match='does not exist'):
            await fleet.live.open(gone.id)
        with pytest.raises(ValueError, match='does not exist'):
            await fleet.live.new(directory=tmp_path / 'missing')
        with pytest.raises(LookupError):
            await fleet.live.close('unknown')
        with pytest.raises(ValueError, match='runs under its own driver'):
            await fleet.live.close(held.live_session.id)
    fleet.live.build = None
    async with fleet.live.serving():
        with pytest.raises(RuntimeError, match='opens no other live sessions'):
            await fleet.live.new()
    assert fleet.built == ['held']

    joined = JoinedSessions(lambda: [held.live_session])
    assert joined.listing() == [held.live_session] and joined.current() is None
    for refused in (joined.open('x'), joined.new(), joined.close('x')):
        with pytest.raises(RuntimeError, match='opens no other live sessions'):
            await refused
    heard: list[str] = []

    def failing() -> None:
        raise RuntimeError('listener broke')

    joined.subscribe(failing)
    unsubscribe = joined.subscribe(lambda: heard.append('changed'))
    joined.changed(held.live_session)
    unsubscribe()
    unsubscribe()
    joined.changed(held.live_session)
    # A failing listener is logged; the others still hear the change.
    assert heard == ['changed']
    assert [record.message for record in caplog.records] == ['A live sessions listener failed'] * 2


async def test_a_session_that_fails_leaves_the_others_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A failure while opening reaches the caller; one after is logged, and the session is gone."""
    fleet = Fleet(tmp_path)
    build = fleet.build

    def failing(directory: Path | None) -> SessionRuntime[None, str]:
        runtime = build(directory)
        assert directory is not None

        async def loading(*args: object, **kwargs: object) -> None:
            # A session still loading is not listed, though plugins handling its moments can reach it.
            assert fleet.live.get(runtime.live_session.id) is runtime.live_session
            assert runtime.live_session not in fleet.live.listing()
            raise RuntimeError('early broke')

        async def running(*args: object, **kwargs: object) -> None:
            raise RuntimeError('late broke')

        if directory.name == 'early':
            monkeypatch.setattr(runtime.loader, 'load_all', loading)
        else:
            monkeypatch.setattr(runtime, 'run', running)
        return runtime

    fleet.live.build = failing
    with anyio.fail_after(20):
        async with fleet.live.serving():
            with pytest.raises(RuntimeError, match='early broke'):
                await fleet.live.new(directory=fleet.folder('early'))
            await fleet.live.new(directory=fleet.folder('late'))
            await until(fleet.live, lambda: not fleet.live.listing())
            fleet.live.build = build
            survivor = await fleet.live.new(directory=fleet.folder('survivor'))
            survivor.send_input('hello')
            await until(fleet.live, lambda: bool(fleet.runtimes[survivor.id].session.messages))
    assert 'late broke' in caplog.text
    assert ('late', 'error') in Recorder.ended and ('survivor', 'exit') in Recorder.ended


async def test_each_session_works_in_its_own_folder(tmp_path: Path) -> None:
    """Each session's plugins read its own folder's `AGENTS.md`; Pax's working directory never changes."""
    fleet = Fleet(
        tmp_path, builtin=(PluginSettings(id='repo_context', factory='pydantic_ai_pax.builtin_plugins.repo_context'),)
    )
    seen: dict[str, str] = {}

    def reader(name: str) -> Agent[None, str]:
        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            seen[name] = info.instructions or ''
            yield 'read'

        return Agent(FunctionModel(stream_function=stream))

    for name in ('alpha', 'beta'):
        (fleet.folder(name) / 'AGENTS.md').write_text(f'Rules of {name}.')
        fleet.agents[name] = reader(name)
    # Only a folder you trust has its `AGENTS.md` in the instructions; an untrusted one's is named, for the file tools.
    WorkspaceTrust.saved(fleet.process.store, fleet.folder('alpha')).decide(fleet.process.store, trusted=True)
    launched_in = Path.cwd()
    with anyio.fail_after(20):
        async with fleet.live.serving():
            sessions = [await fleet.live.new(directory=fleet.folder(name)) for name in ('alpha', 'beta')]
            for session in sessions:
                session.send_input('read the rules')
            await until(fleet.live, lambda: len(seen) == 2 and all(fleet.runtimes[s.id].idle for s in sessions))
            assert Path.cwd() == launched_in
    assert 'Rules of alpha.' in seen['alpha'] and 'Rules of beta.' not in seen['alpha']
    assert 'Rules of beta.' not in seen['beta'] and 'Rules of alpha.' not in seen['beta']
    assert 'The working directory has an instruction file that is not loaded here' in seen['beta']
    assert Path.cwd() == launched_in


async def test_idle_sessions_close_after_the_timeout(tmp_path: Path) -> None:
    """Only an idle, unwatched, unfocused session closes, its plugins ending with 'exit'; reopening resumes it."""
    fleet = Fleet(tmp_path)
    now = [0.0]
    fleet.live.clock = lambda: now[0]
    fleet.live.idle_after = 10
    started = {'busy': anyio.Event()}
    release = {'busy': anyio.Event()}
    fleet.agents['busy'] = blocked('busy', started, release, {'busy': 0})
    with anyio.fail_after(20):
        async with fleet.live.serving():
            idle, watched, busy, focused = [
                await fleet.live.new(directory=fleet.folder(name)) for name in ('idle', 'watched', 'busy', 'focused')
            ]
            idle.send_input('hello')
            await until(
                fleet.live, lambda: fleet.runtimes[idle.id].idle and bool(fleet.runtimes[idle.id].session.messages)
            )
            conversation = idle.conversation.conversation_id
            history = fleet.runtimes[idle.id].session.messages
            unwatch = watched.watch()
            assert watched.watchers == 1
            busy.send_input('work')
            await started['busy'].wait()
            fleet.live.focused = focused.id

            now[0] = 11
            await fleet.live.close_idle()
            assert fleet.live.listing() == [watched, busy, focused]
            assert Recorder.ended == [('idle', 'exit')]

            unwatch()
            unwatch()
            assert watched.watchers == 0
            # Watched until now, so idle from now on.
            await fleet.live.close_idle()
            assert watched in fleet.live.listing()
            now[0] = 22
            release['busy'].set()
            await until(fleet.live, lambda: fleet.runtimes[busy.id].idle)
            await fleet.live.close_idle()
            assert fleet.live.listing() == [busy, focused]
            now[0] = 40
            await fleet.live.close_idle()
            assert fleet.live.listing() == [focused]

            reopened = await fleet.live.open(conversation)
            assert fleet.runtimes[reopened.id].session.messages == history
    assert Recorder.ended[:3] == [('idle', 'exit'), ('watched', 'exit'), ('busy', 'exit')]


async def test_a_session_that_ends_while_another_closes_is_skipped(tmp_path: Path) -> None:
    """Idle closing waits on one session's end; another that `/exit`s meanwhile is not closed twice."""
    Gate.ending, Gate.release = anyio.Event(), anyio.Event()
    fleet = Fleet(tmp_path, builtin=(RECORDER, PluginSettings(id='gate', factory=f'{__name__}:Gate')))
    now = [0.0]
    fleet.live.clock = lambda: now[0]
    fleet.live.idle_after = 10
    with anyio.fail_after(20):
        async with fleet.live.serving():
            await fleet.live.new(directory=fleet.folder('held'))
            other = await fleet.live.new(directory=fleet.folder('other'))
            now[0] = 11
            async with anyio.create_task_group() as group:
                group.start_soon(fleet.live.close_idle)
                await Gate.ending.wait()
                other.send_input('/exit')
                await until(fleet.live, lambda: other not in fleet.live.listing())
                Gate.release.set()
            assert not fleet.live.listing()
    assert sorted(Recorder.ended) == [('held', 'exit'), ('other', 'exit')]


async def test_a_conversation_another_process_runs_opens_one_copy(tmp_path: Path) -> None:
    """Opening it twice returns the session continuing its one copy."""
    fleet = Fleet(tmp_path, builtin=())
    busy = await fleet.process.conversations.save(
        summary=ConversationSummary(
            workspace=str(fleet.folder('a').resolve()), title='Busy', outcome='running', owner_pid=os.getpid()
        ),
        messages=[],
    )
    with anyio.fail_after(20):
        async with fleet.live.serving():
            first = await fleet.live.open(busy.id)
            assert first.conversation.conversation_id != busy.id
            assert await fleet.live.open(busy.id) is first
            assert len(await fleet.process.conversations.listing()) == 2
            # Once it moves on to another conversation, opening the busy one continues the same copy afresh.
            copy = first.conversation.conversation_id
            first.send_input('/new')
            await until(fleet.live, lambda: first.conversation.conversation_id != copy and not first.running)
            again = await fleet.live.open(busy.id)
            assert again is not first
            assert again.conversation.conversation_id == copy
            assert len(await fleet.process.conversations.listing()) == 2


async def test_a_conversation_another_process_runs_has_one_copy_across_processes(tmp_path: Path) -> None:
    """A Pax started later, or another `--web`, continues the copy an earlier one made rather than another."""
    store = Fleet(tmp_path, builtin=()).process.conversations
    busy = await store.save(
        summary=ConversationSummary(
            workspace=str((tmp_path / 'a').resolve()), title='Busy', outcome='running', owner_pid=os.getpid()
        ),
        messages=[],
    )
    copies: list[str] = []
    with anyio.fail_after(20):
        for _ in range(2):
            fleet = Fleet(tmp_path, builtin=())
            fleet.folder('a')
            async with fleet.live.serving():
                copies.append((await fleet.live.open(busy.id)).conversation.conversation_id)
    assert copies[0] == copies[1] != busy.id
    summaries = await store.listing()
    assert sorted((entry.title, entry.forked_from) for entry in summaries) == [
        ('Busy', None),
        ('Busy (fork)', busy.id),
    ]


async def test_a_copy_this_process_left_running_opens_without_another_copy(tmp_path: Path) -> None:
    """A turn in the copy cut off without saving its end leaves this process's mark on it; opening continues it."""
    fleet = Fleet(tmp_path, builtin=())
    store = fleet.process.conversations
    workspace = str(fleet.folder('a').resolve())
    busy = await store.save(
        summary=ConversationSummary(workspace=workspace, title='Busy', outcome='running', owner_pid=os.getpid()),
        messages=[],
    )
    copy = await store.save(
        summary=ConversationSummary(
            workspace=workspace, title='Busy (fork)', outcome='running', owner_pid=os.getpid(), forked_from=busy.id
        ),
        messages=[],
    )
    # A copy of the copy is not opened instead: nothing runs the copy.
    await store.save(summary=ConversationSummary(workspace=workspace, forked_from=copy.id), messages=[])
    with anyio.fail_after(20):
        async with fleet.live.serving():
            opened = await fleet.live.open(busy.id)
            assert opened.conversation.conversation_id == copy.id
    assert len(await store.listing()) == 3


async def test_a_session_runs_as_the_one_being_handled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One session opening another does not make the new one run as the opener."""
    fleet = Fleet(tmp_path, builtin=())
    build = fleet.build
    current: list[LiveSession | None] = []

    def recording(directory: Path | None) -> SessionRuntime[None, str]:
        runtime = build(directory)
        serve = runtime.serve

        async def serving(*, resume: str | None, ready: Callable[[], None]) -> None:
            current.append(fleet.live.current())
            await serve(resume=resume, ready=ready)

        monkeypatch.setattr(runtime, 'serve', serving)
        return runtime

    fleet.live.build = recording
    with anyio.fail_after(20):
        async with fleet.live.serving():
            opener = await fleet.live.new(directory=fleet.folder('opener'))
            with handling(fleet.runtimes[opener.id].live_session):
                opened = await fleet.live.new(directory=fleet.folder('opened'))
    assert current == [opener, opened]


async def test_a_task_prompt_runs_as_its_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resuming a task, as the browser does from another session, runs it as the session that owns it.

    Not a VCR test: the task run is replaced; what is pinned is the session handled around it.
    """
    fleet = Fleet(tmp_path, builtin=())
    opener, owner = fleet.build(fleet.folder('opener')), fleet.build(fleet.folder('owner'))
    fleet.live.add(opener)
    fleet.live.add(owner)
    current: list[LiveSession | None] = []

    async def prompt_task(**_: object) -> None:
        current.append(fleet.live.current())

    monkeypatch.setattr(owner.session, 'prompt_task', prompt_task)
    with handling(opener.live_session):
        await owner.prompt_task(task(), 'resume')
    assert current == [owner.live_session]
    await opener.close('exit')
    await owner.close('exit')


async def test_live_runtimes_wire_each_contexts_model_contexts_to_the_others(tmp_path: Path) -> None:
    """`LiveRuntimes.add` is the only production wiring of `model_contexts`: alone it is empty,
    with a second shell each context sees only the other's.

    Not a VCR test: it drives in-process `LiveRuntimes` wiring with no model request.
    """
    fleet = Fleet(tmp_path, builtin=())
    first = fleet.build(fleet.folder('first'))
    fleet.live.add(first)
    assert first.context.model_contexts() == []
    second = fleet.build(fleet.folder('second'))
    fleet.live.add(second)
    assert first.context.model_contexts() == [second.context]
    assert second.context.model_contexts() == [first.context]
    await first.close('exit')
    assert second.context.model_contexts() == []
    await second.close('exit')


async def test_run_web_starts_the_web_ui_as_its_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The startup `/web` runs as the launching session, as the same command typed there would.

    Not a VCR test: it pins the session handled during local web startup; no model request is made.
    """
    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.web.open_browser', list[str]().append)
    monkeypatch.chdir(tmp_path)
    shells: list[SessionRuntime[None, str]] = []
    current: list[LiveSession | None] = []
    serve, start = web_module._serve_web, WebPlugin.start  # pyright: ignore[reportPrivateUsage]

    async def recorded(shell: SessionRuntime[None, str], **kwargs: object) -> None:
        shells.append(shell)
        await serve(shell, **kwargs)  # pyright: ignore[reportArgumentType]

    async def starting(self: WebPlugin) -> str:
        current.append(shells[0].process.live.current())
        return await start(self)

    monkeypatch.setattr(web_module, '_serve_web', recorded)
    monkeypatch.setattr(WebPlugin, 'start', starting)
    output = _Output()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as group:
            group.start_soon(
                lambda: run_web(
                    settings_for=lambda project: Settings(model='test'),
                    store=SettingsStore(tmp_path / 'config.db'),
                    project=ProjectSettings(),
                    console=Console(file=output, force_terminal=False, width=500),
                    port=0,
                )
            )
            await output.ready.wait()
            group.cancel_scope.cancel()
    assert current == [shells[0].live_session]


async def test_the_registry_counts_each_session_once(tmp_path: Path) -> None:
    """Adding twice keeps one entry; leaving or removing a session no longer counted does nothing."""
    fleet = Fleet(tmp_path, builtin=())
    runtime = fleet.build(fleet.folder('once'))
    heard: list[str] = []
    fleet.live.subscribe(lambda: heard.append('changed'))
    fleet.live.add(runtime)
    assert fleet.live.listing() == [runtime.live_session] and not heard
    await runtime.close('exit')
    assert not fleet.live.listing() and heard == ['changed', 'changed']
    fleet.live.leaving(runtime)
    fleet.live.remove(runtime)
    assert heard == ['changed', 'changed']


async def test_a_closed_session_is_freed(tmp_path: Path) -> None:
    """Closing a live session stops it hearing the process's titles, so nothing keeps it alive (#11307)."""
    # Plugin loading runs an AnyIO worker-thread job that keeps the context naming this session past its result.
    fleet = Fleet(tmp_path, builtin=(), load_plugins=False)
    with anyio.fail_after(20):
        async with fleet.live.serving():
            kept = await fleet.live.new(directory=fleet.folder('kept'))
            closed = await fleet.live.new(directory=fleet.folder('closed'))
            runtime = weakref.ref(fleet.runtimes.pop(closed.id))
            assert len(fleet.process.namer.listeners) == 2
            await fleet.live.close(closed.id)
            del closed
            # Let the task that served it finish.
            await anyio.lowlevel.checkpoint()
            gc.collect()
            assert runtime() is None
            assert fleet.process.namer.listeners == [fleet.runtimes[kept.id].sessions.named]
            assert fleet.process.tasks.views == [fleet.runtimes[kept.id].tasks]


async def test_the_idle_check_runs_on_its_own(tmp_path: Path) -> None:
    fleet = Fleet(tmp_path)
    fleet.live.idle_after = fleet.live.check_every = 0
    with anyio.fail_after(20):
        async with fleet.live.serving():
            await fleet.live.new(directory=fleet.folder('brief'))
            await until(fleet.live, lambda: not fleet.live.listing())
    assert Recorder.ended == [('brief', 'exit')]


async def test_settings_other_than_the_model_and_run_reach_every_live_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`/set` in one session applies `display.*` and the like everywhere, except where a project file sets it."""
    fleet = Fleet(tmp_path, builtin=())
    fleet.projects['pinned'] = ProjectSettings(overrides={'display.thinking': True})
    origin, other, pinned = (fleet.build(fleet.folder(name)) for name in ('origin', 'other', 'pinned'))

    origin.context.set_setting(['display.thinking', 'false'])
    assert [runtime.context.settings.thinking for runtime in (origin, other, pinned)] == [False, False, True]
    origin.context.set_setting(['run.code_mode', 'true'])
    origin.context.set_setting(['model', 'test'])
    assert other.context.settings.code_mode is not True and other.session.model is None
    assert origin.session.model == 'test'

    origin.context.reset_setting('display.thinking')
    assert 'thinking' not in other.context.settings.model_fields_set
    assert other.context.settings.thinking == Settings().thinking

    # A session that fails to follow is logged; the setting stays saved, and the others still follow.
    def broken(key: str) -> None:
        raise RuntimeError('cannot follow')

    monkeypatch.setattr(other.context, 'adopt', broken)
    assert origin.context.set_setting(['display.grep_lines', '7']).startswith('Saved display.grep_lines.')
    assert pinned.context.settings.grep_lines == 7 and 'did not follow display.grep_lines' in caplog.text
    monkeypatch.undo()

    await origin.close('exit')
    assert origin.live_session not in fleet.live.listing()
    other.context.set_setting(['display.thinking', 'false'])
    assert origin.context.settings.thinking == Settings().thinking


async def test_run_web_opens_more_sessions_in_their_own_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`pax --web` builds the sessions `host.live` opens: in the launch folder, or another with its project file."""
    opened: list[str] = []
    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.web.open_browser', opened.append)
    launch, other = tmp_path / 'launch', tmp_path / 'other'
    launch.mkdir()
    other.mkdir()
    monkeypatch.chdir(launch)
    shells: list[SessionRuntime[None, str]] = []
    serve = web_module._serve_web  # pyright: ignore[reportPrivateUsage]

    async def recorded(shell: SessionRuntime[None, str], **kwargs: object) -> None:
        shells.append(shell)
        await serve(shell, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(web_module, '_serve_web', recorded)
    output = _Output()
    with anyio.fail_after(30):
        async with anyio.create_task_group() as group:
            group.start_soon(
                lambda: run_web(
                    # `TestModel` calls every tool, and no one answers what `auto`'s reviewer leaves to the user.
                    settings_for=lambda project: Settings(model='test', permissions='full'),
                    store=SettingsStore(tmp_path / 'config.db'),
                    project=ProjectSettings(),
                    console=Console(file=output, force_terminal=False, width=500),
                    token='secret',
                    port=0,
                )
            )
            await output.ready.wait()
            live = shells[0].process.live
            here = await live.new()
            there = await live.new(directory=other)
            assert (here.directory, there.directory) == (launch.resolve(), other.resolve())
            assert [session.id for session in live.listing()] == [shells[0].live_session.id, here.id, there.id]
            there.send_input('hello')
            await until(live, lambda: not there.running and bool(there.conversation.messages))
            # A browser session logs to /dev/null, so the input it drops is named on the launching console.
            assert here.session_id is not None
            hidden = cast(SessionRuntime[None, str], live.runtime(here.session_id))
            hidden.session.unread_steering = ['left in the browser']
            await live.close(here.id)
            assert f'in session {here.session_id} is dropped:\n  left in the browser (steering)' in output.getvalue()
            found = re.search(r'Web UI running at (http://[^/\s]+)', output.getvalue())
            assert found is not None
            async with httpx.AsyncClient(base_url=found[1], headers={HEADER: 'secret'}) as client:
                assert (await client.get('/api/state')).status_code == 200
            assert Path.cwd() == launch
            group.cancel_scope.cancel()
    assert Path.cwd() == launch


async def test_run_web_loads_launched_plugins_in_every_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`pax --web -x NAME` loads `NAME` in the sessions the browser opens too, and saves it as disabled as it was."""
    opened: list[str] = []
    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.web.open_browser', opened.append)
    monkeypatch.setattr(web_module, 'STOCK_PLUGINS', [*web_module.STOCK_PLUGINS, PROBE])
    monkeypatch.chdir(tmp_path)
    shells: list[SessionRuntime[object, object]] = []
    build = web_module._web_session  # pyright: ignore[reportPrivateUsage]

    def recorded(**kwargs: object) -> SessionRuntime[object, object]:
        shell = build(**kwargs)  # pyright: ignore[reportArgumentType]
        shells.append(shell)
        return shell

    monkeypatch.setattr(web_module, '_web_session', recorded)
    store = SettingsStore(tmp_path / 'config.db')
    output = _Output()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as group:
            group.start_soon(
                lambda: run_web(
                    settings_for=lambda project: Settings(model='test'),
                    store=store,
                    project=ProjectSettings(),
                    console=Console(file=output, force_terminal=False, width=500),
                    token='secret',
                    port=0,
                    launch_plugins=['probe'],
                )
            )
            await output.ready.wait()
            await shells[0].process.live.new()
            assert [
                [entry.name for entry in shell.loader.entries() if entry.name == 'probe' and entry.loaded is not None]
                for shell in shells
            ] == [['probe'], ['probe']]
            group.cancel_scope.cancel()
    assert [plugin.enabled for plugin in store.plugins() if plugin.id == 'probe'] == [False]


def test_session_listeners_follow_user_waits_and_a_failing_one_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    """A listener runs where a run, a sign-in, or a command changes the session, so its error must not end that."""
    host = PluginHost[None](name='', console=Console(file=io.StringIO()), settings={})
    session = LiveRuntime(live_id='x', host=host, running=lambda: False)
    seen: list[str | None] = []

    def fail() -> None:
        raise RuntimeError('listener failed')

    session.listen(fail)
    unlisten = session.listen(lambda: seen.append(session.waiting_for))
    finished = session.wait_for_user('a sign-in')
    unlisten()
    unlisten()
    finished()
    assert seen == ['a sign-in']
    assert 'A live session listener failed' in caplog.text


async def test_run_web_closes_process_codex_providers_on_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`run_web` closes its process's cached Codex providers when the web session fails to start.

    Not a VCR test: tests process-exit cleanup of local HTTP clients without sending model requests.
    """
    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.web.open_browser', lambda url: None)  # pyright: ignore[reportUnknownArgumentType, reportUnknownLambdaType]
    monkeypatch.chdir(tmp_path)
    shells: list[SessionRuntime[object, object]] = []
    providers: list[OpenAICodexProvider] = []
    serve = web_module._serve_web  # pyright: ignore[reportPrivateUsage]

    async def recorded(shell: SessionRuntime[object, object], **kwargs: object) -> None:
        shells.append(shell)
        providers.append(
            CodexAuth(Console(file=io.StringIO()), providers=shell.process.codex_providers).account_provider(
                'openai-codex'
            )
        )

        async def fail_load(name: str, **kwargs: object) -> None:
            raise RuntimeError('stop before server')

        monkeypatch.setattr(shell.loader, 'load', fail_load)
        await serve(shell, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(web_module, '_serve_web', recorded)
    created: list[SessionRuntime[object, object]] = []
    build = web_module._web_session  # pyright: ignore[reportPrivateUsage]

    def seeded(**kwargs: object) -> SessionRuntime[object, object]:
        shell = build(**kwargs)  # pyright: ignore[reportArgumentType]
        created.append(shell)
        return shell

    monkeypatch.setattr(web_module, '_web_session', seeded)
    with pytest.RaisesGroup(pytest.raises(RuntimeError, match='stop before server')):
        await run_web(
            settings_for=lambda project: Settings(model='test'),
            store=SettingsStore(tmp_path / 'config.db'),
            project=ProjectSettings(),
            console=Console(file=io.StringIO(), force_terminal=False, width=500),
            token='secret',
            port=0,
        )
    assert len(providers) == 1 and providers[0].client.is_closed()
    assert len(shells) == 1 and shells == created, 'run_web builds the session it then serves'


async def test_a_session_that_fails_to_build_leaves_nothing_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session failing before `create_shell` returns stays out of the process's live sessions, naming and tasks (#17925).

    Not a VCR test: it fails in local session construction, before any model request.
    """
    fleet = Fleet(tmp_path, builtin=(), load_plugins=False)

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError('no terminal')

    monkeypatch.setattr(session_runtime, '_show_in_terminal', fail)
    with pytest.raises(RuntimeError, match='no terminal'):
        create_shell(
            Agent(TestModel()),
            deps=None,
            plugins=(),
            usage_limits=None,
            console=Console(file=io.StringIO()),
            settings=None,
            store=None,
            builtin_plugins=(),
            project=ProjectSettings(),
            workspace=fleet.folder('failed'),
            process=fleet.process,
            signals=False,
            load_plugins=False,
        )
    assert fleet.live.listing() == []
    assert fleet.process.namer.listeners == [] and fleet.process.tasks.views == []


async def test_a_closing_session_forgets_its_naming_and_closes_once_torn_down(tmp_path: Path) -> None:
    """Closing drops the naming a session queued, and still leaves the live sessions after its parts closed (#17925).

    Not a VCR test: it checks local teardown bookkeeping, which sends no model request.
    """
    fleet = Fleet(tmp_path, builtin=(), load_plugins=False)
    namer = fleet.process.namer
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with fleet.live.serving():
            kept = await fleet.live.new(directory=fleet.folder('kept'))
            closed = await fleet.live.new(directory=fleet.folder('closed'))
            runtime = fleet.runtimes[closed.id]
            assert namer.submit('queued', client=runtime.sessions.naming)
            assert namer.submit('kept', client=fleet.runtimes[kept.id].sessions.naming)
            runtime.sessions.close()
            runtime.tasks.close()
            await fleet.live.close(closed.id)
            assert list(namer._pending) == ['kept']  # pyright: ignore[reportPrivateUsage]
            assert [live.id for live in fleet.live.listing()] == [kept.id]


async def test_run_web_closes_its_session_once_naming_has_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`pax --web` closes the session it started with only after the naming worker has stopped (#17925).

    Not a VCR test: it checks the order of local shutdown, which fails before any model request.
    """
    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.web.open_browser', lambda url: None)  # pyright: ignore[reportUnknownArgumentType, reportUnknownLambdaType]
    monkeypatch.chdir(tmp_path)
    naming: list[str] = []
    serve = web_module._serve_web  # pyright: ignore[reportPrivateUsage]

    async def recorded(shell: SessionRuntime[object, object], **kwargs: object) -> None:
        run, close = shell.process.namer.run, shell.close
        started = anyio.Event()

        async def fail_load(name: str, **kwargs: object) -> None:
            await started.wait()
            raise RuntimeError('stop before server')

        async def naming_run() -> None:
            naming.append('running')
            started.set()
            try:
                await run()
            finally:
                naming.append('stopped')

        async def closing(reason: SessionEndReason) -> None:
            naming.append('closing')
            await close(reason)

        monkeypatch.setattr(shell.loader, 'load', fail_load)
        monkeypatch.setattr(shell.process.namer, 'run', naming_run)
        monkeypatch.setattr(shell, 'close', closing)
        await serve(shell, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(web_module, '_serve_web', recorded)
    with pytest.RaisesGroup(pytest.raises(RuntimeError, match='stop before server')):
        await run_web(
            settings_for=lambda project: Settings(model='test'),
            store=SettingsStore(tmp_path / 'config.db'),
            project=ProjectSettings(),
            console=Console(file=io.StringIO(), force_terminal=False, width=500),
            token='secret',
            port=0,
        )
    assert naming == ['running', 'stopped', 'closing']
