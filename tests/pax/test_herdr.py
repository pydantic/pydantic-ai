"""Herdr reports follow real agent runs and use its newline-delimited socket protocol."""

import asyncio
import io
import json
import socket
import threading
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import anyio
import pytest
from pydantic import JsonValue, TypeAdapter
from rich.console import Console

from pydantic_ai import Agent, Tool, ToolDefinition
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.ask_user import AskUser, AskUserRequest, AskUserResponse
from pydantic_ai_harness.compaction import ReportContextUsage
from pydantic_ai_harness.permissions import PermissionDecision, PermissionRequest
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax.app import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins import herdr, herdr_client
from pydantic_ai_pax.builtin_plugins.herdr_client import HerdrClient
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    PluginHost,
    SessionEnd,
    SessionStart,
    TurnEnd,
    TurnStart,
    load_plugin,
)
from pydantic_ai_pax.runtime.permissions import approval_handler, session_permissions
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import create_shell
from tests.conftest import no_leaked_tasks
from tests.pax.function_models import run_command_model, streamed


class RecordingClient:
    def __init__(self, **kwargs: object) -> None:
        self.reports: list[tuple[str, dict[str, JsonValue]]] = []
        self.closed = False
        self.titles: asyncio.Queue[JsonValue] = asyncio.Queue()

    def submit(self, lane: str, method: str, params: dict[str, JsonValue]) -> None:
        self.reports.append((method, params))
        if method == 'tab.rename':
            self.titles.put_nowait(params['label'])

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> RecordingClient:
    client = RecordingClient()

    def create(**kwargs: object) -> RecordingClient:
        return client

    monkeypatch.setattr(herdr, 'HerdrClient', create)
    monkeypatch.setenv('HERDR_ENV', '1')
    monkeypatch.setenv('HERDR_SOCKET_PATH', '/unused')
    monkeypatch.setenv('HERDR_PANE_ID', 'w1:p1')
    return client


def make_host() -> PluginHost[None]:
    return PluginHost(name='herdr', console=Console(file=io.StringIO(), force_terminal=True), settings={})


@pytest.mark.parametrize('missing', ['HERDR_ENV', 'HERDR_SOCKET_PATH', 'HERDR_PANE_ID', 'windows'])
async def test_inactive(missing: str, recorded: RecordingClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Outside herdr or on Windows."""
    host = make_host()
    if missing == 'windows':
        monkeypatch.setattr(herdr.sys, 'platform', 'win32')
    else:
        monkeypatch.delenv(missing)
    loaded = load_plugin(herdr.HerdrPlugin, host)
    assert isinstance(loaded.plugin, herdr.HerdrPlugin) and loaded.plugin.reporter is None
    assert loaded.capabilities == ()
    for event in (
        SessionStart(agent=Agent(TestModel())),
        TurnStart(text='hello'),
        TurnEnd(text='hello', outcome='completed'),
        ConversationChanged(conversation_id='other', title=None),
        SessionEnd(reason='exit'),
    ):
        await loaded.dispatch(event)
    assert recorded.reports == []


class QuestionModel(TestModel):
    def gen_tool_args(self, tool_def: ToolDefinition) -> JsonValue:
        return {
            'questions': [{'header': 'Choice', 'question': 'Choose?', 'options': [{'label': 'Yes'}, {'label': 'No'}]}]
        }


@pytest.mark.parametrize('answer_error', [False, True])
async def test_question_state_and_cleanup(recorded: RecordingClient, answer_error: bool) -> None:
    host = make_host()
    loaded = load_plugin(herdr.HerdrPlugin, host)

    async def answer(request: AskUserRequest) -> AskUserResponse:
        assert recorded.reports[-1] == ('pane.report_agent', {'state': 'blocked', 'message': 'awaiting input'})
        if answer_error:
            raise ValueError('answerer failed')
        return AskUserResponse(cancelled=True)

    agent = Agent(
        QuestionModel(call_tools=['ask_user_question']),
        deps_type=type(None),
        capabilities=[AskUser(answerer=answer), *loaded.capabilities],
    )
    with no_leaked_tasks():
        await loaded.dispatch(SessionStart(agent=agent))
        try:
            if answer_error:
                with pytest.raises(ValueError, match='answerer failed'):
                    await agent.run('hello')
            else:
                await agent.run('hello')
            states = [params['state'] for method, params in recorded.reports if method == 'pane.report_agent']
            assert states[0] == 'idle'
            assert 'working' in states
            assert 'blocked' in states
            assert states[-1] == 'idle'
        finally:
            await loaded.dispatch(SessionEnd(reason='exit'))
        assert recorded.closed


async def test_session_titles_metadata(recorded: RecordingClient, tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(Agent(TestModel()), deps=None, conversations=store)
    host = PluginHost(
        name='herdr',
        console=Console(file=io.StringIO(), force_terminal=True),
        settings={},
        conversation=session,
        settings_database=tmp_path / 'config.db',
    )
    loaded = load_plugin(herdr.HerdrPlugin, host)
    session.on_change = loaded.dispatch
    session.plugins = loaded.capabilities
    await loaded.dispatch(SessionStart(agent=Agent(TestModel())))
    first = session.conversation_id
    await session.prompt('hello')
    assert ('tab.rename', {'label': 'hello'}) in recorded.reports
    await session.renamed(conversation_id=session.conversation_id, title='My conversation')
    assert recorded.reports[-1] == ('tab.rename', {'label': 'My conversation'})
    await loaded.dispatch(TurnEnd(text='hello', outcome='completed'))
    metadata = [params for method, params in recorded.reports if method == 'pane.report_metadata'][-1]
    assert metadata['applies_to_source'] == 'pax'
    assert metadata['title'] == 'My conversation'
    assert metadata['ttl_ms'] == 86_400_000
    assert metadata['tokens'] == {
        'model': 'agent default',
        'tokens': f'{session.summary.total_tokens:,}',
        'context': None,
    }
    await session.record_usage(
        'compaction',
        (ModelResponse(parts=[TextPart('summary')], usage=RequestUsage(input_tokens=100, output_tokens=20)),),
    )
    await loaded.dispatch(TurnEnd(text='hello', outcome='completed'))
    updated = [params for method, params in recorded.reports if method == 'pane.report_metadata'][-1]
    assert updated['tokens'] == {
        'model': 'agent default',
        'tokens': f'{session.summary.total_tokens + 120:,}',
        'context': None,
    }
    await session.clear()
    assert recorded.reports[-1] == ('tab.rename', {'label': None})
    references = [params for method, params in recorded.reports if method == 'pane.report_agent_session']
    database = ['--database', str(tmp_path / 'config.db')]
    # Unsaved conversations restart under their ID; saved ones resume.
    assert references == [
        {
            'agent_session_id': first,
            'agent_session_path': str(store.database),
            'resume_argv': ['pax', '--session-id', first, *database],
        },
        {
            'agent_session_id': first,
            'agent_session_path': str(store.database),
            'resume_argv': ['pax', '--resume', first, *database],
        },
        {
            'agent_session_id': session.conversation_id,
            'agent_session_path': str(store.database),
            'resume_argv': ['pax', '--session-id', session.conversation_id, *database],
        },
    ]
    await loaded.dispatch(SessionEnd(reason='exit'))
    assert recorded.closed


@pytest.mark.parametrize(
    ('directory', 'filename', 'with_database'),
    [
        ('pydantic-ai-pax', 'config.db', False),
        ('pydantic-ai-pax', 'other.db', True),
        ('custom', 'my-settings.db', True),
        ("it's", 'config.db', None),
        ('pydantic-ai-pax', "it's.db", None),
        ('pydantic-ai-pax', 'line\nbreak.db', None),
        ('pydantic-ai-pax', None, None),
    ],
)
async def test_resume_argv_database(
    recorded: RecordingClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    directory: str,
    filename: str | None,
    with_database: bool | None,
) -> None:
    """Use the exact settings file, even under the default directory; omit unsafe or unavailable paths."""
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path))
    folder = tmp_path / directory
    folder.mkdir()
    session = Session(Agent(TestModel()), deps=None, conversations=SqliteSessionStore(database=folder / 'sessions.db'))
    host = PluginHost(
        name='herdr',
        console=Console(file=io.StringIO(), force_terminal=True),
        settings={},
        conversation=session,
        settings_database=folder / filename if filename is not None else None,
    )
    loaded = load_plugin(herdr.HerdrPlugin, host)
    await loaded.dispatch(SessionStart(agent=Agent(TestModel())))
    reference = next(params for method, params in recorded.reports if method == 'pane.report_agent_session')
    if with_database is None:
        assert 'resume_argv' not in reference
    else:
        expected = ['pax', '--session-id', session.conversation_id]
        if with_database:
            assert filename is not None
            expected.extend(['--database', str(folder / filename)])
        assert reference['resume_argv'] == expected
    await loaded.dispatch(SessionEnd(reason='exit'))


async def test_nested_run_does_not_report_idle(recorded: RecordingClient) -> None:
    host = make_host()
    loaded = load_plugin(herdr.HerdrPlugin, host)
    child = Agent(TestModel(), deps_type=type(None), capabilities=loaded.capabilities)
    parent = Agent(TestModel(call_tools=['nested']), deps_type=type(None), capabilities=loaded.capabilities)

    @parent.tool_plain
    async def nested() -> str:
        await child.run('child')
        assert recorded.reports[-1][1]['state'] == 'working'
        return 'done'

    await parent.run('parent')
    states = [params['state'] for method, params in recorded.reports if method == 'pane.report_agent']
    assert states.count('idle') == 1
    assert states[-1] == 'idle'
    await loaded.dispatch(SessionEnd(reason='exit'))


async def test_context_percentage(recorded: RecordingClient) -> None:
    host = make_host()
    loaded = load_plugin(herdr.HerdrPlugin, host)
    agent = Agent(
        TestModel(),
        deps_type=type(None),
        capabilities=[ReportContextUsage(context_window=10_000), *loaded.capabilities],
    )
    await agent.run('hello')
    # The figure is reported during the run, before the turn ends.
    metadata = [params for method, params in recorded.reports if method == 'pane.report_metadata'][-1]
    tokens = metadata['tokens']
    assert isinstance(tokens, dict)
    context = tokens['context']
    assert isinstance(context, str) and context.endswith('%')
    await loaded.dispatch(TurnStart(text='new prompt'))
    metadata = [params for method, params in recorded.reports if method == 'pane.report_metadata'][-1]
    tokens = metadata['tokens']
    assert isinstance(tokens, dict) and tokens['context'] is None
    await loaded.dispatch(SessionEnd(reason='exit'))


async def test_loader_default_and_disable(tmp_path: Path, recorded: RecordingClient) -> None:
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        settings=None,
        project=ProjectSettings(),
        console=Console(file=io.StringIO(), force_terminal=True),
        store=SettingsStore(tmp_path / 'settings.db'),
        builtin_plugins=[plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'herdr'],
    )
    await shell.loader.load_all()
    try:
        assert ('pane.report_agent', {'state': 'idle', 'message': 'ready'}) in recorded.reports
        reference = next(params for method, params in recorded.reports if method == 'pane.report_agent_session')
        assert reference['resume_argv'] == [
            'pax',
            '--session-id',
            shell.session.conversation_id,
            '--database',
            str(tmp_path / 'settings.db'),
        ]
        await shell.loader.fire(await shell.run_turn(TurnStart(text='hello'), headless=True))
        assert ('pane.report_agent', {'state': 'working', 'message': 'thinking'}) in recorded.reports
        await shell.loader.command(['disable', 'herdr'])
        assert recorded.closed
        count = len(recorded.reports)
        await shell.loader.fire(await shell.run_turn(TurnStart(text='hello again'), headless=True))
        assert len(recorded.reports) == count
    finally:
        await shell.loader.close('exit')


async def test_saved_disable_overrides_default(tmp_path: Path, recorded: RecordingClient) -> None:
    entry = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'herdr')
    assert entry.enabled
    store = SettingsStore(tmp_path / 'settings.db')
    store.save_plugin(entry.model_copy(update={'enabled': False}))
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        settings=None,
        project=ProjectSettings(),
        console=Console(file=io.StringIO(), force_terminal=True),
        store=SettingsStore(store.path),
        builtin_plugins=[entry],
    )
    try:
        await shell.loader.load_all()
        assert recorded.reports == []
        await shell.loader.command(['enable', 'herdr'])
        assert ('pane.report_agent', {'state': 'idle', 'message': 'ready'}) in recorded.reports
    finally:
        await shell.loader.close('exit')
    assert recorded.closed


@dataclass(kw_only=True)
class Server:
    path: str
    requests: list[dict[str, JsonValue]] = field(default_factory=list[dict[str, JsonValue]])
    condition: threading.Condition = field(default_factory=threading.Condition)
    number: JsonValue = 1
    label: str = '1'
    panes: int = 1
    error: bool = False
    empty_reply: bool = False
    missing_label: bool = False

    def wait(self, method: str, count: int = 1) -> None:
        with self.condition:
            assert self.condition.wait_for(
                lambda: sum(request['method'] == method for request in self.requests) >= count, timeout=10
            )


@pytest.fixture
def server() -> Iterator[Server]:
    directory = TemporaryDirectory(dir='/tmp')
    path = str(Path(directory.name) / 'herdr.sock')
    state = Server(path=path)
    ready = threading.Event()
    stop = threading.Event()
    adapter = TypeAdapter(dict[str, JsonValue])

    def serve() -> None:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(path)
            listener.listen()
            listener.settimeout(0.1)
            ready.set()
            while not stop.is_set():
                try:
                    connection, _ = listener.accept()
                except TimeoutError:
                    continue
                with connection:
                    with connection.makefile('rb') as stream:
                        request = adapter.validate_json(stream.readline())
                    params = request['params']
                    assert isinstance(params, dict)
                    if request['method'] == 'tab.get':
                        tab: dict[str, JsonValue] = {
                            'pane_count': state.panes,
                            'label': None if state.missing_label else state.label,
                        }
                        if state.number is not None:
                            tab['number'] = state.number
                        response: dict[str, JsonValue] = {'result': {'tab': tab}}
                    else:
                        if request['method'] == 'tab.rename' and not state.error:
                            label = params['label']
                            assert isinstance(label, str)
                            state.label = label
                        response = {'error': {'message': 'rejected'}} if state.error else {'result': {'ok': True}}
                    # Record before acknowledging: the client may finish and join
                    # immediately after receiving the reply.
                    with state.condition:
                        state.requests.append(request)
                        state.condition.notify_all()
                    # The client hangs up at its request deadline, which a loaded runner can reach first.
                    if not state.empty_reply:
                        with suppress(BrokenPipeError):
                            connection.sendall((json.dumps(response) + '\n').encode())

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    assert ready.wait(10)
    try:
        yield state
    finally:
        stop.set()
        thread.join(10)
        assert not thread.is_alive()
        directory.cleanup()


def test_socket_delivery_and_release(server: Server) -> None:
    requests = server.requests
    client = HerdrClient(socket_path=server.path, pane_id='w1:p1')
    client.close()
    client.close()
    client.submit('state', 'pane.report_agent', {'state': 'working'})
    server.wait('pane.release_agent')
    assert len(requests) == 1
    assert requests[0]['method'] == 'pane.release_agent'
    params = requests[0]['params']
    assert isinstance(params, dict)
    assert params['pane_id'] == 'w1:p1'
    assert params['source'] == 'pax'
    assert params['agent'] == 'pax'


@pytest.mark.parametrize('name', [None, 'code-puppy'])
async def test_reported_agent_name(name: str | None, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    """Herdr shows `agent_name()`, which a distribution replaces as it does `command_name`; the source stays `pax`."""
    if name is not None:
        monkeypatch.setattr(herdr_client, 'agent_name', lambda: name)
    monkeypatch.setenv('HERDR_ENV', '1')
    monkeypatch.setenv('HERDR_SOCKET_PATH', server.path)
    monkeypatch.setenv('HERDR_PANE_ID', 'w1:p1')
    monkeypatch.delenv('HERDR_TAB_ID', raising=False)
    loaded = load_plugin(herdr.HerdrPlugin, make_host())
    try:
        await loaded.dispatch(SessionStart(agent=Agent(TestModel())))
        # Unloading discards queued reports, so let the worker deliver them first.
        await anyio.to_thread.run_sync(server.wait, 'pane.report_metadata')
    finally:
        await loaded.dispatch(SessionEnd(reason='exit'))
    pane = [request['params'] for request in server.requests if str(request['method']).startswith('pane.')]
    assert [request['method'] for request in server.requests] == [
        'pane.report_agent',
        'pane.report_metadata',
        'pane.release_agent',
    ]
    assert all(isinstance(params, dict) and params['source'] == 'pax' for params in pane)
    assert all(isinstance(params, dict) and params['agent'] == (name or 'pax') for params in pane)


def test_missing_socket_is_nonfatal(tmp_path: Path) -> None:
    client = HerdrClient(socket_path=str(tmp_path / 'missing.sock'), pane_id='w1:p1')
    client.close()


def test_incremental_reply_has_total_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    elapsed = 0.0
    chunks = 0

    def clock() -> float:
        nonlocal elapsed
        elapsed += 0.1
        return elapsed

    class DripSocket:
        def __enter__(self) -> 'DripSocket':
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def settimeout(self, timeout: float) -> None:
            assert timeout > 0

        def connect(self, path: str) -> None:
            pass

        def sendall(self, payload: bytes) -> None:
            pass

        def recv(self, size: int) -> bytes:
            nonlocal chunks
            chunks += 1
            return b' '

    def connect(*args: object) -> DripSocket:
        return DripSocket()

    monkeypatch.setattr(herdr_client, 'monotonic', clock)
    monkeypatch.setattr(herdr_client.socket, 'socket', connect)
    client = HerdrClient(socket_path='/unused', pane_id='w1:p1', tab_id='w1:t1')
    # An unbounded read loop would hang here, even though each recv succeeds.
    client.close()
    assert 0 < chunks < 10


@pytest.mark.parametrize('manual', [False, True])
def test_tab_ownership_and_restore(server: Server, manual: bool) -> None:
    client = HerdrClient(socket_path=server.path, pane_id='w1:p1', tab_id='w1:t1')
    try:
        client.submit('title', 'tab.rename', {'label': 'Conversation'})
        server.wait('tab.rename')
        assert server.label == 'Conversation'
        if manual:
            server.label = 'User title'
        client.submit('title', 'tab.rename', {'label': 'Next conversation'})
        if manual:
            server.wait('tab.get', 2)
        else:
            server.wait('tab.rename', 2)
            assert server.label == 'Next conversation'
    finally:
        client.close()
    assert server.label == ('User title' if manual else '1')
    assert server.requests[-1]['method'] == 'pane.release_agent'


def test_pre_named_tab_untouched(server: Server) -> None:
    """A tab that already has a custom name before Pax starts is never renamed or restored."""
    server.number = 2
    server.label = 'my-feature'
    client = HerdrClient(socket_path=server.path, pane_id='w1:p1', tab_id='w1:t1')
    try:
        client.submit('title', 'tab.rename', {'label': 'First conversation'})
        server.wait('tab.get')
        client.submit('title', 'tab.rename', {'label': 'Second conversation'})
        server.wait('tab.get', 2)
        client.submit('title', 'tab.rename', {'label': None})
        # A state request is a barrier behind any in-flight tab rename.
        client.submit('state', 'pane.report_agent', {'state': 'idle'})
        server.wait('pane.report_agent')
    finally:
        client.close()
    assert server.label == 'my-feature'
    assert not any(request['method'] == 'tab.rename' for request in server.requests)
    assert sum(request['method'] == 'tab.get' for request in server.requests) == 2
    assert server.requests[-1]['method'] == 'pane.release_agent'


@pytest.mark.parametrize(
    ('number', 'label'),
    [
        (None, '1'),
        ('1', '1'),
        (True, 'True'),
        (False, 'False'),
    ],
)
def test_invalid_tab_number_untouched(server: Server, number: JsonValue, label: str) -> None:
    """Missing, non-int, or boolean tab numbers never authorize an initial rename."""
    server.number = number
    server.label = label
    client = HerdrClient(socket_path=server.path, pane_id='w1:p1', tab_id='w1:t1')
    try:
        client.submit('title', 'tab.rename', {'label': 'Conversation'})
        server.wait('tab.get')
        client.submit('state', 'pane.report_agent', {'state': 'idle'})
        server.wait('pane.report_agent')
    finally:
        client.close()
    assert server.label == label
    assert not any(request['method'] == 'tab.rename' for request in server.requests)


def test_close_and_clear_without_ownership_skips_restore(server: Server) -> None:
    """Clear and close skip tab lookups and renames when Pax never owned the tab."""
    client = HerdrClient(socket_path=server.path, pane_id='w1:p1', tab_id='w1:t1')
    try:
        client.submit('title', 'tab.rename', {'label': None})
        client.submit('state', 'pane.report_agent', {'state': 'idle'})
        server.wait('pane.report_agent')
    finally:
        client.close()
    assert server.label == '1'
    assert [request['method'] for request in server.requests] == ['pane.report_agent', 'pane.release_agent']


async def test_pre_named_tab_keeps_metadata_title(
    server: Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pre-named tab keeps its label while pane metadata still tracks conversation titles."""
    server.number = 3
    server.label = 'custom-tab'
    monkeypatch.setenv('HERDR_ENV', '1')
    monkeypatch.setenv('HERDR_SOCKET_PATH', server.path)
    monkeypatch.setenv('HERDR_PANE_ID', 'w1:p1')
    monkeypatch.setenv('HERDR_TAB_ID', 'w1:t1')
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(Agent(TestModel()), deps=None, conversations=store)
    host = PluginHost(
        name='herdr',
        console=Console(file=io.StringIO(), force_terminal=True),
        settings={},
        conversation=session,
        settings_database=tmp_path / 'config.db',
    )
    loaded = load_plugin(herdr.HerdrPlugin, host)
    session.on_change = loaded.dispatch
    session.plugins = loaded.capabilities
    try:
        await loaded.dispatch(SessionStart(agent=Agent(TestModel())))
        await session.prompt('hello')
        await anyio.to_thread.run_sync(server.wait, 'tab.get', 1)
        await session.renamed(conversation_id=session.conversation_id, title='My conversation')
        await anyio.to_thread.run_sync(server.wait, 'tab.get', 2)
        metadata = [request['params'] for request in server.requests if request['method'] == 'pane.report_metadata']
        assert any(isinstance(params, dict) and params.get('title') == 'My conversation' for params in metadata)
        await session.clear()
        await anyio.to_thread.run_sync(server.wait, 'pane.report_metadata', len(metadata) + 1)
    finally:
        await loaded.dispatch(SessionEnd(reason='exit'))
    assert server.label == 'custom-tab'
    assert not any(request['method'] == 'tab.rename' for request in server.requests)
    last_metadata = [request['params'] for request in server.requests if request['method'] == 'pane.report_metadata'][
        -1
    ]
    assert isinstance(last_metadata, dict) and last_metadata.get('clear_title') is True


@pytest.mark.parametrize('shared', [False, True])
def test_shared_or_rejected_tab_untouched(server: Server, shared: bool) -> None:
    server.panes = 2 if shared else 1
    server.error = not shared
    client = HerdrClient(socket_path=server.path, pane_id='w1:p1', tab_id='w1:t1')
    try:
        client.submit('title', 'tab.rename', {'label': 'Conversation'})
        server.wait('tab.get')
        # A state request is a barrier behind any in-flight tab rename.
        client.submit('state', 'pane.report_agent', {'state': 'idle'})
        server.wait('pane.report_agent')
    finally:
        client.close()
    assert server.label == '1'


@pytest.mark.parametrize('missing_label', [False, True])
def test_empty_reply_and_missing_label(server: Server, missing_label: bool) -> None:
    server.empty_reply = not missing_label
    server.missing_label = missing_label
    client = HerdrClient(socket_path=server.path, pane_id='w1:p1', tab_id='w1:t1')
    try:
        client.submit('title', 'tab.rename', {'label': 'Conversation'})
        server.wait('tab.get')
    finally:
        client.close()
    assert server.label == '1'
    assert server.requests[-1]['method'] == 'pane.release_agent'


def test_protocol_reports_and_sequences(server: Server) -> None:
    client = HerdrClient(socket_path=server.path, pane_id='w1:p1')
    try:
        client.submit('state', 'pane.report_agent', {'state': 'working'})
        server.wait('pane.report_agent')
        client.submit('activity', 'pane.report_agent', {'state': 'working', 'message': 'running tool'})
        server.wait('pane.report_agent', 2)
        client.submit('session', 'pane.report_agent_session', {'agent_session_id': 'stable'})
        server.wait('pane.report_agent_session')
        client.submit('metadata', 'pane.report_metadata', {'tokens': {'model': 'test'}})
        server.wait('pane.report_metadata')
    finally:
        client.close()
    params = [request['params'] for request in server.requests]
    assert all(isinstance(param, dict) for param in params)
    sequences = [param['seq'] for param in params if isinstance(param, dict) and isinstance(param['seq'], int)]
    assert sequences == sorted(sequences)
    assert len(set(sequences)) == 5
    assert server.requests[-1]['method'] == 'pane.release_agent'


async def test_cancelled_question_returns_idle(recorded: RecordingClient) -> None:
    host = make_host()
    loaded = load_plugin(herdr.HerdrPlugin, host)
    started = anyio.Event()

    async def answer(request: AskUserRequest) -> AskUserResponse:
        started.set()
        await anyio.sleep_forever()
        return AskUserResponse(cancelled=True)  # pragma: no cover

    agent = Agent(
        QuestionModel(call_tools=['ask_user_question']),
        deps_type=type(None),
        capabilities=[AskUser(answerer=answer), *loaded.capabilities],
    )
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(agent.run, 'hello')
        await started.wait()
        assert recorded.reports[-1][1]['state'] == 'blocked'
        tasks.cancel_scope.cancel()
    assert recorded.reports[-1] == ('pane.report_agent', {'state': 'idle', 'message': 'ready'})
    await loaded.dispatch(SessionEnd(reason='exit'))
    assert recorded.closed


@pytest.mark.parametrize('approve_error', [False, True])
async def test_approval_state_and_cleanup(recorded: RecordingClient, approve_error: bool) -> None:
    host = make_host()
    loaded = load_plugin(herdr.HerdrPlugin, host)

    def run_command(command: str) -> str:
        assert recorded.reports[-1] == ('pane.report_agent', {'state': 'working', 'message': 'running run_command'})
        return f'ran {command}'

    async def approve(held: PermissionRequest) -> PermissionDecision:
        assert recorded.reports[-1] == ('pane.report_agent', {'state': 'blocked', 'message': 'awaiting approval'})
        if approve_error:
            raise ValueError('approver failed')
        return PermissionDecision(approved=True)

    tool = Tool(
        run_command,
        name='run_command',
        metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'},
    )
    agent = Agent(
        streamed(run_command_model),
        deps_type=type(None),
        tools=[tool],
        capabilities=[*session_permissions(lambda: 'auto'), approval_handler(approve), *loaded.capabilities],
    )
    with no_leaked_tasks():
        await loaded.dispatch(SessionStart(agent=agent))
        try:
            if approve_error:
                with pytest.raises(ValueError, match='approver failed'):
                    await agent.run('hello')
            else:
                await agent.run('hello')
            states = [params['state'] for method, params in recorded.reports if method == 'pane.report_agent']
            assert states[0] == 'idle'
            assert 'working' in states
            assert 'blocked' in states
            assert states[-1] == 'idle'
            if approve_error:
                assert states[-2:] == ['blocked', 'idle']
        finally:
            await loaded.dispatch(SessionEnd(reason='exit'))
        assert recorded.closed


async def test_cancelled_approval_returns_idle(recorded: RecordingClient) -> None:
    host = make_host()
    loaded = load_plugin(herdr.HerdrPlugin, host)
    started = anyio.Event()

    async def approve(held: PermissionRequest) -> PermissionDecision:
        started.set()
        await anyio.sleep_forever()
        return PermissionDecision(approved=False)  # pragma: no cover

    tool = Tool(
        lambda command: f'ran {command}',
        name='run_command',
        metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'},
    )
    agent = Agent(
        streamed(run_command_model),
        deps_type=type(None),
        tools=[tool],
        capabilities=[*session_permissions(lambda: 'auto'), approval_handler(approve), *loaded.capabilities],
    )
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(agent.run, 'hello')
        await started.wait()
        assert recorded.reports[-1] == ('pane.report_agent', {'state': 'blocked', 'message': 'awaiting approval'})
        tasks.cancel_scope.cancel()
    assert recorded.reports[-1] == ('pane.report_agent', {'state': 'idle', 'message': 'ready'})
    await loaded.dispatch(SessionEnd(reason='exit'))
    assert recorded.closed


class Screen(io.StringIO):
    """Output that is the terminal only while `shown`, as a session's console is once the terminal shows it."""

    shown = False

    def isatty(self) -> bool:
        return self.shown


async def test_the_client_starts_with_the_session(recorded: RecordingClient, monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[dict[str, object]] = []

    def create(**kwargs: object) -> RecordingClient:
        started.append(kwargs)
        return recorded

    monkeypatch.setattr(herdr, 'HerdrClient', create)
    loaded = load_plugin(herdr.HerdrPlugin, make_host())
    assert started == []
    await loaded.dispatch(SessionStart(agent=Agent(TestModel())))
    assert started == [{'socket_path': '/unused', 'pane_id': 'w1:p1', 'tab_id': None}]
    await loaded.dispatch(SessionEnd(reason='exit'))
    assert recorded.closed


async def test_only_a_session_the_terminal_shows_reports(recorded: RecordingClient, tmp_path: Path) -> None:
    """A session the browser opened reports nothing until the terminal shows it, and stops once it shows another."""
    session = Session(
        Agent(TestModel()), deps=None, conversations=SqliteSessionStore(database=tmp_path / 'sessions.db')
    )
    hidden = load_plugin(
        herdr.HerdrPlugin, PluginHost(name='herdr', console=Console(file=Screen()), settings={}, conversation=session)
    )
    await hidden.dispatch(SessionStart(agent=Agent(TestModel())))
    await hidden.dispatch(SessionEnd(reason='exit'))
    assert recorded.reports == [] and not recorded.closed, 'never shown, so it never connected'
    screen = Screen()
    loaded = load_plugin(herdr.HerdrPlugin, PluginHost(name='herdr', console=Console(file=screen), settings={}))
    await loaded.dispatch(SessionStart(agent=Agent(TestModel())))
    assert recorded.reports == []
    screen.shown = True
    await loaded.dispatch(TurnStart(text='hello'))
    assert [method for method, _ in recorded.reports] == ['pane.report_metadata']
    screen.shown = False
    await loaded.dispatch(TurnEnd(text='hello', outcome='completed'))
    assert len(recorded.reports) == 1
    await loaded.dispatch(SessionEnd(reason='exit'))


async def test_a_session_shown_again_reports_everything_again(recorded: RecordingClient, tmp_path: Path) -> None:
    """Another session may have reported over the pane while this one was hidden."""
    screen = Screen()
    screen.shown = True
    session = Session(
        Agent(TestModel()), deps=None, conversations=SqliteSessionStore(database=tmp_path / 'sessions.db')
    )
    loaded = load_plugin(
        herdr.HerdrPlugin, PluginHost(name='herdr', console=Console(file=screen), settings={}, conversation=session)
    )
    await loaded.dispatch(SessionStart(agent=Agent(TestModel())))
    first = [method for method, _ in recorded.reports]
    assert first == ['pane.report_agent', 'pane.report_agent_session', 'pane.report_metadata']
    screen.shown = False
    await loaded.dispatch(TurnStart(text='hello'))
    screen.shown = True
    recorded.reports.clear()
    await loaded.dispatch(TurnEnd(text='hello', outcome='completed'))
    assert [method for method, _ in recorded.reports] == first
    await loaded.dispatch(SessionEnd(reason='exit'))
    count = len(recorded.reports)
    await loaded.dispatch(ConversationChanged(conversation_id='other', title=None))
    assert len(recorded.reports) == count, 'nothing reports once the session ended'
