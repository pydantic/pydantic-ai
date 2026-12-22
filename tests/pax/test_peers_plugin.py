"""Tests for the built-in `peers` Pax plugin over both `SqlitePeerNetwork` and `LocalSocketPeerNetwork`."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import os
import sqlite3
import stat
import subprocess
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import anyio
import pytest
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import (
    Agent,
    DeferredToolRequests,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.peers import (
    InMemoryPeerNetwork,
    PeerDelivery,
    PeerInfo,
    PeerMessage,
    PeerMessagePart,
    Peers,
    PeerSender,
    SqlitePeerNetwork,
)
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_harness.plan_mode import PlanModeGuard
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins import peers as peers_module, peers_liveness as liveness_module
from pydantic_ai_pax.builtin_plugins.peers import (
    PeerBackend,
    PeersPlugin,
    PeersSettings,
    default_socket_directory,
    default_sqlite_path,
)
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    ConversationDeleted,
    PluginHost,
    SessionEnd,
    SessionStart,
    Transcript,
    TurnStart,
    load_plugin,
)
from pydantic_ai_pax.runtime.permissions import protected_paths
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from tests._timeouts import READINESS_WAIT_TIMEOUT

BACKENDS: tuple[PeerBackend, ...] = ('sqlite',) if sys.platform == 'win32' else ('sqlite', 'socket')


def _streaming_model(
    respond: Callable[[list[ModelMessage], AgentInfo], Awaitable[ModelResponse]],
) -> FunctionModel:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        response = await respond(messages, info)
        for index, part in enumerate(response.parts):
            if isinstance(part, ToolCallPart):
                yield {
                    index: DeltaToolCall(
                        name=part.tool_name,
                        json_args=part.args_as_json_str(),
                        tool_call_id=part.tool_call_id,
                    )
                }
            else:
                assert isinstance(part, TextPart)
                yield part.content

    return FunctionModel(respond, stream_function=stream)


def _peers_plugin(shell: SessionRuntime[None, str]) -> PeersPlugin[None]:
    entry = next(entry for entry in shell.loader.entries() if entry.name == 'peers')
    assert entry.loaded is not None
    assert isinstance(entry.loaded.plugin, peers_module.PeersPlugin)
    return entry.loaded.plugin


def _peer_messages(shell: SessionRuntime[None, str]) -> list[tuple[str, str]]:
    return [
        (part.sender, part.message.text)
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, PeerMessagePart)
    ]


def _make_shell(
    workspace: Path,
    store_path: Path,
    model: FunctionModel | TestModel,
    *,
    peer_settings: dict[str, JsonValue],
    settings: Settings | None = None,
    headless: bool = False,
    output: StringIO | None = None,
) -> SessionRuntime[None, str]:
    shell = create_shell(
        Agent(model, deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output or StringIO(), width=200),
        settings=settings or Settings(model=None, permissions='full'),
        store=SettingsStore(store_path),
        builtin_plugins=(
            PluginSettings(
                id='peers',
                factory='pydantic_ai_pax.builtin_plugins.peers',
                settings=peer_settings,
            ),
        ),
        project=ProjectSettings(),
        workspace=workspace,
        headless=headless,
        signals=False,
    )
    shell.shown_in(None)
    return shell


def _shared_storage(backend: PeerBackend, tmp_path: Path) -> tuple[Path, TemporaryDirectory[str] | None]:
    if backend == 'sqlite':
        return tmp_path / 'peers-dir' / 'peers.sqlite', None
    # Keep Unix socket directory short under /tmp for macOS sun_path limits.
    temp = TemporaryDirectory(prefix='paxp', dir='/tmp')
    path = Path(temp.name)
    path.chmod(0o700)
    return path, temp


def _wakeable_host(
    directory: Path,
    settings: dict[str, JsonValue],
    *,
    wakes: list[bool],
    accept_messages_setting: list[bool] | None = None,
    permission_mode: str = 'full',
    conversation: Transcript | None = None,
    conversation_id: str = 'conv-1',
    title: str = '',
    can_wake: bool = True,
    idle: Callable[[], bool] | None = None,
) -> PluginHost[None]:
    def wake() -> bool:
        wakes.append(True)
        return True

    def setting(key: str) -> JsonValue:
        if key == 'sessions.accept_messages' and accept_messages_setting is not None:
            return accept_messages_setting[0]
        if key == 'run.permissions':
            return permission_mode
        return None

    return PluginHost(
        name='peers',
        console=Console(file=StringIO()),
        settings=settings,
        conversation=conversation or Transcript(conversation_id=conversation_id, title=title or None),
        directory=lambda: directory,
        wake=wake if can_wake else None,
        can_wake=(lambda: can_wake),
        idle=idle,
        setting=setting,
    )


def _lock_name(address: str) -> str:
    return f'{hashlib.sha256(address.encode("utf-8")).hexdigest()[:32]}.lock'


def test_default_plugins_and_protected_paths_include_peers(monkeypatch: pytest.MonkeyPatch) -> None:
    declaration = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'peers')
    assert declaration.factory == 'pydantic_ai_pax.builtin_plugins.peers'
    assert declaration.enabled is True
    monkeypatch.setenv('XDG_RUNTIME_DIR', '/tmp/pax-rt-test')
    paths = protected_paths()
    assert any(path.endswith('/peers') or path.endswith('\\peers') for path in paths)
    assert any(path.endswith('/pax-peers') or path.endswith('\\pax-peers') for path in paths)


def test_peers_settings_validation_and_menu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    default = PeersSettings()
    assert default.backend == 'sqlite'
    assert default.auto_wake is True
    assert default.accept_messages is True
    assert default.poll_interval_seconds == 1.0
    assert default.max_consecutive_peer_wakes == 5
    assert default.model_dump() == {}
    assert default.resolved_path() == default_sqlite_path()

    custom_db = tmp_path / 'custom.sqlite'
    chosen = PeersSettings(backend='sqlite', handle='alpha', path=str(custom_db), auto_wake=False)
    assert chosen.model_dump() == {
        'backend': 'sqlite',
        'handle': 'alpha',
        'path': str(custom_db),
        'auto_wake': False,
    }
    assert chosen.resolved_path() == custom_db

    for bad_handle, pattern in (
        ('   ', 'must not be empty'),
        ('bad handle', 'whitespace or control'),
        ('bad\x1bhandle', 'whitespace or control'),
        ('bad\x9bhandle', 'whitespace or control'),
        ('bad\u202ehandle', 'whitespace or control'),
        ('bad\u200bhandle', 'whitespace or control'),
        ('a' * 65, 'at most 64'),
    ):
        with pytest.raises(ValueError, match=pattern):
            PeersSettings(handle=bad_handle)
    with pytest.raises(ValueError, match='absolute path'):
        PeersSettings(path='relative/peers.sqlite')

    if sys.platform != 'win32':
        sock_settings = PeersSettings(backend='socket')
        assert sock_settings.resolved_path() == default_socket_directory()
        with pytest.raises(ValueError, match='too long for Unix sockets'):
            PeersSettings(backend='socket', path='/' + 'd' * 95)

        # Fallback precedence ignores relative XDG_RUNTIME_DIR/TMPDIR and falls back cleanly.
        monkeypatch.setenv('XDG_RUNTIME_DIR', 'relative/runtime')
        monkeypatch.setenv('XDG_STATE_HOME', '/tmp/st')
        assert default_socket_directory() == Path('/tmp/st/pydantic-ai-pax/peers/sockets')

        monkeypatch.setenv('XDG_RUNTIME_DIR', '/tmp/rt')
        assert default_socket_directory() == Path('/tmp/rt/pax-peers')

        monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
        monkeypatch.setenv('XDG_STATE_HOME', '/' + 's' * 80)
        monkeypatch.setenv('TMPDIR', 'relative/tmp')
        assert default_socket_directory() == Path('/tmp') / f'pax-peers-{os.getuid()}'

        monkeypatch.setenv('TMPDIR', '/tmp/td')
        assert default_socket_directory() == Path('/tmp/td') / f'pax-peers-{os.getuid()}'

        monkeypatch.setenv('TMPDIR', '/' + 't' * 90)
        assert default_socket_directory() == Path('/tmp') / f'pax-peers-{os.getuid()}'
        monkeypatch.delenv('TMPDIR', raising=False)
        assert default_socket_directory() == Path('/tmp') / f'pax-peers-{os.getuid()}'

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr('pydantic_ai_pax.builtin_plugins.peers.sys.platform', 'win32')
        with pytest.raises(ValueError, match='requires Unix sockets'):
            PeersSettings(backend='socket')

    host: PluginHost[None] = PluginHost(name='peers', console=Console(file=StringIO()), settings={})
    loaded = load_plugin(PeersPlugin, host)
    assert isinstance(loaded.plugin, PeersPlugin)
    menu = loaded.plugin.settings_menu()
    assert menu.source.title == 'Peers settings'
    assert [row.key for row in menu.source.rows()] == ['backend', 'handle', 'path', 'auto_wake', 'accept_messages']
    cmd = loaded.plugin.get_commands()[0]
    assert cmd.complete is not None
    assert list(cmd.complete([])) == ['list', 'name', 'send']
    assert list(cmd.complete(['send', 'target'])) == []


async def test_headless_and_non_wakeable_sessions_stay_inactive(tmp_path: Path) -> None:
    db_path = tmp_path / 'never-created' / 'peers.sqlite'
    shell = _make_shell(
        tmp_path,
        tmp_path / 'store.db',
        TestModel(),
        peer_settings={'backend': 'sqlite', 'path': str(db_path)},
        headless=True,
    )
    await shell.loader.load_all()
    plugin = _peers_plugin(shell)
    assert plugin.get_capabilities() == ()
    assert plugin.network is None and plugin.address is None
    assert not db_path.exists()
    assert await shell.commands.execute_async('/peers') == 'Peers plugin is not active in this session.'
    await shell.close('exit')

    # Non-TTY line mode (headless=False but can_wake=False) also stays inactive.
    line_host = _wakeable_host(
        tmp_path,
        {'backend': 'sqlite', 'path': str(db_path)},
        wakes=[],
        can_wake=False,
    )
    line_plugin = load_plugin(PeersPlugin, line_host).plugin
    assert isinstance(line_plugin, PeersPlugin)
    await line_plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
    assert line_plugin.get_capabilities() == () and line_plugin.network is None and not db_path.exists()


async def test_supplied_agent_with_own_peers_stands_down_builtin_plugin(tmp_path: Path) -> None:
    user_net = InMemoryPeerNetwork()
    await user_net.register('my-own-peer', handle='my-own-peer')
    user_agent = Agent(TestModel(), deps_type=type(None), capabilities=[Peers(user_net, address='user-agent')])
    shell = create_shell(
        user_agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO(), width=200),
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'store.db'),
        builtin_plugins=(
            PluginSettings(
                id='peers',
                factory='pydantic_ai_pax.builtin_plugins.peers',
                settings={'backend': 'sqlite', 'path': str(tmp_path / 'peers.sqlite')},
            ),
        ),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    shell.shown_in(None)
    await shell.loader.load_all()
    entry = next(entry for entry in shell.loader.entries() if entry.name == 'peers')
    assert entry.loaded is None and entry.included_in == 'the agent'
    await shell.close('exit')


async def test_send_message_permission_modes_and_plan_mode(tmp_path: Path) -> None:
    db_path = tmp_path / 'peers.sqlite'
    work = tmp_path / 'agent-dir'
    work.mkdir()

    # Pre-register a recipient peer.
    peer_net = SqlitePeerNetwork(db_path)
    await peer_net.register('target-peer', handle='target')

    async def call_list_then_send(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('list_peers', {}, tool_call_id='tc-list')])
        if len(messages) == 3:
            return ModelResponse(
                parts=[ToolCallPart('send_message', {'to': 'target', 'text': 'run rm'}, tool_call_id='tc-send')]
            )
        return ModelResponse(parts=[TextPart('done')])

    # 1. Outside `full` (read-only and auto), `list_peers` runs freely while `send_message` holds for approval.
    for mode in ('read-only', 'auto'):
        host = _wakeable_host(
            work,
            {'backend': 'sqlite', 'path': str(db_path), 'auto_wake': False},
            wakes=[],
            permission_mode=mode,
            conversation_id=f'caller-{mode}',
        )
        plugin = load_plugin(PeersPlugin, host).plugin
        assert isinstance(plugin, PeersPlugin)
        await plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
        agent = Agent(
            _streaming_model(call_list_then_send),
            deps_type=type(None),
            output_type=[str, DeferredToolRequests],
            capabilities=[Permissions[None](mode), *plugin.get_capabilities()],
        )
        res = await agent.run('notify target', conversation_id=f'caller-{mode}')
        assert isinstance(res.output, DeferredToolRequests)
        assert [c.tool_name for c in res.output.approvals] == ['send_message']
        assert await peer_net.list_pending('target-peer') == []
        await plugin.on_session_end(SessionEnd(reason='exit'))

    # 2. Plan mode also holds `send_message` even when Permissions is `full`.
    plan_host = _wakeable_host(
        work,
        {'backend': 'sqlite', 'path': str(db_path), 'auto_wake': False},
        wakes=[],
        permission_mode='full',
        conversation_id='caller-plan',
    )
    plan_plugin = load_plugin(PeersPlugin, plan_host).plugin
    assert isinstance(plan_plugin, PeersPlugin)
    await plan_plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
    plan_agent = Agent(
        _streaming_model(call_list_then_send),
        deps_type=type(None),
        output_type=[str, DeferredToolRequests],
        capabilities=[Permissions[None]('full'), PlanModeGuard[None](active=True), *plan_plugin.get_capabilities()],
    )
    plan_res = await plan_agent.run('notify target', conversation_id='caller-plan')
    assert isinstance(plan_res.output, DeferredToolRequests)
    assert [c.tool_name for c in plan_res.output.approvals] == ['send_message']
    await plan_plugin.on_session_end(SessionEnd(reason='exit'))

    # 3. Under `full` with plan mode off, `send_message` executes without holding.
    full_host = _wakeable_host(
        work,
        {'backend': 'sqlite', 'path': str(db_path), 'auto_wake': False},
        wakes=[],
        permission_mode='full',
        conversation_id='caller-full',
    )
    full_plugin = load_plugin(PeersPlugin, full_host).plugin
    assert isinstance(full_plugin, PeersPlugin)
    await full_plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
    full_agent = Agent(
        _streaming_model(call_list_then_send),
        deps_type=type(None),
        output_type=[str, DeferredToolRequests],
        capabilities=[Permissions[None]('full'), *full_plugin.get_capabilities()],
    )
    full_res = await full_agent.run('notify target', conversation_id='caller-full')
    assert full_res.output == 'done'
    assert [m.text for m in await peer_net.list_pending('target-peer')] == ['run rm']
    await full_plugin.on_session_end(SessionEnd(reason='exit'))


@pytest.mark.parametrize('backend', BACKENDS)
async def test_two_pax_shells_discover_message_and_auto_wake(tmp_path: Path, backend: PeerBackend) -> None:
    storage, temp_dir = _shared_storage(backend, tmp_path)
    try:
        dir_a = tmp_path / 'backend'
        dir_b = tmp_path / 'frontend'
        dir_a.mkdir()
        dir_b.mkdir()

        a_got_reply = anyio.Event()
        b_sent_reply = anyio.Event()
        a_step = [0]
        b_step = [0]

        async def model_a(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            a_step[0] += 1
            if a_step[0] == 1:
                assert {'list_peers', 'send_message'} <= {t.name for t in info.function_tools}
                return ModelResponse(parts=[ToolCallPart('list_peers', {})])
            if a_step[0] == 2:
                return ModelResponse(parts=[ToolCallPart('send_message', {'to': 'frontend', 'text': 'ready?'})])
            if a_step[0] == 3:
                return ModelResponse(parts=[TextPart('sent to frontend')])
            a_got_reply.set()
            return ModelResponse(parts=[TextPart('heard reply')])

        async def model_b(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            b_step[0] += 1
            if b_step[0] == 1:
                return ModelResponse(parts=[ToolCallPart('send_message', {'to': 'backend', 'text': 'all good'})])
            b_sent_reply.set()
            return ModelResponse(parts=[TextPart('replied to backend')])

        peer_cfg: dict[str, JsonValue] = {'backend': backend, 'path': str(storage), 'poll_interval_seconds': 0.02}
        shell_a = _make_shell(dir_a, tmp_path / 'a.db', _streaming_model(model_a), peer_settings=peer_cfg)
        shell_b = _make_shell(dir_b, tmp_path / 'b.db', _streaming_model(model_b), peer_settings=peer_cfg)
        await shell_a.loader.load_all()
        await shell_b.loader.load_all()

        async def drive() -> None:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                shell_a.send_input('ask frontend')
                await b_sent_reply.wait()
                await a_got_reply.wait()
                shell_a.send_input('/exit')
                shell_b.send_input('/exit')

        async with anyio.create_task_group() as tg:
            tg.start_soon(shell_a.loop)
            tg.start_soon(shell_b.loop)
            tg.start_soon(drive)

        assert _peers_plugin(shell_a).handle == 'backend'
        assert _peers_plugin(shell_b).handle == 'frontend'
        assert _peer_messages(shell_b) == [('backend', 'ready?')]
        assert _peer_messages(shell_a) == [('frontend', 'all good')]

        await shell_a.close('exit')
        await shell_b.close('exit')
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


@pytest.mark.parametrize('backend', BACKENDS)
async def test_handles_commands_target_precedence_and_refusal_sanitization(
    tmp_path: Path, backend: PeerBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage, temp_dir = _shared_storage(backend, tmp_path)
    try:
        shared_dir = tmp_path / 'myapp'
        shared_dir.mkdir()
        peer_cfg: dict[str, JsonValue] = {'backend': backend, 'path': str(storage), 'auto_wake': False}
        # Test 64-byte colliding settings.handle falls back within the 64-byte handle limit.
        max_handle = 'h' * 64
        shell_1 = _make_shell(
            shared_dir, tmp_path / 's1.db', TestModel(), peer_settings={**peer_cfg, 'handle': max_handle}
        )
        shell_2 = _make_shell(
            shared_dir, tmp_path / 's2.db', TestModel(), peer_settings={**peer_cfg, 'handle': max_handle}
        )
        shell_3 = _make_shell(shared_dir, tmp_path / 's3.db', TestModel(), peer_settings=peer_cfg)
        await shell_1.loader.load_all()
        await shell_2.loader.load_all()
        await shell_3.loader.load_all()
        p1, p2, p3 = _peers_plugin(shell_1), _peers_plugin(shell_2), _peers_plugin(shell_3)
        assert p1.handle == max_handle
        assert p2.handle is not None and len(p2.handle.encode('utf-8')) <= 64 and p2.handle != p1.handle
        assert p3.handle == 'myapp'
        assert p1.address is not None and p2.address is not None and p3.address is not None

        # Rename p1 to 'myapp-lead' and verify status segment updates.
        assert shell_1.loader.status_segments()[0]() == ''
        await shell_1.commands.execute_async('/peers name lead')
        assert p1.handle == 'lead'
        assert shell_1.loader.status_segments()[0]() == 'peer:lead'

        # Exact ID beats handle, and handle beats ID prefix (matching `send_message`).
        await p2.on_conversation_changed(ConversationChanged(conversation_id='abcd-id-peer2', title='Two'))
        await p3.on_conversation_changed(ConversationChanged(conversation_id='zzzz-id-peer3', title='Three'))
        await shell_3.commands.execute_async('/peers name abcd')
        sent_handle_wins = await shell_1.commands.execute_async('/peers send abcd handle-wins')
        assert 'Sent to abcd (queued' in sent_handle_wins
        assert p3.network is not None and p2.network is not None
        assert [m.text for m in await p3.network.list_pending('zzzz-id-peer3')] == ['handle-wins']

        # Exact ID wins even if another peer sets its handle to that exact ID.
        await shell_3.commands.execute_async('/peers name abcd-id-peer2')
        assert 'Sent to ' in await shell_1.commands.execute_async('/peers send abcd-id-peer2 exact-id-wins')
        assert [m.text for m in await p2.network.list_pending('abcd-id-peer2')] == ['exact-id-wins']
        await shell_3.commands.execute_async('/peers name abcd')

        # >=4-char prefix and raw apostrophes/quotes/spaces work verbatim without shlex errors.
        assert 'Sent to ' in await shell_1.commands.execute_async('/peers send abcd-i don\'t merge "this"  yet')
        assert [m.text for m in await p2.network.list_pending('abcd-id-peer2')] == [
            'exact-id-wins',
            'don\'t merge "this"  yet',
        ]

        await p2.network.update('abcd-id-peer2', workspace='', accepts_messages=False)
        listing = await shell_1.commands.execute_async('/peers list')
        assert (
            f'backend: {backend}' in listing
            and '2 pending' in listing
            and 'not accepting' in listing
            and "title='Two'" in listing
        )

        with pytest.raises(ValueError, match='already in use'):
            await shell_2.commands.execute_async('/peers name lead')
        with pytest.raises(ValueError, match='Usage: /peers'):
            await shell_1.commands.execute_async('/peers send abcd    ')
        with pytest.raises(ValueError, match='No peer matches'):
            await shell_1.commands.execute_async('/peers send zzz too-short')
        await p2.on_conversation_changed(ConversationChanged(conversation_id='same-pref-111', title='A'))
        await p3.on_conversation_changed(ConversationChanged(conversation_id='same-pref-222', title='B'))
        with pytest.raises(ValueError, match='Several peers match'):
            await shell_1.commands.execute_async('/peers send same-pref ambiguous')
        with pytest.raises(ValueError, match='Usage: /peers'):
            await shell_1.commands.execute_async('/peers bogus')

        # Vanished peer or storage error during list/send raises clean ValueError (not raw LookupError/sqlite3.Error).
        assert p1.network is not None
        orig_ep = p1.network.endpoint

        class _RefusingEndpoint:
            def __init__(self, inner: object) -> None:
                self._inner = inner

            async def list_peers(self) -> object:
                return await self._inner.list_peers()  # type: ignore[attr-defined]

            async def send(self, *args: object, **kwargs: object) -> PeerDelivery:
                return PeerDelivery(message_id='', status='refused', reason='\x1b[31mbad\x07reason', pending=0)

        def _refusing_ep(addr: str) -> _RefusingEndpoint:
            return _RefusingEndpoint(orig_ep(addr))

        monkeypatch.setattr(p1.network, 'endpoint', _refusing_ep)
        refused = await shell_1.commands.execute_async('/peers send abcd blocked')
        assert '\x1b' not in refused and '\x07' not in refused and 'bad' in refused
        monkeypatch.undo()

        class _FailingListEndpoint:
            async def list_peers(self) -> object:
                raise sqlite3.OperationalError('db busy')

        def _failing_list_ep(addr: str) -> _FailingListEndpoint:
            return _FailingListEndpoint()

        monkeypatch.setattr(p1.network, 'endpoint', _failing_list_ep)
        with pytest.raises(ValueError, match='db busy'):
            await shell_1.commands.execute_async('/peers list')
        with pytest.raises(ValueError, match='db busy'):
            await shell_1.commands.execute_async('/peers send abcd msg')
        monkeypatch.undo()

        class _VanishingEndpoint:
            def __init__(self, inner: object) -> None:
                self._inner = inner

            async def list_peers(self) -> object:
                return await self._inner.list_peers()  # type: ignore[attr-defined]

            async def send(self, *args: object, **kwargs: object) -> PeerDelivery:
                raise LookupError('peer vanished')

        def _vanishing_ep(addr: str) -> _VanishingEndpoint:
            return _VanishingEndpoint(orig_ep(addr))

        monkeypatch.setattr(p1.network, 'endpoint', _vanishing_ep)
        with pytest.raises(ValueError, match='peer vanished'):
            await shell_1.commands.execute_async('/peers send abcd gone')
        monkeypatch.undo()

        # A run with a different conversation_id (e.g. background fork or delegated sub-agent) gets no peer tools.
        other_tools: list[str] = []

        def inspect_tools(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            other_tools.extend(t.name for t in info.function_tools)
            return ModelResponse(parts=[TextPart('ok')])

        sub_agent = Agent(FunctionModel(inspect_tools), deps_type=type(None), capabilities=list(p1.get_capabilities()))
        await sub_agent.run('hi', conversation_id='sub-agent-conv')
        assert other_tools == []

        await shell_1.close('exit')
        await shell_2.close('exit')
        await shell_3.close('exit')
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


async def test_sqlite_liveness_permissions_reclaim_retry_and_foreign_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if sys.platform == 'win32':  # pragma: no cover
        pytest.skip('POSIX flock liveness test')

    work = tmp_path / 'proj'
    work.mkdir()

    # 1. Missing parent directories are created 0700 even under umask 002, while an existing 0755
    #    user folder is NOT silently chmodded to 0700, and sticky root-owned /tmp is allowed.
    old_umask = os.umask(0o002)
    try:
        fresh_db = tmp_path / 'fresh-umask' / 'nested' / 'peers.sqlite'
        fresh_host = _wakeable_host(
            work, {'backend': 'sqlite', 'path': str(fresh_db), 'auto_wake': False}, wakes=[], conversation_id='u1'
        )
        fresh_plugin = load_plugin(PeersPlugin, fresh_host).plugin
        assert isinstance(fresh_plugin, PeersPlugin)
        await fresh_plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
        assert stat.S_IMODE(fresh_db.parent.stat().st_mode) == 0o700
        await fresh_plugin.on_session_end(SessionEnd(reason='exit'))
    finally:
        os.umask(old_umask)

    # Pre-existing 0755 user directory keeps its mode untouched instead of being silently chmodded to 0700.
    user_dir = tmp_path / 'user-owned-0755'
    user_dir.mkdir(mode=0o755)
    user_dir.chmod(0o755)
    liveness_check = liveness_module.SqliteLiveness(user_dir / 'peers.sqlite')
    hold = await anyio.to_thread.run_sync(liveness_check.acquire, 'addr-mode-check')
    assert hold is not None
    assert stat.S_IMODE(user_dir.stat().st_mode) == 0o755
    await anyio.to_thread.run_sync(liveness_check.release, 'addr-mode-check', hold[0], hold[1])

    # Symlinked $XDG_STATE_HOME / pax state directory works cleanly with default_sqlite_path().
    real_state = tmp_path / 'real-state'
    real_state.mkdir(mode=0o700)
    sym_state = tmp_path / 'sym-state'
    sym_state.symlink_to(real_state)
    monkeypatch.setenv('XDG_STATE_HOME', str(sym_state))
    from pydantic_ai_pax.paths import pax_dir

    pax_dir.cache_clear()
    try:
        sym_state_plugin = load_plugin(
            PeersPlugin,
            _wakeable_host(work, {'backend': 'sqlite', 'auto_wake': False}, wakes=[], conversation_id='sym-state-1'),
        ).plugin
        assert isinstance(sym_state_plugin, PeersPlugin)
        await sym_state_plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
        assert sym_state_plugin.storage_path.parent == real_state.resolve() / 'pydantic-ai-pax' / 'peers'
        await sym_state_plugin.on_session_end(SessionEnd(reason='exit'))
    finally:
        monkeypatch.undo()
        pax_dir.cache_clear()

    # Sticky root-owned /tmp parent (resolved on macOS where /tmp -> /private/tmp) is accepted.
    tmp_db = Path('/tmp').resolve() / f'pax-peers-sticky-{os.getpid()}-{os.urandom(4).hex()}.sqlite'
    try:
        tmp_host = _wakeable_host(
            work, {'backend': 'sqlite', 'path': str(tmp_db), 'auto_wake': False}, wakes=[], conversation_id='tmp-1'
        )
        tmp_plugin = load_plugin(PeersPlugin, tmp_host).plugin
        assert isinstance(tmp_plugin, PeersPlugin)
        await tmp_plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
        await tmp_plugin.on_session_end(SessionEnd(reason='exit'))
    finally:
        for suffix in ('', '-wal', '-shm'):
            Path(f'{tmp_db}{suffix}').unlink(missing_ok=True)
        live_tmp = tmp_db.parent / f'.{tmp_db.name}.live'
        if live_tmp.exists():
            live_tmp.rmdir()

    # 2. Pre-seed crashed sessions + stale/fresh 0-byte + FIFO + foreign files in the per-DB liveness dir.
    db_path = tmp_path / 'peers' / 'peers.sqlite'
    raw_net = SqlitePeerNetwork(db_path)
    await raw_net.register('dead-1', handle='ghost')
    await raw_net.register('resume-me', handle='taken-handle')
    await raw_net.register('live-other', handle='taken-handle-2')
    await raw_net.deliver(
        sender=PeerSender(id='alice', handle='alice'),
        recipient='dead-1',
        text='kept for dead-1',
        idempotency_key='k-dead',
    )
    await raw_net.deliver(
        sender=PeerSender(id='alice', handle='alice'),
        recipient='resume-me',
        text='waiting after crash',
        idempotency_key='k-resume',
    )
    live_dir = db_path.parent / f'.{db_path.name}.live'
    live_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    live_dir.chmod(0o755)  # Loosened mode on live_dir itself is tightened back to 0700 via fchmod.
    dead_lock = live_dir / _lock_name('dead-1')
    bad_lock = live_dir / ('1' * 32 + '.lock')
    nondict_lock = live_dir / ('2' * 32 + '.lock')
    fresh_empty_lock = live_dir / ('3' * 32 + '.lock')
    stale_empty_lock = live_dir / ('5' * 32 + '.lock')
    fifo_lock = live_dir / ('4' * 32 + '.lock')
    foreign_lock = live_dir / 'terraform.lock'
    dead_lock.write_text(json.dumps({'address': 'dead-1'}))
    bad_lock.write_text('not-json')
    nondict_lock.write_text('[1, 2]')
    fresh_empty_lock.write_text('')
    stale_empty_lock.write_text('')
    os.utime(stale_empty_lock, (1.0, 1.0))  # Old 0-byte orphan gets reaped cleanly.
    os.mkfifo(fifo_lock, 0o600)
    foreign_lock.write_text('do-not-delete')
    # Loosened permissions on an existing lockfile get tightened to 0600 on acquire().
    resume_lock = live_dir / _lock_name('resume-me')
    resume_lock.write_text('')
    resume_lock.chmod(0o644)

    # Resuming 'resume-me' with handle='taken-handle-2' (already taken by 'live-other') reclaims
    # 'resume-me' AND falls through cleanly to a non-colliding fallback handle, preserving unread messages!
    wakes: list[bool] = []
    host = _wakeable_host(
        work,
        {'backend': 'sqlite', 'path': str(db_path), 'handle': 'taken-handle-2', 'auto_wake': True},
        wakes=wakes,
        conversation_id='resume-me',
    )
    plugin = load_plugin(PeersPlugin, host).plugin
    assert isinstance(plugin, PeersPlugin)
    await plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
    assert plugin.address == 'resume-me'
    assert plugin.handle is not None and plugin.handle.startswith('taken-handle-2-')
    assert stat.S_IMODE(resume_lock.stat().st_mode) == 0o600
    assert wakes == [True]
    assert [m.text for m in await raw_net.list_pending('dead-1')] == ['kept for dead-1']
    assert [m.text for m in await raw_net.list_pending('resume-me')] == ['waiting after crash']
    assert (
        not dead_lock.exists() and not bad_lock.exists() and not nondict_lock.exists() and not stale_empty_lock.exists()
    )
    assert fresh_empty_lock.exists() and fifo_lock.exists() and foreign_lock.exists()

    # 3. Independent live session sharing the same conversation_id is REJECTED by flock.
    contender_host = _wakeable_host(
        work, {'backend': 'sqlite', 'path': str(db_path), 'auto_wake': False}, wakes=[], conversation_id='resume-me'
    )
    contender = load_plugin(PeersPlugin, contender_host).plugin
    assert isinstance(contender, PeersPlugin)
    with pytest.raises(UserError, match='already registered'):
        await contender.on_session_start(SessionStart(agent=Agent(TestModel())))

    # 4. Transient sweep lock contention retries and succeeds once the lock clears.
    transient_lock = liveness_module.SqliteLiveness(db_path)
    held = await anyio.to_thread.run_sync(transient_lock.acquire, 'transient-1')
    assert held is not None
    attempts = [0]
    real_acquire = liveness_module.SqliteLiveness.acquire

    def release_on_second(self_lv: liveness_module.SqliteLiveness, addr: str) -> tuple[int, int] | None:
        attempts[0] += 1
        if attempts[0] == 2:
            transient_lock.release('transient-1', held[0], held[1])
        return real_acquire(self_lv, addr)

    monkeypatch.setattr(liveness_module.SqliteLiveness, 'acquire', release_on_second)
    retry_plugin = load_plugin(
        PeersPlugin,
        _wakeable_host(
            work,
            {'backend': 'sqlite', 'path': str(db_path), 'auto_wake': False},
            wakes=[],
            conversation_id='transient-1',
        ),
    ).plugin
    assert isinstance(retry_plugin, PeersPlugin)
    await retry_plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
    assert attempts[0] == 2 and retry_plugin.address == 'transient-1'
    monkeypatch.undo()

    # 5. Failed unregister keeps the lockfile on disk so a subsequent sweep cleans up the ghost peer!
    assert retry_plugin.network is not None

    async def fail_unregister(_addr: str) -> None:
        raise sqlite3.OperationalError('db locked during exit')

    monkeypatch.setattr(retry_plugin.network, 'unregister', fail_unregister)
    await retry_plugin.on_session_end(SessionEnd(reason='exit'))
    monkeypatch.undo()
    transient_lock_file = live_dir / _lock_name('transient-1')
    assert transient_lock_file.exists()
    assert 'transient-1' in [p.id for p in await raw_net.endpoint('obs').list_peers()]

    # Failed unregister during sweep also keeps the lockfile; next sweep unregisters it cleanly!
    other_plugin = load_plugin(
        PeersPlugin,
        _wakeable_host(
            work,
            {'backend': 'sqlite', 'path': str(db_path), 'auto_wake': False},
            wakes=[],
            conversation_id='other-live',
        ),
    ).plugin
    assert isinstance(other_plugin, PeersPlugin)
    await other_plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
    assert not transient_lock_file.exists()
    assert 'transient-1' not in [p.id for p in await raw_net.endpoint('other-live').list_peers()]
    assert 'resume-me' in [p.id for p in await raw_net.endpoint('other-live').list_peers()]

    # Simulate failed unregister inside sweep & conversation switch too.
    ghost2_lock = live_dir / _lock_name('ghost-2')
    await raw_net.register('ghost-2', handle='ghost-2')
    ghost2_lock.write_text(json.dumps({'address': 'ghost-2'}))
    assert other_plugin.network is not None
    monkeypatch.setattr(other_plugin.network, 'unregister', fail_unregister)
    await other_plugin._sweep_dead_sqlite_peers()  # pyright: ignore[reportPrivateUsage]
    assert ghost2_lock.exists()
    await other_plugin.on_conversation_changed(ConversationChanged(conversation_id='other-live-2', title='Two'))
    assert (live_dir / _lock_name('other-live')).exists()
    monkeypatch.undo()
    await other_plugin._sweep_dead_sqlite_peers()  # pyright: ignore[reportPrivateUsage]
    assert not ghost2_lock.exists() and not (live_dir / _lock_name('other-live')).exists()

    # 6. Windows fallback (no fcntl / supported() == False) NEVER hijacks an already registered live peer!
    monkeypatch.setattr(liveness_module.SqliteLiveness, 'supported', staticmethod(lambda: False))
    win_contender = load_plugin(
        PeersPlugin,
        _wakeable_host(
            work, {'backend': 'sqlite', 'path': str(db_path), 'auto_wake': False}, wakes=[], conversation_id='resume-me'
        ),
    ).plugin
    assert isinstance(win_contender, PeersPlugin)
    with pytest.raises(UserError, match='already registered'):
        await win_contender.on_session_start(SessionStart(agent=Agent(TestModel())))
    monkeypatch.undo()

    await other_plugin.on_session_end(SessionEnd(reason='exit'))
    await plugin.on_session_end(SessionEnd(reason='exit'))

    # 7. Symlink/file liveness dirs, symlink parents, and FIFO/symlink lock files are all refused cleanly.
    sym_parent_target = tmp_path / 'sym-target'
    sym_parent_target.mkdir(mode=0o700)
    sym_parent = tmp_path / 'sym-parent'
    sym_parent.symlink_to(sym_parent_target)
    for bad_path, pattern in (
        (sym_parent / 'peers.sqlite', 'Refusing symlink'),
        (sym_parent / 'sub' / 'peers.sqlite', 'Refusing symlink'),
    ):
        bad_p = load_plugin(
            PeersPlugin,
            _wakeable_host(work, {'backend': 'sqlite', 'path': str(bad_path)}, wakes=[], conversation_id='sp'),
        ).plugin
        assert isinstance(bad_p, PeersPlugin)
        with pytest.raises(UserError, match=pattern):
            await bad_p.on_session_start(SessionStart(agent=Agent(TestModel())))

    file_parent = tmp_path / 'file-parent'
    file_parent.write_text('not-a-dir')
    fp_plugin = load_plugin(
        PeersPlugin,
        _wakeable_host(
            work, {'backend': 'sqlite', 'path': str(file_parent / 'peers.sqlite')}, wakes=[], conversation_id='fp'
        ),
    ).plugin
    assert isinstance(fp_plugin, PeersPlugin)
    with pytest.raises(UserError, match='not a directory'):
        await fp_plugin.on_session_start(SessionStart(agent=Agent(TestModel())))

    sym_db = tmp_path / 'sym' / 'peers.sqlite'
    sym_db.parent.mkdir(mode=0o700)
    (sym_db.parent / f'.{sym_db.name}.live').symlink_to(tmp_path)
    sym_plugin = load_plugin(
        PeersPlugin,
        _wakeable_host(work, {'backend': 'sqlite', 'path': str(sym_db)}, wakes=[], conversation_id='s1'),
    ).plugin
    assert isinstance(sym_plugin, PeersPlugin)
    with pytest.raises(UserError, match='Refusing invalid liveness directory'):
        await sym_plugin.on_session_start(SessionStart(agent=Agent(TestModel())))

    file_db = tmp_path / 'notdir' / 'peers.sqlite'
    file_db.parent.mkdir(mode=0o700)
    (file_db.parent / f'.{file_db.name}.live').write_text('file')
    file_plugin = load_plugin(
        PeersPlugin,
        _wakeable_host(work, {'backend': 'sqlite', 'path': str(file_db)}, wakes=[], conversation_id='s2'),
    ).plugin
    assert isinstance(file_plugin, PeersPlugin)
    with pytest.raises(UserError, match='Refusing invalid liveness directory'):
        await file_plugin.on_session_start(SessionStart(agent=Agent(TestModel())))

    fifo_db = tmp_path / 'fifolock' / 'peers.sqlite'
    fifo_db.parent.mkdir(mode=0o700)
    fifo_live = fifo_db.parent / f'.{fifo_db.name}.live'
    fifo_live.mkdir(mode=0o700)
    os.mkfifo(fifo_live / _lock_name('fifo-addr'), 0o600)
    (fifo_live / _lock_name('sym-addr')).symlink_to(tmp_path)
    for addr, pat in (('fifo-addr', 'non-regular'), ('sym-addr', 'Refusing invalid liveness lock file')):
        lv = liveness_module.SqliteLiveness(fifo_db)
        with pytest.raises(UserError, match=pat):
            await anyio.to_thread.run_sync(lv.acquire, addr)


@pytest.mark.parametrize('backend', BACKENDS)
async def test_idle_reload_and_mid_turn_reload_preserve_state_and_wakes(tmp_path: Path, backend: PeerBackend) -> None:
    storage, temp_dir = _shared_storage(backend, tmp_path)
    try:
        work = tmp_path / 'repo'
        work.mkdir()

        # 1. REAL shell: `/plugins reload peers` typed at an idle prompt MUST keep `_active_runs == 0`
        #    so auto-wake continues working immediately afterwards!
        woke = anyio.Event()

        async def woke_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            woke.set()
            return ModelResponse(parts=[TextPart('woke up')])

        shell = _make_shell(
            work,
            tmp_path / 'idle-reload.db',
            _streaming_model(woke_model),
            peer_settings={'backend': backend, 'path': str(storage), 'poll_interval_seconds': 0.02},
        )
        reloaded_event = anyio.Event()
        real_execute_async = shell.commands.execute_async

        async def track_reload(text: str) -> str:
            result = await real_execute_async(text)
            if text.strip() == '/plugins reload peers':
                reloaded_event.set()
            return result

        shell.commands.execute_async = track_reload
        # Queue a prompt before load_all too (regression: host.idle is False while input is queued).
        shell.send_input('/plugins reload peers')
        await shell.loader.load_all()
        assert _peers_plugin(shell)._active_runs == 0  # pyright: ignore[reportPrivateUsage]

        async def drive_idle_reload() -> None:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await reloaded_event.wait()
                await anyio.wait_all_tasks_blocked()
                plugin_after = _peers_plugin(shell)
                assert plugin_after._active_runs == 0  # pyright: ignore[reportPrivateUsage]
                assert plugin_after.network is not None and plugin_after.address is not None
                await plugin_after.network.deliver(
                    sender=PeerSender(id='alice', handle='alice'),
                    recipient=plugin_after.address,
                    text='wake-after-idle-reload',
                    idempotency_key='k-idle-reload',
                )
                await woke.wait()
                shell.send_input('/exit')

        async with anyio.create_task_group() as tg:
            tg.start_soon(shell.loop)
            tg.start_soon(drive_idle_reload)

        assert _peer_messages(shell) == [('alice', 'wake-after-idle-reload')]
        await shell.close('exit')

        # 2. Mid-turn `importlib.reload`: adopts open network, preserves `_active_runs`, wake cap,
        #    and `_wake_after_run`, honors changed `settings.handle`, and defers old teardown on path switch.
        shared_conv = Transcript(conversation_id='conv-reload')
        wakes: list[bool] = []
        cfg: dict[str, JsonValue] = {'backend': backend, 'path': str(storage), 'auto_wake': True}
        host_1 = _wakeable_host(work, cfg, wakes=wakes, conversation=shared_conv)
        p1 = load_plugin(PeersPlugin, host_1).plugin
        assert isinstance(p1, PeersPlugin)
        await p1.on_session_start(SessionStart(agent=Agent(TestModel())))
        await p1.get_commands()[0].handler(['name lead'])  # type: ignore[misc]
        assert p1.handle == 'lead'

        assert p1.network is not None
        await p1.network.deliver(
            sender=PeerSender(id='alice', handle='alice'),
            recipient='conv-reload',
            text='keep-across-reload',
            idempotency_key='k-rel',
        )
        await p1._on_run_start('conv-reload')  # pyright: ignore[reportPrivateUsage]
        p1._consecutive_peer_wakes = 2  # pyright: ignore[reportPrivateUsage]
        p1._wake_after_run = True  # pyright: ignore[reportPrivateUsage]
        original_network = p1.network
        wakes.clear()

        # First adopt with unchanged settings (preserves custom handle 'lead'), then adopt with a new handle.
        reloaded_mod = importlib.reload(peers_module)
        host_2a = _wakeable_host(work, cfg, wakes=wakes, conversation=shared_conv)
        p2a = cast('PeersPlugin[None]', load_plugin(reloaded_mod.PeersPlugin, host_2a).plugin)
        await p2a.on_session_start(SessionStart(agent=Agent(TestModel())))
        assert p2a.network is original_network and p2a.handle == 'lead'

        cfg_renamed: dict[str, JsonValue] = {**cfg, 'handle': 'renamed-lead'}
        host_2 = _wakeable_host(work, cfg_renamed, wakes=wakes, conversation=shared_conv)
        p2 = cast('PeersPlugin[None]', load_plugin(reloaded_mod.PeersPlugin, host_2).plugin)
        await p2.on_session_start(SessionStart(agent=Agent(TestModel())))

        assert p2.network is original_network
        assert p2.handle == 'renamed-lead'
        assert p2._active_runs == 1  # pyright: ignore[reportPrivateUsage]
        assert p2._consecutive_peer_wakes == 2  # pyright: ignore[reportPrivateUsage]
        assert p2._wake_after_run is True  # pyright: ignore[reportPrivateUsage]
        assert wakes == []
        assert [m.text for m in await original_network.list_pending('conv-reload')] == ['keep-across-reload']

        # Deferred `p1.on_session_end` is a clean no-op and does NOT close or unregister p2!
        await p1.on_session_end(SessionEnd(reason='exit'))
        assert p2.network is original_network

        # Switching to a different path mid-turn leaves `p2.network` open for the in-flight run until `p2.on_session_end`!
        other_db = tmp_path / f'other-{backend}.sqlite'
        other_net = SqlitePeerNetwork(other_db)
        await other_net.register('taken-by-other', handle='renamed-lead')  # Forces handle collision fallback!
        cfg_other: dict[str, JsonValue] = {'backend': 'sqlite', 'path': str(other_db), 'auto_wake': False}
        host_3 = _wakeable_host(work, cfg_other, wakes=[], conversation=shared_conv)
        p3 = cast('PeersPlugin[None]', load_plugin(reloaded_mod.PeersPlugin, host_3).plugin)
        await p3.on_session_start(SessionStart(agent=Agent(TestModel())))
        assert p3.network is not original_network
        assert p3.handle is not None and p3.handle.startswith('renamed-lead-')
        # `p2.network` is still alive while `p2`'s in-flight run finishes!
        assert p2.network is original_network and p2.network is not None
        assert [m.text for m in await p2.network.list_pending('conv-reload')] == ['keep-across-reload']
        await p2._on_run_end('conv-reload', succeeded=True)  # pyright: ignore[reportPrivateUsage]
        await p2.on_session_end(SessionEnd(reason='exit'))
        assert p2.network is None

        # Switching paths while idle (`_active_runs == 0`) tears down the previous owner immediately.
        cfg_idle_switch: dict[str, JsonValue] = {
            'backend': 'sqlite',
            'path': str(tmp_path / f'idle-switch-{backend}.sqlite'),
            'auto_wake': False,
        }
        host_4 = _wakeable_host(work, cfg_idle_switch, wakes=[], conversation=shared_conv)
        p4 = cast('PeersPlugin[None]', load_plugin(reloaded_mod.PeersPlugin, host_4).plugin)
        await p4.on_session_start(SessionStart(agent=Agent(TestModel())))
        assert p3.network is None
        await p3.on_session_end(SessionEnd(reason='exit'))
        await p4.on_session_end(SessionEnd(reason='exit'))
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


@pytest.mark.parametrize('backend', BACKENDS)
async def test_sessions_accept_messages_enforced_live_while_idle_and_mid_run(
    tmp_path: Path, backend: PeerBackend
) -> None:
    storage, temp_dir = _shared_storage(backend, tmp_path)
    try:
        work = tmp_path / 'svc'
        work.mkdir()
        wakes: list[bool] = []
        accept_setting = [True]
        # Deliberately test auto_wake=False on sqlite to prove watcher STILL syncs accept_messages live!
        cfg: dict[str, JsonValue] = {
            'backend': backend,
            'path': str(storage),
            'auto_wake': backend == 'socket',
            'poll_interval_seconds': 0.02,
        }
        recv_host = _wakeable_host(
            work, cfg, wakes=wakes, accept_messages_setting=accept_setting, conversation_id='receiver'
        )
        send_host = _wakeable_host(
            work, {'backend': backend, 'path': str(storage), 'auto_wake': False}, wakes=[], conversation_id='sender'
        )
        receiver = load_plugin(PeersPlugin, recv_host).plugin
        sender = load_plugin(PeersPlugin, send_host).plugin
        assert isinstance(receiver, PeersPlugin) and isinstance(sender, PeersPlugin)
        await receiver.on_session_start(SessionStart(agent=Agent(TestModel())))
        await sender.on_session_start(SessionStart(agent=Agent(TestModel())))
        assert sender.network is not None and receiver.network is not None

        # Queue one message while enabled.
        d1 = await sender.network.endpoint('sender').send('receiver', 'before-off', idempotency_key='k1')
        assert d1.status == 'queued'

        # Toggle `/set sessions.accept_messages false` while IDLE!
        accept_setting[0] = False
        await receiver._watcher_tick()  # pyright: ignore[reportPrivateUsage]
        refused = await sender.network.endpoint('sender').send('receiver', 'while-off', idempotency_key='k2')
        assert refused.status == 'refused'
        # Both SQLite AND socket report accepts_messages=False live in list_peers()!
        (listed_recv,) = await sender.network.endpoint('sender').list_peers()
        assert listed_recv.accepts_messages is False

        # Even the previously queued message is NOT delivered into a model run while sessions.accept_messages=False!
        # Meanwhile `list_peers` and `send_message` still work through `_GatedPeerNetwork`.
        step = [0]

        async def send_only_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step[0] += 1
            if step[0] == 1:
                return ModelResponse(parts=[ToolCallPart('list_peers', {}, tool_call_id='tc-lp')])
            if step[0] == 2:
                return ModelResponse(
                    parts=[ToolCallPart('send_message', {'to': 'sender', 'text': 'reply-only'}, tool_call_id='tc-sm')]
                )
            return ModelResponse(parts=[TextPart('ok')])

        def _extract_peer_texts(messages: list[ModelMessage]) -> list[str]:
            return [
                part.message.text
                for msg in messages
                if isinstance(msg, ModelRequest)
                for part in msg.parts
                if isinstance(part, PeerMessagePart)
            ]

        agent = Agent(
            _streaming_model(send_only_model), deps_type=type(None), capabilities=list(receiver.get_capabilities())
        )
        res_off = await agent.run('hello', conversation_id='receiver')
        assert _extract_peer_texts(res_off.all_messages()) == []
        assert [m.text for m in await sender.network.list_pending('sender')] == ['reply-only']

        # Re-enabling while idle wakes cleanly for the previously queued message on socket (auto_wake=True)!
        wakes.clear()
        accept_setting[0] = True
        await receiver._watcher_tick()  # pyright: ignore[reportPrivateUsage]
        if backend == 'socket':
            assert wakes == [True]

        # Mid-run toggle: turn off sessions.accept_messages AFTER first model step and deliver a new message;
        # the second request inside the SAME run MUST NOT pull the new message!
        mid_step = [0]

        async def mid_run_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            mid_step[0] += 1
            if mid_step[0] == 1:
                # Toggle off mid-run and deliver a new message directly into the receiver's mailbox.
                accept_setting[0] = False
                assert receiver.network is not None
                await receiver.network.deliver(
                    sender=PeerSender(id='sender', handle='sender'),
                    recipient='receiver',
                    text='arrived-after-mid-run-off',
                    idempotency_key='k-mid-off',
                )
                await receiver._watcher_tick()  # pyright: ignore[reportPrivateUsage]
                return ModelResponse(parts=[ToolCallPart('list_peers', {}, tool_call_id='tc-mid')])
            return ModelResponse(parts=[TextPart('done mid-run')])

        mid_agent = Agent(
            _streaming_model(mid_run_model), deps_type=type(None), capabilities=list(receiver.get_capabilities())
        )
        res_mid = await mid_agent.run('start enabled', conversation_id='receiver')
        assert _extract_peer_texts(res_mid.all_messages()) == ['before-off']
        assert [m.text for m in await receiver.network.list_pending('receiver')] == ['arrived-after-mid-run-off']

        await sender.on_session_end(SessionEnd(reason='exit'))
        await receiver.on_session_end(SessionEnd(reason='exit'))
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


async def test_consecutive_wake_cap_run_depth_and_late_socket_messages(tmp_path: Path) -> None:
    if sys.platform == 'win32':  # pragma: no cover
        pytest.skip('Unix socket late-message test')
    storage, temp_dir = _shared_storage('socket', tmp_path)
    try:
        work = tmp_path / 'svc'
        work.mkdir()
        wakes: list[bool] = []
        cfg: dict[str, JsonValue] = {
            'backend': 'socket',
            'path': str(storage),
            'auto_wake': True,
            'max_consecutive_peer_wakes': 2,
        }
        host = _wakeable_host(work, cfg, wakes=wakes, conversation_id='receiver')
        sender_host = _wakeable_host(
            work, {'backend': 'socket', 'path': str(storage), 'auto_wake': False}, wakes=[], conversation_id='sender'
        )
        receiver = load_plugin(PeersPlugin, host).plugin
        sender = load_plugin(PeersPlugin, sender_host).plugin
        assert isinstance(receiver, PeersPlugin) and isinstance(sender, PeersPlugin)

        await receiver.on_session_start(SessionStart(agent=Agent(TestModel())))
        await sender.on_session_start(SessionStart(agent=Agent(TestModel())))
        assert sender.network is not None and receiver.network is not None
        ep_sender = sender.network.endpoint('sender')

        # Nested foreground runs stay active until outer `_on_run_end`; failed runs do NOT mark messages seen!
        await receiver._on_run_start('receiver')  # pyright: ignore[reportPrivateUsage]
        await receiver._on_run_start('receiver')  # pyright: ignore[reportPrivateUsage]
        assert (await ep_sender.send('receiver', 'during-turn', idempotency_key='k1')).status == 'queued'
        assert wakes == []
        await receiver._on_run_end('receiver', succeeded=False)  # pyright: ignore[reportPrivateUsage]
        assert wakes == []
        await receiver._on_run_end('receiver', succeeded=False)  # pyright: ignore[reportPrivateUsage]
        assert wakes == []
        # Because the failed run did not mark 'during-turn' as seen, a later refresh still wakes!
        await receiver._refresh_counts(wake_if_new=True)  # pyright: ignore[reportPrivateUsage]
        assert len(wakes) == 1

        # Burst of messages before the woken turn starts only consumes 1 wake credit, not 2!
        assert (await ep_sender.send('receiver', 'burst-1', idempotency_key='kb1')).status == 'queued'
        assert (await ep_sender.send('receiver', 'burst-2', idempotency_key='kb2')).status == 'queued'
        assert receiver._consecutive_peer_wakes == 1  # pyright: ignore[reportPrivateUsage]
        await receiver._on_run_start('receiver')  # pyright: ignore[reportPrivateUsage]
        await receiver._on_run_end('receiver', succeeded=True)  # pyright: ignore[reportPrivateUsage]

        # Second automated wake hits max_consecutive_peer_wakes=2; third is capped until user turn resets counter.
        assert (await ep_sender.send('receiver', 'idle-2', idempotency_key='k2')).status == 'queued'
        assert receiver._consecutive_peer_wakes == 2  # pyright: ignore[reportPrivateUsage]
        await receiver._on_run_start('receiver')  # pyright: ignore[reportPrivateUsage]
        await receiver._on_run_end('receiver', succeeded=True)  # pyright: ignore[reportPrivateUsage]
        wakes_at_cap = len(wakes)
        assert (await ep_sender.send('receiver', 'idle-3', idempotency_key='k3')).status == 'queued'
        assert len(wakes) == wakes_at_cap

        await receiver.on_turn_start(TurnStart(text='', automated=True))
        await receiver._on_run_start('receiver')  # pyright: ignore[reportPrivateUsage]
        await receiver._on_run_end('receiver', succeeded=True)  # pyright: ignore[reportPrivateUsage]
        assert len(wakes) == wakes_at_cap

        await receiver.on_turn_start(TurnStart(text='hi', automated=False))
        assert (await ep_sender.send('receiver', 'idle-4', idempotency_key='k4')).status == 'queued'
        assert len(wakes) == wakes_at_cap + 1

        # Message arriving while accept_messages=False is NOT marked seen and does not wake.
        no_msg_host = _wakeable_host(
            work,
            {'backend': 'socket', 'path': str(storage), 'accept_messages': False},
            wakes=[],
            conversation_id='s-no',
        )
        no_msg = load_plugin(PeersPlugin, no_msg_host).plugin
        assert isinstance(no_msg, PeersPlugin)
        await no_msg.on_session_start(SessionStart(agent=Agent(TestModel())))
        assert (await ep_sender.send('s-no', 'nope', idempotency_key='k-no')).status == 'refused'
        assert no_msg.network is not None
        await no_msg.network.deliver(
            sender=PeerSender(id='host', handle='host'),
            recipient='s-no',
            text='held-while-disabled',
            idempotency_key='k-held',
        )
        assert no_msg._seen_pending_ids == set()  # pyright: ignore[reportPrivateUsage]
        await no_msg.on_session_end(SessionEnd(reason='exit'))

        # If host.wake() returns False, consecutive wake counter does not advance.
        wake_results = [False, True]
        calls = [0]

        def toggling_wake() -> bool:
            idx = min(calls[0], len(wake_results) - 1)
            calls[0] += 1
            return wake_results[idx]

        held_host: PluginHost[None] = PluginHost(
            name='peers',
            console=Console(file=StringIO()),
            settings={'backend': 'socket', 'path': str(storage), 'auto_wake': True, 'max_consecutive_peer_wakes': 1},
            conversation=Transcript(conversation_id='held-peer'),
            directory=lambda: work,
            wake=toggling_wake,
            can_wake=lambda: True,
        )
        held = load_plugin(PeersPlugin, held_host).plugin
        assert isinstance(held, PeersPlugin)
        await held.on_session_start(SessionStart(agent=Agent(TestModel())))
        assert (await ep_sender.send('held-peer', 'm1', idempotency_key='q1')).status == 'queued'
        assert (await ep_sender.send('held-peer', 'm2', idempotency_key='q2')).status == 'queued'
        await held._on_run_start('held-peer')  # pyright: ignore[reportPrivateUsage]
        await held._on_run_end('held-peer', succeeded=True)  # pyright: ignore[reportPrivateUsage]
        assert (await ep_sender.send('held-peer', 'm3', idempotency_key='q3')).status == 'queued'
        assert calls[0] == 2  # False didn't consume the 1-wake budget; True did; after run, 3rd was capped!
        await held.on_session_end(SessionEnd(reason='exit'))

        await sender.on_session_end(SessionEnd(reason='exit'))
        await receiver.on_session_end(SessionEnd(reason='exit'))
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


async def test_sqlite_switch_delete_multibyte_truncation_and_db_error_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / 'peers' / 'peers.sqlite'
    # Deeply nested directory (>200 bytes) + multi-byte UTF-8 title (>160 bytes) truncate safely.
    deep_work = tmp_path / ('a' * 70) / ('b' * 70) / ('c' * 70)
    deep_work.mkdir(parents=True)
    long_title = '語' * 100  # 300 UTF-8 bytes

    wakes: list[bool] = []
    host = _wakeable_host(
        deep_work,
        {'backend': 'sqlite', 'path': str(db_path), 'auto_wake': True, 'poll_interval_seconds': 0.02},
        wakes=wakes,
        conversation_id='conv-1',
        title=long_title,
    )
    plugin = load_plugin(PeersPlugin, host).plugin
    assert isinstance(plugin, PeersPlugin)

    # Inactive hooks are safe no-ops before SessionStart.
    await plugin.on_conversation_changed(ConversationChanged(conversation_id='c0', title='t0'))
    await plugin.on_conversation_deleted(ConversationDeleted(conversation_id='c0'))
    await plugin.on_turn_start(TurnStart(text='early'))
    assert plugin.get_status_segments()[0]() == ''

    await plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
    await plugin.on_session_start(SessionStart(agent=Agent(TestModel())))  # idempotent
    assert plugin.network is not None and plugin.address == 'conv-1'

    # Verify stored workspace & title were truncated cleanly within byte budgets.
    observer_net = SqlitePeerNetwork(db_path)
    (info,) = await observer_net.endpoint('obs').list_peers()
    assert len(info.workspace.encode('utf-8')) <= 200
    assert len(info.title.encode('utf-8')) <= 160 and info.title.startswith('語')

    # Unread message survives switch to conv-2 and wakes automatically on switch back.
    await plugin.network.deliver(
        sender=PeerSender(id='other', handle='other'),
        recipient='conv-1',
        text='waiting for conv-1',
        idempotency_key='k1',
    )
    await plugin.on_conversation_changed(ConversationChanged(conversation_id='conv-2', title='Second'))
    assert plugin.address == 'conv-2'
    assert [m.text for m in await plugin.network.list_pending('conv-1')] == ['waiting for conv-1']
    await plugin.on_conversation_changed(ConversationChanged(conversation_id='conv-2', title='Second Renamed'))
    listing = await plugin.get_commands()[0].handler(['list'])  # type: ignore[misc]
    assert 'No other peer sessions online.' in listing

    wakes.clear()
    await plugin.on_conversation_changed(ConversationChanged(conversation_id='conv-1', title='First'))
    assert plugin.address == 'conv-1' and wakes == [True]
    assert '(1 unread)' in str(plugin.get_status_segments()[0]())

    await plugin.on_conversation_deleted(ConversationDeleted(conversation_id='conv-2'))
    assert '(1 unread)' in str(plugin.get_status_segments()[0]())
    await plugin.on_conversation_deleted(ConversationDeleted(conversation_id='conv-1'))
    assert await plugin.network.list_pending('conv-1') == []
    assert plugin.get_status_segments()[0]() == ''

    # Transient sqlite3.OperationalError does NOT crash runs or lose future watcher wakes!
    async def fail_db(*args: object, **kwargs: object) -> object:
        raise sqlite3.OperationalError('database is locked')

    await plugin.network.deliver(
        sender=PeerSender(id='other', handle='other'),
        recipient='conv-1',
        text='arrived-during-lock',
        idempotency_key='k-lock',
    )
    monkeypatch.setattr(plugin.network, 'update', fail_db)
    monkeypatch.setattr(plugin.network, 'list_pending', fail_db)
    await plugin._on_run_start('conv-1')  # pyright: ignore[reportPrivateUsage]
    await plugin._on_run_end('conv-1', succeeded=True)  # pyright: ignore[reportPrivateUsage]
    wakes.clear()
    await plugin._watcher_tick()  # pyright: ignore[reportPrivateUsage]
    assert wakes == []
    monkeypatch.undo()

    # Once DB unlocks, next poll retries (stamp was NOT falsely advanced!) and wakes!
    await plugin._watcher_tick()  # pyright: ignore[reportPrivateUsage]
    assert wakes == [True]

    # Failed conversation switch clears address & status segment, and subsequent switch recovers cleanly.
    async def fail_register(*args: object, **kwargs: object) -> object:
        raise UserError('Peer directory is invalid.')

    monkeypatch.setattr(plugin.network, 'register', fail_register)
    with pytest.raises(UserError, match='directory is invalid'):
        await plugin.on_conversation_changed(ConversationChanged(conversation_id='conv-3', title='Fail'))
    assert plugin.address is None and plugin.get_status_segments()[0]() == ''
    monkeypatch.undo()

    await plugin.on_conversation_changed(ConversationChanged(conversation_id='conv-4', title='Recovered'))
    assert plugin.address == 'conv-4'

    await plugin.on_session_end(SessionEnd(reason='exit'))
    assert plugin.network is None and plugin.address is None and plugin.handle is None


async def test_socket_startup_error_and_anyio_cancel_scope_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if sys.platform == 'win32':  # pragma: no cover
        pytest.skip('Unix sockets only')
    with TemporaryDirectory(prefix='paxb', dir='/tmp') as name:
        bad_dir = Path(name)
        bad_dir.chmod(0o755)
        shell = _make_shell(
            tmp_path,
            tmp_path / 'store.db',
            TestModel(),
            peer_settings={'backend': 'socket', 'path': str(bad_dir)},
        )
        await shell.loader.load_all()
        entry = next(entry for entry in shell.loader.entries() if entry.name == 'peers')
        assert entry.loaded is None and entry.error is not None and '0700' in entry.error
        await shell.close('exit')

    # Level-triggered AnyIO CancelScope cancellation during startup cleans up socket runner cleanly!
    with TemporaryDirectory(prefix='paxc', dir='/tmp') as name:
        ok_dir = Path(name)
        ok_dir.chmod(0o700)
        host = _wakeable_host(
            tmp_path, {'backend': 'socket', 'path': str(ok_dir)}, wakes=[], conversation_id='cancel-conv'
        )
        plugin = load_plugin(PeersPlugin, host).plugin
        assert isinstance(plugin, PeersPlugin)

        entered = anyio.Event()
        block = anyio.Event()

        async def slow_enter(self: object) -> object:
            entered.set()
            await block.wait()
            return self  # pragma: no cover

        monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.peers.LocalSocketPeerNetwork.__aenter__', slow_enter)
        with anyio.CancelScope() as scope:

            async def trigger_cancel() -> None:
                await entered.wait()
                scope.cancel()
                block.set()

            async with anyio.create_task_group() as tg:
                tg.start_soon(trigger_cancel)
                await plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
        monkeypatch.undo()
        assert scope.cancelled_caught and plugin.network is None

    # Registration failure after socket network started cleans up cleanly too.
    with TemporaryDirectory(prefix='paxf', dir='/tmp') as name:
        ok_dir = Path(name)
        ok_dir.chmod(0o700)
        host = _wakeable_host(tmp_path, {'backend': 'socket', 'path': str(ok_dir)}, wakes=[], conversation_id='   ')
        plugin = load_plugin(PeersPlugin, host).plugin
        assert isinstance(plugin, PeersPlugin)
        with pytest.raises(UserError, match='empty'):
            await plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
        assert plugin.network is None and plugin.address is None


@pytest.mark.subprocess(
    reason='exercises real cross-process Pax PeersPlugin discovery and messaging on SQLite and Unix sockets'
)
@pytest.mark.parametrize('backend', BACKENDS)
async def test_cross_process_pax_peers_plugin_exchange(tmp_path: Path, backend: PeerBackend) -> None:
    storage, temp_dir = _shared_storage(backend, tmp_path)
    try:
        work_a = tmp_path / 'alpha'
        work_b = tmp_path / 'beta'
        work_a.mkdir()
        work_b.mkdir()
        received = anyio.Event()

        async def model_a(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            received.set()
            return ModelResponse(parts=[TextPart('got cross-process msg')])

        peer_cfg: dict[str, JsonValue] = {'backend': backend, 'path': str(storage), 'poll_interval_seconds': 0.02}
        shell_a = _make_shell(work_a, tmp_path / 'a.db', _streaming_model(model_a), peer_settings=peer_cfg)
        await shell_a.loader.load_all()

        child_script = f"""
import asyncio
from io import StringIO
from pathlib import Path
from rich.console import Console
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.session_runtime import create_shell

async def main():
    shell = create_shell(
        Agent(TestModel(), deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO(), width=200),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(Path({str(tmp_path / 'b.db')!r})),
        builtin_plugins=(PluginSettings(
            id='peers',
            factory='pydantic_ai_pax.builtin_plugins.peers',
            settings={repr({'backend': backend, 'path': str(storage), 'auto_wake': False})},
        ),),
        project=ProjectSettings(),
        workspace=Path({str(work_b)!r}),
        signals=False,
    )
    shell.shown_in(None)
    await shell.loader.load_all()
    out = await shell.commands.execute_async('/peers send alpha hello-from-child-process')
    assert 'Sent to alpha' in out, out
    await shell.close('exit')

asyncio.run(main())
"""

        async def drive() -> None:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                assert _peers_plugin(shell_a).handle == 'alpha'
                proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    '-c',
                    child_script,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                stdout, stderr = await proc.communicate()
                assert proc.returncode == 0, (stdout.decode(), stderr.decode())
                await received.wait()
                shell_a.send_input('/exit')

        async with anyio.create_task_group() as tg:
            tg.start_soon(shell_a.loop)
            tg.start_soon(drive)

        assert _peer_messages(shell_a) == [('beta', 'hello-from-child-process')]
        await shell_a.close('exit')
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


async def test_peers_helper_and_callback_edge_cases(tmp_path: Path) -> None:
    assert peers_module._truncate_utf8('abc', 0) == ''  # pyright: ignore[reportPrivateUsage]
    proxy = peers_module._CallbackProxy(owner=None)  # pyright: ignore[reportPrivateUsage]
    sample_msg = PeerMessage(
        id='msg-1',
        sender=PeerSender(id='s1', handle='s1'),
        recipient='r1',
        text='hi',
        sent_at=datetime.now(UTC),
    )
    assert proxy.accepts_messages() is False
    assert proxy.allow_send('a', 'b') is True
    proxy.on_message('r1', sample_msg)
    await proxy.on_run_start('r1')
    await proxy.on_run_end('r1', succeeded=True)

    line = peers_module.PeersPlugin._format_peer_line(  # pyright: ignore[reportPrivateUsage]
        PeerInfo(id='peer-12345678', handle='bare', status='idle', title='', workspace='')
    )
    assert line == '- bare (peer-123): idle'

    work = tmp_path / 'alpha'
    work.mkdir()
    unstarted = load_plugin(
        PeersPlugin, _wakeable_host(work, {'backend': 'sqlite', 'path': str(tmp_path / 'u.sqlite')}, wakes=[])
    ).plugin
    assert isinstance(unstarted, PeersPlugin)
    assert await unstarted._refresh_counts(wake_if_new=True) is False  # pyright: ignore[reportPrivateUsage]
    shell = _make_shell(
        work,
        tmp_path / 'store.db',
        TestModel(),
        peer_settings={'backend': 'sqlite', 'path': str(tmp_path / 'peers.sqlite'), 'auto_wake': False},
    )
    await shell.loader.load_all()
    try:
        plugin = _peers_plugin(shell)
        assert plugin.address is not None
        plugin._on_socket_message('other-address', sample_msg)  # pyright: ignore[reportPrivateUsage]
        assert plugin._pending_count == 0  # pyright: ignore[reportPrivateUsage]

        dup_msg = PeerMessage(
            id='msg-dup',
            sender=PeerSender(id='s1', handle='s1'),
            recipient=plugin.address,
            text='hi',
            sent_at=datetime.now(UTC),
        )
        plugin._on_socket_message(plugin.address, dup_msg)  # pyright: ignore[reportPrivateUsage]
        plugin._on_socket_message(plugin.address, dup_msg)  # pyright: ignore[reportPrivateUsage]
        assert plugin._pending_count == 1  # pyright: ignore[reportPrivateUsage]
    finally:
        await shell.close('exit')
