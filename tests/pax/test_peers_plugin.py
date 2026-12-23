"""Tests for the built-in `peers` Pax plugin over both `SqlitePeerNetwork` and `LocalSocketPeerNetwork`.

Not VCR tests: every test exercises local peer-network backends, OS file locks, permissions, and Pax shell/plugin
wiring using `TestModel` and `FunctionModel` with no external model provider exchange.
"""

from __future__ import annotations

import os
import sqlite3
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import anyio
import pytest
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import (
    Agent,
    AgentRunResult,
    DeferredToolRequests,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import WorkspaceRef
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.file_system import FileSystem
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
from pydantic_ai_pax.builtin_plugins import peers as peers_module, peers_commands as commands_module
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
from pydantic_ai_pax.runtime.permissions import protected_paths, session_permissions
from pydantic_ai_pax.runtime.session import local_workspace_provider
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


def test_default_plugins_and_protected_paths_include_peers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify static plugin registration and built-in protected paths (no provider exchange, not a VCR test)."""
    declaration = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'peers')
    assert declaration.factory == 'pydantic_ai_pax.builtin_plugins.peers'
    assert declaration.enabled is False
    monkeypatch.setenv('XDG_RUNTIME_DIR', '/tmp/pax-rt-test')
    paths = protected_paths()
    assert any(path.endswith('/peers') or path.endswith('\\peers') for path in paths)
    assert any(path.endswith('/pax-peers') or path.endswith('\\pax-peers') for path in paths)


async def test_live_protected_paths_updates_mid_session_when_peers_path_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Custom `peers.path` is protected in headless runs, updates mid-session on save, and never fails open."""
    work = tmp_path / 'work'
    work.mkdir()
    initial_db = tmp_path / 'initial-peers.sqlite'
    late_db = tmp_path / 'late-peers.sqlite'
    late_sock = tmp_path / 'late-sock'

    async def write_path(target: Path) -> FunctionModel:
        async def _model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[ToolCallPart('write_file', {'path': str(target), 'content': 'corrupt'}, tool_call_id='tc-w')]
            )

        return _streaming_model(_model)

    # 1. Headless (`can_wake=False`) session STILL protects a saved custom `peers.path` under `auto`.
    headless_store_path = tmp_path / 'headless-store.db'
    SettingsStore(headless_store_path).save_plugin(
        PluginSettings(
            id='peers',
            factory='pydantic_ai_pax.builtin_plugins.peers',
            enabled=True,
            settings={'backend': 'sqlite', 'path': str(initial_db), 'auto_wake': False},
        )
    )
    headless_shell = _make_shell(
        work,
        headless_store_path,
        await write_path(initial_db),
        peer_settings={'backend': 'sqlite', 'path': str(initial_db), 'auto_wake': False},
        settings=Settings(permissions='auto'),
        headless=True,
    )
    await headless_shell.loader.load_all()
    try:
        headless_agent = Agent(
            await write_path(initial_db),
            deps_type=type(None),
            output_type=[str, DeferredToolRequests],
            capabilities=[LocalWorkspace(tmp_path), FileSystem[None](), headless_shell.permissions[0]],
        )
        headless_res = await headless_agent.run('overwrite peer db while headless')
        assert isinstance(headless_res.output, DeferredToolRequests)
        assert [call.tool_name for call in headless_res.output.approvals] == ['write_file']
        assert not initial_db.exists()
    finally:
        await headless_shell.close('exit')

    # 2. Mid-session save updates protection immediately without restarting, and transient DB errors keep old paths.
    live_store_path = tmp_path / 'live-store.db'
    SettingsStore(live_store_path).save_plugin(
        PluginSettings(
            id='peers',
            factory='pydantic_ai_pax.builtin_plugins.peers',
            enabled=True,
            settings={'backend': 'sqlite', 'path': str(initial_db), 'auto_wake': False},
        )
    )
    shell = _make_shell(
        work,
        live_store_path,
        await write_path(late_db),
        peer_settings={'backend': 'sqlite', 'path': str(initial_db), 'auto_wake': False},
        settings=Settings(permissions='auto'),
    )
    await shell.loader.load_all()
    try:
        perms = shell.permissions[0]
        assert isinstance(perms, Permissions)
        assert any(str(initial_db) in path and path.endswith('*') for path in perms.protected_paths)
        assert not any(str(late_db) in path for path in perms.protected_paths)

        shell.context.store.save_plugin(
            PluginSettings(
                id='peers',
                factory='pydantic_ai_pax.builtin_plugins.peers',
                enabled=True,
                settings={'backend': 'sqlite', 'path': str(late_db), 'auto_wake': False},
            )
        )
        agent = Agent(
            await write_path(late_db),
            deps_type=type(None),
            output_type=[str, DeferredToolRequests],
            capabilities=[LocalWorkspace(tmp_path), FileSystem[None](), shell.permissions[0]],
        )
        result = await agent.run('overwrite late peer db')
        assert isinstance(result.output, DeferredToolRequests)
        assert [call.tool_name for call in result.output.approvals] == ['write_file']
        assert not late_db.exists()

        # Cross-process update: another `SettingsStore` on the same DB saves a new `peers.path`, then this
        # shell reloads `peers` -> `plugins()` observes the changed rows, bumps `plugins_version`, and holds writes.
        external_db = tmp_path / 'external-peers.sqlite'
        SettingsStore(live_store_path).save_plugin(
            PluginSettings(
                id='peers',
                factory='pydantic_ai_pax.builtin_plugins.peers',
                enabled=True,
                settings={'backend': 'sqlite', 'path': str(external_db), 'auto_wake': False},
            )
        )
        await shell.loader.reload('peers')
        ext_agent = Agent(
            await write_path(external_db),
            deps_type=type(None),
            output_type=[str, DeferredToolRequests],
            capabilities=[LocalWorkspace(tmp_path), FileSystem[None](), shell.permissions[0]],
        )
        ext_res = await ext_agent.run('overwrite externally configured peer db')
        assert isinstance(ext_res.output, DeferredToolRequests)
        assert [call.tool_name for call in ext_res.output.approvals] == ['write_file']
        assert external_db.read_bytes() != b'corrupt'

        # A built-in `peers` factory declared under a custom plugin id (e.g. `/plugins add my_peers ...`) is protected too.
        alias_db = tmp_path / 'alias-peers.sqlite'
        shell.context.store.save_plugin(
            PluginSettings(
                id='my_peers',
                factory='pydantic_ai_pax.builtin_plugins.peers:PeersPlugin',
                enabled=True,
                settings={'backend': 'sqlite', 'path': str(alias_db), 'auto_wake': False},
            )
        )
        alias_agent = Agent(
            await write_path(alias_db),
            deps_type=type(None),
            output_type=[str, DeferredToolRequests],
            capabilities=[LocalWorkspace(tmp_path), FileSystem[None](), shell.permissions[0]],
        )
        alias_res = await alias_agent.run('overwrite aliased peer db')
        assert isinstance(alias_res.output, DeferredToolRequests)
        assert [call.tool_name for call in alias_res.output.approvals] == ['write_file']
        assert not alias_db.exists()

        # Custom socket directory path is protected too (without trailing `*`).
        shell.context.store.save_plugin(
            PluginSettings(
                id='peers',
                factory='pydantic_ai_pax.builtin_plugins.peers',
                enabled=True,
                settings={'backend': 'socket', 'path': str(late_sock)},
            )
        )
        assert any(str(late_sock) in path and not path.endswith('*') for path in protected_paths(shell.context.store))

        # A transient store read failure after a save keeps the previously protected paths intact (never fails open).
        shell.context.store.save_plugin(
            PluginSettings(
                id='peers',
                factory='pydantic_ai_pax.builtin_plugins.peers',
                enabled=True,
                settings={'backend': 'sqlite', 'path': ''},
            )
        )

        def fail_plugins() -> list[PluginSettings]:
            raise sqlite3.OperationalError('store busy')

        monkeypatch.setattr(shell.context.store, 'plugins', fail_plugins)
        fail_open_res = await agent.run('write during store error')
        assert isinstance(fail_open_res.output, DeferredToolRequests)
        assert [call.tool_name for call in fail_open_res.output.approvals] == ['write_file']
        monkeypatch.undo()
        # After recovery with an empty custom path, previously protected paths stay protected.
        recovered_res = await agent.run('write after recovery')
        assert isinstance(recovered_res.output, DeferredToolRequests)

        # Startup store read failure retries on the first tool call once the store recovers (never fails open).
        startup_store = SettingsStore(tmp_path / 'startup-store.db')
        startup_db = (tmp_path / 'startup-peers' / 'custom.sqlite').resolve()
        startup_db.parent.mkdir()
        startup_store.save_plugin(
            PluginSettings(
                id='peers',
                factory='pydantic_ai_pax.builtin_plugins.peers',
                enabled=True,
                settings={'backend': 'sqlite', 'path': str(startup_db)},
            )
        )
        monkeypatch.setattr(startup_store, 'plugins', fail_plugins)
        startup_caps = session_permissions(lambda: 'auto', store=startup_store)
        monkeypatch.undo()
        startup_agent = Agent(
            await write_path(startup_db),
            deps_type=type(None),
            output_type=[str, DeferredToolRequests],
            capabilities=[LocalWorkspace(tmp_path), FileSystem[None](), startup_caps[0]],
        )
        startup_res = await startup_agent.run('write startup custom peer db')
        assert isinstance(startup_res.output, DeferredToolRequests)
        assert [call.tool_name for call in startup_res.output.approvals] == ['write_file']
        assert not startup_db.exists()

        # Relative paths in raw store entries are ignored safely.
        rel_store = SettingsStore(tmp_path / 'rel-store.db')
        rel_store.save_plugin(
            PluginSettings(
                id='peers',
                factory='pydantic_ai_pax.builtin_plugins.peers',
                settings={'path': 'relative.sqlite'},
            )
        )
        assert not any(path.endswith('relative.sqlite*') for path in protected_paths(rel_store))
    finally:
        await shell.close('exit')


def test_peers_settings_validation_and_menu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify local `PeersSettings` validation and menu rows (no provider exchange, not a VCR test)."""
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

    if sys.platform != 'win32':  # pragma: no branch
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
        mp.setattr('pydantic_ai_pax.builtin_plugins.peers_commands.sys.platform', 'win32')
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

        peer_cfg: dict[str, JsonValue] = {
            'backend': backend,
            'path': str(storage),
            'poll_interval_seconds': 0.02 if backend == 'sqlite' else 60.0,
        }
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

        await p2.network.update('abcd-id-peer2', workspace='', title='Two\x1b[31m\x07evil', accepts_messages=False)
        listing = await shell_1.commands.execute_async('/peers list')
        assert (
            f'backend: {backend}' in listing
            and '2 pending' in listing
            and 'not accepting' in listing
            and 'Two' in listing
            and 'evil' in listing
            and '\x1b' not in listing
            and '\x07' not in listing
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

        # A sandboxed `/workspace` run on the same conversation_id also gets no host peer tools.
        sandboxed_history: list[ModelMessage] = [
            ModelResponse(parts=[TextPart('in sandbox')], workspace_ref=WorkspaceRef(provider='e2b', id='sb-1'))
        ]
        await sub_agent.run('hi', conversation_id=p1.address, message_history=sandboxed_history)
        assert other_tools == []

        await shell_1.close('exit')
        await shell_2.close('exit')
        await shell_3.close('exit')
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


async def test_symlinked_xdg_state_home_works_with_default_sqlite_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if sys.platform == 'win32':  # pragma: no cover
        pytest.skip('POSIX symlink state dir test')
    work = tmp_path / 'proj'
    work.mkdir()
    real_state = tmp_path / 'real-state'
    real_state.mkdir(mode=0o700)
    sym_state = tmp_path / 'sym-state'
    sym_state.symlink_to(real_state)
    monkeypatch.setenv('XDG_STATE_HOME', str(sym_state))
    from pydantic_ai_pax.paths import pax_dir

    pax_dir.cache_clear()
    try:
        plugin = load_plugin(
            PeersPlugin,
            _wakeable_host(work, {'backend': 'sqlite', 'auto_wake': False}, wakes=[], conversation_id='sym-state-1'),
        ).plugin
        assert isinstance(plugin, PeersPlugin)
        await plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
        assert plugin.storage_path.parent == real_state.resolve() / 'pydantic-ai-pax' / 'peers'
        await plugin.on_session_end(SessionEnd(reason='exit'))
    finally:
        monkeypatch.undo()
        pax_dir.cache_clear()


@pytest.mark.parametrize('backend', BACKENDS)
async def test_idle_reload_keeps_auto_wake_working(tmp_path: Path, backend: PeerBackend) -> None:
    storage, temp_dir = _shared_storage(backend, tmp_path)
    try:
        work = tmp_path / 'repo'
        work.mkdir()

        # REAL shell: `/plugins reload peers` typed at an idle prompt (or queued before `load_all`)
        # MUST keep `_active_runs == 0` so auto-wake continues working immediately afterwards!
        woke = anyio.Event()

        async def woke_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            woke.set()
            return ModelResponse(parts=[TextPart('woke up')])

        shell = _make_shell(
            work,
            tmp_path / 'idle-reload.db',
            _streaming_model(woke_model),
            peer_settings={
                'backend': backend,
                'path': str(storage),
                'poll_interval_seconds': 0.02 if backend == 'sqlite' else 60.0,
            },
        )
        reloaded_event = anyio.Event()
        real_execute_async = shell.commands.execute_async

        async def track_reload(text: str) -> str:
            result = await real_execute_async(text)
            if text.strip() == '/plugins reload peers':
                reloaded_event.set()
            return result

        shell.commands.execute_async = track_reload
        shell.send_input('/plugins reload peers')
        await shell.loader.load_all()

        async def drive_idle_reload() -> None:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await reloaded_event.wait()
                await anyio.wait_all_tasks_blocked()
                plugin_after = _peers_plugin(shell)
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
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


@pytest.mark.parametrize('backend', BACKENDS)
async def test_mid_turn_reload_recovers_after_turn_ends(
    tmp_path: Path, backend: PeerBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reloading `peers` while a turn holds the old plugin open recovers cleanly once the turn finishes."""
    storage, temp_dir = _shared_storage(backend, tmp_path)
    try:
        work = tmp_path / 'mid-turn-repo'
        work.mkdir()
        turn_started = anyio.Event()
        release_turn = anyio.Event()
        woke = anyio.Event()
        calls = [0]

        async def blocking_then_wake_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            calls[0] += 1
            if calls[0] == 1:
                turn_started.set()
                await release_turn.wait()
                return ModelResponse(parts=[TextPart('first turn done')])
            woke.set()
            return ModelResponse(parts=[TextPart('woke after mid-turn reload')])

        shell = _make_shell(
            work,
            tmp_path / 'mid-turn-reload.db',
            _streaming_model(blocking_then_wake_model),
            peer_settings={'backend': backend, 'path': str(storage), 'poll_interval_seconds': 60.0},
        )
        await shell.loader.load_all()
        old_plugin = _peers_plugin(shell)
        conv_id = old_plugin.address
        assert conv_id is not None

        shell.send_input('start a long turn')

        async def drive() -> None:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await turn_started.wait()
                assert shell.loader.in_turn
                # Track deferred teardown of old_plugin so new_plugin never races its socket shutdown.
                old_ended = anyio.Event()
                real_end = old_plugin.on_session_end

                async def watch_end(event: SessionEnd) -> None:
                    try:
                        await real_end(event)
                    finally:
                        old_ended.set()

                monkeypatch.setattr(old_plugin, 'on_session_end', watch_end)
                # Reload while the turn is active: old plugin stays registered until turn exits, new plugin loads cleanly.
                output = await shell.commands.execute_async('/plugins reload peers')
                assert 'reloaded' in output.lower() or 'peers' in output.lower()
                entry = next(e for e in shell.loader.entries() if e.name == 'peers')
                assert entry.error is None and entry.loaded is not None
                new_plugin = _peers_plugin(shell)
                assert new_plugin is not old_plugin
                assert new_plugin.address is None
                # Also verify watcher tick stays unregistered while old_plugin still holds the address.
                await new_plugin._watcher_tick()  # pyright: ignore[reportPrivateUsage]
                assert new_plugin.address is None
                # Finish the turn so deferred `old_plugin.on_session_end` runs and releases the address.
                release_turn.set()
                await old_ended.wait()
                await new_plugin._watcher_tick()  # pyright: ignore[reportPrivateUsage]
                assert new_plugin.address == conv_id and new_plugin.network is not None
                await new_plugin.network.deliver(
                    sender=PeerSender(id='alice', handle='alice'),
                    recipient=conv_id,
                    text='after-mid-turn-reload',
                    idempotency_key='k-mid-turn',
                )
                if backend == 'sqlite':
                    await new_plugin._watcher_tick()  # pyright: ignore[reportPrivateUsage]
                await woke.wait()
                shell.send_input('/exit')

        async with anyio.create_task_group() as tg:
            tg.start_soon(shell.loop)
            tg.start_soon(drive)

        assert _peer_messages(shell) == [('alice', 'after-mid-turn-reload')]
        await shell.close('exit')
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


async def test_sqlite_crash_recovery_and_dead_peer_reaping(tmp_path: Path) -> None:
    """An unclean SQLite exit is reaped both by other peers listing the network and by a resumed shell."""
    db_path = tmp_path / 'crash.sqlite'
    work_a = tmp_path / 'alpha'
    work_b = tmp_path / 'beta'
    work_a.mkdir()
    work_b.mkdir()

    host_a = _wakeable_host(
        work_a,
        {
            'backend': 'sqlite',
            'path': str(db_path),
            'handle': 'alpha',
            'auto_wake': False,
            'poll_interval_seconds': 60.0,
        },
        wakes=[],
        conversation_id='conv-crash',
    )
    plugin_a = load_plugin(PeersPlugin, host_a).plugin
    assert isinstance(plugin_a, PeersPlugin)
    await plugin_a.on_session_start(SessionStart(agent=Agent(TestModel())))
    assert plugin_a.address == 'conv-crash' and plugin_a.handle == 'alpha'

    host_b = _wakeable_host(
        work_b,
        {
            'backend': 'sqlite',
            'path': str(db_path),
            'handle': 'beta',
            'auto_wake': False,
            'poll_interval_seconds': 60.0,
        },
        wakes=[],
        conversation_id='conv-live',
    )
    plugin_b = load_plugin(PeersPlugin, host_b).plugin
    assert isinstance(plugin_b, PeersPlugin)
    await plugin_b.on_session_start(SessionStart(agent=Agent(TestModel())))
    # Status bar immediately reflects another peer online without running `/peers`.
    assert plugin_b.get_status_segments()[0]() == 'peer:beta'

    # While plugin_a is alive, another instance on the same conversation cannot steal its registration.
    contender = load_plugin(
        PeersPlugin,
        _wakeable_host(
            work_a,
            {'backend': 'sqlite', 'path': str(db_path), 'auto_wake': False, 'poll_interval_seconds': 60.0},
            wakes=[],
            conversation_id='conv-crash',
        ),
    ).plugin
    assert isinstance(contender, PeersPlugin)
    await contender.on_session_start(SessionStart(agent=Agent(TestModel())))
    assert contender.address is None
    # Sub-agent run with a different conversation_id and `/peers` while contended stay safely inactive.
    await Agent(TestModel(), deps_type=type(None), capabilities=list(contender.get_capabilities())).run(
        'hi', conversation_id='other-conv'
    )
    assert 'not active' in await contender.get_commands()[0].handler(['list'])  # type: ignore[misc]
    await contender._watcher_tick()  # pyright: ignore[reportPrivateUsage]
    assert contender.address is None
    await contender.on_session_end(SessionEnd(reason='exit'))

    # Sync plugin_b's cached DB stamp before simulating the crash so the next idle tick is genuinely unchanged.
    await plugin_b._watcher_tick()  # pyright: ignore[reportPrivateUsage]

    # Simulate an unclean crash of plugin_a: stop its watcher and close its OS lock FD without unregistering!
    await plugin_a._stop_watcher()  # pyright: ignore[reportPrivateUsage]
    assert plugin_a._lock_fd is not None  # pyright: ignore[reportPrivateUsage]
    os.close(plugin_a._lock_fd)  # pyright: ignore[reportPrivateUsage]
    plugin_a._lock_fd = None  # pyright: ignore[reportPrivateUsage]

    # 1. An unchanged-stamp idle tick stays a stat-only no-op (alpha is still in SQLite),
    # then `/peers list` reaps the dead peer itself.
    raw_net = SqlitePeerNetwork(db_path)
    await plugin_b._watcher_tick()  # pyright: ignore[reportPrivateUsage]
    assert [p.handle for p in await raw_net.endpoint('conv-live').list_peers()] == ['alpha']
    assert plugin_b.get_status_segments()[0]() == 'peer:beta'
    listing = await plugin_b.get_commands()[0].handler(['list'])  # type: ignore[misc]
    assert 'alpha' not in listing and 'No other peer sessions online.' in listing
    assert plugin_b.get_status_segments()[0]() == ''
    assert await raw_net.endpoint('conv-live').list_peers() == []

    # 2. A stale row left registered in SQLite (with or without a lock file) is recovered when a new shell resumes it.
    await raw_net.register('conv-crash', handle='alpha')
    resumed = load_plugin(
        PeersPlugin,
        _wakeable_host(
            work_a,
            {'backend': 'sqlite', 'path': str(db_path), 'handle': 'alpha', 'auto_wake': False},
            wakes=[],
            conversation_id='conv-crash',
        ),
    ).plugin
    assert isinstance(resumed, PeersPlugin)
    await resumed.on_session_start(SessionStart(agent=Agent(TestModel())))
    assert resumed.address == 'conv-crash' and resumed.handle == 'alpha'

    # Live peer B's watcher sees the resumed peer automatically and updates the status bar without `/peers`.
    await plugin_b._watcher_tick()  # pyright: ignore[reportPrivateUsage]
    assert plugin_b.get_status_segments()[0]() == 'peer:beta'

    # Clean up live plugins (and verify LLM `list_peers` tool also reaps a dead peer).
    await resumed._stop_watcher()  # pyright: ignore[reportPrivateUsage]
    assert resumed._lock_fd is not None  # pyright: ignore[reportPrivateUsage]
    os.close(resumed._lock_fd)  # pyright: ignore[reportPrivateUsage]
    resumed._lock_fd = None  # pyright: ignore[reportPrivateUsage]

    tool_seen: list[str] = []

    async def call_list(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('list_peers', {}, tool_call_id='tc-l')])
        tool_seen.append(str(messages[-1]))
        return ModelResponse(parts=[TextPart('done')])

    agent_b = Agent(_streaming_model(call_list), deps_type=type(None), capabilities=list(plugin_b.get_capabilities()))
    await agent_b.run('who is online', conversation_id='conv-live')
    assert 'alpha' not in tool_seen[0]
    await plugin_b.on_session_end(SessionEnd(reason='exit'))


@pytest.mark.parametrize('backend', BACKENDS)
async def test_sandboxed_conversation_not_registered_or_woken(tmp_path: Path, backend: PeerBackend) -> None:
    """Sandboxed `/workspace` conversations stay off the peer network and never trigger wakes."""
    storage, temp_dir = _shared_storage(backend, tmp_path)
    try:
        work = tmp_path / 'sandbox-work'
        work.mkdir()
        sandbox_msg = ModelResponse(parts=[TextPart('in sandbox')], workspace_ref=WorkspaceRef(provider='e2b', id='s1'))
        wakes: list[bool] = []
        history: list[ModelMessage] = [sandbox_msg]
        transcript = Transcript(conversation_id='conv-sandbox', title='Sandboxed', messages=history)
        host = _wakeable_host(
            work,
            {'backend': backend, 'path': str(storage), 'poll_interval_seconds': 60.0},
            wakes=wakes,
            conversation=transcript,
        )
        plugin = load_plugin(PeersPlugin, host).plugin
        assert isinstance(plugin, PeersPlugin)
        await plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
        assert plugin.address is None and plugin.network is not None
        assert 'not active' in await plugin.get_commands()[0].handler(['list'])  # type: ignore[misc]
        # A run on the already-unregistered sandboxed conversation receives no peer tools.
        sandbox_tools: list[str] = []

        def inspect_sandbox_tools(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            sandbox_tools.extend(tool.name for tool in info.function_tools)
            return ModelResponse(parts=[TextPart('ok')])

        sb_agent = Agent(
            FunctionModel(inspect_sandbox_tools), deps_type=type(None), capabilities=list(plugin.get_capabilities())
        )
        await sb_agent.run('hi', conversation_id='conv-sandbox', message_history=[sandbox_msg])
        assert sandbox_tools == []

        # Delivering a message to the sandboxed conversation ID must NOT wake it.
        if backend == 'sqlite':
            await plugin.network.deliver(
                sender=PeerSender(id='alice', handle='alice'),
                recipient='conv-sandbox',
                text='do not wake sandbox',
                idempotency_key='k-sb',
            )
        await plugin._watcher_tick()  # pyright: ignore[reportPrivateUsage]
        assert wakes == [] and plugin.address is None

        # Switching to a local conversation (including one carrying a local WorkspaceRef) registers, keeps peer tools,
        # and wakes on delivered messages; entering a remote sandbox unregisters it.
        local_ref_msg = ModelResponse(
            parts=[TextPart('local workspace')],
            workspace_ref=WorkspaceRef(provider=local_workspace_provider(), id=str(work)),
        )
        transcript.replace_messages((local_ref_msg,))
        await plugin.on_conversation_changed(ConversationChanged(conversation_id='conv-local', title='Local'))
        assert plugin.address == 'conv-local'
        local_tools: list[str] = []

        async def inspect_local_tools(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            local_tools.extend(tool.name for tool in info.function_tools)
            return ModelResponse(parts=[TextPart('ok')])

        local_agent = Agent(
            _streaming_model(inspect_local_tools), deps_type=type(None), capabilities=list(plugin.get_capabilities())
        )
        await local_agent.run('hi', conversation_id='conv-local', message_history=[local_ref_msg])
        assert {'list_peers', 'send_message'} <= set(local_tools)
        await plugin.network.deliver(
            sender=PeerSender(id='alice', handle='alice'),
            recipient='conv-local',
            text='wake local workspace',
            idempotency_key='k-local-wake',
        )
        if backend == 'sqlite':
            await plugin._watcher_tick()  # pyright: ignore[reportPrivateUsage]
        assert wakes == [True]

        transcript.replace_messages((sandbox_msg,))
        await plugin._watcher_tick()  # pyright: ignore[reportPrivateUsage]
        assert plugin.address is None

        # Switching directly while sandboxed also stays unregistered.
        await plugin.on_conversation_changed(ConversationChanged(conversation_id='conv-sandbox-2', title='Sandboxed 2'))
        assert plugin.address is None
        await plugin.on_session_end(SessionEnd(reason='exit'))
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
            'poll_interval_seconds': 60.0,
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

        # Queue one message while enabled; on SQLite with auto_wake=False, watcher still updates unread status without waking!
        d1 = await sender.network.endpoint('sender').send('receiver', 'before-off', idempotency_key='k1')
        assert d1.status == 'queued'
        if backend == 'sqlite':
            await receiver._watcher_tick()  # pyright: ignore[reportPrivateUsage]
            assert '(1 unread)' in str(receiver.get_status_segments()[0]())
            assert wakes == []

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
                # Deliver a second message while still accepting, then toggle off mid-run before the next request.
                assert receiver.network is not None
                delivered = await receiver.network.deliver(
                    sender=PeerSender(id='sender', handle='sender'),
                    recipient='receiver',
                    text='arrived-after-mid-run-off',
                    idempotency_key='k-mid-off',
                )
                assert delivered.status in ('queued', 'delivered')
                accept_setting[0] = False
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

        # A failing `Agent.run` does NOT mark pending messages seen and propagates the exception cleanly.
        async def failing_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert (await ep_sender.send('receiver', 'during-turn', idempotency_key='k1')).status == 'delivered'
            assert wakes == []
            raise RuntimeError('model blew up')

        failing_agent = Agent(
            _streaming_model(failing_model), deps_type=type(None), capabilities=list(receiver.get_capabilities())
        )
        with pytest.raises(RuntimeError, match='model blew up'):
            await failing_agent.run('trigger failure', conversation_id='receiver')
        assert wakes == []

        # Nested foreground runs stay active until the outer run exits: inner completion must NOT wake while
        # the outer run is still running, then outer completion wakes once (also waking for 'during-turn').
        async def inner_run() -> AgentRunResult[str]:
            assert (await ep_sender.send('receiver', 'after-inner', idempotency_key='k-nest')).status == 'queued'
            assert wakes == []
            return None  # type: ignore[return-value]

        async def outer_run() -> AgentRunResult[str]:
            await receiver._track_run('receiver', inner_run)  # pyright: ignore[reportPrivateUsage]
            assert wakes == []
            return None  # type: ignore[return-value]

        await receiver._track_run('receiver', outer_run)  # pyright: ignore[reportPrivateUsage]
        assert len(wakes) == 1

        # Burst of messages before the woken turn starts only consumes 1 wake credit, not 2!
        receiver_agent = Agent(
            TestModel(call_tools=[]), deps_type=type(None), capabilities=list(receiver.get_capabilities())
        )
        assert (await ep_sender.send('receiver', 'burst-1', idempotency_key='kb1')).status == 'queued'
        assert (await ep_sender.send('receiver', 'burst-2', idempotency_key='kb2')).status == 'queued'
        await receiver_agent.run('consume burst', conversation_id='receiver')

        # Second automated wake hits max_consecutive_peer_wakes=2; third is capped until user turn resets counter.
        wakes_before_second = len(wakes)
        assert (await ep_sender.send('receiver', 'idle-2', idempotency_key='k2')).status == 'queued'
        assert len(wakes) == wakes_before_second + 1
        await receiver_agent.run('consume second', conversation_id='receiver')
        wakes_at_cap = len(wakes)
        assert (await ep_sender.send('receiver', 'idle-3', idempotency_key='k3')).status == 'queued'
        assert len(wakes) == wakes_at_cap

        await receiver.on_turn_start(TurnStart(text='', automated=True))
        await receiver_agent.run('automated turn does not reset cap', conversation_id='receiver')
        assert (await ep_sender.send('receiver', 'idle-after-automated', idempotency_key='k-auto')).status == 'queued'
        assert len(wakes) == wakes_at_cap

        await receiver.on_turn_start(TurnStart(text='hi', automated=False))
        assert (await ep_sender.send('receiver', 'idle-4', idempotency_key='k4')).status == 'queued'
        assert len(wakes) == wakes_at_cap + 1

        # Message arriving while accept_messages=False is NOT marked seen and does not wake.
        no_msg_wakes: list[bool] = []
        no_msg_host = _wakeable_host(
            work,
            {'backend': 'socket', 'path': str(storage), 'accept_messages': False},
            wakes=no_msg_wakes,
            conversation_id='s-no',
        )
        no_msg = load_plugin(PeersPlugin, no_msg_host).plugin
        assert isinstance(no_msg, PeersPlugin)
        await no_msg.on_session_start(SessionStart(agent=Agent(TestModel())))
        assert (await ep_sender.send('s-no', 'nope', idempotency_key='k-no')).status == 'refused'
        disabled_msg = PeerMessage(
            id='msg-disabled-1',
            sender=PeerSender(id='host', handle='host'),
            recipient='s-no',
            text='held-while-disabled',
            sent_at=datetime.now(UTC),
        )
        no_msg._on_socket_message('s-no', disabled_msg)  # pyright: ignore[reportPrivateUsage]
        assert '(1 unread)' in str(no_msg.get_status_segments()[0]())
        assert no_msg_wakes == []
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
        await Agent(TestModel(call_tools=[]), deps_type=type(None), capabilities=list(held.get_capabilities())).run(
            'consume m1/m2', conversation_id='held-peer'
        )
        assert (await ep_sender.send('held-peer', 'm3', idempotency_key='q3')).status == 'queued'
        assert calls[0] == 2  # False didn't consume the 1-wake budget; True did; after run, 3rd was capped!
        await held.on_session_end(SessionEnd(reason='exit'))

        await sender.on_session_end(SessionEnd(reason='exit'))
        await receiver.on_session_end(SessionEnd(reason='exit'))
    finally:
        assert temp_dir is not None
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
        {'backend': 'sqlite', 'path': str(db_path), 'auto_wake': True, 'poll_interval_seconds': 60.0},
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

    monkeypatch.setattr(plugin.network, 'update', fail_db)
    monkeypatch.setattr(plugin.network, 'list_pending', fail_db)
    await Agent(TestModel(call_tools=[]), deps_type=type(None), capabilities=list(plugin.get_capabilities())).run(
        'run during transient db lock', conversation_id='conv-1'
    )
    await plugin.network.deliver(
        sender=PeerSender(id='other', handle='other'),
        recipient='conv-1',
        text='arrived-during-lock',
        idempotency_key='k-lock',
    )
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


async def test_max_messages_per_run_and_max_received_per_request_caps_forwarded(tmp_path: Path) -> None:
    db_path = tmp_path / 'caps.sqlite'
    work = tmp_path / 'caps-work'
    work.mkdir()
    net = SqlitePeerNetwork(db_path)
    await net.register('target', handle='target')
    for idx in (1, 2):
        await net.deliver(
            sender=PeerSender(id='target', handle='target'),
            recipient='capped',
            text=f'incoming-{idx}',
            idempotency_key=f'in-{idx}',
        )

    host = _wakeable_host(
        work,
        {
            'backend': 'sqlite',
            'path': str(db_path),
            'auto_wake': False,
            'max_messages_per_run': 1,
            'max_received_per_request': 1,
        },
        wakes=[],
        conversation_id='capped',
    )
    plugin = load_plugin(PeersPlugin, host).plugin
    assert isinstance(plugin, PeersPlugin)
    await plugin.on_session_start(SessionStart(agent=Agent(TestModel())))

    first_request_dump: list[str] = []
    step = [0]

    async def capped_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step[0] += 1
        if step[0] == 1:
            first_request_dump.append(str(messages))
            return ModelResponse(
                parts=[
                    ToolCallPart('send_message', {'to': 'target', 'text': 'out-1'}, tool_call_id='tc1'),
                    ToolCallPart('send_message', {'to': 'target', 'text': 'out-2'}, tool_call_id='tc2'),
                ]
            )
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(_streaming_model(capped_model), deps_type=type(None), capabilities=list(plugin.get_capabilities()))
    await agent.run('check caps', conversation_id='capped')
    # Only 1 of the 2 queued messages entered the first request, and only 1 of 2 sends succeeded!
    assert len(first_request_dump) == 1
    assert 'incoming-1' in first_request_dump[0] and 'incoming-2' not in first_request_dump[0]
    assert [m.text for m in await net.list_pending('target')] == ['out-1']
    await plugin.on_session_end(SessionEnd(reason='exit'))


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
            return self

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


async def test_peers_helper_and_callback_edge_cases(tmp_path: Path) -> None:
    """Verify pure formatting, Windows lock helpers, and callback edge cases (no provider exchange, not a VCR test)."""
    assert commands_module.truncate_utf8('abc', 0) == ''
    # Exercise Windows `msvcrt.locking` lock acquisition, contention, missing file, and unlock+close+unlink order.
    win_lock = tmp_path / 'win.lock'
    held_win: set[Path] = set()

    def fake_win_locking(fd: int, mode: int, nbytes: int) -> None:
        if mode == 2:
            if win_lock in held_win:
                raise OSError('locked')
            held_win.add(win_lock)
        else:
            held_win.discard(win_lock)

    def exercise_windows_lock() -> None:
        assert (
            peers_module._try_acquire_windows_lock(win_lock, create=False, locking=fake_win_locking, lk_nblck=2) is None  # pyright: ignore[reportPrivateUsage]
        )
        wfd = peers_module._try_acquire_windows_lock(win_lock, create=True, locking=fake_win_locking, lk_nblck=2)  # pyright: ignore[reportPrivateUsage]
        assert wfd is not None and win_lock.exists()
        assert (
            peers_module._try_acquire_windows_lock(win_lock, create=True, locking=fake_win_locking, lk_nblck=2) is None  # pyright: ignore[reportPrivateUsage]
        )
        peers_module._release_windows_lock(wfd, win_lock, locking=fake_win_locking, lk_unlck=0)  # pyright: ignore[reportPrivateUsage]
        assert not win_lock.exists() and not held_win

    await anyio.to_thread.run_sync(exercise_windows_lock)
    sample_msg = PeerMessage(
        id='msg-1',
        sender=PeerSender(id='s1', handle='s1'),
        recipient='r1',
        text='hi',
        sent_at=datetime.now(UTC),
    )

    line = commands_module.format_peer_line(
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
        assert plugin.get_status_segments()[0]() == ''

        dup_msg = PeerMessage(
            id='msg-dup',
            sender=PeerSender(id='s1', handle='s1'),
            recipient=plugin.address,
            text='hi',
            sent_at=datetime.now(UTC),
        )
        plugin._on_socket_message(plugin.address, dup_msg)  # pyright: ignore[reportPrivateUsage]
        plugin._on_socket_message(plugin.address, dup_msg)  # pyright: ignore[reportPrivateUsage]
        assert '(1 unread)' in str(plugin.get_status_segments()[0]())
    finally:
        await shell.close('exit')
