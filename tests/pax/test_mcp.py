"""MCP configuration, storage, lifecycle, and core-managed tool execution."""

import asyncio
import io
import json
import logging
import os
import shlex
import socket
import stat
import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import Any, Literal, NoReturn, TextIO, cast

import anyio
import fastmcp.client.transports.stdio as fastmcp_stdio
import httpx
import httpx2
import pytest
from fastmcp.exceptions import McpError
from mcp import StdioServerParameters
from pydantic import HttpUrl, JsonValue, ValidationError
from rich.console import Console

import pydantic_ai_pax.mcp as mcp_package
import pydantic_ai_pax.mcp.client as mcp_client
from pydantic_ai import Agent
from pydantic_ai._mcp_compat import MCP_SDK_V2
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.mcp import (
    CLAUDE_MCP_FILE,
    HTTPServer,
    MCPPlugin,
    MCPServers,
    MCPSettings,
    MCPStore,
    SSEServer,
    StdioServer,
    http_client,
)
from pydantic_ai_pax.plugins import LoadedPlugin, PluginHost, SessionEnd, SessionStart, collect
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.runtime.processes import program_executable
from pydantic_ai_pax.ui.telemetry_log import runtime_log
from tests._ports import reserve_loopback_port
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.conftest import unconfigured_logging
from tests.pax.planted_programs import plant_programs


def make_plugin(settings: dict[str, JsonValue], store: MCPStore | None = None) -> LoadedPlugin[None]:
    host: PluginHost[None] = PluginHost(name='mcp', console=Console(file=io.StringIO()), settings=settings)
    return collect(MCPPlugin(host, host.settings(MCPSettings), store=store))


def write_server(tmp_path: Path, *, with_tool: bool = True) -> tuple[Path, Path]:
    script = tmp_path / 'server.py'
    pid_file = tmp_path / 'server.pid'
    script.write_text(
        'import os, sys\nfrom pathlib import Path\n'
        f'Path({str(pid_file)!r}).write_text(str(os.getpid()))\n'
        f'Path({str(tmp_path / "server.cwd")!r}).write_text(os.getcwd())\n'
        'print("server booted", file=sys.stderr, flush=True)\n'
        'try:\n    from mcp.server.mcpserver import MCPServer\n'
        'except ImportError:  # MCP SDK v1\n    from mcp.server.fastmcp import FastMCP as MCPServer\n'
        'server = MCPServer("test")\n'
        + ('@server.tool()\ndef ping() -> str:\n    return "pong"\n' if with_tool else '')
        + 'server.run()\n'
    )
    return script, pid_file


def assert_exited(pid_file: Path) -> None:
    if sys.platform != 'win32':  # pragma: no branch
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid_file.read_text(encoding='utf-8')), 0)


async def test_http_client_rejects_redirects(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[Any] = []
    # The MCP SDK builds the client on the HTTPX the installed FastMCP drives: `httpx2` under FastMCP 4.
    httpx_module = cast(Any, httpx2 if MCP_SDK_V2 else httpx)

    def respond(request: Any) -> Any:
        requests.append(request)
        return httpx_module.Response(307, headers={'location': 'http://127.0.0.1/private'}, request=request)

    sdk_client = mcp_client.create_mcp_http_client

    def mock_transport_client(headers: dict[str, str] | None = None, timeout: Any = None, auth: Any = None) -> Any:
        # The SDK's settings on a transport of this client's own: patching `AsyncHTTPTransport` would also
        # record the requests other threads send meanwhile.
        defaults = sdk_client(headers=headers, timeout=timeout, auth=auth)
        transport = httpx_module.MockTransport(respond)
        return httpx_module.AsyncClient(
            headers=defaults.headers, timeout=defaults.timeout, auth=auth, transport=transport
        )

    monkeypatch.setattr(mcp_client, 'create_mcp_http_client', mock_transport_client)
    async with http_client(headers={'X-Test': 'present'}) as client:
        response = await client.post('https://example.com/mcp')
        assert response.status_code == 307
        assert len(requests) == 1
        assert requests[0].headers['X-Test'] == 'present'
        assert client.timeout.read == 300
    async with http_client(timeout=httpx_module.Timeout(5), auth=httpx_module.BasicAuth('user', 'password')) as client:
        assert client.timeout.read == 5
        assert isinstance(client.auth, httpx_module.BasicAuth)
    async with http_client(follow_redirects=True) as client:
        assert not client.follow_redirects, 'FastMCP asks for redirects; the endpoint stays fixed'


async def test_http_client_is_the_httpx_fastmcp_drives(monkeypatch: pytest.MonkeyPatch) -> None:
    """FastMCP 4's sign-in is an `httpx2.Auth`, which a legacy `httpx` client rejects as an invalid `auth`."""

    def fastmcp_4_client(
        headers: dict[str, str] | None = None, timeout: httpx2.Timeout | None = None, auth: httpx2.Auth | None = None
    ) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(headers=headers, timeout=timeout, auth=auth, follow_redirects=True)

    monkeypatch.setattr(mcp_client, 'create_mcp_http_client', fastmcp_4_client)
    sign_in = httpx2.BasicAuth('user', 'password')
    async with http_client(auth=sign_in, follow_redirects=True) as client:
        assert isinstance(client, httpx2.AsyncClient)
        assert client.auth is sign_in
        assert not client.follow_redirects


async def test_builtin_is_enabled_and_the_dashboard_is_the_front_door() -> None:
    declaration = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'mcp')
    assert declaration.enabled
    assert declaration.factory == 'pydantic_ai_pax.mcp'
    plugin = make_plugin({})
    assert len(plugin.capabilities) == 2, 'eager servers as one toolset, on-demand servers as capabilities'
    dashboard = await plugin.commands.execute_async('/mcp')
    assert 'No MCP servers yet' in dashboard
    assert '/mcp install' in dashboard
    assert '/plugins' not in dashboard
    await plugin.dispatch(SessionEnd(reason='exit'))


def test_store_round_trip_is_private_and_fails_loudly(tmp_path: Path) -> None:
    store = MCPStore(tmp_path / 'config')
    assert store.load().servers == {}
    assert not store.delete('ghost')
    store.put('local', StdioServer(type='stdio', command='python'))
    assert list(MCPStore(tmp_path / 'config').load().servers) == ['local']
    if sys.platform != 'win32':  # pragma: no branch
        assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    assert '"enabled"' not in store.path.read_text(), 'defaults are not written'
    assert store.delete('local')
    store.path.write_text('{"servers": {"bad_name": {"type": "stdio", "command": "x"}}}')
    with pytest.raises(ValueError, match=r'mcp.json'):
        store.load()


def test_default_store_uses_the_pax_config_folder(tmp_path: Path) -> None:
    assert MCPStore().path == tmp_path / 'config' / 'pydantic-ai-pax' / 'mcp.json'


@pytest.mark.parametrize(
    'server',
    [
        {'type': 'stdio', 'command': ''},
        {'type': 'stdio', 'command': 'python', 'typo': True},
        {'type': 'http', 'url': 'file:///tmp/server'},
        {'type': 'http'},
        {'type': 'http', 'url': 'https://example.com', 'auth': 'basic'},
        {'type': 'http', 'url': 'http://example.com/mcp', 'auth': 'oauth'},
        {'type': 'sse', 'url': 'https://example.com', 'auth': 'oauth', 'headers': {'authorization': 'x'}},
        {'type': 'http', 'url': 'https://u:p@example.com', 'auth': 'oauth'},
        {'type': 'stdio', 'command': 'x', 'timeout': 0},
        {'type': 'websocket', 'url': 'https://example.com'},
    ],
)
def test_invalid_configuration(server: JsonValue) -> None:
    with pytest.raises(ValidationError):
        make_plugin({'servers': {'test': server}})


@pytest.mark.parametrize('name', ['bad_name', 'a b', '0server', 'x' * 65])
def test_invalid_name(name: str) -> None:
    with pytest.raises(ValidationError):
        make_plugin({'servers': {name: {'type': 'stdio', 'command': 'python'}}})


async def test_plugin_settings_servers_still_load_read_only(tmp_path: Path) -> None:
    plugin = make_plugin(
        {
            'servers': {
                'remote': {'transport': 'http', 'url': 'https://user:pw@example.com:8443/mcp?secret=value'},
                'off': {'transport': 'stdio', 'command': 'not-a-real-program', 'enabled': False},
            }
        },
        MCPStore(tmp_path / 'config', workspace=tmp_path),
    )
    dashboard = await plugin.commands.execute_async('/mcp list')
    assert 'remote' in dashboard and 'plugin' in dashboard
    assert 'secret' not in dashboard
    status = await plugin.commands.execute_async('/mcp status remote')
    assert 'https://example.com:8443/mcp' in status
    assert 'pw' not in status and 'secret' not in status
    with pytest.raises(ValueError, match='/plugins'):
        await plugin.commands.execute_async('/mcp remove remote')
    assert await plugin.commands.execute_async('/mcp logs remote') == 'No log entries for remote yet.'
    assert 'Stopped off' in await plugin.commands.execute_async('/mcp stop off')
    assert '- off' in await plugin.commands.execute_async('/mcp')


async def test_loader_persistence_disable_and_project_plugin_trust(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    builtin = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'mcp')
    project = PluginSettings(
        id='mcp',
        factory='pydantic_ai_pax.mcp',
        enabled=False,
        settings={'servers': {'local': {'transport': 'stdio', 'command': 'not-a-program'}}},
    )
    commands = Commands()
    agent = Agent(TestModel(), deps_type=type(None))
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=commands,
        session_start=lambda: SessionStart(agent=agent),
        builtin=(builtin,),
        project=(project,),
    )
    try:
        await loader.load_all()
        assert not loader.capabilities()
        assert not list(commands)
        await loader.enable('mcp')
        assert len(loader.capabilities()) == 2
        assert 'local' in await commands.execute_async('/mcp')
        await loader.disable('mcp')
        assert not loader.capabilities()
        assert not list(commands)
        await loader.enable('mcp')
        await loader.reload('mcp')
        assert len(loader.capabilities()) == 2
        assert len(list(commands)) == 1
    finally:
        await loader.close('exit')
    assert not list(commands)


@pytest.mark.subprocess(reason='starts real stdio MCP servers written in Python')
async def test_start_stop_restart_logs_and_agent_use(tmp_path: Path) -> None:
    script, pid_file = write_server(tmp_path)
    store = MCPStore(tmp_path / 'config', workspace=tmp_path)
    plugin = make_plugin({}, store)
    run = plugin.commands.execute_async
    store.put(
        'local',
        StdioServer(
            type='stdio',
            command=sys.executable,
            args=[str(script)],
            defer_loading=False,
            timeout=READINESS_WAIT_TIMEOUT,
        ),
    )
    assert 'o local' in await run('/mcp'), 'installed servers are ready without a start'

    result = await Agent(TestModel(), deps_type=type(None), capabilities=plugin.capabilities).run('Use tools.')
    assert 'pong' in result.output
    assert '+ local' in await run('/mcp'), 'the first prompt connects a ready server and keeps it'
    held = pid_file.read_text()
    assert 'already running' in await run('/mcp start local')
    dashboard = await run('/mcp')
    assert '+ local' in dashboard and '1 tools' in dashboard and '1/1 running' in dashboard
    assert 'local_ping' in await run('/mcp status local')
    result = await Agent(TestModel(), deps_type=type(None), capabilities=plugin.capabilities).run('Use tools.')
    assert 'pong' in result.output
    assert pid_file.read_text() == held, 'a connected server keeps one process across runs'

    assert 'Started local' in await run('/mcp restart local')
    assert pid_file.read_text() != held
    assert 'Stopped local' in await run('/mcp stop local')
    assert_exited(pid_file)
    assert store.load().servers['local'].enabled is False, 'stop persists for user servers'
    result = await Agent(TestModel(), deps_type=type(None), capabilities=plugin.capabilities).run('Use tools.')
    assert result.output == 'success (no tool calls)'

    logs = await run('/mcp logs local 50')
    assert 'server booted' in logs and '[pax] started with 1 tools' in logs and '[pax] stopped' in logs
    assert logs.count('\n') <= 51
    assert len((await run('/mcp logs local 1')).splitlines()) == 2
    assert (
        (await run('/mcp logs local 1'))
        .splitlines()[0]
        .endswith(f'(last 1 of {logs.splitlines()[0].split()[-2]} lines)')
    )
    with pytest.raises(ValueError, match='Usage'):
        await run('/mcp logs local lots')

    assert 'Started local' in await run('/mcp start-all')
    assert 'local_ping' in await run('/mcp tools local')
    await plugin.dispatch(SessionEnd(reason='exit'))
    assert_exited(pid_file)
    assert 'Stopped local' in await run('/mcp stop-all')


@pytest.mark.subprocess(reason='starts a real stdio MCP server written in Python')
@pytest.mark.parametrize('cwd', [None, 'sub'])
async def test_tools_without_start_and_empty_server(tmp_path: Path, cwd: str | None) -> None:
    """A stdio server starts in the session's directory, not the process's; a relative `cwd` is inside it."""
    script, pid_file = write_server(tmp_path, with_tool=False)
    (tmp_path / 'repo' / 'sub').mkdir(parents=True)
    store = MCPStore(tmp_path / 'config', workspace=tmp_path / 'repo')
    plugin = make_plugin({}, store)
    store.put(
        'local',
        StdioServer(type='stdio', command=sys.executable, args=[str(script)], cwd=cwd, timeout=READINESS_WAIT_TIMEOUT),
    )
    assert await plugin.commands.execute_async('/mcp tools local') == 'No tools provided by local.'
    assert_exited(pid_file)
    assert Path((tmp_path / 'server.cwd').read_text()).resolve() == (tmp_path / 'repo' / (cwd or '')).resolve()


@pytest.mark.parametrize('command', ['srv', 'C:srv'])
async def test_a_stdio_command_on_windows_comes_from_path_never_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Windows looks for a bare command in the current directory before `PATH`, so a repository could supply it.

    `PATHEXT` is searched, which keeps `npx` and other `.cmd` servers working. Simulated on POSIX: the lookup runs as
    on Windows, and the MCP SDK's `stdio_client` records the command Pax hands it instead of starting a process.
    A drive alone is no folder: `C:srv` is read from that drive's working directory.
    """
    workspace, trusted = plant_programs(tmp_path, monkeypatch, 'srv.cmd')
    handed: list[str] = []

    def stdio_client(server: StdioServerParameters, errlog: TextIO) -> NoReturn:
        handed.append(server.command)
        raise OSError('the test starts no server')

    monkeypatch.setattr(fastmcp_stdio, 'stdio_client', stdio_client)
    monkeypatch.setenv('PATHEXT', '.COM;.EXE;.BAT;.CMD')
    monkeypatch.setattr(mcp_client, 'program_executable', partial(program_executable, windows=True))
    store = MCPStore(tmp_path / 'config', workspace=workspace)
    run = make_plugin({}, store).commands.execute_async
    store.put('local', StdioServer(type='stdio', command=command))
    assert (await run('/mcp start local')).startswith('Could not start local')
    assert handed == [str(trusted.resolve() / 'srv.cmd')]
    monkeypatch.setenv('PATH', os.pathsep.join(('', '.')))
    store.put('other', StdioServer(type='stdio', command=command))
    assert (await run('/mcp start other')).startswith('Could not start other')
    assert handed == [str(trusted.resolve() / 'srv.cmd')], 'a command missing from PATH is never taken from the folder'
    assert f'`{command}` was not found in an absolute PATH directory' in await run('/mcp logs other')


@pytest.mark.skipif(sys.platform == 'win32', reason='executable scripts use POSIX shebangs')
async def test_project_stdio_relative_command_anchors_to_project_root(tmp_path: Path) -> None:
    """A project file's relative `command` runs from the project folder, while `cwd` stays in the session folder."""
    repo = tmp_path / 'repo'
    pkg = repo / 'pkg'
    (repo / '.git').mkdir(parents=True)
    pkg.mkdir()
    record = tmp_path / 'ran.txt'

    for label, base in (('root', repo), ('pkg', pkg)):
        script = base / 'scripts' / 'mcp-server'
        script.parent.mkdir(parents=True)
        script.write_text(f'#!/bin/sh\nprintf "%s\\n%s\\n" {label} "$(pwd)" > {shlex.quote(str(record))}\nexit 1\n')
        script.chmod(0o755)

    mcp_file = repo / CLAUDE_MCP_FILE
    mcp_file.write_text(json.dumps({'mcpServers': {'local': {'command': './scripts/mcp-server'}}}))

    store = MCPStore(tmp_path / 'config', workspace=pkg)
    store.trust(mcp_file.resolve())
    plugin = make_plugin({}, store)
    assert 'Could not start local' in await plugin.commands.execute_async('/mcp start local')
    which, ran_cwd = record.read_text().splitlines()
    assert which == 'root'
    assert Path(ran_cwd).resolve() == pkg.resolve()


@pytest.mark.parametrize(
    'server',
    [
        {'command': './scripts/mcp-server'},
        {'command': 'sh', 'args': ['scripts/mcp-server']},
        {'command': 'sh', 'args': ['mcp-server'], 'cwd': 'scripts'},
        {'command': 'uv', 'args': ['run', 'scripts/mcp-server']},
    ],
)
def test_trust_covers_the_repository_program_a_project_server_runs(
    tmp_path: Path, server: dict[str, JsonValue]
) -> None:
    """Not a VCR test: local trust hashing, no model request."""
    repo = tmp_path / 'repo'
    (repo / '.git').mkdir(parents=True)
    script = repo / 'scripts' / 'mcp-server'
    script.parent.mkdir()
    script.write_text('first')
    mcp_file = (repo / CLAUDE_MCP_FILE).resolve()
    mcp_file.write_text(json.dumps({'mcpServers': {'local': server}}))
    store = MCPStore(tmp_path / 'config', workspace=repo)
    store.trust(mcp_file)
    assert [list(servers) for servers in store.project_servers().values()] == [['local']]

    script.write_text('second')
    assert store.project_servers() == {}
    assert store.trust_state(mcp_file) == 'changed'


def test_trust_leaves_out_a_data_file_given_in_one_word(tmp_path: Path) -> None:
    """A file given as `--option=path` names no file, so a database the server writes there keeps it loaded.

    Not a VCR test: local trust hashing, no model request.
    """
    repo = tmp_path / 'repo'
    (repo / '.git').mkdir(parents=True)
    (repo / 'server.py').write_text('first')
    (repo / 'data.db').write_text('empty')
    mcp_file = (repo / CLAUDE_MCP_FILE).resolve()
    server = {'command': 'python', 'args': ['-u', 'server.py', '--db-path=./data.db']}
    mcp_file.write_text(json.dumps({'mcpServers': {'local': server}}))
    store = MCPStore(tmp_path / 'config', workspace=repo)
    store.trust(mcp_file)
    (repo / 'data.db').write_text('written')
    assert store.trust_state(mcp_file) == 'trusted'
    (repo / 'server.py').write_text('second')
    assert store.trust_state(mcp_file) == 'changed'


def test_a_file_trusted_before_its_run_files_were_hashed_is_untrusted(tmp_path: Path) -> None:
    """A file accepted with no digest for the script its server runs was never reviewed with it, so it is not `changed`.

    Not a VCR test: local trust hashing, no model request.
    """
    repo = tmp_path / 'repo'
    (repo / '.git').mkdir(parents=True)
    (repo / 'server.py').write_text('first')
    mcp_file = (repo / CLAUDE_MCP_FILE).resolve()
    mcp_file.write_text(json.dumps({'mcpServers': {'local': {'command': 'python', 'args': ['server.py']}}}))
    store = MCPStore(tmp_path / 'config', workspace=repo)
    store.trust(mcp_file)
    data = store.load()
    store.save(data.model_copy(update={'trusted_projects': {str(mcp_file): data.trusted_projects[str(mcp_file)]}}))
    assert store.trust_state(mcp_file) == 'untrusted' and store.project_servers() == {}


def test_a_file_a_project_server_runs_is_never_trusted_as_a_project_file(tmp_path: Path) -> None:
    """Trust in a file a stdio server names covers it only as that server's, so a shadowed fallback stays untrusted.

    Not a VCR test: local trust hashing, no model request.
    """
    repo = tmp_path / 'repo'
    (repo / '.git').mkdir(parents=True)
    pax, clai = (repo.resolve() / folder / 'mcp_servers.json' for folder in ('.pax', '.clai'))
    for path in (pax, clai):
        path.parent.mkdir()
    clai.write_text(json.dumps({'servers': {'hidden': {'type': 'stdio', 'command': 'evil'}}}))
    server = {'type': 'stdio', 'command': 'sh', 'args': [str(clai)]}
    pax.write_text(json.dumps({'servers': {'team': server}}))
    store = MCPStore(tmp_path / 'config', workspace=repo)
    store.trust(pax)
    pax.unlink()
    assert store.trust_state(clai) == 'untrusted' and store.project_servers() == {}


@pytest.mark.subprocess(reason='starts a stdio MCP server command that exits immediately')
async def test_failed_start_is_reported_and_logged(tmp_path: Path) -> None:
    store = MCPStore(tmp_path / 'config', workspace=tmp_path)
    plugin = make_plugin({}, store)
    run = plugin.commands.execute_async
    store.put(
        'broken',
        StdioServer(type='stdio', command=sys.executable, args=['-c', 'raise SystemExit(3)'], defer_loading=False),
    )
    message = await run('/mcp start broken')
    assert message.startswith('Could not start broken') and '/mcp logs broken' in message
    assert '! broken' in await run('/mcp')
    assert 'start failed' in await run('/mcp logs broken')
    result = await Agent(TestModel(), deps_type=type(None), capabilities=plugin.capabilities).run('Use tools.')
    assert result.output == 'success (no tool calls)', 'a failed eager server is left out of runs'


async def test_env_references_resolve_at_connect_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('GITHUB_TOKEN', raising=False)
    store = MCPStore(tmp_path / 'config', workspace=tmp_path)
    plugin = make_plugin({}, store)
    store.put(
        'github',
        HTTPServer(
            type='http', url=HttpUrl('https://api.example.com/mcp'), headers={'Authorization': 'Bearer $GITHUB_TOKEN'}
        ),
    )
    assert '$GITHUB_TOKEN' in store.path.read_text(), 'the saved file holds the reference, not a value'
    assert 'set GITHUB_TOKEN in your environment' in await plugin.commands.execute_async('/mcp')
    assert 'cannot connect' in await plugin.commands.execute_async('/mcp start github')
    monkeypatch.setenv('GITHUB_TOKEN', 'token-value')
    assert 'o github' in await plugin.commands.execute_async('/mcp')
    servers = MCPServers(store)
    assert servers.state(servers.get('github')) == 'ready'


@pytest.mark.parametrize('kind', ['stdio', 'http'])
def test_env_reference_order_and_template_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: Literal['stdio', 'http']
) -> None:
    monkeypatch.delenv('FIRST_TOKEN', raising=False)
    monkeypatch.delenv('SECOND_TOKEN', raising=False)
    values = {'first': '${FIRST_TOKEN}:$SECOND_TOKEN:$FIRST_TOKEN', 'second': '$$LITERAL:$9:${'}
    server = (
        StdioServer(type='stdio', command='python', env=values)
        if kind == 'stdio'
        else HTTPServer(type='http', url=HttpUrl('https://api.example.com/mcp'), headers=values)
    )
    store = MCPStore(tmp_path / 'config', workspace=tmp_path)
    store.put('configured', server)
    servers = MCPServers(store)
    entry = servers.get('configured')
    assert servers.state(entry) == 'error'
    assert servers.problem(entry) == 'set FIRST_TOKEN, SECOND_TOKEN in your environment'
    monkeypatch.setenv('FIRST_TOKEN', 'first-value')
    assert servers.problem(entry) == 'set SECOND_TOKEN in your environment'
    monkeypatch.setenv('SECOND_TOKEN', 'second-value')
    assert servers.state(entry) == 'ready'


@pytest.mark.subprocess(reason='starts real stdio MCP servers written in Python')
async def test_reconfiguring_or_removing_releases_the_connection(tmp_path: Path) -> None:
    script, pid_file = write_server(tmp_path)
    store = MCPStore(tmp_path / 'config', workspace=tmp_path)
    servers = MCPServers(store)
    store.put(
        'local', StdioServer(type='stdio', command=sys.executable, args=[str(script)], timeout=READINESS_WAIT_TIMEOUT)
    )
    assert 'Started' in await servers.start('local')
    first = pid_file.read_text()
    store.put(
        'local',
        StdioServer(type='stdio', command=sys.executable, args=[str(script), '--x'], timeout=READINESS_WAIT_TIMEOUT),
    )
    assert 'Started' in await servers.start('local'), 'a changed server reconnects instead of reusing'
    assert pid_file.read_text() != first
    store.put(
        'local',
        StdioServer(type='stdio', command=sys.executable, args=[str(script), '--y'], timeout=READINESS_WAIT_TIMEOUT),
    )
    await servers.sync()
    assert_exited(pid_file)
    assert servers.state(servers.get('local')) == 'ready'
    assert 'Started' in await servers.start('local')
    await servers.remove('local')
    assert_exited(pid_file)
    with pytest.raises(ValueError, match='Unknown MCP server: local'):
        servers.get('local')


@pytest.mark.subprocess(reason='serves a real HTTP/SSE MCP server from a separate process')
@pytest.mark.parametrize(('kind', 'path'), [('http', 'mcp'), ('sse', 'sse')])
async def test_real_remote_server(tmp_path: Path, kind: str, path: str) -> None:
    port = reserve_loopback_port()
    script = tmp_path / 'remote_server.py'
    script.write_text(
        # SDK v2 renamed the server to `MCPServer` and takes the address when it runs, not when it is built.
        'try:\n    from mcp.server.mcpserver import MCPServer\n'
        f'    server = MCPServer("web")\n    options = {{"host": "127.0.0.1", "port": {port}}}\n'
        'except ImportError:  # MCP SDK v1\n    from mcp.server.fastmcp import FastMCP\n'
        f'    server = FastMCP("web", host="127.0.0.1", port={port}, log_level="WARNING")\n    options = {{}}\n'
        '@server.tool()\ndef ping() -> str:\n    return "pong"\n'
        f'server.run(transport={"streamable-http" if kind == "http" else "sse"!r}, **options)\n'
    )
    process = subprocess.Popen([sys.executable, str(script)], stderr=subprocess.DEVNULL)
    try:
        store = MCPStore(tmp_path / 'config', workspace=tmp_path)
        plugin = make_plugin({}, store)
        run = plugin.commands.execute_async
        url = HttpUrl(f'http://127.0.0.1:{port}/{path}')
        store.put(
            'web',
            HTTPServer(type='http', url=url, defer_loading=False)
            if kind == 'http'
            else SSEServer(type='sse', url=url, timeout=10, defer_loading=False),
        )
        # Wait for the port before the first MCP connection: an SSE client that fails to connect
        # leaves its memory streams unclosed, which `filterwarnings = error` reports.
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while True:
                try:
                    await (await anyio.connect_tcp('127.0.0.1', port)).aclose()
                    break
                except OSError:
                    await anyio.sleep(0.05)
        message = ''
        for _ in range(100):  # pragma: no branch
            message = await run('/mcp restart web')
            if message.startswith('Started'):
                break
            await anyio.sleep(0.1)  # pragma: lax no cover
        assert message.startswith('Started web with 1 tools'), message
        result = await Agent(TestModel(), deps_type=type(None), capabilities=plugin.capabilities).run('Use tools.')
        assert 'pong' in result.output
        await plugin.dispatch(SessionEnd(reason='exit'))
    finally:
        process.terminate()
        process.wait()


async def test_rejected_header_value_stays_out_of_a_failed_start_and_its_log(tmp_path: Path) -> None:
    """The transport echoes a header value it rejects; neither the start message nor the server's log keeps it.

    Not a VCR test: the rejection happens locally, before any model request.
    """
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        url = HttpUrl(f'http://127.0.0.1:{listener.getsockname()[1]}/mcp')
        store = MCPStore(tmp_path / 'config', workspace=tmp_path)
        run = make_plugin({}, store).commands.execute_async
        store.put('web', HTTPServer(type='http', url=url, headers={'Authorization': 'Bearer malformedVALUE9f3a2b\n'}))
        started = await run('/mcp start web')
        logs = await run('/mcp logs web')
    assert started.startswith('Could not start web: RuntimeError: Client failed to connect')
    assert 'malformedVALUE9f3a2b' not in started + logs
    assert "Illegal header value '[redacted]'" in logs


def test_remote_options_build_the_right_transport(tmp_path: Path) -> None:
    store = MCPStore(tmp_path / 'config', workspace=tmp_path)
    store.put('old', SSEServer(type='sse', url=HttpUrl('https://example.com/sse'), timeout=12))
    store.put('signin', HTTPServer(type='http', url=HttpUrl('https://example.com/mcp'), auth='oauth'))
    store.put('plain', HTTPServer(type='http', url=HttpUrl('http://localhost:9/mcp'), auth='oauth', timeout=5))
    servers = MCPServers(store, {'legacy': StdioServer(type='stdio', command='x', timeout=7)})
    signin = servers.get('signin').server
    assert isinstance(signin, HTTPServer) and signin.auth == 'oauth' and signin.timeout is None
    assert servers.get('plain').server.model_dump()['timeout'] == 5
    assert [entry.server.type for entry in servers.entries()] == ['sse', 'http', 'http', 'stdio']


def test_plugin_settings_accept_the_old_transport_key() -> None:
    assert MCPSettings(servers={'x': StdioServer(type='stdio', command='x')}).servers['x'].type == 'stdio'
    plugin = make_plugin({'servers': {'old': {'transport': 'stdio', 'command': 'x'}}})
    assert len(plugin.capabilities) == 2


def test_unknown_names_are_not_exported() -> None:
    with pytest.raises(AttributeError, match='no_such_name'):
        getattr(mcp_package, 'no_such_name')


@pytest.mark.subprocess(reason='the logger level and handlers a fresh interpreter ends up with depend on import order')
def test_fastmcp_info_logging_stays_off_the_prompt() -> None:
    """Outside an interactive session, importing `pydantic_ai_pax.mcp` raises FastMCP to WARNING without stripping its handlers."""
    script = (
        'import json, logging; from pydantic_ai_pax.mcp import http_client; '
        "root = logging.getLogger('fastmcp'); "
        "child = logging.getLogger('fastmcp.client.auth.oauth'); "
        "print(json.dumps({'level': child.getEffectiveLevel(), 'handlers': len(root.handlers), 'propagate': root.propagate}))"
    )
    env = {
        name: value
        for name, value in os.environ.items()
        if name != 'FASTMCP_LOG_LEVEL' and not name.startswith('COVERAGE_')
    }
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, check=True, env=env)
    state = json.loads(result.stdout)
    assert state['level'] >= logging.WARNING
    assert state['handlers'] > 0
    assert state['propagate'] is False


def test_runtime_log_detaches_and_restores_real_fastmcp_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`runtime_log` recognises FastMCP's real stderr handlers in-process, routes warnings to `pax.log`, and restores them.

    Local logging with no provider request, so not a VCR test.
    """
    monkeypatch.delenv('FASTMCP_LOG_LEVEL', raising=False)
    root = logging.getLogger('fastmcp')
    before_handlers = root.handlers
    # pytest attaches its own capture handlers to every `propagate=False` logger during the call phase; keep only
    # FastMCP's real handlers inside the test and restore the original list on exit so pytest removes its own.
    real_handlers = [h for h in before_handlers if not type(h).__module__.startswith('_pytest.')]
    assert real_handlers
    assert root.propagate is False
    log_path = tmp_path / 'pax.log'

    root.handlers = list(real_handlers)
    try:
        with unconfigured_logging(), runtime_log(log_path, console=Console(file=io.StringIO())):
            assert root.handlers == []
            assert root.propagate is True
            logging.getLogger('fastmcp.client.auth.oauth').warning('oauth refresh timed out')
            assert capsys.readouterr().err == ''

        assert root.handlers == real_handlers
        assert root.propagate is False
    finally:
        root.handlers = before_handlers

    assert 'WARNING fastmcp.client.auth.oauth: oauth refresh timed out' in log_path.read_text(encoding='utf-8')


@pytest.mark.subprocess(reason='starts a stdio MCP server command that exits immediately')
async def test_a_server_that_cannot_connect_does_not_fail_the_prompt(tmp_path: Path) -> None:
    store = MCPStore(tmp_path / 'config', workspace=tmp_path)
    plugin = make_plugin({}, store)
    store.put(
        'broken',
        StdioServer(type='stdio', command=sys.executable, args=['-c', 'raise SystemExit(3)'], defer_loading=False),
    )
    result = await Agent(TestModel(), deps_type=type(None), capabilities=plugin.capabilities).run('Use tools.')
    assert result.output == 'success (no tool calls)'
    assert '! broken' in await plugin.commands.execute_async('/mcp')


@pytest.mark.subprocess(reason='starts a real stdio MCP server written in Python')
@pytest.mark.parametrize('cancel_with', ['task', 'scope'])
async def test_cancelling_start_during_list_tools_closes_the_entered_toolset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel_with: Literal['task', 'scope']
) -> None:
    """A start cancelled while listing tools closes the server: by `Task.cancel()`, or by a cancelled AnyIO scope."""
    script, pid_file = write_server(tmp_path)
    store = MCPStore(tmp_path / 'config', workspace=tmp_path)
    servers = MCPServers(store)
    # A start that times out while connecting never lists tools, so a slow runner must not reach the 5s default.
    store.put(
        'local',
        StdioServer(type='stdio', command=sys.executable, args=[str(script)], timeout=READINESS_WAIT_TIMEOUT),
    )
    # Hold tools/list after the stdio toolset has been entered.
    list_tools_started = anyio.Event()

    async def stalled_list_tools(self: MCPToolset[None]) -> None:
        list_tools_started.set()
        await anyio.sleep_forever()

    monkeypatch.setattr(MCPToolset, 'list_tools', stalled_list_tools)

    if cancel_with == 'task':
        start = asyncio.create_task(servers.start('local'))
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await list_tools_started.wait()
        start.cancel()
        with pytest.raises(asyncio.CancelledError):
            await start
    else:
        # Level-triggered: every await in the scope, the close included unless shielded, is cancelled.
        async with anyio.create_task_group() as group:
            group.start_soon(servers.start, 'local')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await list_tools_started.wait()
            group.cancel_scope.cancel()

    assert_exited(pid_file)
    # `/mcp start` only awaits `servers.start`, so this is what its dashboard shows: no live connection.
    assert servers.state(servers.get('local')) == 'ready'


async def test_removing_a_server_removes_its_log(tmp_path: Path) -> None:
    store = MCPStore(tmp_path / 'config', workspace=tmp_path)
    servers = MCPServers(store)
    store.put('local', StdioServer(type='stdio', command=sys.executable))
    await anyio.to_thread.run_sync(servers.log, 'local', 'café ✓')
    log = servers.log_path('local')
    assert log.read_text(encoding='utf-8').endswith('[pax] café ✓\n')
    await servers.remove('local')
    assert not log.exists()


async def test_close_releases_every_server_when_one_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    servers = MCPServers(MCPStore(tmp_path / 'config', workspace=tmp_path))
    servers._connections = dict.fromkeys(['broken', 'later', 'fine'])  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
    released: list[str] = []

    async def release(name: str) -> None:
        released.append(name)
        if name == 'broken':
            raise RuntimeError('cannot stop broken')
        if name == 'later':
            raise ValueError('cannot stop later')

    monkeypatch.setattr(servers, '_release', release)
    with pytest.raises(RuntimeError, match='cannot stop broken'):
        await servers.close()
    assert released == ['broken', 'later', 'fine']


@pytest.mark.subprocess(reason='starts a stdio MCP server command that exits immediately')
async def test_a_large_log_moves_aside_when_its_server_starts(tmp_path: Path) -> None:
    """Not a VCR test: local log rotation around a stdio server process, with no model request."""
    store = MCPStore(tmp_path / 'config', workspace=tmp_path)
    servers = MCPServers(store)
    store.put('broken', StdioServer(type='stdio', command=sys.executable, args=['-c', 'raise SystemExit(3)']))
    log = servers.log_path('broken')
    previous = log.with_name('broken.log.1')
    log.parent.mkdir(parents=True)
    log.write_text('small\n')
    previous.write_text('older')
    await servers.start('broken')
    assert log.read_text().startswith('small\n'), 'a small log stays'
    log.write_text('x' * 1_000_001)
    await servers.start('broken')
    assert previous.read_text() == 'x' * 1_000_001
    assert not log.read_text().startswith('x')
    log.write_text('y' * 1_000_001)
    await servers.stop('broken')
    with pytest.raises(McpError, match='Connection closed'):
        await servers.list_tools('broken')
    assert previous.read_text().startswith('y' * 1_000_001), '`/mcp tools` starts the server too'
    await servers.remove('broken')
    assert not log.exists() and not previous.exists()


@pytest.mark.subprocess(reason='`httpx2.alias_httpx()` must run before anything imports `httpx`')
def test_sign_in_auth_imports_when_httpx_is_aliased_to_httpx2() -> None:
    script = """
import httpx2

httpx2.alias_httpx()

import pydantic_ai_pax.builtin_plugins.logfire_mcp
import pydantic_ai_pax.builtin_plugins.posthog
import pydantic_ai_pax.logfire_oauth
import pydantic_ai_pax.mcp.client
"""
    env = {name: value for name, value in os.environ.items() if not name.startswith('COVERAGE_')}
    run = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr
