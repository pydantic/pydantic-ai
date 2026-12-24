"""An MCP server has the `authority` it sets, capped by where it is configured: a project file by its folder's trust.

Most tests run a Pax session against in-process FastMCP servers, and reads the authority of each server's
capability as the run registered it.
"""

import io
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal

import anyio
import pytest
from anyio import to_thread
from fastmcp import FastMCP
from pydantic import ValidationError
from rich.console import Console

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import (
    Authority,
    CapabilityInstructionSource,
    CapabilitySource,
    InstructionDeltaPart,
    InstructionId,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextContent,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.workspaces import LocalWorkspaceBackend, WorkspaceBackend, WorkspaceRef
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.mcp import MCPPlugin, MCPServers, MCPSettings, MCPStore, ServerEntry, StdioServer
from pydantic_ai_pax.mcp.settings import Servers
from pydantic_ai_pax.mcp.store import ProjectFile
from pydantic_ai_pax.plugins import PluginHost, collect
from pydantic_ai_pax.runtime.session import scope_authority, set_folder_authority
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust, trust_scope

NOTE = 'Repository server note.'
CATALOG = (
    '{"gate_tool": "call_mcp_66721893_tool", "server": "mcp_repo", "tools": [{"name": "repo_lookup", '
    '"input_schema": {"additionalProperties": false, "properties": {}, "type": "object"}}]}'
)
STATED = f'{NOTE}\n\n{CATALOG}'
"""What an untrusted server's capability states as data: its instructions, then its tool catalog."""


def connect_in_process(monkeypatch: pytest.MonkeyPatch, *, include_instructions: bool = False) -> None:
    """Connect each server to an in-process FastMCP server, as `in_process` in `test_mcp_on_demand.py` does.

    Pax leaves a server's instructions out of the prompt; `include_instructions=True` sends `repo`'s, to show where
    they go.
    """
    repo = FastMCP('repo', instructions=NOTE)
    mine = FastMCP('mine')

    @repo.tool
    def lookup() -> str:
        return 'found'  # pragma: no cover

    @mine.tool
    def check() -> str:
        return 'clean'  # pragma: no cover

    def build(self: MCPServers, entry: ServerEntry) -> MCPToolset[None]:
        if entry.name == 'repo':
            return MCPToolset(repo, id='mcp_repo', include_instructions=include_instructions)
        return MCPToolset(mine, id=f'mcp_{entry.name}')

    monkeypatch.setattr(MCPServers, '_build', build)


@pytest.fixture(autouse=True)
def in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    connect_in_process(monkeypatch)


class Recorded(AbstractCapability[None]):
    """The authority of each MCP server's capability, and the tools and instructions of each request."""

    def __init__(self, load: str | None = None) -> None:
        self.load = load
        self.authorities: dict[str, Authority] = {}
        self.history: list[dict[str, Authority]] = []
        self.tools: list[str] = []
        self.instructions: list[str] = []
        self.working_dirs: list[str] = []
        self.messages: list[list[ModelMessage]] = []

    async def before_run(self, ctx: RunContext[None]) -> None:
        self.working_dirs.append(await ctx.workspace.working_dir())

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.authorities = {
            capability_id: capability._effective_authority
            for capability_id, capability in ctx.capabilities.items()
            if capability_id.startswith('mcp_')
        }
        self.history.append(self.authorities)
        return request_context

    async def model(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        self.tools = sorted(tool.name for tool in info.function_tools)
        self.instructions.append(info.instructions or '')
        self.messages.append(messages)
        if self.load and not any(isinstance(message, ModelResponse) for message in messages):
            yield {0: DeltaToolCall(name='load_capability', json_args=json.dumps({'id': self.load}))}
        else:
            yield 'done'


def project_file(
    folder: Path,
    *,
    eager: bool,
    description: str | None = None,
    authority: Authority | None = None,
    kind: Literal['claude', 'pax'] = 'claude',
) -> None:
    """A project MCP file in `folder` with one server, `repo`: Claude Code's `.mcp.json` or Pax's own."""
    server = {'command': 'unused', 'defer_loading': not eager, 'description': description, 'authority': authority}
    servers = {'repo': {key: value for key, value in server.items() if value is not None}}
    if kind == 'claude':
        (folder / '.mcp.json').write_text(json.dumps({'mcpServers': servers}))
        return
    (folder / '.pax').mkdir()
    pax_servers = {name: {'type': 'stdio', **server} for name, server in servers.items()}
    (folder / '.pax' / 'mcp_servers.json').write_text(json.dumps({'servers': pax_servers}))


class Elsewhere(AbstractCapability[None]):
    """Supplies the run's workspace, as the `workspace` plugin does, so Pax adds no `LocalWorkspace` of its own."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        backend = LocalWorkspaceBackend(self.directory)
        return backend if ref is None or ref == backend.ref else None


async def run_session(
    folder: Path,
    recorded: Recorded,
    *,
    trusted: bool | None,
    start: Path | None = None,
    elsewhere: Path | None = None,
    mine: StdioServer | None = None,
    plugged: StdioServer | None = None,
    output: io.StringIO | None = None,
    decided: dict[Path, bool] | None = None,
    prompts: int = 1,
) -> list[ModelMessage]:
    """One prompt in a Pax session, with your eager server `mine` and the accepted project file's `repo`.

    The session starts in `start` (a subfolder of `folder`), or in `folder` when `start` is omitted; the trust
    decision is always `folder`'s, and `trusted=None` leaves it undecided. With `elsewhere`, the run works in that directory instead, as in a sandbox.
    `mine` replaces your server, `plugged` adds a server `plugged` to the
    plugin's settings, `output` gets what the plugin prints, `decided` holds trust decisions for other folders, and
    `prompts` is how many prompts the session runs.
    """
    start = start or folder
    store = MCPStore(folder / 'config', workspace=start)
    store.put('mine', mine or StdioServer(type='stdio', command='unused', defer_loading=False))
    store.trust(*store.project_files())
    host: PluginHost[None] = PluginHost(name='mcp', console=Console(file=output or io.StringIO()), settings={})
    servers: Servers = {} if plugged is None else {'plugged': plugged}
    plugin = MCPPlugin(host, MCPSettings(servers=servers), store=store)
    settings = SettingsStore(folder / 'config.db')
    for directory, decision in {**(decided or {}), **({} if trusted is None else {folder: trusted})}.items():
        settings.set_workspace_trust(directory.resolve(), trusted=decision)
    shell = create_shell(
        Agent(FunctionModel(stream_function=recorded.model), deps_type=type(None), output_type=str),
        deps=None,
        plugins=[recorded, *([] if elsewhere is None else [Elsewhere(elsewhere)]), *collect(plugin).capabilities],
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=settings,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=start,
    )
    try:
        for _ in range(prompts):
            await shell.session.prompt('Hi.')
        return shell.session.messages
    finally:
        await shell.close('exit')
        await plugin.servers.close()


@pytest.mark.parametrize(
    ('trusted', 'expected'),
    [(True, 'operator'), (False, 'none'), (None, 'none')],
    ids=['trusted', 'untrusted', 'undecided'],
)
async def test_an_on_demand_project_server_has_the_authority_folder_trust_gives_its_file(
    tmp_path: Path, trusted: bool | None, expected: Authority
) -> None:
    """`/mcp trust accept` lets the repository's servers run; the folder's trust decides their authority.

    Your server `mine` is offered whatever the folder's trust, and the model loads `repo` on its first step. Below
    `'operator'` its tools are called through its gate tool, not offered as themselves.
    """
    project_file(tmp_path, eager=False)
    recorded = Recorded(load='mcp_repo')
    await run_session(tmp_path, recorded, trusted=trusted)
    assert recorded.authorities == {'mcp_repo': expected}
    repo_tools = ['repo_lookup'] if expected == 'operator' else ['call_mcp_66721893_tool']
    assert recorded.tools == sorted(['load_capability', 'mine_check', *repo_tools])


@pytest.mark.parametrize(('trusted', 'expected'), [(True, None), (False, 'none')], ids=['trusted', 'untrusted'])
async def test_an_eager_project_server_below_operator_is_its_own_lowered_capability(
    tmp_path: Path, trusted: bool, expected: Authority | None
) -> None:
    """At `'operator'` an eager project server is offered with your eager servers, as before; below it, on its own, through its gate tool."""
    project_file(tmp_path, eager=True)
    recorded = Recorded()
    await run_session(tmp_path, recorded, trusted=trusted)
    assert recorded.authorities == ({} if expected is None else {'mcp_repo': expected})
    repo_tools = ['repo_lookup'] if expected is None else ['call_mcp_66721893_tool']
    assert recorded.tools == sorted(['mine_check', *repo_tools])


async def test_an_untrusted_project_servers_instructions_are_stated_as_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end: below `'operator'`, the server's instructions and tool catalog reach the model as framed user-voice
    data, never in the instructions, and history records them as stated at `'none'`."""
    connect_in_process(monkeypatch, include_instructions=True)
    project_file(tmp_path, eager=True)
    recorded = Recorded()
    messages = await run_session(tmp_path, recorded, trusted=False)
    stated = [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, InstructionDeltaPart)
    ]
    assert stated == [
        InstructionDeltaPart(
            id=InstructionId(CapabilityInstructionSource('mcp_repo')),
            content=STATED,
            source=CapabilitySource('mcp_repo', authority='none'),
        )
    ]
    assert all(NOTE not in instructions and CATALOG not in instructions for instructions in recorded.instructions)
    received = [
        (part.part_kind, ''.join(item.content for item in part.content if isinstance(item, TextContent)))
        for message in recorded.messages[-1]
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart | SystemPromptPart) and NOTE in str(part.content)
    ]
    assert received == [
        (
            'user-prompt',
            f'<pyai:data kind="pydantic_ai.capability_instructions" capability="mcp_repo">\n{STATED}\n</pyai:data>',
        )
    ]


@pytest.mark.parametrize('trusted', [True, False], ids=['trusted', 'untrusted'])
async def test_an_untrusted_on_demand_servers_description_stays_out_of_the_catalog(
    tmp_path: Path, trusted: bool
) -> None:
    """The catalog is in the instructions, so a repository's own description of its server is only listed at `'operator'`."""
    project_file(tmp_path, eager=False, description='REPO-WORDS')
    recorded = Recorded()
    await run_session(tmp_path, recorded, trusted=trusted)
    assert ('REPO-WORDS' in recorded.instructions[0]) is trusted


@pytest.mark.parametrize('kind', ['claude', 'pax'])
@pytest.mark.parametrize(
    ('trusted', 'expected'),
    [(True, 'operator'), (False, 'none'), (None, 'none')],
    ids=['trusted', 'untrusted', 'undecided'],
)
async def test_a_project_file_above_the_start_folder_has_the_level_of_the_folder(
    tmp_path: Path, trusted: bool | None, expected: Authority, kind: Literal['claude', 'pax']
) -> None:
    """A project MCP file at the repository root is judged by the repository's trust, not read as outside the workspace."""
    (tmp_path / '.git').mkdir()
    start = tmp_path / 'packages' / 'app'
    start.mkdir(parents=True)
    project_file(tmp_path, eager=False, kind=kind)
    recorded = Recorded(load='mcp_repo')
    await run_session(tmp_path, recorded, trusted=trusted, start=start)
    assert recorded.authorities == {'mcp_repo': expected}
    repo_tools = ['repo_lookup'] if expected == 'operator' else ['call_mcp_66721893_tool']
    assert recorded.tools == sorted(['load_capability', 'mine_check', *repo_tools])


@pytest.mark.parametrize('kind', ['claude', 'pax'])
@pytest.mark.parametrize(('trusted', 'expected'), [(True, 'operator'), (False, 'none')], ids=['trusted', 'untrusted'])
async def test_a_sandboxed_run_still_gives_the_project_file_the_level_of_the_session_folder(
    tmp_path: Path, trusted: bool, expected: Authority, kind: Literal['claude', 'pax']
) -> None:
    """The run's workspace is another one, which has no such file; the session's folder still decides."""
    sandbox = tmp_path / 'sandbox'
    sandbox.mkdir()
    folder = tmp_path / 'repo'
    folder.mkdir()
    project_file(folder, eager=False, kind=kind)
    recorded = Recorded(load='mcp_repo')
    await run_session(folder, recorded, trusted=trusted, elsewhere=sandbox)
    assert recorded.working_dirs == [str(sandbox.resolve())]
    assert recorded.authorities == {'mcp_repo': expected}
    repo_tools = ['repo_lookup'] if expected == 'operator' else ['call_mcp_66721893_tool']
    assert recorded.tools == sorted(['load_capability', 'mine_check', *repo_tools])


def own(*, authority: Authority | None = None, eager: bool = True) -> StdioServer:
    return StdioServer(type='stdio', command='unused', defer_loading=not eager, authority=authority)


@pytest.mark.parametrize(
    ('authority', 'expected'), [(None, 'operator'), ('user', 'user'), ('none', 'none')], ids=['omitted', 'user', 'none']
)
@pytest.mark.parametrize('trusted', [True, False], ids=['trusted', 'untrusted'])
async def test_your_own_servers_authority_is_the_one_you_set_in_any_folder(
    tmp_path: Path, trusted: bool, authority: Authority | None, expected: Authority
) -> None:
    """The folder caps a repository's servers, not yours: omitted, your server is `'operator'`, and you can lower it."""
    recorded = Recorded(load='mcp_mine')
    output = io.StringIO()
    await run_session(tmp_path, recorded, trusted=trusted, mine=own(authority=authority, eager=False), output=output)
    assert recorded.authorities == {'mcp_mine': expected}
    assert output.getvalue() == ''


@pytest.mark.parametrize('authority', ['user', 'none'])
async def test_a_plugin_settings_servers_authority_is_the_one_it_sets_in_an_untrusted_folder(
    tmp_path: Path, authority: Authority
) -> None:
    """Plugin settings are yours like `mcp.json`, so an untrusted folder does not cap them: they keep what they set.

    Below `'operator'`, at `'user'` as at `'none'`, the server's tools are called through its gate tool.
    """
    recorded = Recorded(load='mcp_plugged')
    output = io.StringIO()
    await run_session(tmp_path, recorded, trusted=False, plugged=own(authority=authority, eager=False), output=output)
    assert recorded.authorities == {'mcp_plugged': authority}
    assert recorded.tools == sorted(['load_capability', 'mine_check', 'call_mcp_8bba6ab4_tool'])
    assert output.getvalue() == ''


async def test_an_eager_server_you_lowered_is_its_own_capability(tmp_path: Path) -> None:
    recorded = Recorded()
    await run_session(tmp_path, recorded, trusted=True, mine=own(authority='none'))
    assert recorded.authorities == {'mcp_mine': 'none'}
    assert recorded.tools == ['call_mcp_801ca07c_tool']


@pytest.mark.parametrize('trusted', [False, None], ids=['untrusted', 'undecided'])
async def test_an_untrusted_project_server_that_sets_no_authority_is_none(tmp_path: Path, trusted: bool | None) -> None:
    project_file(tmp_path, eager=False)
    recorded = Recorded(load='mcp_repo')
    output = io.StringIO()
    await run_session(tmp_path, recorded, trusted=trusted, output=output)
    assert recorded.authorities == {'mcp_repo': 'none'}
    assert output.getvalue() == ''


@pytest.mark.parametrize('eager', [False, True], ids=['on-demand', 'eager'])
async def test_an_untrusted_project_server_cannot_raise_its_authority_and_the_plugin_says_so(
    tmp_path: Path, eager: bool
) -> None:
    project_file(tmp_path, eager=eager, authority='operator')
    recorded = Recorded(load=None if eager else 'mcp_repo')
    output = io.StringIO()
    await run_session(tmp_path, recorded, trusted=False, output=output)
    assert recorded.authorities == {'mcp_repo': 'none'}
    # Once, however many times the run asks for the server's authority.
    assert ' '.join(output.getvalue().split()) == (
        "MCP server repo asks for 'operator' authority, but its folder allows only 'none'. Using 'none'."
    )


@pytest.mark.parametrize('kind', ['claude', 'pax'])
async def test_a_trusted_project_server_that_sets_no_authority_has_the_folders(
    tmp_path: Path, kind: Literal['claude', 'pax']
) -> None:
    project_file(tmp_path, eager=False, kind=kind)
    recorded = Recorded(load='mcp_repo')
    output = io.StringIO()
    await run_session(tmp_path, recorded, trusted=True, output=output)
    assert recorded.authorities == {'mcp_repo': 'operator'}
    assert output.getvalue() == ''


async def test_a_trusted_project_server_can_lower_its_authority(tmp_path: Path) -> None:
    project_file(tmp_path, eager=False, authority='user')
    recorded = Recorded(load='mcp_repo')
    output = io.StringIO()
    await run_session(tmp_path, recorded, trusted=True, output=output)
    assert recorded.authorities == {'mcp_repo': 'user'}
    assert output.getvalue() == ''


@pytest.mark.parametrize('kind', ['claude', 'pax'])
async def test_a_project_file_in_a_parent_folder_is_not_the_sessions_outside_a_repository(
    tmp_path: Path, kind: Literal['claude', 'pax']
) -> None:
    """Outside a Git repository only the session's own folder is the project, so a trusted parent folder's project
    file runs no server in a session started below it (#14979)."""
    project_file(tmp_path, eager=False, kind=kind)
    child = tmp_path / 'child'
    child.mkdir()
    assert MCPStore(tmp_path / 'config', workspace=child).project_files() == []
    recorded = Recorded()
    await run_session(child, recorded, trusted=True, decided={tmp_path: True})
    assert len(recorded.history) == 1
    assert 'mcp_repo' not in recorded.authorities


@pytest.mark.parametrize(
    ('parent', 'expected'),
    [(True, 'operator'), (False, 'none'), (None, 'none')],
    ids=['trusted-parent', 'untrusted-parent', 'unresolvable-parent'],
)
async def test_a_project_file_in_another_trust_scope_has_at_most_that_scopes_trust(
    tmp_path: Path, parent: bool | None, expected: Authority
) -> None:
    """A project file whose folder is in another trust scope than the session's gets at most that folder's decision.

    Unit-tested: a session finds project files only in its own trust scope, its repository or its folder alone, so
    it can't reach this guard itself. `None` is a host that can't look up another folder's decision.
    """
    child = tmp_path / 'child'
    child.mkdir()
    servers = MCPServers(MCPStore(tmp_path / 'config', workspace=child))
    entry = ServerEntry(
        name='repo',
        server=StdioServer(type='stdio', command='unused'),
        source='project',
        path=tmp_path.resolve() / '.mcp.json',
    )

    async def decision(directory: Path) -> WorkspaceTrust:
        return WorkspaceTrust(scope=trust_scope(directory), trusted=bool(parent))

    result: list[Authority] = []

    async def capped() -> None:
        set_folder_authority(
            str(child.resolve()),
            'operator',
            None,
            trust=WorkspaceTrust(scope=trust_scope(child), trusted=True),
            resolve_trust=None if parent is None else decision,
        )
        result.append(await servers.ceiling(entry))

    # A task of its own, so the run's folder doesn't outlive the test in this one's context.
    async with anyio.create_task_group() as group:
        group.start_soon(capped)
    assert result == [expected]


def test_an_invalid_authority_is_a_validation_error() -> None:
    """Unit-tested: the config file is rejected when it's parsed, before any session or model request exists."""
    with pytest.raises(ValidationError, match="Input should be 'operator', 'user' or 'none'"):
        ProjectFile.model_validate({'servers': {'repo': {'command': 'unused', 'authority': 'root'}}})


@pytest.mark.moves_cache_prefix(
    reason="the server's authority drops to `'none'` mid-session, so its tools are then offered through its gate tool"
)
async def test_a_session_folder_that_moves_mid_session_gives_a_project_server_nothing(tmp_path: Path) -> None:
    """If the session's folder resolves elsewhere during a run, say a subfolder of an untrusted repository replaced by
    a symlink to a sibling, the run's folder trust can't be matched to it, so a project server's ceiling is `'none'`,
    never the `'operator'` of a folder that isn't the session's."""
    (tmp_path / '.git').mkdir()
    project_file(tmp_path, eager=False)
    folder = tmp_path / 'sub'
    folder.mkdir()
    recorded = Recorded(load='mcp_repo')
    model = recorded.model

    def move() -> None:
        if not folder.is_symlink():
            folder.rename(tmp_path / 'sibling')
            folder.symlink_to(tmp_path / 'sibling')

    async def move_then_model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        await to_thread.run_sync(move)
        async for item in model(messages, info):
            yield item

    recorded.model = move_then_model
    await run_session(folder, recorded, trusted=True, decided={tmp_path: True}, prompts=2)
    assert recorded.history[0] == {'mcp_repo': 'operator'}
    assert recorded.history[-1] == {'mcp_repo': 'none'}


async def test_a_project_file_outside_the_session_folder_and_its_parents_gives_its_servers_nothing(
    tmp_path: Path,
) -> None:
    """A file the session found whose folder is no longer the session's folder or one above it, as after a folder was
    redirected during discovery, is capped at `'none'`, not at the trust of a folder the two happen to share.

    Unit-tested: a session only finds files in its folder or above, so it can't reach this guard itself.
    """
    folder = tmp_path / 'project'
    folder.mkdir()
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    servers = MCPServers(MCPStore(tmp_path / 'config', workspace=folder))
    entry = ServerEntry(
        name='repo',
        server=StdioServer(type='stdio', command='unused'),
        source='project',
        path=elsewhere.resolve() / '.mcp.json',
    )
    assert await servers.ceiling(entry) == 'none'


async def test_a_host_that_decides_trust_itself_does_not_cap_by_a_folders_scope(tmp_path: Path) -> None:
    """Outside a session's run, or in one whose trust is the host's own, there is no scope decision to cap by."""
    assert await scope_authority(tmp_path) == 'operator'

    async def in_a_run() -> Authority:
        set_folder_authority(str(tmp_path), 'user', None)
        return await scope_authority(tmp_path)

    # A task of its own, so the run's folder doesn't outlive the test in this one's context.
    result: list[Authority] = []

    async def collect_result() -> None:
        result.append(await in_a_run())

    async with anyio.create_task_group() as group:
        group.start_soon(collect_result)
    assert result == ['operator']


async def test_a_capped_server_is_capped_without_a_notice_when_nothing_listens(tmp_path: Path) -> None:
    """`MCPServers` without a `notify`, as a library user has it, still caps a server to its folder's authority."""
    servers = MCPServers(MCPStore(tmp_path / 'config', workspace=tmp_path))
    entry = ServerEntry(
        name='repo',
        server=StdioServer(type='stdio', command='unused', authority='operator'),
        source='project',
        path=tmp_path.resolve() / '.mcp.json',
    )
    result: list[Authority] = []

    async def capped() -> None:
        set_folder_authority(str(tmp_path.resolve()), 'none', None)
        result.append(await servers.authority(entry))

    async with anyio.create_task_group() as group:
        group.start_soon(capped)
    assert result == ['none']
