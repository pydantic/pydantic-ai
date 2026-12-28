"""`/workspace bubblewrap` wraps the folder Pax works in with harness `BubblewrappedWorkspace`, keeping conversations in place.

This container cannot create user namespaces, so no test runs the real `bwrap`. A fake `bwrap` on `PATH`
records its arguments and runs the command after `--`, so the harness's own launcher, which picks `bwrap`
from `PATH`, runs as it would.
"""

import io
import stat
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent, RunContext
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.agent.wrapper import WrapperAgent
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    CombinedCapability,
    DynamicCapability,
    LocalWorkspace,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import AbstractModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import AuthorityWorkspace, LocalWorkspaceBackend, WorkspaceBackend, WorkspaceRef
from pydantic_ai.workspaces.workspace import workspace_layers
from pydantic_ai_harness import Coder, Shell, SSHWorkspace
from pydantic_ai_harness.bubblewrap_sandbox import BubblewrappedWorkspace, BubblewrapWorkspace
from pydantic_ai_pax import DEFAULT_PLUGINS, Session
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.builtin_plugins import sandbox
from pydantic_ai_pax.builtin_plugins.sandbox import BUBBLEWRAP_INSTRUCTIONS, SandboxPlugin, bubblewrap
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PERMISSIONS_SETTING, Settings, features
from pydantic_ai_pax.config.builtins import STOCK_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import LoadedPlugin, PluginHost, SessionStart, Transcript, TurnStart, load_plugin
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.runtime.session import (
    ConversationWorkspace,
    LocalWrapper,
    ShellLineWorkspace,
    local_workspace_provider,
    runs_unwrapped,
    shell_line_workspace,
    wrapped_shell_line_workspace,
)
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.shell_parts import ShellOutputPart
from pydantic_ai_pax.ui.rendering.status import Status

from ..workspace_fakes import FakeWorkspace

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='bubblewrap and its launcher need a POSIX shell')

FAKE_BWRAP = """#!/bin/sh
printf '%s\\n' "$@" >> {log}
while [ "$1" != -- ]; do shift; done
shift
exec "$@"
"""
"""Records its arguments, one per line, then runs the command after `--` as the wrapper would."""


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    directory = tmp_path / 'project'
    directory.mkdir()
    return directory.resolve()


@pytest.fixture
def bwrap_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake `bwrap` first on `PATH`, on a system that counts as Linux; the file it records its arguments in."""
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    log = tmp_path / 'bwrap.log'
    fake = bin_dir / 'bwrap'
    fake.write_text(FAKE_BWRAP.format(log=log), encoding='utf-8')
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv('PATH', f'{bin_dir}:/usr/bin:/bin')
    # The wrapper reads the home directory, to keep its login files read-only when the folder holds it.
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setattr(bubblewrap, 'bubblewrap_unsupported', lambda: None)
    return log


def load(folder: Path, settings: Mapping[str, JsonValue] | None = None) -> LoadedPlugin[None]:
    host = PluginHost[None](
        name='sandbox',
        console=Console(file=io.StringIO()),
        settings=dict(settings or {}),
        conversation=Transcript(),
        directory=lambda: folder,
        setting={PERMISSIONS_SETTING: 'auto'}.__getitem__,
    )
    return load_plugin(SandboxPlugin, host)


def plugin_of(loaded: LoadedPlugin[None]) -> SandboxPlugin:
    assert isinstance(loaded.plugin, SandboxPlugin)
    return loaded.plugin


class Probe(AbstractCapability[None]):
    """Records what the run's workspace is, and runs one command in it before the model is asked."""

    def __init__(self) -> None:
        self.layers: list[list[type[object]]] = []
        self.refs: list[WorkspaceRef | None] = []

    async def before_run(self, ctx: RunContext[None]) -> None:
        self.layers.append(workspace_layers(ctx.workspace))
        self.refs.append(ctx.workspace.ref)
        result = await ctx.workspace.run('echo made > made.txt', shell=True)
        assert result.exit_code == 0, result.stderr


def session_over(
    loaded: LoadedPlugin[None], folder: Path, *extra: AgentCapability[None]
) -> tuple[Session[None, str], Probe]:
    probe = Probe()
    agent = Agent(TestModel(call_tools=[], custom_output_text='done'), deps_type=type(None))
    session = Session(agent, deps=None, plugins=[*loaded.capabilities, probe, *extra], workspace=folder)
    loaded.host.conversation = session
    return session, probe


async def test_commands_run_in_bubblewrap_around_the_folder(folder: Path, bwrap_log: Path) -> None:
    """The run's workspace is the folder's own, wrapped: its history names the folder, and commands go through `bwrap`."""
    session, probe = session_over(load(folder, {'bubblewrap': True}), folder)
    result = await session.prompt('go')

    assert probe.layers == [[BubblewrapWorkspace, AuthorityWorkspace, LocalWorkspaceBackend]]
    # The wrapper keeps the folder's ref, so the conversation continues in place, with bubblewrap on or off.
    local = WorkspaceRef(provider='local', id=str(folder))
    assert probe.refs == [local]
    assert result.response.workspace_ref == local
    assert (folder / 'made.txt').read_text(encoding='utf-8') == 'made\n'
    args = bwrap_log.read_text(encoding='utf-8').splitlines()
    # The folder is the one writable place, the network is shared (no seccomp filter), and the command runs there.
    bind = args.index('--bind')
    assert args[bind : bind + 3] == ['--bind', str(folder), str(folder)]
    assert '--unshare-net' not in args and '--seccomp' not in args
    assert args[args.index('--chdir') + 1] == str(folder)
    [request] = [message for message in result.new_messages() if isinstance(message, ModelRequest)]
    assert BUBBLEWRAP_INSTRUCTIONS in (request.instructions or '')


async def test_toggling_bubblewrap_mid_conversation_appends_its_instructions(
    folder: Path, bwrap_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The instructions the conversation started with stay put; the bubblewrap sentence is appended, then withdrawn."""
    loaded = load(folder)
    session, _ = session_over(loaded, folder)
    first = await session.prompt('go')
    plugin = plugin_of(loaded)
    monkeypatch.setattr(plugin, 'bubblewrap', lambda: True)
    second = await session.prompt('again')
    monkeypatch.setattr(plugin, 'bubblewrap', lambda: False)
    third = await session.prompt('once more')

    results = (first, second, third)
    requests = [m for result in results for m in result.new_messages() if isinstance(m, ModelRequest)]
    assert requests[0].instructions == requests[1].instructions == requests[2].instructions
    deltas = [
        [part.content for part in request.parts if isinstance(part, InstructionDeltaPart)] for request in requests[1:]
    ]
    assert deltas == [[BUBBLEWRAP_INSTRUCTIONS], [None]]


async def test_a_capability_function_beside_it_keeps_the_folder_wrapped(folder: Path, bwrap_log: Path) -> None:
    """When a capability function might supply the workspace, the folder Pax falls back to is wrapped too."""
    session, probe = session_over(load(folder, {'bubblewrap': True}), folder, lambda ctx: None)
    await session.prompt('go')
    assert probe.layers == [[BubblewrapWorkspace, AuthorityWorkspace, LocalWorkspaceBackend]]
    assert bwrap_log.exists()


@pytest.mark.parametrize('pax_agent', [True, False], ids=['pax-agent', 'chat-launcher'])
async def test_an_agents_own_folder_workspace_is_wrapped(folder: Path, bwrap_log: Path, pax_agent: bool) -> None:
    """Bubblewrap wraps the agent's own `LocalWorkspace` at the folder, as it wraps Pax's, however Pax started."""
    probe = Probe()
    agent = Agent(TestModel(call_tools=[]), deps_type=type(None), capabilities=[LocalWorkspace(folder)])
    loaded = load(folder, {'bubblewrap': True})
    session = Session(agent, deps=None, plugins=[*loaded.capabilities, probe], workspace=folder)
    session.agent_folder = folder if pax_agent else None
    loaded.host.conversation = session
    result = await session.prompt('go')
    assert probe.layers[0][0] is BubblewrapWorkspace and probe.layers[0][-1] is LocalWorkspaceBackend
    assert result.response.workspace_ref == WorkspaceRef(provider='local', id=str(folder))
    assert bwrap_log.exists()


async def test_a_workspace_passed_to_the_run_is_left_alone(folder: Path, bwrap_log: Path) -> None:
    """A `LocalWorkspace` a launcher passes as a plugin isn't the agent's own: a wrapped replacement would clash."""
    probe = Probe()
    loaded = load(folder, {'bubblewrap': True})
    agent = Agent(TestModel(call_tools=[]), deps_type=type(None))
    workspace = LocalWorkspace[None](folder)
    session = Session(agent, deps=None, plugins=[workspace, *loaded.capabilities, probe], workspace=folder)
    loaded.host.conversation = session
    await session.prompt('go')
    assert probe.layers == [[LocalWorkspaceBackend]]


async def test_only_the_workspace_the_run_takes_first_is_wrapped(folder: Path, bwrap_log: Path, tmp_path: Path) -> None:
    """An agent's folder workspace behind another it takes first stays as it is: wrapping it would change which one runs."""
    other = tmp_path / 'other'
    other.mkdir()
    probe = Probe()
    agent = Agent(
        TestModel(call_tools=[]),
        deps_type=type(None),
        capabilities=[LocalWorkspace(other, id='a'), LocalWorkspace(folder, id='b')],
    )
    loaded = load(folder, {'bubblewrap': True})
    session = Session(agent, deps=None, plugins=[*loaded.capabilities, probe], workspace=folder)
    session.agent_folder = folder
    loaded.host.conversation = session
    await session.prompt('go')
    assert probe.layers == [[LocalWorkspaceBackend]]
    assert (other / 'made.txt').exists() and not bwrap_log.exists()


@pytest.mark.parametrize('grouped', [False, True])
async def test_an_agent_that_sandboxes_its_own_workspace_keeps_its_sandbox(
    folder: Path, bwrap_log: Path, grouped: bool
) -> None:
    """Bubblewrap leaves the agent's own wrapper as it is, grouped or not, rather than wrap its workspace again."""
    probe = Probe()
    own = LocalWorkspace[None](folder)
    sandboxed = BubblewrappedWorkspace[None](CombinedCapability([own]) if grouped else own, allow_internet_access=False)
    agent = Agent(TestModel(call_tools=[]), deps_type=type(None), capabilities=[sandboxed])
    loaded = load(folder, {'bubblewrap': True})
    session = Session(agent, deps=None, plugins=[*loaded.capabilities, probe], workspace=folder)
    loaded.host.conversation = session
    await session.prompt('go')
    assert probe.layers == [[BubblewrapWorkspace, LocalWorkspaceBackend]]
    assert '--unshare-net' in bwrap_log.read_text(encoding='utf-8').splitlines()


@pytest.mark.parametrize('pax_agent', [True, False], ids=['pax-agent', 'chat-launcher'])
def test_the_footer_with_an_agents_own_workspace(folder: Path, tmp_path: Path, pax_agent: bool) -> None:
    """`(no sandbox)` while the agent's own `LocalWorkspace` runs commands unwrapped, and only then."""

    def footer(workspace: AbstractCapability[None], loaded: LoadedPlugin[None]) -> str:
        shell = create_shell(
            Agent(TestModel(), deps_type=type(None), capabilities=[workspace]),
            deps=None,
            plugins=loaded.capabilities,
            usage_limits=None,
            console=Console(file=io.StringIO(), force_terminal=False, width=200),
            settings=Settings(model='test', permissions='auto', footer_fields=['permissions']),
            store=SettingsStore(tmp_path / f'config-{len(list(tmp_path.iterdir()))}.db'),
            builtin_plugins=(),
            project=ProjectSettings(),
            headless=True,
            workspace=folder,
            agent_folder=folder if pax_agent else None,
        )
        return shell.status.text()

    own, elsewhere = LocalWorkspace[None](folder), LocalWorkspace[None](tmp_path)
    assert footer(own, load(folder)) == 'auto mode (no sandbox)'
    assert footer(own, load(folder, {'bubblewrap': True})) == 'auto mode'
    # Bubblewrap wraps only the folder Pax picked; a root the agent named elsewhere runs unwrapped.
    assert footer(elsewhere, load(folder, {'bubblewrap': True})) == 'auto mode (no sandbox)'
    assert footer(BubblewrappedWorkspace[None](own), load(folder)) == 'auto mode'
    # Under `--agent`, an agent with no workspace runs no commands; a launcher's gets Pax's own, unwrapped.
    expected = 'auto mode' if pax_agent else 'auto mode (no sandbox)'
    assert footer(AbstractCapability[None](), load(folder)) == expected


async def test_the_footer_with_a_workspace_through_a_link(folder: Path, bwrap_log: Path, tmp_path: Path) -> None:
    """The footer resolves no links, so it learns a root linked into the folder from the run that set it up."""
    link = tmp_path / 'link'
    link.symlink_to(folder)
    loaded = load(folder, {'bubblewrap': True})
    agent = Agent(TestModel(call_tools=[]), deps_type=type(None), capabilities=[LocalWorkspace[None](link)])
    session = Session(agent, deps=None, plugins=loaded.capabilities, workspace=folder)
    loaded.host.conversation = session
    configured = session.configured_capabilities
    assert runs_unwrapped(configured, [], folder=folder, attaches=True, linked=session.linked_root(folder))
    await session.prompt('go')
    assert not runs_unwrapped(configured, [], folder=folder, attaches=True, linked=session.linked_root(folder))
    # Moved elsewhere, the agent's workspace no longer counts as wrapped.
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    assert runs_unwrapped(configured, [], folder=elsewhere, attaches=True, linked=session.linked_root(elsewhere))


async def test_off_by_default(folder: Path, bwrap_log: Path) -> None:
    session, probe = session_over(load(folder), folder)
    result = await session.prompt('go')
    assert probe.layers == [[AuthorityWorkspace, LocalWorkspaceBackend]]
    assert not bwrap_log.exists()
    [request] = [message for message in result.new_messages() if isinstance(message, ModelRequest)]
    assert 'bubblewrap' not in (request.instructions or '')


async def test_a_run_on_another_system_fails_rather_than_run_unwrapped(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bubblewrap, 'bubblewrap_unsupported', lambda: 'Bubblewrap runs on Linux only.')
    session, probe = session_over(load(folder, {'bubblewrap': True}), folder)
    with pytest.raises(
        UserError,
        match=r"^Bubblewrap is on for this folder's commands, but cannot run here\. Bubblewrap runs on Linux only\. "
        r'/workspace bubblewrap off runs them without it\.$',
    ):
        await session.prompt('go')
    assert probe.layers == []
    assert not (folder / 'made.txt').exists()


def bang_shell(
    loaded: LoadedPlugin[None],
    folder: Path,
    tmp_path: Path,
    agent: AbstractAgent[None, str] | None = None,
    extra: Sequence[AgentCapability[None]] = (),
) -> tuple[SessionRuntime[None, str], io.StringIO]:
    """A headless shell on `folder` with the plugin's capabilities, for `!` lines."""
    output = io.StringIO()
    shell = create_shell(
        agent or Agent(TestModel(), deps_type=type(None)),
        deps=None,
        plugins=[*loaded.capabilities, *extra],
        usage_limits=None,
        console=Console(file=output, force_terminal=False, width=200),
        settings=Settings(model='test'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=folder,
    )
    loaded.host.conversation = shell.session
    return shell, output


def saved_prompts(shell: SessionRuntime[None, str]) -> list[str]:
    return [
        part.content
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]


def saved_shell_outputs(shell: SessionRuntime[None, str]) -> list[ShellOutputPart]:
    return [
        part
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ShellOutputPart)
    ]


async def test_shell_lines_run_in_bubblewrap(
    folder: Path, bwrap_log: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `!` line runs in the wrapper the agent's commands run in, with their environment, never straight on this machine."""
    monkeypatch.setenv('PAX_VISIBLE', 'seen')
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-secret')
    shell, output = bang_shell(load(folder, {'bubblewrap': True}), folder, tmp_path)
    lines = ('!pwd -P', '!echo "$PAX_VISIBLE:$OPENAI_API_KEY" >&2; exit 3', '!!vim', '!touch made', '/exit')
    for line in lines:
        shell.send_input(line)
    assert await shell.run() == 'exit'

    text = output.getvalue()
    assert (
        'Runs in the bubblewrap wrapper; command and output saved for the next prompt\n'
        f'Exit status included; stdout and stderr cut at 100,000 characters each\n{folder}\nDone ('
    ) in text
    assert '!! needs this terminal, which the bubblewrap wrapper does not have. Nothing ran.' in text
    assert (folder / 'made').exists()
    assert saved_prompts(shell) == [], 'no unframed preamble'
    outputs = saved_shell_outputs(shell)
    assert [part.command for part in outputs] == [
        'pwd -P',
        'echo "$PAX_VISIBLE:$OPENAI_API_KEY" >&2; exit 3',
        'touch made',
    ]
    assert all(part.source.authority == 'none' for part in outputs)
    assert [part.content for part in outputs] == [
        f'Exit code 0\n\nstdout:\n{folder}\n\n\nstderr:\n',
        'Exit code 3\n\nstdout:\n\n\nstderr:\nseen:\n',
        'Exit code 0\n\nstdout:\n\n\nstderr:\n',
    ]
    args = bwrap_log.read_text(encoding='utf-8').splitlines()
    # Probed once with `true`, then one launch per command that ran: none for the refused `!!`.
    assert args.count('--chdir') == 4
    assert args[args.index('--chdir') + 1] == str(folder)
    bind = args.index('--bind')
    assert args[bind : bind + 3] == ['--bind', str(folder), str(folder)]
    assert args[args.index('--ro-bind') : args.index('--ro-bind') + 3] == ['--ro-bind', '/', '/']


async def test_an_agents_shell_lines_run_in_its_own_wrapped_folder(
    folder: Path, bwrap_log: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `--agent`, a `!` line runs in the agent's own `LocalWorkspace`, wrapped, with its root and `env`."""
    monkeypatch.setenv('PAX_VISIBLE', 'seen')
    agent_dir = tmp_path / 'agent'
    agent_dir.mkdir()
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[LocalWorkspace(agent_dir, env={'OWN': 'yes'})])
    shell, output = bang_shell(load(folder, {'bubblewrap': True}), folder, tmp_path, agent)
    shell.session.agent_folder = agent_dir
    for line in ('!pwd -P; echo "$OWN:$PAX_VISIBLE"', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert f'{agent_dir.resolve()}\nyes:\nDone (' in output.getvalue()
    args = bwrap_log.read_text(encoding='utf-8').splitlines()
    assert args[args.index('--chdir') + 1] == str(agent_dir.resolve())


async def test_a_shell_line_bubblewrap_cannot_wrap_runs_nowhere(
    folder: Path, bwrap_log: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With bubblewrap on, a `!` line it cannot wrap is refused and nothing saved, rather than run on this machine."""
    monkeypatch.setattr(bubblewrap, 'bubblewrap_unsupported', lambda: 'Bubblewrap runs on Linux only.')
    shell, output = bang_shell(load(folder, {'bubblewrap': True}), folder, tmp_path)
    for line in ('!touch ran', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert (
        "Bubblewrap is on for this folder's commands, but cannot run here. Bubblewrap runs on Linux only. "
        '/workspace bubblewrap off runs them without it.'
    ) in output.getvalue()
    assert saved_prompts(shell) == []
    assert not (folder / 'ran').exists() and not bwrap_log.exists()


async def test_a_shell_line_runs_unwrapped_where_the_agents_commands_do(
    folder: Path, bwrap_log: Path, tmp_path: Path
) -> None:
    """Bubblewrap wraps no workspace of an `--agent` that brings none, so its `!` lines run on this machine as before."""
    agent = Agent(TestModel(), deps_type=type(None))
    shell, output = bang_shell(load(folder, {'bubblewrap': True}), folder, tmp_path, agent)
    shell.session.agent_folder = folder
    for line in ('!touch ran', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert 'Shell command and output saved for the next prompt' in output.getvalue()
    assert (folder / 'ran').exists() and not bwrap_log.exists()


class RemoteGroup(CombinedCapability[None]):
    """A group that supplies its own workspace, as a sandbox bundle might."""

    def __init__(self, capabilities: Sequence[AbstractCapability[None]] = (), *, defer_loading: bool = False) -> None:
        super().__init__(capabilities, defer_loading=defer_loading)
        self.backend = FakeWorkspace('remote')

    def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend:  # pragma: no cover
        raise AssertionError("Pax's runs never take their workspace from a run-level group")


class Remote(AbstractCapability[None]):
    """A workspace Pax can't open itself that a test can look into: like an `SSHWorkspace`, it's known from the start,
    or with `exists=False`, like a sandbox, it's made on first use."""

    def __init__(self, *, exists: bool = True) -> None:
        self.backend = FakeWorkspace('remote', ref=WorkspaceRef(provider='remote', id='box') if exists else None)
        self.models: list[AbstractModel] = []
        self.conversation_ids: list[str | None] = []

    def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        self.models.append(ctx.model)
        self.conversation_ids.append(ctx.conversation_id)
        return self.backend


@pytest.mark.parametrize('bubblewrap_on', [False, True])
async def test_a_shell_line_runs_where_the_agents_workspace_is(
    folder: Path, tmp_path: Path, bubblewrap_on: bool
) -> None:
    """An `--agent` whose workspace is not on this machine gets its `!` lines run there, not in the launch folder."""
    remote = Remote()
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[remote])
    shell, output = bang_shell(load(folder, {'bubblewrap': bubblewrap_on}), folder, tmp_path, agent)
    shell.session.agent_folder = folder
    for line in ('!touch ran', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert remote.backend.commands == ['touch ran']
    assert 'Runs in FakeWorkspace; command and output saved for the next prompt' in output.getvalue()
    assert [part.command for part in saved_shell_outputs(shell)] == ['touch ran']
    assert not (folder / 'ran').exists()
    # A fresh conversation's history names none, so the line gets the ID its runs are given, not a random one.
    assert remote.conversation_ids == [shell.session.summary.id]


class OwnRefOnly(Remote):
    """Records the references it's offered: `SSHWorkspace` declines one that isn't its own."""

    def __init__(self) -> None:
        super().__init__()
        self.refs: list[WorkspaceRef | None] = []

    def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        self.refs.append(ref)
        return super().get_workspace(ctx, ref=ref)


async def test_a_shell_line_in_a_conversation_resumed_from_another_folder_runs_where_its_next_run_does(
    folder: Path, tmp_path: Path
) -> None:
    """The history last worked in another local folder, so the next run asks for a fresh workspace and gets the
    agent's: a line doesn't offer that folder's reference to the agent's workspace either."""
    remote = OwnRefOnly()
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[remote])
    shell, _ = bang_shell(load(folder), folder, tmp_path, agent)
    shell.session.agent_folder = folder
    elsewhere = WorkspaceRef(provider=local_workspace_provider(), id=str(tmp_path / 'elsewhere'))
    shell.session.replace_messages(
        [ModelRequest(parts=[UserPromptPart('go')]), ModelResponse(parts=[TextPart('done')], workspace_ref=elsewhere)]
    )
    for line in ('!touch ran', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert remote.backend.commands == ['touch ran']
    assert remote.refs == [None], "the other folder's reference is not offered to the agent's workspace"


class RemoteWorkspaceBackend(FakeWorkspace):
    """Named as a real backend is: `SSHWorkspaceBackend` is the backend of the `SSHWorkspace` an agent registers."""


async def test_a_shell_line_names_the_workspace_without_its_backend_suffix(folder: Path, tmp_path: Path) -> None:
    """The line says where it ran by the workspace's public name, not its backend class's."""
    remote = Remote()
    remote.backend = RemoteWorkspaceBackend('remote', ref=WorkspaceRef(provider='remote', id='box'))
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[remote])
    shell, output = bang_shell(load(folder), folder, tmp_path, agent)
    shell.session.agent_folder = folder
    for line in ('!touch ran', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert remote.backend.commands == ['touch ran']
    assert 'Runs in RemoteWorkspace; command and output saved for the next prompt' in output.getvalue()


async def test_a_shell_line_makes_no_environment_that_no_run_records(folder: Path, tmp_path: Path) -> None:
    """Before the first prompt there's no sandbox to run in, and a line must not make one the run would not continue
    in; once a run made it, lines run there."""
    remote = Remote(exists=False)
    agent = Agent(TestModel(call_tools=['make']), deps_type=type(None), capabilities=[remote])

    @agent.tool
    async def make(ctx: RunContext[None]) -> None:
        await ctx.workspace.write_bytes('made', b'')

    shell, output = bang_shell(load(folder), folder, tmp_path, agent)
    shell.session.agent_folder = folder
    for line in ('!touch early', 'hello', '!echo later', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert (
        "This conversation's commands run in FakeWorkspace, which your first prompt sets up. Nothing ran."
        in output.getvalue()
    )
    assert remote.backend.create_calls == 1
    assert remote.backend.commands == ['echo later']
    assert not (folder / 'early').exists(), 'the refused line did not run in the launch folder instead'


@pytest.mark.parametrize('resolves', [False, True], ids=['name-core-infers', 'name-pax-resolves'])
async def test_a_shell_line_chooses_the_workspace_on_the_sessions_model(
    folder: Path, tmp_path: Path, resolves: bool
) -> None:
    """An agent with no model of its own is asked on the session's, as its runs are: the `Model` Pax resolves the
    session's model name to, or the name itself when Pax leaves it to core."""
    remote = Remote()
    resolved = TestModel()
    agent = Agent(None, deps_type=type(None), capabilities=[remote])
    shell, _ = bang_shell(load(folder), folder, tmp_path, agent)
    shell.session.agent_folder = folder
    shell.session.model = 'test'
    if resolves:
        shell.session.resolve_model = lambda name: resolved
    for line in ('!touch ran', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert remote.backend.commands == ['touch ran']
    assert (remote.models[0] is resolved) is resolves
    assert isinstance(remote.models[0], TestModel)


class _OwnRuns(WrapperAgent[None, str]):
    """An agent that chooses its workspace in runs of its own, as a durable engine's agent does."""


async def test_an_agent_that_chooses_its_workspace_in_its_own_runs_refuses_shell_lines(
    folder: Path, tmp_path: Path
) -> None:
    remote = Remote()
    agent = _OwnRuns(Agent(TestModel(), deps_type=type(None), capabilities=[remote]))
    shell, output = bang_shell(load(folder), folder, tmp_path, agent)
    shell.session.agent_folder = folder
    for line in ('!touch ran', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert "This conversation's commands run in Remote, which `!` lines cannot reach. Nothing ran." in output.getvalue()
    assert remote.backend.commands == []
    assert not (folder / 'ran').exists()


async def test_a_run_level_group_that_supplies_the_workspace_refuses_shell_lines(folder: Path, tmp_path: Path) -> None:
    """A group subclass passed to the run that supplies its own workspace refuses `!` lines, naming it: Pax's runs
    don't take their workspace from it, so the agent offers none, even for an environment that exists."""
    group = RemoteGroup([])
    group.backend = FakeWorkspace('remote', ref=WorkspaceRef(provider='remote', id='box'))
    shell, output = bang_shell(load(folder), folder, tmp_path, extra=[group])
    for line in ('!touch ran', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert (
        "This conversation's commands run in RemoteGroup, which `!` lines cannot reach. Nothing ran."
        in output.getvalue()
    )
    assert group.backend.commands == []
    assert saved_prompts(shell) == []
    assert not (folder / 'ran').exists()


async def test_a_conversation_workspace_that_supplies_none_runs_shell_lines_here(folder: Path, tmp_path: Path) -> None:
    """A `ConversationWorkspace` decides where its lines run; one that names no place keeps them on this machine."""

    class Always(ConversationWorkspace[None]):
        def supplies(self, messages: Sequence[ModelMessage]) -> bool:
            return True

    agent = Agent(TestModel(), deps_type=type(None), capabilities=[Always()])
    shell, output = bang_shell(load(folder), folder, tmp_path, agent)
    shell.session.agent_folder = folder
    for line in ('!touch ran', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert 'Shell command and output saved for the next prompt' in output.getvalue()
    assert (folder / 'ran').exists()


def later(ctx: RunContext[None]) -> AbstractCapability[None] | None:
    """A capability function, whose workspace is known only once a run starts."""
    return None


async def test_a_capability_function_that_supplies_none_leaves_the_line_to_the_workspace_after_it(
    folder: Path, tmp_path: Path
) -> None:
    """A capability function that supplies nothing doesn't stop the choice: the remote workspace after it runs the line."""
    remote = Remote()
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[later, remote])
    shell, _ = bang_shell(load(folder), folder, tmp_path, agent)
    shell.session.agent_folder = folder
    for line in ('!touch ran', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert remote.backend.commands == ['touch ran']
    assert not (folder / 'ran').exists()


@pytest.mark.parametrize(
    ('extra', 'where'),
    [
        pytest.param([RemoteGroup(defer_loading=True)], 'nowhere', id='deferred-group'),
        pytest.param([later, RemoteGroup()], 'nowhere', id='capability-function-then-group'),
        pytest.param([LocalWorkspace(Path.cwd()), RemoteGroup()], 'here', id='local-workspace-then-group'),
    ],
)
async def test_the_first_workspace_supplier_decides_where_a_shell_line_runs(
    folder: Path, tmp_path: Path, extra: list[AgentCapability[None]], where: str
) -> None:
    """A capability function is passed over and a group counts loaded or not, so their lines are refused; a local
    workspace first keeps the line here."""
    shell, output = bang_shell(load(folder), folder, tmp_path, extra=extra)
    for line in ('!touch ran', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    group = next(capability for capability in extra if isinstance(capability, RemoteGroup))
    refusal = "This conversation's commands run in RemoteGroup, which `!` lines cannot reach. Nothing ran."
    assert (refusal in output.getvalue()) is (where == 'nowhere')
    assert group.backend.commands == []
    assert (folder / 'ran').exists() is (where == 'here')


@pytest.mark.parametrize('make', [Coder, Shell], ids=['coder', 'shell'])
async def test_a_shell_line_runs_here_when_a_harness_capability_has_a_working_dir(
    folder: Path, tmp_path: Path, make: type[Coder[None]] | type[Shell[None]]
) -> None:
    """`working_dir=` gives the agent a workspace on this machine, so its `!` lines run here as before."""
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[make(working_dir=folder)])
    shell, output = bang_shell(load(folder), folder, tmp_path, agent)
    shell.session.agent_folder = folder
    for line in ('!touch ran', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert 'Shell command and output saved for the next prompt' in output.getvalue()
    assert (folder / 'ran').exists()


async def test_a_run_level_workspace_with_the_same_id_lets_a_shell_line_run_here(folder: Path, tmp_path: Path) -> None:
    """A run-level `LocalWorkspace` replaces the agent's `SSHWorkspace` with the same `id`, so the line runs here."""
    agent = Agent(
        TestModel(),
        deps_type=type(None),
        capabilities=[SSHWorkspace('build@remote.example', working_dir='/srv/app', id='ws')],
    )
    shell, output = bang_shell(load(folder), folder, tmp_path, agent, extra=[LocalWorkspace(folder, id='ws')])
    shell.session.agent_folder = folder
    for line in ('!touch ran', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert 'Shell command and output saved for the next prompt' in output.getvalue()
    assert (folder / 'ran').exists()


async def test_a_shell_line_runs_here_in_the_agents_own_local_workspace(folder: Path, tmp_path: Path) -> None:
    """An `--agent` whose `LocalWorkspace` is on this machine keeps running its `!` lines here."""
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[LocalWorkspace(folder)])
    shell, output = bang_shell(load(folder), folder, tmp_path, agent)
    shell.session.agent_folder = folder
    for line in ('!touch ran', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert 'Shell command and output saved for the next prompt' in output.getvalue()
    assert (folder / 'ran').exists()


@pytest.mark.parametrize(
    ('platform', 'which', 'missing'),
    [
        ('linux', '/usr/bin/bwrap', None),
        (
            'linux',
            None,
            'Bubblewrap needs the bwrap command: install the bubblewrap package, such as with apt install bubblewrap.',
        ),
        (
            'darwin',
            '/usr/bin/bwrap',
            'Bubblewrap runs on Linux only. /workspace local runs a new conversation in a VM on this machine instead.',
        ),
    ],
)
def test_what_this_machine_lacks(
    monkeypatch: pytest.MonkeyPatch, platform: str, which: str | None, missing: str | None
) -> None:
    monkeypatch.setattr(bubblewrap.sys, 'platform', platform)

    def fake_which(name: str) -> str | None:
        return which if name == 'bwrap' else None

    # `absolute_program`, not `shutil.which`, so a `bwrap` reachable only through a relative `PATH` entry is skipped.
    monkeypatch.setattr(bubblewrap, 'absolute_program', fake_which)
    assert bubblewrap.bubblewrap_missing() == missing
    assert bubblewrap.bubblewrap_unsupported() == (None if platform == 'linux' else missing)


def sandbox_loader(store: SettingsStore, commands: Commands, folder: Path) -> PluginLoader[None]:
    declaration = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'workspace')
    return PluginLoader[None](
        store=store,
        console=Console(file=io.StringIO()),
        commands=commands,
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(declaration,),
        workspace=lambda: folder,
    )


def loaded_entry(plugins: PluginLoader[None]) -> LoadedPlugin[None]:
    loaded = plugins.entries()[0].loaded
    assert loaded is not None
    return loaded


def loaded_plugin(plugins: PluginLoader[None]) -> SandboxPlugin:
    return plugin_of(loaded_entry(plugins))


async def test_the_command_saves_the_setting_for_every_conversation(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/workspace bubblewrap` saves the tagged setting without reloading the plugin; `off` saves it back."""
    monkeypatch.setattr(sandbox, 'bubblewrap_missing', lambda: None)
    store = SettingsStore(tmp_path / 'settings.db')
    commands = Commands()
    plugins = sandbox_loader(store, commands, folder)
    try:
        await plugins.load_all()
        plugin = loaded_plugin(plugins)
        assert plugin.bubblewrap() is False
        monkeypatch.setattr(plugin, '_needs_full', lambda: '')  # This loader has no Pax settings to read.
        await commands.execute_async('/computer-use on')
        open_sandbox = plugin.sandbox(WorkspaceRef(provider='e2b', id='sbx-1'))
        message = await commands.execute_async('/workspace bubblewrap')
        assert message == (
            "Bubblewrap is on: from the next turn, the agent's commands and file tools run in a bubblewrap wrapper "
            'around the folder of each conversation on this machine. They can write only inside that folder and '
            "share this machine's network. It is best effort, not a security boundary: they still run as you, "
            'and can read your files. ! lines run in it too. /workspace bubblewrap off turns it off.'
        )
        # Not reloaded: an armed `/computer-use` and the sandboxes it holds stay.
        assert loaded_plugin(plugins) is plugin
        assert plugin.bubblewrap() is True
        assert plugin.sandbox(open_sandbox.ref) is open_sandbox
        assert store.plugins()[0].settings == {'bubblewrap': True}
        # Tagged, so a build without the feature ignores it rather than failing to load `sandbox`.
        assert store.plugin_requirements('sandbox') == {'bubblewrap': ['sandbox-bubblewrap']}
        assert [segment() for segment in loaded_entry(plugins).status_segments] == ['computer-use', '']
        await commands.execute_async('/computer-use off')
        assert [segment() for segment in loaded_entry(plugins).status_segments] == ['bubblewrap', '']
        assert await commands.execute_async('/workspace bubblewrap on') == 'Bubblewrap is already on.'
        assert await commands.execute_async('/workspace') == (
            'This conversation runs on this machine. /workspace local smol or /workspace local boxlite or '
            '/workspace e2b or /workspace boxd or /workspace daytona or /workspace opensandbox or /workspace modal '
            'or /workspace render or /workspace sprites or /workspace kubernetes or /workspace agent37 moves a new conversation into a '
            'sandbox. Its commands run in a bubblewrap wrapper around this folder; /workspace bubblewrap off turns '
            'it off.'
        )
        assert await commands.execute_async('/workspace bubblewrap off') == (
            "Bubblewrap is off: from the next turn, the agent's commands run on this machine as you."
        )
        assert plugin.bubblewrap() is False
        assert store.plugins()[0].settings == {'bubblewrap': False}
        assert await commands.execute_async('/workspace bubblewrap off') == 'Bubblewrap is already off.'
    finally:
        await plugins.close('exit')


async def test_another_session_follows_the_setting_from_its_next_turn(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox, 'bubblewrap_missing', lambda: None)
    store = SettingsStore(tmp_path / 'settings.db')
    here, other = Commands(), Commands()
    plugins, others = sandbox_loader(store, here, folder), sandbox_loader(store, other, folder)
    try:
        await plugins.load_all()
        await others.load_all()
        await here.execute_async('/workspace bubblewrap')
        assert loaded_plugin(others).bubblewrap() is False
        await loaded_entry(others).dispatch(TurnStart(text='go'))
        assert loaded_plugin(others).bubblewrap() is True
    finally:
        await plugins.close('exit')
        await others.close('exit')


async def test_a_stale_session_still_saves_off(folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, 'bubblewrap_missing', lambda: None)
    store = SettingsStore(tmp_path / 'settings.db')
    here, other = Commands(), Commands()
    plugins, others = sandbox_loader(store, here, folder), sandbox_loader(store, other, folder)
    try:
        await plugins.load_all()
        await others.load_all()
        await here.execute_async('/workspace bubblewrap')
        assert await other.execute_async('/workspace bubblewrap off') == (
            "Bubblewrap is off: from the next turn, the agent's commands run on this machine as you."
        )
        assert store.plugins()[0].settings == {'bubblewrap': False}
    finally:
        await plugins.close('exit')
        await others.close('exit')


async def test_the_turn_start_refresh_validates_the_saved_setting(folder: Path, tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'settings.db')
    plugins = sandbox_loader(store, Commands(), folder)
    declaration = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'workspace')
    try:
        await plugins.load_all()
        for saved, expected in (
            ({'bubblewrap': 'maybe'}, False),
            ({'bubblewrap': 'true'}, True),
            ({'bubblewrap': 'maybe'}, True),
        ):
            store.save_plugin(declaration.model_copy(update={'settings': saved}))
            await loaded_entry(plugins).dispatch(TurnStart(text='go'))
            assert loaded_plugin(plugins).bubblewrap() is expected
    finally:
        await plugins.close('exit')


async def test_a_build_without_the_feature_uses_the_default(folder: Path, tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'settings.db')
    store.save_plugin(
        next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'workspace').model_copy(
            update={'settings': {'bubblewrap': True}}
        ),
        requires={'bubblewrap': frozenset({'sandbox-bubblewrap'})},
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'sandbox-bubblewrap'})
        plugins = sandbox_loader(store, Commands(), folder)
        try:
            await plugins.load_all()
            assert loaded_plugin(plugins).bubblewrap() is False
        finally:
            await plugins.close('exit')
    assert store.plugins()[0].settings == {'bubblewrap': True}, 'kept for the builds that read it'


async def test_the_command_refuses_a_machine_that_cannot_run_it(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox, 'bubblewrap_missing', lambda: 'Bubblewrap needs the bwrap command.')
    store = SettingsStore(tmp_path / 'settings.db')
    commands = Commands()
    plugins = sandbox_loader(store, commands, folder)
    try:
        await plugins.load_all()
        with pytest.raises(ValueError, match=r'^Bubblewrap needs the bwrap command\.$'):
            await loaded_plugin(plugins).command(['bubblewrap'])
        assert loaded_plugin(plugins).bubblewrap() is False
        assert store.plugins() == []
    finally:
        await plugins.close('exit')


async def test_the_command_needs_a_session(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, 'bubblewrap_missing', lambda: None)
    with pytest.raises(ValueError, match=r'^/workspace bubblewrap needs a Pax session\.$'):
        await plugin_of(load(folder)).command(['bubblewrap', 'on'])


def test_the_footer_says_when_auto_runs_without_a_sandbox(folder: Path, tmp_path: Path) -> None:
    """`auto mode (no sandbox)` while commands run straight in the folder; bubblewrap or a `/workspace` drops it."""

    def footer(loaded: LoadedPlugin[None], messages: list[ModelRequest | ModelResponse] | None = None) -> str:
        shell = create_shell(
            Agent(TestModel(), deps_type=type(None)),
            deps=None,
            plugins=loaded.capabilities,
            usage_limits=None,
            console=Console(file=io.StringIO(), force_terminal=False, width=200),
            settings=Settings(model='test', permissions='auto', footer_fields=['permissions']),
            store=SettingsStore(tmp_path / f'config-{len(list(tmp_path.iterdir()))}.db'),
            builtin_plugins=(),
            project=ProjectSettings(),
            headless=True,
            workspace=folder,
        )
        if messages is not None:
            shell.session.replace_messages(messages)
        return shell.status.text()

    assert footer(load(folder)) == 'auto mode (no sandbox)'
    assert footer(load(folder, {'bubblewrap': True})) == 'auto mode'
    in_sandbox = [
        ModelRequest(parts=[UserPromptPart('go')]),
        ModelResponse(parts=[TextPart('done')], workspace_ref=WorkspaceRef(provider='e2b', id='sbx-1')),
    ]
    assert footer(load(folder), in_sandbox) == 'auto mode'
    # A retired or unrecognized provider is not supplied by the `workspace` plugin, yet still won't run unwrapped.
    in_retired = [
        ModelRequest(parts=[UserPromptPart('go')]),
        ModelResponse(parts=[TextPart('done')], workspace_ref=WorkspaceRef(provider='retired', id='sb-1')),
    ]
    assert footer(load(folder), in_retired) == 'auto mode'
    # Continuing in this platform's local workspace still runs unwrapped when bubblewrap is off.
    in_local = [
        ModelRequest(parts=[UserPromptPart('go')]),
        ModelResponse(
            parts=[TextPart('done')],
            workspace_ref=WorkspaceRef(provider=local_workspace_provider(), id=str(folder)),
        ),
    ]
    assert footer(load(folder), in_local) == 'auto mode (no sandbox)'
    # An agent's own bare `LocalWorkspace` (even beside a capability function) declines a non-local ref too.
    own = LocalWorkspace[None](folder)
    dynamic = DynamicCapability[None](lambda ctx: LocalWorkspace[None](folder))
    assert not runs_unwrapped([own], in_retired, folder=folder, attaches=False)
    assert not runs_unwrapped([own], in_retired, folder=folder, attaches=True)
    assert not runs_unwrapped([dynamic, own], in_retired, folder=folder, attaches=True)


def test_the_footer_label() -> None:
    unwrapped = [True]
    status = Status(fields=lambda: ['permissions'], permissions=lambda: 'auto', unwrapped=lambda: unwrapped[0])
    assert status.text() == 'auto mode (no sandbox)'
    unwrapped[0] = False
    assert status.text() == 'auto mode'
    # Only `auto` says so: `full access` is already the warning, and `read-only` asks before every command.
    unwrapped[0] = True
    assert Status(fields=lambda: ['permissions'], permissions=lambda: 'full', unwrapped=lambda: True).text() == (
        'full access'
    )
    assert Status(fields=lambda: ['permissions'], permissions=lambda: 'read-only', unwrapped=lambda: True).text() == (
        'read-only'
    )


def test_a_conversation_workspace_wraps_nothing_by_default(folder: Path) -> None:
    """The base class supplies no workspace and wraps nothing, so the folder runs plain and `!` lines run here."""
    plain = ConversationWorkspace[None]()
    assert plain.local_wrapper() is None
    assert runs_unwrapped([plain], [], folder=None, attaches=True)
    assert shell_line_workspace([plain], []) is None
    assert wrapped_shell_line_workspace([plain], folder, folder) is None


def test_a_capability_function_first_runs_unwrapped_only_beside_a_bare_workspace(folder: Path) -> None:
    """What a capability function supplies is known only once the run starts, so a bare workspace beside it counts."""
    dynamic = DynamicCapability[None](lambda ctx: LocalWorkspace[None](folder))
    own = LocalWorkspace[None](folder)
    assert runs_unwrapped([dynamic, own], [], folder=folder, attaches=True)
    assert not runs_unwrapped([dynamic, BubblewrappedWorkspace[None](own)], [], folder=folder, attaches=True)


def test_a_wrapper_that_does_not_wrap_shell_lines_refuses_them(folder: Path) -> None:
    """A `local_wrapper` without `local_shell_line_workspace` refuses `!` lines rather than leave them unwrapped."""

    class Wrapping(ConversationWorkspace[None]):
        def local_wrapper(self) -> LocalWrapper[None]:
            return lambda capability: capability

    class Named(Wrapping):
        def local_shell_line_workspace(self, local: WorkspaceBackend) -> ShellLineWorkspace:
            return ShellLineWorkspace(workspace=local, name='the named wrapper')

    place = wrapped_shell_line_workspace([Named()], folder, folder)
    assert place is not None and place.name == 'the named wrapper'
    # Wrappers apply innermost first, as around the folder's workspace; one that can't wrap the line stops it.
    with pytest.raises(UserError, match=r"^This folder's commands run in a wrapper that does not run `!` lines\."):
        wrapped_shell_line_workspace([Named(), Wrapping()], folder, folder)


async def test_the_footer_of_a_session_with_the_shipped_plugins(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pax's own agent with every shipped plugin loaded runs commands unwrapped until `/workspace bubblewrap`."""
    monkeypatch.setattr(sandbox, 'bubblewrap_missing', lambda: None)
    shell = create_shell(
        create_stock_agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=False, width=200),
        settings=Settings(model='test', permissions='auto', footer_fields=['permissions']),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=STOCK_PLUGINS,
        project=ProjectSettings(),
        headless=True,
        workspace=folder,
    )
    try:
        await shell.loader.load_all()
        # The footer repaints many times a second, so it never builds a run's capabilities.
        monkeypatch.setattr(shell, 'run_plugins', lambda: pytest.fail('the footer built the run capabilities'))
        assert shell.status.text() == 'auto mode (no sandbox)'
        await shell.commands.execute_async('/workspace bubblewrap')
        assert shell.status.text() == 'auto mode'
        await shell.commands.execute_async('/workspace bubblewrap off')
        assert shell.status.text() == 'auto mode (no sandbox)'
    finally:
        await shell.loader.close('exit')
