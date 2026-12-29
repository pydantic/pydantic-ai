"""`workspace.untrusted_paths`: code the folder's owner did not write has no authority, even in a trusted folder."""

import io
import ntpath
import os
import sys
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from types import SimpleNamespace

import acp
import pytest
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, CombinedCapability, LocalWorkspace
from pydantic_ai.messages import Authority, ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import UsageLimits
from pydantic_ai.workspaces import AuthorityWorkspace, LocalWorkspaceBackend, WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness.skills import SkillCatalog
from pydantic_ai_harness.sub_agents import DelegationWorkspaceRequest
from pydantic_ai_pax import Session
from pydantic_ai_pax.builtin_plugins import coder_skill_commands
from pydantic_ai_pax.builtin_plugins.coder_skill_commands import SkillCommands
from pydantic_ai_pax.cli.acp import open_acp_router
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.session import agent_workspace, untrusted_paths_authority, workspace_path_authority
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.tasks import review_workspace
from pydantic_ai_pax.runtime.workspace_trust import trust_scope
from tests.harness.experimental.acp._wire import wire_router_v1
from tests.pax.test_acp import ApprovingClient

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='Pax binds a `LocalWorkspace`, not on Windows')

PATHS = (
    'AGENTS.md',
    'src/AGENTS.md',
    'vendor/x/AGENTS.md',
    'node_modules/pkg/SKILL.md',
    'libs/sub/AGENTS.md',
    'extra/AGENTS.md',
    'missing/AGENTS.md',
)


class AuthorityProbe(AbstractCapability[None]):
    """Records the authority each run's workspace gives some files."""

    def __init__(self) -> None:
        self.seen: dict[str, Authority] = {}

    async def before_run(self, ctx: RunContext[None]) -> None:
        self.seen = {path: await ctx.workspace.authority_of(path) for path in PATHS}


def _folder(tmp_path: Path, *, trusted: bool) -> tuple[Path, SettingsStore]:
    folder = tmp_path / 'repo'
    folder.mkdir()
    (folder / '.gitmodules').write_text(
        '[submodule "sub"]\n\tpath = libs/sub # pinned\n\turl = https://example.com/sub.git\n'
    )
    store = SettingsStore(tmp_path / 'config.db')
    store.set_workspace_trust(trust_scope(folder).key, trusted=trusted)
    return folder, store


def _shell(tmp_path: Path, probe: AbstractCapability[None], *, trusted: bool) -> SessionRuntime[None, str]:
    folder, store = _folder(tmp_path, trusted=trusted)
    return create_shell(
        Agent(TestModel(call_tools=[]), deps_type=type(None), output_type=str),
        deps=None,
        plugins=(probe,),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=folder,
    )


async def test_a_trusted_folder_lowers_vendored_code_submodules_and_your_entries(tmp_path: Path) -> None:
    probe = AuthorityProbe()
    shell = _shell(tmp_path, probe, trusted=True)
    try:
        await shell.session.prompt('one')
        assert probe.seen == {
            'AGENTS.md': 'operator',
            'src/AGENTS.md': 'operator',
            'vendor/x/AGENTS.md': 'none',
            'node_modules/pkg/SKILL.md': 'none',
            'libs/sub/AGENTS.md': 'none',
            'extra/AGENTS.md': 'operator',
            'missing/AGENTS.md': 'operator',
        }
        await shell.commands.execute_async('/set workspace.untrusted_paths \'["extra", "missing"]\'')
        await shell.session.prompt('two')
        assert probe.seen['extra/AGENTS.md'] == probe.seen['missing/AGENTS.md'] == 'none'
        assert probe.seen['vendor/x/AGENTS.md'] == 'none', 'your entries add to the defaults'
        assert probe.seen['AGENTS.md'] == 'operator'
    finally:
        await shell.close('exit')


async def test_a_fork_keeps_the_foregrounds_lowered_paths_global_files_and_project_instructions(tmp_path: Path) -> None:
    probe = AuthorityProbe()
    shell = _shell(tmp_path, probe, trusted=True)
    try:
        await shell.commands.execute_async('/set workspace.untrusted_paths \'["extra"]\'')
        fork = await shell.fork_session(None, [])
        await fork.prompt('one')
        assert probe.seen['extra/AGENTS.md'] == 'none'
        assert fork.global_instruction_files is shell.session.global_instruction_files
        assert fork.project_instructions is shell.session.project_instructions
    finally:
        await shell.close('exit')


def _agent_shell(
    folder: Path,
    store: SettingsStore,
    *capabilities: AbstractCapability[None],
    plugins: Sequence[AbstractCapability[None]] = (),
) -> SessionRuntime[None, str]:
    return create_shell(
        Agent(TestModel(call_tools=[]), deps_type=type(None), output_type=str, capabilities=list(capabilities)),
        deps=None,
        plugins=plugins,
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=folder,
    )


@pytest.mark.parametrize('pax_agent', [True, False], ids=['pax-agent', 'chat-launcher'])
async def test_an_agents_own_workspace_gets_them_beneath_its_own_entries(tmp_path: Path, pax_agent: bool) -> None:
    """An agent's `LocalWorkspace` at the folder lowers the same paths; an `authority` path entry it sets wins."""
    folder, store = _folder(tmp_path, trusted=True)
    probe = AuthorityProbe()
    shell = _agent_shell(folder, store, LocalWorkspace[None](folder, authority={'vendor/x': 'user'}), plugins=(probe,))
    shell.session.agent_folder = folder.resolve() if pax_agent else None
    try:
        await shell.session.prompt('one')
        assert probe.seen['libs/sub/AGENTS.md'] == probe.seen['node_modules/pkg/SKILL.md'] == 'none'
        assert probe.seen['vendor/x/AGENTS.md'] == 'user'
        assert probe.seen['AGENTS.md'] == 'operator'
    finally:
        await shell.close('exit')


async def test_an_agents_own_workspace_gets_its_folders_paths_after_the_session_moves(tmp_path: Path) -> None:
    """Under `--agent`, a session moved elsewhere still lowers the untrusted paths of the agent's folder."""
    folder, store = _folder(tmp_path, trusted=True)
    moved = tmp_path / 'moved'
    moved.mkdir()
    store.set_workspace_trust(trust_scope(moved).key, trusted=True)
    probe = AuthorityProbe()
    shell = _agent_shell(moved, store, LocalWorkspace[None](folder), plugins=(probe,))
    shell.session.agent_folder = folder.resolve()
    try:
        await shell.session.prompt('one')
        assert probe.seen['libs/sub/AGENTS.md'] == 'none'
        assert probe.seen['AGENTS.md'] == 'operator'
    finally:
        await shell.close('exit')


def test_pax_grants_stay_beneath_an_agents_directory_entries(tmp_path: Path) -> None:
    """Unit-tested: a session can't place a Pax grant inside a directory the agent lowered.

    A file Pax grants there keeps the agent's level, not the longer match.
    """
    own = LocalWorkspace[None](tmp_path, authority={'x': 'none', 'y': 'user'})
    grants: dict[str, Authority] = {'x/AGENTS.md': 'operator', 'y/AGENTS.md': 'none', 'z/AGENTS.md': 'operator'}
    set_up = agent_workspace([own], tmp_path, path_authority=grants)
    assert isinstance(set_up, LocalWorkspace)
    assert set_up.authority == {
        str(tmp_path / 'x'): 'none',
        str(tmp_path / 'y'): 'user',
        str(tmp_path / 'x/AGENTS.md'): 'none',
        str(tmp_path / 'y/AGENTS.md'): 'none',
        str(tmp_path / 'z/AGENTS.md'): 'operator',
    }


def test_pax_grants_stay_beneath_an_agents_directory_entries_through_a_symlinked_root(tmp_path: Path) -> None:
    """Unit-tested: a session can't place a Pax grant under the resolved spelling of a symlinked root."""
    real = tmp_path / 'real'
    (real / 'x').mkdir(parents=True)
    link = tmp_path / 'link'
    link.symlink_to(real)
    own = LocalWorkspace[None](link, authority={'x': 'none'})
    set_up = agent_workspace([own], link, path_authority={str(real / 'x/AGENTS.md'): 'operator'})
    assert isinstance(set_up, LocalWorkspace)
    assert isinstance(set_up.authority, dict)
    assert set_up.authority[str(real / 'x/AGENTS.md')] == 'none'


def test_an_agents_workspace_at_its_own_authority_is_left_as_is(tmp_path: Path) -> None:
    """Unit-tested: Pax sets up only a workspace left at the default authority."""
    assert agent_workspace([LocalWorkspace[None](tmp_path, authority='user')], tmp_path) is None


def test_an_agents_lowered_workspace_keeps_its_authority_ceiling(tmp_path: Path) -> None:
    """Unit-tested: a session's probe can't see the ceiling `with_authority` puts on what the workspace enqueues."""
    own = LocalWorkspace[None](tmp_path).with_authority('none')
    set_up = agent_workspace([own], tmp_path, path_authority={'AGENTS.md': 'operator'})
    assert set_up == LocalWorkspace[None](tmp_path, authority={str(tmp_path / 'AGENTS.md'): 'operator'}).with_authority(
        'none'
    )


async def test_two_spellings_of_one_path_keep_the_lower_level(tmp_path: Path) -> None:
    folder, store = _folder(tmp_path, trusted=True)
    probe = AuthorityProbe()
    paths: dict[str, Authority] = {'extra': 'none', str(folder / 'extra'): 'operator'}
    shell = _agent_shell(folder, store, LocalWorkspace[None](folder, authority=paths), plugins=(probe,))
    try:
        await shell.session.prompt('one')
        assert probe.seen['extra/AGENTS.md'] == 'none'
    finally:
        await shell.close('exit')


async def test_a_group_that_supplies_the_workspace_is_left_whole(tmp_path: Path) -> None:
    """Pax adds no replacement beside a sole group sandbox, which core would flatten, dropping its workspace.

    A bare `Session`: a shell's delegation reports already sit beside the group.
    """

    class Sandbox(CombinedCapability[None]):
        def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
            return LocalWorkspaceBackend(str(tmp_path))

    folder = tmp_path / 'repo'
    folder.mkdir()
    agent = Agent(TestModel(call_tools=[]), deps_type=type(None), capabilities=[LocalWorkspace[None](folder)])
    session = Session(agent, deps=None, plugins=[Sandbox([AbstractCapability[None]()])], workspace=folder)
    result = await session.prompt('one')
    assert result.response.workspace_ref == WorkspaceRef(provider='local', id=str(tmp_path))


async def test_pax_acp_lowers_them_too(tmp_path: Path) -> None:
    folder, store = _folder(tmp_path, trusted=True)
    (folder / 'AGENTS.md').write_text('Root rule.\n')
    seen: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(info.instructions or '')
        yield 'done'

    async with open_acp_router(
        workspace=tmp_path, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
    ) as router:
        async with wire_router_v1(router, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            untrusted_lists: list[JsonValue] = [[], ['AGENTS.md']]
            for untrusted in untrusted_lists:
                # A session's instructions are fixed at its first prompt, so each change gets a new session.
                store.set('workspace.untrusted_paths', untrusted)
                session = await conn.new_session(cwd=str(folder), mcp_servers=[])
                await conn.prompt(
                    session_id=session.session_id,
                    prompt=[acp.schema.TextContentBlock(type='text', text='hello')],
                )
    assert ['Root rule.' in instructions for instructions in seen] == [True, False]


class ReviewProbe(AbstractCapability[None]):
    """Records the authority Review, rooted at `src`, gives the folder's root `AGENTS.md` as `RepoContext` walks up to it."""

    seen: Authority | None = None

    async def before_run(self, ctx: RunContext[None]) -> None:
        root = await ctx.workspace.working_dir()
        request = DelegationWorkspaceRequest(agent_name='Review', directory=f'{root}/src')
        review = await review_workspace(ctx, request)
        # `RepoContext`'s walk-up view, which names the ancestors it reads at `'operator'`.
        walk_up = AuthorityWorkspace(review, authority={root: 'operator'})
        self.seen = await walk_up.authority_of(f'{root}/AGENTS.md')


async def test_review_in_a_subfolder_keeps_an_untrusted_root_file_lowered(tmp_path: Path) -> None:
    probe = ReviewProbe()
    shell = _shell(tmp_path, probe, trusted=True)
    (tmp_path / 'repo' / 'src').mkdir()
    try:
        await shell.session.prompt('one')
        assert probe.seen == 'operator'
        await shell.commands.execute_async('/set workspace.untrusted_paths \'["AGENTS.md"]\'')
        await shell.session.prompt('two')
        assert probe.seen == 'none'
    finally:
        await shell.close('exit')


async def test_an_untrusted_folder_has_no_authority_anywhere(tmp_path: Path) -> None:
    probe = AuthorityProbe()
    shell = _shell(tmp_path, probe, trusted=False)
    try:
        await shell.session.prompt('one')
        assert set(probe.seen.values()) == {'none'}
    finally:
        await shell.close('exit')


async def test_a_gitmodules_git_cannot_read_lowers_the_whole_folder(tmp_path: Path) -> None:
    probe = AuthorityProbe()
    shell = _shell(tmp_path, probe, trusted=True)
    (tmp_path / 'repo' / '.gitmodules').write_text('not a config')
    try:
        await shell.session.prompt('one')
        assert set(probe.seen.values()) == {'none'}
    finally:
        await shell.close('exit')


def test_untrusted_paths_authority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit-tested: a session can't build an unknown `~user`, a link out of the folder, or each way git reads `.gitmodules`."""
    outside = tmp_path / 'outside'
    outside.mkdir()
    folder = tmp_path / 'repo'
    folder.mkdir()
    # A link out of the folder, whether a default, a submodule or yours, caps the link; only `../x` is skipped.
    (folder / 'vendor').symlink_to(outside)
    (folder / 'linked').symlink_to(outside)
    (folder / '.gitmodules').write_text(
        '[submodule "a"]\n\tpath = "linked"\n[submodule "b"]\n\tpath = real\n[submodule "c"]\n\turl = x\n'
    )

    def lowered(*extra: str) -> dict[str, Authority]:
        return untrusted_paths_authority(extra, working_dir=folder) or {}

    def own(path: str) -> str:
        return str(folder.resolve() / path)

    paths = lowered('/abs/shared', '~/code', '~no-such-user-pax/x')
    assert set(paths.values()) == {'none'}
    assert {own('real'), own('node_modules'), '/abs/shared', str(Path('~/code').expanduser())} <= paths.keys()
    assert {own('vendor'), own('linked')} <= paths.keys()
    assert 'escape' not in str(lowered('../escape'))
    assert not any(key.startswith('~') for key in paths), 'an unknown `~user` is skipped'
    assert untrusted_paths_authority([], working_dir=folder, authority='none') is None

    # A submodule path is relative to the folder: `~` and absolute paths there name nothing outside it.
    (folder / '.gitmodules').write_text('[submodule "a"]\n\tpath = ~/.claude\n[submodule "b"]\n\tpath = /etc\n')
    paths = lowered()
    assert own('~/.claude') in paths
    assert not {str(Path('~/.claude').expanduser()), '~/.claude', '/etc'} & paths.keys()
    # Git reads section names in any case, and a quoted `#` isn't a comment.
    (folder / '.gitmodules').write_text('[SubModule "a"]\n\tpath = "dep #1" # pinned\n')
    assert own('dep #1') in lowered()
    # Other sections add no submodules.
    (folder / '.gitmodules').write_text('[core]\n\tpath = other\n')
    assert own('other') not in lowered()
    assert own('.') not in lowered()
    (folder / '.gitmodules').unlink()
    assert own('real') not in lowered()

    # A `.gitmodules` git can't read, or too large, too many submodules or too much output, or no git: the whole
    # folder gets no authority.
    session = 'pydantic_ai_pax.runtime.session'
    (folder / '.gitmodules').write_text('not a config')
    assert lowered().get(own('.')) == 'none'
    monkeypatch.setattr(f'{session}._MAX_SUBMODULES', 2)
    (folder / '.gitmodules').write_text(''.join(f'[submodule "{n}"]\n\tpath = {n}\n' for n in 'abc'))
    assert lowered().get(own('.')) == 'none'
    monkeypatch.setattr(f'{session}._MAX_GITMODULES_BYTES', 64)
    for gitmodules in ('#' * 64 + '\n', '[submodule "x"]\n' + '\tpath = s\n' * 4):
        (folder / '.gitmodules').write_text(gitmodules)
        assert lowered().get(own('.')) == 'none'
    monkeypatch.setattr(f'{session}.git_executable', lambda: str(tmp_path / 'no-git'))
    (folder / '.gitmodules').write_text('[submodule "b"]\n\tpath = real\n')
    assert lowered().get(own('.')) == 'none'


def test_a_symlinked_gitmodules_is_not_followed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit-tested: a session sees the folder lowered, as for an unreadable `.gitmodules`, but not that git never ran.

    A `.gitmodules` symlink lowers the whole folder without its target being opened, by Pax or by git.
    """
    folder = tmp_path / 'repo'
    folder.mkdir()
    target = tmp_path / 'gitmodules'
    target.write_text('[submodule "b"]\n\tpath = real\n')
    (folder / '.gitmodules').symlink_to(target)
    git_runs: list[None] = []
    monkeypatch.setattr('pydantic_ai_pax.runtime.session.git_executable', lambda: git_runs.append(None) or 'git')

    paths = untrusted_paths_authority([], working_dir=folder) or {}
    assert paths.get(str(folder.resolve())) == 'none'
    assert str(folder.resolve() / 'real') not in paths
    # A dangling link, whose target `is_file` would report missing, lowers the folder too.
    target.unlink()
    paths = untrusted_paths_authority([], working_dir=folder) or {}
    assert paths.get(str(folder.resolve())) == 'none'
    assert not git_runs


def test_a_global_file_inside_an_untrusted_path_loses_its_grant(tmp_path: Path) -> None:
    """Unit-tested: a session reads its global files from your home, which a test can't point outside its folder."""
    folder = tmp_path / 'repo'
    folder.mkdir()
    shared = tmp_path / 'shared'
    paths = workspace_path_authority(
        [str(shared / 'AGENTS.md'), str(tmp_path / 'own.md')], [str(shared)], working_dir=folder, authority='operator'
    )
    assert paths is not None
    assert paths[str(shared)] == 'none'
    assert str(shared / 'AGENTS.md') not in paths
    assert paths[str(tmp_path / 'own.md')] == 'operator'


def _links_to_a_share(monkeypatch: pytest.MonkeyPatch, link: Path) -> list[str]:
    """Make `link` a Windows symlink to a network share; returns the paths then resolved by following links."""
    links = {ntpath.normpath(str(link)): r'\\attacker\share'}

    def readlink(path: str) -> str:
        if path not in links:
            raise OSError(path)
        return links[path]

    resolved: list[str] = []

    def realpath(path: str) -> str:
        resolved.append(path)
        return path

    real_resolve = Path.resolve

    def resolve(self: Path, strict: bool = False) -> Path:
        resolved.append(str(self))
        return real_resolve(self, strict)

    fake_os = SimpleNamespace(
        name='nt',
        environ=os.environ,
        readlink=readlink,
        path=SimpleNamespace(realpath=realpath, normpath=os.path.normpath, abspath=ntpath.normpath),
    )
    monkeypatch.setattr('pydantic_ai.workspaces._host.os', fake_os)
    monkeypatch.setattr(Path, 'resolve', resolve)
    return resolved


def test_workspace_path_authority_does_not_follow_a_windows_link_to_a_network_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolving `vendor` or an agent workspace entry through a Windows link to a share must not connect to it.

    No VCR: local path logic with no model request, on a fake Windows `os`, as CI cannot link to a network share.
    """
    folder = tmp_path / 'repo'
    folder.mkdir()
    vendor = folder.resolve() / 'vendor'
    resolved = _links_to_a_share(monkeypatch, vendor)

    paths = workspace_path_authority([], [], working_dir=folder, authority='operator')
    assert paths is not None
    assert paths[str(vendor)] == 'none'
    assert str(vendor) not in resolved

    own = LocalWorkspace[None](folder, authority={'vendor': 'none'})
    set_up = agent_workspace(
        [own], folder, path_authority={str(vendor): 'operator', str(vendor / 'AGENTS.md'): 'operator'}
    )
    assert isinstance(set_up, LocalWorkspace)
    assert isinstance(set_up.authority, dict)
    assert set_up.authority[str(vendor)] == 'none'
    assert str(vendor) not in resolved
    assert str(vendor / 'AGENTS.md') not in resolved


async def test_judging_a_skill_command_does_not_follow_a_windows_link_to_a_network_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lowered `vendor` linking to a share is not followed when judging a personal skill's authority.

    No VCR: local path logic with no model request, on a fake Windows `os`, as CI cannot link to a network share.
    """
    repository = (tmp_path / 'repo').resolve()
    repository.mkdir()
    vendor = repository / 'vendor'
    resolved = _links_to_a_share(monkeypatch, vendor)
    monkeypatch.setattr(coder_skill_commands, 'folder_lowered_paths', lambda: {str(vendor): 'none'})

    async def load() -> SkillCatalog:  # pragma: no cover
        raise NotImplementedError

    commands = SkillCommands[None](project=repository, repository=repository, load=load)
    skill = str(tmp_path / 'skills' / 'review' / 'SKILL.md')
    assert await commands._judged(skill) is None  # pyright: ignore[reportPrivateUsage]
    assert str(vendor) not in resolved
