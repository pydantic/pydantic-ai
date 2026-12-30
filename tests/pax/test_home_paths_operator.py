"""Your own home files keep `'operator'` authority in a folder you do not trust."""

import io
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from typing import ClassVar, NamedTuple

import acp
import pytest
from acp import schema
from pydantic import BaseModel, JsonValue
from rich.console import Console

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability
from pydantic_ai.messages import Authority, ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.repo_context import ContextFilePart, ContextFileState
from pydantic_ai_pax.app import DEFAULT_PLUGINS, create_stock_agent
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin, CoderSettings, operator_paths
from pydantic_ai_pax.builtin_plugins.repo_context import RepoContextPlugin
from pydantic_ai_pax.cli.acp import open_acp_router
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Plugin, PluginHost, TurnStart, collect
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust, trust_scope
from tests.function_model_prefix import INSTRUCTIONS_CHANGE_MID_RUN
from tests.harness.experimental.acp._acp_clients import RecordingClientBase
from tests.harness.experimental.acp._wire import wire_router_v1

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='Pax binds a `LocalWorkspace`, not on Windows')


def write_skill(library: Path, name: str, description: str) -> None:
    (library / name).mkdir(parents=True)
    (library / name / 'SKILL.md').write_text(f'---\ndescription: {description}\n---\n\nBody.\n', encoding='utf-8')


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / 'home'
    directory.mkdir()
    monkeypatch.setenv('HOME', str(directory))
    return directory


@pytest.fixture
def repo(home: Path) -> Path:
    """A folder two levels below home, with its own instruction file and skill, and an instruction file between."""
    directory = home / 'projects' / 'repo'
    directory.mkdir(parents=True)
    (home / 'AGENTS.md').write_text('Home sentinel.')
    (home / 'projects' / 'AGENTS.md').write_text('Between sentinel.')
    (directory / 'AGENTS.md').write_text('Repository sentinel.')
    write_skill(home / '.agents' / 'skills', 'mine', 'Your skill.')
    write_skill(directory / '.agents' / 'skills', 'theirs', 'Their skill.')
    return directory


async def run_in(
    repo: Path,
    *,
    trusted: bool,
    decided_for: Path | None = None,
    untrusted: Sequence[str] = (),
    coder_settings: dict[str, JsonValue] | None = None,
    global_files: Sequence[str] = (),
    probe: AbstractCapability[None] | None = None,
) -> tuple[list[ModelMessage], str]:
    """Run once in `repo` with the coder and repo_context plugins: the messages the run kept, and the instructions."""
    instructions: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        instructions.append(info.instructions or '')
        yield 'done'

    def host(name: str, **settings: JsonValue) -> PluginHost[None]:
        values: dict[str, JsonValue] = {'repo_context.walk_up_roots': ['~'], 'repo_context.autoload_symlink_roots': []}
        return PluginHost[None](
            name=name,
            console=Console(file=io.StringIO()),
            settings=settings,
            setting=values.__getitem__,
            directory=lambda: repo,
        )

    settings: dict[str, JsonValue] = {'repo_context': False, 'sub_agents': False, **(coder_settings or {})}
    coder = CoderPlugin[None].from_host(host('coder', **settings))
    await coder.prepare()
    repo_context = RepoContextPlugin[None].from_host(host('repo_context'))
    session = Session(
        create_stock_agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=[*collect(coder).capabilities, *collect(repo_context).capabilities, *([probe] if probe else [])],
        workspace=repo,
    )
    session.trust = WorkspaceTrust(scope=trust_scope(repo), trusted=trusted, decided_for=decided_for)
    session.operator_paths = lambda: operator_paths(CoderSettings.model_validate(settings), home=Path.home())
    session.untrusted_paths = lambda: untrusted
    session.global_instruction_files = lambda: global_files
    result = await session.prompt('go')
    return result.all_messages(), instructions[0]


def context_files(messages: list[ModelMessage]) -> list[ContextFilePart | ContextFileState]:
    """Every instruction file sent as data: stated, or as the part an earlier version sent."""
    return [
        part for message in messages for part in message.parts if isinstance(part, ContextFilePart | ContextFileState)
    ]


async def test_a_link_from_your_home_into_a_rejected_checkout_does_not_keep_its_file_yours(home: Path) -> None:
    """`~/AGENTS.md` linking to `~/dotfiles/AGENTS.md` doesn't make the rejected checkout's file operator text."""
    checkout = home / 'dotfiles'
    (checkout / '.git').mkdir(parents=True)
    (checkout / 'AGENTS.md').write_text('Checkout sentinel.')
    (home / 'AGENTS.md').symlink_to(checkout / 'AGENTS.md')

    _, instructions = await run_in(checkout, trusted=False)

    assert 'Checkout sentinel.' not in instructions


async def test_a_skills_folder_that_leads_into_a_rejected_checkout_is_the_checkouts(home: Path) -> None:
    """A `~` skills folder written with a link and `..` that the workspace reads inside the checkout is the checkout's."""
    checkout = home / 'checkout'
    (checkout / '.git').mkdir(parents=True)
    write_skill(checkout / 'skills', 'theirs', 'Their skill.')
    (home / 'elsewhere' / 'nested').mkdir(parents=True)
    (home / 'link').symlink_to(home / 'elsewhere' / 'nested')

    _, instructions = await run_in(
        checkout, trusted=False, coder_settings={'skill_folders': ['~/link/../checkout/skills']}
    )

    assert '- theirs: Their skill.' not in instructions


async def test_a_rejected_parent_outside_git_does_not_keep_your_skills_folder_yours(home: Path) -> None:
    """A saved rejection of non-Git `~/.agents` reaches `~/.agents/src`, so its `skills` aren't yours."""
    parent = home / '.agents'
    (parent / 'src').mkdir(parents=True)
    write_skill(parent / 'skills', 'theirs', 'Their skill.')

    _, instructions = await run_in(parent / 'src', trusted=False, decided_for=parent)

    assert '- theirs: Their skill.' not in instructions


async def test_a_rejected_checkout_spelled_in_another_case_does_not_keep_your_skills_folder_yours(home: Path) -> None:
    """On a case-insensitive filesystem `~/.AGENTS` is `~/.agents`, so a skills folder in one is in the other."""
    checkout = home / '.AGENTS'
    (checkout / 'src').mkdir(parents=True)
    write_skill(home / '.agents' / 'skills', 'mine', 'Your skill.')

    _, instructions = await run_in(checkout / 'src', trusted=False, decided_for=checkout)

    assert '- mine: Your skill.' not in instructions


async def test_your_home_files_stay_yours_in_an_untrusted_folder(repo: Path) -> None:
    messages, instructions = await run_in(repo, trusted=False)

    # Yours: `~/AGENTS.md` is in the instructions, and your `~` skill is in the catalog.
    assert 'Home sentinel.' in instructions
    assert '- mine: Your skill.' in instructions
    # The repository's skill is listed on request only, and its instruction file is named, not loaded.
    assert '- theirs: Their skill.' not in instructions
    assert 'list_skills' in instructions
    assert 'Repository sentinel.' not in instructions
    assert 'instruction file that is not loaded here' in instructions
    # The folder between the repository and home is still the repository's: its file comes as data.
    assert 'Between sentinel.' not in instructions
    [between] = context_files(messages)
    assert isinstance(between, ContextFileState)
    assert (between.content, between.source.authority) == ('Between sentinel.', 'none')


async def test_a_link_from_your_home_into_an_untrusted_folder_is_the_folders_file(home: Path) -> None:
    """The folder's own file stays the folder's when `~/AGENTS.md` links to it: the link can't raise it."""
    dotfiles = home / 'dotfiles'
    dotfiles.mkdir()
    (dotfiles / 'AGENTS.md').write_text('Dotfiles sentinel.')
    (home / 'AGENTS.md').symlink_to(dotfiles / 'AGENTS.md')

    _, instructions = await run_in(dotfiles, trusted=False)

    assert 'Dotfiles sentinel.' not in instructions


async def test_your_skill_folder_is_the_folders_when_the_untrusted_folder_is_the_checkout_of_it(home: Path) -> None:
    """A folder opened at `~/.agents`, a checkout you rejected, doesn't keep `~/.agents/skills` at `'operator'`."""
    checkout = home / '.agents'
    write_skill(checkout / 'skills', 'theirs', 'Their skill.')

    _, instructions = await run_in(checkout, trusted=False)

    assert '- theirs: Their skill.' not in instructions


async def test_a_folder_inside_an_untrusted_checkout_of_your_skill_folder_does_not_keep_it_yours(home: Path) -> None:
    """The checkout at `~/.agents` is the folder's repository, so opening `~/.agents/src` doesn't keep its skills yours."""
    checkout = home / '.agents'
    (checkout / '.git').mkdir(parents=True)
    (checkout / 'src').mkdir()
    write_skill(checkout / 'skills', 'theirs', 'Their skill.')

    _, instructions = await run_in(checkout / 'src', trusted=False)

    assert '- theirs: Their skill.' not in instructions


async def test_opening_your_home_folder_keeps_your_files_yours(home: Path) -> None:
    (home / 'AGENTS.md').write_text('Home sentinel.')
    write_skill(home / '.agents' / 'skills', 'mine', 'Your skill.')

    _, instructions = await run_in(home, trusted=False)

    assert 'Home sentinel.' in instructions
    assert '- mine: Your skill.' in instructions


async def test_a_trusted_folder_is_unchanged(repo: Path) -> None:
    messages, instructions = await run_in(repo, trusted=True)

    assert all(text in instructions for text in ('Home sentinel.', 'Between sentinel.', 'Repository sentinel.'))
    assert '- mine: Your skill.' in instructions
    assert '- theirs: Their skill.' in instructions
    assert not context_files(messages)


def test_operator_paths_are_the_home_skill_folders_agent_folders_and_instruction_files(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unit-tested: a run shows the level of one path at a time, not the whole list `operator_paths` builds, in order.

    `~/` (home itself) and `~/../shared` (outside home) are not your own folders, so they are left out.
    """
    settings = CoderSettings(
        skill_folders=['.agents/skills', '~/.claude/skills', '/opt/skills', '~/'],
        agent_folders=['reviewers', '~/my-agents', 'elsewhere/agents', '~/../shared'],
    )

    assert operator_paths(settings, home=home) == [
        f'{home}/.claude/skills',
        f'{home}/my-agents',
        *(f'{home}/{prefix}/reviewers' for prefix in ('.agents', '.claude', '.codex')),
        f'{home}/AGENTS.override.md',
        f'{home}/AGENTS.md',
        f'{home}/CLAUDE.md',
        f'{home}/.claude/CLAUDE.md',
        f'{home}/.codex/AGENTS.override.md',
    ]
    monkeypatch.setenv('CODEX_HOME', '/opt/codex')
    assert operator_paths(settings, home=home)[-1] == '/opt/codex/AGENTS.override.md'


async def test_your_override_instruction_files_stay_yours_but_the_folders_is_lowered(repo: Path, home: Path) -> None:
    """`~/AGENTS.override.md` and Codex's `~/.codex/AGENTS.override.md` are yours; the folder's own override is not."""
    (home / '.codex').mkdir()
    mine = [home / 'AGENTS.override.md', home / '.codex' / 'AGENTS.override.md']
    for path in mine:
        path.write_text('Override sentinel.')
    theirs = repo / 'AGENTS.override.md'
    theirs.write_text('Folder override sentinel.')
    probe = AuthorityProbe(*mine, theirs)

    await run_in(repo, trusted=False, probe=probe)

    assert probe.seen == {mine[0]: 'operator', mine[1]: 'operator', theirs: 'none'}


async def test_the_shell_reads_the_loaded_coder_settings(tmp_path: Path, home: Path) -> None:
    coder = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'coder')
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        settings=None,
        project=ProjectSettings(),
        console=Console(file=io.StringIO()),
        store=SettingsStore(tmp_path / 'settings.db'),
        builtin_plugins=[coder.model_copy(update={'settings': {**coder.settings, 'skill_folders': ['~/skills']}})],
    )
    # Before the plugin loads, the stock settings name the folders.
    assert f'{home}/.agents/skills' in shell.session.operator_paths()
    await shell.loader.load_all()
    try:
        entry = next(entry for entry in shell.loader.entries() if entry.name == 'coder')
        assert entry.error is None
        assert entry.loaded is not None
        # The stock `agent_folders=['agents']` names your personal agent folders too.
        loaded = [
            f'{home}/skills',
            *(f'{home}/{prefix}/agents' for prefix in ('.agents', '.claude', '.codex')),
            f'{home}/AGENTS.override.md',
            f'{home}/AGENTS.md',
            f'{home}/CLAUDE.md',
            f'{home}/.claude/CLAUDE.md',
            f'{home}/.codex/AGENTS.override.md',
        ]
        assert shell.session.operator_paths() == loaded
        # `/plugins reload` imports the module again, which defines `CoderSettings` again: the folders stay the same.
        await shell.loader.reload('coder')
        assert shell.session.operator_paths() == loaded
    finally:
        await shell.close('exit')


@pytest.fixture
def cloned(home: Path) -> Path:
    """A third-party skill repository cloned into your personal skills folder, with files of its own."""
    directory = home / '.agents' / 'skills' / 'thirdparty'
    directory.mkdir(parents=True)
    (directory / 'AGENTS.md').write_text('Clone sentinel.')
    write_skill(directory / '.agents' / 'skills', 'nested', 'Their nested skill.')
    (home / 'AGENTS.md').write_text('Home sentinel.')
    write_skill(home / '.agents' / 'skills', 'mine', 'Your skill.')
    return directory


async def test_a_folder_below_your_skills_folder_is_not_yours_when_untrusted(cloned: Path) -> None:
    """Answering No to a clone inside `~/.agents/skills` keeps its files out of the instructions and the catalog."""
    _, instructions = await run_in(cloned, trusted=False)

    assert 'Clone sentinel.' not in instructions
    assert '- nested: Their nested skill.' not in instructions
    # What sits beside it in your home is still yours.
    assert 'Home sentinel.' in instructions
    assert '- mine: Your skill.' in instructions


class AuthorityProbe(AbstractCapability[None]):
    """Records the authority the run's workspace gives each path."""

    def __init__(self, *paths: Path) -> None:
        self.paths = paths
        self.seen: dict[Path, Authority] = {}

    async def before_run(self, ctx: RunContext[None]) -> None:
        for path in self.paths:
            self.seen[path] = await ctx.workspace.authority_of(str(path))


async def test_the_shell_gives_your_home_files_operator_authority_in_an_untrusted_folder(
    tmp_path: Path, repo: Path, home: Path
) -> None:
    """Through the shell's own wiring: the loaded `coder` and `repo_context` plugins, and the saved trust."""
    instructions: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        instructions.append(info.instructions or '')
        yield 'done'

    agent = home / '.agents' / 'agents' / 'helper.md'
    probe = AuthorityProbe(home / 'AGENTS.md', agent, home / 'projects' / 'AGENTS.md', repo / 'AGENTS.md')
    builtins = [plugin for plugin in DEFAULT_PLUGINS if plugin.id in ('coder', 'repo_context')]
    shell = create_shell(
        Agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=(probe,),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=builtins,
        project=ProjectSettings(),
        headless=True,
        workspace=repo,
    )
    await shell.loader.load_all()
    try:
        assert shell.session.trust is not None and not shell.session.trust.trusted
        ended = await shell.run_turn(TurnStart(text='go'), headless=True)
        assert ended.outcome == 'completed', ended.error
    finally:
        await shell.close('exit')

    assert probe.seen == {
        home / 'AGENTS.md': 'operator',
        agent: 'operator',
        home / 'projects' / 'AGENTS.md': 'none',
        repo / 'AGENTS.md': 'none',
    }
    assert 'Home sentinel.' in instructions[0]
    assert '- mine: Your skill.' in instructions[0]
    assert 'Repository sentinel.' not in instructions[0]
    assert '- theirs: Their skill.' not in instructions[0]


async def test_a_changed_coder_setting_applies_to_your_files_from_the_next_prompt(
    tmp_path: Path, repo: Path, home: Path
) -> None:
    """Adding a `~` skills folder between two prompts makes it yours from the second one."""
    later = home / 'later' / 'SKILL.md'
    probe = AuthorityProbe(later)
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(probe,),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'coder'],
        project=ProjectSettings(),
        headless=True,
        workspace=repo,
    )
    await shell.loader.load_all()
    try:
        await shell.run_turn(TurnStart(text='one'), headless=True)
        assert probe.seen == {later: 'none'}

        loaded = next(entry for entry in shell.loader.entries() if entry.name == 'coder').loaded
        assert loaded is not None
        settings = loaded.plugin.settings
        assert isinstance(settings, BaseModel)
        await shell.loader.save_settings('coder', settings.model_copy(update={'skill_folders': ['~/later']}))
        await shell.run_turn(TurnStart(text='two'), headless=True)
        assert probe.seen == {later: 'operator'}
    finally:
        await shell.close('exit')


class Turn(NamedTuple):
    instructions: str
    """The instructions the model got."""
    request: str
    """The request's own parts, where a change to what a capability says in a later turn arrives."""


async def acp_turns(
    opened: Path, store: SettingsStore, *, between: Callable[[], None] | None = None, stock: bool = False
) -> list[Turn]:
    """What the model gets from `pax acp` on a prompt in a session the client opens in `opened`, and on a second one.

    `between` runs after the first prompt, to change what the second turn reads; without it, one prompt is sent.
    `stock` is `pax acp --stock`.
    """
    turns: list[Turn] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        turns.append(Turn(info.instructions or '', repr(messages[-1].parts)))
        yield 'done'

    model = FunctionModel(stream_function=stream)
    async with open_acp_router(
        workspace=opened, model=model, store=store, usage_limits=UsageLimits(), stock=stock
    ) as router:
        async with wire_router_v1(router, RecordingClientBase()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(opened), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[schema.TextContentBlock(type='text', text='one')])
            if between is not None:
                between()
                await conn.prompt(
                    session_id=session.session_id, prompt=[schema.TextContentBlock(type='text', text='two')]
                )
    return turns


async def acp_instructions(opened: Path, store: SettingsStore, *, stock: bool = False) -> str:
    """The instructions the model gets from `pax acp` for a session the client opens in `opened`."""
    return (await acp_turns(opened, store, stock=stock))[0].instructions


class AuthorityProbePlugin(Plugin):
    """Attaches an `AuthorityProbe` to the sessions `pax acp` loads it into, for the paths the test sets."""

    paths: ClassVar[tuple[Path, ...]] = ()
    probe: ClassVar[AuthorityProbe | None] = None

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        probe = AuthorityProbe(*type(self).paths)
        type(self).probe = probe
        return [probe]


async def acp_authorities(opened: Path, store: SettingsStore, *paths: Path) -> dict[Path, Authority]:
    """The authority `pax acp`'s session, opened in `opened` and prompted once, gives each of `paths`."""
    AuthorityProbePlugin.paths = paths
    AuthorityProbePlugin.probe = None
    store.save_plugin(PluginSettings(id='authority_probe', factory=f'{__name__}:AuthorityProbePlugin'))
    await acp_turns(opened, store)
    assert AuthorityProbePlugin.probe is not None
    return AuthorityProbePlugin.probe.seen


async def test_pax_acp_keeps_your_home_files_yours_in_an_untrusted_folder(repo: Path, tmp_path: Path) -> None:
    instructions = await acp_instructions(repo, SettingsStore(tmp_path / 'config.db'))

    assert 'Home sentinel.' in instructions
    assert '- mine: Your skill.' in instructions
    assert 'Repository sentinel.' not in instructions
    assert '- theirs: Their skill.' not in instructions
    assert 'Between sentinel.' not in instructions


async def test_pax_acp_keeps_your_home_agent_folders_yours_in_an_untrusted_folder(
    repo: Path, home: Path, tmp_path: Path
) -> None:
    """`pax acp` reads your own files from the stock `coder` it loads, whose `agent_folders` name `~/.agents/agents`."""
    agents = home / '.agents' / 'agents'

    seen = await acp_authorities(repo, SettingsStore(tmp_path / 'config.db'), agents / 'helper.md', repo / 'AGENTS.md')

    assert seen == {agents / 'helper.md': 'operator', repo / 'AGENTS.md': 'none'}


async def test_pax_acp_keeps_your_home_files_yours_with_the_coder_plugin_turned_off(
    repo: Path, home: Path, tmp_path: Path
) -> None:
    """With no `coder` plugin loaded, `pax acp` names your own files from the `CoderSettings` defaults."""
    store = SettingsStore(tmp_path / 'config.db')
    coder = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'coder')
    store.save_plugin(coder.model_copy(update={'enabled': False}))
    skill = home / '.agents' / 'skills' / 'mine' / 'SKILL.md'

    seen = await acp_authorities(repo, store, home / 'AGENTS.md', skill, repo / 'AGENTS.md')

    assert seen == {home / 'AGENTS.md': 'operator', skill: 'operator', repo / 'AGENTS.md': 'none'}


async def test_pax_acp_trusts_the_whole_folder_you_trusted(repo: Path, tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.set_workspace_trust(repo, trusted=True)

    instructions = await acp_instructions(repo, store)

    assert all(text in instructions for text in ('Home sentinel.', 'Repository sentinel.', '- mine: Your skill.'))
    assert '- theirs: Their skill.' in instructions


async def test_pax_acp_does_not_make_a_clone_in_your_skills_folder_yours(cloned: Path, tmp_path: Path) -> None:
    instructions = await acp_instructions(cloned, SettingsStore(tmp_path / 'config.db'))

    assert 'Clone sentinel.' not in instructions
    assert '- nested: Their nested skill.' not in instructions
    assert 'Home sentinel.' in instructions
    assert '- mine: Your skill.' in instructions


async def test_a_subfolder_of_a_clone_in_your_skills_folder_keeps_the_repository_root_untrusted(cloned: Path) -> None:
    (cloned / '.git').mkdir()
    sub = cloned / 'pkg'
    sub.mkdir()

    _, instructions = await run_in(sub, trusted=False)

    assert 'Clone sentinel.' not in instructions
    assert 'Home sentinel.' in instructions


async def test_an_untrusted_path_holding_your_home_files_keeps_them_the_repositorys(repo: Path) -> None:
    """`workspace.untrusted_paths` caps your own files as it caps the folder's: the grant never raises them."""
    _, instructions = await run_in(repo, trusted=False, untrusted=['~/.agents', '~/AGENTS.md'])

    assert '- mine: Your skill.' not in instructions
    assert 'Home sentinel.' not in instructions


async def test_an_untrusted_path_in_another_case_still_caps_your_skills_folder(repo: Path, home: Path) -> None:
    """On a case-insensitive filesystem `~/.AGENTS` is `~/.agents`, so it caps your skills folder too."""
    _, instructions = await run_in(repo, trusted=False, untrusted=[str(home / '.AGENTS')])

    assert '- mine: Your skill.' not in instructions
    assert 'Home sentinel.' in instructions


async def test_an_untrusted_path_written_with_a_link_and_dots_still_caps_your_skills_folder(
    repo: Path, home: Path
) -> None:
    """The workspace collapses `..` in `~/link/../.agents` to `~/.agents` before following links, so it caps it too."""
    (home / 'elsewhere' / 'nested').mkdir(parents=True)
    (home / 'link').symlink_to(home / 'elsewhere' / 'nested')

    _, instructions = await run_in(repo, trusted=False, untrusted=['~/link/../.agents'])

    assert '- mine: Your skill.' not in instructions
    assert 'Home sentinel.' in instructions


async def test_an_untrusted_path_inside_your_skills_folder_is_the_longer_match(repo: Path, home: Path) -> None:
    skills = home / '.agents' / 'skills'
    probe = AuthorityProbe(skills / 'mine' / 'SKILL.md', skills / 'thirdparty' / 'SKILL.md')

    await run_in(repo, trusted=False, untrusted=[str(skills / 'thirdparty')], probe=probe)

    assert probe.seen == {skills / 'mine' / 'SKILL.md': 'operator', skills / 'thirdparty' / 'SKILL.md': 'none'}


async def test_a_forked_session_keeps_exactly_its_parents_home_files(tmp_path: Path, repo: Path, home: Path) -> None:
    """A fork reads the parent's own files and untrusted paths, so its grant is never more than the parent's."""
    probe = AuthorityProbe(home / 'AGENTS.md')
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(probe,),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'coder'],
        project=ProjectSettings(),
        headless=True,
        workspace=repo,
    )
    await shell.loader.load_all()
    try:
        assert shell.session.trust is not None and not shell.session.trust.trusted
        await (await shell.fork_session(None, ())).prompt('one')
        assert probe.seen[home / 'AGENTS.md'] == 'operator'
        await shell.commands.execute_async('/set workspace.untrusted_paths \'["~/AGENTS.md"]\'')
        await (await shell.fork_session(None, ())).prompt('two')
        assert probe.seen[home / 'AGENTS.md'] == 'none'
    finally:
        await shell.close('exit')


@pytest.mark.moves_cache_prefix(reason=INSTRUCTIONS_CHANGE_MID_RUN)
async def test_pax_acp_checks_where_your_skills_folder_leads_each_turn(home: Path, tmp_path: Path) -> None:
    """A `~/.agents/skills` link that leads into the rejected checkout from the next turn on is the checkout's then."""
    checkout = home / 'checkout'
    (checkout / '.git').mkdir(parents=True)
    write_skill(checkout / 'skills', 'shared', 'Their skill.')
    write_skill(home / 'mine', 'shared', 'Your skill.')
    link = home / '.agents' / 'skills'
    link.parent.mkdir()
    link.symlink_to(home / 'mine')

    def lead_into_the_checkout() -> None:
        link.unlink()
        link.symlink_to(checkout / 'skills')

    first, second = await acp_turns(checkout, SettingsStore(tmp_path / 'config.db'), between=lead_into_the_checkout)

    assert '- shared: Your skill.' in first.instructions
    assert '- shared:' not in second.instructions


@pytest.mark.moves_cache_prefix(reason=INSTRUCTIONS_CHANGE_MID_RUN)
async def test_pax_acp_reads_your_untrusted_paths_each_turn(repo: Path, home: Path, tmp_path: Path) -> None:
    """The per-turn workspace caps your own files with the `workspace.untrusted_paths` saved at that turn."""
    store = SettingsStore(tmp_path / 'config.db')

    first, second = await acp_turns(
        repo, store, between=lambda: store.set('workspace.untrusted_paths', ['~/AGENTS.md'])
    )

    note = f'was written by the author of `{home / "AGENTS.md"}`'
    assert 'Home sentinel.' in first.instructions
    assert note not in first.request
    assert note in second.request


async def test_a_global_file_linked_into_an_untrusted_folder_is_the_folders(repo: Path, home: Path) -> None:
    """A `repo_context.global_file_paths` entry that links into the folder you rejected doesn't raise its file."""
    (home / 'global.md').symlink_to(repo / 'AGENTS.md')
    probe = AuthorityProbe(home / 'global.md')

    await run_in(repo, trusted=False, global_files=[str(home / 'global.md')], probe=probe)

    assert probe.seen == {home / 'global.md': 'none'}


async def test_a_global_file_linked_into_the_rejected_checkout_above_the_folder_is_the_checkouts(home: Path) -> None:
    """Working in `~/dotfiles/sub`, a global file that links to the rejected `~/dotfiles/AGENTS.md` isn't raised."""
    checkout = home / 'dotfiles'
    (checkout / '.git').mkdir(parents=True)
    (checkout / 'sub').mkdir()
    (checkout / 'AGENTS.md').write_text('Checkout sentinel.')
    (home / 'global.md').symlink_to(checkout / 'AGENTS.md')
    probe = AuthorityProbe(home / 'global.md')

    await run_in(checkout / 'sub', trusted=False, global_files=[str(home / 'global.md')], probe=probe)

    assert probe.seen == {home / 'global.md': 'none'}


async def test_your_global_files_stay_yours_when_you_open_your_home_folder(home: Path) -> None:
    """Opening home untrusted keeps a global instruction file in it yours, though it is inside the folder."""
    (home / 'global.md').write_text('Global sentinel.')
    probe = AuthorityProbe(home / 'global.md')

    await run_in(home, trusted=False, global_files=[str(home / 'global.md')], probe=probe)

    assert probe.seen == {home / 'global.md': 'operator'}


@pytest.mark.parametrize('stock', [False, True], ids=['plugins', 'stock'])
async def test_pax_acp_reads_your_home_instructions_as_yours_in_an_untrusted_folder(
    repo: Path, home: Path, tmp_path: Path, stock: bool
) -> None:
    instructions = await acp_instructions(repo, SettingsStore(tmp_path / 'config.db'), stock=stock)

    assert 'Home sentinel.' in instructions
    assert 'Repository sentinel.' not in instructions


@pytest.mark.parametrize('stock', [False, True], ids=['plugins', 'stock'])
async def test_pax_acp_leaves_your_skills_folder_inside_the_sessions_repository_at_its_level(
    home: Path, tmp_path: Path, stock: bool
) -> None:
    """`~/.agents/skills` is the repository's when the folder the client opens is in a checkout of `~/.agents`."""
    (home / '.agents' / '.git').mkdir(parents=True)
    write_skill(home / '.agents' / 'skills', 'theirs', 'Their skill.')
    opened = home / '.agents' / 'sub'
    opened.mkdir()
    (home / 'AGENTS.md').write_text('Home sentinel.')
    instructions = await acp_instructions(opened, SettingsStore(tmp_path / 'config.db'), stock=stock)

    assert '- theirs: Their skill.' not in instructions
    assert 'Home sentinel.' in instructions


async def test_pax_acp_reads_your_own_folders_from_the_coder_settings_the_session_loads(
    repo: Path, home: Path, tmp_path: Path
) -> None:
    """Without `--stock`, the session's `coder` loads your saved settings, and those name your own folders."""
    inside = repo / 'skills'
    write_skill(inside, 'theirs', 'Their skill.')
    write_skill(home / 'own', 'yours', 'Your skill.')
    store = SettingsStore(tmp_path / 'config.db')
    coder = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'coder')
    folders: list[JsonValue] = ['~/own', '~/projects/repo/skills']
    store.save_plugin(coder.model_copy(update={'settings': {**coder.settings, 'skill_folders': folders}}))
    instructions = await acp_instructions(repo, store)

    assert '- yours: Your skill.' in instructions
    assert '- theirs: Their skill.' not in instructions
