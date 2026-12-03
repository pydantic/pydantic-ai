"""Your own home files keep `'operator'` authority in a folder you do not trust."""

import io
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.repo_context import ContextFilePart
from pydantic_ai_pax.app import DEFAULT_PLUGINS, create_stock_agent
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin, CoderSettings, operator_paths
from pydantic_ai_pax.builtin_plugins.repo_context import RepoContextPlugin
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginHost, collect
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust, trust_scope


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


async def run_in(repo: Path, *, trusted: bool) -> tuple[list[ModelMessage], str]:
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
            workspace=lambda: repo,
        )

    coder = CoderPlugin[None].from_host(host('coder', repo_context=False, sub_agents=False))
    await coder.prepare()
    repo_context = RepoContextPlugin[None].from_host(host('repo_context'))
    session = Session(
        create_stock_agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=[*collect(coder).capabilities, *collect(repo_context).capabilities],
        workspace=repo,
    )
    session.trust = WorkspaceTrust(scope=trust_scope(repo), trusted=trusted)
    session.operator_paths = lambda: operator_paths(CoderSettings(), home=Path.home())
    result = await session.prompt('go')
    return result.all_messages(), instructions[0]


def context_files(messages: list[ModelMessage]) -> list[ContextFilePart]:
    return [part for message in messages for part in message.parts if isinstance(part, ContextFilePart)]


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
    assert (between.content, between.source.authority) == ('Between sentinel.', 'none')


async def test_a_trusted_folder_is_unchanged(repo: Path) -> None:
    messages, instructions = await run_in(repo, trusted=True)

    assert all(text in instructions for text in ('Home sentinel.', 'Between sentinel.', 'Repository sentinel.'))
    assert '- mine: Your skill.' in instructions
    assert '- theirs: Their skill.' in instructions
    assert not context_files(messages)


def test_operator_paths_are_the_home_skill_folders_agent_folders_and_instruction_files(home: Path) -> None:
    settings = CoderSettings(
        skill_folders=['.agents/skills', '~/.claude/skills', '/opt/skills'],
        agent_folders=['reviewers', '~/my-agents', 'elsewhere/agents'],
    )

    assert operator_paths(settings, home=home) == [
        f'{home}/.claude/skills',
        f'{home}/my-agents',
        *(f'{home}/{prefix}/reviewers' for prefix in ('.agents', '.claude', '.codex')),
        f'{home}/AGENTS.md',
        f'{home}/CLAUDE.md',
    ]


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
        builtin_plugins=[coder.model_copy(update={'settings': {'skill_folders': ['~/skills']}})],
    )
    # Before the plugin loads, the stock settings name the folders.
    assert f'{home}/.agents/skills' in shell.session.operator_paths()
    await shell.loader.load_all()
    try:
        assert shell.session.operator_paths() == [f'{home}/skills', f'{home}/AGENTS.md', f'{home}/CLAUDE.md']
    finally:
        await shell.loader.close('exit')
