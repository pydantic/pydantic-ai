"""Folder trust: the first-run question, `/trust`, the footer, where the decision is kept, and what it sets."""

import io
import json
import os
import subprocess
from pathlib import Path

import anyio
import pytest
from prompt_toolkit.input import create_pipe_input
from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace, WrapperCapability
from pydantic_ai.messages import Authority
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai_pax.app import _decide_trust  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_pax.cli import cli, headless, web
from pydantic_ai_pax.commands import config_command
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings, load_project_settings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.process import PaxProcess
from pydantic_ai_pax.runtime.session import Session, run_folder_authority, workspace_authority
from pydantic_ai_pax.runtime.session_runtime import PINNED_TRUST_NOTE, SessionRuntime, create_shell
from pydantic_ai_pax.runtime.session_workspace import SessionWorkspace
from pydantic_ai_pax.runtime.workspace_trust import (
    WorkspaceTrust,
    describe,
    display_path,
    needs_folder_trust,
    prompt_detail,
    repository_files,
    repository_git_dirs,
    trust_command,
    trust_scope,
    undecided_notice,
)
from pydantic_ai_pax.ui.menus.trust_prompt import TrustPrompt, ask_trust
from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptBuffer
from pydantic_ai_pax.ui.prompt.question_input import Paste, QuestionKey, TranscriptKey
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.status import Status
from tests.pax.home import fake_home


def git(directory: Path, *args: str) -> str:
    return subprocess.run(
        ['git', '-C', str(directory), *args], check=True, capture_output=True, text=True, timeout=15
    ).stdout.strip()


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', os.devnull)
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    repo = tmp_path / 'repo'
    repo.mkdir()
    git(repo, 'init', '--quiet', '--initial-branch=main')
    git(repo, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '--quiet', '--allow-empty', '-m', 'first')
    return repo.resolve()


class AuthorityProbe(AbstractCapability[None]):
    """Records the authority each run's workspace gives the folder's instruction file."""

    def __init__(self) -> None:
        self.seen: list[Authority] = []

    async def before_run(self, ctx: RunContext[None]) -> None:
        self.seen.append(await ctx.workspace.authority_of('AGENTS.md'))


def shell_in(directory: Path, store: SettingsStore, *plugins: AbstractCapability[None]) -> SessionRuntime[None, str]:
    return create_shell(
        Agent(TestModel(call_tools=[]), deps_type=type(None), output_type=str),
        deps=None,
        plugins=plugins,
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=directory,
    )


async def test_a_folder_is_untrusted_until_you_trust_it(tmp_path: Path) -> None:
    """Nothing decided: the run's files are the repository's (`'none'`); `/trust yes` makes them yours."""
    probe = AuthorityProbe()
    store = SettingsStore(tmp_path / 'config.db')
    shell = shell_in(tmp_path, store, probe)
    try:
        assert shell.session.trust is not None and not shell.session.trust.decided
        assert 'untrusted' in shell.status.text()
        await shell.session.prompt('one')
        assert await shell.commands.execute_async('/trust yes') == (
            f'Trusted {tmp_path.resolve()}. Applies from the next prompt.'
        )
        assert 'untrusted' not in shell.status.text() and 'trusted' in shell.status.text()
        await shell.session.prompt('two')
        assert (await shell.commands.execute_async('/trust no')).startswith(f'Untrusted {tmp_path.resolve()}.')
        await shell.session.prompt('three')
        assert (await shell.commands.execute_async('/trust')).startswith('This folder is untrusted.\n')
        assert probe.seen == ['none', 'operator', 'none']
        forked = await shell.fork_session(None, ())
        await forked.prompt('four')
        assert probe.seen == ['none', 'operator', 'none', 'none']
        assert store.workspace_trust(tmp_path.resolve()) is False
        with pytest.raises(ValueError, match=r'Usage: /trust \[yes\|no\]'):
            await shell.commands.execute_async('/trust maybe')
    finally:
        await shell.close('exit')


def agent_shell(
    directory: Path,
    store: SettingsStore,
    *capabilities: AbstractCapability[None],
    agent_folder: Path | None = None,
) -> tuple[SessionRuntime[None, str], AuthorityProbe]:
    """A shell launched in `directory` running a supplied agent that holds `capabilities`, with a probe beside it."""
    probe = AuthorityProbe()
    agent = Agent(TestModel(call_tools=[]), deps_type=type(None), output_type=str, capabilities=list(capabilities))
    shell = create_shell(
        agent,
        deps=None,
        plugins=(probe,),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=directory,
        agent_folder=agent_folder,
    )
    return shell, probe


async def test_a_workspace_the_agent_pinned_elsewhere_is_not_asked_about(tmp_path: Path, terminal: Console) -> None:
    """Authority follows whoever chose the path: an explicit root that isn't the launch directory keeps its authority."""
    launch, pinned = tmp_path / 'launch', tmp_path / 'pinned'
    launch.mkdir()
    pinned.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    # Even a launch directory you declined never lowers what the agent's own code declared for another folder.
    store.set_workspace_trust(launch.resolve(), trusted=False)

    async def never(target: str, detail: str) -> bool:  # pragma: no cover
        raise AssertionError('asked about a folder the agent chose')

    shell, probe = agent_shell(launch, store, LocalWorkspace(pinned))
    try:
        assert shell.session.trust is None
        # What Pax derives from the launch directory, such as a `/workspace` copy of it, keeps your decision there.
        with shell.session.shell_line_scope():
            assert run_folder_authority() == 'none'
        await _decide_trust(shell, console=terminal, ask=never)
        await shell.session.prompt('go')
        assert probe.seen == ['operator']
        assert 'trusted' not in shell.status.text()
        assert undecided_notice(shell.session.trust) is None
        assert terminal.file.getvalue() == ''  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType]
        # `/trust` changes that decision, for the derived workspaces only.
        assert (await shell.commands.execute_async('/trust yes')).endswith(f'\n{PINNED_TRUST_NOTE}')
        assert store.workspace_trust(launch.resolve()) is True
        with shell.session.shell_line_scope():
            assert run_folder_authority() == 'operator'
        await shell.session.prompt('again')
        assert probe.seen == ['operator', 'operator']
        assert 'trusted' not in shell.status.text()

        # Moving the session elsewhere doesn't bring folder trust in either.
        elsewhere = tmp_path / 'elsewhere'
        elsewhere.mkdir()
        workspace = SessionWorkspace(
            session=shell.session,
            context=shell.context,
            loader=shell.loader,
            status=shell.status,
            settings=lambda _: Settings(model=None),
        )
        store.set_workspace_trust(elsewhere.resolve(), trusted=True)
        await workspace.move(str(elsewhere))
        assert shell.session.trust is None
        with shell.session.shell_line_scope():
            assert run_folder_authority() == 'operator'
    finally:
        await shell.close('exit')


async def test_a_pinned_workspace_declares_its_own_authority(tmp_path: Path) -> None:
    """With no question, the workspace's declared `authority` applies, as outside Pax."""
    launch, pinned = tmp_path / 'launch', tmp_path / 'pinned'
    launch.mkdir()
    pinned.mkdir()
    shell, probe = agent_shell(launch, SettingsStore(tmp_path / 'config.db'), LocalWorkspace(pinned, authority='none'))
    try:
        assert shell.session.trust is None
        await shell.session.prompt('go')
        assert probe.seen == ['none']
    finally:
        await shell.close('exit')


async def test_a_launch_directory_workspace_is_asked_about(
    tmp_path: Path, terminal: Console, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`LocalWorkspace('.')` means wherever Pax was launched, which Pax picked: the question stays."""
    launch = tmp_path / 'launch'
    launch.mkdir()
    monkeypatch.chdir(launch)
    asked: list[str] = []

    async def answer(target: str, detail: str) -> bool:
        asked.append(target)
        return True

    shell, _ = agent_shell(launch, SettingsStore(tmp_path / 'config.db'), LocalWorkspace('.'))
    try:
        assert shell.session.trust is not None and 'untrusted' in shell.status.text()
        await _decide_trust(shell, console=terminal, ask=answer)
        assert asked == [str(launch.resolve())]
    finally:
        await shell.close('exit')


async def test_a_workspace_pinned_at_import_is_compared_with_where_the_agent_was_imported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--resume` moves Pax after `LocalWorkspace('.')` pinned its root: it is still Pax's pick."""
    imported, moved = tmp_path / 'imported', tmp_path / 'moved'
    imported.mkdir()
    moved.mkdir()
    monkeypatch.chdir(imported)
    workspace = LocalWorkspace('.')
    monkeypatch.chdir(moved)
    assert not needs_folder_trust([workspace], moved), 'compared with the session folder, it looks pinned elsewhere'
    shell, _ = agent_shell(moved, SettingsStore(tmp_path / 'config.db'), workspace, agent_folder=imported.resolve())
    try:
        assert shell.session.trust is not None
    finally:
        await shell.close('exit')


async def test_the_answer_for_the_folder_the_agent_pinned_holds_after_pax_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--resume` moves Pax to another folder, but `LocalWorkspace('.')` stays where it was pinned: the decision is that folder's."""
    imported, moved = tmp_path / 'imported', tmp_path / 'moved'
    imported.mkdir()
    moved.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    store.set_workspace_trust(imported.resolve(), trusted=False)
    store.set_workspace_trust(moved.resolve(), trusted=True)
    monkeypatch.chdir(imported)
    workspace = LocalWorkspace('.')
    monkeypatch.chdir(moved)
    shell, _ = agent_shell(moved, store, workspace, agent_folder=imported.resolve())
    try:
        assert shell.session.trust is not None and not shell.session.trust.trusted
    finally:
        await shell.close('exit')


async def test_a_workspaceless_pax_agent_is_not_asked_about_the_launch_directory(tmp_path: Path) -> None:
    """`--agent` with no workspace gets none from Pax: no question or marker; shell lines keep the saved decision."""
    store = SettingsStore(tmp_path / 'config.db')
    store.set_workspace_trust(tmp_path.resolve(), trusted=False)
    shell, _ = agent_shell(tmp_path, store, agent_folder=tmp_path.resolve())
    try:
        assert shell.session.trust is None
        assert 'trusted' not in shell.status.text()
        with shell.session.shell_line_scope():
            assert run_folder_authority() == 'none'
    finally:
        await shell.close('exit')


async def test_an_agent_with_a_supplied_workspace_is_still_asked(tmp_path: Path) -> None:
    """`--agent` with a plugin that supplies the workspace, such as a sandbox, still gets the question, as on main."""

    class Supplier(AbstractCapability[None]):
        def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
            return None  # pragma: no cover

    shell, _ = agent_shell(tmp_path, SettingsStore(tmp_path / 'config.db'), Supplier(), agent_folder=tmp_path.resolve())
    try:
        assert shell.session.trust is not None
    finally:
        await shell.close('exit')


@pytest.mark.parametrize('pax_agent', [True, False], ids=['pax-agent', 'chat-launcher'])
async def test_the_answer_applies_to_an_agents_own_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pax_agent: bool
) -> None:
    """`LocalWorkspace('.')` gets the folder's trust from `--agent` or a `chat()` launcher; its commands get no keys."""
    store = SettingsStore(tmp_path / 'config.db')
    store.set_workspace_trust(tmp_path.resolve(), trusted=False)
    monkeypatch.chdir(tmp_path)
    for name in ('PAX_TEST_USER_VAR', 'GROQ_API_KEY', 'GITHUB_TOKEN'):
        monkeypatch.setenv(name, 'secret')
    envs: list[str] = []

    class EnvProbe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            result = await ctx.workspace.run('echo "$PAX_TEST_USER_VAR:$GROQ_API_KEY:$GITHUB_TOKEN:$MINE"', shell=True)
            envs.append(result.stdout.strip())

    workspace = LocalWorkspace[None]('.', env={'MINE': 'kept'})
    agent_folder = tmp_path.resolve() if pax_agent else None
    shell, probe = agent_shell(tmp_path, store, workspace, EnvProbe(), agent_folder=agent_folder)
    try:
        await shell.session.prompt('go')
        assert (probe.seen, envs) == (['none'], [':::kept'])
        assert workspace.authority == 'operator', "the agent's own instance is left alone"
    finally:
        await shell.close('exit')


async def test_a_live_move_keeps_the_answer_about_the_folder_the_agent_is_pinned_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/cd` moves the session out of a declined checkout, but the agent's workspace stays in it: the decision is the checkout's."""
    imported, destination = tmp_path / 'imported', tmp_path / 'destination'
    imported.mkdir()
    destination.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    store.set_workspace_trust(imported.resolve(), trusted=False)
    store.set_workspace_trust(destination.resolve(), trusted=True)
    monkeypatch.chdir(imported)
    shell, _ = agent_shell(imported, store, LocalWorkspace('.'), agent_folder=imported.resolve())
    try:
        assert shell.session.trust is not None and not shell.session.trust.trusted
        assert shell.status.trust() == 'untrusted'
        workspace = SessionWorkspace(
            session=shell.session,
            context=shell.context,
            loader=shell.loader,
            status=shell.status,
            settings=lambda _: Settings(model=None),
        )
        await workspace.move(str(destination))

        assert not shell.session.trust.trusted, 'the destination is trusted, but the agent still works in the checkout'
        assert shell.status.trust() is None, "the footer doesn't put the checkout's decision beside the destination"
    finally:
        await shell.close('exit')


async def test_a_workspace_a_caller_passes_to_chat_gets_the_same_decision(tmp_path: Path) -> None:
    """The caller's `LocalWorkspace` on the launch directory is Pax's pick, so Pax asks, whatever the agent pins."""
    launch, pinned = tmp_path / 'launch', tmp_path / 'pinned'
    launch.mkdir()
    pinned.mkdir()
    agent = Agent(
        TestModel(call_tools=[]), deps_type=type(None), output_type=str, capabilities=[LocalWorkspace(pinned)]
    )
    shell = create_shell(
        agent,
        deps=None,
        plugins=(LocalWorkspace(launch),),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=launch,
    )
    try:
        assert shell.session.trust is not None
    finally:
        await shell.close('exit')


async def test_an_agent_without_a_workspace_is_asked_about(tmp_path: Path, terminal: Console) -> None:
    """Pax adds the launch directory's workspace to an agent that brings none, so it asks."""
    asked: list[str] = []

    async def answer(target: str, detail: str) -> bool:
        asked.append(target)
        return True

    shell, probe = agent_shell(tmp_path, SettingsStore(tmp_path / 'config.db'))
    try:
        assert shell.session.trust is not None
        await shell.session.prompt('go')
        assert probe.seen == ['none']
        await _decide_trust(shell, console=terminal, ask=answer)
        assert asked == [str(tmp_path.resolve())]
    finally:
        await shell.close('exit')


def test_a_deferred_local_workspace_is_not_the_agents_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pax ignores a `LocalWorkspace` that loads on demand when it decides whether the agent brings one.

    Not a VCR test: pure path and decision logic, with no model request.
    """
    launch, other = tmp_path / 'launch', tmp_path / 'other'
    launch.mkdir()
    other.mkdir()
    monkeypatch.chdir(launch)

    assert needs_folder_trust([LocalWorkspace(other, defer_loading=True, id='other')], launch)


def test_needs_folder_trust_decides_from_the_workspace_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: pure path and decision logic, with no model request."""
    launch, pinned = tmp_path / 'launch', tmp_path / 'pinned'
    launch.mkdir()
    pinned.mkdir()
    monkeypatch.chdir(launch)
    # Resolved paths: a symlink to the launch directory is still the launch directory.
    link = tmp_path / 'link'
    link.symlink_to(launch)

    assert needs_folder_trust([], launch), 'no workspace of its own: Pax adds one in the launch directory'
    assert not needs_folder_trust([], launch, workspaceless=True), '`--agent` gets no workspace from Pax'
    assert needs_folder_trust([LocalWorkspace('.')], launch)
    assert needs_folder_trust([LocalWorkspace(link)], launch)
    # Lowering only a path below the root leaves the root at 'operator': still Pax's pick, so it still asks.
    assert needs_folder_trust([LocalWorkspace('.', authority={'vendor': 'none'})], launch)
    assert not needs_folder_trust([LocalWorkspace('.', authority={'.': 'user', 'vendor': 'none'})], launch)
    # A link the checkout retargets into a folder in it still gets the question; a folder named directly doesn't.
    (launch / 'docs').mkdir()
    current = tmp_path / 'current'
    current.symlink_to(launch / 'docs')
    assert needs_folder_trust([LocalWorkspace(current)], launch)
    assert not needs_folder_trust([LocalWorkspace(launch / 'docs')], launch)
    # A link above the checkout leads elsewhere, so a folder named through it is still named directly.
    alias = tmp_path / 'alias'
    alias.symlink_to(tmp_path)
    assert not needs_folder_trust([LocalWorkspace(alias / 'launch' / 'docs')], launch)
    assert needs_folder_trust([LocalWorkspace(alias / 'launch')], launch)
    # A link in the checkout that leads out of it and back in still gets the question.
    (launch / 'up').symlink_to(tmp_path)
    assert needs_folder_trust([LocalWorkspace(launch / 'up' / 'launch' / 'docs')], launch)
    assert not needs_folder_trust([LocalWorkspace(pinned)], launch)
    # A plain wrapper stands in for the workspace it wraps, so it is read through.
    assert not needs_folder_trust([WrapperCapability(LocalWorkspace(pinned))], launch)
    assert needs_folder_trust([WrapperCapability(LocalWorkspace('.'))], launch)
    # An authority below `'operator'` on the launch directory is declared, so it applies without a question.
    assert not needs_folder_trust([LocalWorkspace('.', authority='none')], launch)
    assert not needs_folder_trust([LocalWorkspace('.', authority='user')], launch)
    # Several workspaces: asked if any of them is Pax's pick.
    assert needs_folder_trust([LocalWorkspace(pinned, id='a'), LocalWorkspace('.', id='b')], launch)
    # Sharing an `id`, the last replaces the others, as core runs only it.
    assert not needs_folder_trust([LocalWorkspace('.'), LocalWorkspace(pinned)], launch)
    # Without an `id`, each workspace stays apart, as in core.
    assert needs_folder_trust([LocalWorkspace(pinned, id=None), LocalWorkspace('.', id=None)], launch)
    assert not needs_folder_trust([LocalWorkspace(pinned, id=None), LocalWorkspace(pinned, id=None)], launch)
    # A wrapper's own `id` keeps its workspace apart from the others, as in core.
    assert needs_folder_trust([WrapperCapability(LocalWorkspace('.'), id='mine'), LocalWorkspace(pinned)], launch)
    assert not needs_folder_trust(
        [LocalWorkspace(pinned, id='a'), LocalWorkspace(launch, authority='none', id='b')], launch
    )
    # Not a capability, such as a capability function: nothing to read, so today's question stays.
    assert needs_folder_trust([lambda ctx: None], launch)


async def test_trust_shows_what_it_covers(repository: Path) -> None:
    (repository / 'AGENTS.md').write_text('Be careful.')
    (repository / '.claude' / 'skills').mkdir(parents=True)
    (repository / '.clai').mkdir()
    (repository / '.clai' / 'settings.json').write_text('{}')
    store = SettingsStore(repository.parent / 'config.db')
    shell = shell_in(repository / '.claude', store)
    try:
        assert await shell.commands.execute_async('/trust') == (
            f'This folder is untrusted, as every folder is until you decide.\n'
            f'{repository}: this repository and its worktrees.\n'
            'Found here: ../AGENTS.md, skills.\n'
            'Untrusted, the agent can still read, edit and run code here, '
            "and instruction files and skills reach the model as the repository's, not yours.\n"
            'Either way, these still wait for their own approval: ../.clai/settings.json (/project approve, /plugins enable).\n'
            '/trust yes trusts it; /trust no keeps it untrusted.'
        )
    finally:
        await shell.close('exit')


async def test_trust_prefers_pax_over_legacy_clai_files(repository: Path) -> None:
    """When both `.pax/` and `.clai/` files exist, `/trust` reports `.pax/`; otherwise it falls back to `.clai/`."""
    (repository / '.clai').mkdir()
    (repository / '.clai' / 'settings.json').write_text('{}')
    (repository / '.clai' / 'mcp_servers.json').write_text('{}')
    store = SettingsStore(repository.parent / 'config.db')
    shell = shell_in(repository, store)
    try:
        output = await shell.commands.execute_async('/trust')
        assert '.clai/settings.json (/project approve, /plugins enable)' in output
        assert '.clai/mcp_servers.json (/mcp trust)' in output

        (repository / '.pax').mkdir()
        (repository / '.pax' / 'settings.json').write_text('{}')
        (repository / '.pax' / 'mcp_servers.json').write_text('{}')
        output = await shell.commands.execute_async('/trust')
        assert '.pax/settings.json (/project approve, /plugins enable)' in output
        assert '.pax/mcp_servers.json (/mcp trust)' in output
        assert '.clai/' not in output
    finally:
        await shell.close('exit')


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> Console:
    """A terminal console with a terminal to answer in, as the interactive shell has."""
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)
    return Console(file=io.StringIO(), force_terminal=True, width=300, height=30)


async def test_first_run_question_is_asked_once_and_remembered(tmp_path: Path, terminal: Console) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    folder = tmp_path / 'project'
    folder.mkdir()
    asked: list[tuple[str, str]] = []

    async def answer(target: str, detail: str) -> bool:
        asked.append((target, detail))
        return True

    console = terminal
    shell = shell_in(folder, store)
    try:
        await _decide_trust(shell, console=console, ask=answer)
        assert shell.session.trust is not None and shell.session.trust.trusted
    finally:
        await shell.close('exit')
    assert asked == [(str(folder.resolve()), 'No keeps this folder untrusted; /trust changes it.')]
    assert console.file.getvalue() == '', 'answering Yes leaves no follow-up banner'  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType]
    assert store.workspace_trust(folder.resolve()) is True

    again = shell_in(folder, store)
    try:
        await _decide_trust(again, console=console, ask=answer)
        assert again.session.trust is not None and again.session.trust.trusted
    finally:
        await again.close('exit')
    assert len(asked) == 1, 'a decided folder is not asked about again'
    assert console.file.getvalue() == '', 'an already decided folder prints no banner'  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType]


async def test_no_keeps_the_folder_untrusted_and_is_remembered(tmp_path: Path, terminal: Console) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    console = terminal

    async def decline(target: str, detail: str) -> bool:
        return False

    shell = shell_in(tmp_path, store)
    try:
        await _decide_trust(shell, console=console, ask=decline)
        assert shell.session.trust is not None and shell.session.trust.authority == 'none'
    finally:
        await shell.close('exit')
    assert store.workspace_trust(tmp_path.resolve()) is False
    assert Text.from_ansi(console.file.getvalue()).plain.strip() == 'Untrusted. /trust changes it.'  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownArgumentType]
    assert WorkspaceTrust.saved(store, tmp_path).decided

    # A second launch in a previously declined folder prints no trust banner either.
    again_console = Console(file=io.StringIO(), force_terminal=True, width=300, height=30)
    again = shell_in(tmp_path, store)
    try:
        await _decide_trust(again, console=again_console, ask=decline)
    finally:
        await again.close('exit')
    assert again_console.file.getvalue() == ''  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType]


async def test_nobody_is_asked_without_a_terminal(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')

    async def never(target: str, detail: str) -> bool:  # pragma: no cover
        raise AssertionError('asked without a terminal')

    shell = shell_in(tmp_path, store)
    try:
        await _decide_trust(shell, console=Console(file=io.StringIO()), ask=never)
        assert shell.session.trust is not None and not shell.session.trust.decided
    finally:
        await shell.close('exit')


@pytest.mark.parametrize(
    ('keys', 'trusted', 'saved', 'confirmation'),
    [
        ('1', True, True, None),
        ('y', True, True, None),
        ('\x1b[D\r', True, True, None),
        ('\r', False, False, 'Untrusted. /trust changes it.'),
        ('2', False, False, 'Untrusted. /trust changes it.'),
        ('n', False, False, 'Untrusted. /trust changes it.'),
        ('\x1b', False, None, 'Untrusted for this session. /trust changes it.'),
        ('\x03', False, None, 'Untrusted for this session. /trust changes it.'),
    ],
)
async def test_the_question_defaults_to_untrusted(
    tmp_path: Path,
    terminal: Console,
    monkeypatch: pytest.MonkeyPatch,
    keys: str,
    trusted: bool,
    saved: bool | None,
    confirmation: str | None,
) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    transcript = TranscriptBuffer()
    shell = shell_in(tmp_path, store)
    try:
        with create_pipe_input() as pipe, transcript.capture(terminal):
            monkeypatch.setattr('pydantic_ai_pax.ui.prompt.question_input.create_input', lambda: pipe)
            pipe.send_text(keys)
            await _decide_trust(shell, console=terminal)
        assert shell.session.trust is not None
        assert shell.session.trust.trusted is trusted
        assert shell.session.trust.decided is (saved is not None)
    finally:
        await shell.close('exit')
    # Rich 15.0.0's `from_ansi` drops a row's text before a `\r`, which the prompt writes after each row:
    # https://github.com/Textualize/rich/issues/4090
    shown = Text.from_ansi(terminal.file.getvalue().replace('\r', '')).plain  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownArgumentType]
    assert f'Trust {tmp_path.resolve()}? Yes / No' in shown
    assert 'No keeps this folder untrusted; /trust changes it.' in shown
    recorded = [
        Text.from_ansi(row).plain for item in transcript.ids() for row in transcript.rows(item, width=300) if row
    ]
    assert recorded == ([] if confirmation is None else [confirmation])
    assert store.workspace_trust(tmp_path.resolve()) is saved


def test_a_repository_is_trusted_as_a_whole(repository: Path, tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    (repository / 'src').mkdir()
    assert trust_scope(repository / 'src') == trust_scope(repository)
    assert trust_scope(repository).key == repository and trust_scope(repository).repository
    WorkspaceTrust.saved(store, repository / 'src').decide(store, trusted=True)
    assert store.workspace_trust(repository) is True
    assert WorkspaceTrust.saved(store, repository).trusted


def test_a_worktree_shares_its_repository_decision(repository: Path, tmp_path: Path) -> None:
    worktree = tmp_path / 'linked'
    git(repository, 'worktree', 'add', '--quiet', '-b', 'side', str(worktree))
    assert trust_scope(worktree).key == repository


def test_a_nested_repository_is_asked_about_on_its_own(repository: Path, tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    nested = repository / 'vendor' / 'clone'
    nested.mkdir(parents=True)
    git(nested, 'init', '--quiet')
    WorkspaceTrust.saved(store, repository).decide(store, trusted=True)
    assert trust_scope(nested).key == nested.resolve()
    assert not WorkspaceTrust.saved(store, nested).decided


def test_a_git_file_cannot_borrow_a_trusted_repository(repository: Path, tmp_path: Path) -> None:
    """A downloaded folder cannot inherit a trusted repository's decision via a forged `.git` file or symlink."""
    store = SettingsStore(tmp_path / 'config.db')
    WorkspaceTrust.saved(store, repository).decide(store, trusted=True)

    # 1. `.git` file pointing directly at a trusted repository's `.git` directory.
    spoof = tmp_path / 'download'
    spoof.mkdir()
    (spoof / '.git').write_text(f'gitdir: {repository / ".git"}\n')
    assert trust_scope(spoof).key == spoof.resolve()
    assert not WorkspaceTrust.saved(store, spoof).trusted

    # 2. `.git` file pointing at a real linked worktree's gitdir belonging to another path.
    real_wt = tmp_path / 'real-wt'
    git(repository, 'worktree', 'add', '--quiet', '-b', 'real', str(real_wt))
    wt_gitdir = (real_wt / '.git').read_text().strip()
    other_wt = tmp_path / 'other-wt'
    other_wt.mkdir()
    (other_wt / '.git').write_text(f'{wt_gitdir}\n')
    assert trust_scope(other_wt).key == other_wt.resolve()

    # 3. Symlink `.git` pointing at a real linked worktree's `.git` file.
    symlinked = tmp_path / 'symlinked'
    symlinked.mkdir()
    (symlinked / '.git').symlink_to(real_wt / '.git')
    assert trust_scope(symlinked).key == symlinked.resolve()

    # 4. Forged local worktree gitdir whose `commondir` points at the trusted repo's `.git`.
    forged = tmp_path / 'forged'
    fake_gitdir = forged / 'fake_wt'
    fake_gitdir.mkdir(parents=True)
    (forged / '.git').write_text('gitdir: ./fake_wt\n')
    (fake_gitdir / 'gitdir').write_text('../.git\n')
    (fake_gitdir / 'commondir').write_text(f'{repository / ".git"}\n')
    assert trust_scope(forged).key == forged.resolve()

    # 5. Corrupt or unreadable `.git` file.
    corrupt = tmp_path / 'corrupt'
    corrupt.mkdir()
    (corrupt / '.git').write_text('not a gitdir pointer\n')
    assert trust_scope(corrupt).key == corrupt.resolve()
    empty = tmp_path / 'empty'
    empty.mkdir()
    (empty / '.git').write_bytes(b'\xff\xfe')
    assert trust_scope(empty).key == empty.resolve()

    # 6. Non-regular metadata file (directory or FIFO) is rejected without blocking.
    non_regular = tmp_path / 'non-regular'
    non_regular_gitdir = non_regular / 'wt'
    non_regular_gitdir.mkdir(parents=True)
    (non_regular / '.git').write_text('gitdir: ./wt\n')
    if hasattr(os, 'mkfifo'):
        os.mkfifo(non_regular_gitdir / 'gitdir')
    else:  # pragma: no cover -- Windows has no mkfifo; a directory exercises the same `not is_file()` guard.
        (non_regular_gitdir / 'gitdir').mkdir()
    (non_regular_gitdir / 'commondir').write_text(f'{repository / ".git"}\n')
    assert trust_scope(non_regular).key == non_regular.resolve()


def test_bare_repository_worktree_gets_its_own_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', os.devnull)
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    bare = tmp_path / 'bare.git'
    git(tmp_path, 'init', '--quiet', '--bare', str(bare))
    wt = tmp_path / 'bare-wt'
    git(bare, 'worktree', 'add', '--quiet', '--orphan', '-b', 'main', str(wt))
    assert trust_scope(wt).key == wt.resolve()


def test_home_inside_a_repository_or_worktree_stays_session_only(
    repository: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    WorkspaceTrust.saved(store, repository).decide(store, trusted=True)

    # Home as a linked worktree of a trusted repository stays session-only.
    home_wt = tmp_path / 'home-wt'
    git(repository, 'worktree', 'add', '--quiet', '-b', 'home-wt', str(home_wt))
    monkeypatch.setattr(Path, 'home', staticmethod(lambda: home_wt))
    scope = trust_scope(home_wt)
    assert scope.key == home_wt.resolve() and not scope.remembered and not scope.repository
    assert not WorkspaceTrust.saved(store, home_wt).decided

    # A dotfiles `.git` in `$HOME` does not capture subfolders of `$HOME`.
    sub = home_wt / 'notes'
    sub.mkdir()
    sub_scope = trust_scope(sub)
    assert sub_scope.key == sub.resolve() and sub_scope.remembered and not sub_scope.repository


def test_outside_a_repository_a_decision_covers_subfolders(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    parent = tmp_path / 'notes'
    child = parent / 'drafts' / 'old'
    child.mkdir(parents=True)
    WorkspaceTrust.saved(store, parent).decide(store, trusted=True)
    inherited = WorkspaceTrust.saved(store, child)
    assert trust_command(inherited, store, child, []).startswith(
        f'This folder is trusted, as you decided for {parent.resolve()}.\n'
    )
    assert (inherited.trusted, inherited.decided_for, inherited.scope.key) == (True, parent.resolve(), child.resolve())
    inherited.decide(store, trusted=False)
    assert not WorkspaceTrust.saved(store, child).trusted, 'the nearest decision wins'
    assert WorkspaceTrust.saved(store, parent / 'drafts').trusted


async def test_trust_in_the_home_folder_holds_for_the_session_only(tmp_path: Path) -> None:
    home = fake_home().resolve()
    home.mkdir(parents=True, exist_ok=True)
    store = SettingsStore(tmp_path / 'config.db')
    shell = shell_in(home, store)
    try:
        assert shell.session.trust is not None and not shell.session.trust.scope.remembered
        assert await shell.commands.execute_async('/trust yes') == (
            f'Trusted {home} for this session. Applies from the next prompt.'
        )
        assert shell.session.trust.trusted
        assert 'holds for this session only' in await shell.commands.execute_async('/trust')
    finally:
        await shell.close('exit')
    assert store.workspace_trust(home) is None
    assert not WorkspaceTrust.saved(store, home).decided, 'asked again next launch'
    (home / 'scratch').mkdir()
    store.set_workspace_trust(home, trusted=True)  # As an older build or a hand edit could have left it.
    assert not WorkspaceTrust.saved(store, home / 'scratch').decided, 'a decision above is never read for home'


async def test_a_project_file_cannot_trust_its_repository(repository: Path, tmp_path: Path) -> None:
    (repository / '.clai').mkdir()
    (repository / '.clai' / 'settings.json').write_text(
        json.dumps({'trust': True, 'trusted': True, 'workspace_trust': 'trusted', 'hasTrustDialogAccepted': True})
    )
    store = SettingsStore(tmp_path / 'config.db')
    project = load_project_settings(repository, store=store)
    assert project.unknown == ('hasTrustDialogAccepted', 'trust', 'trusted', 'workspace_trust')
    assert not WorkspaceTrust.saved(store, repository).decided
    with pytest.raises(ValueError, match='Unknown settings'):
        config_command(store, ['set', 'workspace_trust', 'true'])


def test_footer_shows_the_trust_level() -> None:
    level: list[str] = ['untrusted']
    status = Status(
        workspace='/a/very/long/project/folder', trust=lambda: 'untrusted' if level[0] == 'untrusted' else 'trusted'
    )
    assert (theme.WARNING, 'untrusted') in status.toolbar()
    assert '/a/very/long/project/folder | untrusted' in status.text()
    short = status.toolbar(width=72)
    assert (theme.MUTED, '…/folder') in short and (theme.WARNING, 'untrusted') in short
    level[0] = 'trusted'
    assert (theme.MUTED, 'trusted') in status.toolbar()
    assert (theme.WARNING, 'untrusted') in Status(trust=lambda: 'untrusted').toolbar()
    assert 'trusted' not in Status().text(), "a host's own session shows no trust level"
    assert Status(trust=lambda: 'trusted', fields=lambda: ['model']).text() == 'agent default'


async def test_headless_run_uses_the_saved_decision_without_asking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    probe = AuthorityProbe()
    store = SettingsStore(tmp_path / 'config.db')

    async def run() -> int:
        agent = Agent(TestModel(call_tools=[], custom_output_text='done'), deps_type=type(None), capabilities=[probe])
        return await headless.run_headless(
            text='go', settings=Settings(model=None), store=store, project=ProjectSettings(), agent=agent
        )

    assert await run() == 0
    assert capsys.readouterr().err == (
        f'{tmp_path.resolve()} is untrusted. Start Pax there and answer Yes, or enter /trust yes, to trust it.\n'
    )
    await anyio.to_thread.run_sync(lambda: store.set_workspace_trust(tmp_path.resolve(), trusted=True))
    assert await run() == 0
    assert capsys.readouterr().err == ''
    assert probe.seen == ['none', 'operator']


def test_repository_files_lists_names_only(repository: Path) -> None:
    (repository / 'CLAUDE.md').write_text('x')
    (repository / '.agents' / 'agents').mkdir(parents=True)
    (repository / '.mcp.json').write_text('{}')
    files = repository_files(repository)
    assert (files.trusted, files.approved_separately, files.agent_folders) == (
        ('CLAUDE.md', '.agents/agents'),
        (('.mcp.json', '/mcp trust'),),
        True,
    )
    store = SettingsStore(repository.parent / 'config.db')
    assert (
        'Found here: CLAUDE.md, .agents/agents (agent folders are listed to the model, and running one asks you first; '
        'trusting the folder gives them full authority).'
        in describe(WorkspaceTrust.saved(store, repository), repository)
    )


def test_repository_files_lists_the_instruction_file_that_loads(repository: Path) -> None:
    """The trust question names the file `repo_context` loads from a folder, not another one beside it."""
    (repository / 'AGENTS.md').write_text('x')
    (repository / 'AGENTS.override.md').write_text('x')
    assert repository_files(repository).trusted == ('AGENTS.override.md',)


def test_without_a_home_folder_every_folder_is_remembered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_home() -> Path:
        raise RuntimeError('Could not determine home directory.')

    monkeypatch.setattr(Path, 'home', staticmethod(no_home))
    assert trust_scope(tmp_path).remembered


async def test_web_launch_names_an_undecided_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    store = SettingsStore(tmp_path / 'config.db')
    levels: list[bool] = []

    async def serve(shell: SessionRuntime[None, str], **_: object) -> None:
        assert shell.session.trust is not None
        levels.append(shell.session.trust.trusted)

    monkeypatch.setattr(web, '_serve_web', serve)
    settings_for = cli._settings_for(store, model=None, request_limit=None)  # pyright: ignore[reportPrivateUsage]

    async def launch() -> str:
        console = Console(file=io.StringIO(), width=1000)
        await web.run_web(settings_for=settings_for, store=store, project=ProjectSettings(), console=console)
        return console.file.getvalue()  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType]

    assert 'is untrusted.' in await launch()
    await anyio.to_thread.run_sync(lambda: store.set_workspace_trust(tmp_path.resolve(), trusted=True))
    assert 'untrusted' not in await launch()
    assert levels == [False, True]
    assert undecided_notice(None) is None


async def test_trust_changes_reach_other_live_sessions_in_the_same_process(repository: Path, tmp_path: Path) -> None:
    """`/trust` in one session updates every other live session sharing its scope, including repo subfolders and `$HOME`."""
    store = SettingsStore(tmp_path / 'config.db')
    process: PaxProcess[None] = PaxProcess.open(store)
    sub = repository / 'sub'
    sub.mkdir()
    probe_root, probe_sub = AuthorityProbe(), AuthorityProbe()

    def open_in(directory: Path, probe: AuthorityProbe) -> SessionRuntime[None, str]:
        return create_shell(
            Agent(TestModel(call_tools=[]), deps_type=type(None), output_type=str),
            deps=None,
            plugins=(probe,),
            usage_limits=None,
            console=Console(file=io.StringIO()),
            settings=Settings(model=None),
            store=None,
            process=process,
            builtin_plugins=(),
            project=ProjectSettings(),
            headless=True,
            workspace=directory,
        )

    first = open_in(repository, probe_root)
    second = open_in(sub, probe_sub)
    try:
        assert first.session.trust is second.session.trust
        await first.commands.execute_async('/trust yes')
        await second.session.prompt('trusted-run')
        assert 'untrusted' not in second.status.text() and 'trusted' in second.status.text()

        await first.commands.execute_async('/trust no')
        await second.session.prompt('revoked-run')
        assert 'untrusted' in second.status.text()
        assert (await second.commands.execute_async('/trust')).startswith('This folder is untrusted.\n')
        assert probe_sub.seen == ['operator', 'none']
    finally:
        await second.close('exit')
        await first.close('exit')

    # Moving a session into the repository through `SessionWorkspace` joins the same shared trust.
    other = tmp_path / 'other'
    other.mkdir()
    mover = open_in(other, probe_root)
    try:
        workspace = SessionWorkspace(
            session=mover.session,
            context=mover.context,
            loader=mover.loader,
            status=mover.status,
            settings=lambda _: Settings(model=None),
        )
        await workspace.move(str(sub))
        assert mover.session.trust is process.trusts[repository]
    finally:
        await mover.close('exit')

    # Non-repo parent changes refresh live descendant scopes unless a child has its own decision.
    parent = tmp_path / 'notes'
    child = parent / 'drafts'
    child.mkdir(parents=True)
    probe_child = AuthorityProbe()
    parent_shell = open_in(parent, AuthorityProbe())
    child_shell = open_in(child, probe_child)
    try:
        await parent_shell.commands.execute_async('/trust yes')
        await child_shell.session.prompt('inherited-yes')
        await parent_shell.commands.execute_async('/trust no')
        await child_shell.session.prompt('inherited-no')
        await child_shell.commands.execute_async('/trust yes')
        await parent_shell.commands.execute_async('/trust no')
        await child_shell.session.prompt('own-yes-wins')
        assert probe_child.seen == ['operator', 'none', 'operator']
    finally:
        await child_shell.close('exit')
        await parent_shell.close('exit')

    # Session-only `$HOME` trust is shared across live sessions in the same process and seeded on reload.
    home = fake_home().resolve()
    home.mkdir(parents=True, exist_ok=True)
    home_a = open_in(home, AuthorityProbe())
    home_b = open_in(home, AuthorityProbe())
    try:
        await home_a.commands.execute_async('/trust yes')
        assert home_b.session.trust is not None and home_b.session.trust.trusted
        reloaded: PaxProcess[None] = PaxProcess.open(store)
        assert reloaded.trust_for(home, initial=home_a.session.trust) is home_a.session.trust
        assert reloaded.trust_for(home) is home_a.session.trust
    finally:
        await home_b.close('exit')
        await home_a.close('exit')


async def test_concurrent_trust_lookups_and_updates_share_one_instance(tmp_path: Path) -> None:
    """Concurrent `resolve_trust` misses return the same `WorkspaceTrust`, and concurrent updates stay consistent."""
    store = SettingsStore(tmp_path / 'config.db')
    process: PaxProcess[None] = PaxProcess.open(store)
    parent = tmp_path / 'shared'
    child = parent / 'nested'
    child.mkdir(parents=True)
    found: list[WorkspaceTrust] = []

    async def lookup(directory: Path) -> None:
        found.append(await process.resolve_trust(directory))

    async with anyio.create_task_group() as group:
        for _ in range(4):
            group.start_soon(lookup, parent)

    assert len(found) == 4 and all(item is found[0] for item in found)
    # A subsequent fast-path lookup returns the cached instance.
    assert await process.resolve_trust(parent) is found[0]

    # Updating `parent` while another coroutine looks up `child` and inserts new scopes never raises or loses updates.
    child_resolved: list[WorkspaceTrust] = []

    async def lookup_child() -> None:
        child_resolved.append(await process.resolve_trust(child))

    async def trust_parent() -> None:
        await process.decide_trust(found[0], trusted=True)

    async with anyio.create_task_group() as group:
        group.start_soon(trust_parent)
        group.start_soon(lookup_child)
        for i in range(4):
            sibling = tmp_path / f'sibling-{i}'
            sibling.mkdir()
            group.start_soon(lookup, sibling)

    assert child_resolved[0].trusted is True
    await process.decide_trust(found[0], trusted=False)
    assert child_resolved[0].trusted is False


async def test_workspace_authority_is_the_session_folder_s_trust_during_a_run(tmp_path: Path) -> None:
    """`workspace_authority` is the session folder's trust in a run, `'none'` for another folder, `'operator'` outside."""
    (tmp_path / 'sub').mkdir()
    seen: list[Authority] = []

    class FolderProbe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            seen.extend([await workspace_authority(tmp_path), await workspace_authority(tmp_path / 'sub')])

    agent = Agent(TestModel(call_tools=[]), deps_type=type(None), output_type=str)
    session = Session(agent, deps=None, plugins=[FolderProbe()], workspace=tmp_path)
    session.trust = WorkspaceTrust(scope=trust_scope(tmp_path), trusted=True)
    await session.prompt('go')

    assert seen == ['operator', 'none']
    assert await workspace_authority(tmp_path) == 'operator'


def test_repository_git_dirs_verifies_layouts_and_fails_closed(tmp_path: Path) -> None:
    """`repository_git_dirs` verifies standard repos, bare-repo worktrees, and submodules, and fails closed on forged/invalid `.git`."""
    repo = (tmp_path / 'repo').resolve()
    (repo / '.git').mkdir(parents=True)
    main_dirs = repository_git_dirs(trust_scope(repo))
    assert main_dirs.repository == repo / '.git'
    assert main_dirs.common_git == repo / '.git'
    assert main_dirs.worktree_roots == frozenset()

    # Bare repository with a verified linked worktree and a forged folder pointing at that worktree.
    bare_git = (tmp_path / 'bare.git').resolve()
    wt_gitdir = bare_git / 'worktrees' / 'wt'
    wt_gitdir.mkdir(parents=True)
    wt = (tmp_path / 'bare-wt').resolve()
    wt.mkdir()
    (wt / '.git').write_text(f'gitdir: {wt_gitdir}\n', encoding='utf-8')
    (wt_gitdir / 'gitdir').write_text(f'{wt / ".git"}\n', encoding='utf-8')
    (wt_gitdir / 'commondir').write_text('../..\n', encoding='utf-8')
    bare_dirs = repository_git_dirs(trust_scope(wt))
    assert bare_dirs.repository == bare_git
    assert bare_dirs.common_git == bare_git
    assert bare_dirs.worktree_roots == frozenset({wt})

    forged = (tmp_path / 'forged').resolve()
    forged.mkdir()
    (forged / '.git').write_text(f'gitdir: {wt_gitdir}\n', encoding='utf-8')
    forged_dirs = repository_git_dirs(trust_scope(forged))
    assert forged_dirs.repository is None and forged_dirs.common_git is None

    # Submodule resolves `repository` but keeps `common_git=None`.
    sub_gitdir = repo / '.git' / 'modules' / 'sub'
    sub_gitdir.mkdir(parents=True)
    sub = (repo / 'sub').resolve()
    sub.mkdir()
    (sub / '.git').write_text(f'gitdir: {sub_gitdir}\n', encoding='utf-8')
    sub_dirs = repository_git_dirs(trust_scope(sub))
    assert sub_dirs.repository == sub_gitdir and sub_dirs.common_git is None

    # Symlink `.git`, invalid `.git` file, and a stale TrustScope whose `.git` vanished fail closed.
    sym_repo = tmp_path / 'sym-repo'
    sym_repo.mkdir()
    (sym_repo / '.git').symlink_to(repo / '.git')
    assert repository_git_dirs(trust_scope(sym_repo)).repository is None

    bad_git_repo = tmp_path / 'bad-git-repo'
    bad_git_repo.mkdir()
    (bad_git_repo / '.git').write_text('not a gitdir line\n', encoding='utf-8')
    assert repository_git_dirs(trust_scope(bad_git_repo)).repository is None

    vanished = (tmp_path / 'vanished').resolve()
    (vanished / '.git').mkdir(parents=True)
    stale_scope = trust_scope(vanished)
    (vanished / '.git').rmdir()
    assert repository_git_dirs(stale_scope).repository is None


def test_display_path_abbreviates_home_and_sanitizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = fake_home().resolve()
    home.mkdir(parents=True, exist_ok=True)
    assert display_path(home) == '~'
    assert display_path(home / 'src' / 'foo') == str(Path('~', 'src', 'foo'))
    assert display_path(tmp_path / 'plain') == str(tmp_path / 'plain')
    assert '\x1b' not in display_path(tmp_path / 'bad\x1b[31mname')

    def no_home() -> Path:
        raise RuntimeError('no home')

    monkeypatch.setattr(Path, 'home', staticmethod(no_home))
    assert display_path(home / 'src' / 'foo') == str(home / 'src' / 'foo')


def test_prompt_detail_is_one_concise_line(repository: Path, tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    trust = WorkspaceTrust.saved(store, repository)
    assert prompt_detail(trust, repository) == 'No keeps this folder untrusted; /trust changes it.'

    # Declining keeps the folder's agent folders untrusted: their sub-agents are still offered, but each run asks first.
    (repository / '.agents' / 'agents').mkdir(parents=True)
    assert prompt_detail(trust, repository) == (
        'No keeps its agent folders untrusted; each run of their sub-agents asks you first; /trust changes it.'
    )

    (repository / 'AGENTS.md').write_text('Rules')
    assert prompt_detail(trust, repository) == (
        'No keeps its AGENTS.md and agent folders untrusted; each run of their sub-agents asks you first; '
        '/trust changes it.'
    )

    (repository / '.agents' / 'agents').rmdir()
    assert prompt_detail(trust, repository) == 'No keeps its AGENTS.md untrusted; /trust changes it.'

    (repository / '.claude' / 'skills').mkdir(parents=True)
    assert prompt_detail(trust, repository) == 'No keeps its AGENTS.md and skills untrusted; /trust changes it.'

    (repository / '.clai').mkdir()
    (repository / '.clai' / 'settings.json').write_text('{}')
    assert (
        prompt_detail(trust, repository)
        == 'No keeps its AGENTS.md and skills untrusted; .clai/settings.json still needs approval.'
    )

    (repository / '.pax').mkdir()
    (repository / '.pax' / 'settings.json').write_text('{}')
    assert (
        prompt_detail(trust, repository)
        == 'No keeps its AGENTS.md and skills untrusted; .pax/settings.json still needs approval.'
    )

    (repository / '.mcp.json').write_text('{}')
    assert (
        prompt_detail(trust, repository)
        == 'No keeps its AGENTS.md and skills untrusted; .pax/settings.json and MCP servers still need approval.'
    )

    (repository / '.pax' / 'settings.json').unlink()
    (repository / '.clai' / 'settings.json').unlink()
    assert (
        prompt_detail(trust, repository)
        == 'No keeps its AGENTS.md and skills untrusted; MCP servers still need approval.'
    )

    home = fake_home().resolve()
    home.mkdir(parents=True, exist_ok=True)
    home_trust = WorkspaceTrust.saved(store, home)
    assert prompt_detail(home_trust, home) == 'No keeps this folder untrusted; asked again next session.'

    (home / 'AGENTS.md').write_text('Rules')
    (home / '.mcp.json').write_text('{}')
    assert (
        prompt_detail(home_trust, home)
        == 'No keeps its AGENTS.md untrusted; MCP servers still need approval; asked again next session.'
    )


async def test_no_in_home_folder_says_session_only(tmp_path: Path, terminal: Console) -> None:
    home = fake_home().resolve()
    home.mkdir(parents=True, exist_ok=True)
    store = SettingsStore(tmp_path / 'config.db')

    async def decline(target: str, detail: str) -> bool:
        assert target == '~'
        assert 'asked again next session' in detail
        return False

    shell = shell_in(home, store)
    try:
        await _decide_trust(shell, console=terminal, ask=decline)
    finally:
        await shell.close('exit')
    assert Text.from_ansi(terminal.file.getvalue()).plain.strip() == 'Untrusted for this session. /trust changes it.'  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownArgumentType]


def test_trust_prompt_frame_and_keys() -> None:
    prompt = TrustPrompt(
        target='~/src/foo', detail='No keeps its AGENTS.md untrusted; MCP servers still need approval.'
    )
    rows = prompt.frame(width=80)
    assert len(rows) == 2
    assert [Text.from_ansi(row).plain for row in rows] == [
        'Trust ~/src/foo? Yes / No',
        'No keeps its AGENTS.md untrusted; MCP servers still need approval.',
    ]
    assert '\x1b[4mNo\x1b[0m' in rows[0] and '\x1b[4mYes\x1b[0m' not in rows[0]
    assert rows[1].startswith(theme.sgr(theme.MUTED))

    # Navigation toggles between No and Yes; pastes and unknown keys do nothing.
    assert prompt.choose(Paste(text='y')) is None
    assert prompt.choose('x') is None
    assert prompt.choose('left') is None
    assert prompt.trusted is True
    toggled = prompt.frame(width=80)
    assert '\x1b[4mYes\x1b[0m' in toggled[0] and '\x1b[4mNo\x1b[0m' not in toggled[0]
    assert prompt.choose('right') is None
    assert prompt.trusted is False
    assert prompt.choose('enter') is False
    assert prompt.choose('Y') is True
    assert prompt.choose('N') is False

    # Long paths tail-truncate so `Yes / No` stays visible; narrow widths still stay within `width`.
    long_prompt = TrustPrompt(target='~/a/very/long/project/path/foo', detail='No keeps its AGENTS.md untrusted.')
    narrow = long_prompt.frame(width=30)
    plain_q, plain_d = (Text.from_ansi(row).plain for row in narrow)
    assert plain_q.startswith('Trust …') and plain_q.endswith('foo? Yes / No')
    assert cell_len(plain_q) <= 30
    assert plain_d.endswith('…') and cell_len(plain_d) <= 30

    tiny = long_prompt.frame(width=16)
    assert all(cell_len(Text.from_ansi(row).plain) <= 16 for row in tiny)


def test_trust_prompt_gives_each_line_of_the_detail_its_own_row() -> None:
    """A long first notice can't clip the `.env` warning, which is a line of its own.

    Not a VCR test: it is pure prompt rendering and makes no provider request.
    """
    prompt = TrustPrompt(
        target='~/src/foo',
        detail="A very long notice about instruction files that fills the whole row.\nAnswering Yes loads the folder's `.env`.",
    )

    question, notice, warning = (Text.from_ansi(row).plain for row in prompt.frame(width=40))

    assert question.startswith('Trust ~/src/foo?')
    assert notice.endswith('…') and warning.startswith('Answering Yes loads')


async def test_trust_prompt_run_handles_transcript_keys_and_default_target(monkeypatch: pytest.MonkeyPatch) -> None:
    output = io.StringIO()
    console = Console(file=output, force_terminal=True, width=80, height=24)
    keys: list[QuestionKey] = [TranscriptKey(key='pageup'), 'left', 'enter']
    it = iter(keys)
    prompt = TrustPrompt(target='~/src/foo', detail='No keeps this folder untrusted; /trust changes it.')
    assert prompt.run(console=console, key_source=lambda: next(it)) is True

    # Default `target` preserves backward-compatible `ask_trust(details, console=console)` calls.
    compat_output = io.StringIO()
    compat_console = Console(file=compat_output, force_terminal=True, width=80, height=24)
    with create_pipe_input() as pipe:
        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.question_input.create_input', lambda: pipe)
        pipe.send_text('n')
        assert await ask_trust('No keeps this folder untrusted.', console=compat_console) is False
    # Rich 15.0.0's `from_ansi` drops a row's text before a `\r`, which the prompt writes after each row:
    # https://github.com/Textualize/rich/issues/4090
    assert 'Trust this folder? Yes / No' in Text.from_ansi(compat_output.getvalue().replace('\r', '')).plain


def test_trust_prompt_idle_polls_do_not_repaint(monkeypatch: pytest.MonkeyPatch) -> None:
    console = Console(file=io.StringIO(), force_terminal=True, width=80, height=24)
    prompt = TrustPrompt(target='~/src/foo', detail='No keeps this folder untrusted.')
    frames: list[int] = []
    frame = prompt.frame

    def counted(*, width: int) -> tuple[str, ...]:
        frames.append(1)
        return frame(width=width)

    monkeypatch.setattr(prompt, 'frame', counted)
    assert prompt.run(console=console, key_source=iter(['', '', '', 'y']).__next__) is True
    assert len(frames) == 1


def test_repository_files_lists_a_claude_folders_instruction_file(repository: Path) -> None:
    (repository / '.claude').mkdir()
    (repository / '.claude' / 'CLAUDE.md').write_text('x')
    assert repository_files(repository).trusted == ('.claude/CLAUDE.md',)


def test_repository_files_leaves_out_the_global_claude_file() -> None:
    """In `~`, `.claude/CLAUDE.md` is Claude Code's user-global file, which the walk-up doesn't load."""
    home = fake_home()
    (home / '.claude').mkdir(parents=True)
    (home / '.claude' / 'CLAUDE.md').write_text('x')
    assert repository_files(home).trusted == ()
