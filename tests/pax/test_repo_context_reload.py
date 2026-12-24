"""The built-in `repo_context` plugin shows when a turn reloaded an instruction file, and `/system-prompt` shows the new instructions."""

import sys
from collections.abc import AsyncIterator
from io import StringIO
from pathlib import Path

import pytest
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent, AgentRunResult
from pydantic_ai.messages import Authority, ModelMessage, ModelRequest, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.workspaces import AuthorityWorkspace, LocalWorkspaceBackend, Workspace
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.repo_context import ContextFileState, RepoContext
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import TurnEnd, TurnStart
from pydantic_ai_pax.runtime.session import global_files_authority
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.workspace_trust import trust_scope
from pydantic_ai_pax.ui.menus.system_prompt_menu import sent_instructions
from tests.pax.home import fake_home

pytestmark = pytest.mark.skipif(
    sys.platform == 'win32', reason='`repo_context` binds a `LocalWorkspace`, not on Windows'
)

NOTICE = 'AGENTS.md updated'


async def _reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    last = messages[-1]
    if isinstance(last, ModelRequest) and any(
        isinstance(part, UserPromptPart) and part.content == 'fail' for part in last.parts
    ):
        raise RuntimeError('The model failed.')
    yield 'done'


async def _shell(
    tmp_path: Path, *, trusted: bool = True, global_file_paths: list[JsonValue] | None = None
) -> tuple[SessionRuntime[None, str], Path]:
    """A shell on `repo/pkg`, a folder of the repository `repo`; each has its own AGENTS.md."""
    repo = tmp_path / 'repo'
    workspace = repo / 'pkg'
    workspace.mkdir(parents=True)
    (repo / '.git').mkdir()
    (repo / 'AGENTS.md').write_text('Repository rule one.\n')
    (workspace / 'AGENTS.md').write_text('Rule one.\n')
    store = SettingsStore(tmp_path / 'config.db')
    store.set('model', None)
    if global_file_paths is not None:
        store.set('repo_context.global_file_paths', global_file_paths)
    # A trusted folder's instruction files go in the instructions; an untrusted one's own is only named, and an
    # ancestor's is sent as the repository's data.
    store.set_workspace_trust(trust_scope(workspace).key, trusted=trusted)
    repo_context = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'repo_context')
    shell = create_shell(
        Agent(FunctionModel(stream_function=_reply)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=store.load(),
        store=store,
        builtin_plugins=(repo_context,),
        project=ProjectSettings(),
        headless=True,
        workspace=workspace,
    )
    await shell.loader.load_all()
    return shell, workspace


def _fragments(shell: SessionRuntime[None, str]) -> list[str]:
    """The plugin fragments the status row shows, as the prompt loop reads them before each prompt."""
    return [text for segment in shell.loader.status_segments() if isinstance(text := segment(), str) and text]


async def _turn(shell: SessionRuntime[None, str], text: str) -> list[str]:
    """Run a turn as the prompt loop does, firing its end, and return the plugin fragments shown after it."""
    ended = await shell.run_turn(TurnStart(text=text), headless=True)
    assert ended.outcome == ('failed' if text == 'fail' else 'completed'), ended.error
    await shell.loader.fire(ended)
    return _fragments(shell)


async def test_a_turn_that_reloaded_an_instruction_file_says_so_until_the_next_turn(tmp_path: Path) -> None:
    shell, workspace = await _shell(tmp_path)
    assert NOTICE not in await _turn(shell, 'first'), 'the first turn loads the file; nothing was reloaded'
    (workspace / 'AGENTS.md').write_text('Rule two.\n')
    assert NOTICE in await _turn(shell, 'second')
    assert NOTICE not in await _turn(shell, 'third'), 'a turn that reloaded nothing clears the notice'

    (workspace / 'AGENTS.md').write_text('Rule three.\n')
    assert NOTICE not in await _turn(shell, 'fail'), 'a failed turn shows nothing'


async def test_an_untrusted_folders_changed_ancestor_file_is_a_reload(tmp_path: Path) -> None:
    """The repository's AGENTS.md above an untrusted folder is sent again as data when it changes."""
    shell, workspace = await _shell(tmp_path, trusted=False)
    assert NOTICE not in await _turn(shell, 'first'), 'sending a file for the first time reloads nothing'
    (workspace / 'AGENTS.md').write_text('Rule two.\n')
    assert NOTICE not in await _turn(shell, 'second'), "the untrusted folder's own file is only named"
    (workspace.parent / 'AGENTS.md').write_text('Repository rule two.\n')
    assert NOTICE in await _turn(shell, 'third')


async def test_the_notice_belongs_to_its_conversation(tmp_path: Path) -> None:
    shell, workspace = await _shell(tmp_path)
    await _turn(shell, 'first')
    (workspace / 'AGENTS.md').write_text('Rule two.\n')
    await _turn(shell, 'second')
    await shell.session.renamed(conversation_id=shell.session.conversation_id, title='Renamed')
    assert NOTICE in _fragments(shell), 'a new title keeps the conversation'
    await shell.session.clear()
    assert NOTICE not in _fragments(shell)


def _tool_returns(messages: list[ModelMessage]) -> int:
    return sum(
        isinstance(part, ToolReturnPart)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


async def _read_nested(
    root: Path, history: list[ModelMessage], *, path_authority: dict[str, Authority]
) -> AgentRunResult[str]:
    """A run that reads `sub/x.py` under `root`, so `RepoContext` surfaces `sub/AGENTS.md` at its authority."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if _tool_returns(messages) > _tool_returns(history):
            yield 'done'
        else:
            yield {0: DeltaToolCall(name='read_file', json_args='{"path":"sub/x.py"}', tool_call_id='read')}

    return await Agent(
        FunctionModel(stream_function=stream),
        capabilities=[FileSystem(root_dir=root), RepoContext(autoload_instructions=False)],
    ).run(
        'go',
        message_history=history,
        workspace=AuthorityWorkspace(Workspace(LocalWorkspaceBackend(working_dir=root)), authority=path_authority),
    )


async def test_a_nested_file_stated_in_another_voice_is_a_reload_only_when_its_text_changed(tmp_path: Path) -> None:
    """A file lowered after it was stated in the application's voice is stated again as data, which reloads nothing."""
    shell, _ = await _shell(tmp_path)
    root = tmp_path / 'nested'
    (root / 'sub').mkdir(parents=True)
    (root / 'sub' / 'AGENTS.md').write_text('Nested rule one.\n')
    (root / 'sub' / 'x.py').write_text('x')
    (root / 'other').mkdir()
    # `other` is lowered throughout, so lowering `sub` too changes no `RepoContext` instructions: only `sub`'s voice.
    before: dict[str, Authority] = {str(root / 'other'): 'none'}
    lowered: dict[str, Authority] = {**before, str(root / 'sub'): 'none'}

    async def turn(result: AgentRunResult[str]) -> list[str]:
        await shell.loader.fire(TurnStart(text='go'))
        await shell.loader.fire(TurnEnd(text='go', outcome='completed', result=result))
        return _fragments(shell)

    first = await _read_nested(root, [], path_authority=before)
    assert NOTICE not in await turn(first)
    second = await _read_nested(root, first.all_messages(), path_authority=lowered)
    assert _nested_authorities(first) == ['operator']
    assert _nested_authorities(second) == ['none']
    assert NOTICE not in await turn(second)
    (root / 'sub' / 'AGENTS.md').write_text('Nested rule two.\n')
    third = await _read_nested(root, second.all_messages(), path_authority=lowered)
    assert NOTICE in await turn(third)
    # Deleting it withdraws it, which reloads nothing either.
    (root / 'sub' / 'AGENTS.md').unlink()
    fourth = await _read_nested(root, third.all_messages(), path_authority=lowered)
    assert [part.statement_type for part in _nested_statements(fourth)] == ['withdrawal']
    assert NOTICE not in await turn(fourth)
    # Recreating it states it again, which the model reads as new instructions.
    (root / 'sub' / 'AGENTS.md').write_text('Nested rule three.\n')
    fifth = await _read_nested(root, fourth.all_messages(), path_authority=lowered)
    assert NOTICE in await turn(fifth)


def _nested_statements(result: AgentRunResult[str]) -> list[ContextFileState]:
    return [
        part
        for message in result.new_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ContextFileState)
    ]


def _nested_authorities(result: AgentRunResult[str]) -> list[str]:
    return [part.source.authority for part in _nested_statements(result)]


async def test_the_full_system_prompt_shows_an_appended_instruction_change(tmp_path: Path) -> None:
    shell, workspace = await _shell(tmp_path)
    await _turn(shell, 'first')
    (workspace / 'AGENTS.md').write_text('Rule two.\n')
    await _turn(shell, 'second')
    sent = sent_instructions(shell.session.messages)
    assert sent is not None
    assert 'Rule one.' in sent, 'the instructions as sent come first'
    assert sent.index('Rule one.') < sent.index('Rule two.')


async def test_untrusted_folder_loads_global_files_as_operator_and_detects_reload(tmp_path: Path) -> None:
    """User-global files stay at `'operator'` authority in an untrusted folder, while repo files stay untrusted."""
    home = fake_home()
    claude = home / '.claude' / 'CLAUDE.md'
    claude.parent.mkdir(parents=True, exist_ok=True)
    claude.write_text('Never run pytest locally.\n')

    shell, _ = await _shell(tmp_path, trusted=False)
    assert NOTICE not in await _turn(shell, 'first')
    sent = sent_instructions(shell.session.messages)
    assert sent is not None
    assert 'Never run pytest locally.' in sent
    assert 'Rule one.' not in sent
    assert 'Repository rule one.' not in sent

    claude.write_text('Never run pyright locally either.\n')
    assert NOTICE in await _turn(shell, 'second')

    # Live `/set repo_context.global_file_paths` updates the session's active global files for the next prompt.
    shell.context.set_setting(['repo_context.global_file_paths', '[]'])
    assert shell.session.global_instruction_files() == ()

    # Re-enabling global_file_paths restores them, and disabling `repo_context` stops granting `'operator'` authority.
    shell.context.set_setting(['repo_context.global_file_paths', '["~/.claude/CLAUDE.md"]'])
    assert shell.session.global_instruction_files() == ('~/.claude/CLAUDE.md',)
    await shell.loader.disable('repo_context')
    assert shell.session.global_instruction_files() == ()


def test_global_files_authority_skips_ancestors(tmp_path: Path) -> None:
    home = tmp_path / 'home'
    repo = home / 'code' / 'repo'
    repo.mkdir(parents=True)
    claude = home / '.claude' / 'CLAUDE.md'

    assert global_files_authority([], working_dir=repo) is None
    assert global_files_authority([str(home), str(repo)], working_dir=repo) is None
    assert global_files_authority([str(home), str(claude)], working_dir=repo) == {str(claude): 'operator'}


async def _sent_after_first_turn(shell: SessionRuntime[None, str]) -> str:
    await _turn(shell, 'first')
    sent = sent_instructions(shell.session.messages)
    assert sent is not None
    return sent


async def test_agents_override_beats_agents_md_in_a_directory(tmp_path: Path) -> None:
    shell, workspace = await _shell(tmp_path)
    (workspace / 'AGENTS.override.md').write_text('Override rule.\n')
    sent = await _sent_after_first_turn(shell)
    assert 'Override rule.' in sent
    assert 'Rule one.' not in sent, 'one file per directory, as in Codex'


async def test_codex_override_beats_the_global_codex_file(tmp_path: Path) -> None:
    codex = fake_home() / '.codex'
    codex.mkdir(parents=True)
    (codex / 'AGENTS.md').write_text('Plain codex rule.\n')
    (codex / 'AGENTS.override.md').write_text('Codex override rule.\n')
    sent = await _sent_after_first_turn((await _shell(tmp_path))[0])
    assert 'Codex override rule.' in sent
    assert 'Plain codex rule.' not in sent


@pytest.mark.parametrize('saved', ['~/.codex/AGENTS.md', 'full'])
async def test_saved_codex_path_gets_the_override(tmp_path: Path, saved: str) -> None:
    """A saved list gets the override beside Codex's global file, however that path is written."""
    codex = fake_home() / '.codex'
    codex.mkdir(parents=True)
    (codex / 'AGENTS.md').write_text('Saved codex rule.\n')
    (codex / 'AGENTS.override.md').write_text('Codex override rule.\n')
    paths: list[JsonValue] = [str(codex / 'AGENTS.md') if saved == 'full' else saved]
    sent = await _sent_after_first_turn((await _shell(tmp_path, global_file_paths=paths))[0])
    assert 'Codex override rule.' in sent
    assert 'Saved codex rule.' not in sent


@pytest.mark.parametrize('trusted', [True, False])
@pytest.mark.parametrize('saved', [None, '~/.codex/AGENTS.md', 'full'])
async def test_codex_global_file_is_read_from_codex_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved: str | None, trusted: bool
) -> None:
    """An absolute `CODEX_HOME` moves Codex's global file and its override, by default and from a saved list."""
    default, codex = fake_home() / '.codex', tmp_path / 'codex'
    for folder in (default, codex):
        folder.mkdir(parents=True)
        (folder / 'AGENTS.md').write_text(f'Plain rule in {folder.name}.\n')
    (default / 'AGENTS.override.md').write_text('Override rule in .codex.\n')
    monkeypatch.setenv('CODEX_HOME', str(codex))
    paths: list[JsonValue] | None = None if saved is None else [str(codex / 'AGENTS.md') if saved == 'full' else saved]
    shell, _ = await _shell(tmp_path, trusted=trusted, global_file_paths=paths)
    sent = await _sent_after_first_turn(shell)
    assert 'Plain rule in codex.' in sent
    assert 'rule in .codex.' not in sent

    (codex / 'AGENTS.override.md').write_text('Override rule in codex.\n')
    await shell.session.clear()
    sent = await _sent_after_first_turn(shell)
    assert 'Override rule in codex.' in sent
    assert 'Plain rule in codex.' not in sent


async def test_a_relative_codex_home_is_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A relative `CODEX_HOME` would name a file in whatever folder Pax runs in."""
    codex = fake_home() / '.codex'
    codex.mkdir(parents=True)
    (codex / 'AGENTS.md').write_text('Home codex rule.\n')
    (tmp_path / 'codex').mkdir()
    (tmp_path / 'codex' / 'AGENTS.md').write_text('Relative codex rule.\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('CODEX_HOME', 'codex')
    sent = await _sent_after_first_turn((await _shell(tmp_path))[0])
    assert 'Home codex rule.' in sent
    assert 'Relative codex rule.' not in sent


@pytest.mark.parametrize('name', ['AGENTS.md', 'AGENTS.override.md'])
async def test_codex_home_in_an_untrusted_repository_is_the_repositorys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    shell, workspace = await _shell(tmp_path, trusted=False)
    codex = workspace / '.codex'
    codex.mkdir()
    (codex / name).write_text('Repository codex rule.\n')
    monkeypatch.setenv('CODEX_HOME', str(codex))
    assert 'Repository codex rule.' not in await _sent_after_first_turn(shell)


async def test_a_directorys_claude_folder_holds_its_instruction_file(tmp_path: Path) -> None:
    shell, workspace = await _shell(tmp_path)
    (workspace / 'AGENTS.md').unlink()
    (workspace / '.claude').mkdir()
    (workspace / '.claude' / 'CLAUDE.md').write_text('Claude folder rule.\n')
    assert 'Claude folder rule.' in await _sent_after_first_turn(shell)


async def test_global_files_off_keeps_the_global_claude_file_out_of_the_walk_up() -> None:
    """`~/.claude/CLAUDE.md` is not the home directory's own instruction file, so the opt-out keeps it out."""
    claude = fake_home() / '.claude' / 'CLAUDE.md'
    claude.parent.mkdir(parents=True)
    claude.write_text('Global rule.\n')
    shell, _ = await _shell(fake_home(), global_file_paths=[])
    await _turn(shell, 'first')
    assert 'Global rule.' not in repr(shell.session.messages)
