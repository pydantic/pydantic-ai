"""The built-in `repo_context` plugin shows when a turn reloaded an instruction file, and `/system_prompt` shows the new instructions."""

import sys
from collections.abc import AsyncIterator
from io import StringIO
from pathlib import Path

import pytest
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import TurnStart
from pydantic_ai_pax.runtime.session import global_files_authority
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.workspace_trust import trust_scope
from pydantic_ai_pax.ui.menus.system_prompt_menu import sent_instructions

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
    home = Path.home()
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


async def test_dot_claude_claude_md_loads_when_the_directory_has_no_other_file(tmp_path: Path) -> None:
    shell, workspace = await _shell(tmp_path)
    (workspace / 'AGENTS.md').unlink()
    (workspace / '.claude').mkdir()
    (workspace / '.claude' / 'CLAUDE.md').write_text('Dot claude rule.\n')
    assert 'Dot claude rule.' in await _sent_after_first_turn(shell)


async def test_codex_home_relocates_the_global_codex_file_and_its_override_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex_home = tmp_path / 'codex-home'
    codex_home.mkdir()
    (codex_home / 'AGENTS.md').write_text('Codex home rule.\n')
    (Path.home() / '.codex').mkdir(parents=True)
    (Path.home() / '.codex' / 'AGENTS.md').write_text('Default codex rule.\n')
    monkeypatch.setenv('CODEX_HOME', str(codex_home))
    sent = await _sent_after_first_turn((await _shell(tmp_path / 'one'))[0])
    assert 'Codex home rule.' in sent
    assert 'Default codex rule.' not in sent

    (codex_home / 'AGENTS.override.md').write_text('Codex override rule.\n')
    sent = await _sent_after_first_turn((await _shell(tmp_path / 'two'))[0])
    assert 'Codex override rule.' in sent
    assert 'Codex home rule.' not in sent


async def test_unset_codex_home_reads_the_override_in_the_default_folder(tmp_path: Path) -> None:
    codex = Path.home() / '.codex'
    codex.mkdir(parents=True)
    (codex / 'AGENTS.md').write_text('Plain codex rule.\n')
    (codex / 'AGENTS.override.md').write_text('Codex override rule.\n')
    sent = await _sent_after_first_turn((await _shell(tmp_path))[0])
    assert 'Codex override rule.' in sent
    assert 'Plain codex rule.' not in sent


async def test_saved_codex_path_gets_the_override_only_where_codex_reads_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A saved list is used as written, except that the Codex global file gets the override beside it."""
    codex = Path.home() / '.codex'
    codex.mkdir(parents=True)
    (codex / 'AGENTS.md').write_text('Saved codex rule.\n')
    (codex / 'AGENTS.override.md').write_text('Codex override rule.\n')
    saved: list[JsonValue] = ['~/.codex/AGENTS.md']
    sent = await _sent_after_first_turn((await _shell(tmp_path / 'one', global_file_paths=saved))[0])
    assert 'Codex override rule.' in sent
    assert 'Saved codex rule.' not in sent

    # With `CODEX_HOME` elsewhere, the saved `~/.codex/AGENTS.md` isn't the Codex global file, so it's read as written.
    codex_home = tmp_path / 'codex-home'
    codex_home.mkdir()
    monkeypatch.setenv('CODEX_HOME', str(codex_home))
    sent = await _sent_after_first_turn((await _shell(tmp_path / 'two', global_file_paths=saved))[0])
    assert 'Saved codex rule.' in sent
    assert 'Codex override rule.' not in sent

    # With `CODEX_HOME` naming `~/.codex` in full, the saved `~/.codex/AGENTS.md` is the Codex global file again.
    monkeypatch.setenv('CODEX_HOME', str(codex))
    sent = await _sent_after_first_turn((await _shell(tmp_path / 'three', global_file_paths=saved))[0])
    assert 'Codex override rule.' in sent
    assert 'Saved codex rule.' not in sent
