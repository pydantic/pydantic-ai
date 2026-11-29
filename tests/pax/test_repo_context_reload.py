"""The built-in `repo_context` plugin shows when a turn reloaded an instruction file, and `/system_prompt` shows the new text."""

import sys
from collections.abc import AsyncIterator
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import TurnStart
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.workspace_trust import trust_scope
from pydantic_ai_pax.ui.menus.system_prompt_menu import sent_instructions

pytestmark = pytest.mark.skipif(
    sys.platform == 'win32', reason='`repo_context` binds a `LocalWorkspace`, not on Windows'
)

NOTICE = 'AGENTS.md updated'


async def _reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'done'


def _shell(tmp_path: Path) -> tuple[SessionRuntime[None, str], Path]:
    workspace = tmp_path / 'repo'
    workspace.mkdir()
    (workspace / '.git').mkdir()
    (workspace / 'AGENTS.md').write_text('Rule one.\n')
    store = SettingsStore(tmp_path / 'config.db')
    store.set('model', None)
    # Only a trusted folder's own instruction file reaches the instructions; an untrusted one's is only named.
    store.set_workspace_trust(trust_scope(workspace).key, trusted=True)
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
    return shell, workspace


async def _turn(shell: SessionRuntime[None, str], text: str) -> str:
    """Run a turn and return the status row the shell shows after it."""
    ended = await shell.run_turn(TurnStart(text=text), headless=True)
    assert ended.outcome == 'completed', ended.error
    await shell.loader.fire(ended)
    return shell.status.text()


async def test_a_turn_that_reloaded_an_instruction_file_says_so_until_the_next_turn(tmp_path: Path) -> None:
    shell, workspace = _shell(tmp_path)
    await shell.loader.load_all()
    assert NOTICE not in await _turn(shell, 'first'), 'the first turn loads the file; nothing was reloaded'
    (workspace / 'AGENTS.md').write_text('Rule two.\n')
    assert NOTICE in await _turn(shell, 'second')
    assert NOTICE not in await _turn(shell, 'third'), 'a turn that reloaded nothing clears the notice'


async def test_the_full_system_prompt_shows_an_appended_instruction_change(tmp_path: Path) -> None:
    shell, workspace = _shell(tmp_path)
    await shell.loader.load_all()
    await _turn(shell, 'first')
    (workspace / 'AGENTS.md').write_text('Rule two.\n')
    await _turn(shell, 'second')
    sent = sent_instructions(shell.session.messages)
    assert sent is not None
    assert 'Rule two.' in sent
