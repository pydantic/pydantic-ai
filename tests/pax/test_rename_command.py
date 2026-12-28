"""`/rename` titles the current session, before its first prompt, between turns and during one."""

import io
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from pathlib import Path

import anyio
import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.planning import InMemoryPlanStore, PlanItem, Planning, TaskStatus
from pydantic_ai_harness.step_persistence.conversations import (
    ConversationSummary,
    SavedConversation,
    SqliteSessionStore,
)
from pydantic_ai_pax.app import DEFAULT_PLUGINS
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import TurnEnd, TurnStart
from pydantic_ai_pax.runtime.session_naming import NamingResult, SessionName
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from tests.pax.test_terminal_status import Tty, titles

BARE = 'Usage: /rename TITLE'


@pytest.fixture(autouse=True)
def _ghostty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('TERM', 'xterm-ghostty')
    monkeypatch.delenv('TMUX', raising=False)
    monkeypatch.delenv('TERM_PROGRAM', raising=False)


def rename_shell(
    tmp_path: Path, *, output: io.StringIO | None = None, model: Model | None = None, plugins: Sequence[str] = ()
) -> SessionRuntime[None, str]:
    return create_shell(
        Agent(model or TestModel(call_tools=[])),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output or io.StringIO(), width=200),
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'settings.db'),
        builtin_plugins=[plugin for plugin in DEFAULT_PLUGINS if plugin.id in plugins],
        project=ProjectSettings(),
    )


async def generated_name(prompt: str) -> NamingResult:
    return NamingResult(name=SessionName(title='Generated'))


async def name_in_background(shell: SessionRuntime[None, str]) -> bool:
    client = replace(shell.sessions.naming, generate=generated_name)
    return await shell.sessions.namer.name(conversation_id=shell.session.conversation_id, client=client)


async def test_a_title_set_before_the_first_prompt_survives_saving_naming_and_a_restart(tmp_path: Path) -> None:
    shell = rename_shell(tmp_path)
    run = shell.commands.execute_async
    assert await run('/rename') == f'This session has no title yet.\n{BARE}'
    assert await run("/rename   Laís's   tab ") == "Renamed this session to: Laís's tab"
    assert await run('/name') == f"Session title: Laís's tab\n{BARE}"

    # It is saved already, so the title outlives Pax without a prompt.
    unprompted = rename_shell(tmp_path)
    await unprompted.sessions.command([shell.session.conversation_id])
    assert unprompted.session.title == "Laís's tab"

    await shell.session.prompt('fix the renderer')
    assert not await name_in_background(shell)
    assert shell.session.title == "Laís's tab"
    conversation_id = shell.session.conversation_id
    await shell.loader.close('exit')

    restarted = rename_shell(tmp_path)
    await restarted.sessions.command([conversation_id])
    assert restarted.session.title == "Laís's tab"
    assert not await name_in_background(restarted)
    # A fork keeps it from naming too.
    await restarted.session.fork(title_suffix=' (fork)')
    assert not await name_in_background(restarted)
    assert restarted.session.title == "Laís's tab (fork)"
    # A session nobody titled is still named.
    await restarted.session.clear()
    await restarted.session.prompt('fix the parser')
    assert await name_in_background(restarted)
    assert restarted.session.title == 'Generated'


@pytest.mark.parametrize('title', ['\t', '\x07'])
async def test_an_empty_title_is_refused(tmp_path: Path, title: str) -> None:
    shell = rename_shell(tmp_path)
    with pytest.raises(ValueError, match='title cannot be empty'):
        await shell.rename_command([title])
    assert shell.session.title is None


async def test_rename_during_a_turn(tmp_path: Path) -> None:
    asked, answer = anyio.Event(), anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        asked.set()
        await answer.wait()
        yield 'done'

    shell = rename_shell(tmp_path, model=FunctionModel(stream_function=respond))
    assert all(shell.commands.runs_during_turn(text) for text in ('/rename', '/rename my tab', '/name my tab'))
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(shell.session.prompt, 'fix the renderer')
        await asked.wait()
        await shell.commands.execute_async('/rename my tab')
        answer.set()
    saved = await shell.sessions.saved(shell.session.conversation_id)
    assert (saved.summary.title, saved.summary.title_source) == ('my tab', 'user')
    assert saved.summary.outcome == 'completed'


async def test_rename_while_the_first_save_is_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shell = rename_shell(tmp_path)
    saving, written = anyio.Event(), anyio.Event()
    save = SqliteSessionStore.save

    async def slow_save(
        self: SqliteSessionStore, *, summary: ConversationSummary, messages: Sequence[ModelMessage]
    ) -> ConversationSummary:
        saving.set()
        await written.wait()
        return await save(self, summary=summary, messages=messages)

    monkeypatch.setattr(SqliteSessionStore, 'save', slow_save)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(shell.session.prompt, 'fix the renderer')
        await saving.wait()
        tasks.start_soon(shell.commands.execute_async, '/rename my tab')
        await anyio.wait_all_tasks_blocked()
        written.set()
    saved = await shell.sessions.saved(shell.session.conversation_id)
    assert (shell.session.title, saved.summary.title, saved.summary.title_source) == ('my tab', 'my tab', 'user')


async def test_keeping_the_fallback_title_beats_a_generated_one_waiting_for_the_terminal(tmp_path: Path) -> None:
    shell = rename_shell(tmp_path)
    await shell.session.prompt('fix the renderer')
    async with anyio.create_task_group() as tasks:
        async with shell.forks.busy():
            source = (await shell.sessions.saved(shell.session.conversation_id)).summary
            assert await shell.sessions.store.name(source=source, title='Generated')
            tasks.start_soon(shell.sessions.named, source.id, 'Generated')
            await anyio.wait_all_tasks_blocked()
            await shell.commands.execute_async('/rename fix the renderer')
    saved = await shell.sessions.saved(shell.session.conversation_id)
    assert shell.session.title == saved.summary.title == 'fix the renderer'


async def test_a_name_saved_while_renaming_does_not_refuse_the_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shell = rename_shell(tmp_path)
    await shell.session.prompt('fix the renderer')
    get = SqliteSessionStore.get
    named: list[bool] = []

    async def named_after_read(self: SqliteSessionStore, *, conversation_id: str) -> SavedConversation:
        saved = await get(self, conversation_id=conversation_id)
        if not named:
            named.append(await self.name(source=saved.summary, title='Generated'))
        return saved

    monkeypatch.setattr(SqliteSessionStore, 'get', named_after_read)
    await shell.commands.execute_async('/rename my tab')
    assert named == [True]
    assert (await shell.sessions.saved(shell.session.conversation_id)).summary.title == 'my tab'


async def test_the_tab_keeps_a_typed_title_over_plan_steps(tmp_path: Path) -> None:
    output = Tty()
    shell = rename_shell(tmp_path, output=output, plugins=['terminal_status'])
    await shell.loader.load_all()
    store = InMemoryPlanStore()
    await store.set_items([PlanItem(id='1', content='Write tests', status=TaskStatus.in_progress)])
    planning = Planning[None](store=store)

    shell.session.plugins = [planning, *shell.loader.capabilities()]

    async def turn() -> None:
        await shell.loader.fire(TurnStart(text='fix it'))
        await shell.session.prompt('fix it')
        await shell.loader.fire(TurnEnd(text='fix it', outcome='completed'))

    await turn()
    assert titles(output) == ['fix it', 'Write tests', 'fix it']
    assert await shell.commands.execute_async('/rename my tab') == 'Renamed this session to: my tab'
    await turn()
    assert titles(output) == ['fix it', 'Write tests', 'fix it', 'my tab']
    await shell.loader.close('exit')


@pytest.mark.parametrize(
    ('plugins', 'command'),
    [(['terminal_status'], '/plugins configure terminal_status'), ([], '/plugins enable terminal_status')],
)
async def test_rename_says_how_to_have_pax_title_the_tab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plugins: list[str], command: str
) -> None:
    monkeypatch.setenv('TMUX', '/tmp/tmux-1/default,1,0')
    output = Tty()
    shell = rename_shell(tmp_path, output=output, plugins=plugins)
    await shell.loader.load_all()
    result = await shell.commands.execute_async('/rename my tab')
    assert result.startswith("Renamed this session to: my tab\nPax isn't setting the tab title")
    assert command in result
    assert titles(output) == []
    await shell.loader.close('exit')
