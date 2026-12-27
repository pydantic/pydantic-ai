"""Saved sessions restore context, never tool execution or executable configuration."""

import asyncio
import json
import logging
import os
import sqlite3
import threading
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from io import StringIO
from pathlib import Path
from typing import Any, Literal

import anyio
import pytest
from rich.console import Console

from pydantic_ai import Agent, AgentStreamEvent, FunctionToolCallEvent, ModelRequestContext, ModelRetry, RunContext
from pydantic_ai.agent import WrapperAgent
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    CombinedCapability,
    Hooks,
    LocalWorkspace,
    ValidatedToolArgs,
    WrapperCapability,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import LocalWorkspaceBackend, WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness import Coder
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    SqliteStepStore,
    StepEvent,
    StepPersistence,
    ToolEffectRecord,
    ToolEffectStatus,
    conversations as conversations_store,
)
from pydantic_ai_harness.step_persistence.conversations import (
    ConversationSummary,
    GitCheckout,
    SessionConflict,
    SqliteSessionStore,
)
from pydantic_ai_harness.sub_agents import DelegationTask
from pydantic_ai_pax import DEFAULT_PLUGINS, create_agent
from pydantic_ai_pax.app import STOCK_PLUGINS, create_stock_agent
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import ConversationChanged, ConversationDeleted, PluginHost, load_plugin
from pydantic_ai_pax.runtime.session import (
    UNKNOWN_OUTCOME_TOOL_RETURN,
    Continuation,
    ConversationWorkspace,
    SelectionFallback,
    Session,
    SessionStepStore,
)
from pydantic_ai_pax.runtime.sessions import PersistencePlugin, Sessions
from pydantic_ai_pax.runtime.tasks import TaskRouter, Tasks
from pydantic_ai_pax.runtime.write_diffs import SqliteWriteDiffs
from pydantic_ai_pax.ui.menus.session_browser import SessionBrowser
from pydantic_ai_pax.ui.prompt.interrupts import Interrupts
from pydantic_ai_pax.ui.rendering.status import Status
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness.step_persistence._damage import DAMAGES, Damage, damage_step_messages
from tests.harness.step_persistence._histories import CountingMediaStore, lookup_twice
from tests.harness.sub_agents._sent import sent_texts
from tests.pax.test_session_browser import repository


def saved_session(tmp_path: Path) -> Session[None, str]:
    return Session(
        Agent(TestModel(custom_output_text='answer')),
        deps=None,
        conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
        workspace=tmp_path,
    )


async def test_multi_turn_restart_new_and_compaction(tmp_path: Path) -> None:
    session = saved_session(tmp_path)
    result = await session.prompt('first')
    first_id = session.summary.id
    await session.prompt('second')
    store = session.conversations
    assert store is not None
    assert (await store.get(conversation_id=first_id)).messages == session.messages
    restored = saved_session(tmp_path)
    notice = await restored.resume(first_id)
    assert 'Resumed' in notice
    assert restored.messages == session.messages
    assert restored.summary.id == first_id
    third = await restored.prompt('third')
    assert third.all_messages()[0] == result.all_messages()[0]
    compacted = [ModelRequest(parts=[UserPromptPart('summary')])]
    await restored.commit_messages(compacted)
    restarted = saved_session(tmp_path)
    await restarted.resume(first_id)
    assert restarted.messages == compacted
    await restarted.clear()
    assert restarted.summary.id != first_id
    assert restarted.messages == []
    assert (await store.get(conversation_id=first_id)).messages == compacted


async def test_failed_first_request_keeps_accepted_prompt(tmp_path: Path) -> None:
    session = saved_session(tmp_path)

    async def broken(name: str) -> str:
        raise ValueError('model unavailable')

    session.model = 'missing:model'
    session.resolve_model = broken
    with pytest.raises(ValueError, match='unavailable'):
        await session.prompt('do not lose this')
    store = session.conversations
    assert store is not None
    record = await store.get(conversation_id=session.summary.id)
    assert record.summary.outcome == 'failed'
    assert record.messages == session.messages
    part = record.messages[0].parts[0]
    assert isinstance(part, UserPromptPart) and part.content == 'do not lose this'
    restored = saved_session(tmp_path)
    assert 'Interrupted session' in await restored.resume(session.summary.id)


async def test_stale_writer_and_failed_compaction_leave_memory_unchanged(tmp_path: Path) -> None:
    first, second = saved_session(tmp_path), saved_session(tmp_path)
    await first.prompt('first')
    await second.resume(first.summary.id)
    previous = second.messages
    await first.prompt('second')
    with pytest.raises(SessionConflict):
        await second.prompt('stale')
    assert second.messages == previous
    with pytest.raises(SessionConflict):
        await second.commit_messages([])
    assert second.messages == previous


async def test_cross_workspace_and_bad_id_leave_active_session_unchanged(tmp_path: Path) -> None:
    first = saved_session(tmp_path)
    await first.prompt('first')
    second = Session(Agent(TestModel()), deps=None, conversations=first.conversations, workspace=tmp_path / 'elsewhere')
    with pytest.raises(ValueError, match='belongs to'):
        await second.resume(first.summary.id)
    assert second.messages == []
    await second.resume(first.summary.id, allow_other_directory=True)
    assert second.workspace == str((tmp_path / 'elsewhere').resolve())
    assert second.summary.workspace == first.workspace
    previous = second.messages
    with pytest.raises(LookupError):
        await second.resume('not-a-session')
    assert second.messages == previous
    with pytest.raises(ValueError, match='not configured'):
        await Session(Agent(TestModel()), deps=None).resume('missing')


async def test_recover_latest_frontier_without_replaying_tools(tmp_path: Path) -> None:
    first = saved_session(tmp_path)
    await first.prompt('first')
    store, steps = first.conversations, first.step_store
    assert store is not None and steps is not None
    head = await store.save(
        summary=replace(first.summary, outcome='running', run_id='interrupted', owner_pid=None), messages=first.messages
    )
    frontier = [*first.messages, ModelResponse(parts=[ToolCallPart('dangerous', {'x': 1}, tool_call_id='t1')])]
    await steps.save_snapshot(
        ContinuableSnapshot(
            run_id='interrupted', step_index=2, messages=frontier, state='interrupted', conversation_id=head.id
        )
    )
    second = saved_session(tmp_path)
    notice = await second.resume(head.id)
    # The crash may have come while `dangerous` ran, so it gets a result saying its outcome is unknown.
    assert second.messages[:-1] == frontier
    assert unknown_results(second.messages[-1]) == [('dangerous', 't1', UNKNOWN_OUTCOME_TOOL_RETURN, 'interrupted')]
    await second.prompt('continue without replaying tools')
    assert 'No tools were replayed' in notice
    assert notice.endswith('Outcome unknown, not run again: dangerous. Check their effects before continuing.')


def unknown_results(message: ModelMessage) -> list[tuple[str, str, object, str]]:
    """The tool results of an `'interrupted'` request Pax closed a stopped turn's calls with."""
    assert isinstance(message, ModelRequest) and message.state == 'interrupted'
    return [
        (part.tool_name, part.tool_call_id, part.content, part.outcome)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


@pytest.mark.parametrize('readable', [True, False])
async def test_a_crashed_turn_resumes_with_its_recorded_tool_effects_and_never_runs_its_calls_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, readable: bool
) -> None:
    """A turn that crashed while its tools ran resumes with what their tool effects recorded, and runs none again.

    A call whose effect was `started`, or that has none, has an unknown outcome; one the store can't read is unknown too.
    """
    calls: list[str] = []
    seen: list[list[tuple[str, object, str]]] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(
            [
                (part.tool_name, part.content, part.outcome)
                for message in messages
                for part in message.parts
                if isinstance(part, ToolReturnPart)
            ]
        )
        yield 'done'

    def make() -> Session[None, str]:
        agent = Agent(FunctionModel(stream_function=model))

        # No call ever runs again.
        @agent.tool_plain
        def tool(name: str) -> str:  # pragma: no cover
            calls.append(name)
            return name

        return Session(
            agent, deps=None, conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'), workspace=tmp_path
        )

    first = make()
    await first.prompt('first')
    store, steps = first.conversations, first.step_store
    assert store is not None and steps is not None
    head = await store.save(
        summary=replace(first.summary, outcome='running', run_id='crashed', owner_pid=None), messages=first.messages
    )
    names = ('push', 'send', 'post', 'idle')
    frontier = [
        *first.messages,
        ModelResponse(parts=[ToolCallPart('tool', {'name': name}, tool_call_id=name) for name in names]),
    ]
    await steps.save_snapshot(
        ContinuableSnapshot(
            run_id='crashed', step_index=2, messages=frontier, state='interrupted', conversation_id=head.id
        )
    )
    effects: list[tuple[str, ToolEffectStatus]] = [('push', 'completed'), ('send', 'started'), ('post', 'failed')]
    for name, status in effects:
        await steps.record_tool_effect(
            ToolEffectRecord(tool_call_id=name, tool_name='tool', run_id='crashed', status=status)
        )

    second = make()
    if not readable:

        async def locked(*, run_id: str, tool_call_id: str) -> None:
            raise sqlite3.OperationalError('database is locked')

        assert second.step_store is not None
        monkeypatch.setattr(second.step_store, 'get_tool_effect', locked)
    notice = await second.resume(head.id)
    count = 2 if readable else 4
    assert notice.endswith(
        f'Outcome unknown, not run again: tool ({count} calls). Check their effects before continuing.'
    )

    # A wake-up turn with no prompt continues from the closed calls instead of running them.
    result = await second.prompt(None)
    assert result.output == 'done'
    assert calls == []
    completed = 'This tool call completed, but the turn stopped before its result was recorded. It was not run again.'
    failed = 'This tool call failed, and the turn stopped before its error was recorded. It was not run again.'
    unknown_result = ('tool', UNKNOWN_OUTCOME_TOOL_RETURN, 'interrupted')
    assert seen[-1] == (
        [('tool', completed, 'interrupted'), unknown_result, ('tool', failed, 'failed'), unknown_result]
        if readable
        else [unknown_result] * 4
    )


async def test_busy_session_resumes_as_a_fork_of_its_latest_step(tmp_path: Path) -> None:
    first = saved_session(tmp_path)
    await first.prompt('first')
    store, steps = first.conversations, first.step_store
    assert store is not None and steps is not None
    # This process is alive, so the session is busy in it.
    head = await store.save(
        summary=replace(first.summary, outcome='running', run_id='live', owner_pid=os.getpid()), messages=first.messages
    )
    frontier = [*first.messages, ModelResponse(parts=[ToolCallPart('slow', {'x': 1}, tool_call_id='t1')])]
    await steps.save_snapshot(
        ContinuableSnapshot(
            run_id='live', step_index=2, messages=frontier, state='interrupted', conversation_id=head.id
        )
    )
    second = saved_session(tmp_path)
    notice = await second.resume(head.id)
    fork = second.summary
    assert notice == (
        f'Session is busy in process {os.getpid()}. Resumed a fork of it instead: first (fork) ({fork.id}). '
        'The original keeps running there and may still change files. No tools were replayed.'
    )
    assert fork.id != head.id
    assert (fork.workspace, fork.outcome, fork.owner_pid, fork.run_id) == (head.workspace, 'ready', None, None)
    # `slow` may still be running in the original, so the fork never runs it.
    assert second.messages[:-1] == frontier
    assert unknown_results(second.messages[-1]) == [('slow', 't1', UNKNOWN_OUTCOME_TOOL_RETURN, 'interrupted')]
    assert (await store.get(conversation_id=fork.id)).messages == second.messages
    await second.prompt('continue in the fork')
    original = await store.get(conversation_id=head.id)
    assert original.summary == head
    assert original.messages == first.messages


async def test_busy_session_resumes_in_its_existing_fork(tmp_path: Path) -> None:
    """A later resume continues the fork an earlier one saved, unless another process runs that fork too."""
    first = saved_session(tmp_path)
    await first.prompt('first')
    store = first.conversations
    assert store is not None
    head = await store.save(
        summary=replace(first.summary, outcome='running', run_id='live', owner_pid=os.getpid()), messages=first.messages
    )
    second = saved_session(tmp_path)
    await second.resume(head.id)
    fork = second.summary
    assert fork.forked_from == head.id
    await second.prompt('continue in the fork')

    third = saved_session(tmp_path)
    notice = await third.resume(head.id)
    assert notice == (
        f'Session is busy in process {os.getpid()}. Resumed its existing fork instead: first (fork) ({fork.id}). '
        'The original keeps running there and may still change files.'
    )
    assert third.summary.id == fork.id
    assert third.messages == second.messages
    assert len(await store.listing()) == 2

    # Another process runs the fork too, so a new fork is the only way to continue here.
    await store.save(summary=replace(third.summary, outcome='running', owner_pid=os.getppid()), messages=[])
    fourth = saved_session(tmp_path)
    assert 'Resumed a fork of it instead' in await fourth.resume(head.id)
    assert fourth.summary.id not in (head.id, fork.id)
    assert fourth.summary.forked_from == head.id


async def test_a_fork_this_process_left_running_is_continued_not_forked_again(tmp_path: Path) -> None:
    """A turn in the fork cut off without saving its end leaves this process's mark, which no live session holds."""
    first = saved_session(tmp_path)
    await first.prompt('first')
    store = first.conversations
    assert store is not None
    head = await store.save(
        summary=replace(first.summary, outcome='running', owner_pid=os.getpid()), messages=first.messages
    )
    second = saved_session(tmp_path)
    await second.resume(head.id)
    fork = await store.save(
        summary=replace(second.summary, outcome='running', owner_pid=os.getpid()), messages=second.messages
    )
    third = saved_session(tmp_path)
    notice = await third.resume(head.id)
    assert third.summary.id == fork.id
    assert notice.endswith('Interrupted session: inspect external effects before continuing. No tools were replayed.')
    assert len(await store.listing()) == 2


async def test_failed_fork_save_leaves_session_unchanged(tmp_path: Path) -> None:
    class FullDisk(SqliteSessionStore):
        async def save(self, *, summary: ConversationSummary, messages: Sequence[ModelMessage]) -> ConversationSummary:
            if summary.title.endswith('(fork)'):
                raise OSError('disk full')
            return await super().save(summary=summary, messages=messages)

    store = FullDisk(database=tmp_path / 'sessions.db')
    first = Session(Agent(TestModel()), deps=None, conversations=store, workspace=tmp_path)
    await first.prompt('first')
    head = await store.save(summary=replace(first.summary, outcome='running', owner_pid=os.getpid()), messages=[])
    second = Session(Agent(TestModel()), deps=None, conversations=store, workspace=tmp_path)
    await second.prompt('mine')
    previous, summary = second.messages, second.summary
    with pytest.raises(OSError, match='disk full'):
        await second.resume(head.id)
    assert (second.messages, second.summary) == (previous, summary)
    assert not second.running


async def test_cancellation_persists_and_live_session_resumes_as_a_fork(tmp_path: Path) -> None:
    entered = anyio.Event()

    class Pause(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            entered.set()
            await anyio.sleep_forever()

    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(
        Agent(TestModel(), deps_type=type(None), capabilities=[Pause()]),
        deps=None,
        conversations=store,
        workspace=tmp_path,
    )
    other = saved_session(tmp_path)
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(session.prompt, 'interrupted prompt')
            await entered.wait()
            assert 'Resumed a fork of it instead' in await other.resume(session.summary.id)
            assert other.summary.id != session.summary.id
            assert other.messages == [replace(session.messages[0], state='interrupted')]
            with pytest.raises(RuntimeError):
                await session.resume(session.summary.id)
            with pytest.raises(RuntimeError):
                await session.commit_messages([])
            with pytest.raises(RuntimeError):
                session.replace_messages([])
            group.cancel_scope.cancel()
    loaded = await store.get(conversation_id=session.summary.id)
    assert loaded.summary.outcome == 'cancelled'
    assert loaded.messages == session.messages
    assert loaded.summary.owner_pid is None


@pytest.mark.parametrize(
    ('outcome', 'saved_as'), [('running', 'cancelled'), ('completed', 'cancelled'), ('failed', 'failed')]
)
async def test_esc_while_a_turn_save_commits_keeps_the_conversation_saveable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, outcome: str, saved_as: str
) -> None:
    """#19353: Esc lands once the store's thread committed a turn's save, so the session must keep that revision.

    Esc cancels the turn's task with `Task.cancel`, which the thread's shield doesn't stop.

    Not a VCR test: a cassette can't press Esc while the store's worker thread writes; local SQLite state only.
    """
    interrupts = Interrupts(signals=False)
    loop = asyncio.get_running_loop()
    commit = SqliteSessionStore._save  # pyright: ignore[reportPrivateUsage]

    def esc_once_committed(
        store: SqliteSessionStore,
        expected: int,
        summary: ConversationSummary,
        prefix: tuple[int, int],
        messages: str,
        text: str,
        kept_token: str | None,
        token: str,
    ) -> ConversationSummary | None:
        saved = commit(store, expected, summary, prefix, messages, text, kept_token, token)
        if summary.outcome == outcome:
            pressed = threading.Event()
            loop.call_soon_threadsafe(lambda: (interrupts.cancel(), pressed.set()))
            pressed.wait()
        return saved

    async def fail(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise RuntimeError('the model failed')
        yield 'never'  # pragma: no cover

    monkeypatch.setattr(SqliteSessionStore, '_save', esc_once_committed)
    session = Session(
        Agent(FunctionModel(stream_function=fail) if outcome == 'failed' else TestModel()),
        deps=None,
        conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
        workspace=tmp_path,
    )
    assert session.conversations is not None

    async def turn() -> None:
        await session.prompt('hello')

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert not await interrupts.run(turn())
    assert 'Could not save cancelled turn' not in caplog.text
    loaded = await session.conversations.get(conversation_id=session.summary.id)
    assert loaded.summary.revision == session.summary.revision
    assert loaded.summary.outcome == saved_as
    await session.commit_messages([*session.messages, ModelRequest(parts=[UserPromptPart('next')])])
    loaded = await session.conversations.get(conversation_id=session.summary.id)
    assert loaded.messages == session.messages
    last = loaded.messages[-1]
    assert isinstance(last, ModelRequest)
    assert [part.content for part in last.parts if isinstance(part, UserPromptPart)] == ['next']


async def test_esc_while_a_history_replacement_saves_keeps_the_conversation_saveable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#19745: Esc lands once the store's thread committed a `commit_messages` save, as `/compact` makes.

    The session keeps that revision, so its next save isn't refused as changed in another process.

    Not a VCR test: a cassette can't press Esc while the store's worker thread writes; local SQLite state only.
    """
    interrupts = Interrupts(signals=False)
    loop = asyncio.get_running_loop()
    commit = SqliteSessionStore._save  # pyright: ignore[reportPrivateUsage]
    armed: list[bool] = []

    def esc_once_committed(
        store: SqliteSessionStore,
        expected: int,
        summary: ConversationSummary,
        prefix: tuple[int, int],
        messages: str,
        text: str,
        kept_token: str | None,
        token: str,
    ) -> ConversationSummary | None:
        saved = commit(store, expected, summary, prefix, messages, text, kept_token, token)
        if armed:
            armed.clear()
            pressed = threading.Event()
            loop.call_soon_threadsafe(lambda: (interrupts.cancel(), pressed.set()))
            pressed.wait()
        return saved

    monkeypatch.setattr(SqliteSessionStore, '_save', esc_once_committed)
    session = Session(
        Agent(TestModel()),
        deps=None,
        conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
        workspace=tmp_path,
    )
    assert session.conversations is not None
    await session.prompt('hello')
    replaced = [*session.messages, ModelRequest(parts=[UserPromptPart('compacted')])]

    async def replace_history() -> None:
        await session.commit_messages(replaced)

    armed.append(True)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert not await interrupts.run(replace_history())
    loaded = await session.conversations.get(conversation_id=session.summary.id)
    assert loaded.summary.revision == session.summary.revision
    await session.prompt('next')
    loaded = await session.conversations.get(conversation_id=session.summary.id)
    assert loaded.messages == session.messages


async def test_persistence_plugin_uses_session_store(tmp_path: Path) -> None:
    session = saved_session(tmp_path)
    host = PluginHost(name='persistence', console=Console(file=StringIO()), settings={}, conversation=session)
    plugin = load_plugin(PersistencePlugin, host)
    assert any(isinstance(cap, StepPersistence) for cap in plugin.capabilities)
    session.plugins = list(plugin.capabilities)
    await session.prompt('hello')
    assert session.step_store is not None and session.summary.run_id is not None
    snapshot = await session.step_store.latest_snapshot(run_id=session.summary.run_id)
    assert snapshot is not None
    assert snapshot.messages == session.messages
    assert snapshot.conversation_id == session.summary.id
    bare = PluginHost(name='persistence', console=Console(file=StringIO()), settings={})
    assert not load_plugin(PersistencePlugin, bare).capabilities


@pytest.mark.parametrize('released', [True, False])
async def test_a_locked_save_as_a_turn_starts_is_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, released: bool
) -> None:
    """Other Pax sessions holding `sessions.db` past the busy timeout as a turn starts delay it, not fail it (#15367).

    The running head marks the conversation busy, so the turn only fails, without running, once every attempt is locked.
    """
    database = tmp_path / 'sessions.db'
    monkeypatch.setattr(conversations_store, '_BUSY_TIMEOUT_SECONDS', 0.01)
    caplog.set_level(logging.INFO, logger='pydantic_ai_pax.runtime.session')
    requests: list[str] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        requests.append('request')
        yield 'done'

    conversations = SqliteSessionStore(database=database)
    session = Session(
        Agent(FunctionModel(stream_function=model)), deps=None, conversations=conversations, workspace=tmp_path
    )
    await session.prompt('earlier')
    earlier = session.messages

    other = sqlite3.connect(database, isolation_level=None, check_same_thread=False)
    other.execute('BEGIN IMMEDIATE')
    save = conversations.save
    attempts = 0

    async def save_then_release(
        *, summary: ConversationSummary, messages: Sequence[ModelMessage]
    ) -> ConversationSummary:
        nonlocal attempts
        attempts += 1
        try:
            return await save(summary=summary, messages=messages)
        finally:
            if released and other.in_transaction:
                await anyio.to_thread.run_sync(other.execute, 'COMMIT')

    monkeypatch.setattr(conversations, 'save', save_then_release)
    try:
        if released:
            result = await session.prompt('hello')
            assert result.output == 'done'
        else:
            with pytest.raises(sqlite3.OperationalError, match='database is locked'):
                await session.prompt('hello')
    finally:
        if other.in_transaction:
            other.execute('COMMIT')
        other.close()

    retried = [r.getMessage() for r in caplog.records if r.getMessage().startswith('Could not save the running turn')]
    saved = await conversations.get(conversation_id=session.summary.id)
    if released:
        # The locked running save, its retry, and the completed save.
        assert attempts == 3 and len(requests) == 2
        assert retried == ['Could not save the running turn yet; trying again: database is locked']
        assert saved.summary.outcome == 'completed' and saved.messages == session.messages
    else:
        # Every running save locked, then the turn never ran and nothing else was saved.
        assert attempts == 3 and len(requests) == 1
        assert len(retried) == 2
        assert saved.summary.outcome == 'completed' and saved.messages == earlier


async def test_a_save_error_as_a_turn_starts_that_is_no_lock_is_not_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only lock contention is worth waiting out; any other error fails the turn at its first save, as before."""
    conversations = SqliteSessionStore(database=tmp_path / 'sessions.db')
    attempts = 0

    async def fail(*, summary: ConversationSummary, messages: Sequence[ModelMessage]) -> ConversationSummary:
        nonlocal attempts
        attempts += 1
        raise sqlite3.OperationalError('disk I/O error')

    monkeypatch.setattr(conversations, 'save', fail)
    session = Session(Agent(TestModel()), deps=None, conversations=conversations, workspace=tmp_path)
    with pytest.raises(sqlite3.OperationalError, match='disk I/O error'):
        await session.prompt('hello')
    assert attempts == 1


async def test_a_locked_save_of_a_finished_turn_does_not_fail_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Another Pax holding `sessions.db` as a turn ends leaves the turn finished, saved once the lock is free."""
    database = tmp_path / 'sessions.db'
    other = sqlite3.connect(database, isolation_level=None, check_same_thread=False)
    monkeypatch.setattr(conversations_store, '_BUSY_TIMEOUT_SECONDS', 0.01)
    caplog.set_level(logging.INFO, logger='pydantic_ai_pax.runtime.session')

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        # Another Pax starts a long write after this turn's first save, and holds it as the turn ends.
        other.execute('BEGIN IMMEDIATE')
        yield 'finished'

    conversations = SqliteSessionStore(database=database)
    session = Session(
        Agent(FunctionModel(stream_function=model)), deps=None, conversations=conversations, workspace=tmp_path
    )
    try:
        result = await session.prompt('hello')
        assert result.output == 'finished'
        saved = await conversations.get(conversation_id=session.summary.id)
        assert saved.summary.outcome == 'running' and len(saved.messages) == 1
        # Still locked: the turn stays unsaved, and closing reports it.
        await session.save_unsaved_turn()
    finally:
        other.execute('COMMIT')
        other.close()
    await session.save_unsaved_turn()

    saved = await conversations.get(conversation_id=session.summary.id)
    assert saved.summary.outcome == 'completed' and saved.messages == session.messages
    logged = {record.getMessage(): record.levelno for record in caplog.records}
    assert logged.get('Could not save the finished turn yet; will retry: database is locked') == logging.INFO
    assert logged.get('Could not save the last finished turn: database is locked') == logging.ERROR
    # Saved now, so closing again writes nothing.
    monkeypatch.setattr(conversations, 'save', None)
    await session.save_unsaved_turn()


@pytest.mark.parametrize('action', ['clear', 'resume_other', 'resume_self', 'fork', 'commit'])
async def test_switching_or_committing_after_a_locked_turn_flushes_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: Literal['clear', 'resume_other', 'resume_self', 'fork', 'commit'],
) -> None:
    """`clear`, `resume`, `fork` and `commit_messages` flush a locked finished turn and clear its pending flag."""
    database = tmp_path / 'sessions.db'
    monkeypatch.setattr(conversations_store, '_BUSY_TIMEOUT_SECONDS', 0.01)
    conversations = SqliteSessionStore(database=database)
    other_session = Session(
        Agent(TestModel(custom_output_text='other')), deps=None, conversations=conversations, workspace=tmp_path
    )
    await other_session.prompt('earlier')
    other_id = other_session.summary.id

    other_conn = sqlite3.connect(database, isolation_level=None, check_same_thread=False)

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        other_conn.execute('BEGIN IMMEDIATE')
        yield 'finished'

    session = Session(
        Agent(FunctionModel(stream_function=model)), deps=None, conversations=conversations, workspace=tmp_path
    )
    try:
        await session.prompt('hello')
        first_id = session.summary.id
        finished_messages = session.messages
        # While still locked, switching or committing fails without discarding the finished turn.
        with pytest.raises(sqlite3.OperationalError, match='database is locked'):
            if action == 'clear':
                await session.clear()
            elif action == 'resume_other':
                await session.resume(other_id)
            elif action == 'resume_self':
                await session.resume(first_id)
            elif action == 'fork':
                await session.fork()
            else:
                await session.commit_messages(finished_messages[:1])
        assert session.summary.id == first_id
        assert session.messages == finished_messages
    finally:
        other_conn.execute('COMMIT')
        other_conn.close()

    # Once the lock clears, the switch flushes the finished turn and clears the pending save flag.
    if action == 'clear':
        await session.clear()
        assert session.summary.id != first_id and session.messages == []
        saved = await conversations.get(conversation_id=first_id)
        assert saved.summary.outcome == 'completed' and saved.messages == finished_messages
        with pytest.raises(LookupError):
            await conversations.get(conversation_id=session.summary.id)
    elif action == 'resume_other':
        await session.resume(other_id)
        assert session.summary.id == other_id and session.messages == other_session.messages
        saved = await conversations.get(conversation_id=first_id)
        assert saved.summary.outcome == 'completed' and saved.messages == finished_messages
    elif action == 'resume_self':
        notice = await session.resume(first_id)
        assert 'Interrupted' not in notice and 'fork' not in notice.lower()
        assert session.summary.id == first_id and session.messages == finished_messages
        saved = await conversations.get(conversation_id=first_id)
        assert saved.summary.outcome == 'completed' and saved.messages == finished_messages
    elif action == 'fork':
        await session.fork()
        assert session.summary.id != first_id and session.messages == finished_messages
        saved = await conversations.get(conversation_id=first_id)
        assert saved.summary.outcome == 'completed' and saved.messages == finished_messages
    else:
        await session.commit_messages(finished_messages[:1])
        saved = await conversations.get(conversation_id=first_id)
        assert saved.summary.outcome == 'ready' and saved.messages == finished_messages[:1]

    # Closing afterwards writes nothing (must not save a cleared empty session or overwrite `'ready'`).
    monkeypatch.setattr(conversations, 'save', None)
    await session.save_unsaved_turn()


@pytest.mark.parametrize('retrying', [False, True])
async def test_a_save_failing_for_another_reason_still_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retrying: bool
) -> None:
    conversations = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(Agent(TestModel()), deps=None, conversations=conversations, workspace=tmp_path)
    save = conversations.save
    saves = 0

    async def failing_save(*, summary: ConversationSummary, messages: Sequence[ModelMessage]) -> ConversationSummary:
        nonlocal saves
        saves += 1
        # The turn's first save works; the next ones fail, for a reason other than a lock.
        if saves == 1:
            return await save(summary=summary, messages=messages)
        raise sqlite3.OperationalError('disk I/O error')

    monkeypatch.setattr(conversations, 'save', failing_save)
    if retrying:
        session._unsaved_turn = True  # pyright: ignore[reportPrivateUsage]
        saves = 1
        with pytest.raises(sqlite3.OperationalError, match='disk I/O error'):
            await session.save_unsaved_turn()
    else:
        with pytest.raises(sqlite3.OperationalError, match='disk I/O error'):
            await session.prompt('hello')


async def test_step_records_another_writer_locks_out_do_not_fail_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    database = tmp_path / 'sessions.db'
    other = sqlite3.connect(database, isolation_level=None, check_same_thread=False)
    connect = sqlite3.connect

    def connect_without_waiting(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        # Give up on the lock at once instead of waiting out the stores' busy timeout.
        return connect(*args, **{**kwargs, 'timeout': 0.01})

    monkeypatch.setattr(sqlite3, 'connect', connect_without_waiting)
    caplog.set_level(logging.INFO, logger='pydantic_ai_pax.runtime.session')

    def run_command() -> str:
        # Another Pax sharing `sessions.db` starts a long write while the tool runs.
        other.execute('BEGIN IMMEDIATE')
        return 'done'

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='run_command', json_args='{}', tool_call_id='call')}
        else:
            other.execute('COMMIT')
            yield 'finished'

    session = Session(
        Agent(FunctionModel(stream_function=model), tools=[run_command]),
        deps=None,
        conversations=SqliteSessionStore(database=database),
        workspace=tmp_path,
    )
    steps = session.step_store
    assert isinstance(steps, SessionStepStore)
    session.plugins = [StepPersistence(store=steps, capture_frontier=True)]
    try:
        result = await session.prompt('run it')
    finally:
        other.close()

    assert result.output == 'finished'
    assert session.conversations is not None and session.summary.run_id is not None
    saved = await session.conversations.get(conversation_id=session.summary.id)
    assert saved.summary.outcome == 'completed' and saved.messages == session.messages
    skipped = {
        record.getMessage(): record.levelno
        for record in caplog.records
        if record.name == 'pydantic_ai_pax.runtime.session'
    }
    # Below `WARNING`, which `logging` would print over the live display.
    assert skipped.get('Skipped saving a tool effect: database is locked') == logging.INFO
    assert skipped.get('Skipped saving a step checkpoint: database is locked') == logging.INFO
    # The tool's completion was not recorded, so its effect still reads as started.
    assert [
        effect.tool_call_id for effect in await steps.list_unresolved_tool_effects(run_id=session.summary.run_id)
    ] == ['call']


async def test_step_store_still_raises_errors_other_than_a_lock(tmp_path: Path) -> None:
    store = SessionStepStore(database=tmp_path)
    with pytest.raises(sqlite3.OperationalError, match='unable to open database file'):
        await store.append_event(StepEvent(run_id='r1', kind='run_started', step_index=0))


async def test_session_step_store_serializes_only_new_messages_per_step(tmp_path: Path) -> None:
    """Unit test, not VCR: local SQLite snapshot bookkeeping that sends no model request."""
    media = CountingMediaStore(database=tmp_path / 'media.db')
    store = SessionStepStore(database=tmp_path / 'sessions.db', media_store=media, media_threshold_bytes=1)
    agent = Agent(FunctionModel(lookup_twice), deps_type=type(None), capabilities=[StepPersistence(store=store)])

    @agent.tool
    def lookup(ctx: RunContext[None], q: str) -> str:
        return q

    result = await agent.run('start')
    assert media.puts == 6  # full snapshots across 3 boundaries would serialize 9 parts (2 + 3 + 4)
    runs = await store.list_runs()
    latest = await store.latest_snapshot(run_id=runs[0].run_id)
    assert latest is not None
    assert latest.messages == result.all_messages()

    # A subclass overriding only `save_snapshot` on top of `SessionStepStore` still runs its override.
    class RedactingSessionStore(SessionStepStore):
        async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
            messages = [
                replace(m, parts=[UserPromptPart(content='redacted')]) if isinstance(m, ModelRequest) else m
                for m in snapshot.messages
            ]
            await super().save_snapshot(replace(snapshot, messages=messages))

    redacting = RedactingSessionStore(database=tmp_path / 'redacting.db', media_store=None)
    redacting_agent = Agent(
        FunctionModel(lookup_twice), deps_type=type(None), capabilities=[StepPersistence(store=redacting)]
    )

    @redacting_agent.tool_plain
    def lookup_redacting(q: str) -> str:
        return q

    await redacting_agent.run(
        'start',
        model=FunctionModel(
            lambda m, _i: (
                ModelResponse(parts=[ToolCallPart('lookup_redacting', {'q': 'x'}, tool_call_id='call-1')])
                if len(m) == 1
                else ModelResponse(parts=[TextPart('done')])
            )
        ),
    )
    redacting_runs = await redacting.list_runs()
    redacting_latest = await redacting.latest_snapshot(run_id=redacting_runs[0].run_id)
    assert redacting_latest is not None
    first = redacting_latest.messages[0]
    assert isinstance(first, ModelRequest) and isinstance(first.parts[0], UserPromptPart)
    assert first.parts[0].content == 'redacted'
    assert len(await redacting.list_snapshots(run_id=redacting_runs[0].run_id)) == 2


async def test_step_store_still_raises_an_operational_error_sqlite_did_not_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(self: SqliteStepStore, event: StepEvent) -> None:
        raise sqlite3.OperationalError('raised by hand')

    monkeypatch.setattr(SqliteStepStore, 'append_event', fail)
    store = SessionStepStore(database=tmp_path / 'sessions.db')
    with pytest.raises(sqlite3.OperationalError, match='raised by hand'):
        await store.append_event(StepEvent(run_id='r1', kind='run_started', step_index=0))


async def test_cancellation_still_propagates_when_saving_fails(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    entered = anyio.Event()

    class BrokenCleanup(SqliteSessionStore):
        async def save(self, *, summary: ConversationSummary, messages: Sequence[ModelMessage]) -> ConversationSummary:
            if summary.outcome == 'cancelled':
                raise OSError('disk full')
            return await super().save(summary=summary, messages=messages)

    class Pause(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            entered.set()
            await anyio.sleep_forever()

    store = BrokenCleanup(database=tmp_path / 'sessions.db')
    session = Session(Agent(TestModel(), deps_type=type(None), capabilities=[Pause()]), deps=None, conversations=store)
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(session.prompt, 'preserve cancellation')
            await entered.wait()
            group.cancel_scope.cancel()
    assert session.messages
    assert 'Could not save cancelled turn: disk full' in caplog.text


async def test_memory_only_commit_and_missing_recovery_snapshot(tmp_path: Path) -> None:
    bare = Session(Agent(TestModel()), deps=None)
    await bare.commit_messages([ModelRequest(parts=[UserPromptPart('memory')])])
    assert bare.messages
    session = saved_session(tmp_path)
    assert session.conversations is not None
    saved = await session.conversations.save(
        summary=replace(session.summary, outcome='running', run_id='no-checkpoint'), messages=bare.messages
    )
    await session.resume(saved.id)
    assert session.messages == [replace(bare.messages[0], state='interrupted')]


@pytest.mark.parametrize('cancel', [False, True])
async def test_interrupted_tool_frontier_accepts_followup(tmp_path: Path, *, cancel: bool) -> None:
    entered = anyio.Event()
    calls: list[str] = []
    agent = Agent(TestModel(call_tools=['effect'], custom_output_text='answer'))

    @agent.tool_plain
    def effect() -> str:
        calls.append('executed')  # pragma: no cover
        return 'done'  # pragma: no cover

    async def interrupt(event: AgentStreamEvent) -> None:
        if isinstance(event, FunctionToolCallEvent):
            entered.set()
            if cancel:
                await anyio.sleep_forever()
            raise ValueError('interrupted before result')

    session = Session(
        agent,
        deps=None,
        conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
        on_stream_event=interrupt,
    )
    if cancel:
        with anyio.fail_after(10):
            async with anyio.create_task_group() as group:
                group.start_soon(session.prompt, 'start')
                await entered.wait()
                group.cancel_scope.cancel()
    else:
        with pytest.raises(ValueError, match='interrupted before result'):
            await session.prompt('start')
    previous_calls = list(calls)
    session.on_stream_event = None
    with agent.override(model=TestModel(call_tools=[], custom_output_text='recovered')):
        result = await session.prompt('clarification')
    assert result.output == 'recovered'
    assert calls == previous_calls
    assert any(
        isinstance(part, ToolReturnPart)
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


@pytest.mark.parametrize('frontier', ['empty', 'suspended', 'partial'])
async def test_restore_interrupted_frontier_preserves_existing_results(tmp_path: Path, frontier: str) -> None:
    session = saved_session(tmp_path)
    messages: list[ModelMessage] = []
    if frontier == 'suspended':
        messages = [ModelResponse(parts=[], state='suspended')]
    elif frontier == 'partial':
        messages = [
            ModelResponse(
                parts=[ToolCallPart('effect', {}, tool_call_id='a'), ToolCallPart('effect', {}, tool_call_id='b')]
            ),
            ModelRequest(parts=[ToolReturnPart('effect', 'already completed', tool_call_id='a')]),
        ]
    assert session.conversations is not None
    head = await session.conversations.save(summary=replace(session.summary, outcome='failed'), messages=messages)
    await session.resume(head.id)
    if frontier != 'partial':
        assert session.messages == messages
        return
    result = await session.prompt('continue')
    returns = [
        part
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert len(returns) == 2
    assert returns[0].content == 'already completed'
    assert {part.tool_call_id for part in returns} == {'a', 'b'}


async def test_resume_from_another_directory_runs_in_this_session_directory(tmp_path: Path) -> None:
    working_dirs: list[str] = []

    class RecordWorkingDir(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            working_dirs.append(await ctx.workspace.working_dir())

    agent = Agent(TestModel(custom_output_text='answer'), deps_type=type(None), capabilities=[RecordWorkingDir()])
    conversations = SqliteSessionStore(database=tmp_path / 'sessions.db')
    original, elsewhere = tmp_path / 'original', tmp_path / 'elsewhere'
    original.mkdir()
    elsewhere.mkdir()
    first = Session(agent, deps=None, conversations=conversations, workspace=original)
    await first.prompt('first')
    second = Session(agent, deps=None, conversations=conversations, workspace=elsewhere)
    await second.resume(first.summary.id, allow_other_directory=True)
    await second.prompt('second')
    await second.prompt('third')
    assert working_dirs == [str(original.resolve()), str(elsewhere.resolve()), str(elsewhere.resolve())]


async def test_a_session_saved_in_a_git_checkout_records_it(tmp_path: Path) -> None:
    """The checkout is saved with the session, so the browsers still place it once its worktree is removed."""
    repo, linked, plain = tmp_path / 'repo', tmp_path / 'linked', tmp_path / 'plain'
    repository(repo, linked=linked, branch='feature')
    (linked / 'src').mkdir()
    plain.mkdir()
    agent = Agent(TestModel(custom_output_text='answer'))
    conversations = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(agent, deps=None, conversations=conversations, workspace=linked / 'src')
    await session.prompt('first')
    checkout = GitCheckout(
        repository=str((repo / '.git').resolve()), name='repo', root=str(linked.resolve()), branch='feature'
    )
    assert session.summary.checkout == checkout
    await session.commit_messages([])
    assert (await conversations.get(conversation_id=session.conversation_id)).summary.checkout == checkout
    await session.fork()
    assert session.summary.checkout == checkout

    # Elsewhere it keeps the checkout it saved; outside Git, a session records none.
    elsewhere = Session(agent, deps=None, conversations=conversations, workspace=plain)
    await elsewhere.resume(session.conversation_id, allow_other_directory=True)
    await elsewhere.prompt('second')
    assert elsewhere.summary.checkout == checkout
    await elsewhere.clear()
    await elsewhere.prompt('third')
    assert elsewhere.summary.checkout is None


@pytest.mark.parametrize(
    'shape', ['bare', 'wrapped', 'wrapped twice', 'wrapped group', 'supplied by the wrapper', 'capability function']
)
async def test_a_sandbox_on_the_agent_itself_replaces_the_session_directory(tmp_path: Path, shape: str) -> None:
    working_dirs: list[str] = []
    sandbox = tmp_path / 'sandbox'
    sandbox.mkdir()

    class Probe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            working_dirs.append(await ctx.workspace.working_dir())

    class Sandbox(Probe):
        def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
            return LocalWorkspaceBackend(sandbox)

    class SandboxWrapper(WrapperCapability[None]):
        def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
            return LocalWorkspaceBackend(sandbox)

    def capability_function(ctx: RunContext[None]) -> AbstractCapability[None]:
        return Sandbox()

    capability = {
        'bare': Sandbox(),
        'wrapped': WrapperCapability(Sandbox()),
        'wrapped twice': WrapperCapability(WrapperCapability(Sandbox())),
        'wrapped group': WrapperCapability(CombinedCapability([Sandbox()])),
        'supplied by the wrapper': SandboxWrapper(Probe()),
        'capability function': capability_function,
    }[shape]
    agent = Agent(TestModel(custom_output_text='answer'), deps_type=type(None), capabilities=[capability])
    await Session(agent, deps=None, workspace=tmp_path).prompt('go')
    assert working_dirs == [str(sandbox.resolve())]


async def test_an_agent_without_a_capability_tree_gets_the_session_directory(tmp_path: Path) -> None:
    working_dirs: list[str] = []

    class Probe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            working_dirs.append(await ctx.workspace.working_dir())

    class OpaqueAgent(WrapperAgent[None, str]):
        @property
        def root_capability(self) -> CombinedCapability[None]:
            raise NotImplementedError

    agent = OpaqueAgent(Agent(TestModel(custom_output_text='answer'), deps_type=type(None)))
    await Session(agent, deps=None, workspace=tmp_path, plugins=[Probe()]).prompt('go')
    assert working_dirs == [str(tmp_path.resolve())]


async def test_a_plugin_that_supplies_the_workspace_replaces_the_session_directory(tmp_path: Path) -> None:
    working_dirs: list[str] = []
    sandbox = tmp_path / 'sandbox'
    sandbox.mkdir()

    class SandboxPlugin(AbstractCapability[None]):
        def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
            return LocalWorkspaceBackend(sandbox)

        async def before_run(self, ctx: RunContext[None]) -> None:
            working_dirs.append(await ctx.workspace.working_dir())

    def no_capability(ctx: RunContext[None]) -> None:
        return None

    session = Session(
        Agent(TestModel(custom_output_text='answer'), deps_type=type(None)),
        deps=None,
        workspace=tmp_path,
        plugins=[no_capability, SandboxPlugin()],
    )
    await session.prompt('go')
    assert working_dirs == [str(sandbox.resolve())]


async def test_a_group_plugin_that_supplies_the_workspace_replaces_the_session_directory(tmp_path: Path) -> None:
    working_dirs: list[str] = []
    sandbox = tmp_path / 'sandbox'
    sandbox.mkdir()

    class Probe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            working_dirs.append(await ctx.workspace.working_dir())

    class SandboxGroup(CombinedCapability[None]):
        # The group supplies the workspace itself, not through any of its members.
        def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
            return LocalWorkspaceBackend(sandbox)

    session = Session(
        Agent(TestModel(custom_output_text='answer'), deps_type=type(None)),
        deps=None,
        workspace=tmp_path,
        plugins=[SandboxGroup([Probe()])],
    )
    await session.prompt('go')
    assert working_dirs == [str(sandbox.resolve())]


@pytest.mark.parametrize('deny', [False, True])
async def test_stock_agent_delegates_with_plugin_tools_instructions_and_guardrails(tmp_path: Path, deny: bool) -> None:
    hooks = Hooks[None]()
    tools = Capability[None](instructions='Follow the plugin guardrail.')
    executed: list[str] = []
    guarded: list[str] = []
    runs: list[tuple[str | None, str | None, str]] = []

    @tools.tool_plain
    def plugin_tool() -> str:
        executed.append('plugin_tool')
        return 'plugin result'

    bindings: list[RunContext[None]] = []

    def dynamic(ctx: RunContext[None]) -> Capability[None]:
        bindings.append(ctx)
        return Capability(instructions='Dynamic plugin instructions.')

    @hooks.on.before_run
    async def record(ctx: RunContext[None]) -> None:
        runs.append((ctx.run_id, ctx.conversation_id, await ctx.workspace.working_dir()))

    @hooks.on.before_tool_execute
    async def guard(
        ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        guarded.append(call.tool_name)
        if deny and call.tool_name == 'plugin_tool':
            raise ModelRetry('Denied by plugin')
        return args

    (tmp_path / 'note.txt').write_text('workspace content')
    observed: list[AgentInfo] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        observed.append(info)
        assert 'Follow the plugin guardrail.' in (info.instructions or '')
        assert (info.instructions or '').count('Dynamic plugin instructions.') == 1
        assert {'delegate_task', 'plugin_tool', 'read_file'} <= {tool.name for tool in info.function_tools}
        # The child reads its task as the delegating agent's message.
        [prompt] = sent_texts(messages[:1])
        if len(messages) == 1:
            if prompt == 'parent task':
                return ModelResponse(
                    parts=[ToolCallPart('delegate_task', {'agent_name': 'self', 'task': 'child task'})]
                )
            assert prompt == 'child task'
            return ModelResponse(
                parts=[ToolCallPart('plugin_tool', {}), ToolCallPart('read_file', {'path': 'note.txt'})]
            )
        if prompt == 'child task':
            returns = [
                part
                for message in messages
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, ToolReturnPart)
            ]
            assert any('workspace content' in str(part.content) for part in returns)
            assert any(('Denied by plugin' if deny else 'plugin result') in str(part.content) for part in returns)
        return ModelResponse(parts=[TextPart('done')])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        for index, part in enumerate(respond(messages, info).parts):
            if isinstance(part, TextPart):
                yield part.content
            else:
                assert isinstance(part, ToolCallPart)
                yield {index: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}

    model = FunctionModel(respond, stream_function=stream)
    agent = create_stock_agent(model)
    session = Session(
        agent,
        deps=None,
        workspace=tmp_path,
        conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
        plugins=[Coder(repo_context=False), tools, dynamic, hooks, LocalWorkspace(tmp_path)],
    )
    persistence = PluginHost[None](
        name='persistence', console=Console(file=StringIO()), settings={}, conversation=session
    )
    session.plugins = [*session.plugins, *load_plugin(PersistencePlugin, persistence).capabilities]
    assert (await session.prompt('parent task')).output == 'done'
    assert executed == ([] if deny else ['plugin_tool'])
    assert sorted(guarded) == ['delegate_task', 'plugin_tool', 'read_file']
    assert len(observed) == 4
    assert len(runs) == 2
    assert len(bindings) == 2
    assert bindings[0] is not bindings[1]
    assert runs[0][0] != runs[1][0]
    assert runs[0][1] == session.summary.id
    assert runs[1][1] != session.summary.id
    assert {workspace for _, _, workspace in runs} == {str(tmp_path.resolve())}
    assert session.step_store is not None and session.summary.run_id is not None
    snapshot = await session.step_store.latest_snapshot(run_id=session.summary.run_id)
    assert snapshot is not None
    assert snapshot.messages == session.messages
    assert all(
        part.content != 'child task'
        for message in session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    )
    assert agent is not session.agent


@pytest.mark.moves_cache_prefix(
    reason='a changed plugin snapshot rebuilds the agent with other tools and instructions, which the test exercises'
)
async def test_stock_agent_rebuilds_only_when_plugin_snapshot_changes(tmp_path: Path) -> None:
    model = TestModel(call_tools=[], custom_output_text='answer')
    agent = create_stock_agent(model)
    session = Session(agent, deps=None, workspace=tmp_path)
    await session.prompt('no plugins')
    assert session.agent is agent
    coder = Coder[None](repo_context=False)
    session.plugins = [coder]
    await session.prompt('enabled')
    bound = session.agent
    assert bound is not agent
    # Logfire Agent Control addresses an agent by its name, so a rebuild keeps it.
    assert agent.name == bound.name == 'pax'
    assert model.last_model_request_parameters is not None
    assert 'delegate_task' in {tool.name for tool in model.last_model_request_parameters.function_tools}
    session.plugins = [coder]
    await session.prompt('unchanged')
    assert session.agent is bound
    session.plugins = [Coder(repo_context=False, sub_agents=False)]
    await session.prompt('reconfigured')
    assert session.agent is not bound
    assert 'delegate_task' not in {tool.name for tool in model.last_model_request_parameters.function_tools}
    session.plugins = []
    await session.prompt('disabled')
    assert {tool.name for tool in model.last_model_request_parameters.declared_function_tools} == {'load_capability'}
    assert session.summary.id
    assert (
        sum(
            isinstance(part, UserPromptPart)
            for message in session.messages
            if isinstance(message, ModelRequest)
            for part in message.parts
        )
        == 5
    )
    await agent.run('original remains unchanged')
    assert {tool.name for tool in model.last_model_request_parameters.declared_function_tools} == {'load_capability'}


@pytest.mark.parametrize('base_clai_agent', [False, True])
async def test_supplied_agent_is_not_rebuilt_for_plugins(tmp_path: Path, base_clai_agent: bool) -> None:
    model = TestModel(call_tools=[])
    agent = create_agent('test') if base_clai_agent else Agent(model, deps_type=type(None))
    session = Session(agent, deps=None, workspace=tmp_path, plugins=[Coder(repo_context=False, sub_agents=False)])
    with agent.override(model=model):
        await session.prompt('custom')
    assert session.agent is agent
    session.plugins = [Coder(repo_context=False)]
    with pytest.raises(UserError, match='bound to the `Agent`'):
        await session.prompt('delegation still requires agent-bound capabilities')
    assert session.agent is agent


async def test_running_stock_sessions_keep_independent_plugin_snapshots(tmp_path: Path) -> None:
    entered, release = anyio.Event(), anyio.Event()
    seen: dict[str, str] = {}

    class Hold(Capability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            entered.set()
            await release.wait()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        [request] = messages
        assert isinstance(request, ModelRequest)
        [prompt] = request.parts
        assert isinstance(prompt, UserPromptPart) and isinstance(prompt.content, str)
        seen[prompt.content] = info.instructions or ''
        yield 'done'

    template = create_stock_agent(FunctionModel(stream_function=stream))
    old = Session(template, deps=None, workspace=tmp_path, plugins=[Hold(instructions='OLD_SNAPSHOT_MARKER')])
    new = Session(template, deps=None, workspace=tmp_path, plugins=[Capability(instructions='NEW_SNAPSHOT_MARKER')])
    with anyio.fail_after(10):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(old.prompt, 'old')
            await entered.wait()
            await new.prompt('new')
            assert old.agent is not new.agent
            release.set()
    assert 'OLD_SNAPSHOT_MARKER' in seen['old'] and 'NEW_SNAPSHOT_MARKER' not in seen['old']
    assert 'NEW_SNAPSHOT_MARKER' in seen['new'] and 'OLD_SNAPSHOT_MARKER' not in seen['new']


def test_stock_coder_enables_delegation() -> None:
    assert next(plugin for plugin in STOCK_PLUGINS if plugin.id == 'coder').settings['sub_agents'] is True
    assert next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'coder').settings['sub_agents'] is False


async def test_sessions_listing_backfill_names_parameter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`Sessions.listing()` queues untitled entries for naming by default and skips backfill with `backfill_names=False`."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    await store.save(
        summary=ConversationSummary(id='conv-untitled', workspace=str(tmp_path), title_source='fallback'),
        messages=[ModelRequest.user_text_prompt('hi'), ModelResponse(parts=[TextPart('hello')])],
    )
    session = Session[None, str](
        Agent(TestModel(), deps_type=type(None)),
        deps=None,
        conversations=store,
        workspace=tmp_path,
    )
    sessions = Sessions(
        session=session,
        store=store,
        context=CommandContext(
            settings=Settings(session_namer=True),
            store=SettingsStore(tmp_path / 'config.db'),
            apply_setting=lambda _key, _settings: None,
        ),
    )
    try:
        backfill_calls: list[int] = []

        def spy_backfill(entries: Sequence[ConversationSummary], *, client: object) -> None:
            backfill_calls.append(len(entries))

        monkeypatch.setattr(sessions.namer, 'backfill', spy_backfill)

        assert len(await sessions.listing(archived=None, backfill_names=False)) == 1
        assert backfill_calls == []
        assert len(await sessions.listing(archived=None)) == 1
        assert backfill_calls == [1]
    finally:
        sessions.close()


async def test_session_fork_at_earlier_point_keeps_original_and_diverges_independently(tmp_path: Path) -> None:
    explicit_id = '1c5f6a2e-9d0b-4c8e-a132-7b4d9e8f0a12'
    session = saved_session(tmp_path)
    store = session.conversations
    assert store is not None
    assert session.repl_states is not None

    changes: list[ConversationChanged] = []
    deletes: list[ConversationDeleted] = []
    replayed = 0

    async def on_change(event: ConversationChanged) -> None:
        changes.append(event)

    async def on_delete(event: ConversationDeleted) -> None:
        deletes.append(event)

    async def on_resumed() -> None:
        nonlocal replayed
        replayed += 1

    session.on_change = on_change
    session.on_delete = on_delete
    session.on_resumed = on_resumed

    await session.prompt('turn 1')
    await session.prompt('turn 2')
    await session.prompt('turn 3')
    original_id = session.conversation_id
    original_messages = session.messages
    assert len(original_messages) == 6
    original_repl = session.repl_states.path(original_id)
    assert original_repl is not None
    original_repl.parent.mkdir(parents=True, exist_ok=True)
    original_repl.write_bytes(b'repl-after-turn-3')

    # Fork at turn 1 (first 2 messages): switches into new session, replays kept history, skips stale REPL copy.
    forked = await session.fork(message_count=2, title_suffix=' (fork)')
    assert forked.id != original_id
    assert forked.title == 'turn 1 (fork)'
    assert forked.forked_from is None
    assert session.conversation_id == forked.id
    assert session.messages == original_messages[:2]
    assert replayed == 1
    assert changes[-1] == ConversationChanged(conversation_id=forked.id, title='turn 1 (fork)')
    forked_repl = session.repl_states.path(forked.id)
    assert forked_repl is not None and not forked_repl.exists()

    # Continuing in the fork adds messages only to the fork; original stays intact and resumable.
    await session.prompt('branch B turn 2')
    assert len(session.messages) == 4
    original_saved = await store.get(conversation_id=original_id)
    fork_saved = await store.get(conversation_id=forked.id)
    assert original_saved.messages == original_messages
    assert fork_saved.messages[:2] == original_messages[:2]
    assert len(fork_saved.messages) == 4

    # Resuming the original restores all 3 original turns, and resuming the fork restores the branch.
    restored = saved_session(tmp_path)
    await restored.resume(original_id)
    assert restored.messages == original_messages
    await restored.resume(forked.id)
    assert restored.messages == fork_saved.messages

    # Full-history fork copies REPL state, keeps live transcript (does not replay), and supports explicit ID.
    forked_repl.write_bytes(b'branch-b-repl')
    full_fork = await session.fork(explicit_id, title_suffix=' (fork)')
    assert full_fork.id == explicit_id
    assert full_fork.title == forked.title
    assert not full_fork.title.endswith(' (fork) (fork)')
    assert session.messages == fork_saved.messages
    explicit_repl = session.repl_states.path(explicit_id)
    assert explicit_repl is not None and explicit_repl.read_bytes() == b'branch-b-repl'
    assert replayed == 1
    assert deletes == [ConversationDeleted(conversation_id=explicit_id, reason='reused', directory=tmp_path.resolve())]

    # Out-of-range message counts fail fast; forks with `repl_states = None` and no `on_resumed` work.
    with pytest.raises(ValueError, match='out of range'):
        await session.fork(message_count=-1)
    with pytest.raises(ValueError, match='out of range'):
        await session.fork(message_count=99)
    session.repl_states = None
    session.on_resumed = None
    quiet_fork = await session.fork(message_count=2)
    assert quiet_fork.id != explicit_id
    assert (await session.fork()).id != quiet_fork.id
    assert len(session.messages) == 2
    assert replayed == 1


async def test_a_session_without_saved_conversations_runs_plainly() -> None:
    """The profile's context window, and a plain prompt."""
    windows: list[int] = []
    session = Session(Agent(TestModel(profile=ModelProfile(context_window=1234))), deps=None)
    session.on_context_window = windows.append
    result = await session.prompt('hi')
    assert set(windows) == {1234}
    assert result.output == 'success (no tool calls)'
    assert [type(message) for message in session.messages] == [ModelRequest, ModelResponse]


async def test_the_selection_fallback_leaves_models_off_the_selection_alone() -> None:
    fallback = SelectionFallback[None]('test')
    assert fallback.get_model() is None
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    request_context = ModelRequestContext(
        model=WrapperModel(TestModel()),
        messages=[],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )
    assert await fallback.prepare_model_request(ctx, request_context) is request_context
    response = ModelResponse(parts=[])
    assert await fallback.after_model_request(ctx, request_context=request_context, response=response) is response


def test_a_conversation_workspace_runs_shell_lines_locally_by_default() -> None:
    class Sometimes(ConversationWorkspace[None]):
        def supplies(self, messages: Sequence[ModelMessage]) -> bool:
            raise NotImplementedError

    assert Sometimes().shell_line_workspace([]) is None


async def test_sessions_of_a_session_without_a_repl_fork_and_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    for conversation in ('older', 'saved'):
        await store.save(
            summary=ConversationSummary(id=conversation, workspace=str(tmp_path)),
            messages=[ModelRequest.user_text_prompt('hi'), ModelResponse(parts=[TextPart('hello')])],
        )
    session = Session[None, str](Agent(TestModel(), deps_type=type(None)), deps=None, workspace=tmp_path)
    sessions = Sessions(
        session=session,
        store=store,
        context=CommandContext(
            settings=Settings(), store=SettingsStore(tmp_path / 'config.db'), apply_setting=lambda _key, _settings: None
        ),
    )
    try:
        assert session.repl_states is None
        copy = await sessions.fork('saved')
        rows = SqliteWriteDiffs(database=tmp_path / 'sessions.db', conversation_id=copy.id)
        await anyio.to_thread.run_sync(rows.replace, {'w1': ('a.py', '-a', False)})
        await sessions.delete(copy.id)
        assert await anyio.to_thread.run_sync(rows.load) == {}
        assert len(await sessions.listing(archived=None, backfill_names=False)) == 2
        # A conversation whose fork another live session shows is shown there rather than resumed here.

        async def show_live(conversation_id: str) -> str | None:
            return '' if conversation_id == 'fork' else None

        async def continuation(conversation_id: str) -> Continuation:
            return Continuation(conversation_id='fork')

        monkeypatch.setattr(sessions, 'show_live', show_live)
        monkeypatch.setattr(session, 'continuation', continuation)
        assert await sessions.resume('saved') == ''
    finally:
        sessions.close()


async def test_unsaved_session_retains_write_diffs_on_replace_and_clear_resets_them() -> None:
    """`replace_messages` keeps only the diffs whose call survives, and `clear` resets the recorder.

    Not a VCR test: local session and SQLite state, with no provider request to record.
    """
    write = ModelRequest(parts=[ToolReturnPart(tool_name='write_file', tool_call_id='w1', content='ok')])
    session = Session(Agent(TestModel()), deps=None, message_history=[write])
    session.track_write_diffs({'w1': ('a.py', '-a', False), 'gone': ('b.py', '-b', False)})
    assert session.write_diff_entries() == {'w1': ('a.py', '-a', False)}
    summary = ModelRequest(parts=[UserPromptPart('summary')])
    session.replace_messages([summary, write])
    assert session.write_diff_entries() == {'w1': ('a.py', '-a', False)}
    session.replace_messages([summary])
    assert session.write_diff_entries() == {}
    assert session.write_diffs is not None
    session.write_diffs.seed_committed({'w2': ('c.py', '-c', False)})
    await session.clear(notify=False)
    assert session.write_diff_entries() == {}
    assert session.messages == []


async def test_unsaved_clear_with_id_skips_write_diff_store() -> None:
    """Clearing an unsaved session under an explicit ID has no side store to delete.

    Not a VCR test: local session and SQLite state, with no provider request to record.
    """
    session = Session(Agent(TestModel()), deps=None, message_history=[ModelRequest(parts=[UserPromptPart('hi')])])
    session.track_write_diffs()
    await session.clear('fresh-id', notify=False)
    assert session.summary.id == 'fresh-id'
    assert session.write_diff_entries() == {}


async def test_fork_without_write_diff_recorder_skips_store_copy(tmp_path: Path) -> None:
    """A saved session with no recorder forks without copying any side-store rows.

    Not a VCR test: local session and SQLite state, with no provider request to record.
    """
    session = saved_session(tmp_path)
    await session.prompt('first')
    assert session.write_diffs is None
    source = session.summary.id
    rows = SqliteWriteDiffs(database=tmp_path / 'sessions.db', conversation_id=source)
    await anyio.to_thread.run_sync(rows.replace, {'w1': ('a.py', '-a', False)})
    forked = await session.fork(message_count=None, notify=False)
    assert forked.id != source
    store = SqliteWriteDiffs(database=tmp_path / 'sessions.db', conversation_id=forked.id)
    assert await anyio.to_thread.run_sync(store.load) == {}


async def test_clear_to_a_saved_id_deletes_its_write_diffs(tmp_path: Path) -> None:
    """Clearing to an explicit ID drops any write diffs a deleted conversation left under it.

    Not a VCR test: local session and SQLite state, with no provider request to record.
    """
    session = saved_session(tmp_path)
    session.track_write_diffs()
    stale = SqliteWriteDiffs(database=tmp_path / 'sessions.db', conversation_id='fresh-id')
    await anyio.to_thread.run_sync(stale.replace, {'w1': ('a.py', '-a', False)})
    await session.clear('fresh-id', notify=False)
    assert await anyio.to_thread.run_sync(stale.load) == {}
    assert session.write_diff_entries() == {}


async def test_busy_resume_fork_copies_the_write_diffs_still_in_its_history(tmp_path: Path) -> None:
    """Resuming a busy session as a fork copies the source's write diffs whose calls the fork keeps.

    Not a VCR test: local session and SQLite state, with no provider request to record.
    """
    write = ModelRequest(parts=[ToolReturnPart(tool_name='write_file', tool_call_id='w1', content='ok')])
    first = saved_session(tmp_path)
    assert first.conversations is not None
    head = await first.conversations.save(
        summary=replace(first.summary, outcome='running', owner_pid=os.getpid()), messages=[write]
    )
    database = tmp_path / 'sessions.db'
    source = SqliteWriteDiffs(database=database, conversation_id=head.id)
    await anyio.to_thread.run_sync(source.replace, {'w1': ('a.py', '-a', False), 'gone': ('b.py', '-b', False)})
    second = saved_session(tmp_path)
    second.track_write_diffs()
    assert 'Resumed a fork of it instead' in await second.resume(head.id)
    assert second.summary.id != head.id
    assert second.write_diff_entries() == {'w1': ('a.py', '-a', False)}
    fork = SqliteWriteDiffs(database=database, conversation_id=second.summary.id)
    assert await anyio.to_thread.run_sync(fork.load) == {'w1': ('a.py', '-a', False)}


async def test_sessions_fork_copies_the_write_diffs_it_keeps(tmp_path: Path) -> None:
    """`Sessions.fork`, as the web UI's Fork uses it, copies the source's diffs whose calls the copy keeps.

    Not a VCR test: local session and SQLite state, with no provider request to record.
    """
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    write = ModelRequest(parts=[ToolReturnPart(tool_name='write_file', tool_call_id='w1', content='ok')])
    await store.save(summary=ConversationSummary(id='saved', workspace=str(tmp_path)), messages=[write])
    rows = SqliteWriteDiffs(database=tmp_path / 'sessions.db', conversation_id='saved')
    await anyio.to_thread.run_sync(rows.replace, {'w1': ('a.py', '-a', False), 'gone': ('b.py', '-b', False)})
    session = Session[None, str](Agent(TestModel(), deps_type=type(None)), deps=None, workspace=tmp_path)
    sessions = Sessions(
        session=session,
        store=store,
        context=CommandContext(
            settings=Settings(), store=SettingsStore(tmp_path / 'config.db'), apply_setting=lambda _key, _settings: None
        ),
    )
    try:
        copy = await sessions.fork('saved')
    finally:
        sessions.close()
    copied = SqliteWriteDiffs(database=tmp_path / 'sessions.db', conversation_id=copy.id)
    assert await anyio.to_thread.run_sync(copied.load) == {'w1': ('a.py', '-a', False)}


async def test_committing_a_shorter_history_drops_its_write_diffs_from_the_store(tmp_path: Path) -> None:
    """`commit_messages`, as compaction persists through it, keeps the diffs whose call survives and drops the rest.

    Not a VCR test: local session and SQLite state, with no provider request to record.
    """
    write = ModelRequest(parts=[ToolReturnPart(tool_name='write_file', tool_call_id='w1', content='ok')])
    summary = ModelRequest(parts=[UserPromptPart('summary')])
    session = saved_session(tmp_path)
    await session.commit_messages([write])
    session.track_write_diffs({'w1': ('a.py', '-a', False)})
    rows = SqliteWriteDiffs(database=tmp_path / 'sessions.db', conversation_id=session.summary.id)
    await session.commit_messages([summary, write])
    assert session.write_diff_entries() == {'w1': ('a.py', '-a', False)}
    assert await anyio.to_thread.run_sync(rows.load) == {'w1': ('a.py', '-a', False)}
    await session.commit_messages([summary])
    assert session.write_diff_entries() == {}
    assert await anyio.to_thread.run_sync(rows.load) == {}


async def test_fork_copies_the_write_diffs_its_history_keeps(tmp_path: Path) -> None:
    """`Session.fork`, as `/fork` and `--fork-session` use it, copies only the diffs whose calls the fork keeps.

    Not a VCR test: local session and SQLite state, with no provider request to record.
    """
    first = ModelRequest(parts=[ToolReturnPart(tool_name='write_file', tool_call_id='w1', content='ok')])
    second = ModelRequest(parts=[ToolReturnPart(tool_name='write_file', tool_call_id='w2', content='ok')])
    entries = {'w1': ('a.py', '-a', False), 'w2': ('b.py', '-b', False)}
    session = saved_session(tmp_path)
    await session.commit_messages([first, second])
    session.track_write_diffs(entries)
    await session.commit_messages([first, second])
    database = tmp_path / 'sessions.db'
    full = await session.fork(notify=False)
    assert session.write_diff_entries() == entries
    full_rows = SqliteWriteDiffs(database=database, conversation_id=full.id)
    assert await anyio.to_thread.run_sync(full_rows.load) == entries
    truncated = await session.fork(message_count=1, notify=False)
    assert session.write_diff_entries() == {'w1': ('a.py', '-a', False)}
    truncated_rows = SqliteWriteDiffs(database=database, conversation_id=truncated.id)
    assert await anyio.to_thread.run_sync(truncated_rows.load) == {'w1': ('a.py', '-a', False)}


async def test_deleting_a_conversation_deletes_its_delegated_tasks(tmp_path: Path) -> None:
    """Its tasks and their descendants leave the task directory, its index and the router; others' stay.

    Not a VCR test: local session, SQLite and task-directory state, with no provider request to record.
    """
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    for conversation in ('gone', 'kept'):
        await store.save(
            summary=ConversationSummary(id=conversation, workspace=str(tmp_path)),
            messages=[ModelRequest.user_text_prompt('hi'), ModelResponse(parts=[TextPart('hello')])],
        )
    directory = tmp_path / 'sessions.db.tasks'
    router = TaskRouter(directory=directory)
    session = Session[None, str](Agent(TestModel(), deps_type=type(None)), deps=None, workspace=tmp_path)
    view = Tasks(console=Console(file=StringIO()), conversation_id=lambda: session.conversation_id, router=router)
    parent, child, other = (
        DelegationTask(
            id=task_id, parent_id=parent_id, agent_name='worker', prompt='inspect', conversation_id=conversation
        )
        for task_id, parent_id, conversation in (
            ('a' * 32, None, 'gone'),
            ('b' * 32, 'a' * 32, 'gone'),
            ('c' * 32, None, 'kept'),
        )
    )
    sessions = Sessions(
        session=session,
        store=store,
        context=CommandContext(
            settings=Settings(), store=SettingsStore(tmp_path / 'config.db'), apply_setting=lambda _key, _settings: None
        ),
        tasks=router,
    )
    try:
        async with router.opened(view=view) as owner:
            for record in (parent, child, other):
                record.status, record.outcome = 'finished', 'ok'
                await owner.restore(record)
                router.progress[record.id] = Status(activity='done')
                router.partial[record.id] = 'streamed'
                router.partial_truncated.add(record.id)
                router.started[record.id] = view
            await sessions.delete('gone')
            assert list(owner.records) == list(router.progress) == list(router.partial) == [other.id]
            assert router.partial_truncated == set(router.started) == {other.id}
        assert sorted(path.name for path in directory.glob('*.json')) == [f'{other.id}.json']
        assert list(json.loads((directory / '.index').read_bytes())['tasks']) == [other.id]
        async with router.opened(view=view) as reopened:
            assert list(reopened.records) == [other.id]
    finally:
        sessions.close()


async def _killed_session(tmp_path: Path, damage: Damage) -> str:
    """A session left `running` whose step snapshot can no longer be read; returns its ID."""
    first = saved_session(tmp_path)
    await first.prompt('keep the files')
    store, steps = first.conversations, first.step_store
    assert store is not None and steps is not None
    head = await store.save(
        summary=replace(first.summary, outcome='running', run_id='killed', owner_pid=None), messages=first.messages
    )
    await steps.save_snapshot(
        ContinuableSnapshot(run_id='killed', step_index=2, messages=first.messages, conversation_id=head.id)
    )
    damage_step_messages(tmp_path / 'sessions.db', damage)
    return head.id


@pytest.mark.parametrize('damage', DAMAGES)
async def test_a_killed_session_with_unreadable_steps_resumes_from_the_saved_conversation(
    tmp_path: Path, damage: Damage
) -> None:
    conversation_id = await _killed_session(tmp_path, damage)
    second = saved_session(tmp_path)

    notice = await second.resume(conversation_id)

    assert 'Its saved steps could not be read, so it continues from the saved conversation.' in notice
    assert 'keep the files' in str(second.messages)
    await second.prompt('continue')


@pytest.mark.parametrize('damage', DAMAGES)
async def test_the_browser_previews_a_session_with_unreadable_steps(
    tmp_path: Path, damage: Damage, monkeypatch: pytest.MonkeyPatch
) -> None:
    conversation_id = await _killed_session(tmp_path, damage)
    session = saved_session(tmp_path)
    store = session.conversations
    assert store is not None
    sessions = Sessions(
        session=session,
        store=store,
        context=CommandContext(
            settings=Settings(), store=SettingsStore(tmp_path / 'config.db'), apply_setting=lambda _key, _settings: None
        ),
    )
    previews: list[str] = []

    def inspect_preview(browser: SessionBrowser) -> str:
        previews.append(browser.preview(conversation_id))
        return ''

    monkeypatch.setattr(SessionBrowser, 'run', inspect_preview)
    try:
        assert await sessions.command([]) == ''
    finally:
        sessions.close()

    assert 'Unknown effects: none recorded' in previews[0]
    assert 'keep the files' in previews[0]
