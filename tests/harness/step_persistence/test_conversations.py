"""Conversation content and decorative metadata have independent concurrency boundaries."""

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import pytest

import pydantic_ai_harness.step_persistence.conversations as conversations_module
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai_harness import HarnessDeprecationWarning
from pydantic_ai_harness.media import MediaStore
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    EventKind,
    RunRecord,
    SqliteStepStore,
    StepEvent,
    ToolEffectRecord,
)
from pydantic_ai_harness.step_persistence.conversations import (
    ConversationSummary,
    SessionConflict,
    SqliteSessionStore,
    conversation_text,
    ensure_inactive,
    ensure_posix_inactive,
)
from tests.harness.step_persistence._histories import (
    assert_record_less_tool_files_loaded,
    record_less_json,
    tool_files_history,
)


async def test_roundtrip_search_paging_and_media(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('repair renderer')]),
        ModelResponse(parts=[TextPart('result ' * 12000)]),
        ModelRequest(parts=[UserPromptPart([BinaryContent(data=b'\xff' * 70000, media_type='image/png')])]),
    ]
    first = await store.save(summary=ConversationSummary(workspace='/a', title='Renderer'), messages=messages)
    second = await store.save(summary=ConversationSummary(workspace='/b', title='Other'), messages=[])
    reopened = SqliteSessionStore(database=store.database)
    loaded = await reopened.get(conversation_id=first.id)
    assert ModelMessagesTypeAdapter.dump_json(loaded.messages) == ModelMessagesTypeAdapter.dump_json(messages)
    assert loaded.summary.revision == 1
    assert loaded.summary.message_count == 3
    assert [e.id for e in await reopened.listing(limit=1)] == [second.id]
    assert [e.id for e in await reopened.listing(limit=1, offset=1)] == [first.id]
    assert [e.id for e in await reopened.listing(query='REPAIR')] == [first.id]
    assert await reopened.listing(query='not present') == []
    assert conversation_text(messages).startswith('user: repair renderer')
    with closing(sqlite3.connect(store.database)) as conn:
        assert conn.execute('SELECT count(*) FROM media').fetchone()[0] >= 2


async def test_listing_newest_first_reads_an_index_not_every_transcript(tmp_path: Path) -> None:
    """A database from before the index gains it, so listing never orders by reading every saved transcript."""
    database = tmp_path / 'sessions.db'
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute(
            'CREATE TABLE conversations (id TEXT PRIMARY KEY, revision INTEGER NOT NULL, metadata TEXT NOT NULL, '
            'messages TEXT NOT NULL, search_text TEXT NOT NULL, updated_at TEXT NOT NULL)'
        )
    store = SqliteSessionStore(database=database)
    first = await store.save(summary=ConversationSummary(workspace='/a', title='First'), messages=[])
    second = await store.save(summary=ConversationSummary(workspace='/a', title='Second'), messages=[])
    assert [e.id for e in await store.listing()] == [second.id, first.id]
    assert [e.id for e in await store.listing(query='first')] == [first.id]
    with closing(sqlite3.connect(database)) as conn:
        # The query `listing(archived=False)` runs.
        plan = conn.execute(
            'EXPLAIN QUERY PLAN SELECT metadata FROM conversations '
            "WHERE (? IS NULL OR (json_extract(metadata, '$.archived_at') IS NOT NULL) = ?) "
            'ORDER BY updated_at DESC, id LIMIT ? OFFSET ?',
            (False, False, 200, 0),
        ).fetchall()
    # SQLite versions word the plan differently; a temporary B-tree would mean sorting every row.
    steps = ' '.join(row[-1] for row in plan)
    assert 'USING INDEX conversations_updated_at' in steps
    assert 'TEMP B-TREE' not in steps


async def test_a_conversation_saved_without_tool_file_records_loads_by_the_default_rules(tmp_path: Path) -> None:
    """A conversation saved before tool results recorded their files loads them as any record-less history does."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    saved = await store.save(summary=ConversationSummary(workspace='/a'), messages=tool_files_history())
    with closing(sqlite3.connect(store.database)) as conn, conn:
        conn.execute(
            'UPDATE conversations SET messages = ? WHERE id = ?', (record_less_json(tool_files_history()), saved.id)
        )
    assert_record_less_tool_files_loaded((await store.get(conversation_id=saved.id)).messages)


async def test_content_and_naming_compare_and_swap(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    source = ConversationSummary(workspace='/a', title='Fallback')
    first = await store.save(summary=source, messages=[])
    assert await store.name(source=first, title='Generated', tags=('sqlite',), tokens=12)
    # Content writes preserve a concurrent metadata-only update.
    second = await store.save(summary=first, messages=[ModelRequest(parts=[UserPromptPart('new')])])
    assert second.title == 'Generated'
    assert second.naming_tokens == 12
    assert second.naming_version == 1
    assert not await store.name(source=first, title='Stale')
    with pytest.raises(SessionConflict, match='another process'):
        await store.save(summary=first, messages=[])
    assert await store.name(source=second, title='Mine', manual=True)
    current = (await store.get(conversation_id=first.id)).summary
    assert current.updated_at == second.updated_at
    assert current.revision == second.revision
    assert not await store.name(source=current, title='Overwrite manual')
    assert not await store.name(source=second, title='Older manual', manual=True)
    assert await store.name(source=current, title='Mine again', manual=True)
    await store.delete(source=current)
    assert not await store.name(source=current, title='Resurrect', manual=True)
    with pytest.raises(LookupError, match='No saved session'):
        await store.get(conversation_id=first.id)
    with pytest.raises(SessionConflict, match='deleted'):
        await store.save(summary=current, messages=[])
    with pytest.raises(SessionConflict):
        await store.delete(source=current)


async def test_archiving_is_metadata_that_listing_filters(tmp_path: Path) -> None:
    """Archiving keeps messages, revision, and activity time, and is reversible; new content lists it again."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    kept = await store.save(summary=ConversationSummary(workspace='/a', title='Kept'), messages=[])
    old = await store.save(
        summary=ConversationSummary(workspace='/a', title='Old'),
        messages=[ModelRequest(parts=[UserPromptPart('old work')])],
    )
    archived = await store.set_archived(conversation_id=old.id, archived=True)
    assert archived.archived_at is not None
    assert replace(archived, archived_at=None) == old
    assert (await store.set_archived(conversation_id=old.id, archived=True)) == archived, 'the first time is kept'
    assert len((await store.get(conversation_id=old.id)).messages) == 1
    assert [e.id for e in await store.listing(archived=False)] == [kept.id]
    assert [e.id for e in await store.listing(archived=True)] == [old.id]
    assert [e.id for e in await store.listing()] == [old.id, kept.id]
    assert [e.id for e in await store.listing(query='old work', archived=True)] == [old.id]
    restored = await store.set_archived(conversation_id=old.id, archived=False)
    assert restored == old
    assert [e.id for e in await store.listing(archived=False)] == [old.id, kept.id]
    await store.set_archived(conversation_id=old.id, archived=True)
    # Saving new content, even from a summary read while it was archived, lists it again.
    saved = await store.save(summary=archived, messages=[])
    assert saved.archived_at is None
    assert [e.id for e in await store.listing(archived=False)] == [old.id, kept.id]
    with pytest.raises(LookupError, match='No saved session'):
        await store.set_archived(conversation_id='missing', archived=True)


async def test_metadata_saved_before_archiving_existed_is_not_archived(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    saved = await store.save(summary=ConversationSummary(workspace='/a'), messages=[])
    with closing(sqlite3.connect(store.database)) as conn, conn:
        conn.execute("UPDATE conversations SET metadata = json_remove(metadata, '$.archived_at')")
    assert [e.id for e in await store.listing(archived=False)] == [saved.id]
    assert await store.listing(archived=True) == []
    assert (await store.get(conversation_id=saved.id)).summary == saved


async def test_creation_time_survives_later_saves(tmp_path: Path) -> None:
    """`created_at` is set by the first save and kept by later ones, whatever summary they pass."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    first = await store.save(summary=ConversationSummary(workspace='/a'), messages=[])
    assert first.created_at == first.updated_at
    second = await store.save(summary=replace(first, created_at=None), messages=[])
    assert second.created_at == first.created_at
    assert second.updated_at > first.updated_at
    assert (await store.get(conversation_id=first.id)).summary.created_at == first.created_at


async def test_listing_pages_by_creation_when_asked(tmp_path: Path) -> None:
    """With `order_by='created_at'`, using an old conversation again leaves the first page as it was."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    old = await store.save(summary=ConversationSummary(workspace='/a', title='Old'), messages=[])
    legacy = await store.save(summary=ConversationSummary(workspace='/a', title='Legacy'), messages=[])
    new = await store.save(summary=ConversationSummary(workspace='/a', title='New'), messages=[])
    with closing(sqlite3.connect(store.database)) as conn, conn:
        conn.execute(
            "UPDATE conversations SET metadata = json_remove(metadata, '$.created_at') WHERE id = ?", (legacy.id,)
        )
    await store.save(summary=old, messages=[])
    assert [e.id for e in await store.listing()] == [old.id, new.id, legacy.id]
    assert [e.id for e in await store.listing(order_by='created_at')] == [new.id, legacy.id, old.id], (
        'one saved without a creation time sorts by its last activity'
    )
    assert [e.id for e in await store.listing(order_by='created_at', limit=1)] == [new.id]


async def test_metadata_saved_before_creation_time_existed_keeps_its_last_activity(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    saved = await store.save(summary=ConversationSummary(workspace='/a'), messages=[])
    with closing(sqlite3.connect(store.database)) as conn, conn:
        conn.execute("UPDATE conversations SET metadata = json_remove(metadata, '$.created_at')")
    [legacy] = await store.listing()
    assert legacy.created_at is None
    assert (await store.save(summary=legacy, messages=[])).created_at == saved.updated_at


async def test_a_fork_records_its_source_which_listing_filters_by(tmp_path: Path) -> None:
    """`forked_from` survives later saves, so an application can find a conversation's forks again."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    source = await store.save(summary=ConversationSummary(workspace='/a', title='Source'), messages=[])
    other = await store.save(summary=ConversationSummary(workspace='/a', title='Other'), messages=[])
    fork = await store.save(summary=ConversationSummary(workspace='/a', forked_from=source.id), messages=[])
    fork = await store.save(summary=fork, messages=[ModelRequest(parts=[UserPromptPart('more')])])
    assert fork.forked_from == source.id
    assert [e.id for e in await store.listing(forked_from=source.id)] == [fork.id]
    assert await store.listing(forked_from=other.id) == []
    assert [e.id for e in await store.listing()] == [fork.id, other.id, source.id]
    await store.set_archived(conversation_id=fork.id, archived=True)
    assert await store.listing(forked_from=source.id, archived=False) == []


async def test_stale_delete_does_not_erase_new_content(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    first = await store.save(summary=ConversationSummary(workspace='/a'), messages=[])
    second = await store.save(summary=first, messages=[])
    with pytest.raises(SessionConflict):
        await store.delete(source=first)
    assert (await store.get(conversation_id=first.id)).summary == second
    for limit, offset in [(0, 0), (1, -1)]:
        with pytest.raises(ValueError):
            await store.listing(limit=limit, offset=offset)


async def test_corrupt_history_is_not_an_empty_session(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    first = await store.save(summary=ConversationSummary(workspace='/a'), messages=[])
    with closing(sqlite3.connect(store.database)) as conn:
        conn.execute('UPDATE conversations SET messages=?', ('not json',))
        conn.commit()
    with pytest.raises(ValueError):
        await store.get(conversation_id=first.id)


def test_live_owner_is_not_a_recovery_point(monkeypatch: pytest.MonkeyPatch) -> None:
    running = ConversationSummary(workspace='/a', outcome='running', owner_pid=os.getpid())
    with pytest.raises(SessionConflict, match='busy'):
        ensure_inactive(running)
    ensure_inactive(replace(running, outcome='completed'))
    ensure_inactive(replace(running, owner_pid=None))

    def gone(pid: int, signal: int) -> None:
        raise ProcessLookupError

    monkeypatch.setattr(os, 'kill', gone)
    ensure_inactive(running)
    ensure_posix_inactive(pid=123)

    def denied(pid: int, signal: int) -> None:
        raise PermissionError

    monkeypatch.setattr(os, 'kill', denied)
    with pytest.raises(SessionConflict):
        ensure_inactive(running)
    with pytest.raises(SessionConflict, match='busy in process 123'):
        ensure_posix_inactive(pid=123)


@pytest.mark.skipif(sys.platform != 'linux', reason='Process start times come from Linux `/proc`.')
def test_a_pid_reused_since_the_save_is_not_busy() -> None:
    """A turn saved before its recorded PID's process started belongs to a process that has gone."""
    running = ConversationSummary(
        workspace='/a', outcome='running', owner_pid=os.getpid(), updated_at=datetime.now(UTC)
    )
    with pytest.raises(SessionConflict, match='busy'):
        ensure_inactive(running)
    # No test process has run for a day, so this PID belongs to another process than the one that saved.
    ensure_inactive(replace(running, updated_at=datetime.now(UTC) - timedelta(days=1)))
    # A naive time is taken as UTC.
    ensure_inactive(replace(running, updated_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(days=1)))
    with pytest.raises(SessionConflict, match='busy'):
        ensure_inactive(replace(running, updated_at=datetime.now(UTC).replace(tzinfo=None)))
    # A PID no process has, so it has no start time and is not busy.
    ensure_inactive(replace(running, owner_pid=2**22 + 12345))


async def test_delete_removes_run_data_but_not_other_conversations(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    first = await store.save(summary=ConversationSummary(workspace='/a'), messages=[])
    second = await store.save(summary=ConversationSummary(workspace='/a'), messages=[])
    steps = SqliteStepStore(database=store.database)
    shared_instructions = 'Shared system instructions. ' * 100
    unique_instructions = 'First conversation only instructions. ' * 100
    shared = ModelRequest(parts=[UserPromptPart('shared instructions')], instructions=shared_instructions)
    histories: dict[str, list[ModelMessage]] = {}
    for record in (first, second):
        extra = (
            [ModelRequest(parts=[UserPromptPart('only first')], instructions=unique_instructions)]
            if record.id == first.id
            else []
        )
        histories[record.id] = [shared, *extra, ModelResponse(parts=[TextPart(f'only in {record.id}')])]
        await steps.register_run(RunRecord(run_id=record.id, conversation_id=record.id))
        await steps.append_event(StepEvent(run_id=record.id, kind='run_started', step_index=0))
        await steps.save_snapshot(ContinuableSnapshot(run_id=record.id, step_index=0, messages=histories[record.id]))
    await store.delete(source=first)
    assert await steps.get_run(run_id=first.id) is None
    assert await steps.latest_snapshot(run_id=first.id) is None
    assert await steps.list_events(run_id=first.id) == []
    kept = await steps.latest_snapshot(run_id=second.id)
    assert kept is not None
    assert kept.messages == histories[second.id]
    # The deleted conversation's messages and unique instructions go with it; shared ones stay for the other.
    with closing(sqlite3.connect(store.database)) as conn:
        stored = [row[0] for row in conn.execute('SELECT message FROM snapshot_messages')]
        stored_insts = [row[0] for row in conn.execute('SELECT instructions FROM snapshot_instructions')]
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert len(stored) == 2
    assert not any(f'only in {first.id}' in message for message in stored)
    assert len(stored_insts) == 1
    assert 'First conversation only' not in stored_insts[0]
    assert 'media' not in tables
    assert len(await store.listing()) == 1
    # Deleting the last conversation referencing the shared instructions removes them too.
    await store.delete(source=second)
    with closing(sqlite3.connect(store.database)) as conn:
        assert conn.execute('SELECT COUNT(*) FROM snapshot_instructions').fetchone()[0] == 0
        assert conn.execute('SELECT COUNT(*) FROM snapshot_message_instructions').fetchone()[0] == 0


async def test_delete_removes_delegated_runs(tmp_path: Path) -> None:
    """Delegated runs are saved under their task's ID, linked to the conversation only through `parent_run_id`.

    Not a VCR test: local SQLite state, with no model request.
    """
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    gone = await store.save(summary=ConversationSummary(workspace='/a'), messages=[])
    kept = await store.save(summary=ConversationSummary(workspace='/a'), messages=[])
    steps = SqliteStepStore(database=store.database)
    for run_id, conversation_id, parent_run_id in (
        ('top', gone.id, None),
        ('child', 'task-1', 'top'),
        ('grandchild', 'task-2', 'child'),
        ('unnamed-child', None, 'top'),
        ('other', kept.id, None),
        ('other-child', 'task-3', 'other'),
        ('kept-below-gone', kept.id, 'child'),
    ):
        await steps.register_run(RunRecord(run_id=run_id, conversation_id=conversation_id, parent_run_id=parent_run_id))
        await steps.append_event(StepEvent(run_id=run_id, kind='run_started', step_index=0))
    await store.delete(source=gone)
    assert sorted(run.run_id for run in await steps.list_runs()) == ['kept-below-gone', 'other', 'other-child']
    assert await steps.list_events(run_id='grandchild') == []
    assert await steps.list_events(run_id='unnamed-child') == []


async def test_prune_runs_deletes_finished_runs_before_the_cutoff(tmp_path: Path) -> None:
    """Runs a head may recover from, or with a kept run below them, stay; offsets compare as instants, naive as UTC.

    Not a VCR test: local SQLite state, with no model request.
    """
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    assert await store.prune_runs(finished_before=datetime.now(UTC)) == 0
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('hi')]),
        ModelResponse(parts=[TextPart('hello')]),
    ]
    # A completed head's run is pruned; the head stays.
    head = await store.save(
        summary=ConversationSummary(workspace='/a', outcome='completed', run_id='old-done'), messages=messages
    )
    outcomes: tuple[Literal['running', 'failed', 'cancelled'], ...] = ('running', 'failed', 'cancelled')
    for outcome in outcomes:
        await store.save(
            summary=ConversationSummary(workspace='/a', outcome=outcome, run_id=f'recover-{outcome}'), messages=[]
        )
    steps = SqliteStepStore(database=store.database)
    now = datetime.now(UTC)
    cutoff = now - timedelta(days=30)
    old = now - timedelta(days=40)
    # Its local time reads later than the cutoff's UTC text, but it finished before it.
    offset = (cutoff - timedelta(hours=6)).astimezone(timezone(timedelta(hours=14)))
    ends: tuple[tuple[str, str | None, EventKind | None, datetime], ...] = (
        ('old-done', None, 'run_completed', old),
        ('old-failed', None, 'run_failed', old),
        ('old-child', 'old-done', 'run_completed', old),
        ('old-offset', None, 'run_completed', offset),
        ('old-naive', None, 'run_completed', old.replace(tzinfo=None)),
        ('old-running', None, None, old),
        ('new-done', None, 'run_completed', now),
        *((f'recover-{outcome}', None, 'run_failed', old) for outcome in outcomes),
        ('old-grandparent', None, 'run_completed', old),
        ('old-parent', 'old-grandparent', 'run_completed', old),
        ('new-child', 'old-parent', 'run_completed', now),
    )
    for run_id, parent, end, at in ends:
        await steps.register_run(RunRecord(run_id=run_id, conversation_id=head.id, parent_run_id=parent))
        await steps.append_event(StepEvent(run_id=run_id, kind='run_started', step_index=0, timestamp=at))
        history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(f'only in {run_id}')])]
        await steps.save_snapshot(
            ContinuableSnapshot(run_id=run_id, step_index=0, messages=history, idempotency_key='step-0')
        )
        await steps.record_tool_effect(
            ToolEffectRecord(tool_call_id='call', tool_name='shell', run_id=run_id, status='completed')
        )
        if end is not None:
            await steps.append_event(StepEvent(run_id=run_id, kind=end, step_index=1, timestamp=at))
    # A naive cutoff, like a naive event time, is UTC.
    assert await store.prune_runs(finished_before=cutoff.replace(tzinfo=None)) == 5
    kept = [
        'new-child',
        'new-done',
        'old-grandparent',
        'old-parent',
        'old-running',
        'recover-cancelled',
        'recover-failed',
        'recover-running',
    ]
    with closing(sqlite3.connect(store.database)) as conn:
        for table in ('tool_effects', 'snapshot_idempotency_keys'):
            assert sorted(row[0] for row in conn.execute(f'SELECT run_id FROM {table}')) == kept
    assert sorted(run.run_id for run in await steps.list_runs()) == kept
    for outcome in outcomes:
        assert await steps.latest_snapshot(run_id=f'recover-{outcome}') is not None
        assert len(await steps.list_events(run_id=f'recover-{outcome}')) == 2
    assert await steps.latest_snapshot(run_id='old-done') is None
    assert await steps.list_events(run_id='old-failed') == []
    with closing(sqlite3.connect(store.database)) as conn:
        stored = [row[0] for row in conn.execute('SELECT message FROM snapshot_messages')]
    assert not any('only in old-done' in message for message in stored)
    assert (await store.get(conversation_id=head.id)).messages == messages
    assert await store.prune_runs(finished_before=cutoff) == 0


async def test_prune_runs_deletes_deep_chains_children_first(tmp_path: Path) -> None:
    """A chain deeper than the recursion limit prunes, every run after the runs below it.

    Not a VCR test: local SQLite state, with no model request.
    """
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = SqliteStepStore(database=store.database)
    await steps.register_run(RunRecord(run_id='0'))
    depth = sys.getrecursionlimit() + 10
    old = (datetime.now(UTC) - timedelta(days=40)).isoformat()
    with closing(sqlite3.connect(store.database)) as conn, conn:
        conn.executemany(
            "INSERT INTO runs (run_id, parent_run_id, metadata, started_at) VALUES (?, ?, '{}', ?)",
            [(str(i), str(i - 1), old) for i in range(1, depth)],
        )
        conn.executemany(
            "INSERT INTO events (run_id, kind, step_index, timestamp, metadata) VALUES (?, 'run_completed', 0, ?, '{}')",
            [(str(i), old) for i in range(depth)],
        )
        conn.execute(
            'CREATE TRIGGER parent_last BEFORE DELETE ON runs '
            'WHEN EXISTS (SELECT 1 FROM runs WHERE parent_run_id = OLD.run_id) '
            "BEGIN SELECT RAISE(ABORT, 'deleted a parent first'); END"
        )
    assert await store.prune_runs(finished_before=datetime.now(UTC)) == depth


async def test_prune_runs_keeps_reused_active_and_recent_runs(tmp_path: Path) -> None:
    """Pruning checks each run's latest event by `seq`, not any stale pre-cutoff terminal event.

    Not a VCR test: local SQLite state, with no model request.
    """
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = SqliteStepStore(database=store.database)
    now = datetime.now(UTC)
    cutoff = now - timedelta(days=30)
    old = now - timedelta(days=40)

    # Completed before cutoff, then reused and still active (even if the new start is old or recent).
    for run_id, restarted_at in (('reused-active-now', now), ('reused-active-old', old)):
        await steps.register_run(RunRecord(run_id=run_id))
        await steps.append_event(StepEvent(run_id=run_id, kind='run_started', step_index=0, timestamp=old))
        await steps.append_event(StepEvent(run_id=run_id, kind='run_completed', step_index=1, timestamp=old))
        await steps.append_event(StepEvent(run_id=run_id, kind='run_started', step_index=0, timestamp=restarted_at))
        await steps.save_snapshot(
            ContinuableSnapshot(
                run_id=run_id,
                step_index=0,
                messages=[ModelRequest(parts=[UserPromptPart('in-progress')])],
                timestamp=restarted_at,
                idempotency_key='active-step-0',
            )
        )
        await steps.record_tool_effect(
            ToolEffectRecord(tool_call_id='call-1', tool_name='shell', run_id=run_id, status='started')
        )

    # Failed before cutoff, then reused and completed after cutoff.
    await steps.register_run(RunRecord(run_id='reused-recent'))
    await steps.append_event(StepEvent(run_id='reused-recent', kind='run_started', step_index=0, timestamp=old))
    await steps.append_event(StepEvent(run_id='reused-recent', kind='run_failed', step_index=1, timestamp=old))
    await steps.append_event(StepEvent(run_id='reused-recent', kind='run_started', step_index=0, timestamp=now))
    await steps.append_event(StepEvent(run_id='reused-recent', kind='run_completed', step_index=1, timestamp=now))

    # Reused and finished again before cutoff: latest event is still pre-cutoff terminal, so prune it.
    await steps.register_run(RunRecord(run_id='reused-old-finished'))
    await steps.append_event(StepEvent(run_id='reused-old-finished', kind='run_started', step_index=0, timestamp=old))
    await steps.append_event(StepEvent(run_id='reused-old-finished', kind='run_failed', step_index=1, timestamp=old))
    await steps.append_event(StepEvent(run_id='reused-old-finished', kind='run_started', step_index=0, timestamp=old))
    await steps.append_event(StepEvent(run_id='reused-old-finished', kind='run_completed', step_index=1, timestamp=old))

    # Control: genuinely old finished run.
    await steps.register_run(RunRecord(run_id='genuinely-old'))
    await steps.append_event(StepEvent(run_id='genuinely-old', kind='run_started', step_index=0, timestamp=old))
    await steps.append_event(StepEvent(run_id='genuinely-old', kind='run_completed', step_index=1, timestamp=old))

    assert await store.prune_runs(finished_before=cutoff) == 2
    assert sorted(run.run_id for run in await steps.list_runs()) == [
        'reused-active-now',
        'reused-active-old',
        'reused-recent',
    ]
    assert await steps.latest_snapshot(run_id='reused-active-now') is not None
    assert await steps.latest_snapshot(run_id='reused-active-old') is not None
    assert await steps.get_tool_effect(run_id='reused-active-now', tool_call_id='call-1') is not None
    assert await steps.list_events(run_id='genuinely-old') == []
    assert await steps.list_events(run_id='reused-old-finished') == []


async def test_stale_naming_usage_is_still_accounted(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    first = await store.save(summary=ConversationSummary(workspace='/a'), messages=[])
    second = await store.save(summary=first, messages=[])
    assert not await store.name(source=first, title='Too late', tokens=123)
    current = (await store.get(conversation_id=first.id)).summary
    assert current.title == second.title
    assert current.revision == second.revision
    assert current.naming_tokens == 123


async def test_unicode_and_multimodal_search(tmp_path: Path) -> None:

    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    messages = [
        ModelRequest(
            parts=[UserPromptPart(['école', TextContent('Straße'), BinaryContent(data=b'x', media_type='image/png')])]
        )
    ]
    saved = await store.save(
        summary=ConversationSummary(workspace='/a', title='Éducation', tags=('Übung',)), messages=messages
    )
    assert conversation_text(messages) == 'user: école\nuser: Straße'
    assert conversation_text([ModelRequest(parts=[ToolReturnPart('tool', 'secret', tool_call_id='x')])]) == ''
    for query in ('ÉCOLE', 'STRASSE', 'éDUCATION', 'üBUNG'):
        assert [entry.id for entry in await store.listing(query=query)] == [saved.id]


@pytest.mark.parametrize(
    'output,busy',
    [('"python.exe","123","Console","1","2 K"\n', True), ('INFO: no tasks\n', False), ('"other.exe","456"\n', False)],
)
def test_windows_owner_probe(monkeypatch: pytest.MonkeyPatch, output: str, busy: bool) -> None:

    def tasklist(
        args: list[str], *, capture_output: bool, text: bool, check: bool, timeout: int
    ) -> subprocess.CompletedProcess[str]:
        assert args == [r'C:\Windows\System32\tasklist.exe', '/FI', 'PID eq 123', '/FO', 'CSV', '/NH']
        assert capture_output and text and check and timeout == 10
        return subprocess.CompletedProcess(args, 0, stdout=output)

    monkeypatch.setenv('SystemRoot', r'C:\Windows')
    monkeypatch.setattr(sys, 'platform', 'win32')
    monkeypatch.setattr(subprocess, 'run', tasklist)
    running = ConversationSummary(workspace='/a', outcome='running', owner_pid=123)
    if busy:
        with pytest.raises(SessionConflict, match='busy'):
            ensure_inactive(running)
    else:
        ensure_inactive(running)


async def test_delete_with_only_run_catalog(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    saved = await store.save(summary=ConversationSummary(workspace='/a'), messages=[])
    with closing(sqlite3.connect(store.database)) as conn:
        conn.execute('CREATE TABLE runs (run_id TEXT, conversation_id TEXT, parent_run_id TEXT)')
        conn.commit()
    await store.delete(source=saved)
    assert await store.listing() == []


@pytest.mark.parametrize('root', ['', '.', r'C:Windows', r'\Windows'])
def test_windows_probe_rejects_relative_system_root(monkeypatch: pytest.MonkeyPatch, root: str) -> None:
    monkeypatch.setenv('SystemRoot', root)
    monkeypatch.setattr(sys, 'platform', 'win32')
    with pytest.raises(ValueError, match='absolute Windows path'):
        ensure_inactive(ConversationSummary(workspace='/a', outcome='running', owner_pid=123))


def test_the_old_session_store_names_are_deprecated_aliases() -> None:
    with pytest.warns(HarnessDeprecationWarning, match='renamed to `.*conversations.SqliteSessionStore`'):
        alias = conversations_module.SqliteConversationStore
    assert alias is SqliteSessionStore
    with pytest.warns(HarnessDeprecationWarning, match='renamed to `.*conversations.SessionConflict`'):
        conflict = conversations_module.ConversationConflict
    assert conflict is SessionConflict
    with pytest.raises(AttributeError, match='no attribute'):
        conversations_module.Unknown


async def test_only_remembered_writes_keep_their_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: no model request is involved, only what the store rewrites."""
    monkeypatch.setattr(conversations_module, '_WRITTEN_MESSAGES', 30)
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    other = SqliteSessionStore(database=store.database)

    def large(count: int) -> list[ModelMessage]:
        return [ModelResponse(parts=[TextPart(f'{i} ' + 'x' * 10_000)]) for i in range(count)]

    statements: list[str] = []
    connect = sqlite3.connect

    def traced_connect(database: Path, timeout: float = 5.0) -> sqlite3.Connection:
        conn = connect(database, timeout=timeout)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, 'connect', traced_connect)

    async def grow(summary: ConversationSummary, history: list[ModelMessage]) -> tuple[ConversationSummary, bool]:
        history.append(ModelRequest(parts=[UserPromptPart('next')]))
        statements.clear()
        summary = await store.save(summary=summary, messages=history)
        loaded = await other.get(conversation_id=summary.id)
        assert ModelMessagesTypeAdapter.dump_json(loaded.messages) == ModelMessagesTypeAdapter.dump_json(history)
        # The largest statement a save sends carries the text it writes: a rewrite the 200 KB history, a kept prefix
        # about one message.
        return summary, max(map(len, statements)) < 100_000

    first = large(20)
    a = await store.save(summary=ConversationSummary(workspace='/w'), messages=first)
    a, kept = await grow(a, first)
    assert kept
    # The store's own metadata writes leave the transcript's prefix in place.
    assert await store.name(source=a, title='named', manual=True)
    a, kept = await grow(a, first)
    assert kept
    await store.set_archived(conversation_id=a.id, archived=True)
    a, kept = await grow(a, first)
    assert kept
    second = large(10)
    b = await store.save(summary=ConversationSummary(workspace='/w'), messages=second)
    b, kept = await grow(b, second)
    assert kept
    a, kept = await grow(a, first)
    assert not kept
    oversized = large(30)
    c = await store.save(summary=ConversationSummary(workspace='/w'), messages=oversized)
    _, kept = await grow(c, oversized)
    assert not kept

    await other.delete(source=b)
    b = await other.save(summary=ConversationSummary(id=b.id, workspace='/w'), messages=second)
    b, kept = await grow(b, second)
    assert not kept

    for statement in (
        'INSERT OR REPLACE INTO conversations SELECT * FROM conversations WHERE id = ?',
        "UPDATE conversations SET search_text = search_text || ' ' WHERE id = ?",
    ):
        with closing(sqlite3.connect(store.database)) as conn, conn:
            conn.execute(statement, (b.id,))
        b, kept = await grow(b, second)
        assert not kept
        assert (await other.get(conversation_id=b.id)).summary.revision == b.revision


@pytest.mark.parametrize('encoding', ['UTF-8', 'UTF-16le'])
async def test_kept_prefix_matches_a_full_write(tmp_path: Path, encoding: str) -> None:
    """Not a VCR test: no model request is involved, only the bytes SQLite stores."""
    with closing(sqlite3.connect(tmp_path / 'sessions.db')) as conn:
        conn.execute(f"PRAGMA encoding='{encoding}'")
        conn.execute('CREATE TABLE created (x)')
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    other = SqliteSessionStore(database=store.database)

    def dump(messages: list[ModelMessage]) -> str:
        return json.dumps(ModelMessagesTypeAdapter.dump_python(messages, mode='json'))

    def row(conversation_id: str) -> tuple[str, str]:
        with closing(sqlite3.connect(store.database)) as conn:
            return conn.execute(
                'SELECT messages, search_text FROM conversations WHERE id=?', (conversation_id,)
            ).fetchone()

    async def check(saver: SqliteSessionStore, summary: ConversationSummary) -> ConversationSummary:
        summary = await saver.save(summary=summary, messages=history)
        fresh = await SqliteSessionStore(database=store.database).save(
            summary=ConversationSummary(workspace='/w'), messages=history
        )
        assert row(summary.id) == row(fresh.id)
        assert row(summary.id)[1] == conversation_text(history)
        loaded = await saver.get(conversation_id=summary.id)
        assert dump(loaded.messages) == dump(history)
        return summary

    history: list[ModelMessage] = []
    summary = await check(store, ConversationSummary(workspace='/w'))
    history += [
        ModelRequest(
            parts=[UserPromptPart(['caf\u00e9', BinaryContent(data=b'\xff' * 70000, media_type='image/png')])]
        ),
        ModelResponse(parts=[TextPart('first \0 nul')]),
        ModelRequest(parts=[ToolReturnPart('tool', {'__harness_external_media__': True}, tool_call_id='c')]),
        ModelResponse(parts=[ToolCallPart('tool', {'arg': '\ufffe\uffff'}, tool_call_id='e')]),
    ]
    summary = await check(store, summary)
    assert '__harness_external_literal__' in row(summary.id)[0]
    history += [
        ModelRequest(parts=[ToolReturnPart('tool', 'lone \ud800', tool_call_id='d')]),
        ModelRequest(parts=[UserPromptPart('more')]),
    ]
    summary = await check(store, summary)
    summary = await check(store, summary)  # Nothing new: only the closing bracket is rewritten.
    part = history[1].parts[0]
    assert isinstance(part, TextPart)
    part.content = 'changed in place'
    summary = await check(store, summary)
    del history[3:]
    summary = await check(store, summary)
    summary = await check(other, summary)
    history.append(ModelResponse(parts=[TextPart('after another store')]))
    summary = await check(store, summary)
    history.clear()
    await check(store, summary)
    # Rewritten as it was, but by a writer without tokens: `store` can't know that, so it writes everything.
    history.append(ModelResponse(parts=[TextPart('kept')]))
    first = await store.save(summary=ConversationSummary(workspace='/w'), messages=history)
    with closing(sqlite3.connect(store.database)) as conn, conn:
        conn.execute(
            "UPDATE conversations SET messages=replace(messages, 'kept', 'lost'), search_text='lost' WHERE id=?",
            (first.id,),
        )
    history.append(ModelRequest(parts=[UserPromptPart('after rewrite')]))
    await check(store, first)


async def test_messages_changed_during_a_save_are_written_next(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: no model request is involved, only what the store keeps."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    part = TextPart('before')
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart([BinaryContent(data=b'\xff' * 70000, media_type='image/png')])]),
        ModelResponse(parts=[part]),
    ]
    externalize = conversations_module.externalize_media

    async def change_meanwhile(node: object, *, media_store: MediaStore, threshold_bytes: int) -> object:
        part.content = 'during'
        return await externalize(node, media_store=media_store, threshold_bytes=threshold_bytes)

    monkeypatch.setattr(conversations_module, 'externalize_media', change_meanwhile)
    summary = await store.save(summary=ConversationSummary(workspace='/w'), messages=history)
    monkeypatch.undo()
    part.content = 'before'
    summary = await store.save(summary=summary, messages=history)
    assert (await store.get(conversation_id=summary.id)).messages[1].parts == [TextPart('before')]
    with closing(sqlite3.connect(store.database)) as conn:
        assert conn.execute('SELECT search_text FROM conversations').fetchone() == ('assistant: before',)


async def test_search_text_matches_a_message_changed_while_its_media_is_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a VCR test: no model request is involved, only what the store keeps."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    part = UserPromptPart([BinaryContent(data=b'\xff' * 70000, media_type='image/png'), 'secret'])
    externalize = conversations_module.externalize_media

    async def change_meanwhile(node: object, *, media_store: MediaStore, threshold_bytes: int) -> object:
        part.content = ['redacted']
        return await externalize(node, media_store=media_store, threshold_bytes=threshold_bytes)

    monkeypatch.setattr(conversations_module, 'externalize_media', change_meanwhile)
    summary = await store.save(summary=ConversationSummary(workspace='/w'), messages=[ModelRequest(parts=[part])])
    stored = (await store.get(conversation_id=summary.id)).messages[0].parts[0]
    assert isinstance(stored, UserPromptPart) and stored.content[1] == 'secret'
    with closing(sqlite3.connect(store.database)) as conn:
        assert conn.execute('SELECT search_text FROM conversations').fetchone() == ('user: secret',)
