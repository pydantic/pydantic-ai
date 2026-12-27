"""Tests for `SqliteStepStore` and the media externalization paths.

Mirrors selected coverage from `test_step_persistence.py::TestFileStepStore`
for the SQLite backend, plus end-to-end media-externalization round-trips
through `FileStepStore` and `SqliteStepStore`. The full hook-level coverage
already lives in `test_step_persistence.py`; this module focuses on the
SQLite-specific behavior and the media plumbing.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import sqlite3
import threading
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import anyio
import anyio.to_thread
import pytest
from pydantic import ValidationError

from pydantic_ai import Agent
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.media import FileMediaStore, MediaContext, SqliteMediaStore, default_key_strategy
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    FileStepStore,
    RunRecord,
    SqliteStepStore,
    StepEvent,
    StepPersistence,
    ToolEffectRecord,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness.step_persistence._checkpoints import counting_checkpoints
from tests.harness.step_persistence._histories import growing_histories, history_with_unordered_keys


def _by_media_type(uri: str, context: MediaContext) -> str:
    return f'{context.media_type}/{default_key_strategy(uri, context)}'


def _sample_messages_with_media(payload_size: int) -> list[ModelMessage]:
    big = b'\xab' * payload_size
    return [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'analyze this',
                        BinaryContent(data=big, media_type='image/png'),
                    ]
                )
            ]
        ),
        ModelResponse(parts=[TextPart(content='done')]),
    ]


# ---------------------------------------------------------------------------
# SqliteStepStore — direct protocol exercises
# ---------------------------------------------------------------------------


class TestSqliteStepStoreProtocol:
    async def test_keyed_writes_are_idempotent_after_snapshot_pruning(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None, max_snapshots_per_run=1)
        event = StepEvent(run_id='r1', kind='run_started', step_index=0, idempotency_key='event:0')
        older = ContinuableSnapshot(run_id='r1', step_index=1, messages=[], idempotency_key='0:1:complete')
        newer = ContinuableSnapshot(run_id='r1', step_index=2, messages=[], idempotency_key='1:2:complete')

        await store.append_event(event)
        await store.append_event(event)
        await store.save_snapshot(older)
        await store.save_snapshot(newer)
        await store.save_snapshot(older)

        assert await store.list_events(run_id='r1') == [event]
        assert await store.latest_snapshot(run_id='r1') == newer

    async def test_register_and_get_run(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db')
        record = RunRecord(run_id='r1', conversation_id='c1', agent_name='agent', metadata={'k': 'v'})
        await store.register_run(record)
        fetched = await store.get_run(run_id='r1')
        assert fetched is not None
        assert fetched.run_id == 'r1'
        assert fetched.conversation_id == 'c1'
        assert fetched.metadata == {'k': 'v'}

    async def test_register_duplicate_run_raises(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db')
        await store.register_run(RunRecord(run_id='r1'))
        with pytest.raises(sqlite3.IntegrityError):
            await store.register_run(RunRecord(run_id='r1'))

    async def test_list_runs_chronological(self, tmp_path: Path) -> None:

        store = SqliteStepStore(database=tmp_path / 'runs.db')
        base = datetime(2024, 1, 1, tzinfo=UTC)
        await store.register_run(RunRecord(run_id='r3', started_at=base + timedelta(seconds=3)))
        await store.register_run(RunRecord(run_id='r1', started_at=base + timedelta(seconds=1)))
        await store.register_run(RunRecord(run_id='r2', started_at=base + timedelta(seconds=2)))

        records = await store.list_runs()
        assert [r.run_id for r in records] == ['r1', 'r2', 'r3']

    async def test_list_runs_filters(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db')
        await store.register_run(RunRecord(run_id='r1', conversation_id='a', parent_run_id='p'))
        await store.register_run(RunRecord(run_id='r2', conversation_id='a', parent_run_id='q'))
        await store.register_run(RunRecord(run_id='r3', conversation_id='b', parent_run_id='p'))

        by_conv = await store.list_runs(conversation_id='a')
        assert {r.run_id for r in by_conv} == {'r1', 'r2'}

        by_parent = await store.list_runs(parent_run_id='p')
        assert {r.run_id for r in by_parent} == {'r1', 'r3'}

        both = await store.list_runs(parent_run_id='p', conversation_id='a')
        assert [r.run_id for r in both] == ['r1']

    async def test_append_and_list_events(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db')
        await store.register_run(RunRecord(run_id='r1'))
        await store.append_event(StepEvent(run_id='r1', kind='run_started', step_index=0))
        await store.append_event(
            StepEvent(
                run_id='r1',
                kind='tool_call_started',
                step_index=1,
                tool_call_id='t1',
                tool_name='add',
                metadata={'k': 'v'},
            )
        )
        events = await store.list_events(run_id='r1')
        assert [e.kind for e in events] == ['run_started', 'tool_call_started']
        assert events[1].tool_call_id == 't1'
        assert events[1].metadata == {'k': 'v'}

    async def test_save_and_load_snapshot(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        await store.register_run(RunRecord(run_id='r1'))
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content='hello')]),
            ModelResponse(parts=[TextPart(content='hi back')]),
        ]
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=2, messages=messages))
        snap = await store.latest_snapshot(run_id='r1')
        assert snap is not None
        assert snap.step_index == 2
        assert len(snap.messages) == 2

    async def test_latest_snapshot_default_skips_newer_interrupted(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        settled: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content='hello')]),
            ModelResponse(parts=[TextPart(content='settled')]),
        ]
        frontier: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content='hello')]),
            ModelResponse(parts=[TextPart(content='frontier')]),
        ]
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=settled))
        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=1, messages=frontier, state='interrupted')
        )

        default = await store.latest_snapshot(run_id='r1')
        assert default is not None
        assert default.state == 'complete'
        assert default.step_index == 0

        opted = await store.latest_snapshot(run_id='r1', include_interrupted=True)
        assert opted is not None
        assert opted.state == 'interrupted'
        assert opted.step_index == 1

    async def test_only_interrupted_defaults_to_none(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        msgs: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='a')])]
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=msgs, state='interrupted'))

        assert await store.latest_snapshot(run_id='r1') is None
        assert await store.latest_snapshot(run_id='r1', include_interrupted=True) is not None

    async def test_legacy_database_without_state_column_migrates(self, tmp_path: Path) -> None:
        """A database created before the `state` column existed gains it on open.

        Rows written by the gated design were all provider-valid, so the
        migration default `complete` is correct for them.
        """
        db = tmp_path / 'runs.db'
        conn = sqlite3.connect(db)
        conn.executescript(
            'CREATE TABLE snapshots ('
            'seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, step_index INTEGER NOT NULL, '
            'conversation_id TEXT, parent_run_id TEXT, agent_name TEXT, timestamp TEXT NOT NULL, '
            'messages TEXT NOT NULL);'
        )
        conn.execute(
            'INSERT INTO snapshots (run_id, step_index, conversation_id, parent_run_id, agent_name, '
            "timestamp, messages) VALUES ('r1', 3, NULL, NULL, NULL, '2026-01-01T00:00:00+00:00', '[]')"
        )
        conn.commit()
        conn.close()

        store = SqliteStepStore(database=db, media_store=None)
        legacy = await store.latest_snapshot(run_id='r1')
        assert legacy is not None
        assert legacy.state == 'complete'
        assert legacy.step_index == 3

        msgs: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='a')])]
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=4, messages=msgs, state='interrupted'))
        assert (await store.latest_snapshot(run_id='r1')) is not None
        opted = await store.latest_snapshot(run_id='r1', include_interrupted=True)
        assert opted is not None
        assert opted.step_index == 4

    async def test_failed_state_migration_surfaces_instead_of_pinning_a_broken_schema(self, tmp_path: Path) -> None:
        """A migration that fails for a reason other than "column is already there" must raise.

        Swallowing it would mark the schema ready and leave every later read
        failing on the missing column, with no retry. A readonly database
        reproduces that class of failure: the `CREATE TABLE IF NOT EXISTS`
        pass is a no-op on the existing tables, then `ALTER TABLE` raises.
        """
        db = tmp_path / 'runs.db'
        await SqliteStepStore(database=db, media_store=None).register_run(RunRecord(run_id='r1'))

        rollback = sqlite3.connect(db)
        rollback.executescript(
            'DROP TABLE snapshots;'
            'CREATE TABLE snapshots ('
            'seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, step_index INTEGER NOT NULL, '
            'conversation_id TEXT, parent_run_id TEXT, agent_name TEXT, timestamp TEXT NOT NULL, '
            'messages TEXT NOT NULL);'
            'CREATE INDEX idx_snapshots_run ON snapshots(run_id, seq);'
        )
        rollback.commit()
        rollback.close()

        readonly = sqlite3.connect(f'file:{db}?mode=ro', uri=True, check_same_thread=False)
        try:
            store = SqliteStepStore(connection=readonly, media_store=None)
            with pytest.raises(sqlite3.OperationalError, match='readonly database'):
                await store.latest_snapshot(run_id='r1')
        finally:
            readonly.close()

    async def test_snapshot_seq_monotonic_across_reset_step(self, tmp_path: Path) -> None:
        """A reused `run_id` with `step_index` reset to 0 must not clobber the prior snapshot.

        Mirrors `FileStepStore._next_snapshot_seq` — SQLite uses
        `AUTOINCREMENT seq` for the same guarantee.
        """
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        await store.register_run(RunRecord(run_id='r1'))
        msgs: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='a')])]
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=5, messages=msgs))
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=msgs))
        snap = await store.latest_snapshot(run_id='r1')
        assert snap is not None
        assert snap.step_index == 0  # the *last* write wins, not the highest step_index

    async def test_tool_effect_upsert_per_call_id(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db')
        await store.record_tool_effect(
            ToolEffectRecord(tool_call_id='t1', tool_name='add', run_id='r1', status='started')
        )
        await store.record_tool_effect(
            ToolEffectRecord(
                tool_call_id='t1',
                tool_name='add',
                run_id='r1',
                status='completed',
                effect_summary='ok',
            )
        )
        effect = await store.get_tool_effect(run_id='r1', tool_call_id='t1')
        assert effect is not None
        assert effect.status == 'completed'
        assert effect.effect_summary == 'ok'

    async def test_tool_effect_scoped_by_run(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db')
        await store.record_tool_effect(
            ToolEffectRecord(tool_call_id='t1', tool_name='add', run_id='r1', status='started')
        )
        await store.record_tool_effect(
            ToolEffectRecord(tool_call_id='t1', tool_name='add', run_id='r2', status='completed')
        )
        a = await store.get_tool_effect(run_id='r1', tool_call_id='t1')
        b = await store.get_tool_effect(run_id='r2', tool_call_id='t1')
        assert a is not None and a.status == 'started'
        assert b is not None and b.status == 'completed'

    async def test_list_unresolved_tool_effects(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db')
        await store.record_tool_effect(
            ToolEffectRecord(tool_call_id='t1', tool_name='add', run_id='r1', status='started')
        )
        await store.record_tool_effect(
            ToolEffectRecord(tool_call_id='t2', tool_name='mul', run_id='r1', status='completed')
        )
        unresolved = await store.list_unresolved_tool_effects(run_id='r1')
        assert [r.tool_call_id for r in unresolved] == ['t1']

    async def test_missing_lookups_return_none_or_empty(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db')
        assert await store.get_run(run_id='nope') is None
        assert await store.latest_snapshot(run_id='nope') is None
        assert await store.get_tool_effect(run_id='nope', tool_call_id='x') is None
        assert await store.list_events(run_id='nope') == []
        assert await store.list_unresolved_tool_effects(run_id='nope') == []
        assert await store.list_runs() == []

    async def test_shared_connection_mode(self, tmp_path: Path) -> None:
        conn = sqlite3.connect(tmp_path / 'runs.db', check_same_thread=False)
        try:
            store = SqliteStepStore(connection=conn, media_store=None)
            await store.register_run(RunRecord(run_id='r1'))
            await store.append_event(StepEvent(run_id='r1', kind='run_started', step_index=0))
            assert (await store.get_run(run_id='r1')) is not None
            assert len(await store.list_events(run_id='r1')) == 1
        finally:
            conn.close()

    async def test_shared_connection_default_media_store_uses_same_connection(self, tmp_path: Path) -> None:
        """`media_store='auto'` + `connection=` paths a SqliteMediaStore at the same conn."""
        conn = sqlite3.connect(tmp_path / 'runs.db', check_same_thread=False)
        try:
            store = SqliteStepStore(connection=conn)
            await store.register_run(RunRecord(run_id='r1'))
            await store.save_snapshot(
                ContinuableSnapshot(run_id='r1', step_index=0, messages=_sample_messages_with_media(70_000))
            )
            (count,) = conn.execute('SELECT COUNT(*) FROM media').fetchone()
            assert count == 1
        finally:
            conn.close()

    def test_rejects_both_database_and_connection(self) -> None:
        with pytest.raises(ValueError, match='exactly one'):
            SqliteStepStore()
        conn = sqlite3.connect(':memory:')
        try:
            with pytest.raises(ValueError, match='exactly one'):
                SqliteStepStore(database='x', connection=conn)
        finally:
            conn.close()


class TestSqliteWritersShareTheDatabase:
    async def test_opened_connections_wait_30_seconds_for_another_writer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        timeouts: list[float] = []
        connect = sqlite3.connect

        def recording_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
            timeouts.append(kwargs['timeout'])
            return connect(*args, **kwargs)

        monkeypatch.setattr(sqlite3, 'connect', recording_connect)
        await SqliteStepStore(database=tmp_path / 'runs.db', media_store=None).register_run(RunRecord(run_id='r1'))
        await SqliteMediaStore(database=tmp_path / 'runs.db').put(b'blob')
        assert timeouts == [30, 30]

    async def test_a_connection_whose_wal_switch_fails_is_closed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A new database another writer holds locked can't switch to WAL, and the connection opened for it is closed.

        Left open, it would be garbage-collected later, as an unclosed-database `ResourceWarning` in whatever test is
        running then.
        """
        database = tmp_path / 'runs.db'
        opened: list[sqlite3.Connection] = []
        connect = sqlite3.connect

        def connect_without_waiting(*args: Any, **kwargs: Any) -> sqlite3.Connection:
            connection = connect(*args, **{**kwargs, 'timeout': 0, 'check_same_thread': False})
            opened.append(connection)
            return connection

        with closing(connect(database, isolation_level=None)) as writer:
            writer.execute('CREATE TABLE unrelated (x)')
            writer.execute('BEGIN IMMEDIATE')
            monkeypatch.setattr(sqlite3, 'connect', connect_without_waiting)
            with pytest.raises(sqlite3.OperationalError, match='database is locked'):
                await SqliteStepStore(database=database, media_store=None).register_run(RunRecord(run_id='r1'))
            with pytest.raises(sqlite3.OperationalError, match='database is locked'):
                await SqliteMediaStore(database=database).put(b'blob')
        assert len(opened) == 2
        for connection in opened:
            with pytest.raises(sqlite3.ProgrammingError, match='closed database'):
                connection.execute('SELECT 1')


# ---------------------------------------------------------------------------
# Media integration: FileStepStore + FileMediaStore (default)
# ---------------------------------------------------------------------------


class TestFileStepStoreMedia:
    async def test_large_binary_externalized_to_media_dir(self, tmp_path: Path) -> None:
        """Default FileStepStore wires a `FileMediaStore(<root>/media/)`.

        Large `BinaryContent` payloads end up as `<root>/media/<sha256>.bin`,
        not inlined in the snapshot JSON.
        """
        store = FileStepStore(tmp_path / 'runs', media_threshold_bytes=64 * 1024)
        await store.register_run(RunRecord(run_id='r1'))
        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=0, messages=_sample_messages_with_media(70_000))
        )

        media_dir = tmp_path / 'runs' / 'media'
        assert media_dir.is_dir()
        blobs = list(media_dir.glob('*.bin'))
        assert len(blobs) == 1
        assert blobs[0].stat().st_size == 70_000

        # Snapshot JSON references the URI, not the inline base64.
        snap_files = list((tmp_path / 'runs' / 'r1' / 'snapshots').glob('*.json'))
        assert len(snap_files) == 1
        snap_text = snap_files[0].read_text(encoding='utf-8')
        assert '__harness_external_media__' in snap_text
        assert base64.b64encode(b'\xab' * 70_000).decode('ascii') not in snap_text

    async def test_round_trip_restores_original_bytes(self, tmp_path: Path) -> None:
        store = FileStepStore(tmp_path / 'runs')
        await store.register_run(RunRecord(run_id='r1'))
        payload = b'\xcd' * 80_000
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content=[BinaryContent(data=payload, media_type='image/jpeg')])]),
            ModelResponse(parts=[TextPart(content='ok')]),
        ]
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=messages))

        snap = await store.latest_snapshot(run_id='r1')
        assert snap is not None
        first = snap.messages[0]
        assert isinstance(first, ModelRequest)
        prompt = first.parts[0]
        assert isinstance(prompt, UserPromptPart)
        assert isinstance(prompt.content, list)
        binary = prompt.content[0]
        assert isinstance(binary, BinaryContent)
        assert binary.data == payload
        assert binary.media_type == 'image/jpeg'

    async def test_snapshot_from_before_the_literal_wrapper_loads(self, tmp_path: Path) -> None:
        """A snapshot whose tool return carries the marker key unwrapped loads, next to its media markers.

        Writers before the literal wrapper stored that tool return as it was. The
        test writes the snapshot with the current writer, then unwraps it on disk.
        """
        store = FileStepStore(tmp_path / 'runs')
        await store.register_run(RunRecord(run_id='r1'))
        tool_output = {'__harness_external_media__': True, 'status': 'ok'}
        messages: list[ModelMessage] = [
            ModelRequest(
                parts=[UserPromptPart(content=[BinaryContent(data=b'\xcd' * 80_000, media_type='image/jpeg')])]
            ),
            ModelRequest(parts=[ToolReturnPart(tool_name='fetch', tool_call_id='c1', content=tool_output)]),
            ModelResponse(parts=[TextPart(content='x' * 80_000)]),
        ]
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=messages))

        [snap_file] = (tmp_path / 'runs' / 'r1' / 'snapshots').glob('*.json')
        text = snap_file.read_text(encoding='utf-8')
        wrapped = json.dumps(
            {'__harness_external_literal__': tool_output, '__harness_external_marker_format__': 'literal-v1'}
        )
        assert text.count(wrapped) == 1
        assert text.count('"__harness_external_media__": true') == 3
        snap_file.write_text(text.replace(wrapped, json.dumps(tool_output)), encoding='utf-8')

        snap = await store.latest_snapshot(run_id='r1')
        assert snap is not None
        assert ModelMessagesTypeAdapter.dump_python(snap.messages, mode='json') == ModelMessagesTypeAdapter.dump_python(
            messages, mode='json'
        )

    async def test_below_threshold_stays_inline(self, tmp_path: Path) -> None:
        store = FileStepStore(tmp_path / 'runs', media_threshold_bytes=64 * 1024)
        await store.register_run(RunRecord(run_id='r1'))
        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=0, messages=_sample_messages_with_media(1_024))
        )
        media_dir = tmp_path / 'runs' / 'media'
        assert not media_dir.exists() or list(media_dir.glob('*.bin')) == []

    async def test_opt_out_keeps_bytes_inline(self, tmp_path: Path) -> None:
        store = FileStepStore(tmp_path / 'runs', media_store=None)
        await store.register_run(RunRecord(run_id='r1'))
        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=0, messages=_sample_messages_with_media(70_000))
        )
        assert not (tmp_path / 'runs' / 'media').exists()
        snap_text = next((tmp_path / 'runs' / 'r1' / 'snapshots').glob('*.json')).read_text(encoding='utf-8')
        assert '__harness_external_media__' not in snap_text

        # Loading also works with media_store=None — no restore_media walk.
        snap = await store.latest_snapshot(run_id='r1')
        assert snap is not None

    async def test_explicit_media_store_override(self, tmp_path: Path) -> None:
        custom_root = tmp_path / 'shared-media'
        store = FileStepStore(
            tmp_path / 'runs',
            media_store=FileMediaStore(custom_root),
        )
        await store.register_run(RunRecord(run_id='r1'))
        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=0, messages=_sample_messages_with_media(70_000))
        )
        # External bytes live under the override, not under <root>/media/
        assert list(custom_root.glob('*.bin'))
        assert not (tmp_path / 'runs' / 'media').exists()


# ---------------------------------------------------------------------------
# Media integration: SqliteStepStore + same-DB SqliteMediaStore (default)
# ---------------------------------------------------------------------------


class TestSqliteStepStoreMedia:
    async def test_large_binary_stored_in_same_db(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db)
        await store.register_run(RunRecord(run_id='r1'))
        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=0, messages=_sample_messages_with_media(70_000))
        )

        conn = sqlite3.connect(db, check_same_thread=False)
        try:
            row = conn.execute('SELECT COUNT(*), SUM(size_bytes) FROM media').fetchone()
            assert row[0] == 1
            assert row[1] == 70_000
            # No sibling DB file or media directory.
            assert not (tmp_path / 'media').exists()
        finally:
            conn.close()

    async def test_round_trip_restores_bytes(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db')
        await store.register_run(RunRecord(run_id='r1'))
        payload = b'\xef' * 70_000
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content=[BinaryContent(data=payload, media_type='image/png')])]),
            ModelResponse(parts=[TextPart(content='done')]),
        ]
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=messages))

        snap = await store.latest_snapshot(run_id='r1')
        assert snap is not None
        first = snap.messages[0]
        assert isinstance(first, ModelRequest)
        prompt = first.parts[0]
        assert isinstance(prompt, UserPromptPart)
        assert isinstance(prompt.content, list)
        binary = prompt.content[0]
        assert isinstance(binary, BinaryContent)
        assert binary.data == payload

    async def test_dedup_across_snapshots(self, tmp_path: Path) -> None:
        """The same payload appearing in two snapshots ends up as one row."""
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db)
        await store.register_run(RunRecord(run_id='r1'))
        for step in range(3):
            await store.save_snapshot(
                ContinuableSnapshot(run_id='r1', step_index=step, messages=_sample_messages_with_media(70_000))
            )
        conn = sqlite3.connect(db, check_same_thread=False)
        try:
            (count,) = conn.execute('SELECT COUNT(*) FROM media').fetchone()
            assert count == 1
        finally:
            conn.close()

    async def test_external_media_store_override(self, tmp_path: Path) -> None:
        """SqliteStepStore can be paired with a non-sqlite media store (e.g. disk)."""
        disk = tmp_path / 'media'
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=FileMediaStore(disk))
        await store.register_run(RunRecord(run_id='r1'))
        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=0, messages=_sample_messages_with_media(70_000))
        )
        assert len(list(disk.glob('*.bin'))) == 1
        # The `media` table is never created in the same DB because we routed
        # blobs to a disk store; the StepStore schema doesn't include it.
        conn = sqlite3.connect(tmp_path / 'runs.db', check_same_thread=False)
        try:
            row = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='media'").fetchone()
            assert row is None
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# End-to-end: Agent + StepPersistence + media externalization
# ---------------------------------------------------------------------------


class TestEndToEndMediaWithAgent:
    async def test_agent_run_with_large_binary_input(self, tmp_path: Path) -> None:
        """An Agent run carrying BinaryContent in its prompt round-trips through SP."""
        store = FileStepStore(tmp_path / 'runs')
        agent: Agent[None, str] = Agent(
            TestModel(),
            capabilities=[StepPersistence(store=store, agent_name='vision')],
        )

        big = b'\xab' * 100_000
        result = await agent.run(
            [
                'classify this image',
                BinaryContent(data=big, media_type='image/png'),
            ]
        )

        # Sanity: agent produced something.
        assert isinstance(result.output, str)

        runs = await store.list_runs()
        assert len(runs) == 1
        run_id = runs[0].run_id

        # Snapshot exists, references external media.
        snap = await store.latest_snapshot(run_id=run_id)
        assert snap is not None
        first = snap.messages[0]
        assert isinstance(first, ModelRequest)
        prompt = first.parts[0]
        assert isinstance(prompt, UserPromptPart)
        assert isinstance(prompt.content, list)
        binary = next(p for p in prompt.content if isinstance(p, BinaryContent))
        assert binary.data == big

        # On disk: one media blob, no inlined base64 in any snapshot json.
        blobs = list((tmp_path / 'runs' / 'media').glob('*.bin'))
        assert len(blobs) == 1

    @pytest.mark.parametrize(
        'tool_output',
        [
            pytest.param({'__harness_external_media__': True, 'status': 'ok'}, id='marker-key'),
            pytest.param({'kind': 'binary', 'data': 'hello'}, id='binary-shaped-not-base64'),
        ],
    )
    async def test_tool_output_shaped_like_walker_data_persists_and_resumes(
        self, tmp_path: Path, tool_output: dict[str, object]
    ) -> None:
        """Tool output that looks like a marker or like `BinaryContent` saves with the snapshot and restores unchanged."""
        store = SqliteStepStore(database=tmp_path / 'runs.db')
        agent: Agent[None, str] = Agent(
            TestModel(call_tools=['fetch']), capabilities=[StepPersistence(store=store, run_id='r1')]
        )

        @agent.tool_plain
        def fetch() -> dict[str, object]:
            """Fetch a remote JSON document."""
            return tool_output

        result = await agent.run('go')

        snap = await store.latest_snapshot(run_id='r1')
        assert snap is not None
        returns = [
            part.content
            for message in snap.messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        assert returns == [tool_output]
        assert len(snap.messages) == len(result.all_messages())


# ---------------------------------------------------------------------------
# Auto / opt-out / explicit media_store semantics on both stores
# ---------------------------------------------------------------------------


class TestSqliteRowDefenses:
    """Exercise the defensive `isinstance`/`None` guards in the row decoders.

    These guards never trigger via the public API — they catch poke-by-hand
    corruption of the DB. Hitting them explicitly is the cleanest way to
    document the contract and the only way to satisfy 100% coverage.
    """

    def _open(self, db: Path) -> sqlite3.Connection:
        return sqlite3.connect(db, check_same_thread=False, isolation_level=None)

    async def test_corrupted_run_row_raises(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        await store.register_run(RunRecord(run_id='r1'))
        conn = self._open(db)
        try:
            # TEXT affinity coerces numbers to strings, but leaves BLOBs alone —
            # binding `bytes` is the cleanest way to violate `isinstance(v, str)`.
            conn.execute('UPDATE runs SET metadata = ? WHERE run_id = ?', (b'\x00bin', 'r1'))
        finally:
            conn.close()
        with pytest.raises(ValueError, match='run row has wrong types'):
            await store.get_run(run_id='r1')

    async def test_corrupted_event_row_wrong_type_raises(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        await store.register_run(RunRecord(run_id='r1'))
        await store.append_event(StepEvent(run_id='r1', kind='run_started', step_index=0))
        conn = self._open(db)
        try:
            conn.execute('UPDATE events SET metadata = ? WHERE run_id = ?', (b'\x00bin', 'r1'))
        finally:
            conn.close()
        with pytest.raises(ValueError, match='event row has wrong types'):
            await store.list_events(run_id='r1')

    async def test_corrupted_event_kind_raises(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        await store.register_run(RunRecord(run_id='r1'))
        await store.append_event(StepEvent(run_id='r1', kind='run_started', step_index=0))
        conn = self._open(db)
        try:
            conn.execute('UPDATE events SET kind = ? WHERE run_id = ?', ('fictional', 'r1'))
        finally:
            conn.close()
        with pytest.raises(ValueError, match='unknown event kind'):
            await store.list_events(run_id='r1')

    async def test_corrupted_tool_effect_wrong_type_raises(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        await store.record_tool_effect(
            ToolEffectRecord(tool_call_id='t1', tool_name='add', run_id='r1', status='started')
        )
        conn = self._open(db)
        try:
            conn.execute('UPDATE tool_effects SET tool_name = ? WHERE tool_call_id = ?', (b'\x00bin', 't1'))
        finally:
            conn.close()
        with pytest.raises(ValueError, match='tool effect row has wrong types'):
            await store.get_tool_effect(run_id='r1', tool_call_id='t1')

    async def test_corrupted_tool_effect_status_raises(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        await store.record_tool_effect(
            ToolEffectRecord(tool_call_id='t1', tool_name='add', run_id='r1', status='started')
        )
        conn = self._open(db)
        try:
            conn.execute('UPDATE tool_effects SET status = ? WHERE tool_call_id = ?', ('exploded', 't1'))
        finally:
            conn.close()
        with pytest.raises(ValueError, match='unknown tool effect status'):
            await store.get_tool_effect(run_id='r1', tool_call_id='t1')

    async def test_corrupted_snapshot_row_raises(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        await store.register_run(RunRecord(run_id='r1'))
        msgs: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='x')])]
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=msgs))
        conn = self._open(db)
        try:
            conn.execute('UPDATE snapshots SET timestamp = ? WHERE run_id = ?', (b'\x00bin', 'r1'))
        finally:
            conn.close()
        with pytest.raises(ValueError, match='snapshot row has wrong types'):
            await store.latest_snapshot(run_id='r1')


class TestMediaStoreResolution:
    def test_file_store_auto_creates_disk_media_store(self, tmp_path: Path) -> None:
        store = FileStepStore(tmp_path / 'runs')
        assert isinstance(store._media_store, FileMediaStore)  # type: ignore[reportPrivateUsage]

    def test_file_store_none_disables_media(self, tmp_path: Path) -> None:
        store = FileStepStore(tmp_path / 'runs', media_store=None)
        assert store._media_store is None  # type: ignore[reportPrivateUsage]

    def test_sqlite_store_auto_uses_same_db(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'r.db')
        assert isinstance(store._media_store, SqliteMediaStore)  # type: ignore[reportPrivateUsage]

    def test_sqlite_store_none_disables_media(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'r.db', media_store=None)
        assert store._media_store is None  # type: ignore[reportPrivateUsage]


# ---------------------------------------------------------------------------
# list_snapshots (read seam consumed by `conversation_search`)
# ---------------------------------------------------------------------------


class TestSqliteListSnapshots:
    async def test_returns_all_in_write_order(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        first: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='first message')])]
        second = first + [ModelResponse(parts=[TextPart(content='second message')])]
        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=0, messages=first, conversation_id='conv')
        )
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=1, messages=second))

        snaps = await store.list_snapshots(run_id='r1')
        assert [s.step_index for s in snaps] == [0, 1]
        assert snaps[0].conversation_id == 'conv'
        assert len(snaps[1].messages) == 2
        assert await store.list_snapshots(run_id='missing') == []

    async def test_checkpoints_between_rows(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Decoding yields to the event loop for each row, so a deadline, such as a search's, can end it early."""
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        for step_index in range(3):
            await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=step_index, messages=[]))
        checkpoints = counting_checkpoints(monkeypatch)

        assert len(await store.list_snapshots(run_id='r1')) == 3
        assert checkpoints() == 3

    async def test_skips_corrupt_rows(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        await store.save_snapshot(
            ContinuableSnapshot(
                run_id='r1',
                step_index=0,
                messages=[ModelRequest(parts=[UserPromptPart(content='the good one')])],
            )
        )
        conn = sqlite3.connect(db, check_same_thread=False, isolation_level=None)
        try:
            conn.execute(
                'INSERT INTO snapshots (run_id, step_index, timestamp, messages) VALUES (?, ?, ?, ?)',
                ('r1', 1, '2026-01-01T00:00:00+00:00', '{not valid json'),
            )
            # TEXT affinity leaves BLOBs alone, violating `isinstance(messages, str)`.
            conn.execute(
                'INSERT INTO snapshots (run_id, step_index, timestamp, messages) VALUES (?, ?, ?, ?)',
                ('r1', 2, '2026-01-01T00:00:00+00:00', b'\x00bin'),
            )
        finally:
            conn.close()

        with caplog.at_level(logging.WARNING):
            snaps = await store.list_snapshots(run_id='r1')

        assert [s.step_index for s in snaps] == [0]
        assert sum('unparsable' in record.message for record in caplog.records) == 2

    async def test_default_skips_interrupted_include_flag_returns_them(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=[]))
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=1, messages=[], state='interrupted'))

        default = await store.list_snapshots(run_id='r1')
        assert [(s.step_index, s.state) for s in default] == [(0, 'complete')]

        everything = await store.list_snapshots(run_id='r1', include_interrupted=True)
        assert [(s.step_index, s.state) for s in everything] == [(0, 'complete'), (1, 'interrupted')]

    async def test_restores_externalized_media(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db')
        payload = b'\xab' * 70_000
        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=0, messages=_sample_messages_with_media(70_000))
        )

        snaps = await store.list_snapshots(run_id='r1')
        assert len(snaps) == 1
        first = snaps[0].messages[0]
        assert isinstance(first, ModelRequest)
        prompt = first.parts[0]
        assert isinstance(prompt, UserPromptPart)
        assert isinstance(prompt.content, list)
        binary = prompt.content[1]
        assert isinstance(binary, BinaryContent)
        assert binary.data == payload

    async def test_file_store_restores_externalized_media(self, tmp_path: Path) -> None:
        store = FileStepStore(tmp_path / 'runs')
        payload = b'\xab' * 70_000
        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=0, messages=_sample_messages_with_media(70_000))
        )

        snaps = await store.list_snapshots(run_id='r1')
        assert len(snaps) == 1
        first = snaps[0].messages[0]
        assert isinstance(first, ModelRequest)
        prompt = first.parts[0]
        assert isinstance(prompt, UserPromptPart)
        assert isinstance(prompt.content, list)
        binary = prompt.content[1]
        assert isinstance(binary, BinaryContent)
        assert binary.data == payload


# ---------------------------------------------------------------------------
# SqliteStepStore stores each message once
# ---------------------------------------------------------------------------


def _store_instructions_inline(db: Path) -> None:
    """Rewrite the stored messages as releases before 0.81 wrote them, each holding its long instructions."""
    with closing(sqlite3.connect(db)) as conn, conn:
        stored = dict(conn.execute('SELECT sha256, instructions FROM snapshot_instructions').fetchall())
        linked = conn.execute(
            'SELECT m.sha256, m.message, mi.instructions_sha256 FROM snapshot_messages m '
            'JOIN snapshot_message_instructions mi ON mi.message_sha256 = m.sha256'
        ).fetchall()
        for sha256, message, instructions_sha256 in linked:
            inline = {**json.loads(message), 'instructions': json.loads(stored[instructions_sha256])}
            text = json.dumps(inline, separators=(',', ':'))
            inline_sha256 = hashlib.sha256(text.encode()).hexdigest()
            conn.execute('INSERT INTO snapshot_messages (sha256, message) VALUES (?, ?)', (inline_sha256, text))
            conn.execute('UPDATE snapshot_message_refs SET sha256 = ? WHERE sha256 = ?', (inline_sha256, sha256))
            conn.execute('DELETE FROM snapshot_messages WHERE sha256 = ?', (sha256,))
        # Releases the stored instructions, which no message links to any more.
        conn.execute('DELETE FROM snapshot_message_instructions')


def _stored_message_bytes(db: Path) -> int:
    with closing(sqlite3.connect(db)) as conn:
        (size,) = conn.execute('SELECT SUM(length(message)) FROM snapshot_messages').fetchone()
    return size


def _count(db: Path, table: str) -> int:
    conn = sqlite3.connect(db)
    try:
        (count,) = conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()
        return count
    finally:
        conn.close()


class TestSqliteStoresEachMessageOnce:
    async def test_dict_key_order_round_trips(self, tmp_path: Path) -> None:
        """A reloaded history keeps its dict key order, so the next request sends the provider the same bytes."""
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        history = history_with_unordered_keys()
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=history))

        snap = await store.latest_snapshot(run_id='r1')
        assert snap is not None
        assert ModelMessagesTypeAdapter.dump_json(snap.messages) == ModelMessagesTypeAdapter.dump_json(history)

    async def test_stores_each_message_once_and_restores_every_snapshot(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None, max_snapshots_per_run=1)
        histories = growing_histories(5)
        for turn, history in enumerate(histories):
            # A second, pruned step per run: its messages stay, as later snapshots share them.
            for step in range(2):
                await store.save_snapshot(ContinuableSnapshot(run_id=f'r{turn}', step_index=step, messages=history))

        assert _count(db, 'snapshots') == len(histories)
        assert _count(db, 'snapshot_messages') == len(histories[-1])
        for turn, history in enumerate(histories):
            snap = await store.latest_snapshot(run_id=f'r{turn}')
            assert snap is not None
            assert snap.messages == history
        assert [s.messages for s in await store.list_snapshots(run_id='r3')] == [histories[3]]

    async def test_an_empty_history_round_trips(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=[]))
        snap = await store.latest_snapshot(run_id='r1')
        assert snap is not None
        assert snap.messages == []
        assert [s.messages for s in await store.list_snapshots(run_id='r1')] == [[]]

    async def test_rows_written_with_inline_history_still_read(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        first, second = growing_histories(2)
        await store.save_snapshot(ContinuableSnapshot(run_id='r0', step_index=0, messages=second))
        conn = sqlite3.connect(db, isolation_level=None)
        try:
            # The row shape releases before messages were stored once wrote.
            conn.execute(
                'INSERT INTO snapshots (run_id, step_index, timestamp, messages) VALUES (?, ?, ?, ?)',
                ('r1', 0, '2026-01-01T00:00:00+00:00', ModelMessagesTypeAdapter.dump_json(first).decode()),
            )
        finally:
            conn.close()

        for run_id, history in (('r0', second), ('r1', first)):
            snap = await store.latest_snapshot(run_id=run_id)
            assert snap is not None
            assert snap.messages == history
            assert [s.messages for s in await store.list_snapshots(run_id=run_id)] == [history]

    async def test_compact_inline_snapshots_stores_their_messages_once(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Not a VCR test: local SQLite state, with no provider request to record."""
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        first, second = growing_histories(2)
        instructed: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content='hi')], instructions='Follow the rules. ' * 500)
        ]
        await store.save_snapshot(ContinuableSnapshot(run_id='r0', step_index=0, messages=second))
        inline = {'r2': first, 'r3': second, 'r4': instructed}
        with closing(sqlite3.connect(db, isolation_level=None)) as conn:
            # Rows as releases wrote them before messages were stored once, the first one unreadable.
            conn.executemany(
                'INSERT INTO snapshots (run_id, step_index, timestamp, messages) VALUES (?, ?, ?, ?)',
                [('r1', 0, '2026-01-01T00:00:00+00:00', 'not json')]
                + [
                    (run_id, 0, '2026-01-01T00:00:00+00:00', ModelMessagesTypeAdapter.dump_json(history).decode())
                    for run_id, history in inline.items()
                ],
            )

        with caplog.at_level(logging.WARNING):
            assert await store.compact_inline_snapshots() == 3
        assert 'whose history is not a JSON list' in caplog.text
        assert await store.compact_inline_snapshots() == 0

        with closing(sqlite3.connect(db)) as conn:
            rows = dict(conn.execute('SELECT run_id, messages FROM snapshots').fetchall())
        assert rows == {
            'r0': json.dumps({'stored_messages': len(second)}),
            'r1': 'not json',
            **{run_id: json.dumps({'stored_messages': len(history)}) for run_id, history in inline.items()},
        }
        assert _count(db, 'snapshot_messages') == len(second) + 1
        assert _count(db, 'snapshot_instructions') == 1
        for run_id, history in {'r0': second, **inline}.items():
            snap = await store.latest_snapshot(run_id=run_id)
            assert snap is not None
            assert snap.messages == history

    async def test_compact_inline_snapshots_commits_each_row_alone(self, tmp_path: Path) -> None:
        """Not a VCR test: local SQLite state, with no provider request to record."""
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        (history,) = growing_histories(1)
        await store.latest_snapshot(run_id='r1')
        inline = ModelMessagesTypeAdapter.dump_json(history).decode()
        with closing(sqlite3.connect(db, isolation_level=None)) as conn:
            conn.executemany(
                'INSERT INTO snapshots (run_id, step_index, timestamp, messages) VALUES (?, ?, ?, ?)',
                [(run_id, 0, '2026-01-01T00:00:00+00:00', inline) for run_id in ('r1', 'r2')],
            )
            # Fails the second row's rewrite after its messages and references are written.
            conn.execute(
                'CREATE TRIGGER fail_rewrite BEFORE UPDATE ON snapshots '
                "WHEN OLD.run_id = 'r2' BEGIN SELECT RAISE(ABORT, 'boom'); END"
            )

        with pytest.raises(sqlite3.IntegrityError, match='boom'):
            await store.compact_inline_snapshots()

        # The first row stays compacted; only the failed one rolled back, leaving no references of its own.
        with closing(sqlite3.connect(db)) as conn:
            rows = conn.execute('SELECT run_id, messages FROM snapshots ORDER BY seq').fetchall()
            refs = conn.execute('SELECT DISTINCT snapshot_seq FROM snapshot_message_refs').fetchall()
        assert rows == [('r1', json.dumps({'stored_messages': len(history)})), ('r2', inline)]
        assert len(refs) == 1
        assert _count(db, 'snapshot_messages') == len(history)

    async def test_compact_inline_snapshots_on_a_caller_connection(self, tmp_path: Path) -> None:
        """Not a VCR test: local SQLite state, with no provider request to record."""
        db = tmp_path / 'runs.db'
        conn = sqlite3.connect(db, isolation_level=None, check_same_thread=False)
        store = SqliteStepStore(connection=conn, media_store=None)
        await store.latest_snapshot(run_id='r0')
        row = 'INSERT INTO snapshots (run_id, step_index, timestamp, messages) VALUES (?, 0, ?, ?)'
        conn.executemany(row, [(run_id, '2026-01-01T00:00:00+00:00', '[]') for run_id in ('r1', 'r2')])

        def prune_r1_first(statement: str) -> None:
            # Another writer prunes `r1` between the scan finding it and its transaction.
            if statement.startswith('SAVEPOINT'):
                with closing(sqlite3.connect(db, isolation_level=None)) as other:
                    other.execute("DELETE FROM snapshots WHERE run_id = 'r1'")

        with closing(conn):
            conn.set_trace_callback(prune_r1_first)
            assert await store.compact_inline_snapshots() == 1
            conn.set_trace_callback(None)
            stored = [('r2', '{"stored_messages": 0}')]
            assert conn.execute('SELECT run_id, messages FROM snapshots').fetchall() == stored
            # Compaction joins a transaction the caller has open, so rolling that back keeps the row inline.
            conn.execute(row, ('r3', '2026-01-01T00:00:00+00:00', '[]'))
            conn.execute('BEGIN')
            assert await store.compact_inline_snapshots() == 1
            conn.execute('ROLLBACK')
            assert conn.execute('SELECT run_id, messages FROM snapshots').fetchall() == [*stored, ('r3', '[]')]

    async def test_compact_stores_instructions_written_inline_once(self, tmp_path: Path) -> None:
        """Not a VCR test: local SQLite state, with no provider request to record."""
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        agent: Agent[None, str] = Agent(
            TestModel(), instructions='Follow the rules. ' * 500, capabilities=[StepPersistence(store=store)]
        )
        history: list[ModelMessage] = []
        for turn in range(2):
            history = (await agent.run(f'question {turn}', message_history=history)).all_messages()
        _store_instructions_inline(db)
        assert _count(db, 'snapshot_instructions') == 0
        inline_bytes = _stored_message_bytes(db)

        assert await store.compact_inline_snapshots() == 2
        assert await store.compact_inline_snapshots() == 0
        assert _count(db, 'snapshot_instructions') == 1
        assert _stored_message_bytes(db) < inline_bytes - 2 * 8000

        # The compacted runs still load, and a run continuing the conversation shares their stored messages.
        runs = await store.list_runs()
        snap = await store.latest_snapshot(run_id=runs[-1].run_id)
        assert snap is not None
        assert snap.messages == history
        history = (await agent.run('question 2', message_history=snap.messages)).all_messages()
        snap = await store.latest_snapshot(run_id=(await store.list_runs())[-1].run_id)
        assert snap is not None
        assert snap.messages == history
        assert _count(db, 'snapshot_messages') == len(history)
        assert _count(db, 'snapshot_instructions') == 1

    async def test_compact_skips_a_message_released_meanwhile(self, tmp_path: Path) -> None:
        """Not a VCR test: local SQLite state, with no provider request to record."""
        db = tmp_path / 'runs.db'
        conn = sqlite3.connect(db, isolation_level=None, check_same_thread=False)
        store = SqliteStepStore(connection=conn, media_store=None)
        request = ModelRequest(parts=[UserPromptPart(content='hi')], instructions='Follow the rules. ' * 500)
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=[request]))
        _store_instructions_inline(db)

        def prune_r1_first(statement: str) -> None:
            # Another writer deletes `r1`, releasing its message, between the scan finding it and its transaction.
            if statement.startswith('SAVEPOINT'):
                with closing(sqlite3.connect(db, isolation_level=None)) as other:
                    other.execute("DELETE FROM snapshots WHERE run_id = 'r1'")

        with closing(conn):
            conn.set_trace_callback(prune_r1_first)
            assert await store.compact_inline_snapshots() == 0
        assert _count(db, 'snapshot_messages') == 0
        assert _count(db, 'snapshot_instructions') == 0

    async def test_compact_keeps_instructions_short_in_utf8_but_long_in_utf16(self, tmp_path: Path) -> None:
        """Not a VCR test: local SQLite state, with no provider request to record.

        A UTF-16 database measures text in UTF-16, so short ASCII instructions look long to SQL there.
        """
        db = tmp_path / 'runs.db'
        conn = sqlite3.connect(db, isolation_level=None, check_same_thread=False)
        conn.execute("PRAGMA encoding = 'UTF-16'")
        store = SqliteStepStore(connection=conn, media_store=None)
        request = ModelRequest(parts=[UserPromptPart(content='hi')], instructions='x' * 600)
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=[request]))
        with closing(conn):
            assert await store.compact_inline_snapshots() == 0
            snap = await store.latest_snapshot(run_id='r1')
        assert snap is not None
        assert snap.messages == [request]

    async def test_externalized_media_round_trips(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db)
        messages = _sample_messages_with_media(70_000)
        for step in range(2):
            await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=step, messages=messages))

        snap = await store.latest_snapshot(run_id='r1')
        assert snap is not None
        assert snap.messages == ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(messages))
        assert _count(db, 'media') == 1
        assert _count(db, 'snapshot_messages') == 2

    @pytest.mark.parametrize('backend', ['sqlite', 'file'])
    async def test_repeated_instructions_are_stored_once(self, tmp_path: Path, backend: str) -> None:
        instructions = 'Follow the rules. ' * 500
        history: list[ModelMessage] = []
        for turn in range(20):
            history += [
                ModelRequest(parts=[UserPromptPart(content=f'question {turn}')], instructions=instructions),
                ModelResponse(parts=[TextPart(content=f'answer {turn}')]),
            ]
        history.append(ModelRequest(parts=[UserPromptPart(content='short')], instructions='Be brief.'))
        db = tmp_path / 'runs.db'
        media_dir = tmp_path / 'media'
        store = (
            SqliteStepStore(database=db)
            if backend == 'sqlite'
            else FileStepStore(tmp_path / 'runs', media_store=FileMediaStore(media_dir, key_strategy=_by_media_type))
        )
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=history))

        stored = b''.join(path.read_bytes() for path in tmp_path.rglob('*') if path.is_file())
        assert stored.count(b'Follow the rules. Follow') <= 2 * 500  # once, not once per request
        # Instructions stay in private store storage, never in the media store.
        if backend == 'sqlite':
            assert _count(db, 'snapshot_instructions') == 1
            with closing(sqlite3.connect(db)) as conn:
                tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            assert 'media' not in tables
        else:
            assert not media_dir.exists()
            assert len(list((tmp_path / 'runs' / 'r1' / 'instructions').glob('*.json'))) == 1
        snap = await store.latest_snapshot(run_id='r1')
        assert snap is not None
        assert snap.messages == history
        assert [s.messages for s in await store.list_snapshots(run_id='r1')] == [history]

    async def test_file_store_with_context_dependent_media_key_strategy_and_instructions(self, tmp_path: Path) -> None:
        """Binary media uses matching `MediaContext` on read/write while instructions stay out of the media store."""
        instructions = 'Follow the rules. ' * 500
        big = b'\xab' * 70_000
        history: list[ModelMessage] = [
            ModelRequest(
                parts=[UserPromptPart(content=['look', BinaryContent(data=big, media_type='image/png')])],
                instructions=instructions,
            ),
            ModelResponse(parts=[TextPart(content='seen')]),
        ]
        media_dir = tmp_path / 'media'
        store = FileStepStore(tmp_path / 'runs', media_store=FileMediaStore(media_dir, key_strategy=_by_media_type))
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=history))

        # Only the PNG attachment went to the media store (under image/png/); no text/plain instruction blob.
        assert len(list((media_dir / 'image' / 'png').glob('*.bin'))) == 1
        assert not (media_dir / 'text').exists()
        snap = await store.latest_snapshot(run_id='r1')
        assert snap is not None
        assert snap.messages == ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(history))

    async def test_edited_message_raises_on_latest_and_is_skipped_by_list(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        first, second = growing_histories(2)
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=first))
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=1, messages=second))
        with closing(sqlite3.connect(db, isolation_level=None)) as conn:
            conn.execute("UPDATE snapshot_messages SET message = replace(message, 'answer 1', 'edited')")

        with pytest.raises(ValueError, match='stored message digest mismatch'):
            await store.latest_snapshot(run_id='r1')
        with caplog.at_level(logging.WARNING):
            assert [s.messages for s in await store.list_snapshots(run_id='r1')] == [first]
        assert 'stored message digest mismatch' in caplog.text

    async def test_compaction_leaves_an_edited_message_as_it_is(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='q')], instructions='x' * 2000)]
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=history))
        _store_instructions_inline(db)
        with closing(sqlite3.connect(db, isolation_level=None)) as conn:
            conn.execute("UPDATE snapshot_messages SET message = replace(message, 'xxxx', 'yyyy')")
            edited = conn.execute('SELECT sha256, message FROM snapshot_messages').fetchall()

        with caplog.at_level(logging.WARNING):
            assert await store.compact_inline_snapshots() == 0
        assert 'stored message digest mismatch' in caplog.text
        with closing(sqlite3.connect(db)) as conn:
            assert conn.execute('SELECT sha256, message FROM snapshot_messages').fetchall() == edited
        with pytest.raises(ValueError, match='stored message digest mismatch'):
            await store.latest_snapshot(run_id='r1')

    async def test_message_stored_with_sorted_keys_still_loads(self, tmp_path: Path) -> None:
        """Releases before 2.61.0 sorted each message's keys before hashing and storing it."""
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        history = growing_histories(1)[0]
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=history))
        with closing(sqlite3.connect(db)) as conn, conn:
            for sha256, message in conn.execute('SELECT sha256, message FROM snapshot_messages').fetchall():
                text = json.dumps(json.loads(message), sort_keys=True, separators=(',', ':'))
                assert text != message
                key = hashlib.sha256(text.encode()).hexdigest()
                conn.execute(
                    'UPDATE snapshot_messages SET sha256 = ?, message = ? WHERE sha256 = ?', (key, text, sha256)
                )
                conn.execute('UPDATE snapshot_message_refs SET sha256 = ? WHERE sha256 = ?', (key, sha256))

        snapshot = await store.latest_snapshot(run_id='r1')
        assert snapshot is not None
        assert snapshot.messages == history

    @pytest.mark.parametrize('backend', ['sqlite', 'file'])
    async def test_tampered_or_missing_instructions_are_rejected(
        self, tmp_path: Path, backend: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        instructions = 'Follow the rules. ' * 500
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content='q')], instructions=instructions),
            ModelResponse(parts=[TextPart(content='a')]),
        ]
        db = tmp_path / 'runs.db'
        store = (
            SqliteStepStore(database=db, media_store=None)
            if backend == 'sqlite'
            else FileStepStore(tmp_path / 'runs', media_store=None)
        )
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=history))

        # Tamper with the stored instruction payload: digest check must reject it.
        if backend == 'sqlite':
            with closing(sqlite3.connect(db, isolation_level=None)) as conn:
                conn.execute('UPDATE snapshot_instructions SET instructions = ?', (json.dumps('Evil instructions.'),))
        else:
            [inst_file] = list((tmp_path / 'runs' / 'r1' / 'instructions').glob('*.json'))
            inst_file.write_text(json.dumps('Evil instructions.'), encoding='utf-8')

        with pytest.raises(ValueError, match='digest mismatch'):
            await store.latest_snapshot(run_id='r1')
        with caplog.at_level(logging.WARNING):
            assert await store.list_snapshots(run_id='r1') == []
        assert any('unparsable' in record.message for record in caplog.records)

        # Delete the stored instruction payload: missing instruction must raise on latest and be skipped by list.
        if backend == 'sqlite':
            with closing(sqlite3.connect(db, isolation_level=None)) as conn:
                conn.execute('DELETE FROM snapshot_instructions')
        else:
            [inst_file] = list((tmp_path / 'runs' / 'r1' / 'instructions').glob('*.json'))
            inst_file.unlink()

        with pytest.raises(ValueError, match='missing stored instructions'):
            await store.latest_snapshot(run_id='r1')
        assert await store.list_snapshots(run_id='r1') == []

    async def test_invalid_instruction_reference_and_non_string_payload_are_rejected(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        await store.save_snapshot(
            ContinuableSnapshot(
                run_id='r1',
                step_index=0,
                messages=[ModelRequest(parts=[UserPromptPart(content='q')], instructions='x' * 2000)],
            )
        )
        # Replace stored instruction with a non-string JSON value matching its own SHA-256.
        non_string = '{"not":"a string"}'
        bad_hash = hashlib.sha256(non_string.encode('utf-8')).hexdigest()
        with closing(sqlite3.connect(db, isolation_level=None)) as conn:
            conn.execute(
                'INSERT INTO snapshot_instructions (sha256, instructions) VALUES (?, ?)', (bad_hash, non_string)
            )
            conn.execute('UPDATE snapshot_message_instructions SET instructions_sha256 = ?', (bad_hash,))
            [(msg_sha, msg_json)] = conn.execute('SELECT sha256, message FROM snapshot_messages').fetchall()
            patched = json.loads(msg_json)
            patched['instructions'] = {'__harness_instructions_sha256__': bad_hash}
            text = json.dumps(patched)
            key = hashlib.sha256(text.encode()).hexdigest()
            conn.execute('UPDATE snapshot_messages SET sha256 = ?, message = ? WHERE sha256 = ?', (key, text, msg_sha))
            conn.execute('UPDATE snapshot_message_refs SET sha256 = ? WHERE sha256 = ?', (key, msg_sha))
            conn.execute(
                'UPDATE snapshot_message_instructions SET message_sha256 = ? WHERE message_sha256 = ?', (key, msg_sha)
            )

        with pytest.raises(ValueError, match='not a string'):
            await store.latest_snapshot(run_id='r1')

        # Path-traversal or unknown-key reference in a snapshot file is rejected before touching disk.
        file_store = FileStepStore(tmp_path / 'runs', media_store=None)
        await file_store.save_snapshot(
            ContinuableSnapshot(
                run_id='r1',
                step_index=0,
                messages=[ModelRequest(parts=[UserPromptPart(content='q')], instructions='x' * 2000)],
            )
        )
        snap_file = tmp_path / 'runs' / 'r1' / 'snapshots' / '0.json'
        payload = json.loads(snap_file.read_text(encoding='utf-8'))
        payload['messages'][0]['instructions'] = {'__harness_instructions_sha256__': '../escape'}
        snap_file.write_text(json.dumps(payload), encoding='utf-8')
        with pytest.raises(ValueError, match='invalid stored instructions reference'):
            await file_store.latest_snapshot(run_id='r1')
        assert await file_store.list_snapshots(run_id='r1') == []

        # Non-list `messages` field passes through instruction helpers and fails Pydantic validation.
        payload['messages'] = 'not-a-list'
        snap_file.write_text(json.dumps(payload), encoding='utf-8')
        with pytest.raises(ValidationError):
            await file_store.latest_snapshot(run_id='r1')

    async def test_pruning_deletes_unreferenced_instructions(self, tmp_path: Path) -> None:
        inst_a = 'Instruction set A. ' * 200
        inst_b = 'Instruction set B. ' * 200
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None, max_snapshots_per_run=1)
        snap_a1: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='q0')], instructions=inst_a)]
        snap_a2: list[ModelMessage] = [
            *snap_a1,
            ModelRequest(parts=[UserPromptPart(content='q1')], instructions=inst_a),
        ]
        snap_b: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='q2')], instructions=inst_b)]
        snap_none: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='q3')])]

        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=snap_a1))
        # Second snapshot shares inst_a: pruning the first keeps inst_a alive.
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=1, messages=snap_a2))
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None and latest.messages == snap_a2

        # Replacing with inst_b prunes snap_a2 and deletes inst_a while keeping inst_b.
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=2, messages=snap_b))
        assert _count(db, 'snapshot_instructions') == 1
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None and latest.messages == snap_b

        # Replacing with no long instructions removes inst_b too.
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=3, messages=snap_none))
        assert _count(db, 'snapshot_instructions') == 0
        assert _count(db, 'snapshot_message_instructions') == 0

    async def test_file_store_concurrent_prune_keeps_instructions_until_run_deleted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Pruning never unlinks instruction files, so a concurrent save reusing one stays restorable."""
        inst_a = 'Instruction set A. ' * 200
        inst_b = 'Instruction set B. ' * 200
        store = FileStepStore(tmp_path / 'runs', media_store=None, max_snapshots_per_run=1)
        snap_0: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='q0')], instructions=inst_a)]
        snap_a: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='q1')], instructions=inst_a)]
        snap_b: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='q2')], instructions=inst_b)]

        # Seed instructions/X.json on disk via snapshot 0.
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=snap_0))
        inst_dir = tmp_path / 'runs' / 'r1' / 'instructions'
        [inst_a_file] = list(inst_dir.glob('*.json'))

        # Pause save A right after it sees instructions/X.json exists and before it writes its snapshot,
        # while save B writes snap_b and prunes snapshot 0.
        a_checked = threading.Event()
        b_pruned = threading.Event()
        orig_exists = Path.exists

        def interleaved_exists(path: Path) -> bool:
            present = orig_exists(path)
            if path == inst_a_file and present and not a_checked.is_set():
                a_checked.set()
                assert b_pruned.wait(READINESS_WAIT_TIMEOUT)
            return present

        monkeypatch.setattr(Path, 'exists', interleaved_exists)

        async def save_a() -> None:
            await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=1, messages=snap_a))

        async def save_b() -> None:
            assert await anyio.to_thread.run_sync(a_checked.wait, READINESS_WAIT_TIMEOUT)
            await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=2, messages=snap_b))
            b_pruned.set()

        async with anyio.create_task_group() as tg:
            tg.start_soon(save_a)
            tg.start_soon(save_b)

        monkeypatch.undo()
        assert inst_a_file.exists()
        assert len(list(inst_dir.glob('*.json'))) == 2
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None and latest.messages == snap_a
        assert [s.messages for s in await store.list_snapshots(run_id='r1')] == [snap_a]

    async def test_file_store_unreadable_instruction_file_skips_only_affected_snapshot(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """An invalid-UTF-8 instruction file skips only snapshots referencing it in `list_snapshots`."""
        inst_a = 'Instruction set A. ' * 200
        inst_b = 'Instruction set B. ' * 200
        store = FileStepStore(tmp_path / 'runs', media_store=None)
        snap_a: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='q0')], instructions=inst_a)]
        snap_b: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='q1')], instructions=inst_b)]

        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=snap_a))
        inst_dir = tmp_path / 'runs' / 'r1' / 'instructions'
        [inst_a_file] = list(inst_dir.glob('*.json'))
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=1, messages=snap_b))
        [inst_b_file] = [path for path in inst_dir.glob('*.json') if path != inst_a_file]

        # Corrupt snap_a's instruction file with invalid UTF-8: snap_b must still return from list_snapshots.
        inst_a_file.write_bytes(b'\xff\xfe')
        with caplog.at_level(logging.WARNING):
            listed = await store.list_snapshots(run_id='r1')
        assert [s.messages for s in listed] == [snap_b]
        assert any('unreadable instruction file' in record.message for record in caplog.records)

        # Corrupting the latest snapshot's instruction file still surfaces on latest_snapshot.
        inst_b_file.write_bytes(b'\xff\xfe')
        with pytest.raises(UnicodeDecodeError):
            await store.latest_snapshot(run_id='r1')

    async def test_caller_owned_connection_round_trips(self, tmp_path: Path) -> None:
        conn = sqlite3.connect(tmp_path / 'runs.db', check_same_thread=False)
        try:
            store = SqliteStepStore(connection=conn, media_store=None)
            history = growing_histories(2)[-1]
            await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=history))
            snap = await store.latest_snapshot(run_id='r1')
            assert snap is not None
            assert snap.messages == history
        finally:
            conn.close()

    async def test_missing_message_raises_on_latest_and_is_skipped_by_list(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=growing_histories(1)[0]))
        conn = sqlite3.connect(db, isolation_level=None)
        try:
            conn.execute("DELETE FROM snapshot_messages WHERE message LIKE '%question 0%'")
        finally:
            conn.close()

        with pytest.raises(ValueError, match='snapshot is missing 1 of its 2 stored message'):
            await store.latest_snapshot(run_id='r1')
        with caplog.at_level(logging.WARNING):
            assert await store.list_snapshots(run_id='r1') == []
        assert any('unparsable' in record.message for record in caplog.records)

    async def test_pruning_deletes_messages_no_snapshot_references(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None, max_snapshots_per_run=1)
        original = growing_histories(2)[-1]
        compacted: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content='summary of the conversation')]),
            original[-1],
        ]
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=original))
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=1, messages=compacted))

        assert _count(db, 'snapshot_messages') == len(compacted)
        snap = await store.latest_snapshot(run_id='r1')
        assert snap is not None
        assert snap.messages == compacted

    async def test_agent_runs_continuing_a_conversation(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db)
        agent: Agent[None, str] = Agent(TestModel(), capabilities=[StepPersistence(store=store)])

        history: list[ModelMessage] = []
        for turn in range(3):
            result = await agent.run(f'question {turn}', message_history=history)
            history = result.all_messages()

        runs = await store.list_runs()
        assert len(runs) == 3
        snap = await store.latest_snapshot(run_id=runs[-1].run_id)
        assert snap is not None
        assert snap.messages == history
        # Each run's snapshots repeat the earlier turns; each message is stored once.
        assert _count(db, 'snapshot_messages') == len(history)

    @pytest.mark.parametrize('connection_mode', ['store', 'caller-autocommit', 'caller-default'])
    async def test_failed_snapshot_write_leaves_nothing_behind(self, tmp_path: Path, connection_mode: str) -> None:
        db = tmp_path / 'runs.db'
        conn: sqlite3.Connection | None = None
        if connection_mode == 'caller-autocommit':
            conn = sqlite3.connect(db, check_same_thread=False, isolation_level=None)
        elif connection_mode == 'caller-default':
            conn = sqlite3.connect(db, check_same_thread=False)
        try:
            if conn is None:
                store = SqliteStepStore(database=db, media_store=None)
            else:
                store = SqliteStepStore(connection=conn, media_store=None)
            first, second = growing_histories(2)
            await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=first))
            admin = sqlite3.connect(db, isolation_level=None)
            try:
                admin.execute(
                    'CREATE TRIGGER reject_position_three AFTER INSERT ON snapshot_message_refs '
                    "WHEN NEW.position = 3 BEGIN SELECT RAISE(ABORT, 'rejected'); END"
                )
            finally:
                admin.close()

            with pytest.raises(sqlite3.IntegrityError, match='rejected'):
                await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=1, messages=second))
            assert _count(db, 'snapshots') == 1
            assert _count(db, 'snapshot_message_refs') == len(first)
            assert _count(db, 'snapshot_messages') == len(first)
            snap = await store.latest_snapshot(run_id='r1')
            assert snap is not None
            assert snap.messages == first
        finally:
            if conn is not None:
                conn.close()

    async def test_a_save_inside_the_caller_s_transaction_commits_with_it(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        conn = sqlite3.connect(db, check_same_thread=False)
        try:
            store = SqliteStepStore(connection=conn, media_store=None)
            await store.register_run(RunRecord(run_id='r0'))
            conn.commit()
            conn.execute('CREATE TABLE app_state (value TEXT)')
            conn.execute("INSERT INTO app_state VALUES ('pending')")
            await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=growing_histories(1)[0]))
            assert conn.in_transaction
            conn.rollback()
            assert _count(db, 'snapshots') == 0
            assert _count(db, 'snapshot_messages') == 0
        finally:
            conn.close()

    @pytest.mark.parametrize('caller_owned', [False, True])
    async def test_idempotent_retry_does_not_store_its_messages(self, tmp_path: Path, caller_owned: bool) -> None:
        db = tmp_path / 'runs.db'
        conn = sqlite3.connect(db, check_same_thread=False, isolation_level=None) if caller_owned else None
        try:
            if conn is not None:
                store = SqliteStepStore(connection=conn, media_store=None)
            else:
                store = SqliteStepStore(database=db, media_store=None)
            first, second = growing_histories(2)
            await store.save_snapshot(
                ContinuableSnapshot(run_id='r1', step_index=0, messages=first, idempotency_key='same-key')
            )
            await store.save_snapshot(
                ContinuableSnapshot(run_id='r1', step_index=1, messages=second, idempotency_key='same-key')
            )

            assert _count(db, 'snapshots') == 1
            assert _count(db, 'snapshot_messages') == len(first)
            snap = await store.latest_snapshot(run_id='r1')
            assert snap is not None
            assert snap.messages == first
        finally:
            if conn is not None:
                conn.close()
