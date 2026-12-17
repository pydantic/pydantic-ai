"""`SqliteStepStore` stores a run's earlier snapshots as deltas of later ones.

Unit tests, not VCR tests: this is local SQLite snapshot bookkeeping that sends no model request. Every test checks
what the store reads back against an `InMemoryStepStore` given the same snapshots, which keeps each one whole.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    SqliteStepStore,
    StepPersistence,
)
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY
from tests.harness.step_persistence._histories import growing_histories


class RecordingStore(SqliteStepStore):
    """Keeps every snapshot it is asked to save, so a test can save them to another store too."""

    def __init__(self, database: Path, max_snapshots_per_run: int | None = None) -> None:
        super().__init__(database=database, media_store=None, max_snapshots_per_run=max_snapshots_per_run)
        self.saved: list[ContinuableSnapshot] = []

    async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
        self.saved.append(snapshot)
        await super().save_snapshot(snapshot)


def _call_lookup(times: int) -> Callable[[list[ModelMessage], AgentInfo], ModelResponse]:
    """A `FunctionModel` function calling `lookup` `times` times, then finishing."""
    calls = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        if calls == times:
            return ModelResponse(parts=[TextPart('done')])
        calls += 1
        return ModelResponse(parts=[ToolCallPart('lookup', {'q': f'q-{calls}'}, tool_call_id=f'call-{calls}')])

    return respond


async def _run(
    store: RecordingStore,
    *,
    steps: int,
    history: list[ModelMessage] | None = None,
    capture_frontier: bool = False,
    compact_at: int | None = None,
    run_id: str = 'r1',
) -> list[ModelMessage]:
    agent = Agent(
        FunctionModel(_call_lookup(steps)),
        deps_type=type(None),
        capabilities=[StepPersistence(store=store, run_id=run_id, capture_frontier=capture_frontier)],
    )

    @agent.tool
    def lookup(ctx: RunContext[None], q: str) -> str:
        if q == f'q-{compact_at}':
            # Compaction: the history is replaced by a summary and the pending tool call.
            ctx.messages[:] = [ModelRequest(parts=[UserPromptPart(content='summary')]), ctx.messages[-1]]
        return q

    result = await agent.run('start', message_history=history, usage_limits=UsageLimits(request_limit=None))
    return result.all_messages()


async def _expected(saved: list[ContinuableSnapshot], max_snapshots_per_run: int | None = None) -> InMemoryStepStore:
    expected = InMemoryStepStore(max_snapshots_per_run=max_snapshots_per_run)
    for snapshot in saved:
        await expected.save_snapshot(snapshot)
    return expected


async def _assert_reads_match(store: SqliteStepStore, expected: InMemoryStepStore, run_id: str = 'r1') -> None:
    for include_interrupted in (False, True):
        assert await store.list_snapshots(run_id=run_id, include_interrupted=include_interrupted) == (
            await expected.list_snapshots(run_id=run_id, include_interrupted=include_interrupted)
        )
        assert await store.latest_snapshot(run_id=run_id, include_interrupted=include_interrupted) == (
            await expected.latest_snapshot(run_id=run_id, include_interrupted=include_interrupted)
        )


def _ref_count(db: Path) -> int:
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute('SELECT COUNT(*) FROM snapshot_message_refs').fetchone()[0]


def _whole_snapshots(db: Path) -> dict[int, bool]:
    """Whether each snapshot row references every message it stored, as builds without deltas need to read it."""
    with closing(sqlite3.connect(db)) as conn:
        return {
            seq: json.loads(messages)['stored_messages'] == count
            for seq, messages, count in conn.execute(
                'SELECT s.seq, s.messages, (SELECT COUNT(*) FROM snapshot_message_refs r WHERE r.snapshot_seq = s.seq) '
                "FROM snapshots s WHERE s.messages LIKE '{%' ORDER BY s.seq"
            )
        }


def _newest_seqs(db: Path) -> set[int]:
    """The newest snapshot of each run, and its newest `complete` one: the rows `latest_snapshot` reads."""
    with closing(sqlite3.connect(db)) as conn:
        return {
            seq
            for (seq,) in conn.execute(
                'SELECT MAX(seq) FROM snapshots GROUP BY run_id UNION '
                "SELECT MAX(seq) FROM snapshots WHERE state = 'complete' GROUP BY run_id"
            )
        }


class TestSnapshotDeltas:
    async def test_references_grow_with_history_not_snapshots_times_history(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = RecordingStore(db)
        history = growing_histories(225)[-1]
        messages = await _run(store, steps=49, history=history)

        # A snapshot after each of the 49 tool calls, and one of the final history.
        assert len(store.saved) == 50
        assert len(messages) == 550
        full_copies = sum(len(snapshot.messages) for snapshot in store.saved)
        assert full_copies == 25_099
        # The newest snapshot's 550 references, plus the one message each earlier snapshot doesn't share:
        # the pending request, which the run stamps before sending.
        assert _ref_count(db) == 599
        await _assert_reads_match(store, await _expected(store.saved))
        assert (await store.latest_snapshot(run_id='r1')) == store.saved[-1]

    @pytest.mark.parametrize('max_snapshots_per_run', [None, 1, 3])
    async def test_interrupted_frontier_snapshots_keep_every_read_whole(
        self, tmp_path: Path, max_snapshots_per_run: int | None
    ) -> None:
        db = tmp_path / 'runs.db'
        store = RecordingStore(db, max_snapshots_per_run=max_snapshots_per_run)
        await _run(store, steps=8, capture_frontier=True)

        assert {snapshot.state for snapshot in store.saved} == {'complete', 'interrupted'}
        await _assert_reads_match(store, await _expected(store.saved, max_snapshots_per_run))
        whole = _whole_snapshots(db)
        # Builds that predate deltas read only these rows through `latest_snapshot`.
        assert all(whole[seq] for seq in _newest_seqs(db))
        if max_snapshots_per_run is None:
            assert not all(whole.values())

    @pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
    async def test_snapshots_from_before_a_compaction_keep_their_messages(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = RecordingStore(db)
        await _run(store, steps=6, history=growing_histories(3)[-1], compact_at=4)

        await _assert_reads_match(store, await _expected(store.saved))
        snapshots = await store.list_snapshots(run_id='r1')
        texts = [
            [
                part.content
                for message in snapshot.messages
                for part in message.parts
                if isinstance(part, UserPromptPart)
            ]
            for snapshot in snapshots
        ]
        assert texts[0] == ['question 0', 'question 1', 'question 2', 'start']
        assert texts[-1] == ['summary']

    async def test_deleting_a_snapshot_others_build_on_keeps_them_whole(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = RecordingStore(db)
        await _run(store, steps=6, capture_frontier=True)
        whole = _whole_snapshots(db)
        assert not all(whole.values())

        # Another process deletes a snapshot the one before it is a delta of.
        with closing(sqlite3.connect(db)) as conn:
            seqs = [seq for (seq,) in conn.execute('SELECT seq FROM snapshots ORDER BY seq')]
            middle = seqs[len(seqs) // 2]
            conn.execute('DELETE FROM snapshots WHERE seq = ?', (middle,))
            conn.commit()
        kept = [snapshot for seq, snapshot in zip(seqs, store.saved) if seq != middle]
        await _assert_reads_match(store, await _expected(kept))

        # Then the rest but the first, newest first, so each delta's base goes before it does.
        with closing(sqlite3.connect(db)) as conn:
            for seq in reversed(seqs[1:]):
                conn.execute('DELETE FROM snapshots WHERE seq = ?', (seq,))
            conn.commit()
        await _assert_reads_match(store, await _expected(store.saved[:1]))
        assert _ref_count(db) == len(store.saved[0].messages)

        with closing(sqlite3.connect(db)) as conn:
            conn.execute('DELETE FROM snapshots')
            conn.commit()
            assert conn.execute('SELECT COUNT(*) FROM snapshot_messages').fetchone()[0] == 0
        assert _ref_count(db) == 0

    async def test_rows_written_before_deltas_still_read_beside_new_ones(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        old = RecordingStore(db)
        for snapshot in growing_histories(3):
            # A direct save references the whole history, as every save did before deltas.
            await old.save_snapshot(ContinuableSnapshot(run_id='old', step_index=len(snapshot), messages=snapshot))
        inline_history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='inline')])]
        # Make the database look like one an older build created: no delta columns, index or trigger.
        with closing(sqlite3.connect(db)) as conn:
            conn.executescript(
                """
                DROP TRIGGER snapshots_rebase_dependents;
                DROP INDEX idx_snapshots_base;
                ALTER TABLE snapshots DROP COLUMN base_seq;
                ALTER TABLE snapshots DROP COLUMN prefix_len;
                """
            )
            # A row written before messages were stored once holds its history inline.
            conn.execute(
                'INSERT INTO snapshots (run_id, step_index, timestamp, state, messages) VALUES (?, ?, ?, ?, ?)',
                (
                    'inline',
                    0,
                    old.saved[0].timestamp.isoformat(),
                    'complete',
                    ModelMessagesTypeAdapter.dump_json(inline_history).decode(),
                ),
            )
            conn.commit()

        store = RecordingStore(db)
        await _run(store, steps=4, capture_frontier=True, run_id='new')
        # Opening the database again finds the columns already there.
        again = SqliteStepStore(database=db, media_store=None)
        await _assert_reads_match(again, await _expected(old.saved), run_id='old')
        await _assert_reads_match(again, await _expected(store.saved), run_id='new')
        inline = await again.list_snapshots(run_id='inline')
        assert [snapshot.messages for snapshot in inline] == [inline_history]
        whole = _whole_snapshots(db)
        assert [whole[seq] for seq in sorted(whole)[:3]] == [True, True, True]
