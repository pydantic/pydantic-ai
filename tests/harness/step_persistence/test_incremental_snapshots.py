"""`SqliteStepStore` and `StepPersistence` serialize only what a step added to the history."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    SqliteStepStore,
    StepPersistence,
    _messages as messages_module,
    _store as store_module,
)
from tests.harness.step_persistence._histories import growing_histories, lookup_twice


@pytest.fixture
def serialized(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The number of messages each store write serialized and hashed."""
    counts: list[int] = []
    real = messages_module.keyed_messages

    def counting(messages: list[object]) -> list[tuple[str, str]]:
        counts.append(len(messages))
        return real(messages)

    monkeypatch.setattr(store_module, 'keyed_messages', counting)
    return counts


def _rows(db: Path) -> tuple[list[tuple[object, ...]], list[tuple[object, ...]]]:
    with closing(sqlite3.connect(db)) as conn:
        refs = conn.execute('SELECT * FROM snapshot_message_refs ORDER BY snapshot_seq, position').fetchall()
        stored = conn.execute('SELECT * FROM snapshot_messages ORDER BY sha256').fetchall()
    return refs, stored


def _snapshot(messages: list[ModelMessage], step: int = 0, run_id: str = 'r1') -> ContinuableSnapshot:
    return ContinuableSnapshot(run_id=run_id, step_index=step, messages=messages)


async def _save_incremental(store: SqliteStepStore, snapshot: ContinuableSnapshot, unchanged_prefix: int) -> None:
    """Save the way `StepPersistence` does, which knows how many leading messages are unchanged."""
    await store._save_snapshot_incremental(snapshot, unchanged_prefix)  # pyright: ignore[reportPrivateUsage]


class TestIncrementalSnapshots:
    async def test_each_save_serializes_only_the_new_messages(self, tmp_path: Path, serialized: list[int]) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        histories = growing_histories(5)
        for step, history in enumerate(histories):
            await _save_incremental(store, _snapshot(history, step), 2 * step)
        assert serialized == [2, 2, 2, 2, 2]
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == histories[-1]

    async def test_stored_rows_match_a_store_that_serializes_everything(self, tmp_path: Path) -> None:
        incremental = SqliteStepStore(database=tmp_path / 'incremental.db')
        histories = growing_histories(4)
        for step, history in enumerate(histories):
            await _save_incremental(incremental, _snapshot(history, step), 2 * step)
        for step, history in enumerate(histories):
            # `save_snapshot` serializes the whole history.
            await SqliteStepStore(database=tmp_path / 'full.db').save_snapshot(_snapshot(history, step))
        assert _rows(tmp_path / 'incremental.db') == _rows(tmp_path / 'full.db')

    async def test_save_snapshot_serializes_everything_and_sees_in_place_changes(
        self, tmp_path: Path, serialized: list[int]
    ) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        history = growing_histories(2)[-1]
        await store.save_snapshot(_snapshot(history))
        last = history[-1]
        assert isinstance(last, ModelResponse)
        last.parts = [TextPart(content='changed in place')]
        await store.save_snapshot(_snapshot(history, 1))
        assert serialized == [4, 4]
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == history
        assert isinstance(latest.messages[-1], ModelResponse)
        assert latest.messages[-1].parts == [TextPart(content='changed in place')]

    async def test_a_direct_save_in_between_makes_the_next_incremental_save_full(
        self, tmp_path: Path, serialized: list[int]
    ) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        first, second, third = growing_histories(3)
        await _save_incremental(store, _snapshot(first), 0)
        await store.save_snapshot(_snapshot(second, 1))
        await _save_incremental(store, _snapshot(third, 2), 4)
        assert serialized == [2, 4, 6]

    async def test_saves_survive_the_previous_snapshot_being_pruned(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None, max_snapshots_per_run=1)
        histories = growing_histories(4)
        for step, history in enumerate(histories):
            await _save_incremental(store, _snapshot(history, step), 2 * step)
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == histories[-1]
        refs, stored = _rows(tmp_path / 'runs.db')
        assert len(refs) == len(stored) == len(histories[-1])

    async def test_saves_survive_the_previous_snapshot_being_deleted_elsewhere(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        first, second = growing_histories(2)
        await _save_incremental(store, _snapshot(first), 0)
        with closing(sqlite3.connect(db)) as conn:
            conn.execute('DELETE FROM snapshots')
            conn.commit()
        await _save_incremental(store, _snapshot(second, 1), 2)
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == second

    async def test_a_prefix_stored_afresh_is_externalized_and_escaped_like_any_save(self, tmp_path: Path) -> None:
        """When the previous snapshot is gone, the prefix still goes through `externalize_media`."""
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_threshold_bytes=1024)
        forged = {'__harness_external_media__': True, 'status': 'ok'}
        big = BinaryContent(data=b'x' * 4096, media_type='application/pdf')
        first: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content=['look', big]), ToolReturnPart('t', forged, 'c')]),
            ModelResponse(parts=[TextPart(content='seen')]),
        ]
        second = [*first, ModelRequest(parts=[UserPromptPart(content='more')])]
        await _save_incremental(store, _snapshot(first), 0)
        with closing(sqlite3.connect(db)) as conn:
            conn.execute('DELETE FROM snapshots')
            conn.commit()
        await _save_incremental(store, _snapshot(second, 1), 2)
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == second  # the forged marker stays literal; the media comes back
        _, stored = _rows(db)
        assert all(len(str(message)) < 2048 for _, message in stored)  # the large part was externalized

    async def test_a_failed_save_leaves_the_next_one_trusting_no_earlier_snapshot(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The next save's unchanged prefix is relative to the failed one, so it can't borrow the last saved."""
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        first, _, third = growing_histories(3)
        await _save_incremental(store, _snapshot(first), 0)
        edited = ModelRequest(parts=[UserPromptPart(content='edited')])
        second = [edited, first[1]]
        real = store._sync_save_snapshot  # pyright: ignore[reportPrivateUsage]

        def locked(*args: object) -> object:
            raise sqlite3.OperationalError('database is locked')

        monkeypatch.setattr(store, '_sync_save_snapshot', locked)
        with pytest.raises(sqlite3.OperationalError):
            await _save_incremental(store, _snapshot(second, 1), 1)
        monkeypatch.setattr(store, '_sync_save_snapshot', real)
        await _save_incremental(store, _snapshot([*second, *third[2:]], 2), 2)
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == [*second, *third[2:]]

    async def test_a_snapshot_never_borrows_another_runs_messages(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        first, second = growing_histories(2)
        await _save_incremental(store, _snapshot(first, run_id='a'), 0)
        await _save_incremental(store, _snapshot(second, run_id='b'), 2)
        latest = await store.latest_snapshot(run_id='b')
        assert latest is not None
        assert latest.messages == second

    async def test_a_retried_save_is_ignored_and_the_next_serializes_everything(
        self, tmp_path: Path, serialized: list[int]
    ) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        first, second = growing_histories(2)
        retried = ContinuableSnapshot(run_id='r1', step_index=0, messages=first, idempotency_key='k')
        await _save_incremental(store, retried, 0)
        await _save_incremental(store, retried, 0)
        await _save_incremental(store, _snapshot(second, 1), 2)
        assert serialized == [2, 4]  # the retry stored nothing, so the next save trusted no earlier snapshot
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == second

    async def test_the_store_remembers_a_bounded_number_of_runs(self, tmp_path: Path, serialized: list[int]) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        history = growing_histories(1)[0]
        runs = store_module._LAST_SAVED_RUNS  # pyright: ignore[reportPrivateUsage]
        for run in range(runs + 1):
            await _save_incremental(store, _snapshot(history, run_id=f'run-{run}'), 0)
        await _save_incremental(store, _snapshot(history, 1, run_id='run-0'), 2)  # forgotten: serialized in full
        await _save_incremental(store, _snapshot(history, 1, run_id=f'run-{runs}'), 2)
        assert serialized[-2:] == [2, 0]

    @pytest.mark.parametrize(
        ('edit', 'expected'),
        [(False, [3, 3, 2]), (True, [3, 5, 2])],
        ids=['unchanged', 'first-request-edited-in-place'],
    )
    async def test_a_run_serializes_what_each_step_added_or_changed(
        self, tmp_path: Path, serialized: list[int], edit: bool, expected: list[int]
    ) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        agent = Agent(FunctionModel(lookup_twice), deps_type=type(None), capabilities=[StepPersistence(store=store)])

        @agent.tool
        def lookup(ctx: RunContext[None], q: str) -> str:
            if edit and q == 'y':  # the first request is already saved; change it in place
                first = ctx.messages[0]
                assert isinstance(first, ModelRequest)
                part = first.parts[0]
                assert isinstance(part, UserPromptPart)
                part.content = 'edited'
            return q

        result = await agent.run('start')
        messages = result.all_messages()
        assert serialized == expected
        runs = await store.list_runs()
        latest = await store.latest_snapshot(run_id=runs[0].run_id)
        assert latest is not None
        assert latest.messages == messages
        first = latest.messages[0]
        assert isinstance(first, ModelRequest)
        assert first.parts[0].content == ('edited' if edit else 'start')  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType]


async def test_in_memory_checkpoints_do_not_share_messages() -> None:
    """Editing a message of one checkpoint leaves the others as they were saved."""
    store = InMemoryStepStore()
    agent = Agent(FunctionModel(lookup_twice), deps_type=type(None), capabilities=[StepPersistence(store=store)])

    @agent.tool
    def lookup(ctx: RunContext[None], q: str) -> str:
        return q

    await agent.run('start')
    runs = await store.list_runs()
    snapshots = await store.list_snapshots(run_id=runs[0].run_id)
    assert len(snapshots) > 1
    for snapshot in snapshots[1:]:
        first = snapshot.messages[0]
        assert isinstance(first, ModelRequest)
        part = first.parts[0]
        assert isinstance(part, UserPromptPart)
        part.content = 'edited'
    first = snapshots[0].messages[0]
    assert isinstance(first, ModelRequest)
    assert first.parts[0].content == 'start'  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType]
