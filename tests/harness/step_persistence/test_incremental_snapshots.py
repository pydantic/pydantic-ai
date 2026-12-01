"""`SqliteStepStore` and `StepPersistence` serialize only what a step added to the history."""

from __future__ import annotations

import gc
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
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


class TestIncrementalSnapshots:
    async def test_each_save_serializes_only_the_new_messages(self, tmp_path: Path, serialized: list[int]) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        histories = growing_histories(5)
        for step, history in enumerate(histories):
            await store.save_snapshot(_snapshot(history, step))
        assert serialized == [2, 2, 2, 2, 2]
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == histories[-1]

    async def test_stored_rows_match_a_store_that_serializes_everything(self, tmp_path: Path) -> None:
        incremental = SqliteStepStore(database=tmp_path / 'incremental.db')
        histories = growing_histories(4)
        for step, history in enumerate(histories):
            await incremental.save_snapshot(_snapshot(history, step))
        for step, history in enumerate(histories):
            # A fresh store has nothing cached, so it serializes the whole history, as before.
            await SqliteStepStore(database=tmp_path / 'full.db').save_snapshot(_snapshot(history, step))
        assert _rows(tmp_path / 'incremental.db') == _rows(tmp_path / 'full.db')

    async def test_a_message_that_is_not_the_saved_object_is_serialized_again(
        self, tmp_path: Path, serialized: list[int]
    ) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        history = growing_histories(3)[-1]
        await store.save_snapshot(_snapshot(history[:4]))
        replaced = [*history[:3], ModelResponse(parts=[TextPart(content='changed')]), *history[4:]]
        await store.save_snapshot(_snapshot(replaced, 1))
        assert serialized == [4, 3]
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == replaced

    async def test_saves_survive_the_previous_snapshot_being_pruned(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None, max_snapshots_per_run=1)
        histories = growing_histories(4)
        for step, history in enumerate(histories):
            await store.save_snapshot(_snapshot(history, step))
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == histories[-1]
        refs, stored = _rows(tmp_path / 'runs.db')
        assert len(refs) == len(stored) == len(histories[-1])

    async def test_saves_survive_the_previous_snapshot_being_deleted_elsewhere(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        first, second = growing_histories(2)
        await store.save_snapshot(_snapshot(first))
        with closing(sqlite3.connect(db)) as conn:
            conn.execute('DELETE FROM snapshots')
            conn.commit()
        await store.save_snapshot(_snapshot(second, 1))
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == second

    async def test_a_snapshot_never_borrows_another_runs_messages(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        first, second = growing_histories(2)
        await store.save_snapshot(_snapshot(first, run_id='a'))
        # `b`'s save starts with no cached snapshot, however many messages it shares with `a`'s.
        await store.save_snapshot(_snapshot(second, run_id='b'))
        latest = await store.latest_snapshot(run_id='b')
        assert latest is not None
        assert latest.messages == second

    async def test_a_retried_save_is_ignored_and_the_next_serializes_everything(
        self, tmp_path: Path, serialized: list[int]
    ) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        first, second = growing_histories(2)
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=first, idempotency_key='k'))
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=first, idempotency_key='k'))
        await store.save_snapshot(_snapshot(second, 1))
        assert serialized == [2, 4]  # the retry stored nothing, so the next save trusted no cache entry
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == second

    async def test_the_store_remembers_a_bounded_number_of_runs(self, tmp_path: Path, serialized: list[int]) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        history = growing_histories(1)[0]
        for run in range(store_module._LAST_SAVED_RUNS + 1):  # pyright: ignore[reportPrivateUsage]
            await store.save_snapshot(_snapshot(history, run_id=f'run-{run}'))
        await store.save_snapshot(_snapshot(history, 1, run_id='run-0'))  # forgotten: serialized in full
        await store.save_snapshot(_snapshot(history, 1, run_id=f'run-{store_module._LAST_SAVED_RUNS}'))  # pyright: ignore[reportPrivateUsage]
        assert serialized[-2:] == [2, 0]

    async def test_a_finished_run_s_history_is_not_kept_alive(self, tmp_path: Path, serialized: list[int]) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        history = growing_histories(1)[0]
        await store.save_snapshot(_snapshot(list(history)))
        del history
        gc.collect()
        await store.save_snapshot(_snapshot(growing_histories(1)[0], 1))
        assert serialized == [2, 2]

    @pytest.mark.parametrize(
        ('edit', 'expected'),
        [(False, [3, 3, 2]), (True, [3, 5, 2])],
        ids=['unchanged', 'first-request-edited-in-place'],
    )
    async def test_a_run_serializes_what_each_step_added_or_changed(
        self, tmp_path: Path, serialized: list[int], edit: bool, expected: list[int]
    ) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        agent = Agent(FunctionModel(lookup_twice), capabilities=[StepPersistence(store=store)])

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
