"""`SqliteStepStore` and `StepPersistence` serialize only what a step added to the history.

Unit tests, not VCR tests: this is local SQLite snapshot bookkeeping that sends no model request. Serialization is
counted through a media store with a 1-byte threshold, which receives every text part a save serializes.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import BaseModel

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel
from pydantic_ai_harness.media import MediaContext, SqliteMediaStore
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    SqliteStepStore,
    StepPersistence,
)
from tests.harness.step_persistence._histories import growing_histories, lookup_twice


class CountingMediaStore(SqliteMediaStore):
    """Counts the text parts the step store serializes, as each one at or over the threshold is put here."""

    puts = 0

    async def put(self, data: bytes, *, context: MediaContext = MediaContext()) -> str:
        self.puts += 1
        return await super().put(data, context=context)


class Counting:
    """A `SqliteStepStore` that externalizes every text part, and the number of parts each save serialized."""

    def __init__(self, db: Path, max_snapshots_per_run: int | None = None) -> None:
        self.media = CountingMediaStore(database=db.with_suffix('.media.db'))
        self.store = SqliteStepStore(
            database=db, media_store=self.media, media_threshold_bytes=1, max_snapshots_per_run=max_snapshots_per_run
        )
        self.serialized: list[int] = []

    async def save(self, snapshot: ContinuableSnapshot, unchanged_prefix: int | None = None) -> None:
        """Save incrementally like `StepPersistence`, or with `save_snapshot` when `unchanged_prefix` is `None`."""
        before = self.media.puts
        if unchanged_prefix is None:
            await self.store.save_snapshot(snapshot)
        else:
            await _save_incremental(self.store, snapshot, unchanged_prefix)
        self.serialized.append(self.media.puts - before)


def _rows(db: Path) -> tuple[list[tuple[object, ...]], list[tuple[object, ...]]]:
    with closing(sqlite3.connect(db)) as conn:
        refs = conn.execute('SELECT * FROM snapshot_message_refs ORDER BY snapshot_seq, position').fetchall()
        stored = conn.execute('SELECT * FROM snapshot_messages ORDER BY sha256').fetchall()
    return refs, stored


def _snapshot(messages: list[ModelMessage], step: int = 0, run_id: str = 'r1') -> ContinuableSnapshot:
    return ContinuableSnapshot(run_id=run_id, step_index=step, messages=messages)


async def _save_incremental(
    store: SqliteStepStore,
    snapshot: ContinuableSnapshot,
    unchanged_prefix: int,
    *,
    parent_idempotency_key: str | None = None,
) -> None:
    """Save the way `StepPersistence` does, which knows how many leading messages are unchanged."""
    await store._save_snapshot_incremental(  # pyright: ignore[reportPrivateUsage]
        snapshot, unchanged_prefix, parent_idempotency_key=parent_idempotency_key
    )


class TestIncrementalSnapshots:
    async def test_each_save_serializes_only_the_new_messages(self, tmp_path: Path) -> None:
        counting = Counting(tmp_path / 'runs.db')
        histories = growing_histories(5)
        for step, history in enumerate(histories):
            await counting.save(_snapshot(history, step), 2 * step)
        assert counting.serialized == [2, 2, 2, 2, 2]
        latest = await counting.store.latest_snapshot(run_id='r1')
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

    async def test_save_snapshot_serializes_everything_and_sees_in_place_changes(self, tmp_path: Path) -> None:
        counting = Counting(tmp_path / 'runs.db')
        history = growing_histories(2)[-1]
        await counting.save(_snapshot(history))
        last = history[-1]
        assert isinstance(last, ModelResponse)
        last.parts = [TextPart(content='changed in place')]
        await counting.save(_snapshot(history, 1))
        assert counting.serialized == [4, 4]
        latest = await counting.store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == history
        assert isinstance(latest.messages[-1], ModelResponse)
        assert latest.messages[-1].parts == [TextPart(content='changed in place')]

    async def test_a_direct_save_in_between_makes_the_next_incremental_save_full(self, tmp_path: Path) -> None:
        counting = Counting(tmp_path / 'runs.db')
        first, second, third = growing_histories(3)
        await counting.save(_snapshot(first), 0)
        await counting.save(_snapshot(second, 1))
        await counting.save(_snapshot(third, 2), 4)
        assert counting.serialized == [2, 4, 6]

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

    async def test_a_failed_save_leaves_the_next_one_trusting_no_earlier_snapshot(self, tmp_path: Path) -> None:
        """The next save's unchanged prefix is relative to the failed one, so it can't borrow the last saved."""
        db = tmp_path / 'runs.db'
        # No busy timeout, so a save fails at once while another writer holds the database.
        conn = sqlite3.connect(db, timeout=0, isolation_level=None, check_same_thread=False)
        store = SqliteStepStore(connection=conn, media_store=None)
        first, _, third = growing_histories(3)
        await _save_incremental(store, _snapshot(first), 0)
        edited = ModelRequest(parts=[UserPromptPart(content='edited')])
        second = [edited, first[1]]
        with closing(sqlite3.connect(db, isolation_level=None)) as writer:
            writer.execute('BEGIN EXCLUSIVE')
            with pytest.raises(sqlite3.OperationalError, match='locked'):
                await _save_incremental(store, _snapshot(second, 1), 1)
            writer.execute('COMMIT')
        await _save_incremental(store, _snapshot([*second, *third[2:]], 2), 2)
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == [*second, *third[2:]]
        conn.close()

    async def test_a_snapshot_never_borrows_another_runs_messages(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        first, second = growing_histories(2)
        await _save_incremental(store, _snapshot(first, run_id='a'), 0)
        await _save_incremental(store, _snapshot(second, run_id='b'), 2)
        latest = await store.latest_snapshot(run_id='b')
        assert latest is not None
        assert latest.messages == second

    async def test_a_retried_save_is_ignored_and_the_next_serializes_everything(self, tmp_path: Path) -> None:
        counting = Counting(tmp_path / 'runs.db')
        first, second = growing_histories(2)
        retried = ContinuableSnapshot(run_id='r1', step_index=0, messages=first, idempotency_key='k')
        await counting.save(retried, 0)
        await counting.save(retried, 0)
        await counting.save(_snapshot(second, 1), 2)
        # The retry stored nothing, so the next save trusted no earlier snapshot.
        assert counting.serialized == [2, 2, 4]
        latest = await counting.store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == second

    async def test_a_rolled_back_snapshot_id_reused_elsewhere_is_not_built_on(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        with closing(sqlite3.connect(db, isolation_level=None, check_same_thread=False)) as conn:
            store = SqliteStepStore(connection=conn, media_store=None)
            first, second = growing_histories(2)
            same_time = datetime(2026, 1, 1, tzinfo=UTC)
            await store.list_runs()  # creates the schema outside the transaction
            conn.execute('BEGIN')
            await _save_incremental(
                store, ContinuableSnapshot(run_id='r1', step_index=0, messages=first, timestamp=same_time), 0
            )
            conn.execute('ROLLBACK')
            other = [ModelRequest(parts=[UserPromptPart(content='other')]), ModelResponse(parts=[TextPart('other')])]
            await SqliteStepStore(database=db, media_store=None).save_snapshot(
                ContinuableSnapshot(run_id='r1', step_index=0, messages=other, timestamp=same_time)
            )  # reuses the rolled-back id with the same timestamp
            await _save_incremental(store, _snapshot(second, 1), 2)
            latest = await store.latest_snapshot(run_id='r1')
            assert latest is not None
            assert latest.messages == second

    async def test_a_mismatched_parent_key_falls_back_to_a_full_save(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
        first, second = growing_histories(2)
        mutated = [ModelRequest(parts=[UserPromptPart(content='later-secret')]), *second[1:]]
        await _save_incremental(
            store, ContinuableSnapshot(run_id='r1', step_index=0, messages=first, idempotency_key='0:0:complete'), 0
        )
        await _save_incremental(
            store,
            ContinuableSnapshot(run_id='r1', step_index=1, messages=mutated, idempotency_key='1:1:complete'),
            0,
            parent_idempotency_key='0:0:complete',
        )
        forked = [*first, ModelRequest(parts=[UserPromptPart(content='forked')])]
        await _save_incremental(
            store,
            ContinuableSnapshot(run_id='r1', step_index=1, messages=forked, idempotency_key='1:1:interrupted'),
            2,
            parent_idempotency_key='0:0:complete',
        )
        latest = await store.latest_snapshot(run_id='r1', include_interrupted=True)
        assert latest is not None
        assert latest.messages == forked

    async def test_the_store_remembers_a_bounded_number_of_runs(self, tmp_path: Path) -> None:
        counting = Counting(tmp_path / 'runs.db')
        history = growing_histories(1)[0]
        runs = 100  # more than the store remembers
        for run in range(runs):
            await counting.save(_snapshot(history, run_id=f'run-{run}'), 0)
        await counting.save(_snapshot(history, 1, run_id='run-0'), 2)  # forgotten: serialized in full
        await counting.save(_snapshot(history, 1, run_id=f'run-{runs - 1}'), 2)
        assert counting.serialized[-2:] == [2, 0]

    @pytest.mark.parametrize(
        ('edit', 'expected'),
        [(False, 6), (True, 7)],
        ids=['unchanged', 'first-request-edited-in-place'],
    )
    async def test_a_run_serializes_what_each_step_added_or_changed(
        self, tmp_path: Path, edit: bool, expected: int
    ) -> None:
        counting = Counting(tmp_path / 'runs.db')
        store = counting.store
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
        assert counting.media.puts == expected
        runs = await store.list_runs()
        latest = await store.latest_snapshot(run_id=runs[0].run_id)
        assert latest is not None
        assert latest.messages == messages
        first = latest.messages[0]
        assert isinstance(first, ModelRequest)
        assert first.parts[0].content == ('edited' if edit else 'start')  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType]


async def test_a_subclass_save_snapshot_override_is_used(tmp_path: Path) -> None:
    class RedactingStore(SqliteStepStore):
        async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
            for message in snapshot.messages:
                if isinstance(message, ModelRequest):
                    message.parts = [UserPromptPart(content='redacted')]
            await super().save_snapshot(snapshot)

    store = RedactingStore(database=tmp_path / 'runs.db', media_store=None)
    agent = Agent(FunctionModel(lookup_twice), deps_type=type(None), capabilities=[StepPersistence(store=store)])

    @agent.tool
    def lookup(ctx: RunContext[None], q: str) -> str:
        return q

    result = await agent.run('start')
    runs = await store.list_runs()
    latest = await store.latest_snapshot(run_id=runs[0].run_id)
    assert latest is not None
    first = latest.messages[0]
    assert isinstance(first, ModelRequest)
    assert len(first.parts) == 1
    assert isinstance(first.parts[0], UserPromptPart)
    assert first.parts[0].content == 'redacted'
    original = result.all_messages()[0]
    assert isinstance(original, ModelRequest)
    assert original.parts[0].content == 'start'  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType]


async def test_a_change_equality_ignores_is_saved(tmp_path: Path) -> None:
    """`BinaryContent.identifier` doesn't take part in equality but is saved."""
    store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
    agent = Agent(FunctionModel(lookup_twice), deps_type=type(None), capabilities=[StepPersistence(store=store)])
    image = BinaryContent(data=b'x', media_type='image/png', identifier='secret')

    @agent.tool
    def lookup(ctx: RunContext[None], q: str) -> str:
        if q == 'y':  # the first request is already saved; redact the identifier
            first = ctx.messages[0]
            assert isinstance(first, ModelRequest)
            part = first.parts[0]
            assert isinstance(part, UserPromptPart)
            part.content = ['start', BinaryContent(data=b'x', media_type='image/png', identifier='redacted')]
        return q

    await agent.run(['start', image])
    runs = await store.list_runs()
    latest = await store.latest_snapshot(run_id=runs[0].run_id)
    assert latest is not None
    first = latest.messages[0]
    assert isinstance(first, ModelRequest)
    part = first.parts[0]
    assert isinstance(part, UserPromptPart) and isinstance(part.content, list)
    saved = part.content[1]
    assert isinstance(saved, BinaryContent)
    assert saved.identifier == 'redacted'


async def test_a_subclass_opting_in_to_incremental_saves_is_used_until_overridden(tmp_path: Path) -> None:
    class OptInStore(SqliteStepStore):
        async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
            await super().save_snapshot(snapshot)

        async def _save_snapshot_incremental(
            self,
            snapshot: ContinuableSnapshot,
            unchanged_prefix: int,
            *,
            parent_idempotency_key: str | None = None,
        ) -> None:
            await super()._save_snapshot_incremental(
                snapshot,
                unchanged_prefix,
                parent_idempotency_key=parent_idempotency_key,
            )

    class RedactingChildStore(OptInStore):
        async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
            for message in snapshot.messages:
                if isinstance(message, ModelRequest):
                    message.parts = [UserPromptPart(content='redacted')]
            await super().save_snapshot(snapshot)

    media = CountingMediaStore(database=tmp_path / 'media.db')
    opt_in = OptInStore(database=tmp_path / 'opt-in.db', media_store=media, media_threshold_bytes=1)
    agent = Agent(FunctionModel(lookup_twice), deps_type=type(None), capabilities=[StepPersistence(store=opt_in)])

    @agent.tool
    def lookup(ctx: RunContext[None], q: str) -> str:
        return q

    await agent.run('start')
    assert media.puts == 6

    child = RedactingChildStore(database=tmp_path / 'child.db', media_store=None)
    child_agent = Agent(FunctionModel(lookup_twice), deps_type=type(None), capabilities=[StepPersistence(store=child)])

    @child_agent.tool
    def lookup_child(ctx: RunContext[None], q: str) -> str:
        return q

    # A subclass overriding only `save_snapshot` on top of an opt-in store still goes through `save_snapshot`.
    def call_child(messages: list[ModelMessage], info: object) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('lookup_child', {'q': 'x'}, tool_call_id='call-1')])
        return ModelResponse(parts=[TextPart('done')])

    await child_agent.run('start', model=FunctionModel(call_child))
    runs = await child.list_runs()
    latest = await child.latest_snapshot(run_id=runs[0].run_id)
    assert latest is not None
    first = latest.messages[0]
    assert isinstance(first, ModelRequest) and isinstance(first.parts[0], UserPromptPart)
    assert first.parts[0].content == 'redacted'


@pytest.mark.moves_cache_prefix(reason='redacts a prior tool return in place to verify checkpoint detection')
async def test_base_model_and_set_compare_false_changes_are_saved(tmp_path: Path) -> None:
    """`BaseModel` and `frozenset` wrapping a `compare=False` dataclass field don't defeat redaction."""

    @dataclass(frozen=True)
    class Box:
        label: str
        secret: str = field(default='original', compare=False)

    class Payload(BaseModel):
        box: Box

    def three_steps(messages: list[ModelMessage], info: object) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('lookup', {'q': 'x'}, tool_call_id='call-1')])
        if len(messages) == 3:
            return ModelResponse(parts=[ToolCallPart('lookup', {'q': 'y'}, tool_call_id='call-2')])
        if len(messages) == 5:
            return ModelResponse(parts=[ToolCallPart('lookup', {'q': 'z'}, tool_call_id='call-3')])
        return ModelResponse(parts=[TextPart('done')])

    store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)
    agent = Agent(FunctionModel(three_steps), deps_type=type(None), capabilities=[StepPersistence(store=store)])

    @agent.tool
    def lookup(ctx: RunContext[None], q: str) -> object:
        if q == 'x':
            return {'payload': Payload(box=Box('item', 'secret')), 'tags': frozenset({Box('tag', 'secret-tag')})}
        if q == 'z':  # step 2 already saved `call-1`'s return with its final timestamp; redact now
            for message in ctx.messages:
                if isinstance(message, ModelRequest):
                    for part in message.parts:
                        if type(part) is ToolReturnPart and part.tool_call_id == 'call-1':
                            part.content = {
                                'payload': Payload(box=Box('item', 'redacted')),
                                'tags': frozenset({Box('tag', 'redacted-tag')}),
                            }
        return 'ok'

    await agent.run('start')
    runs = await store.list_runs()
    latest = await store.latest_snapshot(run_id=runs[0].run_id)
    assert latest is not None
    tool_return = latest.messages[2]
    assert isinstance(tool_return, ModelRequest) and isinstance(tool_return.parts[0], ToolReturnPart)
    assert tool_return.parts[0].content == {
        'payload': {'box': {'label': 'item', 'secret': 'redacted'}},
        'tags': [{'label': 'tag', 'secret': 'redacted-tag'}],
    }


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
