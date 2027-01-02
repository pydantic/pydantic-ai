"""`SqliteStepStore` and `StepPersistence` serialize only what a step added to the history.

Unit tests, not VCR tests: this is local SQLite snapshot bookkeeping that sends no model request. Serialization is
counted through a media store with a 1-byte threshold, which receives every text part a save serializes.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path

import anyio
import pytest
from pydantic import BaseModel

from pydantic_ai import Agent, CallToolsNode, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.run import AgentRunResult
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    SqliteStepStore,
    StepPersistence,
)
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY
from tests.harness.step_persistence._histories import CountingMediaStore, growing_histories, lookup_twice


class Counting:
    """A `SqliteStepStore` that externalizes every text part so tests can count serialized parts."""

    def __init__(self, db: Path, max_snapshots_per_run: int | None = None) -> None:
        self.media = CountingMediaStore(database=db.with_suffix('.media.db'))
        self.store = SqliteStepStore(
            database=db, media_store=self.media, media_threshold_bytes=1, max_snapshots_per_run=max_snapshots_per_run
        )


class Mirrored(SqliteStepStore):
    """A `SqliteStepStore` that also hands a copy of each snapshot, as it's saved, to `mirror`.

    `mirror` gets no incremental save hint, so it serializes every history in full, independently of this store.
    """

    mirror: SqliteStepStore | InMemoryStepStore

    async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
        await self.mirror.save_snapshot(replace(snapshot, messages=deepcopy(snapshot.messages)))
        await super().save_snapshot(snapshot)


def _rows(db: Path) -> tuple[list[tuple[object, ...]], list[tuple[object, ...]]]:
    with closing(sqlite3.connect(db)) as conn:
        refs = conn.execute('SELECT * FROM snapshot_message_refs ORDER BY snapshot_seq, position').fetchall()
        stored = conn.execute('SELECT * FROM snapshot_messages ORDER BY sha256').fetchall()
    return refs, stored


def _snapshot(messages: list[ModelMessage], step: int = 0, run_id: str = 'r1') -> ContinuableSnapshot:
    return ContinuableSnapshot(run_id=run_id, step_index=step, messages=messages)


def _mirrored(db: Path, max_snapshots_per_run: int | None = None) -> Mirrored:
    """A store whose `mirror` keeps every snapshot whole, to compare what the store reads back against."""
    store = Mirrored(database=db, media_store=None, max_snapshots_per_run=max_snapshots_per_run)
    store.mirror = InMemoryStepStore(max_snapshots_per_run=max_snapshots_per_run)
    return store


async def _saved(store: Mirrored) -> list[ContinuableSnapshot]:
    """Every snapshot the store was given, as it was when saved."""
    return await store.mirror.list_snapshots(run_id='r1', include_interrupted=True)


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
    store: Mirrored,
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


async def _assert_reads_match(
    store: SqliteStepStore, expected: InMemoryStepStore | SqliteStepStore, run_id: str = 'r1'
) -> None:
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


class TestIncrementalSnapshots:
    async def test_each_save_serializes_only_the_new_messages(self, tmp_path: Path) -> None:
        counting = Counting(tmp_path / 'runs.db')
        per_step: list[int] = []
        last_puts = 0

        def call_four_times(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal last_puts
            turn = len(messages) // 2
            if turn > 0:
                per_step.append(counting.media.puts - last_puts)
                last_puts = counting.media.puts
            if turn < 4:
                return ModelResponse(parts=[ToolCallPart('lookup', {'q': f'q-{turn}'}, tool_call_id=f'call-{turn}')])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(call_four_times),
            deps_type=type(None),
            capabilities=[StepPersistence(store=counting.store, run_id='r1')],
        )

        @agent.tool_plain
        def lookup(q: str) -> str:
            return q

        result = await agent.run('start')
        per_step.append(counting.media.puts - last_puts)
        # Every boundary serializes only the 2 newly settled/added text parts, never the earlier prefix.
        assert per_step == [2, 2, 2, 2, 2]
        latest = await counting.store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == result.all_messages()

    async def test_stored_rows_match_a_store_that_serializes_everything(self, tmp_path: Path) -> None:
        incremental = Mirrored(database=tmp_path / 'incremental.db')
        full = incremental.mirror = SqliteStepStore(database=tmp_path / 'full.db')
        agent = Agent(
            FunctionModel(lookup_twice),
            deps_type=type(None),
            capabilities=[StepPersistence(store=incremental, run_id='r1')],
        )

        @agent.tool_plain
        def lookup(q: str) -> str:
            return q

        result = await agent.run('start')
        snapshots = await incremental.list_snapshots(run_id='r1')
        assert [len(snapshot.messages) for snapshot in snapshots] == [3, 5, 6]
        assert snapshots[-1].messages == result.all_messages()
        # Every history read back from the deltas matches the one saved in full when the step ran.
        assert snapshots == await full.list_snapshots(run_id='r1')
        incremental_refs, incremental_stored = _rows(tmp_path / 'incremental.db')
        full_refs, full_stored = _rows(tmp_path / 'full.db')
        assert incremental_stored == full_stored
        # Of 3, 5 and 6 messages. The first two are stored as deltas of the next, keeping only the pending
        # request each doesn't share; saves that serialize everything know no parent to build on.
        assert (len(incremental_refs), len(full_refs)) == (6 + 1 + 1, 3 + 5 + 6)

    async def test_incremental_saves_deduplicate_long_instructions_outside_media_store(self, tmp_path: Path) -> None:
        instructions = 'Follow the rules. ' * 500
        inc_db = tmp_path / 'incremental.db'
        full_db = tmp_path / 'full.db'
        media = CountingMediaStore(database=tmp_path / 'media.db')
        incremental = Mirrored(database=inc_db, media_store=media, media_threshold_bytes=1)
        full_media = CountingMediaStore(database=tmp_path / 'full.media.db')
        full = incremental.mirror = SqliteStepStore(database=full_db, media_store=full_media, media_threshold_bytes=1)
        agent = Agent(
            FunctionModel(lookup_twice),
            deps_type=type(None),
            instructions=instructions,
            capabilities=[StepPersistence(store=incremental, run_id='r1')],
        )

        @agent.tool_plain
        def lookup(q: str) -> str:
            return q

        result = await agent.run('start')
        # Only the 6 text parts went to the media store; instructions stayed in `snapshot_instructions`.
        assert (media.puts, full_media.puts) == (6, 2 + 3 + 4)
        snapshots = await incremental.list_snapshots(run_id='r1')
        assert [len(snapshot.messages) for snapshot in snapshots] == [3, 5, 6]
        assert snapshots[-1].messages == result.all_messages()
        assert snapshots == await full.list_snapshots(run_id='r1')
        # The deltas reference the same stored messages, though fewer times, as the full saves.
        assert _rows(inc_db)[1] == _rows(full_db)[1]
        with closing(sqlite3.connect(inc_db)) as conn:
            assert conn.execute('SELECT COUNT(*) FROM snapshot_instructions').fetchone()[0] == 1
            inc_inst = conn.execute('SELECT * FROM snapshot_instructions ORDER BY sha256').fetchall()
            inc_links = conn.execute('SELECT * FROM snapshot_message_instructions ORDER BY message_sha256').fetchall()
        with closing(sqlite3.connect(full_db)) as conn:
            full_inst = conn.execute('SELECT * FROM snapshot_instructions ORDER BY sha256').fetchall()
            full_links = conn.execute('SELECT * FROM snapshot_message_instructions ORDER BY message_sha256').fetchall()
        assert (inc_inst, inc_links) == (full_inst, full_links)

    async def test_save_snapshot_serializes_everything_and_sees_in_place_changes(self, tmp_path: Path) -> None:
        counting = Counting(tmp_path / 'runs.db')
        history = growing_histories(2)[-1]
        await counting.store.save_snapshot(_snapshot(history))
        after_first = counting.media.puts
        last = history[-1]
        assert isinstance(last, ModelResponse)
        last.parts = [TextPart(content='changed in place')]
        await counting.store.save_snapshot(_snapshot(history, 1))
        assert [after_first, counting.media.puts - after_first] == [4, 4]
        latest = await counting.store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == history
        assert isinstance(latest.messages[-1], ModelResponse)
        assert latest.messages[-1].parts == [TextPart(content='changed in place')]

    async def test_a_direct_save_in_between_makes_the_next_incremental_save_full(self, tmp_path: Path) -> None:
        counting = Counting(tmp_path / 'runs.db')
        agent = Agent(
            FunctionModel(lookup_twice),
            deps_type=type(None),
            capabilities=[StepPersistence(store=counting.store, run_id='r1')],
        )
        puts_after_direct = 0

        @agent.tool
        async def lookup(ctx: RunContext[None], q: str) -> str:
            nonlocal puts_after_direct
            if q == 'y':
                await counting.store.save_snapshot(_snapshot(list(ctx.messages), step=99))
                puts_after_direct = counting.media.puts
            return q

        result = await agent.run('start')
        # After the direct `save_snapshot` invalidated the cache, step 2 re-serialized `'start'` too (5 vs 4 puts).
        assert counting.media.puts - puts_after_direct == 5
        latest = await counting.store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == result.all_messages()

    async def test_saves_survive_the_previous_snapshot_being_pruned(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None, max_snapshots_per_run=1)
        agent = Agent(
            FunctionModel(lookup_twice),
            deps_type=type(None),
            capabilities=[StepPersistence(store=store, run_id='r1')],
        )

        @agent.tool_plain
        def lookup(q: str) -> str:
            return q

        result = await agent.run('start')
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == result.all_messages()
        refs, stored = _rows(db)
        assert len(refs) == len(stored) == len(result.all_messages())

    async def test_saves_survive_the_previous_snapshot_being_deleted_elsewhere(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_store=None)
        agent = Agent(
            FunctionModel(lookup_twice),
            deps_type=type(None),
            capabilities=[StepPersistence(store=store, run_id='r1')],
        )

        @agent.tool_plain
        def lookup(q: str) -> str:
            if q == 'y':
                with closing(sqlite3.connect(db)) as conn:
                    conn.execute('DELETE FROM snapshots')
                    conn.commit()
            return q

        result = await agent.run('start')
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == result.all_messages()

    async def test_a_prefix_stored_afresh_is_externalized_and_escaped_like_any_save(self, tmp_path: Path) -> None:
        """When the previous snapshot is gone, the prefix still goes through `externalize_media`."""
        db = tmp_path / 'runs.db'
        store = SqliteStepStore(database=db, media_threshold_bytes=1024)
        forged = {'__harness_external_media__': True, 'status': 'ok'}
        big = BinaryContent(data=b'x' * 4096, media_type='application/pdf')
        agent = Agent(
            FunctionModel(lookup_twice),
            deps_type=type(None),
            capabilities=[StepPersistence(store=store, run_id='r1')],
        )

        @agent.tool_plain
        def lookup(q: str) -> object:
            if q == 'x':
                return forged
            with closing(sqlite3.connect(db)) as conn:
                conn.execute('DELETE FROM snapshots')
                conn.commit()
            return q

        result = await agent.run(['look', big])
        latest = await store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == result.all_messages()  # the forged marker stays literal; the media comes back
        _, stored = _rows(db)
        assert all(len(str(message)) < 2048 for _, message in stored)  # the large part was externalized

    async def test_a_failed_save_leaves_the_next_one_trusting_no_earlier_snapshot(self, tmp_path: Path) -> None:
        """A failed incremental save clears the cached parent so the next save serializes in full."""
        db = tmp_path / 'runs.db'
        # No busy timeout, so a save fails at once while another writer holds the database.
        with (
            closing(sqlite3.connect(db, timeout=0, isolation_level=None, check_same_thread=False)) as conn,
            closing(sqlite3.connect(db, isolation_level=None, check_same_thread=False)) as writer,
        ):
            media = CountingMediaStore(database=tmp_path / 'media.db')
            store = SqliteStepStore(connection=conn, media_store=media, media_threshold_bytes=1)
            locked = False
            puts_before_rescue = 0

            class LockSecondSaveThenUnlockForRescue(AbstractCapability[None]):
                async def after_node_run(
                    self, ctx: RunContext[None], *, node: AgentNode[None], result: NodeResult[None]
                ) -> NodeResult[None]:
                    nonlocal locked
                    if isinstance(node, CallToolsNode) and ctx.run_step == 2:
                        await anyio.to_thread.run_sync(writer.execute, 'BEGIN EXCLUSIVE')
                        locked = True
                    return result

                async def on_run_error(self, ctx: RunContext[None], *, error: BaseException) -> AgentRunResult[None]:
                    nonlocal locked, puts_before_rescue
                    assert locked
                    await anyio.to_thread.run_sync(writer.execute, 'COMMIT')
                    locked = False
                    puts_before_rescue = media.puts
                    raise error

            agent = Agent(
                FunctionModel(lookup_twice),
                deps_type=type(None),
                capabilities=[
                    StepPersistence(store=store, run_id='r1'),
                    # `after_node_run` and `on_run_error` run in reverse order, so this runs before `StepPersistence`.
                    LockSecondSaveThenUnlockForRescue(),
                ],
            )

            @agent.tool_plain
            def lookup(q: str) -> str:
                return q

            with pytest.raises(sqlite3.OperationalError, match='locked'):
                await agent.run('start')

            # Rescue save ran without a cached parent, so it serialized both `'start'` and `'x'` again (not just `'x'`).
            assert media.puts - puts_before_rescue == 2
            latest = await store.latest_snapshot(run_id='r1', include_interrupted=True)
            assert latest is not None
            first = latest.messages[0]
            assert isinstance(first, ModelRequest) and isinstance(first.parts[0], UserPromptPart)
            assert first.parts[0].content == 'start'

    async def test_a_snapshot_never_borrows_another_runs_messages(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'runs.db', media_store=None)

        def run_agent(run_id: str) -> Agent[None, str]:
            agent = Agent(
                FunctionModel(lookup_twice),
                deps_type=type(None),
                capabilities=[StepPersistence(store=store, run_id=run_id)],
            )

            @agent.tool_plain
            def lookup(q: str) -> str:
                return f'{run_id}:{q}'

            return agent

        first = await run_agent('a').run('prompt-a')
        second = await run_agent('b').run('prompt-b')
        latest_a = await store.latest_snapshot(run_id='a')
        latest_b = await store.latest_snapshot(run_id='b')
        assert latest_a is not None and latest_a.messages == first.all_messages()
        assert latest_b is not None and latest_b.messages == second.all_messages()

    async def test_a_retried_save_is_ignored_and_the_next_serializes_everything(self, tmp_path: Path) -> None:
        counting = Counting(tmp_path / 'runs.db')
        stale: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content='stale')]),
            ModelResponse(parts=[TextPart(content='stale-reply')]),
        ]
        # Claim step 1's idempotency key beforehand so the run's first save is ignored as a retry.
        await counting.store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=1, messages=stale, idempotency_key='0:1:complete')
        )
        before_run = counting.media.puts
        agent = Agent(
            FunctionModel(lookup_twice),
            deps_type=type(None),
            capabilities=[StepPersistence(store=counting.store, run_id='r1')],
        )

        @agent.tool_plain
        def lookup(q: str) -> str:
            return q

        result = await agent.run('start')
        # Step 1 was ignored, so step 2 trusted no parent and serialized `'start'` again (7 puts vs 6 normally).
        assert counting.media.puts - before_run == 7
        latest = await counting.store.latest_snapshot(run_id='r1')
        assert latest is not None
        assert latest.messages == result.all_messages()

    async def test_a_rolled_back_snapshot_id_reused_elsewhere_is_not_built_on(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        with closing(sqlite3.connect(db, isolation_level=None, check_same_thread=False)) as conn:
            store = SqliteStepStore(connection=conn, media_store=None)
            other: list[ModelMessage] = [
                ModelRequest(parts=[UserPromptPart(content='other')]),
                ModelResponse(parts=[TextPart('other')]),
            ]

            class BeginBeforeFirstSave(AbstractCapability[None]):
                async def after_node_run(
                    self, ctx: RunContext[None], *, node: AgentNode[None], result: NodeResult[None]
                ) -> NodeResult[None]:
                    if isinstance(node, CallToolsNode) and ctx.run_step == 1:
                        await anyio.to_thread.run_sync(conn.execute, 'BEGIN')
                    return result

            agent = Agent(
                FunctionModel(lookup_twice),
                deps_type=type(None),
                capabilities=[
                    StepPersistence(store=store, run_id='r1'),
                    # `after_node_run` runs in reverse order, so `BEGIN` opens before step 1's snapshot save.
                    BeginBeforeFirstSave(),
                ],
            )

            @agent.tool_plain
            async def lookup(q: str) -> str:
                if q == 'y':
                    await anyio.to_thread.run_sync(conn.execute, 'ROLLBACK')
                    # Another store reuses the rolled-back snapshot seq for the same run.
                    await SqliteStepStore(database=db, media_store=None).save_snapshot(_snapshot(other))
                return q

            result = await agent.run('start')
            latest = await store.latest_snapshot(run_id='r1')
            assert latest is not None
            assert latest.messages == result.all_messages()

    async def test_the_store_remembers_a_bounded_number_of_runs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Each filler run costs SQLite writes, so shrink the bound rather than run enough of them to reach 64.
        monkeypatch.setattr('pydantic_ai_harness.step_persistence._store._LAST_SAVED_RUNS', 2)

        async def run_with_intervening(db: Path, intervening_runs: int) -> int:
            counting = Counting(db)
            filler = Agent(
                FunctionModel(lambda _m, _i: ModelResponse(parts=[TextPart('ok')])),
                deps_type=type(None),
                capabilities=[StepPersistence(store=counting.store)],
            )
            agent = Agent(
                FunctionModel(lookup_twice),
                deps_type=type(None),
                capabilities=[StepPersistence(store=counting.store, run_id='target')],
            )
            puts_after_intervening = 0

            @agent.tool_plain
            async def lookup(q: str) -> str:
                nonlocal puts_after_intervening
                if q == 'y':
                    for _ in range(intervening_runs):
                        await filler.run('hi')
                    puts_after_intervening = counting.media.puts
                return q

            await agent.run('start')
            return counting.media.puts - puts_after_intervening

        # 2 intervening runs evict `'target'` from the bounded cache, so `'start'` is serialized again (5 vs 4 puts).
        kept = await run_with_intervening(tmp_path / 'kept.db', intervening_runs=1)
        evicted = await run_with_intervening(tmp_path / 'evicted.db', intervening_runs=2)
        assert (kept, evicted) == (4, 5)

    @pytest.mark.parametrize(
        ('edit', 'expected'),
        [
            pytest.param(False, 6, id='unchanged'),
            pytest.param(
                True,
                7,
                id='first-request-edited-in-place',
                marks=pytest.mark.moves_cache_prefix(
                    reason='mutates the first user request in place to verify incremental saves re-serialize an edited prefix'
                ),
            ),
        ],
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
        assert isinstance(first, ModelRequest) and isinstance(first.parts[0], UserPromptPart)
        assert first.parts[0].content == ('edited' if edit else 'start')


async def test_a_subclass_wrapping_save_snapshot_keeps_incremental_saves(tmp_path: Path) -> None:
    calls = 0

    class LoggingStore(SqliteStepStore):
        async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
            nonlocal calls
            calls += 1
            await super().save_snapshot(snapshot)

    media = CountingMediaStore(database=tmp_path / 'media.db')
    store = LoggingStore(database=tmp_path / 'runs.db', media_store=media, media_threshold_bytes=1)
    agent = Agent(FunctionModel(lookup_twice), deps_type=type(None), capabilities=[StepPersistence(store=store)])

    @agent.tool_plain
    def lookup(q: str) -> str:
        return q

    result = await agent.run('start')
    assert calls == 3
    assert media.puts == 6  # full snapshots across 3 boundaries would serialize 9 parts
    runs = await store.list_runs()
    latest = await store.latest_snapshot(run_id=runs[0].run_id)
    assert latest is not None
    assert latest.messages == result.all_messages()


async def test_a_subclass_replacing_snapshot_messages_falls_back_to_full_save(tmp_path: Path) -> None:
    class ReplacingStore(SqliteStepStore):
        async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
            replaced: list[ModelMessage] = [
                ModelRequest(parts=[UserPromptPart(content='replaced')]) if isinstance(m, ModelRequest) else m
                for m in snapshot.messages
            ]
            snapshot.messages = replaced
            await super().save_snapshot(snapshot)

    media = CountingMediaStore(database=tmp_path / 'media.db')
    store = ReplacingStore(database=tmp_path / 'runs.db', media_store=media, media_threshold_bytes=1)
    agent = Agent(FunctionModel(lookup_twice), deps_type=type(None), capabilities=[StepPersistence(store=store)])

    @agent.tool_plain
    def lookup(q: str) -> str:
        return q

    await agent.run('start')
    assert media.puts == 9  # every boundary serializes the replaced list in full (2 + 3 + 4 text parts)
    runs = await store.list_runs()
    latest = await store.latest_snapshot(run_id=runs[0].run_id)
    assert latest is not None
    first = latest.messages[0]
    assert isinstance(first, ModelRequest) and isinstance(first.parts[0], UserPromptPart)
    assert first.parts[0].content == 'replaced'


async def test_a_subclass_editing_snapshot_messages_in_place_falls_back_to_full_save(tmp_path: Path) -> None:
    class ReversingStore(SqliteStepStore):
        async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
            snapshot.messages[:] = list(reversed(snapshot.messages))
            await super().save_snapshot(snapshot)

    media = CountingMediaStore(database=tmp_path / 'media.db')
    store = ReversingStore(database=tmp_path / 'runs.db', media_store=media, media_threshold_bytes=1)
    agent = Agent(FunctionModel(lookup_twice), deps_type=type(None), capabilities=[StepPersistence(store=store)])

    @agent.tool_plain
    def lookup(q: str) -> str:
        return q

    result = await agent.run('start')
    assert media.puts == 9  # every boundary serializes the reversed list in full (2 + 3 + 4 text parts)
    runs = await store.list_runs()
    latest = await store.latest_snapshot(run_id=runs[0].run_id)
    assert latest is not None
    assert latest.messages == list(reversed(result.all_messages()))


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
    assert isinstance(original, ModelRequest) and isinstance(original.parts[0], UserPromptPart)
    assert original.parts[0].content == 'start'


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
    assert isinstance(first, ModelRequest) and isinstance(first.parts[0], UserPromptPart)
    assert first.parts[0].content == 'start'


async def _whole(snapshots: list[ContinuableSnapshot], max_snapshots_per_run: int | None = None) -> InMemoryStepStore:
    store = InMemoryStepStore(max_snapshots_per_run=max_snapshots_per_run)
    for snapshot in snapshots:
        await store.save_snapshot(snapshot)
    return store


class TestSnapshotDeltas:
    """Deltas only appear on the hinted incremental-save path.

    Every test checks what the store reads back against `Mirrored`'s `InMemoryStepStore`, which keeps each snapshot
    whole, as it was when saved.
    """

    # Each size doubles both the initial history and the steps of the run. References stay at one per
    # message plus one per earlier snapshot, so they roughly double from one size to the next, while full
    # copies (snapshots times history) grow about 3x, approaching 4x as the sizes grow.
    @pytest.mark.parametrize(
        ('turns', 'steps', 'message_count', 'full_copies', 'references'),
        [
            (3, 2, 12, 32, 14),
            (6, 4, 22, 94, 26),
            (12, 8, 42, 314, 50),
        ],
    )
    async def test_references_grow_with_history_not_snapshots_times_history(
        self, tmp_path: Path, turns: int, steps: int, message_count: int, full_copies: int, references: int
    ) -> None:
        db = tmp_path / 'runs.db'
        store = _mirrored(db)
        history = growing_histories(turns)[-1]
        messages = await _run(store, steps=steps, history=history)

        saved = await _saved(store)
        # A snapshot after each tool call, and one of the final history.
        assert len(saved) == steps + 1
        assert len(messages) == message_count
        assert sum(len(snapshot.messages) for snapshot in saved) == full_copies
        # The newest snapshot's references, plus the one message each earlier snapshot doesn't share:
        # the pending request, which the run stamps before sending.
        assert _ref_count(db) == references
        await _assert_reads_match(store, store.mirror)
        assert (await store.latest_snapshot(run_id='r1')) == saved[-1]

    @pytest.mark.parametrize('max_snapshots_per_run', [None, 1, 3])
    async def test_interrupted_frontier_snapshots_keep_every_read_whole(
        self, tmp_path: Path, max_snapshots_per_run: int | None
    ) -> None:
        db = tmp_path / 'runs.db'
        store = _mirrored(db, max_snapshots_per_run)
        await _run(store, steps=8, capture_frontier=True)

        # `Mirrored`'s mirror applies the same cap, so compare the states of an uncapped run.
        if max_snapshots_per_run is None:
            assert {snapshot.state for snapshot in await _saved(store)} == {'complete', 'interrupted'}
        await _assert_reads_match(store, store.mirror)
        whole = _whole_snapshots(db)
        # Builds that predate deltas read only these rows through `latest_snapshot`.
        assert all(whole[seq] for seq in _newest_seqs(db))
        if max_snapshots_per_run is None:
            assert not all(whole.values())

    @pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
    async def test_snapshots_from_before_a_compaction_keep_their_messages(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        store = _mirrored(db)
        await _run(store, steps=6, history=growing_histories(3)[-1], compact_at=4)

        await _assert_reads_match(store, store.mirror)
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
        store = _mirrored(db)
        await _run(store, steps=6, capture_frontier=True)
        saved = await _saved(store)
        whole = _whole_snapshots(db)
        assert not all(whole.values())

        # Another process deletes a snapshot the one before it is a delta of.
        with closing(sqlite3.connect(db)) as conn:
            seqs = [seq for (seq,) in conn.execute('SELECT seq FROM snapshots ORDER BY seq')]
            middle = seqs[len(seqs) // 2]
            conn.execute('DELETE FROM snapshots WHERE seq = ?', (middle,))
            conn.commit()
        kept = [snapshot for seq, snapshot in zip(seqs, saved) if seq != middle]
        await _assert_reads_match(store, await _whole(kept))

        # Then the rest but the first, newest first, so each delta's base goes before it does.
        with closing(sqlite3.connect(db)) as conn:
            for seq in reversed(seqs[1:]):
                conn.execute('DELETE FROM snapshots WHERE seq = ?', (seq,))
            conn.commit()
        await _assert_reads_match(store, await _whole(saved[:1]))
        assert _ref_count(db) == len(saved[0].messages)

        with closing(sqlite3.connect(db)) as conn:
            conn.execute('DELETE FROM snapshots')
            conn.commit()
            assert conn.execute('SELECT COUNT(*) FROM snapshot_messages').fetchone()[0] == 0
        assert _ref_count(db) == 0

    async def test_rows_written_before_deltas_still_read_beside_new_ones(self, tmp_path: Path) -> None:
        db = tmp_path / 'runs.db'
        old = _mirrored(db)
        for snapshot in growing_histories(3):
            # A direct save references the whole history, as every save did before deltas.
            await old.save_snapshot(ContinuableSnapshot(run_id='old', step_index=len(snapshot), messages=snapshot))
        old_snapshots = await old.mirror.list_snapshots(run_id='old')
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
                    old_snapshots[0].timestamp.isoformat(),
                    'complete',
                    ModelMessagesTypeAdapter.dump_json(inline_history).decode(),
                ),
            )
            conn.commit()

        store = _mirrored(db)
        await _run(store, steps=4, capture_frontier=True, run_id='new')
        # Opening the database again finds the columns already there.
        again = SqliteStepStore(database=db, media_store=None)
        await _assert_reads_match(again, old.mirror, run_id='old')
        await _assert_reads_match(again, store.mirror, run_id='new')
        inline = await again.list_snapshots(run_id='inline')
        assert [snapshot.messages for snapshot in inline] == [inline_history]
        whole = _whole_snapshots(db)
        assert [whole[seq] for seq in sorted(whole)[:3]] == [True, True, True]


def _delta_rows(db: Path) -> dict[int, tuple[int, int, list[str]]]:
    """Each delta snapshot's `base_seq`, `prefix_len` and own message references, by `seq`."""
    with closing(sqlite3.connect(db)) as conn:
        return {
            seq: (
                base_seq,
                prefix_len,
                [
                    key
                    for (key,) in conn.execute(
                        'SELECT sha256 FROM snapshot_message_refs WHERE snapshot_seq = ? ORDER BY position', (seq,)
                    )
                ],
            )
            for seq, base_seq, prefix_len in conn.execute(
                'SELECT seq, base_seq, prefix_len FROM snapshots WHERE base_seq IS NOT NULL'
            ).fetchall()
        }


async def _full(db: Path, saved: list[ContinuableSnapshot]) -> SqliteStepStore:
    """A `SqliteStepStore` holding `saved` with a reference per message for every snapshot, as builds before deltas did.

    A direct `save_snapshot` gets no incremental hint, so it references the whole history, independently of the run.
    """
    store = SqliteStepStore(database=db, media_store=None)
    for snapshot in saved:
        await store.save_snapshot(snapshot)
    return store


class TestCompactSnapshotDeltas:
    """`SqliteStepStore.compact_snapshot_deltas()` rewrites the full-reference snapshots older builds wrote into deltas.

    Each test writes a run both ways -- incrementally, which stores it as deltas, and whole, as a build before deltas
    would -- then checks that compacting the whole one reproduces the incremental store's layout and reads.
    """

    @pytest.mark.parametrize('capture_frontier', [False, True])
    async def test_rewrites_full_references_to_the_incremental_layout(
        self, tmp_path: Path, capture_frontier: bool
    ) -> None:
        incremental_db = tmp_path / 'incremental.db'
        incremental = _mirrored(incremental_db)
        await _run(incremental, steps=8, history=growing_histories(3)[-1], capture_frontier=capture_frontier)
        saved = await _saved(incremental)

        full_db = tmp_path / 'full.db'
        full = await _full(full_db, saved)
        # Every snapshot kept one reference per message, so references grew with snapshot count times history.
        assert all(_whole_snapshots(full_db).values())
        assert _ref_count(full_db) == sum(len(snapshot.messages) for snapshot in saved)
        assert _ref_count(full_db) > _ref_count(incremental_db)

        rewritten = await full.compact_snapshot_deltas()
        assert rewritten == sum(not whole for whole in _whole_snapshots(incremental_db).values())
        # The rewrite reproduces the incremental store's layout, down to which rows stay whole, and its reads.
        assert _whole_snapshots(full_db) == _whole_snapshots(incremental_db)
        assert _ref_count(full_db) == _ref_count(incremental_db)
        assert all(_whole_snapshots(full_db)[seq] for seq in _newest_seqs(full_db))
        await _assert_reads_match(full, incremental.mirror)
        # Idempotent: a second pass finds every run already stored as deltas.
        assert await full.compact_snapshot_deltas() == 0

    async def test_snapshots_saved_whole_after_a_rewrite_are_rewritten_next_time(self, tmp_path: Path) -> None:
        incremental = _mirrored(tmp_path / 'incremental.db')
        await _run(incremental, steps=8, history=growing_histories(3)[-1])
        saved = await _saved(incremental)

        full_db = tmp_path / 'full.db'
        full = await _full(full_db, saved[:4])
        assert await full.compact_snapshot_deltas()
        deltas = _delta_rows(full_db)
        assert deltas
        # An older build keeps saving the run whole, after deltas it has already been rewritten into.
        for snapshot in saved[4:]:
            await full.save_snapshot(snapshot)
        before = _ref_count(full_db)

        assert await full.compact_snapshot_deltas()
        assert _ref_count(full_db) < before
        # The rows already stored as deltas keep their base, prefix and references; only the new whole rows change.
        assert {seq: row for seq, row in _delta_rows(full_db).items() if seq in deltas} == deltas
        assert all(_whole_snapshots(full_db)[seq] for seq in _newest_seqs(full_db))
        await _assert_reads_match(full, incremental.mirror)
        assert await full.compact_snapshot_deltas() == 0

    async def test_the_newest_complete_snapshot_stays_whole_behind_an_interrupted_one(self, tmp_path: Path) -> None:
        incremental = _mirrored(tmp_path / 'incremental.db')
        await _run(incremental, steps=6)
        saved = await _saved(incremental)
        # A run interrupted after its last complete step, so its newest snapshot isn't its newest `complete` one.
        interrupted = ContinuableSnapshot(
            run_id='r1',
            step_index=saved[-1].step_index + 1,
            messages=[*saved[-1].messages, ModelRequest(parts=[UserPromptPart(content='and then?')])],
            state='interrupted',
        )

        full_db = tmp_path / 'full.db'
        full = await _full(full_db, [*saved, interrupted])
        assert await full.compact_snapshot_deltas()

        newest = _newest_seqs(full_db)
        assert len(newest) == 2
        # A build that predates deltas reads the newest `complete` snapshot through `latest_snapshot`: it stays whole.
        assert all(_whole_snapshots(full_db)[seq] for seq in newest)
        # But marked as a delta of the interrupted one, as an incremental save leaves it, so a later save trims it.
        complete_seq, interrupted_seq = sorted(newest)
        assert _delta_rows(full_db)[complete_seq][0] == interrupted_seq
        await _assert_reads_match(full, await _whole([*saved, interrupted]))

    async def test_a_complete_snapshot_left_whole_by_an_unhinted_save_is_trimmed(self, tmp_path: Path) -> None:
        incremental = _mirrored(tmp_path / 'incremental.db')
        await _run(incremental, steps=6)
        saved = await _saved(incremental)
        interrupted = ContinuableSnapshot(
            run_id='r1',
            step_index=saved[-1].step_index + 1,
            messages=[*saved[-1].messages, ModelRequest(parts=[UserPromptPart(content='and then?')])],
            state='interrupted',
        )
        full_db = tmp_path / 'full.db'
        full = await _full(full_db, [*saved, interrupted])
        assert await full.compact_snapshot_deltas()
        complete_seq, interrupted_seq = sorted(_newest_seqs(full_db))
        # The newest `complete` snapshot stays whole, marked as a delta of the interrupted one.
        assert _whole_snapshots(full_db)[complete_seq]

        # The run is resumed in a new process, whose first save gets no incremental hint, so nothing trims it.
        resumed = ContinuableSnapshot(
            run_id='r1',
            step_index=interrupted.step_index + 1,
            messages=[*interrupted.messages, ModelResponse(parts=[TextPart('then this')])],
        )
        await full.save_snapshot(resumed)
        assert _whole_snapshots(full_db)[complete_seq]

        before = _ref_count(full_db)
        # The interrupted snapshot becomes a delta of the resumed one, and the earlier `complete` one is trimmed.
        assert await full.compact_snapshot_deltas() == 2
        assert not _whole_snapshots(full_db)[complete_seq]
        assert not _whole_snapshots(full_db)[interrupted_seq]
        assert _ref_count(full_db) < before
        assert all(_whole_snapshots(full_db)[seq] for seq in _newest_seqs(full_db))
        await _assert_reads_match(full, await _whole([*saved, interrupted, resumed]))
        assert await full.compact_snapshot_deltas() == 0

    async def test_every_run_is_rewritten_including_one_with_an_empty_id(self, tmp_path: Path) -> None:
        incremental_db = tmp_path / 'incremental.db'
        incremental = _mirrored(incremental_db)
        await _run(incremental, steps=4)
        saved = await _saved(incremental)
        # The same run under an empty ID, which sorts first, and under its own: both are found and rewritten.
        empty = [replace(snapshot, run_id='') for snapshot in saved]

        full_db = tmp_path / 'full.db'
        full = await _full(full_db, [*empty, *saved])
        per_run = sum(not whole for whole in _whole_snapshots(incremental_db).values())
        assert await full.compact_snapshot_deltas() == 2 * per_run
        assert _ref_count(full_db) == 2 * _ref_count(incremental_db)
        await _assert_reads_match(full, incremental.mirror)
        await _assert_reads_match(full, await _whole(empty), run_id='')

    @pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
    async def test_a_snapshot_sharing_no_prefix_with_its_successor_stays_whole(self, tmp_path: Path) -> None:
        incremental_db = tmp_path / 'incremental.db'
        incremental = _mirrored(incremental_db)
        await _run(incremental, steps=6, history=growing_histories(3)[-1], compact_at=4)
        saved = await _saved(incremental)

        full = await _full(tmp_path / 'full.db', saved)
        await full.compact_snapshot_deltas()

        whole = _whole_snapshots(tmp_path / 'full.db')
        assert whole == _whole_snapshots(incremental_db)
        # The snapshot a mid-run compaction cut the history at shares no prefix with the next, so it keeps its own.
        assert {seq for seq, kept in whole.items() if kept} - _newest_seqs(tmp_path / 'full.db')
        await _assert_reads_match(full, incremental.mirror)

    async def test_deleting_a_base_after_the_rewrite_keeps_histories_whole(self, tmp_path: Path) -> None:
        incremental = _mirrored(tmp_path / 'incremental.db')
        await _run(incremental, steps=6, capture_frontier=True)
        saved = await _saved(incremental)

        full_db = tmp_path / 'full.db'
        full = await _full(full_db, saved)
        assert await full.compact_snapshot_deltas()

        # Another process deletes a snapshot the one before it is now a delta of.
        with closing(sqlite3.connect(full_db)) as conn:
            seqs = [seq for (seq,) in conn.execute('SELECT seq FROM snapshots ORDER BY seq')]
            middle = seqs[len(seqs) // 2]
            conn.execute('DELETE FROM snapshots WHERE seq = ?', (middle,))
            conn.commit()
        kept = [snapshot for seq, snapshot in zip(seqs, saved) if seq != middle]
        await _assert_reads_match(full, await _whole(kept))

        # Then the rest but the first, newest first, so each delta's base goes before it does.
        with closing(sqlite3.connect(full_db)) as conn:
            for seq in reversed(seqs[1:]):
                conn.execute('DELETE FROM snapshots WHERE seq = ?', (seq,))
            conn.commit()
        await _assert_reads_match(full, await _whole(saved[:1]))
        assert _ref_count(full_db) == len(saved[0].messages)
