"""Tests for planning storage backends (in-memory and SQLite) and events."""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager, closing
from pathlib import Path

import anyio
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.planning import (
    InMemoryPlanStore,
    PlanEvent,
    PlanEventEmitter,
    PlanEventType,
    PlanItem,
    Planning,
    PlanStore,
    SqlitePlanStore,
    TaskStatus,
)
from pydantic_ai_harness.planning._store import validate_table_name
from tests.harness._recording_durability import RecordingDurability

pytestmark = [
    pytest.mark.filterwarnings('ignore::pydantic_ai_harness.HarnessDeprecationWarning'),
]


StoreFactory = Callable[[PlanEventEmitter | None], PlanStore]


@asynccontextmanager
async def _durable_run_store_factory() -> AsyncGenerator[StoreFactory]:
    """The store `Planning` keeps a durable run's plan in, reached from inside a durable agent's run.

    The plan is capability state, available only while the run lasts, so the run is held open until the context exits.
    """
    planning = Planning[None]()
    captured = anyio.Event()
    finish = anyio.Event()
    contexts: list[RunContext[None]] = []

    async def hold_run(ctx: RunContext[None]) -> str:
        contexts.append(ctx)
        captured.set()
        await finish.wait()
        return 'done'

    agent = Agent(
        TestModel(),
        name='run_state_store',
        deps_type=type(None),
        tools=[hold_run],
        capabilities=[planning, RecordingDurability()],
    )

    def factory(emitter: PlanEventEmitter | None) -> PlanStore:
        if emitter is not None:
            pytest.skip('the store a durable run keeps its plan in takes no emitter')
        return planning.resolve_store(contexts[0])

    async with anyio.create_task_group() as tg:
        tg.start_soon(agent.run, 'go')
        await captured.wait()
        try:
            yield factory
        finally:
            finish.set()


@pytest.fixture(params=['memory', 'sqlite', 'run_state'])
async def store_factory(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[StoreFactory]:
    if request.param == 'memory':
        yield lambda emitter: InMemoryPlanStore(event_emitter=emitter)
    elif request.param == 'run_state':
        async with _durable_run_store_factory() as factory:
            yield factory
    else:
        database = str(tmp_path / 'plan.db')
        yield lambda emitter: SqlitePlanStore(database, event_emitter=emitter)


def _item(content: str, **kwargs: object) -> PlanItem:
    return PlanItem(content=content, **kwargs)  # type: ignore[arg-type]


class TestCrudAcrossBackends:
    async def test_empty(self, store_factory: StoreFactory) -> None:
        store = store_factory(None)
        assert await store.get_items() == []
        assert await store.get_item('missing') is None
        assert await store.remove_item('missing') is False
        assert await store.update_item('missing', status=TaskStatus.completed) is None

    async def test_set_and_get_preserves_order(self, store_factory: StoreFactory) -> None:
        store = store_factory(None)
        a, b, c = _item('A'), _item('B'), _item('C')
        await store.set_items([a, b, c])
        assert [i.content for i in await store.get_items()] == ['A', 'B', 'C']
        assert (await store.get_item(b.id)) is not None

    async def test_add_appends(self, store_factory: StoreFactory) -> None:
        store = store_factory(None)
        first = await store.add_item(_item('first'))
        await store.add_item(_item('second'))
        items = await store.get_items()
        assert [i.content for i in items] == ['first', 'second']
        assert items[0].id == first.id

    async def test_update_all_fields(self, store_factory: StoreFactory) -> None:
        store = store_factory(None)
        item = await store.add_item(_item('old', active_form='Doing old'))
        updated = await store.update_item(
            item.id,
            content='new',
            status=TaskStatus.in_progress,
            active_form='Doing new',
            parent_id='p1',
            depends_on=['d1', 'd2'],
        )
        assert updated is not None
        assert (updated.content, updated.status, updated.active_form) == ('new', TaskStatus.in_progress, 'Doing new')
        assert (updated.parent_id, updated.depends_on) == ('p1', ['d1', 'd2'])
        # persisted
        fetched = await store.get_item(item.id)
        assert fetched is not None and fetched.content == 'new' and fetched.depends_on == ['d1', 'd2']

    async def test_remove(self, store_factory: StoreFactory) -> None:
        store = store_factory(None)
        item = await store.add_item(_item('gone'))
        assert await store.remove_item(item.id) is True
        assert await store.get_item(item.id) is None
        assert await store.remove_item(item.id) is False

    async def test_remove_non_first_item(self, store_factory: StoreFactory) -> None:
        store = store_factory(None)
        await store.add_item(_item('first'))
        second = await store.add_item(_item('second'))
        assert await store.remove_item(second.id) is True
        assert [i.content for i in await store.get_items()] == ['first']

    async def test_public_plan_items_do_not_alias_store_state(self, store_factory: StoreFactory) -> None:
        store = store_factory(None)
        supplied = _item('original', depends_on=['first'])
        await store.set_items([supplied])
        supplied.content = 'caller mutation'
        supplied.depends_on.append('caller')

        stored = await store.get_item(supplied.id)
        assert stored is not None
        assert (stored.content, stored.depends_on) == ('original', ['first'])
        stored.content = 'get_item mutation'
        stored.depends_on.append('get_item')

        [listed] = await store.get_items()
        assert (listed.content, listed.depends_on) == ('original', ['first'])
        listed.content = 'get_items mutation'
        listed.depends_on.append('get_items')

        added = await store.add_item(_item('added', depends_on=['first']))
        added.content = 'add_item mutation'
        added.depends_on.append('add_item')
        updated = await store.update_item(added.id, content='updated', depends_on=['second'])
        assert updated is not None
        updated.content = 'update_item mutation'
        updated.depends_on.append('update_item')

        items = await store.get_items()
        assert [(item.content, item.depends_on) for item in items] == [
            ('original', ['first']),
            ('updated', ['second']),
        ]


@pytest.mark.parametrize('backend', ['memory', 'run_state'])
async def test_add_rejects_an_id_already_in_the_plan(backend: str) -> None:
    async with _durable_run_store_factory() as run_state_factory:
        store = InMemoryPlanStore() if backend == 'memory' else run_state_factory(None)
        await _assert_add_rejects_a_duplicate_id(store)


async def _assert_add_rejects_a_duplicate_id(store: PlanStore) -> None:
    item = await store.add_item(_item('first'))
    with pytest.raises(ValueError, match=f'A step with id {item.id!r} is already in this plan.'):
        await store.add_item(_item('again', id=item.id))


class TestEvents:
    async def test_created_updated_status_completed_deleted(self, store_factory: StoreFactory) -> None:
        events: list[PlanEvent] = []
        emitter = PlanEventEmitter()
        for kind in PlanEventType:
            emitter.on(kind, events.append)
        store = store_factory(emitter)

        item = await store.add_item(_item('task'))
        # content-only update -> UPDATED, no STATUS_CHANGED/COMPLETED
        await store.update_item(item.id, content='task!')
        # status -> in_progress: UPDATED + STATUS_CHANGED (not COMPLETED)
        await store.update_item(item.id, status=TaskStatus.in_progress)
        # status -> completed: UPDATED + STATUS_CHANGED + COMPLETED
        await store.update_item(item.id, status=TaskStatus.completed)
        await store.remove_item(item.id)

        kinds = [e.event_type for e in events]
        assert kinds == [
            PlanEventType.created,
            PlanEventType.updated,
            PlanEventType.updated,
            PlanEventType.status_changed,
            PlanEventType.updated,
            PlanEventType.status_changed,
            PlanEventType.completed,
            PlanEventType.deleted,
        ]
        # previous_state captured on updates
        update_events = [e for e in events if e.event_type is PlanEventType.updated]
        assert update_events[0].previous_state is not None
        assert update_events[0].previous_state.content == 'task'

    async def test_no_events_without_emitter(self, store_factory: StoreFactory) -> None:
        store = store_factory(None)
        item = await store.add_item(_item('x'))
        # update path with previous=None (no emitter) still works
        assert (await store.update_item(item.id, status=TaskStatus.completed)) is not None

    async def test_event_mutation_cannot_change_store_or_return_values(self, store_factory: StoreFactory) -> None:
        emitter = PlanEventEmitter()

        def mutate(event: PlanEvent) -> None:
            event.item.content = 'listener mutation'
            event.item.depends_on.append('listener')
            if event.previous_state is not None:
                event.previous_state.depends_on.append('previous listener')

        emitter.on(PlanEventType.created, mutate)
        emitter.on(PlanEventType.updated, mutate)
        store = store_factory(emitter)

        added = await store.add_item(_item('original', depends_on=['first']))
        assert (added.content, added.depends_on) == ('original', ['first'])
        updated = await store.update_item(added.id, content='updated', depends_on=['second'])
        assert updated is not None
        assert (updated.content, updated.depends_on) == ('updated', ['second'])

        stored = await store.get_item(added.id)
        assert stored is not None
        assert (stored.content, stored.depends_on) == ('updated', ['second'])


class TestSqliteSpecifics:
    def test_memory_database_rejected(self) -> None:
        with pytest.raises(ValueError, match="does not support ':memory:'"):
            SqlitePlanStore(':memory:')

    async def test_persists_across_instances(self, tmp_path: Path) -> None:
        database = str(tmp_path / 'p.db')
        store = SqlitePlanStore(database, session='s1')
        await store.set_items([_item('kept', status=TaskStatus.in_progress)])
        reopened = SqlitePlanStore(database, session='s1')
        items = await reopened.get_items()
        assert [i.content for i in items] == ['kept']
        assert items[0].status is TaskStatus.in_progress

    async def test_sessions_are_isolated(self, tmp_path: Path) -> None:
        database = str(tmp_path / 'p.db')
        s1 = SqlitePlanStore(database, session='s1')
        s2 = SqlitePlanStore(database, session='s2')
        await s1.add_item(_item('only-s1'))
        assert [i.content for i in await s1.get_items()] == ['only-s1']
        assert await s2.get_items() == []

    async def test_parent_and_depends_round_trip(self, tmp_path: Path) -> None:
        store = SqlitePlanStore(str(tmp_path / 'p.db'))
        parent = await store.add_item(_item('parent'))
        await store.add_item(_item('child', parent_id=parent.id, depends_on=[parent.id]))
        child = (await store.get_items())[1]
        assert child.parent_id == parent.id
        assert child.depends_on == [parent.id]

    async def test_uses_wal_and_a_long_busy_timeout(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Concurrent sessions share `plan.db`; local SQLite setup with no provider request, so not a VCR test."""
        database = str(tmp_path / 'p.db')
        timeouts: list[float] = []
        connect = sqlite3.connect

        def recording_connect(database: str, timeout: float) -> sqlite3.Connection:
            timeouts.append(timeout)
            return connect(database, timeout=timeout)

        monkeypatch.setattr(sqlite3, 'connect', recording_connect)
        await SqlitePlanStore(database).get_items()
        monkeypatch.undo()
        assert timeouts == [30]
        with closing(sqlite3.connect(database)) as connection:
            assert connection.execute('PRAGMA journal_mode').fetchone() == ('wal',)

    def test_invalid_table_name_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match='invalid table name'):
            SqlitePlanStore(str(tmp_path / 'p.db'), table='bad name;drop')

    async def test_connection_whose_schema_setup_fails_is_closed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A database another writer holds locked can't get the plan table, and the connection opened for it is closed.

        Left open, it would be garbage-collected later, as an unclosed-database `ResourceWarning` in whatever test is
        running then.
        """
        database = tmp_path / 'p.db'
        opened: list[sqlite3.Connection] = []
        connect = sqlite3.connect

        def connect_without_waiting(database: str, timeout: float) -> sqlite3.Connection:
            connection = connect(database, timeout=0, check_same_thread=False)
            opened.append(connection)
            return connection

        with closing(connect(database, isolation_level=None)) as writer:
            writer.execute('BEGIN EXCLUSIVE')
            monkeypatch.setattr(sqlite3, 'connect', connect_without_waiting)
            with pytest.raises(sqlite3.OperationalError, match='database is locked'):
                await SqlitePlanStore(str(database)).get_items()
        assert len(opened) == 1
        with pytest.raises(sqlite3.ProgrammingError, match='closed database'):
            opened[0].execute('SELECT 1')


class TestValidateTableName:
    def test_accepts_valid(self) -> None:
        validate_table_name('plan_items')

    def test_rejects_invalid(self) -> None:
        with pytest.raises(ValueError, match='invalid table name'):
            validate_table_name('1bad')
