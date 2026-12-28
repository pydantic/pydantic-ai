"""Calls on a caller-owned `sqlite3.Connection` take turns, however many SQLite stores share it.

No test here depends on timing. The first call stops at its first statement and stays there until the second
call has either ended or started waiting for the lock.
"""

from __future__ import annotations

import asyncio
import gc
import json
import sqlite3
import threading
import weakref
from collections.abc import Callable, Coroutine, Iterator
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, tzinfo
from functools import partial
from types import TracebackType
from typing import Protocol, TypeVar

import anyio
import anyio.from_thread
import anyio.to_thread
import pytest
from typing_extensions import TypeVarTuple

from pydantic_ai.conversation_store import ConversationConflict, ConversationRecord
from pydantic_ai_harness.conversation_store import SqliteConversationStore
from pydantic_ai_harness.media import SqliteMediaStore, media_uri_for
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    RunRecord,
    SqliteStepStore,
    StepEvent,
    ToolEffectRecord,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT


class _Connection(sqlite3.Connection):
    """Stops the first statement it is asked to run once `hold` is set, and records any run meanwhile."""

    hold = False
    hold_at = ''
    """Stop at the first statement that starts with this."""
    overlapped = False
    held: threading.Event
    second_call_settled: threading.Event
    release: threading.Event

    def execute(  # pyright: ignore[reportIncompatibleMethodOverride]  # the stores pass positional parameters only
        self, sql: str, parameters: tuple[object, ...] = (), /
    ) -> sqlite3.Cursor:
        if self.hold and not self.held.is_set() and sql.startswith(self.hold_at):
            self.held.set()
            assert self.release.wait(READINESS_WAIT_TIMEOUT)
        elif self.held.is_set() and not self.release.is_set():
            self.overlapped = True
        return super().execute(sql, parameters)


def _connect() -> _Connection:
    connection = sqlite3.connect(':memory:', check_same_thread=False, factory=_Connection)
    connection.held = threading.Event()
    connection.second_call_settled = threading.Event()
    connection.release = threading.Event()
    return connection


class _Lock(Protocol):
    def acquire(self, blocking: bool = ...) -> bool: ...

    def release(self) -> None: ...


class _WatchedLock:
    """A lock that says when a caller has to wait for it."""

    def __init__(self, lock: _Lock, waiting: threading.Event) -> None:
        self._lock = lock
        self._waiting = waiting

    def acquire(self) -> bool:
        if not self._lock.acquire(blocking=False):
            self._waiting.set()
            self._lock.acquire()
        return True

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.release()


_Args = TypeVarTuple('_Args')
_Result = TypeVar('_Result')
_Call = Callable[[str], Coroutine[object, object, None]]
"""Write something under a name through one store, then read it back."""


def _step_calls(connection: sqlite3.Connection) -> _Call:
    store = SqliteStepStore(connection=connection)

    async def call(name: str) -> None:
        await store.register_run(RunRecord(run_id=name))
        run = await store.get_run(run_id=name)
        assert run is not None and run.run_id == name

    return call


def _media_calls(connection: sqlite3.Connection) -> _Call:
    store = SqliteMediaStore(connection=connection)

    async def call(name: str) -> None:
        assert await store.get(await store.put(name.encode())) == name.encode()

    return call


def _conversation_calls(connection: sqlite3.Connection) -> _Call:
    store = SqliteConversationStore(connection=connection)

    async def call(name: str) -> None:
        record = ConversationRecord(
            conversation_id=name, revision=name, head_id=None, scope=None, updated_at=datetime.now(UTC)
        )
        await store.write_record(record, expected_revision=None)
        stored = await store.read_record(name)
        assert stored is not None and stored.conversation_id == name

    return call


_STORES = {'step': _step_calls, 'media': _media_calls, 'conversation': _conversation_calls}
# The second store, or `None` for the first one again.
_SHARING: list[tuple[str, str | None]] = [
    ('step', None),
    ('media', None),
    ('conversation', None),
    ('step', 'step'),
    ('media', 'media'),
    ('conversation', 'conversation'),
    ('step', 'media'),
    ('step', 'conversation'),
    ('media', 'conversation'),
]


@dataclass
class _Sharing:
    connection: _Connection
    first: _Call
    second: _Call


@pytest.fixture(params=_SHARING, ids=[f'{first}-and-{second or "itself"}' for first, second in _SHARING])
def sharing(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Sharing]:
    pair: tuple[str, str | None] = request.param
    first_kind, second_kind = pair
    with closing(_connect()) as connection:
        lock, rlock = threading.Lock, threading.RLock
        with monkeypatch.context() as patch:
            patch.setattr(threading, 'Lock', lambda: _WatchedLock(lock(), connection.second_call_settled))
            patch.setattr(threading, 'RLock', lambda: _WatchedLock(rlock(), connection.second_call_settled))
            first = _STORES[first_kind](connection)
            second = first if second_kind is None else _STORES[second_kind](connection)
        yield _Sharing(connection, first, second)


class _NoWaitLock:
    """A lock that fails a caller that would have to wait for it, rather than let it wait."""

    def __init__(self, lock: _Lock) -> None:
        self._lock = lock

    def acquire(self) -> bool:
        if not self._lock.acquire(blocking=False):
            raise AssertionError('the lock is taken')
        return True

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.release()


async def _wait(event: threading.Event) -> None:
    assert await anyio.to_thread.run_sync(event.wait, READINESS_WAIT_TIMEOUT)


async def _run_second_while_the_first_holds(
    connection: _Connection, second: Callable[[], Coroutine[object, object, None]]
) -> None:
    """Run `second` while the first call is inside a statement, then let the first one finish.

    The first one is released once `second` has ended or is waiting for the lock, so the two never run
    a statement at the same time, even when they don't take turns.
    """

    async def run_second() -> None:
        try:
            await second()
        finally:
            connection.second_call_settled.set()

    async with anyio.create_task_group() as tg:
        tg.start_soon(run_second)
        try:
            await _wait(connection.second_call_settled)
        finally:
            connection.release.set()


async def test_calls_take_turns(sharing: _Sharing) -> None:
    connection = sharing.connection
    connection.hold = True
    async with anyio.create_task_group() as tg:
        tg.start_soon(sharing.first, 'first')
        await _wait(connection.held)
        await _run_second_while_the_first_holds(sharing.connection, lambda: sharing.second('second'))
    assert not connection.overlapped


async def test_calls_from_two_event_loops_take_turns(sharing: _Sharing) -> None:
    connection = sharing.connection
    connection.hold = True

    async def in_another_loop() -> None:
        await anyio.to_thread.run_sync(anyio.run, sharing.second, 'second')

    async with anyio.create_task_group() as tg:
        tg.start_soon(sharing.first, 'first')
        await _wait(connection.held)
        await _run_second_while_the_first_holds(sharing.connection, in_another_loop)
    assert not connection.overlapped


async def test_a_task_cancelled_mid_call_keeps_its_turn_until_the_call_ends(
    sharing: _Sharing, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A native `asyncio` cancellation can reach the caller while its worker thread still uses the connection."""
    connection = sharing.connection
    connection.hold = True
    thread_finished = threading.Event()
    run_sync = anyio.to_thread.run_sync

    async def run_sync_and_report(func: Callable[[*_Args], _Result], *args: *_Args) -> _Result:
        def report() -> _Result:
            try:
                return func(*args)
            finally:
                thread_finished.set()

        return await run_sync(report)

    with monkeypatch.context() as patch:
        patch.setattr(anyio.to_thread, 'run_sync', run_sync_and_report)
        first = asyncio.ensure_future(sharing.first('first'))
        await _wait(connection.held)
    first.cancel()
    await asyncio.wait([first], timeout=0)
    try:
        await _run_second_while_the_first_holds(sharing.connection, lambda: sharing.second('second'))
    finally:
        # The connection is closed after the test, so the cancelled call's thread has to be done with it.
        await _wait(thread_finished)
    with pytest.raises(asyncio.CancelledError):
        await first
    assert not connection.overlapped


async def test_a_cancel_scope_cancelled_mid_call_keeps_its_turn_until_the_call_ends(sharing: _Sharing) -> None:
    connection = sharing.connection
    connection.hold = True
    scope = anyio.CancelScope()

    async def cancelled() -> None:
        with scope:
            await sharing.first('first')

    async with anyio.create_task_group() as tg:
        tg.start_soon(cancelled)
        await _wait(connection.held)
        scope.cancel()
        await _run_second_while_the_first_holds(sharing.connection, lambda: sharing.second('second'))
    assert not connection.overlapped


@pytest.mark.parametrize('kind', _STORES)
async def test_a_connection_is_freed_with_its_last_store(kind: str) -> None:
    connection = _connect()
    freed = threading.Event()
    weakref.finalize(connection, freed.set)
    first, second = _STORES[kind](connection), _STORES[kind](connection)
    await first('first')
    await second('second')
    connection.close()
    del connection, first
    gc.collect()
    assert not freed.is_set()
    del second
    gc.collect()
    # A worker thread can still be letting go of the last call it ran.
    await _wait(freed)


async def test_a_stale_write_and_a_media_put_take_turns() -> None:
    """On tables that already exist, a `put` waits for a write that ends in a conflict."""
    with closing(_connect()) as connection:
        lock, rlock = threading.Lock, threading.RLock
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(threading, 'Lock', lambda: _WatchedLock(lock(), connection.second_call_settled))
            patch.setattr(threading, 'RLock', lambda: _WatchedLock(rlock(), connection.second_call_settled))
            conversations = SqliteConversationStore(connection=connection)
            media = SqliteMediaStore(connection=connection)
        record = ConversationRecord(
            conversation_id='c', revision='first', head_id=None, scope=None, updated_at=datetime.now(UTC)
        )
        await conversations.write_record(record, expected_revision=None)
        await media.put(b'set up')
        uri = media_uri_for(b'kept')

        async def stale_write() -> None:
            with pytest.raises(ConversationConflict):
                await conversations.write_record(record, expected_revision='stale')

        async def put() -> None:
            await media.put(b'kept')

        connection.hold_at = 'SELECT revision'
        connection.hold = True
        async with anyio.create_task_group() as tg:
            tg.start_soon(stale_write)
            await _wait(connection.held)
            await _run_second_while_the_first_holds(connection, put)

        assert await media.exists(uri)
        assert not connection.overlapped


class _ReadingTimezone(tzinfo):
    """A timezone that reads through a store when asked for its offset."""

    def __init__(self, store: SqliteStepStore) -> None:
        self._store = store
        self.reads = 0

    def utcoffset(self, dt: datetime | None) -> timedelta:
        anyio.from_thread.run(partial(self._store.get_run, run_id='any'))
        self.reads += 1
        return timedelta(0)


async def _register_run(connection: sqlite3.Connection, at: datetime) -> None:
    await SqliteStepStore(connection=connection).register_run(RunRecord(run_id='r', started_at=at))


async def _append_event(connection: sqlite3.Connection, at: datetime) -> None:
    event = StepEvent(run_id='r', kind='run_started', step_index=0, timestamp=at)
    await SqliteStepStore(connection=connection).append_event(event)


async def _record_tool_effect(connection: sqlite3.Connection, at: datetime) -> None:
    effect = ToolEffectRecord(
        tool_call_id='t', tool_name='tool', run_id='r', status='completed', started_at=at, ended_at=at
    )
    await SqliteStepStore(connection=connection).record_tool_effect(effect)


async def _save_snapshot(connection: sqlite3.Connection, at: datetime) -> None:
    snapshot = ContinuableSnapshot(run_id='r', step_index=0, messages=[], timestamp=at)
    await SqliteStepStore(connection=connection).save_snapshot(snapshot)


async def _write_record(connection: sqlite3.Connection, at: datetime) -> None:
    record = ConversationRecord(conversation_id='c', revision='r', head_id=None, scope=None, updated_at=at)
    await SqliteConversationStore(connection=connection).write_record(record, expected_revision=None)


@pytest.mark.parametrize('write', [_register_run, _append_event, _record_tool_effect, _save_snapshot, _write_record])
async def test_a_value_can_read_through_a_store_while_it_is_formatted(
    write: Callable[[sqlite3.Connection, datetime], Coroutine[object, object, None]],
) -> None:
    """The store formats a value before it takes its turn, so the value's own code can use the connection."""
    with closing(sqlite3.connect(':memory:', check_same_thread=False, isolation_level=None)) as connection:
        rlock = threading.RLock
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(threading, 'RLock', lambda: _NoWaitLock(rlock()))
            timezone = _ReadingTimezone(SqliteStepStore(connection=connection))

        await write(connection, datetime(2026, 1, 1, tzinfo=timezone))

        assert timezone.reads


class _HandoverLock:
    """A reentrant lock that runs `on_free` each time its holder gives it up for good."""

    def __init__(self, lock: _Lock) -> None:
        self._lock = lock
        self._depth = 0
        self.on_free: Callable[[], None] = lambda: None

    def acquire(self) -> bool:
        self._lock.acquire()
        self._depth += 1
        return True

    def release(self) -> None:
        self._depth -= 1
        free = not self._depth
        self._lock.release()
        if free:
            self.on_free()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.release()


def _inline_histories(connection: sqlite3.Connection) -> None:
    """Two snapshot rows that hold their history inline."""
    connection.executemany(
        "INSERT INTO snapshots (run_id, step_index, timestamp, messages) VALUES (?, 0, '2026-01-01', '[]')",
        [('first',), ('second',)],
    )


def _inline_instructions(connection: sqlite3.Connection) -> None:
    """Two stored messages that hold long instructions inline."""
    connection.executemany(
        'INSERT INTO snapshot_messages (sha256, message) VALUES (?, ?)',
        [
            (key, json.dumps({'kind': 'request', 'parts': [], 'instructions': key * 2000}))
            for key in ('first', 'second')
        ],
    )


def _full_references(connection: sqlite3.Connection) -> None:
    """Two runs whose earlier snapshot references its whole history."""
    for run_id in ('first', 'second'):
        connection.executemany(
            "INSERT INTO snapshots (run_id, step_index, timestamp, messages) VALUES (?, ?, '2026-01-01', ?)",
            [(run_id, step, json.dumps({'stored_messages': 1})) for step in range(2)],
        )
    connection.execute("INSERT INTO snapshot_messages (sha256, message) VALUES ('m', '{}')")
    connection.execute(
        "INSERT INTO snapshot_message_refs (snapshot_seq, position, sha256) SELECT seq, 0, 'm' FROM snapshots"
    )


@pytest.mark.parametrize(
    'prepare, compact, count_rewritten',
    [
        pytest.param(
            _inline_histories,
            SqliteStepStore.compact_inline_snapshots,
            "SELECT count(*) FROM snapshots WHERE substr(messages, 1, 1) = '{'",
            id='histories',
        ),
        pytest.param(
            _inline_instructions,
            SqliteStepStore.compact_inline_snapshots,
            'SELECT count(*) FROM snapshot_instructions',
            id='instructions',
        ),
        pytest.param(
            _full_references,
            SqliteStepStore.compact_snapshot_deltas,
            'SELECT count(*) FROM snapshots WHERE base_seq IS NOT NULL',
            id='deltas',
        ),
    ],
)
async def test_another_call_gets_a_turn_during_a_clean_up(
    prepare: Callable[[sqlite3.Connection], None],
    compact: Callable[[SqliteStepStore], Coroutine[object, object, int]],
    count_rewritten: str,
) -> None:
    """The other call runs after the first of two rewrites, and ends before the second starts."""
    with closing(sqlite3.connect(':memory:', check_same_thread=False, isolation_level=None)) as connection:
        lock = _HandoverLock(threading.RLock())
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(threading, 'RLock', lambda: lock)
            store = SqliteStepStore(connection=connection, media_store=None)
        await store.get_run(run_id='set up')
        prepare(connection)
        rewritten_at_the_other_call: list[int] = []

        def rewritten() -> int:
            (count,) = connection.execute(count_rewritten).fetchone()
            return count

        def call_between_rewrites() -> None:
            if not rewritten_at_the_other_call and rewritten() == 1:
                rewritten_at_the_other_call.append(1)
                anyio.from_thread.run(partial(store.register_run, RunRecord(run_id='other')))
                assert rewritten() == 1

        lock.on_free = call_between_rewrites

        assert await compact(store) == 2

        assert rewritten_at_the_other_call == [1]
        assert await store.get_run(run_id='other') is not None
