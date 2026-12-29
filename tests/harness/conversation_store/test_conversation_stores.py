"""Tests for `SqliteConversationStore` and `PostgresConversationStore`.

Both run the shared `ConversationStoreContract`. `PostgresConversationStore` runs against
`SqlitePool`, the in-memory SQLite stand-in for a pool, and against one of its connections as a
caller-owned one; what only a real server shows is covered by
`pydantic_ai_harness/integration_tests/postgres`.
"""

from __future__ import annotations

import copy
import gc
import sqlite3
import weakref
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import AbstractAsyncContextManager, closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import anyio
import anyio.to_thread
import pytest
from pydantic import BaseModel, Field

from pydantic_ai import BinaryImage, Conversation, ModelMessage, ModelRequest, ModelResponse, UserPromptPart
from pydantic_ai.conversation_store import (
    ConversationConflict,
    ConversationEntry,
    ConversationRecord,
    ConversationStore,
    InMemoryConversationStore,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import StatePart, TextPart, ToolCallPart, ToolReturnPart, UserSource
from pydantic_ai_harness.conversation_search import ConversationStoreHistorySource, SqliteIndexedHistorySource
from pydantic_ai_harness.conversation_store import PostgresConversationStore, SqliteConversationStore
from pydantic_ai_harness.media import FileMediaStore, MediaContext, PostgresConnection
from pydantic_ai_harness.step_persistence import SqliteStepStore
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness._postgres_sqlite import SqliteConnection, SqlitePool
from tests.harness.conversation_store._contract import Backend, ConversationStoreContract


def _sqlite_backend(store: SqliteConversationStore, db: Callable[[], sqlite3.Connection], *, owned: bool) -> Backend:
    def query(sql: str, *params: object) -> int:
        conn = db()
        try:
            row = conn.execute(sql, params).fetchone()
            conn.commit()
            return row[0] if row is not None and row[0] is not None else 0
        finally:
            if owned:
                conn.close()

    async def count_entries() -> int:
        return query('SELECT count(*) FROM conversation_entries')

    async def count_messages() -> int:
        return query('SELECT count(*) FROM conversation_messages')

    async def delete_entry(entry_id: str) -> None:
        query('DELETE FROM conversation_entries WHERE id = ?', entry_id)

    async def delete_messages() -> None:
        query('DELETE FROM conversation_messages')

    async def stored_message_bytes() -> int:
        return query('SELECT sum(length(message)) FROM conversation_messages')

    return Backend(store, count_entries, count_messages, delete_entry, delete_messages, stored_message_bytes)


class TestSqliteConversationStoreOnAFile(ConversationStoreContract):
    @pytest.fixture
    def backend(self, tmp_path: Path) -> Backend:
        database = tmp_path / 'conversations.db'
        store = SqliteConversationStore(database=database)
        return _sqlite_backend(store, lambda: sqlite3.connect(database), owned=True)


class TestSqliteConversationStoreOnACallerConnection(ConversationStoreContract):
    @pytest.fixture
    def backend(self) -> Iterator[Backend]:
        connection = sqlite3.connect(':memory:', check_same_thread=False, isolation_level=None)
        yield _sqlite_backend(SqliteConversationStore(connection=connection), lambda: connection, owned=False)
        connection.close()


class TestSqliteConversationStoreWithSearchIndex(ConversationStoreContract):
    @pytest.fixture
    def backend(self, tmp_path: Path) -> Backend:
        database = tmp_path / 'conversations_indexed.db'
        store = SqliteConversationStore(database=database, search_index=True)
        return _sqlite_backend(store, lambda: sqlite3.connect(database), owned=True)


class TestSqliteConversationStoreOnACallerConnectionWithSearchIndex(ConversationStoreContract):
    @pytest.fixture
    def backend(self) -> Iterator[Backend]:
        connection = sqlite3.connect(':memory:', check_same_thread=False, isolation_level=None)
        yield _sqlite_backend(
            SqliteConversationStore(connection=connection, search_index=True), lambda: connection, owned=False
        )
        connection.close()


async def test_an_update_on_a_caller_connection_commits(tmp_path: Path) -> None:
    """A connection with Python's default isolation level opens a transaction before an `UPDATE`, which the store closes."""
    database = tmp_path / 'conversations.db'
    with closing(sqlite3.connect(database, check_same_thread=False)) as connection:
        store = SqliteConversationStore(connection=connection)
        conversation = Conversation(messages=[ModelRequest(parts=[UserPromptPart('one')])])
        await store.save(conversation)
        await store.update(conversation.conversation_id, title='Trip')
        with closing(sqlite3.connect(database)) as other:
            assert other.execute('SELECT title FROM conversation_records').fetchall() == [('Trip',)]


async def test_sqlite_creates_its_tables_again_after_a_caller_rolls_them_back() -> None:
    with closing(sqlite3.connect(':memory:', check_same_thread=False, isolation_level=None)) as connection:
        store = SqliteConversationStore(connection=connection)
        connection.execute('BEGIN')
        assert await store.list_conversations() == []
        connection.execute('ROLLBACK')

        await store.save(conversation := Conversation())
        assert await store.load(conversation.conversation_id) == conversation


def _postgres_backend(store: PostgresConversationStore, pool: SqlitePool) -> Backend:
    async def count(sql: str) -> int:
        async with pool.acquire() as connection:
            value = await connection.fetchval(sql)
        return int(value) if isinstance(value, int) else 0

    async def count_entries() -> int:
        return await pool.count_rows('app_conv_entries')

    async def count_messages() -> int:
        return await pool.count_rows('app_conv_messages')

    async def delete_entry(entry_id: str) -> None:
        async with pool.acquire() as connection:
            await connection.execute('DELETE FROM app_conv_entries WHERE id = $1', entry_id)

    async def delete_messages() -> None:
        async with pool.acquire() as connection:
            await connection.execute('DELETE FROM app_conv_messages')

    async def stored_message_bytes() -> int:
        return await count('SELECT sum(length(message)) FROM app_conv_messages')

    return Backend(store, count_entries, count_messages, delete_entry, delete_messages, stored_message_bytes)


class TestPostgresConversationStore(ConversationStoreContract):
    @pytest.fixture
    def backend(self) -> Iterator[Backend]:
        pool = SqlitePool()
        yield _postgres_backend(PostgresConversationStore(pool, table='app'), pool)
        pool.close()


class TestPostgresConversationStoreOnACallerConnection(ConversationStoreContract):
    @pytest.fixture
    def backend(self) -> Iterator[Backend]:
        pool = SqlitePool()
        connection = SqliteConnection(pool.db, pool.statements)
        yield _postgres_backend(PostgresConversationStore(connection=connection, table='app'), pool)
        pool.close()


class TestPostgresConversationStoreWithSearchIndex(ConversationStoreContract):
    @pytest.fixture
    def backend(self) -> Iterator[Backend]:
        pool = SqlitePool()
        yield _postgres_backend(PostgresConversationStore(pool, table='app', search_index=True), pool)
        pool.close()


class TestPostgresConversationStoreOnACallerConnectionWithSearchIndex(ConversationStoreContract):
    @pytest.fixture
    def backend(self) -> Iterator[Backend]:
        pool = SqlitePool()
        connection = SqliteConnection(pool.db, pool.statements)
        yield _postgres_backend(PostgresConversationStore(connection=connection, table='app', search_index=True), pool)
        pool.close()


async def test_postgres_delete_conflicts_when_the_record_changes_after_it_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A delete whose record is saved again between its read and its delete raises instead of deleting the new one."""
    pool = SqlitePool()
    store = PostgresConversationStore(pool, table='app')
    conversation = Conversation(messages=[ModelRequest(parts=[UserPromptPart('hi')])])
    await store.save(conversation)
    record = await store.read_record(conversation.conversation_id)
    assert record is not None
    lock_histories = store._lock_histories  # pyright: ignore[reportPrivateUsage]

    async def save_in_between(connection: PostgresConnection, root_ids: set[str]) -> None:
        await connection.execute(
            'UPDATE app_conv_records SET revision = $1 WHERE conversation_id = $2',
            'saved-since',
            record.conversation_id,
        )
        await lock_histories(connection, root_ids)

    monkeypatch.setattr(store, '_lock_histories', save_in_between)
    with pytest.raises(ConversationConflict):
        await store.delete_record(record.conversation_id, expected_revision=record.revision)
    pool.close()


def test_sqlite_store_needs_exactly_one_of_database_or_connection(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='exactly one'):
        SqliteConversationStore()
    with closing(sqlite3.connect(':memory:')) as connection, pytest.raises(ValueError, match='exactly one'):
        SqliteConversationStore(database=tmp_path / 'a.db', connection=connection)


def test_postgres_store_needs_exactly_one_of_pool_or_connection() -> None:
    pool = SqlitePool()
    with pytest.raises(ValueError, match='exactly one'):
        PostgresConversationStore()
    with pytest.raises(ValueError, match='exactly one'):
        PostgresConversationStore(pool, connection=SqliteConnection(pool.db, pool.statements))
    pool.close()


def test_postgres_store_rejects_an_invalid_table_name() -> None:
    pool = SqlitePool()
    with pytest.raises(ValueError, match='invalid table name'):
        PostgresConversationStore(pool, table='Bad-Name')
    pool.close()


async def test_postgres_store_creates_its_schema_once_under_concurrent_first_use() -> None:
    pool = SqlitePool()
    store = PostgresConversationStore(pool, media_store=None)

    async with anyio.create_task_group() as tg:
        for _ in range(3):
            tg.start_soon(store.read_record, 'unknown')

    assert sum('CREATE TABLE IF NOT EXISTS step_persistence_conv_records' in s for s in pool.statements) == 1
    pool.close()


async def test_postgres_store_on_existing_tables_issues_no_ddl() -> None:
    """Postgres checks `CREATE` on the schema before `IF NOT EXISTS`, so a role without it needs no DDL."""
    pool = SqlitePool()
    await PostgresConversationStore(pool, media_store=None).read_record('unknown')
    pool.statements.clear()

    await PostgresConversationStore(pool, media_store=None).read_record('unknown')

    assert not any(statement.startswith(('CREATE', 'SELECT pg_advisory')) for statement in pool.statements)
    pool.close()


async def test_concurrent_saves_on_a_caller_connection_take_turns() -> None:
    """Saves share the connection with the media they store first, so neither runs inside another's savepoint."""
    with closing(sqlite3.connect(':memory:', check_same_thread=False, isolation_level=None)) as connection:
        store = SqliteConversationStore(connection=connection)
        conversations = [
            Conversation(
                messages=[
                    ModelRequest(
                        parts=[UserPromptPart([str(i), BinaryImage(data=bytes([i]) * 100_000, media_type='image/png')])]
                    )
                ]
            )
            for i in range(20)
        ]

        async with anyio.create_task_group() as tg:
            for conversation in conversations:
                tg.start_soon(store.save, conversation)

        assert [await store.load(c.conversation_id) for c in conversations] == conversations


async def test_postgres_other_write_errors_are_not_conflicts() -> None:
    pool = SqlitePool()
    store = PostgresConversationStore(pool, media_store=None)
    entry = ConversationEntry(parent_id=None, message=ModelRequest(parts=[UserPromptPart('one')]))
    await store.write_record(
        ConversationRecord(conversation_id='a', head_id=entry.id), new_entries=[entry], expected_revision=None
    )

    with pytest.raises(sqlite3.IntegrityError):
        await store.write_record(
            ConversationRecord(conversation_id='b', head_id=entry.id), new_entries=[entry], expected_revision=None
        )
    pool.close()


def _prompt(text: str) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(text)])


async def test_postgres_entries_record_the_first_entry_of_their_history() -> None:
    """A fork's entries share the first entry of the history it continues, which picks the lock its writes take."""
    pool = SqlitePool()
    store = PostgresConversationStore(pool, media_store=None)
    original = Conversation(messages=[_prompt('one'), _prompt('two')])
    first, second = await store.save(original)
    fork = await store.fork(original.conversation_id, at=1)
    fork.messages.append(_prompt('three'))
    [added] = await store.save(fork)

    rows = dict(pool.db.execute('SELECT id, root_id FROM step_persistence_conv_entries'))
    assert rows == {first.id: first.id, second.id: first.id, added.id: first.id}
    pool.close()


async def test_postgres_writes_and_deletes_in_one_history_take_its_lock() -> None:
    pool = SqlitePool()
    store = PostgresConversationStore(pool, media_store=None)
    original = Conversation(messages=[_prompt('one')])
    await store.save(original)

    def locks() -> int:
        return sum('pg_advisory_xact_lock' in statement for statement in pool.statements)

    before = locks()
    await store.fork(original.conversation_id)
    after_fork = locks()
    await store.delete(original.conversation_id)

    assert (after_fork - before, locks() - after_fork) == (1, 1)
    pool.close()


async def test_postgres_a_write_that_loses_a_race_with_a_delete_conflicts(monkeypatch: pytest.MonkeyPatch) -> None:
    """A delete can release an entry after the write looked it up; the foreign key then turns it into a conflict."""
    pool = SqlitePool()
    pool.db.execute('PRAGMA foreign_keys = ON')
    store = PostgresConversationStore(pool, media_store=None)

    async def released_after_lookup(_connection: object, entry_ids: set[str]) -> dict[str, str]:
        return {entry_id: entry_id for entry_id in entry_ids}

    monkeypatch.setattr(store, '_roots', released_after_lookup)
    entry = ConversationEntry(parent_id='released', message=_prompt('one'))
    with pytest.raises(ConversationConflict):
        await store.write_record(
            ConversationRecord(conversation_id='c', head_id=entry.id), new_entries=[entry], expected_revision=None
        )
    pool.close()


def test_sqlite_store_rejects_an_in_memory_database_path() -> None:
    with pytest.raises(ValueError, match="`database=':memory:'` is not supported"):
        SqliteConversationStore(database=':memory:')


async def test_first_use_of_a_caller_connection_leaves_its_open_transaction_to_the_caller() -> None:
    with closing(sqlite3.connect(':memory:', check_same_thread=False, isolation_level=None)) as connection:
        connection.execute('CREATE TABLE app (value TEXT)')
        connection.execute('BEGIN')
        connection.execute("INSERT INTO app VALUES ('uncommitted')")
        store = SqliteConversationStore(connection=connection, media_store=None)

        await store.read_record('unknown')
        connection.execute('ROLLBACK')

        assert connection.execute('SELECT count(*) FROM app').fetchone() == (0,)


class _RollBack(Exception):
    """Raised inside a transaction block to roll it back."""


def _image_prompt(text: str) -> ModelRequest:
    """A prompt with an image past the default threshold, so a save externalizes it."""
    return ModelRequest(
        parts=[UserPromptPart([text, BinaryImage(data=text.encode() * 100_000, media_type='image/png')])]
    )


async def test_postgres_on_a_caller_connection_commits_and_rolls_back_with_its_transaction() -> None:
    """A save, the tables it creates and its media join the caller's transaction, and are created again after a rollback."""
    pool = SqlitePool()
    connection = SqliteConnection(pool.db, pool.statements)
    store = PostgresConversationStore(connection=connection)
    rolled_back = Conversation(messages=[_image_prompt('a')])
    with pytest.raises(_RollBack):
        async with connection.transaction():
            await store.save(rolled_back)
            assert await store.load(rolled_back.conversation_id) == rolled_back
            raise _RollBack
    assert pool.db.execute("SELECT count(*) FROM sqlite_master WHERE type = 'table'").fetchone() == (0,)

    committed = Conversation(messages=[_image_prompt('b')])
    async with connection.transaction():
        await store.save(committed)

    on_the_pool = PostgresConversationStore(pool)
    assert await on_the_pool.load(committed.conversation_id) == committed
    assert await on_the_pool.load(rolled_back.conversation_id) is None
    assert await pool.count_rows('step_persistence_media') == 1
    pool.close()


async def test_postgres_a_save_on_a_caller_connection_commits_and_rolls_back_with_the_callers_own_writes() -> None:
    """The docs' `save_with_usage`: the save and a usage row pointing at its last entry commit or roll back together."""
    pool = SqlitePool()
    async with pool.acquire() as connection:
        await connection.execute(
            'CREATE TABLE usage '
            '(conversation_id TEXT NOT NULL, entry_id TEXT NOT NULL, tokens INTEGER CHECK (tokens >= 0))'
        )

    async def save_with_usage(conversation: Conversation, tokens: int) -> None:
        async with pool.acquire() as connection, connection.transaction():
            store = PostgresConversationStore(connection=connection)
            entries = await store.save(conversation)
            await connection.execute(
                'INSERT INTO usage (conversation_id, entry_id, tokens) VALUES ($1, $2, $3)',
                conversation.conversation_id,
                entries[-1].id,
                tokens,
            )

    committed = Conversation(messages=[_prompt('committed')])
    await save_with_usage(committed, 10)
    rolled_back = Conversation(messages=[_prompt('rolled back')])
    with pytest.raises(sqlite3.IntegrityError):
        await save_with_usage(rolled_back, -1)

    on_the_pool = PostgresConversationStore(pool)
    record = await on_the_pool.read_record(committed.conversation_id)
    assert record is not None
    async with pool.acquire() as connection:
        assert await connection.fetch('SELECT conversation_id, entry_id, tokens FROM usage') == [
            (committed.conversation_id, record.head_id, 10)
        ]
    assert await on_the_pool.load(rolled_back.conversation_id) is None
    pool.close()


async def test_postgres_a_conflicting_save_leaves_the_caller_transaction_usable() -> None:
    """A save runs in a savepoint, so a conflict undoes only its own writes."""
    pool = SqlitePool()
    connection = SqliteConnection(pool.db, pool.statements)
    store = PostgresConversationStore(connection=connection, media_store=None)
    conversation = Conversation(messages=[_prompt('one')])
    [stored] = await store.save(conversation)
    lost = ConversationEntry(parent_id=stored.id, message=_prompt('lost'))
    other = Conversation(messages=[_prompt('other')])

    async with connection.transaction():
        conversation.messages.append(_prompt('two'))
        await store.save(conversation)
        with pytest.raises(ConversationConflict):
            await store.write_record(
                ConversationRecord(conversation_id=conversation.conversation_id, head_id=lost.id),
                new_entries=[lost],
                expected_revision='stale',
            )
        await store.save(other)

    on_the_pool = PostgresConversationStore(pool, media_store=None)
    assert await on_the_pool.load(conversation.conversation_id) == conversation
    assert await on_the_pool.load(other.conversation_id) == other
    assert await pool.count_rows('step_persistence_conv_entries') == 3
    pool.close()


class _OneStatementAtATime:
    """A connection that, like asyncpg's, refuses a statement or transaction while another is running."""

    def __init__(self, connection: PostgresConnection) -> None:
        self._connection = connection
        self._busy = False

    def transaction(self) -> AbstractAsyncContextManager[object]:
        return self._connection.transaction()

    async def execute(self, query: str, *args: object) -> object:
        await self.fetch(query, *args)
        return None

    async def fetchval(self, query: str, *args: object) -> object:
        row = await self.fetchrow(query, *args)
        return None if row is None else row[0]

    async def fetchrow(self, query: str, *args: object) -> Sequence[object] | None:
        rows = await self.fetch(query, *args)
        return rows[0] if rows else None

    async def fetch(self, query: str, *args: object) -> Sequence[Sequence[object]]:
        assert not self._busy, 'another operation is in progress'
        self._busy = True
        try:
            return await self._connection.fetch(query, *args)
        finally:
            self._busy = False


async def test_postgres_concurrent_calls_on_a_caller_connection_take_turns() -> None:
    """Saves share the connection with each other, the loads and the media they store, so each call waits its turn."""
    pool = SqlitePool()
    connection = _OneStatementAtATime(SqliteConnection(pool.db, pool.statements))
    store = PostgresConversationStore(connection=connection)
    conversations = [Conversation(messages=[_image_prompt(str(i))]) for i in range(5)]

    async with anyio.create_task_group() as tg:
        for conversation in conversations:
            tg.start_soon(store.save, conversation)
            tg.start_soon(store.load, conversation.conversation_id)

    assert [await store.load(c.conversation_id) for c in conversations] == conversations
    pool.close()


class _StallsOnARead(_OneStatementAtATime):
    """Stalls the first read of a record until it's cancelled, after setting `stalled`."""

    def __init__(self, connection: PostgresConnection) -> None:
        super().__init__(connection)
        self.stalled = anyio.Event()

    async def fetch(self, query: str, *args: object) -> Sequence[Sequence[object]]:
        if query.startswith('SELECT record') and not self.stalled.is_set():
            self.stalled.set()
            await anyio.sleep_forever()
        return await super().fetch(query, *args)


async def test_postgres_a_cancelled_call_on_a_caller_connection_hands_it_to_the_next() -> None:
    """A call cancelled by an outer scope while it holds the connection releases it to the call waiting behind it."""
    pool = SqlitePool()
    connection = _StallsOnARead(SqliteConnection(pool.db, pool.statements))
    store = PostgresConversationStore(connection=connection, media_store=None)
    conversation = Conversation(messages=[_prompt('waiting')])

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as waiting:
            async with anyio.create_task_group() as stalled:
                stalled.start_soon(store.read_record, 'stalled')
                await connection.stalled.wait()
                waiting.start_soon(store.save, conversation)
                await anyio.wait_all_tasks_blocked()
                stalled.cancel_scope.cancel()

    assert await store.load(conversation.conversation_id) == conversation
    pool.close()


async def test_postgres_on_a_caller_connection_refuses_a_transaction_a_begin_statement_started() -> None:
    """As asyncpg does, and the docs warn, a save can't open its savepoint in a transaction a `BEGIN` statement started."""
    pool = SqlitePool()
    connection = SqliteConnection(pool.db, pool.statements)
    store = PostgresConversationStore(connection=connection, media_store=None)
    assert await store.read_record('unknown') is None
    await connection.execute('BEGIN')
    with pytest.raises(sqlite3.InterfaceError, match='manually started transaction'):
        await store.save(Conversation(messages=[_prompt('one')]))
    await connection.execute('ROLLBACK')
    pool.close()


async def test_postgres_on_a_caller_connection_looks_for_its_tables_on_every_call() -> None:
    """Nothing tells a store whether the transaction its tables were created in, by it or another store, committed."""
    pool = SqlitePool()
    connection = SqliteConnection(pool.db, pool.statements)
    first = PostgresConversationStore(connection=connection, media_store=None)
    second = PostgresConversationStore(connection=connection, media_store=None)
    with pytest.raises(_RollBack):
        async with connection.transaction():
            await first.read_record('unknown')
            await second.read_record('unknown')
            raise _RollBack

    assert await second.read_record('unknown') is None
    pool.statements.clear()
    await first.read_record('unknown')
    await second.read_record('unknown')
    assert sum('to_regclass' in statement for statement in pool.statements) == 2
    pool.close()


_MAX_INDEXED_CHARS = 32_768
_MAX_TOKEN_BYTES = 256


def _search_turn(
    prompt: str,
    reply: str,
    *,
    run_id: str | None = None,
    timestamp: datetime | None = None,
) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(prompt)], run_id=run_id, timestamp=timestamp),
        ModelResponse(parts=[TextPart(reply)], run_id=run_id, timestamp=timestamp or datetime(2026, 8, 4, tzinfo=UTC)),
    ]


async def _save_entries(
    store: ConversationStore,
    conversation_id: str,
    messages: list[ModelMessage],
    *,
    scope: str | None = None,
) -> list[ConversationEntry]:
    return await store.save(Conversation(conversation_id=conversation_id, messages=messages), scope=scope)


@dataclass
class _IndexedStoreFixture:
    kind: Literal['sqlite_file', 'sqlite_conn', 'postgres']
    store: SqliteConversationStore | PostgresConversationStore
    unindexed_store: SqliteConversationStore | PostgresConversationStore
    count_search_rows: Callable[[], Awaitable[int]]
    mark_version_stale: Callable[[], Awaitable[None]]
    delete_entry_raw: Callable[[str], Awaitable[None]]
    corrupt_entry_message: Callable[[str], Awaitable[None]]
    read_indexed_tokens: Callable[[str], Awaitable[str]]
    media_store: FileMediaStore


def _make_sqlite_file_index_fixture(tmp_path: Path, media_store: FileMediaStore) -> _IndexedStoreFixture:
    db_path = tmp_path / 'indexed.db'
    store = SqliteConversationStore(database=db_path, media_store=media_store, search_index=True)
    unindexed = SqliteConversationStore(database=db_path, media_store=media_store, search_index=False)

    async def count_rows() -> int:
        with closing(sqlite3.connect(db_path)) as conn:
            return int(conn.execute('SELECT count(*) FROM conversation_entry_search').fetchone()[0])

    async def mark_stale() -> None:
        with closing(sqlite3.connect(db_path)) as conn:
            conn.execute("UPDATE conversation_entry_search SET version = 'stale'")
            conn.commit()

    async def delete_entry_raw(entry_id: str) -> None:
        def _delete() -> None:
            with closing(sqlite3.connect(db_path)) as conn:
                conn.execute('DELETE FROM conversation_entries WHERE id = ?', (entry_id,))
                conn.commit()

        await anyio.to_thread.run_sync(_delete)

    async def corrupt_entry_message(entry_id: str) -> None:
        def _corrupt() -> None:
            with closing(sqlite3.connect(db_path)) as conn:
                conn.execute(
                    'UPDATE conversation_messages SET message = ? '
                    'WHERE sha256 = (SELECT sha256 FROM conversation_entries WHERE id = ?)',
                    ('{corrupt json', entry_id),
                )
                conn.commit()

        await anyio.to_thread.run_sync(_corrupt)

    async def read_indexed_tokens(entry_id: str) -> str:
        with closing(sqlite3.connect(db_path)) as conn:
            row = conn.execute(
                'SELECT tokens FROM conversation_entry_search WHERE entry_id = ?', (entry_id,)
            ).fetchone()
            assert row is not None
            return str(row[0])

    return _IndexedStoreFixture(
        'sqlite_file',
        store,
        unindexed,
        count_rows,
        mark_stale,
        delete_entry_raw,
        corrupt_entry_message,
        read_indexed_tokens,
        media_store,
    )


def _make_sqlite_conn_index_fixture(conn: sqlite3.Connection, media_store: FileMediaStore) -> _IndexedStoreFixture:
    store = SqliteConversationStore(connection=conn, media_store=media_store, search_index=True)
    unindexed = SqliteConversationStore(connection=conn, media_store=media_store, search_index=False)

    async def count_rows() -> int:
        return int(conn.execute('SELECT count(*) FROM conversation_entry_search').fetchone()[0])

    async def mark_stale() -> None:
        conn.execute("UPDATE conversation_entry_search SET version = 'stale'")

    async def delete_entry_raw(entry_id: str) -> None:
        await anyio.to_thread.run_sync(conn.execute, 'DELETE FROM conversation_entries WHERE id = ?', (entry_id,))

    async def corrupt_entry_message(entry_id: str) -> None:
        await anyio.to_thread.run_sync(
            conn.execute,
            'UPDATE conversation_messages SET message = ? '
            'WHERE sha256 = (SELECT sha256 FROM conversation_entries WHERE id = ?)',
            ('{corrupt json', entry_id),
        )

    async def read_indexed_tokens(entry_id: str) -> str:
        row = conn.execute('SELECT tokens FROM conversation_entry_search WHERE entry_id = ?', (entry_id,)).fetchone()
        assert row is not None
        return str(row[0])

    return _IndexedStoreFixture(
        'sqlite_conn',
        store,
        unindexed,
        count_rows,
        mark_stale,
        delete_entry_raw,
        corrupt_entry_message,
        read_indexed_tokens,
        media_store,
    )


def _make_postgres_index_fixture(pool: SqlitePool, media_store: FileMediaStore) -> _IndexedStoreFixture:
    store = PostgresConversationStore(pool, table='app', media_store=media_store, search_index=True)
    unindexed = PostgresConversationStore(pool, table='app', media_store=media_store, search_index=False)

    async def count_rows() -> int:
        return await pool.count_rows('app_conv_entry_search')

    async def mark_stale() -> None:
        pool.db.execute("UPDATE app_conv_entry_search SET version = 'stale'")

    async def delete_entry_raw(entry_id: str) -> None:
        async with pool.acquire() as connection:
            await connection.execute('DELETE FROM app_conv_entries WHERE id = $1', entry_id)

    async def corrupt_entry_message(entry_id: str) -> None:
        async with pool.acquire() as connection:
            await connection.execute(
                'UPDATE app_conv_messages SET message = $1 '
                'WHERE sha256 = (SELECT sha256 FROM app_conv_entries WHERE id = $2)',
                '{corrupt json',
                entry_id,
            )

    async def read_indexed_tokens(entry_id: str) -> str:
        async with pool.acquire() as connection:
            val = await connection.fetchval('SELECT tokens FROM app_conv_entry_search WHERE entry_id = $1', entry_id)
            assert val is not None
            return str(val)

    return _IndexedStoreFixture(
        'postgres',
        store,
        unindexed,
        count_rows,
        mark_stale,
        delete_entry_raw,
        corrupt_entry_message,
        read_indexed_tokens,
        media_store,
    )


@pytest.fixture(params=['sqlite_file', 'sqlite_conn', 'postgres'])
def indexed_store_fixture(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[_IndexedStoreFixture]:
    media_store = FileMediaStore(tmp_path / 'media')
    if request.param == 'sqlite_file':
        yield _make_sqlite_file_index_fixture(tmp_path, media_store)
        return
    if request.param == 'sqlite_conn':
        conn = sqlite3.connect(':memory:', check_same_thread=False)
        try:
            yield _make_sqlite_conn_index_fixture(conn, media_store)
        finally:
            conn.close()
        return
    pool = SqlitePool()
    try:
        yield _make_postgres_index_fixture(pool, media_store)
    finally:
        pool.close()


async def test_opt_in_default_creates_no_search_tables_and_refuses_reindex(tmp_path: Path) -> None:
    sqlite_store = SqliteConversationStore(database=tmp_path / 'plain.db')
    await _save_entries(sqlite_store, 'c1', _search_turn('hello', 'world'))
    with closing(sqlite3.connect(tmp_path / 'plain.db')) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        triggers = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")}
    assert not any('search' in name for name in tables)
    assert not any('search' in name for name in triggers)
    with pytest.raises(UserError, match=r'reindex_search\(\)` requires'):
        await sqlite_store.reindex_search()

    pool = SqlitePool()
    pg_store = PostgresConversationStore(pool, table='plain')
    await _save_entries(pg_store, 'c1', _search_turn('hello', 'world'))
    pg_tables = {row[0] for row in pool.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert 'plain_conv_entry_search' not in pg_tables
    assert 'plain_conv_entry_state' not in pg_tables
    with pytest.raises(UserError, match=r'reindex_search\(\)` requires'):
        await pg_store.reindex_search()
    pool.close()


async def test_indexed_externalized_large_text_and_caps(indexed_store_fixture: _IndexedStoreFixture) -> None:
    store = indexed_store_fixture.store
    # Large text > 64 KiB (triggers MediaStore externalization) with searchable terms before and after _MAX_INDEXED_CHARS,
    # a NUL byte between adjacent words, and an over-256-byte token.
    overlong_token = 'x' * (_MAX_TOKEN_BYTES + 10)
    early_text = f'prefix_narwhal\x00after_nul {overlong_token} ' + ('pad ' * 100)
    late_text = 'z' * (_MAX_INDEXED_CHARS + 50_000) + ' suffix_unreachable_walrus'
    [big_user_entry, _] = await _save_entries(store, 'big', _search_turn(early_text + late_text, 'ok'), scope='ada')

    # Word-boundary truncation: a word spanning the 32,768-char rendered cut is dropped (not indexed as a fragment),
    # while a word ending right before the cut is kept.
    prefix_len = len('User: ')
    split_pad = 'a ' * ((_MAX_INDEXED_CHARS - prefix_len) // 2 - 2)
    split_msg = split_pad + 'splitboundaryword'
    [split_user_entry, _] = await _save_entries(store, 'split-cut', _search_turn(split_msg, 'ok'), scope='ada')

    exact_pad = 'a' * (_MAX_INDEXED_CHARS - prefix_len - 5)
    exact_msg = exact_pad + ' tail after_cut_token'
    await _save_entries(store, 'exact-cut', _search_turn(exact_msg, 'ok'), scope='ada')

    source = ConversationStoreHistorySource(store, conversation_scope='ada')
    found = await source.search('prefix_narwhal', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert [m.conversation_id for m in found] == ['big']
    after_nul = await source.search('after_nul', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert [m.conversation_id for m in after_nul] == ['big']
    assert (
        await source.search('prefix_narwhalafter_nul', conversation_id=None, run_id=None, limit=5, context_lines=0)
        == []
    )
    assert (
        await source.search('suffix_unreachable_walrus', conversation_id=None, run_id=None, limit=5, context_lines=0)
        == []
    )
    assert await source.search(overlong_token, conversation_id=None, run_id=None, limit=5, context_lines=0) == []
    assert overlong_token not in (await indexed_store_fixture.read_indexed_tokens(big_user_entry.id)).split()
    # At 32,768 rendered chars, the first 4 chars of `splitboundaryword` (`spli`) cross the cut and must be dropped.
    assert await source.search('spli', conversation_id=None, run_id=None, limit=5, context_lines=0) == []
    assert 'spli' not in (await indexed_store_fixture.read_indexed_tokens(split_user_entry.id)).split()
    assert await source.search('splitboundaryword', conversation_id=None, run_id=None, limit=5, context_lines=0) == []
    assert [
        m.conversation_id
        for m in await source.search('tail', conversation_id=None, run_id=None, limit=5, context_lines=0)
    ] == ['exact-cut']
    assert await source.search('after_cut_token', conversation_id=None, run_id=None, limit=5, context_lines=0) == []


async def test_indexed_excludes_pydantic_excluded_fields_in_tool_return(
    indexed_store_fixture: _IndexedStoreFixture,
) -> None:
    """ToolReturnPart Pydantic models with `Field(exclude=True)` must not leak into the search index."""

    class RedactedPayload(BaseModel):
        public_note: str
        hidden_secret: str = Field(exclude=True)

    store = indexed_store_fixture.store
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('run check')]),
        ModelResponse(parts=[ToolCallPart('inspect', {})]),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    'inspect',
                    RedactedPayload(public_note='visible_otter_marker', hidden_secret='classified_unicorn_secret'),
                )
            ]
        ),
        ModelResponse(parts=[TextPart('done')]),
    ]
    await _save_entries(store, 'redacted', messages, scope='ada')
    source = ConversationStoreHistorySource(store, conversation_scope='ada')

    public_hits = await source.search(
        'visible_otter_marker', conversation_id=None, run_id=None, limit=5, context_lines=0
    )
    assert [m.conversation_id for m in public_hits] == ['redacted']
    secret_hits = await source.search(
        'classified_unicorn_secret', conversation_id=None, run_id=None, limit=5, context_lines=0
    )
    assert secret_hits == []


async def test_reindex_backfill_pagination_partial_coverage_and_racing_delete(
    indexed_store_fixture: _IndexedStoreFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = indexed_store_fixture.store
    unindexed = indexed_store_fixture.unindexed_store

    # Write >200 entries with search_index=False (including a >64 KiB text part to exercise MediaStore restore)
    # to test both pagination and partial-index fallback.
    big_legacy = 'legacy_mammoth ' + ('m' * 70_000)
    await _save_entries(unindexed, 'legacy-big', _search_turn(big_legacy, 'ok', run_id='r-legacy'), scope='ada')
    for i in range(105):
        await _save_entries(
            unindexed, f'legacy-{i}', _search_turn(f'legacy item {i}', 'ok', run_id='r-legacy'), scope='ada'
        )

    await _save_entries(store, 'fresh', _search_turn('fresh_lynx', 'ok', run_id='r-fresh'), scope='ada')
    source = ConversationStoreHistorySource(store, conversation_scope='ada')

    with pytest.warns(UserWarning, match=r'reindex_search\(\)'):
        partial = await source.search('legacy_mammoth', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert [m.conversation_id for m in partial] == ['legacy-big']
    assert partial.searched_messages == partial.total_messages == 214

    with pytest.warns(UserWarning, match=r'reindex_search\(\)'):
        partial_run = await source.search(
            'fresh_lynx', conversation_id=None, run_id='r-fresh', limit=5, context_lines=0
        )
    assert [m.conversation_id for m in partial_run] == ['fresh']
    assert partial_run.searched_messages == 2

    # Backfill everything via reindex_search(); verify pagination (>200 rows) and idempotency.
    assert await store.reindex_search() == 212
    assert await store.reindex_search() == 0

    full = await source.search('legacy_mammoth', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert [m.conversation_id for m in full] == ['legacy-big']
    assert full.searched_messages == full.total_messages == 214

    # Stale index version rows are refreshed by reindex_search() (including any StatePart rows).
    await _save_entries(
        unindexed,
        'legacy-state',
        [
            ModelRequest(
                parts=[StatePart(key='k', content='backfilled_state_term', source=UserSource(), on_change='rewrite')]
            ),
            ModelResponse(parts=[TextPart('ok')]),
        ],
        scope='ada',
    )
    assert await store.reindex_search() == 2
    assert [
        m.conversation_id
        for m in await source.search(
            'backfilled_state_term', conversation_id=None, run_id=None, limit=5, context_lines=0
        )
    ] == ['legacy-state']

    await indexed_store_fixture.mark_version_stale()
    assert await store.reindex_search() == 216

    # Unreadable entry (corrupt stored JSON) is logged and indexed as an empty current-version tombstone so backfill
    # finishes cleanly and does not permanently force every search back to the scan path.
    [bad_entry] = await _save_entries(
        unindexed, 'bad-chat', [ModelRequest(parts=[UserPromptPart('corrupt_me')])], scope='ada'
    )
    await _save_entries(unindexed, 'good-chat', [ModelRequest(parts=[UserPromptPart('still_valid_ibis')])], scope='ada')
    await indexed_store_fixture.corrupt_entry_message(bad_entry.id)
    assert await store.reindex_search() == 2
    assert await store.reindex_search() == 0
    good_hits = await source.search('still_valid_ibis', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert [m.conversation_id for m in good_hits] == ['good-chat']
    assert await source.search('corrupt_me', conversation_id=None, run_id=None, limit=5, context_lines=0) == []

    # Racing delete during reindex_search(): deleting an externalized entry while MediaStore restores it must not resurrect it or fail.
    [e1, _] = await _save_entries(
        unindexed, 'race-chat', _search_turn('racing_otter ' + ('r' * 70_000), 'ok'), scope='ada'
    )
    before_count = await indexed_store_fixture.count_search_rows()
    orig_get = indexed_store_fixture.media_store.get

    async def delete_mid_media_load(uri: str, *, context: MediaContext = MediaContext()) -> bytes:
        await indexed_store_fixture.delete_entry_raw(e1.id)
        return await orig_get(uri, context=context)

    monkeypatch.setattr(indexed_store_fixture.media_store, 'get', delete_mid_media_load)
    written = await store.reindex_search()
    assert written == 1
    assert await indexed_store_fixture.count_search_rows() == before_count + 1
    monkeypatch.setattr(indexed_store_fixture.media_store, 'get', orig_get)


async def test_reindex_only_unreadable_gap_keeps_index_active(indexed_store_fixture: _IndexedStoreFixture) -> None:
    """A store whose only unindexed entry is corrupt stays on the indexed path after `reindex_search()`."""
    store = indexed_store_fixture.store
    unindexed = indexed_store_fixture.unindexed_store
    await _save_entries(store, 'healthy', _search_turn('healthy_puffin_marker', 'ok'), scope='ada')
    [bad_entry] = await _save_entries(
        unindexed, 'corrupt', [ModelRequest(parts=[UserPromptPart('broken')])], scope='ada'
    )
    await indexed_store_fixture.corrupt_entry_message(bad_entry.id)

    assert await store.reindex_search() == 1
    assert await store.reindex_search() == 0

    # `filterwarnings = ["error"]` guarantees no fallback UserWarning is emitted.
    source = ConversationStoreHistorySource(store, conversation_scope='ada')
    hits = await source.search('healthy_puffin_marker', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert [m.conversation_id for m in hits] == ['healthy']


async def test_unindexed_writer_delete_cleans_up_search_index(tmp_path: Path) -> None:
    msg_with_state: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart('temporary_fox'),
                StatePart(key='k', content='temporary_state_fox', source=UserSource(), on_change='rewrite'),
            ]
        ),
        ModelResponse(parts=[TextPart('bye')]),
    ]

    # SQLite: AFTER DELETE trigger cleans up both base and state search tables even when an unindexed store deletes.
    db_path = tmp_path / 'cleanup.db'
    indexed_sqlite = SqliteConversationStore(database=db_path, search_index=True)
    plain_sqlite = SqliteConversationStore(database=db_path, search_index=False)
    await _save_entries(indexed_sqlite, 'gone', msg_with_state, scope='ada')
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute('SELECT count(*) FROM conversation_entry_search').fetchone() == (2,)
        assert conn.execute('SELECT count(*) FROM conversation_entry_search_state').fetchone() == (1,)
    await plain_sqlite.delete('gone', scope='ada')
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute('SELECT count(*) FROM conversation_entry_search').fetchone() == (0,)
        assert conn.execute('SELECT count(*) FROM conversation_entry_search_state').fetchone() == (0,)
    source = ConversationStoreHistorySource(indexed_sqlite, conversation_scope='ada')
    assert await source.search('temporary_fox', conversation_id=None, run_id=None, limit=5, context_lines=0) == []
    assert await source.search('temporary_state_fox', conversation_id=None, run_id=None, limit=5, context_lines=0) == []

    # Postgres (SqlitePool with FK enforcement): ON DELETE CASCADE cleans up both search tables on unindexed delete.
    pool = SqlitePool()
    pool.db.execute('PRAGMA foreign_keys = ON')
    indexed_pg = PostgresConversationStore(pool, table='clean', search_index=True)
    plain_pg = PostgresConversationStore(pool, table='clean', search_index=False)
    await _save_entries(indexed_pg, 'gone', msg_with_state[:1], scope='ada')
    assert await pool.count_rows('clean_conv_entry_search') == 1
    assert await pool.count_rows('clean_conv_entry_state') == 1
    await plain_pg.delete('gone', scope='ada')
    assert await pool.count_rows('clean_conv_entry_search') == 0
    assert await pool.count_rows('clean_conv_entry_state') == 0
    pg_source = ConversationStoreHistorySource(indexed_pg, conversation_scope='ada')
    assert (
        await pg_source.search('temporary_state_fox', conversation_id=None, run_id=None, limit=5, context_lines=0) == []
    )
    pool.close()


async def test_sqlite_conversation_search_index_coexists_with_step_store_fts(tmp_path: Path) -> None:
    """`SqliteConversationStore(search_index=True)` and `SqliteIndexedHistorySource` share one DB without table collisions."""
    db_path = tmp_path / 'shared.db'
    conv_store = SqliteConversationStore(database=db_path, search_index=True)
    step_store = SqliteStepStore(database=db_path)
    step_source = SqliteIndexedHistorySource(step_store)

    await _save_entries(conv_store, 'c1', _search_turn('coexist_badger', 'ok'), scope='ada')
    conv_source = ConversationStoreHistorySource(conv_store, conversation_scope='ada')
    assert [
        m.conversation_id
        for m in await conv_source.search('coexist_badger', conversation_id=None, run_id=None, limit=5, context_lines=0)
    ] == ['c1']
    assert await step_source.search('coexist_badger', conversation_id=None, run_id=None, limit=5, context_lines=0) == []


async def test_postgres_caller_connection_search_index(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = SqlitePool()
    async with pool.acquire() as connection:
        store = PostgresConversationStore(connection=connection, table='caller', search_index=True)
        await _save_entries(store, 'c1', _search_turn('caller_conn_ferret', 'ok'), scope='ada')
        await _save_entries(
            store,
            'c2',
            [ModelRequest(parts=[StatePart(key='k', content='caller_state_stoat', source=UserSource())])],
            scope='ada',
        )
        source = ConversationStoreHistorySource(store, conversation_scope='ada')
        hits = await source.search('caller_conn_ferret', conversation_id=None, run_id=None, limit=5, context_lines=0)
        assert [m.conversation_id for m in hits] == ['c1']

        # Simulate a concurrent delete committing under READ COMMITTED between the matching-state query and the
        # upward owner walk on a caller-owned connection: the vanished entry must be skipped instead of raising KeyError.
        orig_fetch = connection.fetch

        async def drop_chain_owners(query: str, *args: object) -> Sequence[Sequence[object]]:
            if '/* pai:state_owners */' in query:
                return []
            return await orig_fetch(query, *args)

        monkeypatch.setattr(connection, 'fetch', drop_chain_owners)
        assert (
            await source.search('caller_state_stoat', conversation_id=None, run_id=None, limit=5, context_lines=0) == []
        )

        # Simulate an entry vanishing between Stage 1 and Stage 2's owning_conversations lookup.
        async def drop_down_owners(query: str, *args: object) -> Sequence[Sequence[object]]:
            if 'WITH RECURSIVE down' in query:
                return []
            return await orig_fetch(query, *args)

        monkeypatch.setattr(connection, 'fetch', drop_down_owners)
        assert (
            await source.search('caller_conn_ferret', conversation_id=None, run_id=None, limit=5, context_lines=0) == []
        )
    pool.close()


async def test_indexed_store_copy_uses_index_and_unindexed_scans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shallow copies of indexed stores keep the indexed path, while `search_index=False` and in-memory stores scan."""
    pool = SqlitePool()
    try:
        indexed_stores: list[ConversationStore] = [
            SqliteConversationStore(database=tmp_path / 'copy_on.db', search_index=True),
            PostgresConversationStore(pool, table='copy_on', search_index=True),
        ]
        for store in indexed_stores:
            await store.save(
                Conversation(
                    conversation_id='conv-decoy',
                    messages=[ModelRequest.user_text_prompt('unrelated decoy prompt')],
                )
            )
            await store.save(
                Conversation(
                    conversation_id='conv-hit',
                    messages=[ModelRequest.user_text_prompt('shallow copy alpaca')],
                )
            )

            copied = copy.copy(store)
            loaded: list[str] = []
            real_load = copied.load_entries

            async def _spy_load(
                conversation_id: str,
                *,
                limit: int | None = None,
                scope: str | None = None,
                _real: Callable[..., Awaitable[list[ConversationEntry] | None]] = real_load,
                _loaded: list[str] = loaded,
            ) -> list[ConversationEntry] | None:
                _loaded.append(conversation_id)
                return await _real(conversation_id, limit=limit, scope=scope)

            monkeypatch.setattr(copied, 'load_entries', _spy_load)
            hits = await ConversationStoreHistorySource(copied, conversation_scope=None).search(
                'alpaca', conversation_id=None, run_id=None, limit=5, context_lines=0
            )
            assert [hit.conversation_id for hit in hits] == ['conv-hit']
            assert loaded == ['conv-hit']

        unindexed_stores: list[ConversationStore] = [
            SqliteConversationStore(database=tmp_path / 'copy_off.db'),
            PostgresConversationStore(pool, table='copy_off'),
            InMemoryConversationStore(),
        ]
        for store in unindexed_stores:
            await store.save(
                Conversation(
                    conversation_id='conv-decoy',
                    messages=[ModelRequest.user_text_prompt('unrelated decoy prompt')],
                )
            )
            await store.save(
                Conversation(
                    conversation_id='conv-hit',
                    messages=[ModelRequest.user_text_prompt('fallback scan alpaca')],
                )
            )

            loaded_unindexed: list[str] = []
            real_load_unindexed = store.load_entries

            async def _spy_scan(
                conversation_id: str,
                *,
                limit: int | None = None,
                scope: str | None = None,
                _real: Callable[..., Awaitable[list[ConversationEntry] | None]] = real_load_unindexed,
                _loaded: list[str] = loaded_unindexed,
            ) -> list[ConversationEntry] | None:
                _loaded.append(conversation_id)
                return await _real(conversation_id, limit=limit, scope=scope)

            monkeypatch.setattr(store, 'load_entries', _spy_scan)
            hits = await ConversationStoreHistorySource(store, conversation_scope=None).search(
                'alpaca', conversation_id=None, run_id=None, limit=5, context_lines=0
            )
            assert [hit.conversation_id for hit in hits] == ['conv-hit']
            assert set(loaded_unindexed) == {'conv-decoy', 'conv-hit'}
    finally:
        pool.close()


async def test_indexed_stores_are_garbage_collected(tmp_path: Path) -> None:
    """Running indexed searches must not retain a strong reference to the store."""
    sqlite_store = SqliteConversationStore(database=tmp_path / 'gc.db', search_index=True)
    sqlite_source = ConversationStoreHistorySource(sqlite_store, conversation_scope=None)
    assert await sqlite_source.search('gc_term', conversation_id=None, run_id=None, limit=5, context_lines=0) == []
    sqlite_ref = weakref.ref(sqlite_store)
    del sqlite_source, sqlite_store

    pool = SqlitePool()
    try:
        pg_store = PostgresConversationStore(pool, table='gc', search_index=True)
        pg_source = ConversationStoreHistorySource(pg_store, conversation_scope=None)
        assert await pg_source.search('gc_term', conversation_id=None, run_id=None, limit=5, context_lines=0) == []
        pg_ref = weakref.ref(pg_store)
        del pg_source, pg_store

        # `anyio.WorkerThread.run` deletes its `func`/`args` locals right after waking the event loop,
        # so wait briefly if the worker thread has not yet finished that cleanup on a busy runner.
        gc.collect()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while sqlite_ref() is not None or pg_ref() is not None:
                await anyio.sleep(0.005)
                gc.collect()
        assert sqlite_ref() is None
        assert pg_ref() is None
    finally:
        pool.close()
