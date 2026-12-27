"""Tests for `SqliteConversationStore` and `PostgresConversationStore`.

Both run the shared `ConversationStoreContract`. `PostgresConversationStore` runs against
`SqlitePool`, the in-memory SQLite stand-in for a pool, and against one of its connections as a
caller-owned one; what only a real server shows is covered by
`pydantic_ai_harness/integration_tests/postgres`.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import AbstractAsyncContextManager, closing
from pathlib import Path

import anyio
import pytest

from pydantic_ai import BinaryImage, Conversation, ModelMessage, ModelRequest, UserPromptPart
from pydantic_ai.conversation_store import ConversationConflict, ConversationEntry, ConversationRecord
from pydantic_ai_harness.conversation_search import ConversationStoreHistorySource
from pydantic_ai_harness.conversation_store import PostgresConversationStore, SqliteConversationStore
from pydantic_ai_harness.media import MediaContext, PostgresConnection, SqliteMediaStore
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

    async def edit_messages(old: str, new: str) -> None:
        query('UPDATE conversation_messages SET message = replace(message, ?, ?)', old, new)

    async def stored_message_bytes() -> int:
        return query('SELECT sum(length(message)) FROM conversation_messages')

    return Backend(
        store, count_entries, count_messages, delete_entry, delete_messages, edit_messages, stored_message_bytes
    )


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

    async def edit_messages(old: str, new: str) -> None:
        async with pool.acquire() as connection:
            await connection.execute('UPDATE app_conv_messages SET message = replace(message, $1, $2)', old, new)

    async def stored_message_bytes() -> int:
        return await count('SELECT sum(length(message)) FROM app_conv_messages')

    return Backend(
        store, count_entries, count_messages, delete_entry, delete_messages, edit_messages, stored_message_bytes
    )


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


class _CallingMediaStore(SqliteMediaStore):
    """A media store that runs `on_put` or `on_get` once, as user code a save reaches."""

    on_put: Callable[[], Awaitable[None]] | None = None
    on_get: Callable[[], Awaitable[None]] | None = None

    async def put(self, data: bytes, *, context: MediaContext = MediaContext()) -> str:
        call, self.on_put = self.on_put, None
        if call is not None:
            await call()
        return await super().put(data, context=context)

    async def get(self, uri: str, *, context: MediaContext = MediaContext()) -> bytes:
        call, self.on_get = self.on_get, None
        if call is not None:
            await call()
        return await super().get(uri, context=context)


def _large(text: str) -> ModelRequest:
    """A request big enough to be externalized."""
    return ModelRequest(parts=[UserPromptPart(text * 70_000)])


async def _store_with_an_edited_row(database: Path) -> tuple[SqliteConversationStore, _CallingMediaStore]:
    media = _CallingMediaStore(database=database)
    store = SqliteConversationStore(database=database, media_store=media)
    await store.save(Conversation(messages=[ModelRequest(parts=[UserPromptPart('keep')])], conversation_id='edited'))
    with closing(sqlite3.connect(database, isolation_level=None)) as connection:
        connection.execute("UPDATE conversation_messages SET message = replace(message, 'keep', 'drop')")
    return store, media


async def test_a_load_from_media_put_during_a_save_is_checked(tmp_path: Path) -> None:
    store, media = await _store_with_an_edited_row(tmp_path / 'conversations.db')
    started = anyio.Event()
    outcomes: list[str] = []

    async def load() -> None:
        with pytest.raises(ValueError, match='stored message digest mismatch'):
            await store.load('edited')
        outcomes.append('checked')

    async def copy() -> None:
        await store.fork('edited', new_conversation_id='copy')

    async with anyio.create_task_group() as tasks:

        async def on_put() -> None:
            await load()

            async def later() -> None:
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await started.wait()
                await load()

            tasks.start_soon(later)
            await copy()

        media.on_put = on_put
        with pytest.raises(ValueError, match='stored message digest mismatch'):
            await store.save(Conversation(messages=[_large('a')], conversation_id='new'))
        media.on_put = load
        await store.save(Conversation(messages=[_large('b')], conversation_id='new'))
        started.set()

    assert outcomes == ['checked'] * 3
    assert await store.read_record('copy') is None


async def test_a_load_from_media_get_during_a_comparison_is_checked(tmp_path: Path) -> None:
    store, media = await _store_with_an_edited_row(tmp_path / 'conversations.db')
    stored = Conversation(messages=[_large('a')], conversation_id='big')
    await store.save(stored)
    checked: list[bool] = []

    async def on_get() -> None:
        with pytest.raises(ValueError, match='stored message digest mismatch'):
            await store.load('edited')
        checked.append(True)

    media.on_get = on_get
    # A conversation with no stored boundary, so the save reads the stored message, and its media, to compare.
    await store.save(Conversation(messages=stored.messages, conversation_id='big', revision=stored.revision))

    assert checked == [True]
    # The hook runs once, so the media is read normally afterwards.
    assert await store.load('big') is not None


async def test_a_reread_in_write_record_during_a_save_is_checked(tmp_path: Path) -> None:
    class Rereading(SqliteConversationStore):
        async def write_record(
            self,
            record: ConversationRecord,
            *,
            new_entries: Sequence[ConversationEntry] = (),
            expected_revision: str | None,
        ) -> None:
            await super().write_record(record, new_entries=new_entries, expected_revision=expected_revision)
            await self.read_history(record.head_id)

    database = tmp_path / 'conversations.db'
    store = Rereading(database=database)
    stored = Conversation(messages=[ModelRequest(parts=[UserPromptPart('keep')])])
    await store.save(stored)
    with closing(sqlite3.connect(database, isolation_level=None)) as connection:
        connection.execute("UPDATE conversation_messages SET message = replace(message, 'keep', 'drop')")

    with pytest.raises(ValueError, match='stored message digest mismatch'):
        await store.save(
            Conversation(messages=stored.messages, conversation_id=stored.conversation_id, revision=stored.revision)
        )


async def test_a_message_row_written_as_a_blob_is_checked_by_its_bytes(tmp_path: Path) -> None:
    database = tmp_path / 'conversations.db'
    store = SqliteConversationStore(database=database)
    for conversation_id, text in (('blob', 'alpha needle'), ('healthy', 'beta needle')):
        messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(text)])]
        await store.save(Conversation(messages=messages, conversation_id=conversation_id))
    source = ConversationStoreHistorySource(store, conversation_scope=None)

    async def search() -> list[str | None]:
        matches = await source.search('needle', conversation_id=None, run_id=None, limit=5, context_lines=0)
        return [match.conversation_id for match in matches]

    def rewrite(statement: str) -> None:
        with closing(sqlite3.connect(database, isolation_level=None)) as connection:
            connection.execute(statement)

    stored_as_text = await search()
    rewrite("UPDATE conversation_messages SET message = CAST(message AS BLOB) WHERE instr(message, 'alpha')")

    assert await search() == stored_as_text == ['blob', 'healthy']
    loaded = await store.load('blob')
    assert loaded is not None
    assert [part.content for part in loaded.messages[0].parts if isinstance(part, UserPromptPart)] == ['alpha needle']

    rewrite(
        "UPDATE conversation_messages SET message = CAST(replace(message, 'alpha', 'gamma') AS BLOB) "
        "WHERE typeof(message) = 'blob'"
    )

    with pytest.raises(ValueError, match='stored message digest mismatch'):
        await store.load('blob')
    assert await search() == ['healthy']
