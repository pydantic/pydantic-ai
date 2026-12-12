"""Live PostgreSQL tests for the harness `Postgres*Store` classes.

The stores take a caller-owned asyncpg-compatible pool and speak SQL to it, and
there is no in-process Postgres to run them against. The unit suites under
`tests/harness` run the stores against an in-memory SQLite stand-in for the pool,
which rewrites the few Postgres-only spellings. This file runs every read, write,
ordering, idempotency and retention rule against a real server instead, along
with the edges only a real server shows:

- parameter binding: a `run_id` and metadata holding a quote, a backslash and the
  text `$1` are stored and returned unchanged;
- a NUL byte in a `TEXT` value is refused by the server rather than truncated;
- `CREATE TABLE IF NOT EXISTS` racing from two store instances on one pool;
- ordering by an identity `seq`, not by `step_index` or arrival in a heap scan.

Run against a local server with `make integration-postgres` after starting one,
e.g. `docker run -d -p 5432:5432 -e POSTGRES_PASSWORD=postgres postgres:17`, or
point `POSTGRES_TEST_URL` at an existing database. How the tests connect, skip
without a server (unless `POSTGRES_REQUIRE_LIVE` is set, as CI does, where an
unreachable server fails instead) and clean up their tables is in
`tests/harness/_postgres_live.py`.

External assumptions:

- PostgreSQL text types cannot store the NUL character; the server rejects it
  with SQLSTATE 22021 (`character_not_in_repertoire`), which asyncpg raises as
  `CharacterNotInRepertoireError`. Source:
  <https://www.postgresql.org/docs/current/datatype-character.html>.
- Identifiers longer than 63 bytes are truncated, which is why table names are
  length-checked at construction. Source:
  <https://www.postgresql.org/docs/current/sql-syntax-lexical.html#SQL-SYNTAX-IDENTIFIERS>.
- `CREATE TABLE IF NOT EXISTS` is not safe against a concurrent creator of the
  same table: the loser can fail on a system catalog unique index instead of
  seeing the table. The stores serialize schema creation for that reason.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncGenerator, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from functools import partial
from typing import Protocol
from uuid import uuid4

import anyio
import asyncpg
import pytest

from pydantic_ai import Agent, BinaryImage, Conversation
from pydantic_ai.conversation_store import ConversationConflict, ConversationRecord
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
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.conversation_search import SnapshotHistorySource
from pydantic_ai_harness.conversation_store import PostgresConversationStore
from pydantic_ai_harness.media import (
    MediaContext,
    MediaStore,
    PostgresConnection,
    PostgresMediaStore,
    PostgresPool,
    make_static_public_url,
    media_uri_for,
    parse_media_uri,
)
from pydantic_ai_harness.memory import Memory, MemoryConflictError, MemoryOperation, PostgresMemoryStore
from pydantic_ai_harness.planning import PlanItem, PostgresPlanStore
from pydantic_ai_harness.spend_limits import PostgresSpendStore, SpendEntry, Spent
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    PostgresStepStore,
    RunRecord,
    StepEvent,
    StepPersistence,
    StepStore,
    ToolEffectRecord,
    ToolEffectStatus,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness import _postgres_live
from tests.harness._postgres_live import (
    UNREACHABLE_URL,
    as_store_pool,
    connect,
    count_rows,
    derived_tables,
    live_tables,
    postgres_url,
    table_exists,
)

_MISSING_URI = 'media+sha256://' + ('0' * 64)

# Far past anything the driver would send inline as one small message, and past
# the 2 kB point where Postgres moves a value out of line (TOAST).
_LARGE_BLOB_BYTES = 4 * 1024 * 1024

# Keys and values that are only safe because they travel as bound parameters and
# as JSON: a dotted key, a `$`-prefixed key, quotes, a backslash, and non-ASCII.
_AWKWARD_METADATA = {
    'plain': 'value',
    'dotted.key': 'a.b.c',
    '$dollar': 'not a parameter',
    'it\'s "quoted"': 'back\\slash',
    'ünïcø∂é': 'naïve café \U0001f389',
}

# A quote, a backslash and a parameter placeholder: each would change the meaning
# of a statement that was assembled by string formatting.
_HOSTILE_TEXT = 'it\'s a "run" \\ $1; DROP TABLE runs; --'


@asynccontextmanager
async def _writer_pool(
    pool: PostgresPool, prefix: str, *tables: str, sequence: str | None = None
) -> AsyncGenerator[PostgresPool, None]:
    """Yield a pool for a role with no `CREATE` on the schema, granted only reads and writes on `tables`."""
    role, password = f'{prefix}_writer', uuid4().hex
    async with pool.acquire() as connection:
        await connection.execute(f"CREATE ROLE {role} LOGIN PASSWORD '{password}'")
        await connection.execute(f'GRANT USAGE ON SCHEMA public TO {role}')
        await connection.execute(f'REVOKE CREATE ON SCHEMA public FROM {role}')
        await connection.execute(f'GRANT SELECT, INSERT, UPDATE, DELETE ON {", ".join(tables)} TO {role}')
        if sequence is not None:
            await connection.execute(f'GRANT USAGE ON SEQUENCE {sequence} TO {role}')
    try:
        writer_pool = await asyncpg.create_pool(  # pyright: ignore[reportUnknownMemberType]
            postgres_url(), user=role, password=password, min_size=1, max_size=1
        )
        try:
            yield as_store_pool(writer_pool)
        finally:
            await writer_pool.close()
    finally:
        async with pool.acquire() as connection:
            await connection.execute(f'DROP OWNED BY {role}')
            await connection.execute(f'DROP ROLE {role}')


def _user_messages(text: str = 'a') -> list[ModelMessage]:
    return [ModelRequest(parts=[UserPromptPart(content=text)])]


# ---------------------------------------------------------------------------
# The suite's own availability handling
# ---------------------------------------------------------------------------


async def test_live_tests_skip_locally_without_a_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer without a running Postgres gets a skip, not a failure."""
    monkeypatch.delenv('POSTGRES_REQUIRE_LIVE', raising=False)
    monkeypatch.setenv('POSTGRES_TEST_URL', UNREACHABLE_URL)
    monkeypatch.setattr(_postgres_live, 'unreachable', {})

    with pytest.raises(pytest.skip.Exception) as skipped:
        await connect()

    assert UNREACHABLE_URL not in str(skipped.value)


async def test_live_tests_fail_in_ci_without_a_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """CI sets POSTGRES_REQUIRE_LIVE so a service container that never came up goes red."""
    monkeypatch.setenv('POSTGRES_REQUIRE_LIVE', '1')
    monkeypatch.setenv('POSTGRES_TEST_URL', UNREACHABLE_URL)
    monkeypatch.setattr(_postgres_live, 'unreachable', {})

    with pytest.raises(pytest.fail.Exception) as failed:
        await connect(retry_seconds=0.0)

    assert UNREACHABLE_URL not in str(failed.value)


def test_live_tests_run_on_asyncio_backend(anyio_backend: str) -> None:
    """Live server tests should not duplicate slow round trips under trio."""
    assert anyio_backend == 'asyncio'


# ---------------------------------------------------------------------------
# PostgresMediaStore
# ---------------------------------------------------------------------------


async def test_media_put_get_round_trip() -> None:
    """Bytes that are not valid UTF-8 come back identical from a `BYTEA` column."""
    async with live_tables() as (pool, prefix):
        store = PostgresMediaStore(pool, table=f'{prefix}_media')
        data = b'hello postgres bytes \x00\xff'

        uri = await store.put(data, context=MediaContext(media_type='application/octet-stream'))

        assert uri == media_uri_for(data)
        assert await store.get(uri) == data


async def test_media_second_put_is_a_no_op() -> None:
    """The digest is the primary key, so a repeat `put` neither fails nor overwrites."""
    async with live_tables() as (pool, prefix):
        table = f'{prefix}_media'
        store = PostgresMediaStore(pool, table=table)
        data = b'duplicate me'

        first = await store.put(data, context=MediaContext(media_type='text/plain', metadata={'writer': 'first'}))
        second = await store.put(data, context=MediaContext(media_type='image/png', metadata={'writer': 'second'}))

        assert first == second
        assert await count_rows(pool, table) == 1
        assert await store.get_metadata(first) == {'writer': 'first'}
        assert await store.get(first) == data


async def test_media_empty_blob_round_trips() -> None:
    """Zero bytes are a stored row of size 0, not a missing one."""
    async with live_tables() as (pool, prefix):
        table = f'{prefix}_media'
        store = PostgresMediaStore(pool, table=table)

        uri = await store.put(b'')

        assert await store.get(uri) == b''
        assert await store.exists(uri) is True
        async with pool.acquire() as connection:
            size = await connection.fetchval(f'SELECT size_bytes FROM {table} WHERE sha256 = $1', parse_media_uri(uri))
        assert size == 0


async def test_media_multi_megabyte_blob_round_trips() -> None:
    """A blob far past the out-of-line storage threshold reads back whole."""
    data = os.urandom(_LARGE_BLOB_BYTES)
    async with live_tables() as (pool, prefix):
        table = f'{prefix}_media'
        store = PostgresMediaStore(pool, table=table)

        uri = await store.put(data)

        async with pool.acquire() as connection:
            row = await connection.fetchrow(
                f'SELECT size_bytes, octet_length(bytes) FROM {table} WHERE sha256 = $1', parse_media_uri(uri)
            )
        assert row is not None
        assert list(row) == [_LARGE_BLOB_BYTES, _LARGE_BLOB_BYTES]
        assert await store.get(uri) == data


async def test_media_exists() -> None:
    """`exists` tells a stored digest from an absent one."""
    async with live_tables() as (pool, prefix):
        store = PostgresMediaStore(pool, table=f'{prefix}_media')

        uri = await store.put(b'present')

        assert await store.exists(uri) is True
        assert await store.exists(_MISSING_URI) is False


async def test_media_missing_get_and_get_metadata_raise() -> None:
    """An absent digest raises `FileNotFoundError` from both readers."""
    async with live_tables() as (pool, prefix):
        store = PostgresMediaStore(pool, table=f'{prefix}_media')

        with pytest.raises(FileNotFoundError):
            await store.get(_MISSING_URI)
        with pytest.raises(FileNotFoundError):
            await store.get_metadata(_MISSING_URI)


async def test_media_metadata_round_trips() -> None:
    """Metadata is returned as written, and is empty when none was supplied."""
    async with live_tables() as (pool, prefix):
        store = PostgresMediaStore(pool, table=f'{prefix}_media')

        tagged = await store.put(b'tagged', context=MediaContext(media_type='image/png', metadata=_AWKWARD_METADATA))
        untagged = await store.put(b'no tags')

        assert await store.get_metadata(tagged) == _AWKWARD_METADATA
        assert await store.get_metadata(untagged) == {}


async def test_media_custom_table_name() -> None:
    """`table=` is the whole table name, so the bare prefix is a valid one."""
    async with live_tables() as (pool, prefix):
        store = PostgresMediaStore(pool, table=prefix)

        uri = await store.put(b'in a custom table')

        assert await count_rows(pool, prefix) == 1
        assert await table_exists(pool, f'{prefix}_media') is False
        assert await store.get(uri) == b'in a custom table'


async def test_media_public_url_resolvers() -> None:
    """`public_url` is `None` without a resolver and awaits an async one."""

    async def signed(uri: str, context: MediaContext) -> str | None:
        return f'https://signed.example.com/{parse_media_uri(uri)}'

    async with live_tables() as (pool, prefix):
        table = f'{prefix}_media'
        uri = await PostgresMediaStore(pool, table=table).put(b'p')
        digest = parse_media_uri(uri)

        assert await PostgresMediaStore(pool, table=table).public_url(uri) is None
        static = PostgresMediaStore(pool, table=table, public_url=make_static_public_url('https://cdn.example.com'))
        assert await static.public_url(uri) == f'https://cdn.example.com/{digest}.bin'
        assert (
            await PostgresMediaStore(pool, table=table, public_url=signed).public_url(uri)
            == f'https://signed.example.com/{digest}'
        )


async def test_media_concurrent_schema_initialization() -> None:
    """Two instances creating the same table at once both succeed."""
    async with live_tables() as (pool, prefix):
        table = f'{prefix}_media'
        first = PostgresMediaStore(pool, table=table)
        second = PostgresMediaStore(pool, table=table)

        async with anyio.create_task_group() as tg:
            tg.start_soon(first.put, b'from the first store')
            tg.start_soon(second.put, b'from the second store')

        assert await count_rows(pool, table) == 2
        assert await second.get(media_uri_for(b'from the first store')) == b'from the first store'
        assert await first.get(media_uri_for(b'from the second store')) == b'from the second store'


async def test_media_hostile_metadata_is_bound_not_interpolated() -> None:
    """A quote, a backslash and `$1` are stored verbatim."""
    async with live_tables() as (pool, prefix):
        table = f'{prefix}_media'
        store = PostgresMediaStore(pool, table=table)

        uri = await store.put(
            b'x', context=MediaContext(media_type=_HOSTILE_TEXT, metadata={_HOSTILE_TEXT: _HOSTILE_TEXT})
        )

        assert await store.get_metadata(uri) == {_HOSTILE_TEXT: _HOSTILE_TEXT}
        async with pool.acquire() as connection:
            media_type = await connection.fetchval(
                f'SELECT media_type FROM {table} WHERE sha256 = $1', parse_media_uri(uri)
            )
        assert media_type == _HOSTILE_TEXT


async def test_media_null_byte_in_text_is_rejected_by_the_server() -> None:
    """A NUL byte in a `TEXT` column fails loudly."""
    async with live_tables() as (pool, prefix):
        store = PostgresMediaStore(pool, table=f'{prefix}_media')
        data = b'never stored'

        with pytest.raises(asyncpg.CharacterNotInRepertoireError):
            await store.put(data, context=MediaContext(media_type='image/\x00png'))

        # The failed statement rolled back and the connection went back to the pool usable.
        assert await store.exists(media_uri_for(data)) is False


# ---------------------------------------------------------------------------
# PostgresMemoryStore: write metadata
# ---------------------------------------------------------------------------


async def _memory_metadata(store: PostgresMemoryStore, path: str) -> object:
    file = await store.read(path, max_chars=1_000)
    assert file is not None
    return file.metadata


async def test_memory_metadata_is_written_replaced_replayed_and_deleted_with_the_content() -> None:
    """Metadata rides in the content's statement, so each write, replay, conflict and delete keeps them together."""
    async with live_tables() as (pool, prefix):
        store = PostgresMemoryStore(pool, table=prefix)
        path = 'alice/main/MEMORY.md'

        created = await store.write_with_metadata(path, '- typed', expected_version=None, metadata=_AWKWARD_METADATA)
        assert await _memory_metadata(store, path) == _AWKWARD_METADATA

        operation = MemoryOperation(id='run-1:call-1', fingerprint='write')
        written = await store.write_with_metadata(
            path, '- inferred', expected_version=created.version, operation=operation, metadata={'updated_by': 'agent'}
        )
        replay = await store.write_with_metadata(
            path, '- inferred', expected_version=created.version, operation=operation, metadata={'updated_by': 'ui'}
        )
        assert (replay.replayed, replay.version) == (True, written.version)
        with pytest.raises(MemoryConflictError):
            await store.write_with_metadata(
                path, '- stale', expected_version=created.version, metadata={'updated_by': 'ui'}
            )
        assert await _memory_metadata(store, path) == {'updated_by': 'agent'}

        plain = await store.write(path, '- unattributed', expected_version=written.version)
        assert await _memory_metadata(store, path) is None

        # The column is JSONB, so an application can query it.
        await store.write_with_metadata(
            path, '- again', expected_version=plain.version, metadata={'updated_by': 'agent'}
        )
        await store.write_with_metadata(
            'bob/main/MEMORY.md', '- bob', expected_version=None, metadata={'updated_by': 'ui'}
        )
        async with pool.acquire() as connection:
            rows = await connection.fetch(
                f"SELECT path FROM {prefix} WHERE write_metadata->>'updated_by' = $1", 'agent'
            )
        assert [row[0] for row in rows] == [path]

        current = await store.read(path, max_chars=1_000)
        assert current is not None
        await store.delete(path, expected_version=current.version)
        await store.write(path, '- recreated', expected_version=None)
        assert await _memory_metadata(store, path) is None


async def test_memory_metadata_rolls_back_with_the_content() -> None:
    """A write that fails after its row changed leaves the previous content and metadata."""
    async with live_tables() as (pool, prefix):
        store = PostgresMemoryStore(pool, table=prefix)
        created = await store.write_with_metadata(
            'main.md', 'typed', expected_version=None, metadata={'updated_by': 'ui'}
        )
        async with pool.acquire() as connection:
            await connection.execute(
                f'CREATE FUNCTION {prefix}_fail() RETURNS trigger LANGUAGE plpgsql '
                "AS $$ BEGIN RAISE EXCEPTION 'receipt refused'; END $$"
            )
            # Completing the receipt is the write's last statement, after the content and metadata changed.
            await connection.execute(
                f'CREATE TRIGGER {prefix}_fail BEFORE UPDATE ON {prefix}_operations '
                f'FOR EACH ROW EXECUTE FUNCTION {prefix}_fail()'
            )

        with pytest.raises(asyncpg.RaiseError, match='receipt refused'):
            await store.write_with_metadata(
                'main.md',
                'inferred',
                expected_version=created.version,
                operation=MemoryOperation(id='op', fingerprint='write'),
                metadata={'updated_by': 'agent'},
            )

        file = await store.read('main.md', max_chars=1_000)
        assert file is not None
        assert (file.content, file.version, file.metadata) == ('typed', created.version, {'updated_by': 'ui'})


async def test_memory_metadata_is_not_encoded_again_by_a_jsonb_codec_on_the_pool() -> None:
    """A pool can decode and encode JSONB itself, as asyncpg's docs show; the store binds text, so it stays an object."""

    async def init(connection: asyncpg.Connection) -> None:
        await connection.set_type_codec(  # pyright: ignore[reportUnknownMemberType]
            'jsonb', encoder=json.dumps, decoder=json.loads, schema='pg_catalog'
        )

    async with live_tables() as (_, prefix):
        driver_pool = await asyncpg.create_pool(  # pyright: ignore[reportUnknownMemberType]
            postgres_url(), min_size=1, max_size=2, init=init
        )
        try:
            pool = as_store_pool(driver_pool)
            store = PostgresMemoryStore(pool, table=prefix)
            await store.write_with_metadata('main.md', 'typed', expected_version=None, metadata={'updated_by': 'ui'})

            assert await _memory_metadata(store, 'main.md') == {'updated_by': 'ui'}
            async with pool.acquire() as connection:
                stored = await connection.fetchval(f'SELECT write_metadata FROM {prefix} WHERE path = $1', 'main.md')
            assert stored == {'updated_by': 'ui'}
        finally:
            await driver_pool.close()


async def test_memory_store_adds_the_metadata_column_to_a_previous_release_table() -> None:
    """Rows written before the column existed read as no metadata, and every store instance migrates idempotently."""
    async with live_tables() as (pool, prefix):
        async with pool.acquire() as connection:
            # The schema `PostgresMemoryStore` created before it recorded write metadata.
            await connection.execute(
                f'CREATE TABLE {prefix} (path TEXT PRIMARY KEY, content TEXT NOT NULL, '
                'version BIGINT NOT NULL DEFAULT 1, last_operation_id TEXT)'
            )
            await connection.execute(
                f'CREATE TABLE {prefix}_operations (id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, '
                'version TEXT, existed BOOLEAN NOT NULL, completed BOOLEAN NOT NULL)'
            )
            await connection.execute(f'CREATE SEQUENCE {prefix}_versions MINVALUE 0 START 0')
            await connection.execute(
                f'CREATE TABLE {prefix}_metadata (id BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (id), '
                'versions_initialized BOOLEAN NOT NULL)'
            )
            await connection.execute(f'INSERT INTO {prefix}_metadata VALUES (TRUE, TRUE)')
            await connection.execute(
                f"INSERT INTO {prefix} VALUES ('main/MEMORY.md', 'old', nextval('{prefix}_versions'), 'op-0')"
            )

        stores = [PostgresMemoryStore(pool, table=prefix) for _ in range(3)]
        versions: list[str] = []

        async def read(store: PostgresMemoryStore) -> None:
            file = await store.read('main/MEMORY.md', max_chars=1_000)
            assert file is not None
            assert (file.content, file.operation_id, file.metadata) == ('old', 'op-0', None)
            versions.append(file.version)

        async with anyio.create_task_group() as task_group:
            for store in stores:
                task_group.start_soon(read, store)

        assert len(set(versions)) == 1
        async with pool.acquire() as connection:
            column_type = await connection.fetchval(
                'SELECT data_type FROM information_schema.columns WHERE table_name = $1 AND column_name = $2',
                prefix,
                'write_metadata',
            )
        assert column_type == 'jsonb'
        # Building the path index would block writes to an existing table, so it is left to the application.
        assert not await table_exists(pool, f'{prefix}_path_idx')
        await stores[0].write_with_metadata(
            'main/MEMORY.md', 'new', expected_version=versions[0], metadata={'updated_by': 'ui'}
        )
        assert await _memory_metadata(stores[1], 'main/MEMORY.md') == {'updated_by': 'ui'}


class _LoggedQuery(Protocol):
    """The fields of asyncpg's untyped `LoggedQuery` that the index test reads."""

    query: str
    args: tuple[object, ...]


async def test_memory_prefix_listings_seek_the_path_index_under_a_linguistic_collation() -> None:
    """Prefix filters select by code point under any database collation and use the store's index in a generic plan.

    The `postgres` image's default `en_US.utf8` collation ignores `/`, `-`, `_` and `.` at the first
    comparison level, so a range in the database collation would select the wrong paths for `a/`.
    """
    queries: list[tuple[str, tuple[object, ...]]] = []

    def log(record: _LoggedQuery) -> None:
        queries.append((record.query, record.args))

    async def init(connection: asyncpg.Connection) -> None:
        connection.add_query_logger(log)  # pyright: ignore[reportUnknownMemberType]

    async with live_tables() as (_, prefix):
        driver_pool = await asyncpg.create_pool(  # pyright: ignore[reportUnknownMemberType]
            postgres_url(), min_size=1, max_size=2, init=init
        )
        try:
            pool = as_store_pool(driver_pool)
            store = PostgresMemoryStore(pool, table=prefix)
            for path in ['a.md', 'a-b.md', 'a/x.md', 'a/b/c.md', 'a_b/c.md', 'ab/c.md', 'b.md']:
                await store.write(path, 'tea', expected_version=None)
            queries.clear()

            assert await store.list_paths('a/', limit=10) == ['a/b/c.md', 'a/x.md']
            assert await store.list_child_paths('a/', limit=10) == ['a/x.md']
            assert await store.list_paths(limit=4) == ['a-b.md', 'a.md', 'a/b/c.md', 'a/x.md']
            assert await store.list_child_paths('', limit=10) == ['a-b.md', 'a.md', 'b.md']
            result = await store.search('a/', 'tea', limit=10, max_files=10, max_chars=100, max_file_chars=100)
            assert [match.path for match in result.matches] == ['a/x.md']

            selects = [(query, args) for query, args in queries if query.startswith('SELECT path')]
            assert len(selects) == 5
            async with pool.acquire() as connection, connection.transaction():
                # The plan asyncpg's cached prepared statements reuse after their first executions.
                await connection.execute('SET LOCAL plan_cache_mode = force_generic_plan')
                await connection.execute('SET LOCAL enable_seqscan = off')
                for index, (query, args) in enumerate(selects):
                    await connection.execute(f'PREPARE {prefix}_{index} AS {query}')
                    literals = [
                        str(await connection.fetchval('SELECT quote_literal($1::TEXT)', str(arg))) for arg in args
                    ]
                    rows = await connection.fetch(f'EXPLAIN EXECUTE {prefix}_{index}({", ".join(literals)})')
                    plan = '\n'.join(str(row[0]) for row in rows)
                    assert f'{prefix}_path_idx' in plan and 'Index Cond' in plan, plan
                    await connection.execute(f'DEALLOCATE {prefix}_{index}')
        finally:
            await driver_pool.close()


async def test_memory_agent_write_replaces_the_provenance_a_ui_write_recorded() -> None:
    """The issue's case: the UI records `updated_by='ui'`, the agent edits, and the row then names the agent."""
    async with live_tables() as (pool, prefix):
        store = PostgresMemoryStore(pool, table=prefix)
        await store.write_with_metadata(
            'alice/main/MEMORY.md', '- prefers tea\n', expected_version=None, metadata={'updated_by': 'ui'}
        )

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[ToolCallPart('write_memory', {'content': '- now coffee'}, tool_call_id='w')]
                )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(model),
            deps_type=str,
            capabilities=[
                Memory[str](
                    store,
                    namespace=lambda ctx: ctx.deps,
                    write_metadata=lambda ctx: {'updated_by': 'agent', 'actor_id': ctx.deps},
                )
            ],
        )
        await agent.run('I drink coffee now', deps='alice')

        file = await store.read('alice/main/MEMORY.md', max_chars=1_000)
        assert file is not None
        assert (file.content, file.metadata) == (
            '- prefers tea\n- now coffee\n',
            {'updated_by': 'agent', 'actor_id': 'alice'},
        )


# ---------------------------------------------------------------------------
# PostgresSpendStore: shared counters and replay markers
# ---------------------------------------------------------------------------


async def test_spend_counters_round_trip_exactly_through_bigint_columns() -> None:
    """The driver hands `BIGINT` back as `int` and binds `TIMESTAMPTZ` from an aware `datetime`."""
    async with live_tables() as (pool, prefix):
        store = PostgresSpendStore(pool, table=prefix)
        entry = SpendEntry(
            key='b|day|*|2026-08-04',
            usd=Decimal('0.000123456'),
            tokens=7,
            requests=1,
            unpriced=1,
            ttl=timedelta(hours=48),
        )

        totals = await store.add_many([entry])

        spent = Spent(usd=Decimal('0.000123456'), tokens=7, requests=1, unpriced_requests=1)
        assert totals == {entry.key: spent}
        assert await store.get_many([entry.key, 'never']) == {entry.key: spent, 'never': Spent()}


async def test_spend_concurrent_replays_of_one_response_apply_it_once() -> None:
    """Two workers presenting the same token at once: the second waits on the first's marker and skips."""
    async with live_tables() as (pool, prefix):
        stores = [PostgresSpendStore(pool, table=prefix) for _ in range(4)]
        await stores[0].get_many(['day'])
        entries = [
            SpendEntry(key='day', usd=Decimal('1'), requests=1, token='resp-1'),
            SpendEntry(key='month', usd=Decimal('1'), requests=1, token='resp-1'),
        ]

        async with anyio.create_task_group() as tg:
            for store in stores:
                tg.start_soon(store.add_many, entries)

        assert await stores[0].get_many(['day', 'month']) == {
            'day': Spent(usd=Decimal('1'), requests=1),
            'month': Spent(usd=Decimal('1'), requests=1),
        }


async def test_spend_concurrent_writers_taking_windows_in_either_order_do_not_deadlock() -> None:
    """Rows are locked in key order whatever order the entries arrive in, so no writer is aborted."""
    async with live_tables() as (pool, prefix):
        store = PostgresSpendStore(pool, table=prefix)
        await store.get_many(['day'])
        forward = [SpendEntry(key='day', requests=1), SpendEntry(key='month', requests=1)]

        async with anyio.create_task_group() as tg:
            for index in range(40):
                tg.start_soon(store.add_many, forward if index % 2 else forward[::-1])

        assert await store.get_many(['day', 'month']) == {'day': Spent(requests=40), 'month': Spent(requests=40)}


async def test_spend_concurrent_calls_sharing_a_key_with_different_tokens_do_not_deadlock() -> None:
    """Markers are all claimed before any counter, so no writer holds a counter while waiting on a marker."""
    async with live_tables() as (pool, prefix):
        store = PostgresSpendStore(pool, table=prefix)
        await store.get_many(['k'])

        for round_ in range(20):
            first, second = f'r{round_}-a', f'r{round_}-b'
            async with anyio.create_task_group() as tg:
                tg.start_soon(
                    store.add_many,
                    [SpendEntry(key='k', requests=1, token=first), SpendEntry(key='k', requests=1, token=second)],
                )
                tg.start_soon(store.add_many, [SpendEntry(key='k', requests=1, token=second)])

        assert await store.get_many(['k']) == {'k': Spent(requests=40)}


async def test_spend_a_write_that_waited_on_a_lock_keeps_its_full_horizon() -> None:
    """The horizon is measured from when the row is written, not from when the transaction began."""
    async with live_tables() as (pool, prefix):
        store = PostgresSpendStore(pool, table=prefix)
        await store.add_many([SpendEntry(key='k', requests=1, ttl=timedelta(minutes=5))])
        held = anyio.Event()

        async def hold_the_row() -> None:
            async with pool.acquire() as connection, connection.transaction():
                await connection.execute(f'UPDATE {prefix}_counters SET tokens = tokens')
                held.set()
                await anyio.sleep(1.0)

        async with anyio.create_task_group() as tg:
            tg.start_soon(hold_the_row)
            await held.wait()
            await store.add_many([SpendEntry(key='k', requests=1, ttl=timedelta(milliseconds=500))])

        assert await store.get_many(['k']) == {'k': Spent(requests=2)}


async def test_spend_concurrent_writers_succeed_on_a_pool_defaulting_to_serializable() -> None:
    """The write sets `READ COMMITTED` itself, so a stricter pool default cannot fail a concurrent writer."""
    async with live_tables() as (_, prefix):
        driver_pool = await asyncpg.create_pool(  # pyright: ignore[reportUnknownMemberType]
            postgres_url(), min_size=1, max_size=4, server_settings={'default_transaction_isolation': 'serializable'}
        )
        try:
            store = PostgresSpendStore(as_store_pool(driver_pool), table=prefix)
            await store.get_many(['day'])
            entries = [SpendEntry(key='day', requests=1, token='resp-1'), SpendEntry(key='month', requests=1)]

            async with anyio.create_task_group() as tg:
                for _ in range(8):
                    tg.start_soon(store.add_many, entries)

            assert await store.get_many(['day', 'month']) == {'day': Spent(requests=1), 'month': Spent(requests=8)}
        finally:
            await driver_pool.close()


async def test_spend_a_role_without_create_uses_existing_tables() -> None:
    """Postgres checks `CREATE` on the schema before `IF NOT EXISTS`, so the store skips DDL when the tables exist."""
    async with live_tables() as (pool, prefix):
        await PostgresSpendStore(pool, table=prefix).add_many([SpendEntry(key='k', requests=1)])
        async with _writer_pool(pool, prefix, f'{prefix}_counters', f'{prefix}_dedup') as writer_pool:
            store = PostgresSpendStore(writer_pool, table=prefix)
            assert await store.add_many([SpendEntry(key='k', requests=1, token='resp-1')]) == {'k': Spent(requests=2)}


async def test_media_a_role_without_create_uses_an_existing_table() -> None:
    """A role granted only reads and writes on the table can store and read media."""
    async with live_tables() as (pool, prefix):
        await PostgresMediaStore(pool, table=prefix).put(b'by the owner')
        async with _writer_pool(pool, prefix, prefix) as writer_pool:
            store = PostgresMediaStore(writer_pool, table=prefix)
            uri = await store.put(b'by the writer')
            assert await store.get(uri) == b'by the writer'


async def test_memory_a_role_without_create_uses_existing_tables() -> None:
    """The upgrade's `ALTER TABLE` needs ownership too, so it is skipped with the rest once the schema is current."""
    async with live_tables() as (pool, prefix):
        owner_store = PostgresMemoryStore(pool, table=prefix)
        created = await owner_store.write('notes.md', 'one', expected_version=None)
        tables = (prefix, f'{prefix}_operations', f'{prefix}_metadata')
        async with _writer_pool(pool, prefix, *tables, sequence=f'{prefix}_versions') as writer_pool:
            store = PostgresMemoryStore(writer_pool, table=prefix)
            operation = MemoryOperation(id='op-1', fingerprint='write')
            await store.write('notes.md', 'two', expected_version=created.version, operation=operation)
            file = await store.read('notes.md', max_chars=100)
            assert file is not None and file.content == 'two'


async def test_planning_a_role_without_create_uses_an_existing_table() -> None:
    """A role granted only reads and writes on the table can add and list steps."""
    async with live_tables() as (pool, prefix):
        await PostgresPlanStore(pool, table=prefix).add_item(PlanItem(content='by the owner'))
        async with _writer_pool(pool, prefix, prefix) as writer_pool:
            store = PostgresPlanStore(writer_pool, table=prefix)
            await store.add_item(PlanItem(content='by the writer'))
            assert [item.content for item in await store.get_items()] == ['by the owner', 'by the writer']


async def test_step_persistence_a_role_without_create_uses_existing_tables() -> None:
    """A role granted only reads and writes on the tables can register runs and save snapshots."""
    async with live_tables() as (pool, prefix):
        await PostgresStepStore(pool, table=prefix, media_store=None).register_run(RunRecord(run_id='by-owner'))
        suffixes = ('runs', 'events', 'snapshots', 'messages', 'instructions', 'snapshot_keys', 'tool_effects')
        async with _writer_pool(pool, prefix, *(f'{prefix}_{suffix}' for suffix in suffixes)) as writer_pool:
            store = PostgresStepStore(writer_pool, table=prefix, media_store=None)
            await store.register_run(RunRecord(run_id='by-writer'))
            long_instructions = 'Long instructions. ' * 100
            messages: list[ModelMessage] = [
                ModelRequest(parts=[UserPromptPart(content='q')], instructions=long_instructions)
            ]
            await store.save_snapshot(ContinuableSnapshot(run_id='by-writer', step_index=0, messages=messages))
            latest = await store.latest_snapshot(run_id='by-writer')
            assert latest is not None and latest.messages == messages
            assert {run.run_id for run in await store.list_runs()} == {'by-owner', 'by-writer'}


async def test_spend_a_counter_overflow_rolls_back_every_window_and_the_marker() -> None:
    """Past the signed 64-bit range the server refuses the write, and the whole response goes with it."""
    async with live_tables() as (pool, prefix):
        store = PostgresSpendStore(pool, table=prefix)
        await store.add_many([SpendEntry(key='month', requests=1)])
        async with pool.acquire() as connection:
            await connection.execute(f'UPDATE {prefix}_counters SET tokens = $1', 2**63 - 1)
        response = [SpendEntry(key='day', tokens=1, token='resp-1'), SpendEntry(key='month', tokens=1, token='resp-1')]

        with pytest.raises(asyncpg.NumericValueOutOfRangeError):
            await store.add_many(response)

        assert (await store.get_many(['day']))['day'] == Spent()
        assert await count_rows(pool, f'{prefix}_dedup') == 0


async def test_spend_rolled_over_rows_read_as_zero_and_are_swept() -> None:
    """The sweep's `FOR UPDATE SKIP LOCKED` runs on a real server and removes only expired rows."""
    async with live_tables() as (pool, prefix):
        store = PostgresSpendStore(pool, table=prefix, sweep_every=3)
        await store.add_many(
            [
                SpendEntry(key='yesterday', requests=1, ttl=timedelta(hours=1), token='resp-1'),
                SpendEntry(key='total', requests=1, token='resp-1'),
            ]
        )
        async with pool.acquire() as connection:
            for table in (f'{prefix}_counters', f'{prefix}_dedup'):
                await connection.execute(
                    f"UPDATE {table} SET expires_at = now() - interval '1 minute' WHERE expires_at IS NOT NULL"
                )

        assert (await store.get_many(['yesterday']))['yesterday'] == Spent()
        await store.add_many([SpendEntry(key='today', requests=1, ttl=timedelta(hours=1))])

        async with pool.acquire() as connection:
            keys = await connection.fetch(f'SELECT key FROM {prefix}_counters ORDER BY key')
        assert [row[0] for row in keys] == [b'today', b'total']
        assert await count_rows(pool, f'{prefix}_dedup') == 0


async def test_spend_concurrent_schema_initialization() -> None:
    """Two instances creating the same tables at once both succeed."""
    async with live_tables() as (pool, prefix):
        first = PostgresSpendStore(pool, table=prefix)
        second = PostgresSpendStore(pool, table=prefix)

        async with anyio.create_task_group() as tg:
            tg.start_soon(first.add_many, [SpendEntry(key='a', requests=1)])
            tg.start_soon(second.add_many, [SpendEntry(key='b', requests=1)])

        assert await first.get_many(['a', 'b']) == {'a': Spent(requests=1), 'b': Spent(requests=1)}


async def test_spend_a_key_and_token_past_the_btree_entry_limit_are_stored() -> None:
    """A caller-supplied conversation id can exceed the ~2.7 kB B-tree entry limit; the tables index digests."""
    async with live_tables() as (pool, prefix):
        store = PostgresSpendStore(pool, table=prefix)
        # Random, so compression cannot bring the value back under the limit.
        entry = SpendEntry(key='b|conversation|*|' + os.urandom(4000).hex(), requests=1, token=os.urandom(4000).hex())

        await store.add_many([entry])

        assert await store.add_many([entry]) == {entry.key: Spent(requests=1)}
        assert await store.get_many([entry.key]) == {entry.key: Spent(requests=1)}


async def test_spend_a_nul_in_a_key_or_token_is_recorded() -> None:
    """`TEXT` refuses NUL, so a caller-supplied id carrying one must not fail the write after the model call."""
    async with live_tables() as (pool, prefix):
        store = PostgresSpendStore(pool, table=prefix)
        entry = SpendEntry(key='b|conversation|*|a\x00b', requests=1, token='resp\x001')

        await store.add_many([entry])

        assert await store.add_many([entry]) == {entry.key: Spent(requests=1)}
        async with pool.acquire() as connection:
            stored = await connection.fetchval(f'SELECT key FROM {prefix}_counters')
        assert stored == entry.key.encode()


async def test_spend_hostile_keys_and_tokens_are_bound_not_interpolated() -> None:
    """A quote, a backslash and `$1` in a key and a token are stored and matched verbatim."""
    async with live_tables() as (pool, prefix):
        store = PostgresSpendStore(pool, table=prefix)
        entry = SpendEntry(key=_HOSTILE_TEXT, requests=1, token=_HOSTILE_TEXT)

        await store.add_many([entry])

        assert await store.add_many([entry]) == {_HOSTILE_TEXT: Spent(requests=1)}


# ---------------------------------------------------------------------------
# PostgresStepStore: runs, events, snapshots, tool effects
# ---------------------------------------------------------------------------


async def test_step_store_satisfies_protocols() -> None:
    """The stores pass the runtime protocol checks the capability relies on."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix)

        assert isinstance(store, StepStore)
        assert isinstance(PostgresMediaStore(pool, table=f'{prefix}_media'), MediaStore)


async def test_step_store_creates_only_prefixed_tables() -> None:
    """Every table the store creates is one derived from `table=`."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix)
        await store.register_run(RunRecord(run_id='r1'))
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=_user_messages()))

        async with pool.acquire() as connection:
            rows = await connection.fetch(
                "SELECT table_name FROM information_schema.tables WHERE table_name LIKE $1 ESCAPE '\\'",
                prefix.replace('_', '\\_') + '%',
            )
        created = {str(row[0]) for row in rows}
        assert created <= set(derived_tables(prefix))
        assert {f'{prefix}_runs', f'{prefix}_snapshots'} <= created


async def test_register_and_get_run() -> None:
    """Every `RunRecord` field survives the round trip, microseconds included."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        started_at = datetime(2024, 5, 6, 7, 8, 9, 123456, tzinfo=UTC)
        record = RunRecord(
            run_id='r1',
            conversation_id='c1',
            parent_run_id='p1',
            agent_name='agent',
            metadata={'k': 'v'},
            started_at=started_at,
            registration_id='reg-1',
        )

        await store.register_run(record)

        assert await store.get_run(run_id='r1') == record


async def test_register_duplicate_run_raises_value_error() -> None:
    """A reused `run_id` is refused and the first record is kept."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        await store.register_run(RunRecord(run_id='r1', agent_name='first'))

        with pytest.raises(ValueError, match='is already in the store'):
            await store.register_run(RunRecord(run_id='r1', agent_name='racing-run'))

        fetched = await store.get_run(run_id='r1')
        assert fetched is not None
        assert fetched.agent_name == 'first'
        assert await count_rows(pool, f'{prefix}_runs') == 1


async def test_list_runs_chronological() -> None:
    """Runs come back by `started_at`, not by insertion order."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        base = datetime(2024, 1, 1, tzinfo=UTC)
        await store.register_run(RunRecord(run_id='r3', started_at=base + timedelta(seconds=3)))
        await store.register_run(RunRecord(run_id='r1', started_at=base + timedelta(seconds=1)))
        await store.register_run(RunRecord(run_id='r2', started_at=base + timedelta(seconds=2)))

        assert [r.run_id for r in await store.list_runs()] == ['r1', 'r2', 'r3']


async def test_list_runs_filters() -> None:
    """Each filter narrows on its own and both AND-combine."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        await store.register_run(RunRecord(run_id='r1', conversation_id='a', parent_run_id='p'))
        await store.register_run(RunRecord(run_id='r2', conversation_id='a', parent_run_id='q'))
        await store.register_run(RunRecord(run_id='r3', conversation_id='b', parent_run_id='p'))

        assert {r.run_id for r in await store.list_runs(conversation_id='a')} == {'r1', 'r2'}
        assert {r.run_id for r in await store.list_runs(parent_run_id='p')} == {'r1', 'r3'}
        assert [r.run_id for r in await store.list_runs(parent_run_id='p', conversation_id='a')] == ['r1']
        assert await store.list_runs(parent_run_id='q', conversation_id='b') == []


async def test_list_runs_sorts_by_instant_not_iso_string() -> None:
    """Mixed-offset timestamps sort by instant, matching the base stores' contract.

    A lexicographic sort of the ISO string would put `late` first; by instant
    `early` (an earlier moment behind a +05:00 offset) comes first.
    """
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        early_instant = datetime(2024, 1, 1, 1, 0, 0, tzinfo=timezone(timedelta(hours=5)))  # 2023-12-31T20:00Z
        late_instant = datetime(2024, 1, 1, 0, 30, 0, tzinfo=UTC)
        await store.register_run(RunRecord(run_id='late', started_at=late_instant))
        await store.register_run(RunRecord(run_id='early', started_at=early_instant))

        runs = await store.list_runs()

        assert [r.run_id for r in runs] == ['early', 'late']
        assert [r.started_at for r in runs] == [early_instant, late_instant]


async def test_append_and_list_events() -> None:
    """Events come back in write order with every field, scoped to the run."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        await store.register_run(RunRecord(run_id='r1'))
        started = StepEvent(run_id='r1', kind='run_started', step_index=0, conversation_id='c1', agent_name='agent')
        tool_call = StepEvent(
            run_id='r1',
            kind='tool_call_started',
            step_index=1,
            tool_call_id='t1',
            tool_name='add',
            metadata={'k': 'v'},
        )
        failed = StepEvent(run_id='r1', kind='run_failed', step_index=2, parent_run_id='p1', error='boom')

        for event in (started, tool_call, failed):
            await store.append_event(event)
        await store.append_event(StepEvent(run_id='r2', kind='run_started', step_index=0))

        assert await store.list_events(run_id='r1') == [started, tool_call, failed]


async def test_events_are_ordered_by_write_not_step_index() -> None:
    """The identity `seq` orders events, whatever `step_index` says."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        for step in (5, 0, 3):
            await store.append_event(StepEvent(run_id='r1', kind='model_request_started', step_index=step))

        assert [e.step_index for e in await store.list_events(run_id='r1')] == [5, 0, 3]


async def test_keyed_event_replay_is_suppressed_but_unkeyed_events_append() -> None:
    """A repeated key is written once per run; events without a key always append."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        keyed = StepEvent(run_id='r1', kind='run_started', step_index=0, idempotency_key='event:0')
        await store.append_event(keyed)
        await store.append_event(keyed)
        await store.append_event(StepEvent(run_id='r1', kind='run_started', step_index=0))
        await store.append_event(StepEvent(run_id='r1', kind='run_started', step_index=0))
        # The key is scoped to the run: the same key under another run is a new event.
        await store.append_event(StepEvent(run_id='r2', kind='run_started', step_index=0, idempotency_key='event:0'))

        assert len(await store.list_events(run_id='r1')) == 3
        assert len(await store.list_events(run_id='r2')) == 1
        assert await count_rows(pool, f'{prefix}_events') == 4


async def test_save_and_load_snapshot() -> None:
    """Every `ContinuableSnapshot` field survives the round trip."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        await store.register_run(RunRecord(run_id='r1'))
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content='hello')]),
            ModelResponse(parts=[TextPart(content='hi back')]),
        ]
        snapshot = ContinuableSnapshot(
            run_id='r1',
            step_index=2,
            messages=messages,
            conversation_id='c1',
            parent_run_id='p1',
            agent_name='agent',
            timestamp=datetime(2024, 5, 6, 7, 8, 9, 123456, tzinfo=UTC),
        )

        await store.save_snapshot(snapshot)

        assert await store.latest_snapshot(run_id='r1') == snapshot


async def test_latest_snapshot_default_skips_newer_interrupted() -> None:
    """The default read returns the newest `complete`; opting in returns the newest of any state."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=_user_messages('settled')))
        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=1, messages=_user_messages('frontier'), state='interrupted')
        )

        default = await store.latest_snapshot(run_id='r1')
        assert default is not None and default.state == 'complete' and default.step_index == 0
        opted = await store.latest_snapshot(run_id='r1', include_interrupted=True)
        assert opted is not None and opted.state == 'interrupted' and opted.step_index == 1


async def test_only_interrupted_defaults_to_none() -> None:
    """A run with only `interrupted` snapshots has no default resume point."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=0, messages=_user_messages(), state='interrupted')
        )

        assert await store.latest_snapshot(run_id='r1') is None
        assert await store.latest_snapshot(run_id='r1', include_interrupted=True) is not None
        assert await store.list_snapshots(run_id='r1') == []


async def test_snapshot_seq_monotonic_across_reset_step() -> None:
    """A reused run_id whose step_index resets to 0 must not clobber the prior snapshot."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        await store.register_run(RunRecord(run_id='r1'))
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=5, messages=_user_messages()))
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=_user_messages()))

        snap = await store.latest_snapshot(run_id='r1')

        assert snap is not None
        assert snap.step_index == 0  # last write wins, not the highest step_index
        assert [s.step_index for s in await store.list_snapshots(run_id='r1')] == [5, 0]


async def test_keyed_snapshot_replays_preserve_complete_and_interrupted_at_same_step() -> None:
    """Two keys at one `step_index` are two snapshots, and replaying either adds nothing."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        complete = ContinuableSnapshot(
            run_id='r1', step_index=2, messages=_user_messages(), state='complete', idempotency_key='2:complete'
        )
        interrupted = ContinuableSnapshot(
            run_id='r1', step_index=2, messages=_user_messages(), state='interrupted', idempotency_key='2:interrupted'
        )

        for snapshot in (complete, interrupted, complete, interrupted):
            await store.save_snapshot(snapshot)

        snapshots = await store.list_snapshots(run_id='r1', include_interrupted=True)
        assert [(s.step_index, s.state) for s in snapshots] == [(2, 'complete'), (2, 'interrupted')]
        assert await store.latest_snapshot(run_id='r1') == complete


async def test_unkeyed_snapshots_always_append() -> None:
    """Without a key there is nothing to deduplicate on."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        snapshot = ContinuableSnapshot(run_id='r1', step_index=0, messages=_user_messages())

        await store.save_snapshot(snapshot)
        await store.save_snapshot(snapshot)

        assert await count_rows(pool, f'{prefix}_snapshots') == 2


async def test_keyed_writes_are_idempotent_after_snapshot_pruning() -> None:
    """The key ledger outlives the snapshot row, so a late replay cannot resurrect it."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None, max_snapshots_per_run=1)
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
        assert await store.list_snapshots(run_id='r1') == [newer]
        assert await count_rows(pool, f'{prefix}_snapshots') == 1
        assert await count_rows(pool, f'{prefix}_snapshot_keys') == 2


async def test_tool_effect_upsert_and_scope() -> None:
    """A second record for one call replaces the first, per run."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        started_at = datetime(2024, 5, 6, 7, 8, 9, tzinfo=UTC)
        completed = ToolEffectRecord(
            tool_call_id='t1',
            tool_name='add',
            run_id='r1',
            status='completed',
            started_at=started_at,
            ended_at=started_at + timedelta(seconds=2),
            idempotency_key='effect-1',
            effect_summary='ok',
        )
        await store.record_tool_effect(
            ToolEffectRecord(tool_call_id='t1', tool_name='add', run_id='r1', status='started', started_at=started_at)
        )
        await store.record_tool_effect(completed)
        await store.record_tool_effect(
            ToolEffectRecord(tool_call_id='t1', tool_name='add', run_id='r2', status='started')
        )

        assert await store.get_tool_effect(run_id='r1', tool_call_id='t1') == completed
        other = await store.get_tool_effect(run_id='r2', tool_call_id='t1')
        assert other is not None and other.status == 'started'
        assert await count_rows(pool, f'{prefix}_tool_effects') == 2


async def test_list_unresolved_tool_effects() -> None:
    """Only `started` effects of the asked run are unresolved."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        effects: list[tuple[str, str, ToolEffectStatus]] = [
            ('t1', 'r1', 'started'),
            ('t2', 'r1', 'completed'),
            ('t3', 'r1', 'failed'),
            ('t4', 'r2', 'started'),
        ]
        for tool_call_id, run_id, status in effects:
            await store.record_tool_effect(
                ToolEffectRecord(tool_call_id=tool_call_id, tool_name='add', run_id=run_id, status=status)
            )

        unresolved = await store.list_unresolved_tool_effects(run_id='r1')

        assert [r.tool_call_id for r in unresolved] == ['t1']


async def test_missing_lookups_return_none_or_empty() -> None:
    """Reads on an empty store create the schema and find nothing."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)

        assert await store.get_run(run_id='nope') is None
        assert await store.latest_snapshot(run_id='nope') is None
        assert await store.latest_snapshot(run_id='nope', include_interrupted=True) is None
        assert await store.list_snapshots(run_id='nope') == []
        assert await store.get_tool_effect(run_id='nope', tool_call_id='x') is None
        assert await store.list_events(run_id='nope') == []
        assert await store.list_unresolved_tool_effects(run_id='nope') == []
        assert await store.list_runs() == []


async def test_non_ascii_and_awkward_metadata_round_trips() -> None:
    """Non-ASCII and awkward keys survive in runs and events."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        metadata = {'user': 'Ada Lovelace ✨', 'ключ': 'ジョブ完了', 'emoji': '🙂', **_AWKWARD_METADATA}
        await store.register_run(RunRecord(run_id='r1', agent_name='agént', metadata=metadata))
        await store.append_event(StepEvent(run_id='r1', kind='run_started', step_index=0, metadata=metadata))

        run = await store.get_run(run_id='r1')

        assert run is not None
        assert run.metadata == metadata
        assert run.agent_name == 'agént'
        assert [e.metadata for e in await store.list_events(run_id='r1')] == [metadata]


async def test_hostile_identifiers_are_bound_not_interpolated() -> None:
    """A quote, a backslash and `$1` in ids and metadata come back unchanged."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        run = RunRecord(
            run_id=_HOSTILE_TEXT,
            conversation_id=_HOSTILE_TEXT,
            parent_run_id=_HOSTILE_TEXT,
            agent_name=_HOSTILE_TEXT,
            metadata={_HOSTILE_TEXT: _HOSTILE_TEXT},
        )
        event = StepEvent(
            run_id=_HOSTILE_TEXT,
            kind='tool_call_failed',
            step_index=0,
            tool_call_id=_HOSTILE_TEXT,
            tool_name=_HOSTILE_TEXT,
            error=_HOSTILE_TEXT,
            metadata={_HOSTILE_TEXT: _HOSTILE_TEXT},
            idempotency_key=_HOSTILE_TEXT,
        )
        snapshot = ContinuableSnapshot(
            run_id=_HOSTILE_TEXT,
            step_index=0,
            messages=_user_messages(_HOSTILE_TEXT),
            idempotency_key=_HOSTILE_TEXT,
        )
        effect = ToolEffectRecord(
            tool_call_id=_HOSTILE_TEXT,
            tool_name=_HOSTILE_TEXT,
            run_id=_HOSTILE_TEXT,
            status='started',
            effect_summary=_HOSTILE_TEXT,
        )

        await store.register_run(run)
        await store.register_run(RunRecord(run_id='plain'))
        await store.append_event(event)
        await store.save_snapshot(snapshot)
        await store.record_tool_effect(effect)

        assert await store.get_run(run_id=_HOSTILE_TEXT) == run
        assert await store.list_runs(conversation_id=_HOSTILE_TEXT, parent_run_id=_HOSTILE_TEXT) == [run]
        assert await store.list_events(run_id=_HOSTILE_TEXT) == [event]
        assert await store.latest_snapshot(run_id=_HOSTILE_TEXT) == snapshot
        assert await store.get_tool_effect(run_id=_HOSTILE_TEXT, tool_call_id=_HOSTILE_TEXT) == effect
        assert await store.list_unresolved_tool_effects(run_id=_HOSTILE_TEXT) == [effect]
        assert await count_rows(pool, f'{prefix}_runs') == 2


async def test_null_byte_in_text_is_rejected_by_the_server() -> None:
    """A NUL byte in a `TEXT` column fails loudly."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)

        with pytest.raises(asyncpg.CharacterNotInRepertoireError):
            await store.register_run(RunRecord(run_id='run-null', agent_name='a\x00b'))

        # Nothing was written, and the connection went back to the pool usable.
        assert await store.get_run(run_id='run-null') is None
        assert await store.list_runs() == []


async def test_concurrent_schema_initialization() -> None:
    """Two instances creating the same tables at once both succeed."""
    async with live_tables() as (pool, prefix):
        first = PostgresStepStore(pool, table=prefix)
        second = PostgresStepStore(pool, table=prefix)

        async with anyio.create_task_group() as tg:
            tg.start_soon(first.register_run, RunRecord(run_id='from-first'))
            tg.start_soon(second.register_run, RunRecord(run_id='from-second'))

        assert {r.run_id for r in await first.list_runs()} == {'from-first', 'from-second'}
        assert {r.run_id for r in await second.list_runs()} == {'from-first', 'from-second'}


async def test_concurrent_keyed_snapshot_is_written_once() -> None:
    """The same keyed save racing from two instances leaves one row."""
    async with live_tables() as (pool, prefix):
        first = PostgresStepStore(pool, table=prefix, media_store=None)
        second = PostgresStepStore(pool, table=prefix, media_store=None)
        snapshot = ContinuableSnapshot(
            run_id='r1', step_index=0, messages=_user_messages(), idempotency_key='0:0:complete'
        )
        event = StepEvent(run_id='r1', kind='run_started', step_index=0, idempotency_key='event:0')

        async with anyio.create_task_group() as tg:
            for store in (first, second):
                tg.start_soon(store.save_snapshot, snapshot)
                tg.start_soon(store.append_event, event)

        assert await first.list_snapshots(run_id='r1') == [snapshot]
        assert await first.list_events(run_id='r1') == [event]


async def test_concurrent_saves_sharing_messages_store_each_once() -> None:
    """Saves racing over overlapping histories store each message once and all restore."""
    async with live_tables() as (pool, prefix):
        stores = [PostgresStepStore(pool, table=prefix, media_store=None) for _ in range(4)]
        shared: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content=f'shared {i}')]) for i in range(50)]
        histories: list[list[ModelMessage]] = [
            [*shared, ModelResponse(parts=[TextPart(content=f'only in r{n}')])] for n in range(len(stores))
        ]

        async with anyio.create_task_group() as tg:
            for n, (store, history) in enumerate(zip(stores, histories)):
                tg.start_soon(store.save_snapshot, ContinuableSnapshot(run_id=f'r{n}', step_index=0, messages=history))

        assert await count_rows(pool, f'{prefix}_messages') == len(shared) + len(stores)
        for n, history in enumerate(histories):
            restored = await stores[0].latest_snapshot(run_id=f'r{n}')
            assert restored is not None
            assert restored.messages == history


# ---------------------------------------------------------------------------
# PostgresStepStore: list_snapshots
# ---------------------------------------------------------------------------


async def test_list_snapshots_write_order_and_interrupted_filter() -> None:
    """Snapshots list in write order, with `interrupted` ones only on request."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        # Descending then ascending `step_index` so write order is neither a
        # `step_index` sort nor its reverse.
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=2, messages=_user_messages()))
        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=0, messages=_user_messages(), state='interrupted')
        )
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=1, messages=_user_messages()))
        await store.save_snapshot(ContinuableSnapshot(run_id='r2', step_index=9, messages=_user_messages()))

        assert [s.step_index for s in await store.list_snapshots(run_id='r1')] == [2, 1]
        opted = await store.list_snapshots(run_id='r1', include_interrupted=True)
        assert [s.step_index for s in opted] == [2, 0, 1]
        assert [s.state for s in opted] == ['complete', 'interrupted', 'complete']
        assert await store.list_snapshots(run_id='nope') == []


async def test_store_is_accepted_as_a_search_substrate() -> None:
    """`SnapshotHistorySource` rejects stores lacking `list_snapshots` at construction."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=0, messages=_user_messages('remember this'))
        )

        source = SnapshotHistorySource(store)

        assert [type(m).__name__ for m in await source.run_history(run_id='r1')] == ['ModelRequest']


# ---------------------------------------------------------------------------
# PostgresStepStore: retention
# ---------------------------------------------------------------------------


async def test_retention_none_keeps_every_snapshot() -> None:
    """Without a bound nothing is pruned."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        for step in range(4):
            await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=step, messages=_user_messages()))

        assert [s.step_index for s in await store.list_snapshots(run_id='r1')] == [0, 1, 2, 3]


async def test_retention_under_the_limit_keeps_every_snapshot() -> None:
    """A bound that was not reached prunes nothing."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None, max_snapshots_per_run=5)
        for step in range(3):
            await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=step, messages=_user_messages()))

        assert [s.step_index for s in await store.list_snapshots(run_id='r1')] == [0, 1, 2]


async def test_retention_over_the_limit_prunes_to_the_newest_window() -> None:
    """Past the bound only the newest rows remain."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None, max_snapshots_per_run=2)
        for step in range(5):
            await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=step, messages=_user_messages()))

        assert [s.step_index for s in await store.list_snapshots(run_id='r1')] == [3, 4]
        assert await count_rows(pool, f'{prefix}_snapshots') == 2


async def test_retention_keeps_newest_complete_below_an_interrupted_tail() -> None:
    """A `complete` snapshot pushed out of the window by `interrupted` writes survives."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None, max_snapshots_per_run=2)
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=_user_messages()))
        for step in (1, 2, 3):
            await store.save_snapshot(
                ContinuableSnapshot(run_id='r1', step_index=step, messages=_user_messages(), state='interrupted')
            )

        retained = await store.list_snapshots(run_id='r1', include_interrupted=True)
        assert [s.step_index for s in retained] == [0, 2, 3]
        resumable = await store.latest_snapshot(run_id='r1')
        assert resumable is not None
        assert resumable.step_index == 0


async def test_retention_keep_one_with_newest_interrupted_keeps_two() -> None:
    """Both read modes stay served: the newest overall and the newest `complete`."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None, max_snapshots_per_run=1)
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=_user_messages()))
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=1, messages=_user_messages()))
        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=2, messages=_user_messages(), state='interrupted')
        )

        retained = await store.list_snapshots(run_id='r1', include_interrupted=True)
        assert [(s.step_index, s.state) for s in retained] == [(1, 'complete'), (2, 'interrupted')]
        default = await store.latest_snapshot(run_id='r1')
        assert default is not None and default.step_index == 1
        opted = await store.latest_snapshot(run_id='r1', include_interrupted=True)
        assert opted is not None and opted.step_index == 2


async def test_retention_is_scoped_to_the_written_run() -> None:
    """Pruning one run leaves another run's snapshots alone."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None, max_snapshots_per_run=1)
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=_user_messages()))
        await store.save_snapshot(ContinuableSnapshot(run_id='r2', step_index=0, messages=_user_messages()))
        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=1, messages=_user_messages()))

        assert [s.step_index for s in await store.list_snapshots(run_id='r1')] == [1]
        assert [s.step_index for s in await store.list_snapshots(run_id='r2')] == [0]


# ---------------------------------------------------------------------------
# PostgresStepStore: media externalization
# ---------------------------------------------------------------------------


def _messages_with_media(big_binary: bytes, big_text: str) -> list[ModelMessage]:
    return [
        ModelRequest(
            parts=[
                UserPromptPart(content=[BinaryContent(data=big_binary, media_type='image/png')]),
                ToolReturnPart(tool_name='scrape', content=big_text, tool_call_id='t1'),
            ]
        ),
        ModelResponse(parts=[TextPart(content='done')]),
    ]


def _assert_media_restored(snapshot: ContinuableSnapshot | None, big_binary: bytes, big_text: str) -> None:
    assert snapshot is not None
    request = snapshot.messages[0]
    assert isinstance(request, ModelRequest)
    prompt = request.parts[0]
    assert isinstance(prompt, UserPromptPart)
    assert isinstance(prompt.content, list)
    binary = prompt.content[0]
    assert isinstance(binary, BinaryContent)
    assert binary.data == big_binary
    tool_return = request.parts[1]
    assert isinstance(tool_return, ToolReturnPart)
    assert tool_return.content == big_text


async def _stored_messages_length(pool: PostgresPool, prefix: str) -> int:
    """The bytes a snapshot's history takes: its row plus the messages it stores once."""
    async with pool.acquire() as connection:
        length = await connection.fetchval(
            f'SELECT (SELECT octet_length(messages::text) FROM {prefix}_snapshots) '
            f'+ (SELECT coalesce(sum(octet_length(message)), 0) FROM {prefix}_messages)'
        )
    assert isinstance(length, int)
    return length


async def test_large_binary_and_text_externalized_and_restored() -> None:
    """Both a large binary part and a large text tool-return round-trip through media."""
    big_binary = b'\xab' * 100_000
    big_text = 'Z' * 100_000
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_threshold_bytes=64 * 1024)
        await store.register_run(RunRecord(run_id='r1'))

        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=0, messages=_messages_with_media(big_binary, big_text))
        )

        # Two blobs (binary + text) live in the sibling media table, not in the snapshot row.
        assert await count_rows(pool, f'{prefix}_media') == 2
        assert await _stored_messages_length(pool, prefix) < 64 * 1024
        _assert_media_restored(await store.latest_snapshot(run_id='r1'), big_binary, big_text)
        listed = await store.list_snapshots(run_id='r1')
        assert len(listed) == 1
        _assert_media_restored(listed[0], big_binary, big_text)


async def test_below_threshold_stays_inline() -> None:
    """A payload under the threshold is stored in the snapshot row."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_threshold_bytes=64 * 1024)
        messages: list[ModelMessage] = [ModelResponse(parts=[TextPart(content='small')])]

        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=0, messages=messages))

        # Nothing crossed the threshold, so the media store never ran a statement.
        if await table_exists(pool, f'{prefix}_media'):
            assert await count_rows(pool, f'{prefix}_media') == 0
        snap = await store.latest_snapshot(run_id='r1')
        assert snap is not None
        response = snap.messages[0]
        assert isinstance(response, ModelResponse)
        text = response.parts[0]
        assert isinstance(text, TextPart)
        assert text.content == 'small'


async def test_media_store_none_keeps_payloads_inline() -> None:
    """Without a media store no media table is created."""
    big_binary = b'\xab' * 100_000
    big_text = 'Z' * 100_000
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)

        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=0, messages=_messages_with_media(big_binary, big_text))
        )

        assert await table_exists(pool, f'{prefix}_media') is False
        assert await _stored_messages_length(pool, prefix) > 200_000
        _assert_media_restored(await store.latest_snapshot(run_id='r1'), big_binary, big_text)


async def test_explicit_media_store_is_used() -> None:
    """A caller-supplied store replaces the `{table}_media` default."""
    big_binary = b'\xab' * 100_000
    big_text = 'Z' * 100_000
    async with live_tables() as (pool, prefix):
        media_store = PostgresMediaStore(pool, table=prefix)
        store = PostgresStepStore(pool, table=prefix, media_store=media_store)

        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=0, messages=_messages_with_media(big_binary, big_text))
        )

        assert await count_rows(pool, prefix) == 2
        assert await table_exists(pool, f'{prefix}_media') is False
        assert await media_store.get(media_uri_for(big_binary)) == big_binary
        _assert_media_restored(await store.latest_snapshot(run_id='r1'), big_binary, big_text)


async def test_agent_run_round_trips_through_step_persistence() -> None:
    """An Agent run with a large BinaryContent prompt persists and restores via Postgres."""
    big = b'\xab' * 100_000
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix)
        agent: Agent[None, str] = Agent(
            TestModel(),
            capabilities=[StepPersistence(store=store, agent_name='vision')],
        )

        result = await agent.run(['classify this image', BinaryContent(data=big, media_type='image/png')])

        assert isinstance(result.output, str)
        runs = await store.list_runs()
        assert len(runs) == 1
        assert runs[0].agent_name == 'vision'
        kinds = [event.kind for event in await store.list_events(run_id=runs[0].run_id)]
        assert kinds[0] == 'run_started'
        assert kinds[-1] == 'run_completed'
        assert await count_rows(pool, f'{prefix}_media') == 1
        snap = await store.latest_snapshot(run_id=runs[0].run_id)
        assert snap is not None
        request = snap.messages[0]
        assert isinstance(request, ModelRequest)
        prompt = request.parts[0]
        assert isinstance(prompt, UserPromptPart)
        assert isinstance(prompt.content, list)
        binary = next(p for p in prompt.content if isinstance(p, BinaryContent))
        assert binary.data == big


# ---------------------------------------------------------------------------
# Rows and tables the stores did not write
# ---------------------------------------------------------------------------


async def test_media_one_instance_initializes_its_schema_once_under_concurrency() -> None:
    """Two first calls on one instance: the second waits on the lock and finds the schema ready."""
    async with live_tables() as (pool, prefix):
        store = PostgresMediaStore(pool, table=f'{prefix}_media')

        async with anyio.create_task_group() as tg:
            tg.start_soon(store.put, b'first caller')
            tg.start_soon(store.put, b'second caller')

        assert await count_rows(pool, f'{prefix}_media') == 2


async def test_media_foreign_table_layout_fails_loudly_on_get() -> None:
    """An existing table with another layout is left as is, and a read of it raises."""
    async with live_tables() as (pool, prefix):
        table = f'{prefix}_media'
        digest = 'a' * 64
        async with pool.acquire() as connection:
            await connection.execute(
                f'CREATE TABLE {table} (sha256 TEXT PRIMARY KEY, bytes TEXT NOT NULL, metadata BYTEA)'
            )
            await connection.execute(
                f'INSERT INTO {table} (sha256, bytes, metadata) VALUES ($1, $2, $3)', digest, 'not bytea', b'not text'
            )
        store = PostgresMediaStore(pool, table=table)

        with pytest.raises(ValueError, match='has wrong types'):
            await store.get(f'media+sha256://{digest}')
        with pytest.raises(ValueError, match='has wrong types'):
            await store.get_metadata(f'media+sha256://{digest}')


async def test_list_snapshots_skips_an_unparsable_row(caplog: pytest.LogCaptureFixture) -> None:
    """One damaged row is logged and skipped, so the rest of the run's history stays readable."""
    async with live_tables() as (pool, prefix):
        store = PostgresStepStore(pool, table=prefix, media_store=None)
        good = ContinuableSnapshot(run_id='r1', step_index=0, messages=_user_messages())
        await store.save_snapshot(good)
        async with pool.acquire() as connection:
            await connection.execute(
                f'INSERT INTO {prefix}_snapshots (run_id, step_index, timestamp, messages) VALUES ($1, $2, $3, $4)',
                'r1',
                1,
                datetime.now(UTC).isoformat(),
                'not json',
            )

        with caplog.at_level('WARNING'):
            snapshots = await store.list_snapshots(run_id='r1')

        assert snapshots == [good]
        assert 'Skipping unparsable snapshot row for run r1' in caplog.text


async def test_snapshot_table_with_a_foreign_layout_fails_loudly_on_read() -> None:
    """A pre-existing snapshots table with other column types is left as is, and a read of it raises."""
    async with live_tables() as (pool, prefix):
        async with pool.acquire() as connection:
            await connection.execute(
                f'CREATE TABLE {prefix}_snapshots ('
                'seq BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY, run_id TEXT NOT NULL, '
                'step_index TEXT NOT NULL, conversation_id TEXT, parent_run_id TEXT, agent_name TEXT, '
                "timestamp TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'complete', "
                'messages TEXT NOT NULL, idempotency_key TEXT)'
            )
            await connection.execute(
                f'INSERT INTO {prefix}_snapshots (run_id, step_index, timestamp, messages) VALUES ($1, $2, $3, $4)',
                'r1',
                'zero',
                datetime.now(UTC).isoformat(),
                '[]',
            )
        store = PostgresStepStore(pool, table=prefix, media_store=None)

        with pytest.raises(ValueError, match='snapshot row has wrong types'):
            await store.latest_snapshot(run_id='r1')


async def test_conversation_store_reads_a_long_history_in_order() -> None:
    """The recursive query reads a history of 1500 entries back in order."""
    async with live_tables() as (pool, prefix):
        store = PostgresConversationStore(pool, table=prefix, media_store=None)
        conversation = Conversation(messages=[ModelRequest(parts=[UserPromptPart(str(i))]) for i in range(1500)])

        await store.save(conversation)

        assert await store.load(conversation.conversation_id) == conversation


class _PausingConnection:
    """Delegates to `connection`, and stops after a statement that locks rows `FOR UPDATE` until `resume` is set."""

    def __init__(self, connection: PostgresConnection, locked: anyio.Event, resume: anyio.Event) -> None:
        self._connection = connection
        self._locked = locked
        self._resume = resume

    def transaction(self) -> AbstractAsyncContextManager[object]:
        return self._connection.transaction()

    async def execute(self, query: str, *args: object) -> object:
        return await self._connection.execute(query, *args)

    async def fetchval(self, query: str, *args: object) -> object:
        return await self._connection.fetchval(query, *args)

    async def fetchrow(self, query: str, *args: object) -> Sequence[object] | None:
        return await self._connection.fetchrow(query, *args)

    async def fetch(self, query: str, *args: object) -> Sequence[Sequence[object]]:
        rows = await self._connection.fetch(query, *args)
        if 'FOR UPDATE' in query:
            self._locked.set()
            await self._resume.wait()
        return rows


class _PausingPool:
    def __init__(self, pool: PostgresPool, locked: anyio.Event, resume: anyio.Event) -> None:
        self._pool = pool
        self._locked = locked
        self._resume = resume

    @asynccontextmanager
    async def acquire(self) -> AsyncGenerator[PostgresConnection, None]:
        async with self._pool.acquire() as connection:
            yield _PausingConnection(connection, self._locked, self._resume)


async def test_conversation_store_save_sharing_a_message_a_delete_is_releasing_keeps_it() -> None:
    """A save waits for a delete in another history that is releasing a message it shares, then stores it again."""
    async with live_tables() as (pool, prefix):
        store = PostgresConversationStore(pool, table=prefix, media_store=None)
        shared = ModelRequest(parts=[UserPromptPart('shared')])
        deleted = Conversation(messages=[shared])
        kept = Conversation(messages=_user_messages('kept'))
        await store.save(deleted)
        await store.save(kept)
        locked, resume = anyio.Event(), anyio.Event()
        deleting = PostgresConversationStore(_PausingPool(pool, locked, resume), table=prefix, media_store=None)

        async def save_waiting_for_the_delete() -> None:
            kept.messages.append(shared)
            await store.save(kept)

        async def save_is_waiting_on_a_lock() -> bool:
            async with pool.acquire() as connection:
                waiting = await connection.fetchval(
                    "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock' AND query LIKE $1",
                    f'%{prefix}_conv_%',
                )
            return waiting == 1

        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with anyio.create_task_group() as tg:
                tg.start_soon(deleting.delete, deleted.conversation_id)
                await locked.wait()
                tg.start_soon(save_waiting_for_the_delete)
                while not await save_is_waiting_on_a_lock():  # real-wait: polls Postgres for the save's lock wait
                    await anyio.sleep(0.01)
                resume.set()

        assert await store.load(kept.conversation_id) == kept


@pytest.mark.parametrize('isolation', ['repeatable read', 'serializable'])
async def test_conversation_store_concurrent_writers_on_a_pool_defaulting_to_a_stricter_isolation(
    isolation: str,
) -> None:
    """Each write sets `READ COMMITTED` itself, so a race ends in success or `ConversationConflict`, not a serialization error."""
    async with live_tables() as (_, prefix):
        driver_pool = await asyncpg.create_pool(  # pyright: ignore[reportUnknownMemberType]
            postgres_url(), min_size=1, max_size=4, server_settings={'default_transaction_isolation': isolation}
        )
        try:
            store = PostgresConversationStore(as_store_pool(driver_pool), table=prefix, media_store=None)
            conversation = Conversation(messages=_user_messages())
            await store.save(conversation)
            conversation_id = conversation.conversation_id

            async def save(text: str) -> None:
                loaded = await store.load(conversation_id)
                assert loaded is not None
                loaded.messages.extend(_user_messages(text))
                try:
                    await store.save(loaded)
                except ConversationConflict:
                    pass

            for round_ in range(5):
                async with anyio.create_task_group() as tg:
                    for i in range(4):
                        tg.start_soon(save, f'{round_}-{i}')
                        tg.start_soon(partial(store.update, conversation_id, title=f'{round_}-{i}'))

            async with anyio.create_task_group() as tg:
                for _ in range(4):
                    tg.start_soon(store.delete, conversation_id)

            assert await store.load(conversation_id) is None
        finally:
            await driver_pool.close()


async def test_conversation_store_shares_a_prefix_with_the_step_store() -> None:
    """Deleting a conversation doesn't touch the step store's messages under the same prefix."""
    async with live_tables() as (pool, prefix):
        steps = PostgresStepStore(pool, table=prefix, media_store=None)
        conversations = PostgresConversationStore(pool, table=prefix, media_store=None)
        snapshot = ContinuableSnapshot(run_id='r1', step_index=0, messages=_user_messages('shared'))
        await steps.save_snapshot(snapshot)
        conversation = Conversation(messages=_user_messages('shared'))
        await conversations.save(conversation)

        await conversations.delete(conversation.conversation_id)

        assert await steps.latest_snapshot(run_id='r1') == snapshot


async def test_conversation_store_a_role_without_create_uses_existing_tables() -> None:
    """Postgres checks `CREATE` on the schema before `IF NOT EXISTS`, so the store skips DDL when the tables exist."""
    async with live_tables() as (pool, prefix):
        await PostgresConversationStore(pool, table=prefix, media_store=None).load('setup')
        tables = [f'{prefix}_conv_{name}' for name in ('messages', 'entries', 'records', 'branches')]
        async with _writer_pool(pool, prefix, *tables) as writer_pool:
            store = PostgresConversationStore(writer_pool, table=prefix, media_store=None)
            conversation = Conversation(messages=_user_messages())
            await store.save(conversation)
            assert await store.load(conversation.conversation_id) == conversation


class _RollBack(Exception):
    """Raised inside a transaction block to roll it back."""


def _image_messages(text: str) -> list[ModelMessage]:
    """A prompt with an image past the threshold the tests below externalize at."""
    return [ModelRequest(parts=[UserPromptPart([text, BinaryImage(data=text.encode() * 64, media_type='image/png')])])]


async def test_conversation_store_on_a_caller_connection_commits_and_rolls_back_with_its_transaction() -> None:
    """A save, the tables it creates and its media join the caller's transaction, and are created again after a rollback."""
    async with live_tables() as (pool, prefix), pool.acquire() as connection:
        store = PostgresConversationStore(connection=connection, table=prefix, media_threshold_bytes=64)
        rolled_back = Conversation(messages=_image_messages('rolled back'))
        with pytest.raises(_RollBack):
            async with connection.transaction():
                await store.save(rolled_back)
                assert await store.load(rolled_back.conversation_id) == rolled_back
                raise _RollBack
        assert not await table_exists(pool, f'{prefix}_conv_records')
        assert not await table_exists(pool, f'{prefix}_media')

        committed = Conversation(messages=_image_messages('committed'))
        async with connection.transaction():
            await store.save(committed)
            assert not await table_exists(pool, f'{prefix}_conv_records')

        on_the_pool = PostgresConversationStore(pool, table=prefix)
        assert await on_the_pool.load(committed.conversation_id) == committed
        assert await on_the_pool.load(rolled_back.conversation_id) is None
        assert await count_rows(pool, f'{prefix}_media') == 1


async def test_conversation_store_a_failed_save_leaves_the_caller_transaction_usable() -> None:
    """A save runs in a savepoint, so a conflict or a server error undoes only its own writes."""
    async with live_tables() as (pool, prefix), pool.acquire() as connection:
        store = PostgresConversationStore(connection=connection, table=prefix, media_store=None)
        conversation = Conversation(messages=_user_messages('one'))
        [stored] = await store.save(conversation)
        stale = await store.load(conversation.conversation_id)
        assert stale is not None
        stale.messages.extend(_user_messages('lost'))
        other = Conversation(messages=_user_messages('other'))

        async with connection.transaction():
            conversation.messages.extend(_user_messages('two'))
            await store.save(conversation)
            with pytest.raises(ConversationConflict):
                await store.save(stale)
            with pytest.raises(asyncpg.UniqueViolationError):
                # The entry is stored already, so the server refuses the insert and aborts the savepoint.
                await store.write_record(
                    ConversationRecord(conversation_id='duplicate', head_id=stored.id),
                    new_entries=[stored],
                    expected_revision=None,
                )
            await store.save(other)

        on_the_pool = PostgresConversationStore(pool, table=prefix, media_store=None)
        assert await on_the_pool.load(conversation.conversation_id) == conversation
        assert await on_the_pool.load(other.conversation_id) == other
        assert await on_the_pool.load('duplicate') is None
        assert await count_rows(pool, f'{prefix}_conv_entries') == 3


async def test_conversation_store_writes_in_a_serializable_caller_transaction() -> None:
    """On a `connection=`, writes keep the caller's isolation level: a savepoint can't change it."""
    async with live_tables() as (pool, prefix), pool.acquire() as connection:
        store = PostgresConversationStore(connection=connection, table=prefix, media_store=None)
        conversation = Conversation(messages=_user_messages('one'))
        async with connection.transaction(isolation='serializable'):  # pyright: ignore[reportCallIssue]
            await store.save(conversation)
            await store.update(conversation.conversation_id, title='renamed')
            await store.delete(conversation.conversation_id)
        assert await store.load(conversation.conversation_id) is None


async def test_conversation_store_concurrent_calls_on_a_caller_connection_take_turns() -> None:
    """Asyncpg refuses a second statement on a connection that is running one, so the store's calls queue."""
    async with live_tables() as (pool, prefix), pool.acquire() as connection:
        store = PostgresConversationStore(connection=connection, table=prefix, media_threshold_bytes=64)
        conversations = [Conversation(messages=_image_messages(str(i))) for i in range(10)]

        async with anyio.create_task_group() as tg:
            for conversation in conversations:
                tg.start_soon(store.save, conversation)
                tg.start_soon(store.load, conversation.conversation_id)

        assert [await store.load(c.conversation_id) for c in conversations] == conversations
