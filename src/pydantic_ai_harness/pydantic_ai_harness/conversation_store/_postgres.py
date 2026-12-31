"""PostgreSQL-backed `ConversationStore`."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime

import anyio
import anyio.to_thread
from pydantic import ValidationError

from pydantic_ai.conversation_store import (
    ConversationConflict,
    ConversationDetails,
    ConversationEntry,
    ConversationRecord,
    ConversationStore,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai_harness._conversation_search_index import (
    MAX_INDEX_CANDIDATES,
    IndexedConversationStore,
    IndexedEntryCandidate,
    IndexedSearchBackend,
    IndexedSearchResult,
    MatchingStateRow,
    StateMetadataRow,
    idf_weights,
    merge_state_into_search_result,
    postgres_or_tsquery,
    resolve_matching_state_rows,
)
from pydantic_ai_harness.conversation_store._codec import (
    detail_columns,
    dump_metadata,
    dump_record,
    keyed_entry_messages,
    load_message,
    load_record,
    missing_entries_error,
    redact_entries_for_indexing,
    serialize_entry_messages,
)
from pydantic_ai_harness.conversation_store._search_index import (
    IndexedEntryRow,
    IndexedStateRow,
    index_entries,
    search_index_version,
)
from pydantic_ai_harness.media import MediaStore, PostgresConnection, PostgresMediaStore, PostgresPool
from pydantic_ai_harness.step_persistence._postgres import (
    _MESSAGES_PER_INSERT,  # pyright: ignore[reportPrivateUsage]
    _TABLE_RE,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai_harness.step_persistence._store import (
    _DEFAULT_MEDIA_THRESHOLD_BYTES,  # pyright: ignore[reportPrivateUsage]
    _AutoMedia,  # pyright: ignore[reportPrivateUsage]
)

_logger = logging.getLogger(__name__)
_FOREIGN_KEY_VIOLATION = '23503'
_SEARCH_ROWS_PER_INSERT = 200
_REINDEX_BATCH = 200


class PostgresConversationStore(ConversationStore, IndexedConversationStore):
    """A [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore] in PostgreSQL.

    Pass either `pool` (a caller-owned asyncpg-compatible pool, like `PostgresStepStore` takes; a
    connection is acquired per call) or `connection=` (a caller-owned asyncpg-compatible connection).
    The store closes neither. `table` is a prefix for the store's tables, created on first use, and
    defaults to the step store's, so the two can share one prefix:

    - `{table}_conv_records(conversation_id PK, revision, head_id, scope, updated_at, record, title, metadata)`:
      `title` and `metadata` are kept apart from the `record` JSON, so a save leaves them as they are.
    - `{table}_conv_entries(id PK, parent_id, kind, sha256, root_id)`: `root_id` is the first entry of the
      entry's history, whose writes take turns on an advisory lock.
    - `{table}_conv_messages(sha256 PK, message)`: each message's JSON once, however many entries hold it.
    - `{table}_conv_branches(conversation_id, entry_id)`: the last entry of each branch a record lists.
    - With `search_index=True`, `{table}_conv_entry_search(entry_id PK REFERENCES {table}_conv_entries ON DELETE CASCADE, ...)`
      and `{table}_conv_entry_state(entry_id REFERENCES {table}_conv_entries ON DELETE CASCADE, ordinal, ...)`,
      each with a `GIN (tsv)` index (plus a `(state_kind, state_key)` index on `{table}_conv_entry_state`),
      maintained on every `save()` and cleaned up automatically by `ON DELETE CASCADE` on `delete()`.

    Binary and text parts at or above `media_threshold_bytes` (default 64 KiB) are externalized to
    `media_store`, by default a `PostgresMediaStore` on the same pool or connection with the table
    `{table}_media`, which the step store shares too: media is keyed by content.

    A save writes its new entries and the record in one transaction. Deleting a conversation also
    deletes the entries and messages no other conversation's history or branch uses; externalized
    media stays. A save, branch or fork that continues from an entry a concurrent delete
    is removing raises `ConversationConflict`; a message the delete is removing is written again.

    On a pool, each write sets `READ COMMITTED` itself: its revision checks re-read a row a concurrent
    write changed, which a stricter pool default would refuse with a serialization error instead.
    On a `connection=`, the caller's transaction sets the isolation level.

    On a `connection=`, every call runs in the transaction the caller has open, if any, so what the
    store writes is committed or rolled back with the caller's own writes. A save or delete runs in a
    savepoint, so a `ConversationConflict` undoes its writes to the conversation tables and the transaction
    stays usable; media it externalized stays, as on a pool.
    This store's calls take turns on the connection, as it runs one statement at a time; the caller must
    not use it, directly or through another store, while one is running. The locks a call takes are held
    until the caller's transaction ends: the ones on the histories a save or delete touches, and on first
    use the one that creates the tables.
    """

    def __init__(
        self,
        pool: PostgresPool | None = None,
        *,
        connection: PostgresConnection | None = None,
        table: str = 'step_persistence',
        media_store: MediaStore | None | _AutoMedia = 'auto',
        media_threshold_bytes: int = _DEFAULT_MEDIA_THRESHOLD_BYTES,
        search_index: bool = False,
    ) -> None:
        if (pool is None) == (connection is None):
            raise ValueError('provide exactly one of `pool` or `connection=`')
        if not _TABLE_RE.fullmatch(table):
            raise ValueError(f'invalid table name: {table!r}')
        media_store_type = PostgresMediaStore
        if pool is None:
            assert connection is not None
            pool = _CallerConnection(connection)
            media_store_type = _CallerConnectionMediaStore
        self._on_caller_connection = connection is not None
        self._pool = pool
        self._table = table
        self._records = f'{table}_conv_records'
        self._entries = f'{table}_conv_entries'
        self._messages = f'{table}_conv_messages'
        self._branches = f'{table}_conv_branches'
        self._search_entries = f'{table}_conv_entry_search'
        self._search_state = f'{table}_conv_entry_state'
        self._search_index = search_index
        if media_store == 'auto':
            media_store = media_store_type(pool, table=f'{table}_media')
        self._media_store: MediaStore | None = media_store
        self._media_threshold_bytes = media_threshold_bytes
        self._schema_ready = False
        self._schema_lock = anyio.Lock()

    def _indexed_search_backend(self) -> IndexedSearchBackend | None:
        if not self._search_index:
            return None
        return _PostgresSearchBackend(
            ensure_schema=self._ensure_schema,
            read_snapshot=self._read_snapshot,
            pool=self._pool,
            records=self._records,
            entries=self._entries,
            search_entries=self._search_entries,
            search_state=self._search_state,
        )

    async def _ensure_schema(self) -> None:
        """Create the tables once, unless they all exist, so a role without `CREATE` on the schema can use them."""
        if self._schema_ready:
            return
        async with self._schema_lock:
            if self._schema_ready:
                return
            tables = (
                self._messages,
                self._entries,
                self._records,
                self._branches,
                *((self._search_entries, self._search_state) if self._search_index else ()),
            )
            async with self._pool.acquire() as connection:
                exists = ' AND '.join(f'to_regclass(${i}) IS NOT NULL' for i in range(1, len(tables) + 1))
                if await connection.fetchval(f'SELECT {exists}', *tables):
                    # Tables created in a caller's open transaction are gone if it rolls back, and nothing
                    # tells the store whether the ones it found are committed, so it looks on every call.
                    self._schema_ready = not self._on_caller_connection
                    return
            async with self._pool.acquire() as connection, connection.transaction():
                # `CREATE TABLE IF NOT EXISTS` is not race-free in Postgres: concurrent
                # callers can collide on `pg_type`'s unique index.
                await connection.fetchval('SELECT pg_advisory_xact_lock(hashtext($1))', self._table)
                await connection.execute(
                    f'CREATE TABLE IF NOT EXISTS {self._messages} (sha256 TEXT PRIMARY KEY, message TEXT NOT NULL)'
                )
                await connection.execute(
                    f'CREATE TABLE IF NOT EXISTS {self._entries} ('
                    'id TEXT PRIMARY KEY, '
                    f'parent_id TEXT REFERENCES {self._entries} (id), '
                    'kind TEXT NOT NULL, '
                    f'sha256 TEXT NOT NULL REFERENCES {self._messages} (sha256), '
                    'root_id TEXT NOT NULL)'
                )
                await connection.execute(
                    f'CREATE INDEX IF NOT EXISTS {self._entries}_parent ON {self._entries} (parent_id)'
                )
                await connection.execute(
                    f'CREATE INDEX IF NOT EXISTS {self._entries}_sha256 ON {self._entries} (sha256)'
                )
                await connection.execute(
                    f'CREATE TABLE IF NOT EXISTS {self._records} ('
                    'conversation_id TEXT PRIMARY KEY, '
                    'revision TEXT NOT NULL, '
                    f'head_id TEXT REFERENCES {self._entries} (id), '
                    'scope TEXT, '
                    'updated_at TIMESTAMPTZ NOT NULL, '
                    'record TEXT NOT NULL, '
                    'title TEXT, '
                    'metadata TEXT)'
                )
                await connection.execute(
                    f'CREATE INDEX IF NOT EXISTS {self._records}_head ON {self._records} (head_id)'
                )
                await connection.execute(
                    f'CREATE INDEX IF NOT EXISTS {self._records}_scope ON {self._records} (scope, updated_at DESC)'
                )
                await connection.execute(
                    f'CREATE INDEX IF NOT EXISTS {self._records}_updated_at ON {self._records} (updated_at DESC)'
                )
                await connection.execute(
                    f'CREATE TABLE IF NOT EXISTS {self._branches} ('
                    'conversation_id TEXT NOT NULL, '
                    f'entry_id TEXT NOT NULL REFERENCES {self._entries} (id), '
                    'PRIMARY KEY (conversation_id, entry_id))'
                )
                await connection.execute(
                    f'CREATE INDEX IF NOT EXISTS {self._branches}_entry ON {self._branches} (entry_id)'
                )
                if self._search_index:
                    await connection.execute(
                        f'CREATE TABLE IF NOT EXISTS {self._search_entries} ('
                        f'entry_id TEXT PRIMARY KEY REFERENCES {self._entries} (id) ON DELETE CASCADE, '
                        'created_at TIMESTAMPTZ, '
                        'run_id TEXT, '
                        'doc_len INTEGER NOT NULL, '
                        'tokens TEXT NOT NULL, '
                        'tsv TSVECTOR NOT NULL, '
                        'version TEXT NOT NULL)'
                    )
                    await connection.execute(
                        f'CREATE INDEX IF NOT EXISTS {self._search_entries}_tsv '
                        f'ON {self._search_entries} USING GIN (tsv)'
                    )
                    await connection.execute(
                        f'CREATE TABLE IF NOT EXISTS {self._search_state} ('
                        f'entry_id TEXT NOT NULL REFERENCES {self._entries} (id) ON DELETE CASCADE, '
                        'ordinal INTEGER NOT NULL, '
                        'record_id TEXT NOT NULL, '
                        'state_kind TEXT NOT NULL, '
                        'state_key TEXT NOT NULL, '
                        'on_change TEXT NOT NULL, '
                        'withdrawn BOOLEAN NOT NULL, '
                        'doc_len INTEGER NOT NULL, '
                        'tokens TEXT NOT NULL, '
                        'tsv TSVECTOR NOT NULL, '
                        'PRIMARY KEY (entry_id, ordinal))'
                    )
                    await connection.execute(
                        f'CREATE INDEX IF NOT EXISTS {self._search_state}_tsv ON {self._search_state} USING GIN (tsv)'
                    )
                    await connection.execute(
                        f'CREATE INDEX IF NOT EXISTS {self._search_state}_key '
                        f'ON {self._search_state} (state_kind, state_key)'
                    )
            self._schema_ready = not self._on_caller_connection

    async def read_record(self, conversation_id: str) -> ConversationRecord | None:
        await self._ensure_schema()
        async with self._pool.acquire() as connection:
            row = await connection.fetchrow(
                f'SELECT record, title, metadata FROM {self._records} WHERE conversation_id = $1', conversation_id
            )
        return load_record(*row) if row is not None else None

    async def read_records(self, *, scope: str | None = None, limit: int | None = None) -> Sequence[ConversationRecord]:
        await self._ensure_schema()
        async with self._pool.acquire() as connection:
            query = f'SELECT record, title, metadata FROM {self._records}'
            args: list[object] = []
            if scope is not None:
                args.append(scope)
                query += f' WHERE scope = ${len(args)}'
            query += ' ORDER BY updated_at DESC'
            if limit is not None:
                args.append(limit)
                query += f' LIMIT ${len(args)}'
            rows = await connection.fetch(query, *args)
        return [load_record(*row) for row in rows]

    @asynccontextmanager
    async def _write_transaction(self) -> AsyncGenerator[PostgresConnection]:
        async with self._pool.acquire() as connection, connection.transaction():
            if not self._on_caller_connection:
                await connection.execute('SET TRANSACTION ISOLATION LEVEL READ COMMITTED')
            yield connection

    @asynccontextmanager
    async def _read_snapshot(self) -> AsyncGenerator[PostgresConnection]:
        async with self._pool.acquire() as connection:
            if self._on_caller_connection:
                yield connection
                return
            async with connection.transaction():
                await connection.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
                yield connection

    async def write_record(
        self,
        record: ConversationRecord,
        *,
        new_entries: Sequence[ConversationEntry] = (),
        expected_revision: str | None,
    ) -> None:
        await self._ensure_schema()
        # Serialize first so `Field(exclude=True)` fields are omitted before indexing, and index before
        # `keyed_entry_messages` externalizes large text parts to `media_store`.
        serialized = (
            await anyio.to_thread.run_sync(serialize_entry_messages, new_entries)
            if self._search_index and new_entries
            else None
        )
        indexed = (
            await anyio.to_thread.run_sync(_index_serialized, new_entries, serialized) if serialized is not None else ()
        )
        messages = await keyed_entry_messages(
            new_entries,
            media_store=self._media_store,
            threshold_bytes=self._media_threshold_bytes,
            serialized=serialized,
        )
        try:
            async with self._write_transaction() as connection:
                await self._write_record(connection, record, new_entries, messages, indexed, expected_revision)
        except Exception as error:
            # A concurrent delete released an entry this save points at: its parent, or a fork's head.
            if getattr(error, 'sqlstate', None) == _FOREIGN_KEY_VIOLATION:
                raise ConversationConflict(record.conversation_id) from error
            raise

    async def _write_record(
        self,
        connection: PostgresConnection,
        record: ConversationRecord,
        new_entries: Sequence[ConversationEntry],
        messages: list[tuple[str, str]],
        indexed: Sequence[IndexedEntryRow],
        expected_revision: str | None,
    ) -> None:
        new_ids = {entry.id for entry in new_entries}
        # The stored entries this write points at: where the new ones continue from, a fork's head and the branches.
        referenced = {
            entry_id
            for entry_id in (*(entry.parent_id for entry in new_entries), record.head_id, *record.branches)
            if entry_id is not None and entry_id not in new_ids
        }
        roots = await self._roots(connection, referenced)
        if referenced - roots.keys():
            # A concurrent delete released one of them.
            raise ConversationConflict(record.conversation_id)
        await self._lock_histories(connection, set(roots.values()))
        await self._insert_messages(connection, dict(messages))
        entries: list[tuple[str, str | None, str, str, str]] = []
        for entry, (sha256, _) in zip(new_entries, messages, strict=True):
            roots[entry.id] = entry.id if entry.parent_id is None else roots[entry.parent_id]
            entries.append((entry.id, entry.parent_id, entry.kind, sha256, roots[entry.id]))
        for start in range(0, len(entries), _MESSAGES_PER_INSERT):
            batch = entries[start : start + _MESSAGES_PER_INSERT]
            values = ', '.join('(' + ', '.join(f'${5 * i + j}' for j in range(1, 6)) + ')' for i in range(len(batch)))
            await connection.execute(
                f'INSERT INTO {self._entries} (id, parent_id, kind, sha256, root_id) VALUES {values}',
                *(value for row in batch for value in row),
            )
        await self._insert_search_entries(connection, indexed)
        text = dump_record(record)
        if expected_revision is None:
            written = await connection.fetchval(
                f'INSERT INTO {self._records} '
                '(conversation_id, revision, head_id, scope, updated_at, record, title, metadata) '
                'VALUES ($1, $2, $3, $4, $5, $6, $7, $8) ON CONFLICT (conversation_id) DO NOTHING '
                'RETURNING conversation_id',
                record.conversation_id,
                record.revision,
                record.head_id,
                record.scope,
                record.updated_at,
                text,
                record.title,
                dump_metadata(record.metadata),
            )
        else:
            written = await connection.fetchval(
                f'UPDATE {self._records} SET revision = $2, head_id = $3, scope = $4, updated_at = $5, record = $6 '
                'WHERE conversation_id = $1 AND revision = $7 RETURNING conversation_id',
                record.conversation_id,
                record.revision,
                record.head_id,
                record.scope,
                record.updated_at,
                text,
                expected_revision,
            )
        if written is None:
            # Raising rolls back the transaction, so the entries above go with it.
            raise ConversationConflict(record.conversation_id)
        await connection.execute(f'DELETE FROM {self._branches} WHERE conversation_id = $1', record.conversation_id)
        for entry_id in record.branches:
            await connection.execute(
                f'INSERT INTO {self._branches} (conversation_id, entry_id) VALUES ($1, $2)',
                record.conversation_id,
                entry_id,
            )

    async def _insert_messages(self, connection: PostgresConnection, messages: dict[str, str]) -> None:
        """Insert the messages `{table}_conv_messages` lacks, and lock every one of them until the save commits.

        A delete in another history may be releasing a message this save shares, and only locks it to delete it.
        Upserting takes the row lock whether the message was stored already or not, so the delete either waits for
        this save, and then sees its entry, or finishes first, and the insert stores the message again. Both lock in
        key order, so they can't deadlock.
        """
        rows = sorted(messages.items())
        for start in range(0, len(rows), _MESSAGES_PER_INSERT):
            batch = rows[start : start + _MESSAGES_PER_INSERT]
            values = ', '.join(f'(${2 * i + 1}, ${2 * i + 2})' for i in range(len(batch)))
            await connection.execute(
                f'INSERT INTO {self._messages} (sha256, message) VALUES {values} '
                'ON CONFLICT (sha256) DO UPDATE SET sha256 = EXCLUDED.sha256',
                *(value for row in batch for value in row),
            )

    async def write_details(
        self,
        conversation_id: str,
        details: ConversationDetails,
        *,
        expected_revision: str,
        expected: ConversationDetails | None = None,
    ) -> ConversationRecord:
        columns = detail_columns(details)
        checks = detail_columns(expected or {})
        sets = ', '.join(f'{column} = ${i}' for i, column in enumerate(columns, start=3))
        conditions = ''.join(
            f' AND {column} IS NOT DISTINCT FROM ${i}' for i, column in enumerate(checks, start=len(columns) + 3)
        )
        await self._ensure_schema()
        async with self._write_transaction() as connection:
            row = await connection.fetchrow(
                f'UPDATE {self._records} SET {sets} WHERE conversation_id = $1 AND revision = $2{conditions} '
                'RETURNING record, title, metadata',
                conversation_id,
                expected_revision,
                *columns.values(),
                *checks.values(),
            )
        if row is None:
            raise ConversationConflict(conversation_id)
        return load_record(*row)

    async def delete_record(self, conversation_id: str, *, expected_revision: str) -> None:
        await self._ensure_schema()
        async with self._write_transaction() as connection:
            row = await connection.fetchrow(
                f'SELECT head_id FROM {self._records} WHERE conversation_id = $1 AND revision = $2',
                conversation_id,
                expected_revision,
            )
            if row is None:
                raise ConversationConflict(conversation_id)
            branches = await connection.fetch(
                f'SELECT entry_id FROM {self._branches} WHERE conversation_id = $1', conversation_id
            )
            tips = [str(entry_id) for (entry_id,) in (row, *branches) if entry_id is not None]
            await self._lock_histories(connection, set((await self._roots(connection, set(tips))).values()))
            deleted = await connection.fetchval(
                f'DELETE FROM {self._records} WHERE conversation_id = $1 AND revision = $2 RETURNING conversation_id',
                conversation_id,
                expected_revision,
            )
            if deleted is None:
                # Saved or deleted since it was read above.
                raise ConversationConflict(conversation_id)
            await connection.execute(f'DELETE FROM {self._branches} WHERE conversation_id = $1', conversation_id)
            released: set[str] = set()
            for entry_id in tips:
                released.update(await self._release(connection, entry_id))
            await self._release_messages(connection, sorted(released))

    async def _roots(self, connection: PostgresConnection, entry_ids: set[str]) -> dict[str, str]:
        """The `root_id` of each of these entries that's stored."""
        if not entry_ids:
            return {}
        rows = await connection.fetch(
            f'SELECT id, root_id FROM {self._entries} WHERE id = ANY($1::text[])', sorted(entry_ids)
        )
        return {str(entry_id): str(root_id) for entry_id, root_id in rows}

    async def _lock_histories(self, connection: PostgresConnection, root_ids: set[str]) -> None:
        """Wait for, then hold until the transaction ends, every other write to the histories starting at these entries.

        Conversations that share a history (a fork and what it was forked from) share its first entry, so
        saves, forks and deletes touching one history take turns, and a delete can't release what a
        concurrent write is pointing at. Locks are taken in order, so two writes can't deadlock.
        """
        for root_id in sorted(root_ids):
            await connection.fetchval('SELECT pg_advisory_xact_lock(hashtext($1))', f'{self._entries}:{root_id}')

    async def _release(self, connection: PostgresConnection, entry_id: str) -> list[str]:
        """Delete `entry_id` and its ancestors, up to the first one another record's history or branch still reaches.

        That's a record's head, the last entry of a branch a record lists, or an entry with another child.
        Returns the SHA-256s of the messages the deleted entries held.
        """
        unused = (
            f'NOT EXISTS (SELECT 1 FROM {self._records} r WHERE r.head_id = e.id) '
            f'AND NOT EXISTS (SELECT 1 FROM {self._branches} b WHERE b.entry_id = e.id)'
        )
        rows = await connection.fetch(
            'WITH RECURSIVE doomed (id, parent_id) AS ('
            f'SELECT e.id, e.parent_id FROM {self._entries} e WHERE e.id = $1 AND {unused} '
            f'AND NOT EXISTS (SELECT 1 FROM {self._entries} c WHERE c.parent_id = e.id) '
            'UNION ALL '
            f'SELECT e.id, e.parent_id FROM {self._entries} e JOIN doomed d ON e.id = d.parent_id WHERE {unused} '
            f'AND (SELECT count(*) FROM {self._entries} c WHERE c.parent_id = e.id) = 1) '
            f'DELETE FROM {self._entries} WHERE id IN (SELECT id FROM doomed) RETURNING sha256',
            entry_id,
        )
        return [str(sha256) for (sha256,) in rows]

    async def _release_messages(self, connection: PostgresConnection, sha256s: list[str]) -> None:
        """Delete the messages among these that no entry holds any more.

        Messages are shared across histories, so another history's save may be pointing an entry at one of
        them right now. Locking them first makes this wait for that save, and then see its entry.
        """
        if not sha256s:
            return
        await connection.fetch(
            f'SELECT sha256 FROM {self._messages} WHERE sha256 = ANY($1::text[]) ORDER BY sha256 FOR UPDATE', sha256s
        )
        await connection.execute(
            f'DELETE FROM {self._messages} AS m WHERE m.sha256 = ANY($1::text[]) '
            f'AND NOT EXISTS (SELECT 1 FROM {self._entries} e WHERE e.sha256 = m.sha256)',
            sha256s,
        )

    async def read_entry(self, entry_id: str) -> ConversationEntry:
        await self._ensure_schema()
        async with self._pool.acquire() as connection:
            row = await connection.fetchrow(
                f'SELECT e.parent_id, m.message FROM {self._entries} e '
                f'JOIN {self._messages} m ON m.sha256 = e.sha256 WHERE e.id = $1',
                entry_id,
            )
        if row is None:
            raise KeyError(entry_id)
        parent_id, message = row
        return ConversationEntry(
            id=entry_id,
            parent_id=None if parent_id is None else str(parent_id),
            message=await load_message(str(message), media_store=self._media_store),
        )

    async def read_history(self, head_id: str | None, *, limit: int | None = None) -> list[ConversationEntry]:
        """The entries from the first one up to `head_id`, in order, or only the last `limit` of them.

        Read in one query.
        """
        if head_id is None or limit == 0:
            return []
        await self._ensure_schema()
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(
                'WITH RECURSIVE chain (id, parent_id, sha256, depth) AS ('
                f'SELECT id, parent_id, sha256, 0 FROM {self._entries} WHERE id = $1 '
                'UNION ALL '
                'SELECT e.id, e.parent_id, e.sha256, chain.depth + 1 '
                f'FROM {self._entries} e JOIN chain ON e.id = chain.parent_id '
                'WHERE $2 < 0 OR chain.depth + 1 < $2) '
                'SELECT chain.id, chain.parent_id, m.message '
                f'FROM chain LEFT JOIN {self._messages} m ON m.sha256 = chain.sha256 '
                'ORDER BY chain.depth DESC',
                head_id,
                -1 if limit is None else limit,
            )
        if not rows or (rows[0][1] is not None and (limit is None or len(rows) < limit)):
            raise missing_entries_error(head_id)
        entries: list[ConversationEntry] = []
        for entry_id, parent_id, message in rows:
            if message is None:
                raise missing_entries_error(head_id)
            entries.append(
                ConversationEntry(
                    id=str(entry_id),
                    parent_id=None if parent_id is None else str(parent_id),
                    message=await load_message(str(message), media_store=self._media_store),
                )
            )
        return entries

    async def _insert_search_entries(self, connection: PostgresConnection, indexed: Sequence[IndexedEntryRow]) -> None:
        for start in range(0, len(indexed), _SEARCH_ROWS_PER_INSERT):
            batch = indexed[start : start + _SEARCH_ROWS_PER_INSERT]
            values = ', '.join(
                f'(${7 * i + 1}, ${7 * i + 2}, ${7 * i + 3}, ${7 * i + 4}, ${7 * i + 5}, '
                f'array_to_tsvector(${7 * i + 6}::text[]), ${7 * i + 7})'
                for i in range(len(batch))
            )
            args: list[object] = []
            for item in batch:
                args.extend(
                    (
                        item.entry_id,
                        item.created_at,
                        item.run_id,
                        item.doc_len,
                        item.tokens,
                        item.unique_tokens,
                        search_index_version(),
                    )
                )
            await connection.execute(
                f'INSERT INTO {self._search_entries} '
                '(entry_id, created_at, run_id, doc_len, tokens, tsv, version) '
                f'VALUES {values} ON CONFLICT (entry_id) DO UPDATE SET '
                'created_at = EXCLUDED.created_at, run_id = EXCLUDED.run_id, '
                'doc_len = EXCLUDED.doc_len, tokens = EXCLUDED.tokens, '
                'tsv = EXCLUDED.tsv, version = EXCLUDED.version',
                *args,
            )
            await self._insert_search_states(connection, [stmt for item in batch for stmt in item.statements])

    async def _insert_search_states(
        self, connection: PostgresConnection, statements: Sequence[IndexedStateRow]
    ) -> None:
        if not statements:
            return
        for start in range(0, len(statements), _SEARCH_ROWS_PER_INSERT):
            batch = statements[start : start + _SEARCH_ROWS_PER_INSERT]
            values = ', '.join(
                f'(${10 * i + 1}, ${10 * i + 2}, ${10 * i + 3}, ${10 * i + 4}, ${10 * i + 5}, '
                f'${10 * i + 6}, ${10 * i + 7}, ${10 * i + 8}, ${10 * i + 9}, array_to_tsvector(${10 * i + 10}::text[]))'
                for i in range(len(batch))
            )
            args: list[object] = []
            for stmt in batch:
                args.extend(
                    (
                        stmt.entry_id,
                        stmt.ordinal,
                        stmt.record_id,
                        stmt.state_kind,
                        stmt.state_key,
                        stmt.on_change,
                        stmt.withdrawn,
                        stmt.doc_len,
                        stmt.tokens,
                        stmt.unique_tokens,
                    )
                )
            await connection.execute(
                f'INSERT INTO {self._search_state} '
                '(entry_id, ordinal, record_id, state_kind, state_key, on_change, withdrawn, doc_len, tokens, tsv) '
                f'VALUES {values} ON CONFLICT (entry_id, ordinal) DO UPDATE SET '
                'record_id = EXCLUDED.record_id, state_kind = EXCLUDED.state_kind, '
                'state_key = EXCLUDED.state_key, on_change = EXCLUDED.on_change, '
                'withdrawn = EXCLUDED.withdrawn, doc_len = EXCLUDED.doc_len, '
                'tokens = EXCLUDED.tokens, tsv = EXCLUDED.tsv',
                *args,
            )

    async def reindex_search(self) -> int:
        """Backfill or refresh search-index rows for stored entries missing from the current index version.

        Entries currently locked by a concurrent writer or delete are skipped (`FOR KEY SHARE SKIP LOCKED`), so if
        another transaction rolls back a delete during backfill, a follow-up call indexes any remaining rows.
        """
        if not self._search_index:
            raise UserError('`reindex_search()` requires `PostgresConversationStore(search_index=True)`.')
        await self._ensure_schema()
        indexed = 0
        unreadable = 0
        after_id: str | None = None
        while True:
            batch = await self._fetch_unindexed_batch(after_id)
            if not batch:
                if unreadable:
                    _logger.warning(
                        'Indexed %d unreadable entries as empty during search reindex; they will not match searches.',
                        unreadable,
                    )
                return indexed
            after_id = str(batch[-1][0])
            entries, unreadable_rows = await self._load_reindex_entries(batch)
            unreadable += len(unreadable_rows)
            rows = await anyio.to_thread.run_sync(index_entries, entries)
            rows.extend(unreadable_rows)
            indexed += await self._upsert_reindexed_rows(rows)

    async def _fetch_unindexed_batch(self, after_id: str | None) -> Sequence[Sequence[object]]:
        async with self._pool.acquire() as connection:
            if after_id is None:
                return await connection.fetch(
                    f'SELECT e.id, e.parent_id, m.message FROM {self._entries} e '
                    f'JOIN {self._messages} m ON m.sha256 = e.sha256 '
                    f'LEFT JOIN {self._search_entries} s ON s.entry_id = e.id '
                    'WHERE s.entry_id IS NULL OR s.version != $1 '
                    'ORDER BY e.id LIMIT $2',
                    search_index_version(),
                    _REINDEX_BATCH,
                )
            return await connection.fetch(
                f'SELECT e.id, e.parent_id, m.message FROM {self._entries} e '
                f'JOIN {self._messages} m ON m.sha256 = e.sha256 '
                f'LEFT JOIN {self._search_entries} s ON s.entry_id = e.id '
                'WHERE e.id > $1 AND (s.entry_id IS NULL OR s.version != $2) '
                'ORDER BY e.id LIMIT $3',
                after_id,
                search_index_version(),
                _REINDEX_BATCH,
            )

    async def _load_reindex_entries(
        self, batch: Sequence[Sequence[object]]
    ) -> tuple[list[ConversationEntry], list[IndexedEntryRow]]:
        entries: list[ConversationEntry] = []
        unreadable_rows: list[IndexedEntryRow] = []
        for entry_id, parent_id, raw_message in batch:
            try:
                message = await load_message(str(raw_message), media_store=self._media_store)
            except (ValueError, ValidationError, OSError) as error:
                _logger.warning(
                    'Indexing unreadable entry %s as empty during search reindex (%s).',
                    entry_id,
                    type(error).__name__,
                )
                unreadable_rows.append(
                    IndexedEntryRow(
                        entry_id=str(entry_id), created_at=None, run_id=None, doc_len=0, tokens='', unique_tokens=[]
                    )
                )
                continue
            entries.append(
                ConversationEntry(
                    id=str(entry_id),
                    parent_id=None if parent_id is None else str(parent_id),
                    message=message,
                )
            )
        return entries, unreadable_rows

    async def _upsert_reindexed_rows(self, rows: Sequence[IndexedEntryRow]) -> int:
        written = 0
        async with self._write_transaction() as connection:
            for item in rows:
                inserted = await connection.fetchval(
                    f'INSERT INTO {self._search_entries} '
                    '(entry_id, created_at, run_id, doc_len, tokens, tsv, version) '
                    'SELECT id, $2, $3, $4, $5, array_to_tsvector($6::text[]), $7 '
                    f'FROM {self._entries} WHERE id = $1 FOR KEY SHARE SKIP LOCKED '
                    'ON CONFLICT (entry_id) DO UPDATE SET '
                    'created_at = EXCLUDED.created_at, run_id = EXCLUDED.run_id, '
                    'doc_len = EXCLUDED.doc_len, tokens = EXCLUDED.tokens, '
                    'tsv = EXCLUDED.tsv, version = EXCLUDED.version '
                    'RETURNING entry_id',
                    item.entry_id,
                    item.created_at,
                    item.run_id,
                    item.doc_len,
                    item.tokens,
                    item.unique_tokens,
                    search_index_version(),
                )
                if inserted is not None:
                    await connection.execute(f'DELETE FROM {self._search_state} WHERE entry_id = $1', item.entry_id)
                    await self._insert_search_states(connection, item.statements)
                    written += 1
        return written


def _index_serialized(entries: Sequence[ConversationEntry], serialized: Sequence[object]) -> list[IndexedEntryRow]:
    return index_entries(redact_entries_for_indexing(entries, serialized))


class _PostgresSearchBackend:
    """`IndexedSearchBackend` for `PostgresConversationStore(search_index=True)`."""

    def __init__(
        self,
        *,
        ensure_schema: Callable[[], Awaitable[None]],
        read_snapshot: Callable[[], AbstractAsyncContextManager[PostgresConnection]],
        pool: PostgresPool,
        records: str,
        entries: str,
        search_entries: str,
        search_state: str,
    ) -> None:
        self._ensure_schema = ensure_schema
        self._read_snapshot = read_snapshot
        self._pool = pool
        self._records = records
        self._entries = entries
        self._search_entries = search_entries
        self._search_state = search_state

    def _record_filters(self, scope: str | None, conversation_id: str | None) -> tuple[str, list[object]]:
        conditions = ['head_id IS NOT NULL']
        args: list[object] = []
        if conversation_id is not None:
            args.append(conversation_id)
            conditions.append(f'conversation_id = ${len(args)}')
        if scope is not None:
            args.append(scope)
            conditions.append(f'scope = ${len(args)}')
        return ' AND '.join(conditions), args

    def _live_cte(self, scope: str | None, conversation_id: str | None) -> tuple[str, list[object]]:
        where_sql, args = self._record_filters(scope, conversation_id)
        sql = (
            'WITH RECURSIVE live (id) AS MATERIALIZED ('
            f'SELECT head_id FROM {self._records} WHERE {where_sql} '
            'UNION '
            f'SELECT e.parent_id FROM {self._entries} e JOIN live ON e.id = live.id '
            'WHERE e.parent_id IS NOT NULL)'
        )
        return sql, args

    async def query(
        self,
        query_terms: Sequence[str],
        *,
        scope: str | None,
        conversation_id: str | None,
        run_id: str | None,
        since: float | None = None,
        until: float | None = None,
    ) -> IndexedSearchResult:
        await self._ensure_schema()
        cte_sql, cte_args = self._live_cte(scope, conversation_id)
        if not query_terms:
            async with self._read_snapshot() as connection:
                indexed_live, total_live, searchable_live, sum_doc_len = await self._fetch_index_stats(
                    connection, cte_sql, cte_args, run_id, since, until
                )
            return IndexedSearchResult(
                candidates=[],
                indexed_live=indexed_live,
                total_live=total_live,
                searchable_live=searchable_live,
                sum_doc_len=sum_doc_len,
            )
        term_tsqueries = [postgres_or_tsquery((term,)) for term in query_terms] if len(query_terms) > 1 else []
        or_tsquery = postgres_or_tsquery(query_terms)
        async with self._read_snapshot() as connection:
            (
                indexed_live,
                total_live,
                searchable_live,
                sum_doc_len,
                has_state_match,
                term_dfs,
            ) = await self._fetch_stats_and_dfs(
                connection, cte_sql, cte_args, run_id, since, until, or_tsquery, term_tsqueries
            )
            if has_state_match:
                surviving_state, extra_searchable, extra_doc_len = await self._fetch_matching_state(
                    connection,
                    cte_sql,
                    cte_args,
                    or_tsquery,
                    scope=scope,
                    conversation_id=conversation_id,
                    run_id=run_id,
                    since=since,
                    until=until,
                )
            else:
                surviving_state, extra_searchable, extra_doc_len = {}, 0, 0
            searchable_live += extra_searchable
            sum_doc_len += extra_doc_len
            if searchable_live == 0:
                return IndexedSearchResult(
                    candidates=[],
                    indexed_live=indexed_live,
                    total_live=total_live,
                    searchable_live=searchable_live,
                    sum_doc_len=sum_doc_len,
                )
            weighted_terms = idf_weights(term_tsqueries, term_dfs, searchable_live)
            rows: Sequence[Sequence[object]] = (
                ()
                if term_tsqueries and not weighted_terms
                else await self._fetch_index_candidates(
                    connection, cte_sql, cte_args, or_tsquery, run_id, since, until, weighted_terms
                )
            )
        candidates, merged_term_dfs = await anyio.to_thread.run_sync(
            _merge_pg_search_result,
            rows,
            query_terms,
            term_dfs if term_tsqueries else None,
            surviving_state,
            searchable_live,
        )
        return IndexedSearchResult(
            candidates=candidates,
            indexed_live=indexed_live,
            total_live=total_live,
            searchable_live=searchable_live,
            sum_doc_len=sum_doc_len,
            term_dfs=merged_term_dfs,
        )

    async def _fetch_index_stats(
        self,
        connection: PostgresConnection,
        cte_sql: str,
        cte_args: Sequence[object],
        run_id: str | None,
        since: float | None,
        until: float | None,
    ) -> tuple[int, int | None, int, int]:
        args: list[object] = [*cte_args, search_index_version()]
        v_pos = len(args)
        entry_filter = _append_pg_entry_filters(args, run_id, since, until)
        stats_select = _pg_stats_select(v_pos, entry_filter)
        row = await connection.fetchrow(
            f'{cte_sql} SELECT {stats_select} FROM live LEFT JOIN {self._search_entries} s ON s.entry_id = live.id',
            *args,
        )
        assert row is not None
        return _unpack_pg_stats(row, bool(entry_filter))

    async def _fetch_stats_and_dfs(
        self,
        connection: PostgresConnection,
        cte_sql: str,
        cte_args: Sequence[object],
        run_id: str | None,
        since: float | None,
        until: float | None,
        or_tsquery: str,
        term_tsqueries: Sequence[str],
    ) -> tuple[int, int | None, int, int, bool, list[int]]:
        """Compute corpus stats, matching-state presence, and all per-term DFs in one statement over materialized `live`."""
        args: list[object] = [*cte_args, search_index_version()]
        v_pos = len(args)
        entry_filter = _append_pg_entry_filters(args, run_id, since, until)
        args.append(or_tsquery)
        q_pos = len(args)
        stats_select = _pg_stats_select(v_pos, entry_filter)
        ctes = [
            f'stats AS (SELECT {stats_select} FROM live LEFT JOIN {self._search_entries} s ON s.entry_id = live.id)',
            'state_hit AS (SELECT EXISTS ('
            f'SELECT 1 FROM {self._search_state} st '
            f'JOIN {self._search_entries} s ON s.entry_id = st.entry_id '
            'JOIN live ON live.id = st.entry_id '
            f'WHERE st.tsv @@ ${q_pos}::tsquery AND s.version = ${v_pos}{entry_filter}) AS has_state)',
        ]
        select_tail = ''
        from_tail = ''
        if term_tsqueries:
            df_exprs: list[str] = []
            for idx, term_tsq in enumerate(term_tsqueries):
                args.append(term_tsq)
                df_exprs.append(
                    f'COALESCE(SUM(CASE WHEN s.tsv @@ ${len(args)}::tsquery THEN 1 ELSE 0 END), 0) AS df_{idx}'
                )
            ctes.append(
                f'dfs AS (SELECT {", ".join(df_exprs)} '
                f'FROM {self._search_entries} s JOIN live ON live.id = s.entry_id '
                f'WHERE s.tsv @@ ${q_pos}::tsquery AND s.version = ${v_pos}{entry_filter})'
            )
            select_tail = ', ' + ', '.join(f'dfs.df_{idx}' for idx in range(len(term_tsqueries)))
            from_tail = ', dfs'
        filtered = bool(entry_filter)
        stats_cols = 'stats.c0, stats.c1, stats.c2, stats.c3' + (', stats.c4' if filtered else '')
        row = await connection.fetchrow(
            f'{cte_sql}, {", ".join(ctes)} SELECT {stats_cols}, state_hit.has_state{select_tail} '
            f'FROM stats, state_hit{from_tail}',
            *args,
        )
        assert row is not None
        stats_len = 5 if filtered else 4
        indexed_live, total_live, searchable_live, sum_doc_len = _unpack_pg_stats(row[:stats_len], filtered)
        has_state_match = bool(row[stats_len])
        term_dfs = [_as_int(v) for v in row[stats_len + 1 :]]
        return indexed_live, total_live, searchable_live, sum_doc_len, has_state_match, term_dfs

    async def _fetch_matching_state(
        self,
        connection: PostgresConnection,
        cte_sql: str,
        cte_args: Sequence[object],
        or_tsquery: str,
        *,
        scope: str | None,
        conversation_id: str | None,
        run_id: str | None,
        since: float | None,
        until: float | None,
    ) -> tuple[dict[str, tuple[int, str, int, str]], int, int]:
        match_args: list[object] = [*cte_args, or_tsquery, search_index_version()]
        q_pos = len(cte_args) + 1
        v_pos = len(cte_args) + 2
        entry_filter = _append_pg_entry_filters(match_args, run_id, since, until)
        match_args.append(MAX_INDEX_CANDIDATES)
        lim_pos = len(match_args)
        raw_matches = await connection.fetch(
            f'{cte_sql} '
            'SELECT st.entry_id, st.ordinal, st.record_id, st.state_kind, st.state_key, '
            'st.doc_len, st.tokens, s.doc_len, s.tokens '
            f'FROM {self._search_state} st '
            f'JOIN {self._search_entries} s ON s.entry_id = st.entry_id '
            'JOIN live ON live.id = st.entry_id '
            f'WHERE st.tsv @@ ${q_pos}::tsquery AND s.version = ${v_pos}{entry_filter} '
            'ORDER BY s.created_at DESC NULLS LAST, st.entry_id DESC, st.ordinal DESC '
            f'LIMIT ${lim_pos}',
            *match_args,
        )
        matching_rows = [
            MatchingStateRow(
                entry_id=str(r[0]),
                ordinal=_as_int(r[1]),
                record_id=str(r[2]),
                state_kind=str(r[3]),
                state_key=str(r[4]),
                doc_len=_as_int(r[5]),
                tokens=str(r[6]),
                base_doc_len=_as_int(r[7]),
                base_tokens=str(r[8]),
            )
            for r in raw_matches
        ]
        matching_keys = {(row.state_kind, row.state_key) for row in matching_rows}
        kinds = sorted({k for k, _ in matching_keys})
        keys = sorted({v for _, v in matching_keys})
        meta_args: list[object] = [*cte_args, search_index_version(), kinds, keys]
        mv_pos = len(cte_args) + 1
        mk_pos = mv_pos + 1
        mn_pos = mv_pos + 2
        meta_raw = await connection.fetch(
            f'/* pai:state_metadata */ {cte_sql} '
            'SELECT st.entry_id, st.ordinal, st.record_id, st.state_kind, st.state_key, st.on_change, st.withdrawn '
            f'FROM {self._search_state} st '
            f'JOIN {self._search_entries} s ON s.entry_id = st.entry_id '
            'JOIN live ON live.id = st.entry_id '
            f'WHERE s.version = ${mv_pos} AND state_kind = ANY(${mk_pos}::text[]) '
            f'AND state_key = ANY(${mn_pos}::text[])',
            *meta_args,
        )
        metadata_rows = await anyio.to_thread.run_sync(_build_pg_state_metadata, meta_raw, matching_keys)
        state_entry_ids = list(dict.fromkeys(row.entry_id for row in metadata_rows))
        where_sql, owner_args = self._record_filters(scope, conversation_id)
        owner_args.append(state_entry_ids)
        ids_pos = len(owner_args)
        owner_rows = await connection.fetch(
            '/* pai:state_owners */ '
            'WITH RECURSIVE chain (conversation_id, updated_at, id, depth) AS ('
            f'SELECT conversation_id, updated_at, head_id, 0 FROM {self._records} WHERE {where_sql} '
            'UNION ALL '
            'SELECT c.conversation_id, c.updated_at, e.parent_id, c.depth + 1 '
            f'FROM {self._entries} e JOIN chain c ON e.id = c.id '
            'WHERE e.parent_id IS NOT NULL) '
            f'SELECT id, conversation_id, depth FROM chain WHERE id = ANY(${ids_pos}::text[]) '
            'ORDER BY updated_at DESC, conversation_id DESC',
            *owner_args,
        )
        return await anyio.to_thread.run_sync(_resolve_pg_matching_state, matching_rows, metadata_rows, owner_rows)

    async def _fetch_index_candidates(
        self,
        connection: PostgresConnection,
        cte_sql: str,
        cte_args: Sequence[object],
        or_tsquery: str,
        run_id: str | None,
        since: float | None,
        until: float | None,
        weighted_terms: Sequence[tuple[str, float]],
    ) -> Sequence[Sequence[object]]:
        cand_args: list[object] = [*cte_args, or_tsquery, search_index_version()]
        q_pos = len(cte_args) + 1
        ver_pos = len(cte_args) + 2
        entry_filter = _append_pg_entry_filters(cand_args, run_id, since, until)
        order_prefix = ''
        if len(weighted_terms) > 1:
            score_terms: list[str] = []
            for term_tsq, idf in weighted_terms:
                cand_args.append(term_tsq)
                t_pos = len(cand_args)
                cand_args.append(idf)
                w_pos = len(cand_args)
                score_terms.append(f'CASE WHEN s.tsv @@ ${t_pos}::tsquery THEN ${w_pos}::double precision ELSE 0.0 END')
            order_prefix = f'({" + ".join(score_terms)}) DESC, '
        cand_args.append(MAX_INDEX_CANDIDATES)
        lim_pos = len(cand_args)
        return await connection.fetch(
            f'{cte_sql} '
            'SELECT s.entry_id, s.tokens '
            f'FROM {self._search_entries} s JOIN live ON live.id = s.entry_id '
            f'WHERE s.tsv @@ ${q_pos}::tsquery AND s.version = ${ver_pos}{entry_filter} '
            f'ORDER BY {order_prefix}s.created_at DESC NULLS LAST, s.entry_id DESC '
            f'LIMIT ${lim_pos}',
            *cand_args,
        )

    async def browse_conversations(
        self,
        *,
        scope: str | None,
        conversation_id: str | None,
        since: float | None,
        until: float | None,
        before: float | None = None,
        before_conversation_id: str | None = None,
        limit: int,
    ) -> tuple[list[str], bool] | None:
        await self._ensure_schema()
        cte_sql, cte_args = self._live_cte(scope, conversation_id)
        where_sql, rec_args = self._record_filters(scope, conversation_id)
        version = search_index_version()
        async with self._read_snapshot() as connection:
            counts = await connection.fetchrow(
                f'{cte_sql} '
                'SELECT COUNT(*) AS c0, '
                f'COALESCE(SUM(CASE WHEN s.version = ${len(cte_args) + 1} THEN 1 ELSE 0 END), 0) AS c1 '
                f'FROM live LEFT JOIN {self._search_entries} s ON s.entry_id = live.id',
                *cte_args,
                version,
            )
            assert counts is not None
            if _as_int(counts[0]) != _as_int(counts[1]):
                return None
            args: list[object] = [*rec_args, version]
            v_pos = len(args)
            having_sql, order_sql = _append_pg_browse_having_and_order(
                args, since, until, before, before_conversation_id
            )
            args.append(limit + 1)
            lim_pos = len(args)
            rows = await connection.fetch(
                'WITH RECURSIVE chain (conversation_id, updated_at, id) AS ('
                f'SELECT conversation_id, updated_at, head_id FROM {self._records} WHERE {where_sql} '
                'UNION '
                'SELECT c.conversation_id, c.updated_at, e.parent_id '
                f'FROM {self._entries} e JOIN chain c ON e.id = c.id '
                'WHERE e.parent_id IS NOT NULL) '
                'SELECT c.conversation_id '
                f'FROM chain c JOIN {self._search_entries} s ON s.entry_id = c.id '
                f'WHERE s.version = ${v_pos} '
                f'GROUP BY c.conversation_id{having_sql} '
                f'ORDER BY {order_sql}, MAX(c.updated_at) DESC, c.conversation_id DESC '
                f'LIMIT ${lim_pos}',
                *args,
            )
        ids = [str(r[0]) for r in rows]
        return ids[:limit], len(ids) > limit

    async def owning_conversations(
        self,
        entry_ids: Sequence[str],
        *,
        scope: str | None,
    ) -> dict[str, str]:
        assert entry_ids
        await self._ensure_schema()
        args: list[object] = [list(entry_ids)]
        scope_filter = ''
        if scope is not None:
            args.append(scope)
            scope_filter = ' WHERE r.scope = $2'
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(
                'WITH RECURSIVE down (target_id, id) AS ('
                f'SELECT id, id FROM {self._entries} WHERE id = ANY($1::text[]) '
                'UNION '
                f'SELECT d.target_id, e.id FROM {self._entries} e JOIN down d ON e.parent_id = d.id) '
                'SELECT d.target_id, r.conversation_id '
                f'FROM down d JOIN {self._records} r ON r.head_id = d.id{scope_filter} '
                'ORDER BY r.updated_at DESC, r.conversation_id DESC',
                *args,
            )
        owners: dict[str, str] = {}
        for target_id, conversation_id in rows:
            owners.setdefault(str(target_id), str(conversation_id))
        return owners


def _to_pg_ts(ts: float | None) -> datetime | None:
    """Convert an epoch-second float bound to a timezone-aware UTC `datetime` for asyncpg `TIMESTAMPTZ` parameters."""
    return None if ts is None else datetime.fromtimestamp(ts, tz=UTC)


def _append_pg_browse_having_and_order(
    args: list[object],
    since: float | None,
    until: float | None,
    before: float | None,
    before_conversation_id: str | None = None,
) -> tuple[str, str]:
    """Use interval-overlap `HAVING` + bounded `ORDER BY` so straddling turns and `until` pages never drop."""
    having_parts: list[str] = []
    u_pos: int | None = None
    if (since_dt := _to_pg_ts(since)) is not None:
        args.append(since_dt)
        having_parts.append(f'MAX(s.created_at) >= ${len(args)}')
    if (until_dt := _to_pg_ts(until)) is not None:
        args.append(until_dt)
        u_pos = len(args)
        having_parts.append(f'MIN(s.created_at) < ${u_pos}')
    if (before_dt := _to_pg_ts(before)) is not None:
        args.append(before_dt)
        b_pos = len(args)
        if before_conversation_id is not None:
            args.append(before_conversation_id)
            bc_pos = len(args)
            cond = f'(s.created_at < ${b_pos} OR (s.created_at = ${b_pos} AND c.conversation_id <= ${bc_pos}))'
        else:
            cond = f's.created_at <= ${b_pos}'
        having_parts.append(f'MAX(CASE WHEN {cond} OR s.created_at IS NULL THEN 1 ELSE 0 END) = 1')
        order_sql = f'MAX(CASE WHEN {cond} THEN s.created_at END) DESC NULLS LAST'
    elif u_pos is not None:
        order_sql = f'MAX(CASE WHEN s.created_at < ${u_pos} THEN s.created_at END) DESC NULLS LAST'
    else:
        order_sql = 'MAX(s.created_at) DESC NULLS LAST'
    having_sql = f' HAVING {" AND ".join(having_parts)}' if having_parts else ''
    return having_sql, order_sql


def _append_pg_entry_filters(args: list[object], run_id: str | None, since: float | None, until: float | None) -> str:
    parts: list[str] = []
    if run_id is not None:
        args.append(run_id)
        parts.append(f' AND s.run_id = ${len(args)}')
    if (since_dt := _to_pg_ts(since)) is not None:
        args.append(since_dt)
        parts.append(f' AND s.created_at >= ${len(args)}')
    if (until_dt := _to_pg_ts(until)) is not None:
        args.append(until_dt)
        parts.append(f' AND s.created_at < ${len(args)}')
    return ''.join(parts)


def _pg_stats_select(v_pos: int, entry_filter: str) -> str:
    if not entry_filter:
        return (
            'COUNT(*) AS c0, '
            f'COALESCE(SUM(CASE WHEN s.version = ${v_pos} THEN 1 ELSE 0 END), 0) AS c1, '
            f'COALESCE(SUM(CASE WHEN s.version = ${v_pos} AND s.doc_len > 0 THEN 1 ELSE 0 END), 0) AS c2, '
            f'COALESCE(SUM(CASE WHEN s.version = ${v_pos} THEN s.doc_len ELSE 0 END), 0) AS c3'
        )
    cond = f's.version = ${v_pos}{entry_filter}'
    return (
        'COUNT(*) AS c0, '
        f'COALESCE(SUM(CASE WHEN s.version = ${v_pos} THEN 1 ELSE 0 END), 0) AS c1, '
        f'COALESCE(SUM(CASE WHEN {cond} THEN 1 ELSE 0 END), 0) AS c2, '
        f'COALESCE(SUM(CASE WHEN {cond} AND s.doc_len > 0 THEN 1 ELSE 0 END), 0) AS c3, '
        f'COALESCE(SUM(CASE WHEN {cond} THEN s.doc_len ELSE 0 END), 0) AS c4'
    )


def _unpack_pg_stats(row: Sequence[object], filtered: bool) -> tuple[int, int | None, int, int]:
    if not filtered:
        return _as_int(row[1]), _as_int(row[0]), _as_int(row[2]), _as_int(row[3])
    total_live_all = _as_int(row[0])
    all_indexed_live = _as_int(row[1])
    indexed_live = _as_int(row[2])
    total_live = indexed_live if all_indexed_live == total_live_all else None
    return indexed_live, total_live, _as_int(row[3]), _as_int(row[4])


def _merge_pg_search_result(
    rows: Sequence[Sequence[object]],
    query_terms: Sequence[str],
    term_dfs: Sequence[int] | None,
    surviving_state: dict[str, tuple[int, str, int, str]],
    searchable_live: int,
) -> tuple[list[IndexedEntryCandidate], dict[str, int] | None]:
    base_candidates = [IndexedEntryCandidate(entry_id=str(entry_id), tokens=str(tokens)) for entry_id, tokens in rows]
    base_term_dfs = dict(zip(query_terms, term_dfs, strict=True)) if term_dfs is not None else None
    return merge_state_into_search_result(
        base_candidates,
        query_terms=query_terms,
        surviving_state=surviving_state,
        base_term_dfs=base_term_dfs,
        searchable_live=searchable_live,
        max_candidates=MAX_INDEX_CANDIDATES,
    )


def _build_pg_state_metadata(
    meta_raw: Sequence[Sequence[object]],
    matching_keys: set[tuple[str, str]],
) -> list[StateMetadataRow]:
    return [
        StateMetadataRow(
            entry_id=str(r[0]),
            ordinal=_as_int(r[1]),
            record_id=str(r[2]),
            state_kind=str(r[3]),
            state_key=str(r[4]),
            on_change='rewrite' if str(r[5]) == 'rewrite' else 'append',
            withdrawn=bool(r[6]),
        )
        for r in meta_raw
        if (str(r[3]), str(r[4])) in matching_keys
    ]


def _resolve_pg_matching_state(
    matching_rows: Sequence[MatchingStateRow],
    metadata_rows: Sequence[StateMetadataRow],
    owner_rows: Sequence[Sequence[object]],
) -> tuple[dict[str, tuple[int, str, int, str]], int, int]:
    entry_owners = [(str(eid), str(cid), _as_int(depth)) for eid, cid, depth in owner_rows]
    return resolve_matching_state_rows(matching_rows, metadata_rows, entry_owners)


def _as_int(value: object) -> int:
    assert isinstance(value, int)
    return value


class _CallerConnection:
    """A `PostgresPool` over one caller-owned connection, which hands it to one call at a time.

    An asyncpg connection runs one statement at a time, and two saves at once would nest one's
    savepoint in the other's.
    """

    def __init__(self, connection: PostgresConnection) -> None:
        self._connection = connection
        self._lock = anyio.Lock()

    @asynccontextmanager
    async def acquire(self) -> AsyncGenerator[PostgresConnection]:
        async with self._lock:
            yield self._connection


class _CallerConnectionMediaStore(PostgresMediaStore):
    """A `PostgresMediaStore` on a caller-owned connection, which looks for its table on every call.

    The table may have been created in a transaction the caller then rolled back.
    """

    async def _ensure_schema(self) -> None:
        await super()._ensure_schema()
        self._schema_ready = False
