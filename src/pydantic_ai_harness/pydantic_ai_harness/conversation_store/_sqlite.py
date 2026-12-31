"""SQLite-backed `ConversationStore`."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

import anyio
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
    FTS5_AVAILABLE,
    MAX_INDEX_CANDIDATES,
    IndexedConversationStore,
    IndexedEntryCandidate,
    IndexedSearchBackend,
    IndexedSearchResult,
    MatchingStateRow,
    StateMetadataRow,
    fts5_or_query,
    idf_weights,
    merge_state_into_search_result,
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
from pydantic_ai_harness.media import MediaStore, SqliteMediaStore
from pydantic_ai_harness.step_persistence._store import (
    _BUSY_TIMEOUT_SECONDS,  # pyright: ignore[reportPrivateUsage]
    _DEFAULT_MEDIA_THRESHOLD_BYTES,  # pyright: ignore[reportPrivateUsage]
    _atomically,  # pyright: ignore[reportPrivateUsage]
    _AutoMedia,  # pyright: ignore[reportPrivateUsage]
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversation_messages (
    sha256 TEXT PRIMARY KEY,
    message TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS conversation_entries (
    id TEXT PRIMARY KEY,
    parent_id TEXT REFERENCES conversation_entries (id),
    kind TEXT NOT NULL,
    sha256 TEXT NOT NULL REFERENCES conversation_messages (sha256)
);
CREATE INDEX IF NOT EXISTS conversation_entries_parent ON conversation_entries (parent_id);
CREATE INDEX IF NOT EXISTS conversation_entries_sha256 ON conversation_entries (sha256);
CREATE TABLE IF NOT EXISTS conversation_records (
    conversation_id TEXT PRIMARY KEY,
    revision TEXT NOT NULL,
    head_id TEXT REFERENCES conversation_entries (id),
    scope TEXT,
    updated_at REAL NOT NULL,
    record TEXT NOT NULL,
    title TEXT,
    metadata TEXT
);
CREATE INDEX IF NOT EXISTS conversation_records_head ON conversation_records (head_id);
CREATE INDEX IF NOT EXISTS conversation_records_scope ON conversation_records (scope, updated_at);
CREATE INDEX IF NOT EXISTS conversation_records_updated_at ON conversation_records (updated_at);
CREATE TABLE IF NOT EXISTS conversation_branches (
    conversation_id TEXT NOT NULL,
    entry_id TEXT NOT NULL REFERENCES conversation_entries (id),
    PRIMARY KEY (conversation_id, entry_id)
);
CREATE INDEX IF NOT EXISTS conversation_branches_entry ON conversation_branches (entry_id);
"""

_logger = logging.getLogger(__name__)

_SEARCH_SCHEMA = (
    'CREATE TABLE IF NOT EXISTS conversation_entry_search ('
    'rowid INTEGER PRIMARY KEY, '
    'entry_id TEXT NOT NULL UNIQUE, '
    'created_at REAL, '
    'run_id TEXT, '
    'doc_len INTEGER NOT NULL, '
    'tokens TEXT NOT NULL, '
    'version TEXT NOT NULL)',
    'CREATE TABLE IF NOT EXISTS conversation_entry_search_state ('
    'rowid INTEGER PRIMARY KEY, '
    'entry_id TEXT NOT NULL, '
    'ordinal INTEGER NOT NULL, '
    'record_id TEXT NOT NULL, '
    'state_kind TEXT NOT NULL, '
    'state_key TEXT NOT NULL, '
    'on_change TEXT NOT NULL, '
    'withdrawn INTEGER NOT NULL, '
    'doc_len INTEGER NOT NULL, '
    'tokens TEXT NOT NULL, '
    'UNIQUE (entry_id, ordinal))',
    'CREATE INDEX IF NOT EXISTS conversation_entry_search_state_key '
    'ON conversation_entry_search_state (state_kind, state_key)',
    'CREATE VIRTUAL TABLE IF NOT EXISTS conversation_entry_search_fts USING fts5('
    "tokens, content='conversation_entry_search', content_rowid='rowid', "
    'tokenize="unicode61 remove_diacritics 0 tokenchars \'_\'")',
    'CREATE VIRTUAL TABLE IF NOT EXISTS conversation_entry_search_state_fts USING fts5('
    "tokens, content='conversation_entry_search_state', content_rowid='rowid', "
    'tokenize="unicode61 remove_diacritics 0 tokenchars \'_\'")',
    'CREATE TRIGGER IF NOT EXISTS conversation_entry_search_insert '
    'AFTER INSERT ON conversation_entry_search BEGIN '
    'INSERT INTO conversation_entry_search_fts (rowid, tokens) VALUES (NEW.rowid, NEW.tokens); END',
    'CREATE TRIGGER IF NOT EXISTS conversation_entry_search_update '
    'AFTER UPDATE OF tokens ON conversation_entry_search BEGIN '
    'INSERT INTO conversation_entry_search_fts (conversation_entry_search_fts, rowid, tokens) '
    "VALUES ('delete', OLD.rowid, OLD.tokens); "
    'INSERT INTO conversation_entry_search_fts (rowid, tokens) VALUES (NEW.rowid, NEW.tokens); END',
    'CREATE TRIGGER IF NOT EXISTS conversation_entry_search_delete '
    'AFTER DELETE ON conversation_entry_search BEGIN '
    'INSERT INTO conversation_entry_search_fts (conversation_entry_search_fts, rowid, tokens) '
    "VALUES ('delete', OLD.rowid, OLD.tokens); END",
    'CREATE TRIGGER IF NOT EXISTS conversation_entry_search_state_insert '
    'AFTER INSERT ON conversation_entry_search_state BEGIN '
    'INSERT INTO conversation_entry_search_state_fts (rowid, tokens) VALUES (NEW.rowid, NEW.tokens); END',
    'CREATE TRIGGER IF NOT EXISTS conversation_entry_search_state_update '
    'AFTER UPDATE OF tokens ON conversation_entry_search_state BEGIN '
    'INSERT INTO conversation_entry_search_state_fts (conversation_entry_search_state_fts, rowid, tokens) '
    "VALUES ('delete', OLD.rowid, OLD.tokens); "
    'INSERT INTO conversation_entry_search_state_fts (rowid, tokens) VALUES (NEW.rowid, NEW.tokens); END',
    'CREATE TRIGGER IF NOT EXISTS conversation_entry_search_state_delete '
    'AFTER DELETE ON conversation_entry_search_state BEGIN '
    'INSERT INTO conversation_entry_search_state_fts (conversation_entry_search_state_fts, rowid, tokens) '
    "VALUES ('delete', OLD.rowid, OLD.tokens); END",
    # Runs even when a `search_index=False` store deletes from a database another store indexed.
    'CREATE TRIGGER IF NOT EXISTS conversation_entries_search_delete '
    'AFTER DELETE ON conversation_entries BEGIN '
    'DELETE FROM conversation_entry_search_state WHERE entry_id = OLD.id; '
    'DELETE FROM conversation_entry_search WHERE entry_id = OLD.id; END',
)

_UPSERT_SEARCH_ROW = (
    'INSERT INTO conversation_entry_search (entry_id, created_at, run_id, doc_len, tokens, version) '
    'VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (entry_id) DO UPDATE SET '
    'created_at = excluded.created_at, run_id = excluded.run_id, doc_len = excluded.doc_len, '
    'tokens = excluded.tokens, version = excluded.version'
)

_UPSERT_STATE_ROW = (
    'INSERT INTO conversation_entry_search_state '
    '(entry_id, ordinal, record_id, state_kind, state_key, on_change, withdrawn, doc_len, tokens) '
    'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (entry_id, ordinal) DO UPDATE SET '
    'record_id = excluded.record_id, state_kind = excluded.state_kind, state_key = excluded.state_key, '
    'on_change = excluded.on_change, withdrawn = excluded.withdrawn, '
    'doc_len = excluded.doc_len, tokens = excluded.tokens'
)

_REINDEX_UPSERT_ROW = (
    'INSERT INTO conversation_entry_search (entry_id, created_at, run_id, doc_len, tokens, version) '
    'SELECT id, ?, ?, ?, ?, ? FROM conversation_entries WHERE id = ? '
    'ON CONFLICT (entry_id) DO UPDATE SET '
    'created_at = excluded.created_at, run_id = excluded.run_id, doc_len = excluded.doc_len, '
    'tokens = excluded.tokens, version = excluded.version '
    'RETURNING entry_id'
)

_REINDEX_BATCH = 200

# The entries from `head_id` back to the first, or at most `limit` of them (a negative one is no limit), deepest
# first, with each one's message.
_HISTORY_SQL = """
WITH RECURSIVE chain (id, parent_id, kind, sha256, depth) AS (
    SELECT id, parent_id, kind, sha256, 0 FROM conversation_entries WHERE id = ?
    UNION ALL
    SELECT e.id, e.parent_id, e.kind, e.sha256, chain.depth + 1
    FROM conversation_entries e JOIN chain ON e.id = chain.parent_id
    WHERE ? < 0 OR chain.depth + 1 < ?
)
SELECT chain.id, chain.parent_id, m.message
FROM chain LEFT JOIN conversation_messages m ON m.sha256 = chain.sha256
ORDER BY chain.depth DESC
"""


class SqliteConversationStore(ConversationStore, IndexedConversationStore):
    """A [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore] in a SQLite database.

    Pass either `database=` (a path; connections are opened per call) or `connection=` (a
    caller-owned `sqlite3.Connection`, which must be created with `check_same_thread=False`
    because SQL runs on worker threads).

    Each message's JSON is stored once in `conversation_messages`, keyed by its SHA-256, however
    many entries hold it. Binary and text parts at or above `media_threshold_bytes` (default
    64 KiB) are externalized to `media_store`, by default a `SqliteMediaStore` in the same
    database, as the step stores do.

    A save writes its new entries and the record together, in a transaction on a connection the
    store opened and in a savepoint on a caller-owned one. Deleting a conversation also deletes
    the entries and messages no other conversation's history or branch uses; externalized media stays.

    Tables:

    - `conversation_records(conversation_id PK, revision, head_id, scope, updated_at, record, title, metadata)`:
      `title` and `metadata` are kept apart from the `record` JSON, so a save leaves them as they are.
    - `conversation_entries(id PK, parent_id, kind, sha256)`
    - `conversation_messages(sha256 PK, message)`
    - `conversation_branches(conversation_id, entry_id)`: the last entry of each branch a record lists.
    - With `search_index=True`, `conversation_entry_search`, `conversation_entry_search_state`, their
      external-content FTS5 virtual tables `conversation_entry_search_fts` and
      `conversation_entry_search_state_fts`, their sync triggers, and the `conversation_entries_search_delete`
      trigger on `conversation_entries` (maintained on every `save()` and fired on `delete()`). Once created,
      that delete trigger outlives `search_index=False`, so deleting conversations from the database requires
      SQLite compiled with FTS5 until the trigger and search tables are dropped.
    """

    def __init__(
        self,
        *,
        database: str | Path | None = None,
        connection: sqlite3.Connection | None = None,
        media_store: MediaStore | None | _AutoMedia = 'auto',
        media_threshold_bytes: int = _DEFAULT_MEDIA_THRESHOLD_BYTES,
        search_index: bool = False,
    ) -> None:
        if (database is None) == (connection is None):
            raise ValueError('provide exactly one of `database=` or `connection=`')
        if database is not None and str(database) == ':memory:':
            # Each operation opens its own connection, and each would get a new, empty database.
            raise ValueError(
                "`database=':memory:'` is not supported; pass `connection=sqlite3.connect(':memory:', ...)`"
            )
        if search_index and not FTS5_AVAILABLE:  # pragma: no cover
            raise UserError('`SqliteConversationStore(search_index=True)` requires SQLite with FTS5 enabled.')
        self._database = Path(database) if database is not None else None
        self._connection = connection
        self._search_index = search_index
        self._schema_ready = False
        self._lock = threading.Lock()
        if media_store == 'auto':
            media_store = (
                SqliteMediaStore(database=self._database)
                if self._database is not None
                else _LockedSqliteMediaStore(connection=connection, lock=self._lock)
            )
        self._media_store: MediaStore | None = media_store
        self._media_threshold_bytes = media_threshold_bytes

    def _indexed_search_backend(self) -> IndexedSearchBackend | None:
        if not self._search_index:
            return None
        return _SqliteSearchBackend(connected=self._connected, store_owned=self._connection is None)

    @contextmanager
    def _connected(self) -> Generator[sqlite3.Connection]:
        """A connection to use for one operation.

        A connection the store opens is its own and closed afterwards. A caller-owned one is shared,
        so operations on it take turns: two at once would interleave their savepoints.
        """
        if self._connection is not None:
            with self._lock:
                self._ensure_schema(self._connection)
                yield self._connection
            return
        assert self._database is not None
        self._database.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._database, isolation_level=None, timeout=_BUSY_TIMEOUT_SECONDS)
        try:
            if not self._schema_ready:
                # SQLite reports two connections switching a new database to WAL at once as locked
                # rather than waiting, so this store's connections set it up one at a time. The
                # journal mode is kept in the file, so later connections needn't set it.
                with self._lock:
                    conn.execute('PRAGMA journal_mode=WAL')
                    self._ensure_schema(conn)
            yield conn
        finally:
            conn.close()

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        if not self._schema_ready:
            # One statement at a time: `executescript` would first commit a transaction the caller has open.
            for statement in _SCHEMA.split(';'):
                if statement.strip():
                    conn.execute(statement)
            if self._search_index:
                for statement in _SEARCH_SCHEMA:
                    conn.execute(statement)
            # Tables created in a caller's open transaction are gone if it rolls back.
            self._schema_ready = not conn.in_transaction

    async def read_record(self, conversation_id: str) -> ConversationRecord | None:
        return await anyio.to_thread.run_sync(self._sync_read_record, conversation_id)

    def _sync_read_record(self, conversation_id: str) -> ConversationRecord | None:
        with self._connected() as conn:
            row = conn.execute(
                'SELECT record, title, metadata FROM conversation_records WHERE conversation_id = ?', (conversation_id,)
            ).fetchone()
        return load_record(*row) if row is not None else None

    async def read_records(self, *, scope: str | None = None, limit: int | None = None) -> Sequence[ConversationRecord]:
        return await anyio.to_thread.run_sync(self._sync_read_records, scope, limit)

    def _sync_read_records(self, scope: str | None, limit: int | None) -> list[ConversationRecord]:
        # A negative `LIMIT` is no limit in SQLite.
        limit = -1 if limit is None else limit
        with self._connected() as conn:
            if scope is None:
                rows = conn.execute(
                    'SELECT record, title, metadata FROM conversation_records ORDER BY updated_at DESC LIMIT ?',
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    'SELECT record, title, metadata FROM conversation_records WHERE scope = ? '
                    'ORDER BY updated_at DESC LIMIT ?',
                    (scope, limit),
                ).fetchall()
        return [load_record(*row) for row in rows]

    async def write_record(
        self,
        record: ConversationRecord,
        *,
        new_entries: Sequence[ConversationEntry] = (),
        expected_revision: str | None,
    ) -> None:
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
        await anyio.to_thread.run_sync(
            self._sync_write_record, record, new_entries, messages, indexed, expected_revision
        )

    def _sync_write_record(
        self,
        record: ConversationRecord,
        entries: Sequence[ConversationEntry],
        messages: list[tuple[str, str]],
        indexed: Sequence[IndexedEntryRow],
        expected_revision: str | None,
    ) -> None:
        with self._connected() as conn:
            with _atomically(conn, store_owned=self._connection is None, begin='BEGIN IMMEDIATE'):
                row = conn.execute(
                    'SELECT revision FROM conversation_records WHERE conversation_id = ?',
                    (record.conversation_id,),
                ).fetchone()
                if (row[0] if row is not None else None) != expected_revision:
                    raise ConversationConflict(record.conversation_id)
                conn.executemany(
                    'INSERT OR IGNORE INTO conversation_messages (sha256, message) VALUES (?, ?)', messages
                )
                new_ids = {entry.id for entry in entries}
                referenced = sorted(
                    {
                        entry_id
                        for entry_id in (*(entry.parent_id for entry in entries), record.head_id)
                        if entry_id is not None and entry_id not in new_ids
                    }
                )
                (stored,) = conn.execute(
                    f'SELECT count(*) FROM conversation_entries WHERE id IN ({", ".join("?" * len(referenced))})',
                    referenced,
                ).fetchone()
                if stored < len(referenced):
                    # A concurrent delete or rewrite released an entry the new ones continue from, or a fork's head.
                    raise ConversationConflict(record.conversation_id)
                conn.executemany(
                    'INSERT INTO conversation_entries (id, parent_id, kind, sha256) VALUES (?, ?, ?, ?)',
                    [
                        (entry.id, entry.parent_id, entry.kind, sha256)
                        for entry, (sha256, _) in zip(entries, messages, strict=True)
                    ],
                )
                if indexed:
                    _sqlite_upsert_search_rows(conn, indexed)
                conn.execute(
                    'INSERT INTO conversation_records '
                    '(conversation_id, revision, head_id, scope, updated_at, record, title, metadata) '
                    'VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (conversation_id) DO UPDATE SET '
                    'revision = excluded.revision, head_id = excluded.head_id, scope = excluded.scope, '
                    'updated_at = excluded.updated_at, record = excluded.record',
                    (
                        record.conversation_id,
                        record.revision,
                        record.head_id,
                        record.scope,
                        record.updated_at.timestamp(),
                        dump_record(record),
                        record.title,
                        dump_metadata(record.metadata),
                    ),
                )
                conn.execute('DELETE FROM conversation_branches WHERE conversation_id = ?', (record.conversation_id,))
                conn.executemany(
                    'INSERT INTO conversation_branches (conversation_id, entry_id) VALUES (?, ?)',
                    [(record.conversation_id, entry_id) for entry_id in record.branches],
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
        query = (
            f'UPDATE conversation_records SET {", ".join(f"{column} = ?" for column in columns)} '
            f'WHERE conversation_id = ? AND revision = ?{"".join(f" AND {column} IS ?" for column in checks)} '
            'RETURNING record, title, metadata'
        )
        row = await anyio.to_thread.run_sync(
            self._sync_write_one, query, (*columns.values(), conversation_id, expected_revision, *checks.values())
        )
        if row is None:
            raise ConversationConflict(conversation_id)
        return load_record(*row)

    def _sync_write_one(self, query: str, args: Sequence[object]) -> tuple[object, ...] | None:
        with self._connected() as conn, _atomically(conn, store_owned=self._connection is None):
            return conn.execute(query, args).fetchone()

    async def delete_record(self, conversation_id: str, *, expected_revision: str) -> None:
        await anyio.to_thread.run_sync(self._sync_delete_record, conversation_id, expected_revision)

    def _sync_delete_record(self, conversation_id: str, expected_revision: str) -> None:
        with self._connected() as conn:
            with _atomically(conn, store_owned=self._connection is None, begin='BEGIN IMMEDIATE'):
                row = conn.execute(
                    'DELETE FROM conversation_records WHERE conversation_id = ? AND revision = ? RETURNING head_id',
                    (conversation_id, expected_revision),
                ).fetchone()
                if row is None:
                    raise ConversationConflict(conversation_id)
                tips = conn.execute(
                    'DELETE FROM conversation_branches WHERE conversation_id = ? RETURNING entry_id', (conversation_id,)
                ).fetchall()
                for (entry_id,) in [row, *tips]:
                    _release(conn, entry_id)

    async def read_entry(self, entry_id: str) -> ConversationEntry:
        row = await anyio.to_thread.run_sync(self._sync_read_entry, entry_id)
        if row is None:
            raise KeyError(entry_id)
        parent_id, message = row
        return ConversationEntry(
            id=entry_id, parent_id=parent_id, message=await load_message(message, media_store=self._media_store)
        )

    def _sync_read_entry(self, entry_id: str) -> tuple[str | None, str] | None:
        with self._connected() as conn:
            return conn.execute(
                'SELECT e.parent_id, m.message FROM conversation_entries e '
                'JOIN conversation_messages m ON m.sha256 = e.sha256 WHERE e.id = ?',
                (entry_id,),
            ).fetchone()

    async def read_history(self, head_id: str | None, *, limit: int | None = None) -> list[ConversationEntry]:
        """The entries from the first one up to `head_id`, in order, or only the last `limit` of them.

        Read in one query.
        """
        if head_id is None or limit == 0:
            return []
        rows = await anyio.to_thread.run_sync(self._sync_read_history, head_id, -1 if limit is None else limit)
        if not rows or (rows[0][1] is not None and (limit is None or len(rows) < limit)):
            raise missing_entries_error(head_id)
        entries: list[ConversationEntry] = []
        for entry_id, parent_id, message in rows:
            if message is None:
                raise missing_entries_error(head_id)
            entries.append(
                ConversationEntry(
                    id=entry_id, parent_id=parent_id, message=await load_message(message, media_store=self._media_store)
                )
            )
        return entries

    def _sync_read_history(self, head_id: str, limit: int) -> list[tuple[str, str | None, str | None]]:
        with self._connected() as conn:
            return conn.execute(_HISTORY_SQL, (head_id, limit, limit)).fetchall()

    async def reindex_search(self) -> int:
        """Backfill or refresh search-index rows for stored entries missing from the current index version."""
        if not self._search_index:
            raise UserError('`reindex_search()` requires `SqliteConversationStore(search_index=True)`.')
        indexed = 0
        unreadable = 0
        after_id: str | None = None
        while True:
            batch = await anyio.to_thread.run_sync(self._sync_unindexed_entries, after_id)
            if not batch:
                if unreadable:
                    _logger.warning(
                        'Indexed %d unreadable entries as empty during search reindex; they will not match searches.',
                        unreadable,
                    )
                return indexed
            after_id = batch[-1][0]
            entries, unreadable_rows = await self._load_reindex_entries(batch)
            unreadable += len(unreadable_rows)
            rows = await anyio.to_thread.run_sync(index_entries, entries)
            rows.extend(unreadable_rows)
            indexed += await anyio.to_thread.run_sync(self._sync_upsert_reindexed, rows)

    async def _load_reindex_entries(
        self, batch: Sequence[tuple[str, str | None, str]]
    ) -> tuple[list[ConversationEntry], list[IndexedEntryRow]]:
        entries: list[ConversationEntry] = []
        unreadable_rows: list[IndexedEntryRow] = []
        for entry_id, parent_id, raw_message in batch:
            try:
                message = await load_message(raw_message, media_store=self._media_store)
            except (ValueError, ValidationError, OSError) as error:
                _logger.warning(
                    'Indexing unreadable entry %s as empty during search reindex (%s).',
                    entry_id,
                    type(error).__name__,
                )
                unreadable_rows.append(
                    IndexedEntryRow(
                        entry_id=entry_id, created_at=None, run_id=None, doc_len=0, tokens='', unique_tokens=[]
                    )
                )
                continue
            entries.append(ConversationEntry(id=entry_id, parent_id=parent_id, message=message))
        return entries, unreadable_rows

    def _sync_unindexed_entries(self, after_id: str | None) -> list[tuple[str, str | None, str]]:
        with self._connected() as conn:
            if after_id is None:
                return conn.execute(
                    'SELECT e.id, e.parent_id, m.message '
                    'FROM conversation_entries e '
                    'JOIN conversation_messages m ON m.sha256 = e.sha256 '
                    'LEFT JOIN conversation_entry_search s ON s.entry_id = e.id '
                    'WHERE s.entry_id IS NULL OR s.version != ? '
                    'ORDER BY e.id LIMIT ?',
                    (search_index_version(), _REINDEX_BATCH),
                ).fetchall()
            return conn.execute(
                'SELECT e.id, e.parent_id, m.message '
                'FROM conversation_entries e '
                'JOIN conversation_messages m ON m.sha256 = e.sha256 '
                'LEFT JOIN conversation_entry_search s ON s.entry_id = e.id '
                'WHERE e.id > ? AND (s.entry_id IS NULL OR s.version != ?) '
                'ORDER BY e.id LIMIT ?',
                (after_id, search_index_version(), _REINDEX_BATCH),
            ).fetchall()

    def _sync_upsert_reindexed(self, rows: Sequence[IndexedEntryRow]) -> int:
        written = 0
        with (
            self._connected() as conn,
            _atomically(conn, store_owned=self._connection is None, begin='BEGIN IMMEDIATE'),
        ):
            for item in rows:
                inserted = conn.execute(
                    _REINDEX_UPSERT_ROW,
                    (
                        None if item.created_at is None else item.created_at.timestamp(),
                        item.run_id,
                        item.doc_len,
                        item.tokens,
                        search_index_version(),
                        item.entry_id,
                    ),
                ).fetchone()
                if inserted is not None:
                    _sqlite_replace_state_rows(conn, item)
                    written += 1
        return written


def _index_serialized(entries: Sequence[ConversationEntry], serialized: Sequence[object]) -> list[IndexedEntryRow]:
    return index_entries(redact_entries_for_indexing(entries, serialized))


class _SqliteSearchBackend:
    """`IndexedSearchBackend` for `SqliteConversationStore(search_index=True)`."""

    def __init__(
        self,
        *,
        connected: Callable[[], AbstractContextManager[sqlite3.Connection]],
        store_owned: bool,
    ) -> None:
        self._connect = connected
        self._store_owned = store_owned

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
        return await anyio.to_thread.run_sync(
            self._sync_query, query_terms, scope, conversation_id, run_id, since, until
        )

    def _sync_query(
        self,
        query_terms: Sequence[str],
        scope: str | None,
        conversation_id: str | None,
        run_id: str | None,
        since: float | None,
        until: float | None,
    ) -> IndexedSearchResult:
        multi_terms = list(query_terms) if len(query_terms) > 1 else []
        with self._connect() as conn, _atomically(conn, store_owned=self._store_owned):
            _sqlite_materialize_live(conn, scope, conversation_id)
            try:
                indexed_live, total_live, searchable_live, sum_doc_len = _sqlite_index_stats(conn, run_id, since, until)
                if not query_terms:
                    return IndexedSearchResult(
                        candidates=[],
                        indexed_live=indexed_live,
                        total_live=total_live,
                        searchable_live=searchable_live,
                        sum_doc_len=sum_doc_len,
                    )
                surviving_state, extra_searchable, extra_doc_len = _sqlite_matching_state(
                    conn,
                    query_terms,
                    scope=scope,
                    conversation_id=conversation_id,
                    run_id=run_id,
                    since=since,
                    until=until,
                )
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
                term_dfs = _sqlite_term_dfs(conn, run_id, since, until, multi_terms)
                weighted_terms = idf_weights(multi_terms, term_dfs, searchable_live)
                rows = (
                    []
                    if multi_terms and not weighted_terms
                    else _sqlite_index_candidates(conn, query_terms, run_id, since, until, weighted_terms)
                )
            finally:
                conn.execute('DELETE FROM temp._pai_search_live')
        base_candidates = [
            IndexedEntryCandidate(entry_id=str(entry_id), tokens=str(tokens)) for entry_id, tokens in rows
        ]
        base_term_dfs = dict(zip(multi_terms, term_dfs, strict=True)) if multi_terms else None
        candidates, merged_term_dfs = merge_state_into_search_result(
            base_candidates,
            query_terms=query_terms,
            surviving_state=surviving_state,
            base_term_dfs=base_term_dfs,
            searchable_live=searchable_live,
            max_candidates=MAX_INDEX_CANDIDATES,
        )
        return IndexedSearchResult(
            candidates=candidates,
            indexed_live=indexed_live,
            total_live=total_live,
            searchable_live=searchable_live,
            sum_doc_len=sum_doc_len,
            term_dfs=merged_term_dfs,
        )

    async def owning_conversations(
        self,
        entry_ids: Sequence[str],
        *,
        scope: str | None,
    ) -> dict[str, str]:
        return await anyio.to_thread.run_sync(self._sync_owning_conversations, entry_ids, scope)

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
        return await anyio.to_thread.run_sync(
            self._sync_browse_conversations,
            scope,
            conversation_id,
            since,
            until,
            before,
            before_conversation_id,
            limit,
        )

    def _sync_browse_conversations(
        self,
        scope: str | None,
        conversation_id: str | None,
        since: float | None,
        until: float | None,
        before: float | None,
        before_conversation_id: str | None,
        limit: int,
    ) -> tuple[list[str], bool] | None:
        version = search_index_version()
        where_sql, rec_args = _sqlite_record_filters(scope, conversation_id)
        with self._connect() as conn, _atomically(conn, store_owned=self._store_owned):
            _sqlite_materialize_live(conn, scope, conversation_id)
            try:
                counts = conn.execute(
                    'SELECT COUNT(*), COALESCE(SUM(CASE WHEN s.version = ? THEN 1 ELSE 0 END), 0) '
                    'FROM temp._pai_search_live live LEFT JOIN conversation_entry_search s ON s.entry_id = live.id',
                    (version,),
                ).fetchone()
                if int(counts[0]) != int(counts[1]):
                    return None
                having_sql, order_sql, extra_args = _sqlite_browse_having_and_order(
                    since, until, before, before_conversation_id
                )
                args: list[object] = [*rec_args, version, *extra_args, limit + 1]
                rows = conn.execute(
                    'WITH RECURSIVE chain (conversation_id, updated_at, id) AS ('
                    f'SELECT conversation_id, updated_at, head_id FROM conversation_records WHERE {where_sql} '
                    'UNION '
                    'SELECT c.conversation_id, c.updated_at, e.parent_id '
                    'FROM conversation_entries e JOIN chain c ON e.id = c.id '
                    'WHERE e.parent_id IS NOT NULL) '
                    'SELECT c.conversation_id '
                    'FROM chain c JOIN conversation_entry_search s ON s.entry_id = c.id '
                    'WHERE s.version = ? '
                    f'GROUP BY c.conversation_id{having_sql} '
                    f'ORDER BY {order_sql}, MAX(c.updated_at) DESC, c.conversation_id DESC '
                    'LIMIT ?',
                    args,
                ).fetchall()
            finally:
                conn.execute('DELETE FROM temp._pai_search_live')
        ids = [str(r[0]) for r in rows]
        return ids[:limit], len(ids) > limit

    def _sync_owning_conversations(self, entry_ids: Sequence[str], scope: str | None) -> dict[str, str]:
        assert entry_ids
        scope_filter = ' WHERE r.scope = ?' if scope is not None else ''
        args: list[object] = [json.dumps(list(entry_ids))]
        if scope is not None:
            args.append(scope)
        with self._connect() as conn:
            rows = conn.execute(
                'WITH RECURSIVE down (target_id, id) AS ('
                'SELECT value, value FROM json_each(?) '
                'UNION '
                'SELECT d.target_id, e.id FROM conversation_entries e JOIN down d ON e.parent_id = d.id) '
                'SELECT d.target_id, r.conversation_id '
                f'FROM down d JOIN conversation_records r ON r.head_id = d.id{scope_filter} '
                'ORDER BY r.updated_at DESC, r.conversation_id DESC',
                args,
            ).fetchall()
        owners: dict[str, str] = {}
        for target_id, conversation_id in rows:
            owners.setdefault(str(target_id), str(conversation_id))
        return owners


def _state_row_params(
    statements: Sequence[IndexedStateRow],
) -> list[tuple[str, int, str, str, str, str, int, int, str]]:
    return [
        (
            stmt.entry_id,
            stmt.ordinal,
            stmt.record_id,
            stmt.state_kind,
            stmt.state_key,
            stmt.on_change,
            int(stmt.withdrawn),
            stmt.doc_len,
            stmt.tokens,
        )
        for stmt in statements
    ]


def _sqlite_upsert_search_rows(conn: sqlite3.Connection, indexed: Sequence[IndexedEntryRow]) -> None:
    conn.executemany(
        _UPSERT_SEARCH_ROW,
        [
            (
                item.entry_id,
                None if item.created_at is None else item.created_at.timestamp(),
                item.run_id,
                item.doc_len,
                item.tokens,
                search_index_version(),
            )
            for item in indexed
        ],
    )
    state_params = _state_row_params([stmt for item in indexed for stmt in item.statements])
    if state_params:
        conn.executemany(_UPSERT_STATE_ROW, state_params)


def _sqlite_replace_state_rows(conn: sqlite3.Connection, item: IndexedEntryRow) -> None:
    conn.execute('DELETE FROM conversation_entry_search_state WHERE entry_id = ?', (item.entry_id,))
    if item.statements:
        conn.executemany(_UPSERT_STATE_ROW, _state_row_params(item.statements))


def _sqlite_record_filters(scope: str | None, conversation_id: str | None) -> tuple[str, list[object]]:
    conditions = ['head_id IS NOT NULL']
    args: list[object] = []
    if conversation_id is not None:
        conditions.append('conversation_id = ?')
        args.append(conversation_id)
    if scope is not None:
        conditions.append('scope = ?')
        args.append(scope)
    return ' AND '.join(conditions), args


def _sqlite_materialize_live(conn: sqlite3.Connection, scope: str | None, conversation_id: str | None) -> None:
    """Materialize the live in-scope entry id set once per search in a connection-private temp table."""
    where_sql, args = _sqlite_record_filters(scope, conversation_id)
    conn.execute('CREATE TEMP TABLE IF NOT EXISTS _pai_search_live (id TEXT PRIMARY KEY)')
    conn.execute('DELETE FROM temp._pai_search_live')
    conn.execute(
        'INSERT INTO temp._pai_search_live (id) '
        'WITH RECURSIVE live (id) AS ('
        f'SELECT head_id FROM conversation_records WHERE {where_sql} '
        'UNION '
        'SELECT e.parent_id FROM conversation_entries e JOIN live ON e.id = live.id '
        'WHERE e.parent_id IS NOT NULL) '
        'SELECT id FROM live',
        args,
    )


def _sqlite_browse_having_and_order(
    since: float | None,
    until: float | None,
    before: float | None,
    before_conversation_id: str | None = None,
) -> tuple[str, str, list[object]]:
    """Use interval-overlap `HAVING` + bounded `ORDER BY` so straddling turns and `until` pages never drop."""
    having_parts: list[str] = []
    args: list[object] = []
    if since is not None:
        having_parts.append('MAX(s.created_at) >= ?')
        args.append(since)
    if until is not None:
        having_parts.append('MIN(s.created_at) < ?')
        args.append(until)
    if before is not None:
        if before_conversation_id is not None:
            cond = '(s.created_at < ? OR (s.created_at = ? AND c.conversation_id <= ?))'
            having_parts.append(f'MAX(CASE WHEN {cond} OR s.created_at IS NULL THEN 1 ELSE 0 END) = 1')
            args.extend((before, before, before_conversation_id))
            order_sql = f'MAX(CASE WHEN {cond} THEN s.created_at END) DESC NULLS LAST'
            args.extend((before, before, before_conversation_id))
        else:
            having_parts.append('MAX(CASE WHEN s.created_at <= ? OR s.created_at IS NULL THEN 1 ELSE 0 END) = 1')
            args.append(before)
            order_sql = 'MAX(CASE WHEN s.created_at <= ? THEN s.created_at END) DESC NULLS LAST'
            args.append(before)
    elif until is not None:
        order_sql = 'MAX(CASE WHEN s.created_at < ? THEN s.created_at END) DESC NULLS LAST'
        args.append(until)
    else:
        order_sql = 'MAX(s.created_at) DESC NULLS LAST'
    having_sql = f' HAVING {" AND ".join(having_parts)}' if having_parts else ''
    return having_sql, order_sql, args


def _sqlite_entry_filters(run_id: str | None, since: float | None, until: float | None) -> tuple[str, list[object]]:
    parts: list[str] = []
    args: list[object] = []
    if run_id is not None:
        parts.append(' AND s.run_id = ?')
        args.append(run_id)
    if since is not None:
        parts.append(' AND s.created_at >= ?')
        args.append(since)
    if until is not None:
        parts.append(' AND s.created_at < ?')
        args.append(until)
    return ''.join(parts), args


def _sqlite_matching_state(
    conn: sqlite3.Connection,
    query_terms: Sequence[str],
    *,
    scope: str | None,
    conversation_id: str | None,
    run_id: str | None,
    since: float | None,
    until: float | None,
) -> tuple[dict[str, tuple[int, str, int, str]], int, int]:
    entry_filter, entry_args = _sqlite_entry_filters(run_id, since, until)
    match_args: list[object] = [fts5_or_query(query_terms), search_index_version(), *entry_args, MAX_INDEX_CANDIDATES]
    raw_matches = conn.execute(
        'SELECT st.entry_id, st.ordinal, st.record_id, st.state_kind, st.state_key, '
        'st.doc_len, st.tokens, s.doc_len, s.tokens '
        'FROM conversation_entry_search_state_fts '
        'JOIN conversation_entry_search_state st ON st.rowid = conversation_entry_search_state_fts.rowid '
        'JOIN conversation_entry_search s ON s.entry_id = st.entry_id '
        'JOIN temp._pai_search_live live ON live.id = st.entry_id '
        f'WHERE conversation_entry_search_state_fts MATCH ? AND s.version = ?{entry_filter} '
        'ORDER BY s.created_at DESC NULLS LAST, st.entry_id DESC, st.ordinal DESC '
        'LIMIT ?',
        match_args,
    ).fetchall()
    if not raw_matches:
        return {}, 0, 0
    matching_rows = [
        MatchingStateRow(
            entry_id=str(r[0]),
            ordinal=int(r[1]),
            record_id=str(r[2]),
            state_kind=str(r[3]),
            state_key=str(r[4]),
            doc_len=int(r[5]),
            tokens=str(r[6]),
            base_doc_len=int(r[7]),
            base_tokens=str(r[8]),
        )
        for r in raw_matches
    ]
    matching_keys = list(dict.fromkeys((row.state_kind, row.state_key) for row in matching_rows))
    meta_raw = conn.execute(
        '/* pai:state_metadata */ '
        "WITH keys (kind, key) AS (SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]') FROM json_each(?)) "
        'SELECT st.entry_id, st.ordinal, st.record_id, st.state_kind, st.state_key, st.on_change, st.withdrawn '
        'FROM conversation_entry_search_state st '
        'JOIN keys ON st.state_kind = keys.kind AND st.state_key = keys.key '
        'JOIN conversation_entry_search s ON s.entry_id = st.entry_id '
        'JOIN temp._pai_search_live live ON live.id = st.entry_id '
        'WHERE s.version = ?',
        (json.dumps([[kind, key] for kind, key in matching_keys]), search_index_version()),
    ).fetchall()
    metadata_rows = [
        StateMetadataRow(
            entry_id=str(r[0]),
            ordinal=int(r[1]),
            record_id=str(r[2]),
            state_kind=str(r[3]),
            state_key=str(r[4]),
            on_change='rewrite' if str(r[5]) == 'rewrite' else 'append',
            withdrawn=bool(r[6]),
        )
        for r in meta_raw
    ]
    state_entry_ids = list(dict.fromkeys(row.entry_id for row in metadata_rows))
    where_sql, owner_args = _sqlite_record_filters(scope, conversation_id)
    owner_args.append(json.dumps(state_entry_ids))
    owner_rows = conn.execute(
        '/* pai:state_owners */ '
        'WITH RECURSIVE chain (conversation_id, updated_at, id, depth) AS ('
        f'SELECT conversation_id, updated_at, head_id, 0 FROM conversation_records WHERE {where_sql} '
        'UNION ALL '
        'SELECT c.conversation_id, c.updated_at, e.parent_id, c.depth + 1 '
        'FROM conversation_entries e JOIN chain c ON e.id = c.id '
        'WHERE e.parent_id IS NOT NULL) '
        'SELECT c.id, c.conversation_id, c.depth '
        'FROM chain c WHERE c.id IN (SELECT value FROM json_each(?)) '
        'ORDER BY c.updated_at DESC, c.conversation_id DESC',
        owner_args,
    ).fetchall()
    entry_owners = [(str(eid), str(cid), int(depth)) for eid, cid, depth in owner_rows]
    return resolve_matching_state_rows(matching_rows, metadata_rows, entry_owners)


def _sqlite_index_stats(
    conn: sqlite3.Connection, run_id: str | None, since: float | None, until: float | None
) -> tuple[int, int | None, int, int]:
    version = search_index_version()
    entry_filter, entry_args = _sqlite_entry_filters(run_id, since, until)
    if not entry_filter:
        stats_row = conn.execute(
            'SELECT COUNT(*), '
            'COALESCE(SUM(CASE WHEN s.version = ? THEN 1 ELSE 0 END), 0), '
            'COALESCE(SUM(CASE WHEN s.version = ? AND s.doc_len > 0 THEN 1 ELSE 0 END), 0), '
            'COALESCE(SUM(CASE WHEN s.version = ? THEN s.doc_len ELSE 0 END), 0) '
            'FROM temp._pai_search_live live LEFT JOIN conversation_entry_search s ON s.entry_id = live.id',
            (version, version, version),
        ).fetchone()
        return int(stats_row[1]), int(stats_row[0]), int(stats_row[2]), int(stats_row[3])
    cond = f's.version = ?{entry_filter}'
    args: list[object] = [version, version, *entry_args, version, *entry_args, version, *entry_args]
    stats_row = conn.execute(
        'SELECT COUNT(*), '
        'COALESCE(SUM(CASE WHEN s.version = ? THEN 1 ELSE 0 END), 0), '
        f'COALESCE(SUM(CASE WHEN {cond} THEN 1 ELSE 0 END), 0), '
        f'COALESCE(SUM(CASE WHEN {cond} AND s.doc_len > 0 THEN 1 ELSE 0 END), 0), '
        f'COALESCE(SUM(CASE WHEN {cond} THEN s.doc_len ELSE 0 END), 0) '
        'FROM temp._pai_search_live live LEFT JOIN conversation_entry_search s ON s.entry_id = live.id',
        args,
    ).fetchone()
    total_live_all = int(stats_row[0])
    all_indexed_live = int(stats_row[1])
    indexed_live = int(stats_row[2])
    total_live = indexed_live if all_indexed_live == total_live_all else None
    return indexed_live, total_live, int(stats_row[3]), int(stats_row[4])


def _sqlite_term_dfs(
    conn: sqlite3.Connection, run_id: str | None, since: float | None, until: float | None, terms: Sequence[str]
) -> list[int]:
    """Count in-scope live entries matching each term via the FTS5 index (never scanning non-matching rows)."""
    entry_filter, entry_args = _sqlite_entry_filters(run_id, since, until)
    sql = (
        'SELECT COUNT(*) '
        'FROM conversation_entry_search_fts '
        'JOIN conversation_entry_search s ON s.rowid = conversation_entry_search_fts.rowid '
        'JOIN temp._pai_search_live live ON live.id = s.entry_id '
        f'WHERE conversation_entry_search_fts MATCH ? AND s.version = ?{entry_filter}'
    )
    version = search_index_version()
    dfs: list[int] = []
    for term in terms:
        args: list[object] = [fts5_or_query((term,)), version, *entry_args]
        dfs.append(int(conn.execute(sql, args).fetchone()[0]))
    return dfs


def _sqlite_index_candidates(
    conn: sqlite3.Connection,
    query_terms: Sequence[str],
    run_id: str | None,
    since: float | None,
    until: float | None,
    weighted_terms: Sequence[tuple[str, float]],
) -> list[tuple[object, object]]:
    # Order Stage-1 candidates strictly by in-scope IDF weights (never global FTS5 `bm25()`, which reads
    # corpus statistics across all tenants and could leak cross-tenant term presence via tie-breaking or cutoff).
    entry_filter, entry_args = _sqlite_entry_filters(run_id, since, until)
    cand_args: list[object] = [fts5_or_query(query_terms), search_index_version(), *entry_args]
    order_prefix = ''
    if len(weighted_terms) > 1:
        score_terms: list[str] = []
        for term, idf in weighted_terms:
            score_terms.append("CASE WHEN instr(' ' || s.tokens || ' ', ?) > 0 THEN ? ELSE 0.0 END")
            cand_args.extend((f' {term} ', idf))
        order_prefix = f'({" + ".join(score_terms)}) DESC, '
    cand_args.append(MAX_INDEX_CANDIDATES)
    return conn.execute(
        'SELECT s.entry_id, s.tokens '
        'FROM conversation_entry_search_fts '
        'JOIN conversation_entry_search s ON s.rowid = conversation_entry_search_fts.rowid '
        'JOIN temp._pai_search_live live ON live.id = s.entry_id '
        f'WHERE conversation_entry_search_fts MATCH ? AND s.version = ?{entry_filter} '
        f'ORDER BY {order_prefix}s.created_at DESC NULLS LAST, s.entry_id DESC '
        'LIMIT ?',
        cand_args,
    ).fetchall()


def _release(conn: sqlite3.Connection, entry_id: str | None) -> None:
    """Delete `entry_id` and its ancestors, up to the first one another record's history or branch still reaches.

    That's a record's head, the last entry of a branch a record lists, or an entry with another child. A
    message no remaining entry holds goes too.
    """
    while entry_id is not None:
        deleted = conn.execute(
            'DELETE FROM conversation_entries WHERE id = ? '
            'AND NOT EXISTS (SELECT 1 FROM conversation_records WHERE head_id = ?) '
            'AND NOT EXISTS (SELECT 1 FROM conversation_branches WHERE entry_id = ?) '
            'AND NOT EXISTS (SELECT 1 FROM conversation_entries WHERE parent_id = ?) '
            'RETURNING parent_id, sha256',
            (entry_id, entry_id, entry_id, entry_id),
        ).fetchone()
        if deleted is None:
            break
        entry_id, sha256 = deleted
        conn.execute(
            'DELETE FROM conversation_messages WHERE sha256 = ? '
            'AND NOT EXISTS (SELECT 1 FROM conversation_entries WHERE sha256 = ?)',
            (sha256, sha256),
        )


class _LockedSqliteMediaStore(SqliteMediaStore):
    """A `SqliteMediaStore` on a caller-owned connection the conversation store shares, under the store's lock.

    Media is stored before a save takes the lock, so without it a save's media could run on the connection
    in the middle of another save's transaction.
    """

    def __init__(self, *, connection: sqlite3.Connection | None, lock: threading.Lock) -> None:
        super().__init__(connection=connection)
        self._lock = lock

    def _open(self) -> sqlite3.Connection:
        self._lock.acquire()
        return super()._open()

    def _maybe_close(self, conn: sqlite3.Connection) -> None:
        try:
            super()._maybe_close(conn)
        finally:
            self._lock.release()
