"""`SqliteIndexedHistorySource`: search through an FTS5 index kept in the database a `SqliteStepStore` writes.

The index stores no messages: one row per message of each run's durable record, holding the keys that identify the message, and
one document per distinct message, holding the words the search ranks. The messages around a match are reloaded from the
store, so binary content is not copied into the index. A search refreshes a run's rows when the
run's `complete` snapshots changed since they were indexed, so the write path needs no hook, and a
database written before the index existed is indexed by its first search.

FTS5 `MATCH` only finds the candidate messages. Ranking is BM25 over the in-scope corpus: FTS5's own
`bm25()` takes its statistics from the whole table, every conversation in the store.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from typing import TypeVar

import anyio.to_thread

from pydantic_ai import __version__ as pydantic_ai_version
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import InstructionDeltaPart, ModelMessage, ModelRequest
from pydantic_ai_harness._history_bm25 import Bm25Params, bm25_scores, tokenize
from pydantic_ai_harness._version import harness_version
from pydantic_ai_harness.conversation_search._source import HistoryMatch, SnapshotHistorySource, message_hash
from pydantic_ai_harness.conversation_search._toolset import DEFAULT_BM25_B, DEFAULT_BM25_K1, format_message
from pydantic_ai_harness.step_persistence import RunRecord, SqliteStepStore

T = TypeVar('T')

_FORMAT_VERSION = f'1 pydantic-ai {pydantic_ai_version} pydantic-ai-harness {harness_version()}'
"""Stored with each indexed run, so an upgrade rebuilds rows tokenized and hashed by other code.

Bump the leading number when the rows, the rendering or the dedup keys change without a release.
"""

_State = tuple[str, int, int]
"""A run's registration (conversation, registration id, start), max `complete` snapshot `seq`, and their count."""

_CURRENT_STATE = (
    'SELECT r.run_id, json_array(r.conversation_id, r.registration_id, r.started_at), COALESCE(MAX(s.seq), 0), '
    "COUNT(s.seq) FROM runs r LEFT JOIN snapshots s ON s.run_id = r.run_id AND s.state = 'complete' "
    'WHERE r.run_id IN (SELECT value FROM json_each(?)) GROUP BY r.run_id'
)
"""Each registered run's `_State`. A run deleted and its id reused gets a new registration, so it never matches."""

_TABLES = (
    'CREATE TABLE IF NOT EXISTS conversation_search_runs ('
    'run_id TEXT PRIMARY KEY, registration TEXT NOT NULL, snapshot_seq INTEGER NOT NULL, '
    'snapshot_count INTEGER NOT NULL, format_version TEXT NOT NULL) WITHOUT ROWID',
    # A run that continues a conversation repeats its earlier messages, so each run's rows only
    # point at the document that holds a message's words, which are stored once.
    'CREATE TABLE IF NOT EXISTS conversation_search_documents ('
    'id INTEGER PRIMARY KEY, hash TEXT NOT NULL, deltas TEXT NOT NULL, length INTEGER NOT NULL, '
    'words TEXT NOT NULL, UNIQUE (hash, deltas))',
    'CREATE TABLE IF NOT EXISTS conversation_search_messages ('
    'run_id TEXT NOT NULL, position INTEGER NOT NULL, hash TEXT NOT NULL, deltas TEXT NOT NULL, '
    'PRIMARY KEY (run_id, position)) WITHOUT ROWID',
    'CREATE INDEX IF NOT EXISTS conversation_search_messages_document ON conversation_search_messages (hash, deltas)',
)

_CREATE_FTS_TABLE = (
    'CREATE VIRTUAL TABLE IF NOT EXISTS conversation_search_fts USING fts5(words, '
    "content='conversation_search_documents', content_rowid='id', "
    'tokenize="unicode61 remove_diacritics 0 tokenchars \'_\'")'
)
"""The external-content FTS5 table over `conversation_search_documents.words`.

`MATCH` must find exactly the messages holding a word the toolset scores, so the table indexes the
toolset's own words, space separated, instead of the text: FTS5's tokenizer draws other word
boundaries (combining marks and private-use characters stay inside its tokens). Each query word is
an FTS5 string that FTS5 tokenizes as it tokenized the same word in a message, so the two match.
"""

_TRIGGERS = (
    'CREATE TRIGGER IF NOT EXISTS conversation_search_documents_insert '
    'AFTER INSERT ON conversation_search_documents BEGIN '
    'INSERT INTO conversation_search_fts (rowid, words) VALUES (NEW.id, NEW.words); END',
    'CREATE TRIGGER IF NOT EXISTS conversation_search_documents_update '
    'AFTER UPDATE OF words, length ON conversation_search_documents BEGIN '
    'INSERT INTO conversation_search_fts (conversation_search_fts, rowid, words) '
    "VALUES ('delete', OLD.id, OLD.words); "
    'INSERT INTO conversation_search_fts (rowid, words) VALUES (NEW.id, NEW.words); END',
    'CREATE TRIGGER IF NOT EXISTS conversation_search_documents_delete '
    'AFTER DELETE ON conversation_search_documents BEGIN '
    'INSERT INTO conversation_search_fts (conversation_search_fts, rowid, words) '
    "VALUES ('delete', OLD.id, OLD.words); END",
    # A document no run points at any more is dropped, so deleting a run removes its text unless another run holds it.
    'CREATE TRIGGER IF NOT EXISTS conversation_search_messages_delete '
    'AFTER DELETE ON conversation_search_messages BEGIN '
    'DELETE FROM conversation_search_documents WHERE hash = OLD.hash AND deltas = OLD.deltas '
    'AND NOT EXISTS (SELECT 1 FROM conversation_search_messages WHERE hash = OLD.hash AND deltas = OLD.deltas); END',
    # Deleting a run (as deleting a saved conversation does) removes its text from the index too.
    'CREATE TRIGGER IF NOT EXISTS conversation_search_runs_delete AFTER DELETE ON runs BEGIN '
    'DELETE FROM conversation_search_messages WHERE run_id = OLD.run_id; '
    'DELETE FROM conversation_search_runs WHERE run_id = OLD.run_id; END',
)

_SCHEMA_OBJECTS = (
    'conversation_search_runs',
    'conversation_search_documents',
    'conversation_search_messages',
    'conversation_search_messages_document',
    'conversation_search_fts',
    'conversation_search_documents_insert',
    'conversation_search_documents_update',
    'conversation_search_documents_delete',
    'conversation_search_messages_delete',
    'conversation_search_runs_delete',
)


def _fts5_available() -> bool:
    with closing(sqlite3.connect(':memory:')) as conn:
        return bool(conn.execute("SELECT sqlite_compileoption_used('ENABLE_FTS5')").fetchone()[0])


_FTS5_AVAILABLE = _fts5_available()
"""Read once at import, so building a source inside a running event loop does no SQLite work."""


@dataclass(frozen=True, kw_only=True)
class _IndexedMessage:
    """One message as the index stores it."""

    hash: str
    """`message_hash` of the message, for the inherited-history dedup."""
    deltas: str
    """Keys of the instruction changes the message carries, space separated."""
    words: str
    """The words the search ranks, space separated."""
    length: int
    """How many `words` there are, for BM25 length normalization."""


def _delta_keys(message: ModelMessage) -> str:
    """Keys of the instruction changes `message` carries, which `message_hash` leaves out.

    Built from the fields that define a change, not its `repr`: the index stores these keys, so
    they must match the ones a later pydantic-ai release computes for the same change.
    """
    if not isinstance(message, ModelRequest):
        return ''
    return ' '.join(
        hashlib.sha256(json.dumps([str(part.id), part.content, part.base_hash, part.authority]).encode()).hexdigest()
        for part in message.parts
        if isinstance(part, InstructionDeltaPart)
    )


def _indexed(history: list[ModelMessage]) -> list[_IndexedMessage]:
    """A run's record as the index stores it."""
    indexed: list[_IndexedMessage] = []
    for message in history:
        words = tokenize(format_message(message, terms=None))
        indexed.append(
            _IndexedMessage(
                hash=message_hash(message),
                deltas=_delta_keys(message),
                words=' '.join(words),
                length=len(words),
            )
        )
    return indexed


def _searchable_spans(keys: Mapping[str, list[tuple[str, str]]]) -> dict[str, int]:
    """The position each run's searchable messages start at, given `(hash, delta keys)` per message.

    The same rule the scan applies: runs arrive in `started_at` order, and the leading messages an
    earlier run already holds, without a new instruction change, are inherited history. A run holding
    nothing else is left out.
    """
    seen: dict[str, frozenset[str]] = {}
    spans: dict[str, int] = {}
    for run_id, messages in keys.items():
        inherited = 0
        for key, deltas in messages:
            if key not in seen or not frozenset(deltas.split()) <= seen[key]:
                break
            inherited += 1
        seen.update((key, frozenset(deltas.split())) for key, deltas in messages)
        if inherited < len(messages):
            spans[run_id] = inherited
    return spans


def _ids(run_ids: Sequence[str]) -> str:
    return json.dumps(list(run_ids))


@contextmanager
def _transaction(conn: sqlite3.Connection, begin: str) -> Generator[None]:
    """Run the statements inside as one transaction.

    On some errors (a full disk, an I/O error) SQLite rolls the whole transaction back itself, so
    there is nothing left to roll back, and the original error is the one raised.
    """
    conn.execute(begin)
    try:
        yield
        # A `COMMIT` that fails (a reader holding the database busy) leaves the transaction open.
        conn.execute('COMMIT')
    except BaseException:
        if conn.in_transaction:
            conn.execute('ROLLBACK')
        raise


class _IndexReader:
    """Queries the index inside one read transaction, so every query sees the same rows."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def message_keys(self, owners: Mapping[str, str | None]) -> dict[str, list[tuple[str, str]]]:
        """Each run's `(hash, deltas)` per message, in message order, given run id to `conversation_id`.

        A run no longer registered under that conversation has none: its id may have been deleted and
        reused elsewhere since the caller scoped its runs.
        """
        keys: dict[str, list[tuple[str, str]]] = {run_id: [] for run_id in owners}
        for run_id, key, deltas in self._conn.execute(
            'SELECT m.run_id, m.hash, m.deltas FROM conversation_search_messages m '
            'JOIN json_each(?) s ON s.key = m.run_id JOIN runs r ON r.run_id = m.run_id '
            'WHERE r.conversation_id IS s.value ORDER BY m.run_id, m.position',
            (json.dumps(dict(owners)),),
        ):
            keys[run_id].append((key, deltas))
        return keys

    def total_length(self, spans: Mapping[str, int]) -> float:
        """Summed token count of the messages in `spans` (run id to the position its corpus starts at)."""
        (total,) = self._conn.execute(
            'SELECT TOTAL(d.length) FROM conversation_search_messages m '
            'JOIN conversation_search_documents d ON d.hash = m.hash AND d.deltas = m.deltas '
            'JOIN json_each(?) s ON s.key = m.run_id WHERE m.position >= s.value',
            (json.dumps(dict(spans)),),
        ).fetchone()
        return total

    def candidates(self, terms: Sequence[str], spans: Mapping[str, int]) -> list[tuple[str, int, str]]:
        """`(run_id, position, words)` of each message in `spans` holding one of `terms`.

        The scope join runs inside the query, so a message outside `spans` never leaves SQLite.
        Each term is an FTS5 string, so query syntax in it (`AND`, `NEAR`, `*`, `^`, `:`, quotes)
        is matched as text instead of being interpreted.
        """
        return self._conn.execute(
            'SELECT m.run_id, m.position, d.words FROM conversation_search_fts f '
            'JOIN conversation_search_documents d ON d.id = f.rowid '
            'JOIN conversation_search_messages m ON m.hash = d.hash AND m.deltas = d.deltas '
            'JOIN json_each(?) s ON s.key = m.run_id '
            'WHERE conversation_search_fts MATCH ? AND m.position >= s.value',
            (json.dumps(dict(spans)), ' OR '.join('"' + term.replace('"', '""') + '"' for term in terms)),
        ).fetchall()

    def registrations(self, run_ids: Sequence[str]) -> dict[str, str]:
        """Each still-registered run's registration."""
        return {
            run_id: registration for run_id, registration, _, _ in self._conn.execute(_CURRENT_STATE, (_ids(run_ids),))
        }


class _SqliteSearchIndex:
    """The FTS5 index in a `SqliteStepStore`'s database."""

    def __init__(self, store: SqliteStepStore) -> None:
        self._store = store
        self._ready = False

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        with self._store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            self._prepare(conn)
            yield conn

    def _prepare(self, conn: sqlite3.Connection) -> None:
        """Create the index on first use."""
        if self._ready:
            return
        (present,) = conn.execute(
            'SELECT COUNT(*) FROM sqlite_master WHERE name IN (SELECT value FROM json_each(?))',
            (_ids(_SCHEMA_OBJECTS),),
        ).fetchone()
        # Checked first so a reader takes no write lock once the index exists.
        if present != len(_SCHEMA_OBJECTS):
            with _transaction(conn, 'BEGIN IMMEDIATE'):
                for statement in (*_TABLES, _CREATE_FTS_TABLE, *_TRIGGERS):
                    conn.execute(statement)
        self._ready = True

    async def refresh(self, run_ids: Sequence[str], load: Callable[[str], Awaitable[list[_IndexedMessage]]]) -> None:
        """Re-index each of `run_ids` whose registration or `complete` snapshots changed since it was indexed.

        `load` renders a run's current record. Each run is written in its own short
        transaction, so indexing a large database does not hold the write lock other
        processes' snapshot saves wait on.
        """
        stale = await anyio.to_thread.run_sync(self._sync_stale, list(run_ids))
        for run_id, state in stale.items():
            messages = await load(run_id)
            await anyio.to_thread.run_sync(self._sync_replace, run_id, state, messages)

    def _sync_stale(self, run_ids: list[str]) -> dict[str, _State]:
        with self._connect() as conn:
            current: dict[str, _State] = {
                run_id: (registration, seq, count)
                for run_id, registration, seq, count in conn.execute(_CURRENT_STATE, (_ids(run_ids),))
            }
            indexed: dict[str, tuple[str, int, int, str]] = {
                run_id: (registration, seq, count, version)
                for run_id, registration, seq, count, version in conn.execute(
                    'SELECT run_id, registration, snapshot_seq, snapshot_count, format_version '
                    'FROM conversation_search_runs WHERE run_id IN (SELECT value FROM json_each(?))',
                    (_ids(run_ids),),
                )
            }
        return {run_id: state for run_id, state in current.items() if indexed.get(run_id) != (*state, _FORMAT_VERSION)}

    def _sync_replace(self, run_id: str, state: _State, messages: list[_IndexedMessage]) -> None:
        with self._connect() as conn, _transaction(conn, 'BEGIN IMMEDIATE'):
            # Another process may have indexed this state, or a newer one that is now current,
            # while `messages` loaded; or deleted the run, whose text must not come back, even
            # under a new run that reuses its id.
            indexed = conn.execute(
                'SELECT registration, snapshot_seq, snapshot_count, format_version '
                'FROM conversation_search_runs WHERE run_id = ?',
                (run_id,),
            ).fetchone()
            current = conn.execute(_CURRENT_STATE, (_ids([run_id]),)).fetchone()
            if current is None or current[1] != state[0]:
                return
            if indexed in ((*state, _FORMAT_VERSION), (*current[1:], _FORMAT_VERSION)):
                return
            conn.execute('DELETE FROM conversation_search_messages WHERE run_id = ?', (run_id,))
            conn.executemany(
                # A document other runs hold keeps its row, so a rebuild after an upgrade refreshes its words.
                'INSERT INTO conversation_search_documents (hash, deltas, length, words) VALUES (?, ?, ?, ?) '
                'ON CONFLICT (hash, deltas) DO UPDATE SET words = excluded.words, length = excluded.length '
                'WHERE words IS NOT excluded.words OR length IS NOT excluded.length',
                [(m.hash, m.deltas, m.length, m.words) for m in messages],
            )
            conn.executemany(
                'INSERT INTO conversation_search_messages (run_id, position, hash, deltas) VALUES (?, ?, ?, ?)',
                [(run_id, position, m.hash, m.deltas) for position, m in enumerate(messages)],
            )
            conn.execute(
                'INSERT OR REPLACE INTO conversation_search_runs '
                '(run_id, registration, snapshot_seq, snapshot_count, format_version) VALUES (?, ?, ?, ?, ?)',
                (run_id, *state, _FORMAT_VERSION),
            )

    async def read(self, query: Callable[[_IndexReader], T]) -> T:
        """Run `query` against the index in one read transaction, on a worker thread."""
        return await anyio.to_thread.run_sync(self._sync_read, query)

    def _sync_read(self, query: Callable[[_IndexReader], T]) -> T:
        with self._connect() as conn, _transaction(conn, 'BEGIN'):
            return query(_IndexReader(conn))


@dataclass(frozen=True, kw_only=True)
class _Window:
    """Where a match and its context sit, and what identifies them when the run is reloaded."""

    run: RunRecord
    registration: str
    start: int
    keys: list[tuple[str, str]]
    """`(hash, delta keys)` of each message in the window."""


def _matches(
    reader: _IndexReader, runs: list[RunRecord], terms: list[str], limit: int, context_lines: int
) -> list[_Window]:
    """Rank the in-scope messages holding one of `terms` and return the windows around the best."""
    keys = reader.message_keys({run.run_id: run.conversation_id for run in runs})
    spans = _searchable_spans(keys)
    n = sum(len(keys[run_id]) - start for run_id, start in spans.items())
    if n == 0:
        return []
    by_run = {run.run_id: run for run in runs}
    order = {run_id: index for index, run_id in enumerate(spans)}
    candidates = sorted(reader.candidates(terms, spans), key=lambda row: (order[row[0]], row[1]))
    ranked = bm25_scores(
        terms,
        [Counter(words.split(' ')) for _, _, words in candidates],
        n,
        reader.total_length(spans) / n,
        Bm25Params(k1=DEFAULT_BM25_K1, b=DEFAULT_BM25_B),
    )
    registrations = reader.registrations(list(spans))
    windows: list[_Window] = []
    shown: set[tuple[str, int]] = set()
    for index, _ in ranked:
        if len(windows) == limit:
            break
        run_id, position, _ = candidates[index]
        if (run_id, position) in shown:
            continue
        start = max(spans[run_id], position - context_lines)
        end = min(len(keys[run_id]), position + context_lines + 1)
        # A later match inside this window would repeat the same lines.
        shown.update((run_id, shown_position) for shown_position in range(start, end))
        windows.append(
            _Window(run=by_run[run_id], registration=registrations[run_id], start=start, keys=keys[run_id][start:end])
        )
    return windows


class SqliteIndexedHistorySource:
    """A `SearchableHistorySource` over a `SqliteStepStore`, with an FTS5 index in the store's database.

    Pass it to `ConversationSearch` instead of `SnapshotHistorySource(store)` to search the whole
    history without loading and ranking every run on each call.
    """

    def __init__(self, store: SqliteStepStore) -> None:
        # Exact type only: the index rows are shared by every source on the database, so a store
        # that changes what a run's history holds (to redact it, say) must not read or fill them.
        if type(store) is not SqliteStepStore:
            raise UserError(f'`SqliteIndexedHistorySource` needs a `SqliteStepStore`, not `{type(store).__name__}`.')
        if store._connection is not None:  # pyright: ignore[reportPrivateUsage]
            # The index's transactions would take in the snapshot saves of runs sharing the connection.
            raise UserError('`SqliteIndexedHistorySource` needs a store created with `database=`, not `connection=`.')
        if not store._text_in_database:  # pyright: ignore[reportPrivateUsage]
            # The index would copy text the media store keeps outside the database into it.
            raise UserError('`SqliteIndexedHistorySource` needs a store with the default `media_store` or `None`.')
        # Every CI Python links a SQLite with FTS5.
        if not _FTS5_AVAILABLE:  # pragma: no cover
            raise UserError('`SqliteIndexedHistorySource` needs SQLite built with FTS5, which this Python lacks.')
        self._store = store
        self._history = SnapshotHistorySource(store)
        self._index = _SqliteSearchIndex(store)

    async def search(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> list[HistoryMatch]:
        """Return up to `limit` BM25-ranked matches for `query`, indexing runs that changed first."""
        runs = await self._store.list_runs(conversation_id=conversation_id)
        if run_id is not None:
            runs = [run for run in runs if run.run_id == run_id]
        # SQLite before 3.42 cuts a JSON string at a NUL, which would let one run id select another's rows.
        if any('\x00' in run.run_id for run in runs):
            raise ValueError('`SqliteIndexedHistorySource` cannot search a run id holding a NUL character.')
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms:
            return []
        await self._index.refresh([run.run_id for run in runs], self._load)
        windows = await self._index.read(lambda reader: _matches(reader, runs, terms, limit, context_lines))
        return await self._reload(windows)

    async def _reload(self, windows: list[_Window]) -> list[HistoryMatch]:
        """Load each window's messages from the store, dropping a window whose run changed since it was ranked."""
        run_ids = list(dict.fromkeys(window.run.run_id for window in windows))
        histories = {run_id: await self._history.run_history(run_id=run_id) for run_id in run_ids}
        # Read after the histories, so a run id reused before or during the reload is caught.
        registrations = await self._index.read(lambda reader: reader.registrations(run_ids))
        matches: list[HistoryMatch] = []
        for window in windows:
            run_id = window.run.run_id
            messages = histories[run_id][window.start : window.start + len(window.keys)]
            keys = [(message_hash(message), _delta_keys(message)) for message in messages]
            if keys != window.keys or registrations.get(run_id) != window.registration:
                continue
            matches.append(
                HistoryMatch(
                    messages=messages,
                    conversation_id=window.run.conversation_id,
                    run_id=run_id,
                    first_index=window.start,
                )
            )
        return matches

    async def _load(self, run_id: str) -> list[_IndexedMessage]:
        # Rendering a long run is CPU work, so it runs off the event loop.
        return await anyio.to_thread.run_sync(_indexed, await self._history.run_history(run_id=run_id))
