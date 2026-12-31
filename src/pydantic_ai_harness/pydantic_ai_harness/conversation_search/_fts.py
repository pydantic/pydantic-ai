"""`SqliteIndexedHistorySource`: search through an FTS5 index kept in the database a `SqliteStepStore` writes.

The index stores no messages: one row per message of each run's durable record, holding the keys that identify the message, and
one document per distinct message, holding the words the search ranks. The messages around a match are reloaded from the
store, so binary content is not copied into the index. A search refreshes a run's rows when the
run's `complete` snapshots changed since they were indexed, so the write path needs no hook, and a
database written before the index existed is indexed by its first search.

The store keeps each distinct message once, by the SHA-256 of its stored JSON, and a snapshot only references the
messages it holds. A run repeats every message of the runs it continues, so rebuilding each run's record from decoded
snapshots would decode the same message once per snapshot of every later run. Instead, what the rebuild and the index
need of a stored message (its keys, which of its parts compaction wrote, and each part's words) is derived once, kept
in `conversation_search_stored` and `conversation_search_parts`, and the record is rebuilt from the snapshots'
references alone. A copy of a message that compaction edited keeps some of its parts, so its keys and words are put
together from theirs. A message is only decoded the first time it is seen, and to show it.

FTS5 `MATCH` only finds the candidate messages. Ranking is BM25 over the in-scope corpus: FTS5's own
`bm25()` takes its statistics from the whole table, every conversation in the store.

A `StatePart` value a later statement of its key replaced under `on_change='rewrite'` is left out, as the scan leaves
it out. Whether it is replaced depends on the conversation, and a document is shared by every run holding its message,
whatever their conversation. So the words of each statement are kept apart from its message's document, once per
distinct statement, and which statements are replaced is decided at search time from what is kept of each one.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from collections import Counter, OrderedDict
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from itertools import chain
from typing import TypeVar

import anyio.from_thread
import anyio.to_thread
from typing_extensions import TypeVarTuple, Unpack

from pydantic_ai._state_parts import StatementRecord, rewritten_record_ids, statement_record
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelRequestPart,
    ModelResponsePart,
    StatePart,
    UnknownCapabilityPart,
)
from pydantic_ai_harness._conversation_search_index import (
    FTS5_AVAILABLE as _FTS5_AVAILABLE,
    index_probe_messages,
)
from pydantic_ai_harness._history_bm25 import Bm25Params, bm25_scores, tokenize
from pydantic_ai_harness._typeguards import is_object_dict, is_object_list
from pydantic_ai_harness.conversation_search._browse import (
    BoundTimelineBackend,
    BrowseResult,
    TimelineBackend,
    TimeWindow,
    TurnKey,
    build_run_browse_result,
    message_in_window,
    select_browse_runs,
)
from pydantic_ai_harness.conversation_search._read import (
    BoundReadBackend,
    LocatedHistory,
    LocatedMessage,
    ReadableBackend,
    RunRef,
    SearchHit,
    StoreRef,
    encode_run_ref,
    message_fingerprint,
)
from pydantic_ai_harness.conversation_search._source import (
    HistoryMatch,
    delta_keys,
    inherited_count,
    is_bookkeeping,
    kept_tail,
    message_hash,
    part_hash,
    part_hashes,
    without_compaction_artifacts,
)
from pydantic_ai_harness.conversation_search._toolset import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    format_message,
)
from pydantic_ai_harness.media import MediaStore, restore_media
from pydantic_ai_harness.step_persistence import RunRecord, SqliteStepStore
from pydantic_ai_harness.step_persistence._messages import keyed_messages, restore_instructions
from pydantic_ai_harness.step_persistence._store import snapshot_references

T = TypeVar('T')
_Args = TypeVarTuple('_Args')

_logger = logging.getLogger(__name__)


def _keys_fingerprint() -> str:
    """Fingerprint fixed messages covering every current request and response part kind.

    The keys hash each message's serialization, which a pydantic-ai release can change. Keys derived before and
    after such a change would not match, so inherited history would count as new and be found twice.
    """
    probes = index_probe_messages()
    keys = [[message_hash(probe), *part_hashes(probe), *delta_keys(probe)] for probe in probes]
    # Which parts are bookkeeping and which compaction wrote, as the stored keys record them, and the keys the
    # bookkeeping parts' words are kept under.
    keys.extend(
        [[str(_keys(probe).consumed), str(_keys(probe).artifacts), str(_keys(probe).bookkeeping)] for probe in probes]
    )
    # The dedup keys intentionally omit instruction bookkeeping. Include its wire representation too.
    digest = hashlib.sha256(ModelMessagesTypeAdapter.dump_json(probes))
    digest.update(json.dumps(keys).encode())
    # The words the index stores, so a release that renders or tokenizes messages differently rebuilds it too.
    digest.update(json.dumps([_words(probe).dump() for probe in probes]).encode())
    return digest.hexdigest()[:16]


# Bump for changes to rows or schema, or to rendering, tokenization or keys the fixed probes do not show.
_FORMAT_VERSION = '5'

_RECORD_VERSION = '1'
"""How a run's record is rebuilt from the store's snapshots; a change re-indexes every run, keeping stored keys.

Bump it when the rebuild changes but a stored message's keys do not.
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
    'CREATE TABLE IF NOT EXISTS conversation_search_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID',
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
    # What the record rebuild needs of each stored message, by the store's own key. Hashes only: its parts' words are
    # kept once each, in `conversation_search_parts`.
    'CREATE TABLE IF NOT EXISTS conversation_search_stored ('
    'sha256 TEXT PRIMARY KEY, hash TEXT NOT NULL, rest TEXT NOT NULL, parts TEXT NOT NULL, deltas TEXT NOT NULL, '
    'consumed INTEGER NOT NULL, artifacts TEXT NOT NULL, bookkeeping TEXT NOT NULL, '
    'bookkeeping_words TEXT NOT NULL) WITHOUT ROWID',
    # Each distinct part's words, by the key the stored messages holding it name it with, so documents, and the
    # copies compaction edited, are put together without decoding a message again. Kept per part, not per message:
    # each version of a request that collects a part per event would repeat its earlier parts' words. `refs` counts
    # the stored messages naming it, so releasing the last one takes its words along.
    'CREATE TABLE IF NOT EXISTS conversation_search_parts ('
    'key TEXT PRIMARY KEY, refs INTEGER NOT NULL, words TEXT NOT NULL, statement TEXT) WITHOUT ROWID',
    # Each distinct statement's words, kept out of its message's document with what deciding whether a later statement
    # replaced it needs: a document is shared across conversations, and that decision is not. Keyed by all of it, not
    # by `record_id`: a copy that keeps the `record_id`, as a redaction does, is a statement of its own.
    'CREATE TABLE IF NOT EXISTS conversation_search_statements ('
    'id INTEGER PRIMARY KEY, identity TEXT NOT NULL UNIQUE, record_id TEXT NOT NULL, kind TEXT NOT NULL, '
    'key TEXT NOT NULL, on_change TEXT NOT NULL, withdrawn INTEGER NOT NULL, length INTEGER NOT NULL, '
    'words TEXT NOT NULL)',
    # The statements each document's message holds, in part order.
    'CREATE TABLE IF NOT EXISTS conversation_search_document_statements ('
    'document INTEGER NOT NULL, ordinal INTEGER NOT NULL, statement INTEGER NOT NULL, '
    'PRIMARY KEY (document, ordinal)) WITHOUT ROWID',
    'CREATE INDEX IF NOT EXISTS conversation_search_document_statements_statement '
    'ON conversation_search_document_statements (statement)',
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

_CREATE_STATEMENT_FTS_TABLE = (
    'CREATE VIRTUAL TABLE IF NOT EXISTS conversation_search_statement_fts USING fts5(words, '
    "content='conversation_search_statements', content_rowid='id', "
    'tokenize="unicode61 remove_diacritics 0 tokenchars \'_\'")'
)
"""The external-content FTS5 table over `conversation_search_statements.words`, tokenized as `_CREATE_FTS_TABLE`."""

_STORED_WORD_KEYS = (
    "SELECT value FROM json_each('[\"' || replace(trim({row}.parts || ' ' || {row}.bookkeeping_words), ' ', '\",\"') "
    "|| '\"]')"
)
"""The keys a `conversation_search_stored` row names its parts' words with, split on spaces: each is hex."""

_DERIVED_TABLES = ('conversation_search_stored', 'conversation_search_parts')
"""What is derived from stored messages, dropped when another format took the index over: their columns may differ."""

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
    # A stored message the store releases takes its derived keys along.
    'CREATE TRIGGER IF NOT EXISTS conversation_search_stored_delete AFTER DELETE ON snapshot_messages BEGIN '
    'DELETE FROM conversation_search_stored WHERE sha256 = OLD.sha256; END',
    # A part's words go with the last stored message naming it; `_store_derived` counts them up.
    'CREATE TRIGGER IF NOT EXISTS conversation_search_parts_release AFTER DELETE ON conversation_search_stored BEGIN '
    f'UPDATE conversation_search_parts SET refs = refs - 1 WHERE key IN ({_STORED_WORD_KEYS.format(row="OLD")}); '
    f'DELETE FROM conversation_search_parts WHERE refs <= 0 AND key IN ({_STORED_WORD_KEYS.format(row="OLD")}); END',
    'CREATE TRIGGER IF NOT EXISTS conversation_search_statements_insert '
    'AFTER INSERT ON conversation_search_statements BEGIN '
    'INSERT INTO conversation_search_statement_fts (rowid, words) VALUES (NEW.id, NEW.words); END',
    'CREATE TRIGGER IF NOT EXISTS conversation_search_statements_update '
    'AFTER UPDATE OF words ON conversation_search_statements BEGIN '
    'INSERT INTO conversation_search_statement_fts (conversation_search_statement_fts, rowid, words) '
    "VALUES ('delete', OLD.id, OLD.words); "
    'INSERT INTO conversation_search_statement_fts (rowid, words) VALUES (NEW.id, NEW.words); END',
    'CREATE TRIGGER IF NOT EXISTS conversation_search_statements_delete '
    'AFTER DELETE ON conversation_search_statements BEGIN '
    'INSERT INTO conversation_search_statement_fts (conversation_search_statement_fts, rowid, words) '
    "VALUES ('delete', OLD.id, OLD.words); END",
    # A dropped document takes its statements along, unless another document holds them.
    'CREATE TRIGGER IF NOT EXISTS conversation_search_documents_delete_statements '
    'AFTER DELETE ON conversation_search_documents BEGIN '
    'DELETE FROM conversation_search_document_statements WHERE document = OLD.id; END',
    'CREATE TRIGGER IF NOT EXISTS conversation_search_document_statements_delete '
    'AFTER DELETE ON conversation_search_document_statements BEGIN '
    'DELETE FROM conversation_search_statements WHERE id = OLD.statement '
    'AND NOT EXISTS (SELECT 1 FROM conversation_search_document_statements WHERE statement = OLD.statement); END',
)

_SCHEMA_OBJECTS = (
    'conversation_search_meta',
    'conversation_search_runs',
    'conversation_search_documents',
    'conversation_search_messages',
    'conversation_search_messages_document',
    'conversation_search_stored',
    'conversation_search_parts',
    'conversation_search_statements',
    'conversation_search_document_statements',
    'conversation_search_document_statements_statement',
    'conversation_search_fts',
    'conversation_search_statement_fts',
    'conversation_search_documents_insert',
    'conversation_search_documents_update',
    'conversation_search_documents_delete',
    'conversation_search_messages_delete',
    'conversation_search_runs_delete',
    'conversation_search_stored_delete',
    'conversation_search_parts_release',
    'conversation_search_statements_insert',
    'conversation_search_statements_update',
    'conversation_search_statements_delete',
    'conversation_search_documents_delete_statements',
    'conversation_search_document_statements_delete',
)

_MAX_REMEMBERED_KEYS = 200_000
"""How many keys of stored messages one refresh or reload keeps in memory before starting over.

Each message counts once, plus once per part hash: a request that collects a part per event holds thousands of
them, at roughly 80 bytes each, so counting messages alone would not bound the memory. Starting over is cheap, since
`conversation_search_stored` keeps every key and reading one back is an indexed lookup.
"""

_MAX_PARTS_BYTES = 16_000_000
"""How much stored JSON the decoded parts one refresh or reload keeps, for the next version of their message, add up to.

The decoded parts and their words take a few times that. The cache pays off for requests that collect many small
parts, so it is weighed in bytes, not parts.
"""

_MAX_CACHED_PART_BYTES = 65_536
"""The largest stored JSON of a part kept decoded; a larger one, such as restored media, is decoded each time."""

_PART_KEY_CHARS = 16
"""Hex characters of each part hash the index keeps: 64 bits, so two distinct parts share one only by chance."""

_PartKey = tuple[str, bytes]
"""A decoded part's cache key: its message's kind and a digest of the part's stored JSON, not the JSON itself."""

_INDEX_WORKERS = 4
"""How many worker threads one index's refreshes and reloads use at once."""

_PREPARE_BATCH = 200
"""How many stored messages one write of a first index derives, so each write transaction stays short."""

_PREPARE_FROM_RUNS = 50
"""How many stale runs make a refresh of every run derive every stored message front to back first, not run by run."""

_MEDIA_MARKER = '"__harness_external'
"""Text every externalized-media marker holds, so a message without it skips the media walk."""

_MAX_WINDOW_CANDIDATE_RELOADS = 200
"""Maximum top BM25 candidates reloaded in a single grouped pass when filtering by `since`/`until`."""

_MAX_BROWSE_DECODED_MESSAGES = 2_000
"""Maximum unclaimed messages decoded across runs for one `browse_conversation_history` call."""


@dataclass(frozen=True, kw_only=True)
class _IndexedMessage:
    """One message as the index stores it."""

    hash: str
    """The message's `part_hashes`, each cut to `_PART_KEY_CHARS`, space separated, for the inherited-history dedup."""
    deltas: str
    """The message's `delta_keys`, space separated."""
    words: str | None
    """The words the search ranks, but its statements', space separated; `None` when its document is already stored."""
    length: int
    """How many `words` there are, for BM25 length normalization."""
    statements: Sequence[_Statement] = ()
    """Its statements, in part order, when `words` is set."""


@dataclass(frozen=True, kw_only=True)
class _Statement:
    """A statement a message holds, which the index keeps apart from the message's document."""

    record: StatementRecord
    words: list[str]

    @property
    def row(self) -> tuple[str, str, str, str, bool, int, str]:
        """Its `record_id`, kind, key, `on_change`, `withdrawn`, length and words, as its index row holds them."""
        record, words = self.record, self.words
        return (record.record_id, *record.key, record.on_change, record.withdrawn, len(words), ' '.join(words))

    @property
    def identity(self) -> str:
        """What tells this statement apart from another, even one with its `record_id`, such as a redacted copy."""
        record = self.record
        fields = [record.record_id, *record.key, record.on_change, record.withdrawn, self.words]
        return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


@dataclass(frozen=True, kw_only=True)
class _Words:
    """The words of a message: those of its document, and those of each of its statements."""

    document: list[str]
    statements: list[_Statement]

    def add(self, words: list[str], statement: _Statement | None) -> None:
        """Add the next part's document words, and the part itself if it is a statement."""
        self.document.extend(words)
        if statement is not None:
            self.statements.append(statement)

    def dump(self) -> list[object]:
        """As JSON-serializable lists, to fingerprint."""
        return [
            self.document,
            [
                [*s.record.key, s.record.on_change, s.record.withdrawn, s.record.record_id, s.words]
                for s in self.statements
            ],
        ]


@dataclass(frozen=True, kw_only=True)
class _PartWords:
    """One part's document words, or the part as a statement, whose words are kept apart from its message's."""

    words: list[str]
    statement: _Statement | None = None

    @property
    def row(self) -> tuple[str, str | None]:
        """The `words` and `statement` its index row holds."""
        if (statement := self.statement) is None:
            return ' '.join(self.words), None
        record = statement.record
        fields = [record.record_id, *record.key, record.on_change, record.withdrawn, statement.words]
        return ' '.join(self.words), json.dumps(fields)


def _assembled_words(keys: _Keys, found: Mapping[str, _PartWords]) -> _Words | None:
    """The words of a message with `keys`, put together from `found` parts' words, or `None` if one is missing."""
    words = _Words(document=[], statements=[])
    for _, key in keys.layout:
        if (part := found.get(key)) is None:
            return None
        words.add(part.words, part.statement)
    return words


def _part_words(words: str, statement: str | None) -> _PartWords:
    """A part's words as its index row holds them; see `_PartWords.row`."""
    if statement is None:
        return _PartWords(words=_split(words))
    record_id, kind, key, on_change, withdrawn, stated = json.loads(statement)
    record = StatementRecord(
        key=(kind, key),
        on_change='rewrite' if on_change == 'rewrite' else 'append',
        withdrawn=bool(withdrawn),
        record_id=record_id,
    )
    return _PartWords(words=_split(words), statement=_Statement(record=record, words=stated))


@dataclass(frozen=True, kw_only=True)
class _Keys:
    """What the record rebuild and the index need of one message, derived once per stored message."""

    hash: str
    """A key equal for two messages exactly when their `message_hash` is, but not that value itself; see `_keys`."""
    parts: tuple[str, ...]
    """Its `part_hashes`, each cut to `_PART_KEY_CHARS`."""
    deltas: tuple[str, ...]
    """Its `delta_keys`."""
    consumed: int
    """How many of `parts` `_without_held` reads: its parts that are not instruction bookkeeping."""
    artifacts: tuple[int, ...]
    """The positions of the parts `without_compaction_artifacts` takes out."""
    rest: str
    """The `message_hash` of the message without its parts, which `hash` is built from."""
    bookkeeping: tuple[tuple[int, str], ...]
    """The position of each instruction bookkeeping part, and the key its words are kept under."""

    @property
    def row(self) -> tuple[str, str]:
        """The `hash` and `deltas` its index row holds."""
        return ' '.join(self.parts), ' '.join(self.deltas)

    @property
    def layout(self) -> list[tuple[str | None, str]]:
        """Each part's `parts` entry, `None` for instruction bookkeeping, and the key its words are kept under.

        A part's words are kept under its `parts` entry, or a key of its own for bookkeeping, which has none.
        """
        marks = dict(self.bookkeeping)
        hashes = iter(self.parts)
        layout: list[tuple[str | None, str]] = []
        for position in range(self.consumed + len(marks)):
            if position in marks:
                layout.append((None, marks[position]))
            else:
                key = next(hashes)
                layout.append((key, key))
        return layout


def _stored_keys(
    hash_: str, rest: str, parts: str, deltas: str, consumed: int, artifacts: str, bookkeeping: str, words: str
) -> _Keys:
    """A message's keys as its `conversation_search_stored` row holds them."""
    return _Keys(
        hash=hash_,
        parts=tuple(parts.split()),
        deltas=tuple(deltas.split()),
        consumed=consumed,
        artifacts=tuple(int(position) for position in artifacts.split()),
        rest=rest,
        bookkeeping=tuple(zip((int(position) for position in bookkeeping.split()), words.split())),
    )


def _message_key(rest: str, parts: Sequence[str]) -> str:
    return hashlib.sha256(' '.join([rest, *parts]).encode()).hexdigest()


def _consumed(message: ModelMessage) -> int:
    if isinstance(message, ModelRequest):
        return sum(not is_bookkeeping(part) for part in message.parts)
    return len(message.parts)


def _keys(
    message: ModelMessage,
    parts: Sequence[str] | None = None,
    bookkeeping: Sequence[tuple[int, str]] | None = None,
) -> _Keys:
    """`message`'s keys, given its `part_hashes` and its bookkeeping parts' keys when they are known.

    Its `hash` is built from the hashes of its parts and of the rest of it, so it is equal for two messages exactly
    when `message_hash` is, without serializing a message of thousands of parts once more. Part hashes are cut to
    `_PART_KEY_CHARS`: a message that collects thousands of parts would otherwise store kilobytes of them.
    """
    parts = [part[:_PART_KEY_CHARS] for part in (part_hashes(message) if parts is None else parts)]
    rest = message_hash(replace(message, parts=[]))
    if bookkeeping is None:
        bookkeeping = [
            (position, _bookkeeping_key(part))
            for position, part in enumerate(message.parts)
            if isinstance(part, InstructionDeltaPart | InstructionBaselinePart)
        ]
    return _Keys(
        hash=_message_key(rest, parts),
        parts=tuple(parts),
        deltas=tuple(delta_keys(message)),
        consumed=_consumed(message),
        artifacts=_artifacts(message),
        rest=rest,
        bookkeeping=tuple(bookkeeping),
    )


def _artifacts(message: ModelMessage) -> tuple[int, ...]:
    """The positions of the parts of `message` that `without_compaction_artifacts` takes out."""
    cleaned = without_compaction_artifacts([message])
    if len(cleaned) == 1 and cleaned[0] is message:
        return ()
    kept = {id(part) for copy in cleaned for part in copy.parts}
    return tuple(position for position, part in enumerate(message.parts) if id(part) not in kept)


def _bookkeeping_key(part: InstructionDeltaPart | InstructionBaselinePart) -> str:
    """The key an instruction bookkeeping part's words are kept under, as it has no `part_hashes` entry."""
    serialized = ModelMessagesTypeAdapter.dump_json([ModelRequest(parts=[part])])
    return hashlib.sha256(serialized).hexdigest()[:_PART_KEY_CHARS]


def _text_words(message: ModelMessage) -> list[str]:
    return tokenize(format_message(message))


def _statement(part: ModelRequestPart) -> _Statement | None:
    """`part` as the index keeps it if it is a statement, of a `StatePart` kind this process imported or not."""
    record = statement_record(part)
    return None if record is None else _Statement(record=record, words=_text_words(ModelRequest(parts=[part])))


def _words(message: ModelMessage) -> _Words:
    """`message`'s words, its statements' apart, as its text is its parts' lines joined (see `format_message`)."""
    if not isinstance(message, ModelRequest):
        return _Words(document=_text_words(message), statements=[])
    statements = [(part, statement) for part in message.parts if (statement := _statement(part)) is not None]
    if not statements:
        return _Words(document=_text_words(message), statements=[])
    stated = {id(part) for part, _ in statements}
    rest = replace(message, parts=[part for part in message.parts if id(part) not in stated])
    return _Words(document=_text_words(rest), statements=[statement for _, statement in statements])


@dataclass(eq=False)
class _Part:
    """A decoded part, with its `part_hashes` entry (of a request's part) and words once computed."""

    part: ModelRequestPart | ModelResponsePart
    size: int
    """The length of the part's stored JSON, which `_MAX_PARTS_BYTES` weighs it by."""
    hash: str | None = None
    words: list[str] | None = None
    statement: _Statement | None = None
    """The part as a statement, once its words are computed, if it is a request's statement; then `words` is empty."""
    words_key: str | None = None
    """The key an instruction bookkeeping part's words are kept under, once computed."""


@dataclass(eq=False, kw_only=True)
class _Item:
    """One message of a snapshot or of a rebuilt record: a stored message, or a copy compaction edited."""

    keys: _Keys
    sha256: str | None
    """The stored message this is, unchanged; `None` for an edited copy."""
    message: ModelMessage | None = None
    """The decoded message, once something needed it."""
    source: _Item | None = None
    """The unchanged message an edited copy was cut from."""
    kept: tuple[int, ...] = ()
    """The positions of the parts of `source` an edited copy keeps."""


def _cut(item: _Item, kept: Sequence[int]) -> _Item:
    """A copy of `item` with only its parts at the positions `kept`, its keys put together from `item`'s.

    Compaction only takes parts out, leaving the rest of the message as it is, so nothing is decoded: a request's part
    is hashed alone, and a response's part with the rest of its response, which the copy keeps. Every caller keeps
    each instruction bookkeeping part, so the copy's `delta_keys` are `item`'s.
    """
    keys = item.keys
    layout = keys.layout
    parts: list[str] = []
    bookkeeping: list[tuple[int, str]] = []
    for index, position in enumerate(kept):
        part, words = layout[position]
        if part is None:
            bookkeeping.append((index, words))
        else:
            parts.append(part)
    # A message with nothing but bookkeeping has its own `message_hash` as its only part hash. That hash leaves
    # bookkeeping out, so it is the `message_hash` of the message without its parts: `rest`.
    hashes = parts or [keys.rest[:_PART_KEY_CHARS]]
    artifacts = set(keys.artifacts)
    copy = _Keys(
        hash=_message_key(keys.rest, hashes),
        parts=tuple(hashes),
        deltas=keys.deltas,
        consumed=len(parts),
        artifacts=tuple(index for index, position in enumerate(kept) if position in artifacts),
        rest=keys.rest,
        bookkeeping=tuple(bookkeeping),
    )
    if item.source is None:
        return _Item(keys=copy, sha256=None, source=item, kept=tuple(kept))
    return _Item(keys=copy, sha256=None, source=item.source, kept=tuple(item.kept[position] for position in kept))


def _without_artifacts(item: _Item) -> _Item | None:
    """`without_compaction_artifacts` of one item: itself, an edited copy, or `None` when nothing is left."""
    if not item.keys.artifacts:
        return item
    artifacts = set(item.keys.artifacts)
    kept = [position for position in range(len(item.keys.layout)) if position not in artifacts]
    return _cut(item, kept) if kept else None


def _without_held(items: Sequence[_Item], held: Counter[str]) -> list[_Item]:
    """`_without_held_parts` over items, cutting a copy of a message when some of its parts are dropped.

    A message that keeps every part is equal to itself, so the item stands for it unchanged.
    """
    unmatched = Counter(held)

    def is_new(key: str) -> bool:
        unmatched[key] -= 1
        return unmatched[key] < 0

    out: list[_Item] = []
    for item in items:
        # A message with nothing but instruction bookkeeping, or a response with no parts, keeps nothing.
        if not item.keys.consumed:
            continue
        new = [is_new(key) for key in item.keys.parts[: item.keys.consumed]]
        if all(new):
            out.append(item)
        elif (kept := _kept_parts(item, new)) is not None:
            out.append(kept)
    return out


def _kept_parts(item: _Item, new: list[bool]) -> _Item | None:
    """A copy of `item` with the parts `new` marks and its bookkeeping, or `None` when nothing else is left."""
    verdicts = iter(new)
    kept = [position for position, (part, _) in enumerate(item.keys.layout) if part is None or next(verdicts)]
    return _cut(item, kept) if len(kept) > len(item.keys.bookkeeping) else None


def _held_elsewhere(
    conn: sqlite3.Connection, rows: list[tuple[str, str]], run_id: str, format_version: str
) -> set[tuple[str, str]]:
    """The documents among `rows` another run indexed in `format_version` points at, through those rows' own index.

    A run of an older format may hold words that format rendered, so its documents are rendered again. The documents
    table holds the words, which a scan of it would read.
    """
    prefix = f'{format_version}.'
    return {
        (key, deltas)
        for key, deltas in conn.execute(
            "SELECT json_extract(k.value, '$[0]'), json_extract(k.value, '$[1]') FROM json_each(?) k "
            'WHERE EXISTS (SELECT 1 FROM conversation_search_messages m '
            'JOIN conversation_search_runs r ON r.run_id = m.run_id '
            "WHERE m.hash = json_extract(k.value, '$[0]') AND m.deltas = json_extract(k.value, '$[1]') "
            'AND m.run_id != ? AND substr(r.format_version, 1, ?) = ?)',
            (json.dumps(list(dict.fromkeys(rows))), run_id, len(prefix), prefix),
        )
    }


class _Record:
    """A run's durable record, built from its `complete` snapshots as `SnapshotHistorySource.run_history` builds it.

    The same steps over each message's derived keys, so no message is decoded: a copy compaction edited is cut from
    its message's keys.

    The scan keeps its own copy of these steps, in `_merged_snapshots` and `_without_held_parts`, on purpose. It works
    on decoded messages for every other store and hashes parts only where compaction held or replaced messages, while
    this works on keys derived ahead of time so stored messages need not be decoded. A change to either copy must be
    made to the other: `test_finds_what_the_scan_finds` and the compaction parity tests compare the two.
    """

    def __init__(self) -> None:
        self.items: list[_Item] = []
        self._hashes: list[str] = []
        self._parts: Counter[str] = Counter()

    def add(self, snapshot: Sequence[_Item]) -> None:
        items = [cleaned for item in snapshot if (cleaned := _without_artifacts(item)) is not None]
        record_end, snapshot_end, length = kept_tail(self._hashes, [item.keys.hash for item in items])
        record_start, snapshot_start = record_end - length, snapshot_end - length
        added = _without_held(items[:snapshot_start], self._parts)
        new = items[snapshot_end:]
        if replaced := self.items[record_end:]:
            new = _without_held(new, Counter(chain.from_iterable(item.keys.parts for item in replaced)))
        self.items[record_start:record_end] = [*added, *items[snapshot_start:snapshot_end]]
        self._hashes[record_start:record_start] = [item.keys.hash for item in added]
        self.items.extend(new)
        self._hashes.extend(item.keys.hash for item in new)
        self._parts.update(chain.from_iterable(item.keys.parts for item in [*added, *new]))


def _rebuild(snapshots: Sequence[Sequence[_Item]]) -> list[_Item]:
    """A run's durable record from its `complete` snapshots."""
    record = _Record()
    for snapshot in snapshots:
        record.add(snapshot)
    return record.items


class _Undecodable(ValueError):
    """A stored message that is missing or does not decode, so the snapshots holding it are skipped."""


class _MissingDocument(Exception):
    """A run's row points at a document that was dropped meanwhile; the run stays stale for the next search."""


class _StoredRecords:
    """Rebuilds runs' records from a `SqliteStepStore`'s references, deriving each stored message's keys once.

    Each refresh or reload of the index makes its own and drops it at the end, so they keep nothing between searches:
    `conversation_search_stored` keeps the keys, and a message that failed to decode is tried again next time, in
    case the failure was transient.
    """

    def __init__(self, store: SqliteStepStore) -> None:
        self._store = store
        self._keys: dict[str, _Keys] = {}
        self._remembered = 0
        """The size of `_keys`, counted as `_MAX_REMEMBERED_KEYS` counts it."""
        self._undecodable: set[str] = set()
        self.unsaved: dict[str, tuple[_Keys, dict[str, _PartWords]]] = {}
        """Keys and parts' words decoded here that the index does not hold yet."""
        self.fresh_parts: dict[str, dict[str, _PartWords]] = {}
        """The parts' words of the messages the current load decoded, by the key each is kept under."""
        self.fresh_keys: dict[str, _Keys] = {}
        """The keys of the messages the latest decode found, which its caller takes out as it reads them."""
        self._parts: OrderedDict[_PartKey, _Part] = OrderedDict()
        self._parts_size = 0
        """The summed `size` of `_parts`, as `_MAX_PARTS_BYTES` counts it."""
        self._assembled: dict[int, tuple[_Keys, dict[str, _PartWords]]] = {}

    def items(self, conn: sqlite3.Connection, run_id: str, *, full: bool) -> list[list[_Item]]:
        """The run's `complete` snapshots as items, oldest first, skipping a snapshot that does not decode.

        Call from a worker thread. `full` decodes inline snapshots with their instructions, for showing them.
        """
        rows: list[tuple[int, str]] = conn.execute(
            "SELECT seq, messages FROM snapshots WHERE run_id = ? AND state = 'complete' ORDER BY seq", (run_id,)
        ).fetchall()
        references = snapshot_references(conn, [seq for seq, _ in rows])
        snapshots: list[list[_Item]] = []
        for seq, messages in rows:
            try:
                snapshots.append(self._snapshot(conn, seq, messages, references.get(seq, []), full=full))
            except sqlite3.Error:
                # Not the snapshot's fault: indexing the run without it would hide its messages until it changes.
                raise
            except Exception:
                _logger.warning('Skipping unparsable snapshot row for run %s', run_id, exc_info=True)
        return snapshots

    def _snapshot(
        self, conn: sqlite3.Connection, seq: int, messages: object, shas: list[str], *, full: bool
    ) -> list[_Item]:
        """One snapshot's items: from its references to stored messages, or decoded whole when inline."""
        if isinstance(messages, str) and messages.startswith('{'):
            if len(shas) != json.loads(messages)['stored_messages']:
                raise _Undecodable(f'snapshot {seq} is missing stored messages')
            keys = self.derive(conn, shas)
            return [_Item(keys=keys[sha256], sha256=sha256) for sha256 in shas]
        return self._inline(messages, full=full)

    def _inline(self, messages: object, *, full: bool) -> list[_Item]:
        """A snapshot written before messages were stored once, decoded whole."""
        raw = json.loads(str(messages))
        if not is_object_list(raw):
            raise _Undecodable('inline snapshot is not a list')
        keyed = keyed_messages(raw)
        decoded = self._decode([text for _, text in keyed], instructions={} if full else None)
        items: list[_Item] = []
        for (sha256, _), message in zip(keyed, decoded):
            if not full:
                # Not stored once, so its words are only kept for this load.
                self._record(sha256, message)
            keys = self._keys.get(sha256) or self._remember(sha256, self.fresh_keys.pop(sha256, None) or _keys(message))
            items.append(_Item(keys=keys, sha256=None if full else sha256, message=message))
        self._assembled.clear()
        return items

    def _remember(self, sha256: str, keys: _Keys) -> _Keys:
        size = 1 + len(keys.parts)
        if self._remembered + size > _MAX_REMEMBERED_KEYS:
            self._keys.clear()
            self._remembered = 0
        self._keys[sha256] = keys
        self._remembered += size
        return keys

    def derive(self, conn: sqlite3.Connection, shas: Sequence[str]) -> dict[str, _Keys]:
        """Each stored message's keys: remembered, stored, or decoded now and remembered as unsaved."""
        found = {sha256: keys for sha256 in shas if (keys := self._keys.get(sha256)) is not None}
        needed = list(dict.fromkeys(sha256 for sha256 in shas if sha256 not in found))
        if not needed:
            return found
        for sha256, *row in conn.execute(
            'SELECT sha256, hash, rest, parts, deltas, consumed, artifacts, bookkeeping, bookkeeping_words '
            'FROM conversation_search_stored WHERE sha256 IN (SELECT value FROM json_each(?))',
            (json.dumps(needed),),
        ):
            found[sha256] = self._remember(sha256, _stored_keys(*row))
        if decode := [sha256 for sha256 in needed if sha256 not in found]:
            self.messages(conn, decode)
            for sha256 in decode:
                found[sha256] = self._remember(sha256, self.fresh_keys.pop(sha256))
                self.unsaved[sha256] = (found[sha256], self.fresh_parts[sha256])
        return found

    def part_words(self, conn: sqlite3.Connection, items: Collection[_Item]) -> dict[str, _PartWords]:
        """The words of the parts of `items`, by the key each is kept under: from this load's decodes, or the index.

        A part neither holds, as when another process released its message meanwhile, is left out.
        """
        found: dict[str, _PartWords] = {}
        for item in items:
            sha256 = (item.source or item).sha256
            # Only an inline snapshot decoded to be shown has no `sha256`, and nothing is indexed from it.
            assert sha256 is not None, 'an indexed item names the message its parts were kept for'
            found.update(self.fresh_parts.get(sha256, {}))
        wanted = {key for item in items for _, key in item.keys.layout if key not in found}
        for key, words, statement in conn.execute(
            'SELECT key, words, statement FROM conversation_search_parts WHERE key IN (SELECT value FROM json_each(?))',
            (json.dumps(sorted(wanted)),),
        ):
            found[key] = _part_words(words, statement)
        return found

    def prepare(
        self, conn: sqlite3.Connection, after: str, limit: int
    ) -> tuple[list[tuple[str, _Keys, dict[str, _PartWords]]], str | None]:
        """Derive up to `limit` stored messages `conversation_search_stored` lacks, in key order after `after`.

        Reading the store in its own order reads it front to back, which a first index of a large
        database spends most of its time on. Returns what to store, and where to continue, or `None` at the end.
        """
        rows = conn.execute(
            'SELECT m.sha256, m.message FROM snapshot_messages m '
            'WHERE m.sha256 > ? AND NOT EXISTS (SELECT 1 FROM conversation_search_stored s WHERE s.sha256 = m.sha256) '
            'ORDER BY m.sha256 LIMIT ?',
            (after, limit),
        ).fetchall()
        prepared: list[tuple[str, _Keys, dict[str, _PartWords]]] = []
        for sha256, text in rows:
            try:
                (message,) = self._decode([text], instructions=None)
            except sqlite3.Error:
                # From the media store: not the message's fault.
                raise
            except Exception:
                # Left for the run that holds it, which skips the snapshot and logs why.
                self._assembled.clear()
                continue
            self._record(sha256, message)
            prepared.append((sha256, self.fresh_keys.pop(sha256), self.fresh_parts.pop(sha256)))
        self._assembled.clear()
        return prepared, (rows[-1][0] if len(rows) == limit else None)

    def messages(self, conn: sqlite3.Connection, shas: Sequence[str], *, full: bool = False) -> dict[str, ModelMessage]:
        """Decode stored messages; `full` restores their instructions, which nothing indexed reads.

        Raises `_Undecodable` when one is missing or does not decode.
        """
        if bad := self._undecodable.intersection(shas):
            raise _Undecodable(f'stored message {next(iter(bad))} does not decode')
        # Keys an earlier decode left for a caller that only wanted the messages or their words.
        self.fresh_keys.clear()
        wanted = list(dict.fromkeys(shas))
        texts: dict[str, str] = dict(
            conn.execute(
                'SELECT sha256, message FROM snapshot_messages WHERE sha256 IN (SELECT value FROM json_each(?))',
                (json.dumps(wanted),),
            ).fetchall()
        )
        if missing := [sha256 for sha256 in wanted if sha256 not in texts]:
            raise _Undecodable(f'snapshot references missing stored message {missing[0]}')
        instructions: dict[str, str] | None = None
        if full:
            instructions = dict(
                conn.execute(
                    'SELECT i.sha256, i.instructions FROM snapshot_message_instructions mi '
                    'JOIN snapshot_instructions i ON i.sha256 = mi.instructions_sha256 '
                    'WHERE mi.message_sha256 IN (SELECT value FROM json_each(?))',
                    (json.dumps(wanted),),
                ).fetchall()
            )
        try:
            decoded = self._decode([texts[sha256] for sha256 in wanted], instructions=instructions)
        except sqlite3.Error:
            # From the media store: not the message's fault.
            raise
        except Exception as error:
            if len(wanted) == 1:
                self._undecodable.add(wanted[0])
                raise _Undecodable(f'stored message {wanted[0]} does not decode') from error
            # Found one at a time, so only the snapshots holding it are skipped.
            for sha256 in wanted:
                self.messages(conn, [sha256], full=full)
            # One of them raised above.
            raise  # pragma: no cover
        if not full:
            for sha256, message in zip(wanted, decoded):
                self._record(sha256, message)
        self._assembled.clear()
        return dict(zip(wanted, decoded))

    def _decode(self, texts: Sequence[str], *, instructions: Mapping[str, str] | None) -> list[ModelMessage]:
        """Decode messages from their stored JSON; `instructions=None` drops each request's instructions.

        Without instructions, each message's keys and parts' words land in `fresh_keys` and `fresh_parts` too.
        """
        objects: list[object] = []
        for text in texts:
            value: object = json.loads(text)
            if instructions is None:
                if is_object_dict(value) and value.get('kind') == 'request' and 'instructions' in value:
                    value = {**value, 'instructions': None}
            else:
                value = restore_instructions([value], instructions)
                assert is_object_list(value)
                value = value[0]
            media_store = self._store._media_store  # pyright: ignore[reportPrivateUsage]
            if media_store is not None and _MEDIA_MARKER in text:
                value = anyio.from_thread.run(_restore, value, media_store)
            objects.append(value)
        if instructions is not None:
            return ModelMessagesTypeAdapter.validate_python(objects)
        return [self._assemble(value) for value in objects]

    def _record(self, sha256: str, message: ModelMessage) -> None:
        """Keep the keys and parts' words `_assemble` found for `message`, stored as `sha256`."""
        self.fresh_keys[sha256], self.fresh_parts[sha256] = self._assembled.pop(id(message))

    def _assemble(self, value: object) -> ModelMessage:
        """Decode one message part by part, reusing the parts already decoded.

        A request that collects a part per event is stored again with each new part, so most of its parts were
        decoded, hashed and rendered for the version before.
        """
        # Anything else fails to decode, which skips the snapshots holding it.
        assert is_object_dict(value), 'not a stored message'
        parts = value.get('parts')
        assert is_object_list(parts), 'not a stored message'
        kind = str(value.get('kind'))
        # In stored order: parts that differ only in key order serialize, and so hash, differently.
        texts = [json.dumps(part, separators=(',', ':')) for part in parts]
        keys: list[_PartKey] = [(kind, hashlib.blake2b(text.encode(), digest_size=16).digest()) for text in texts]
        # Taken before decoding the rest, which can let kept parts go.
        entries: dict[int, _Part] = {index: self._parts[key] for index, key in enumerate(keys) if key in self._parts}
        missing = [index for index in range(len(keys)) if index not in entries]
        (shell,) = ModelMessagesTypeAdapter.validate_python([{**value, 'parts': [parts[i] for i in missing]}])
        for index, part in zip(missing, shell.parts):
            entries[index] = self._keep(keys[index], _Part(part=part, size=len(texts[index])))
        ordered = [entries[index] for index in range(len(keys))]
        message = replace(shell, parts=[entry.part for entry in ordered])
        self._assembled[id(message)] = self._message_keys(message, keys, ordered)
        return message

    def _message_keys(
        self, message: ModelMessage, keys: list[_PartKey], ordered: list[_Part]
    ) -> tuple[_Keys, dict[str, _PartWords]]:
        """`message`'s keys and its parts' words, from its parts' cache entries `ordered`, kept under `keys`."""
        hashes: list[str] = []
        bookkeeping: list[tuple[int, str]] = []
        words: dict[str, _PartWords] = {}
        for index, (key, entry) in enumerate(zip(keys, ordered)):
            if key in self._parts:
                self._parts.move_to_end(key)
            part_hash, part_words = self._part_keys(entry, message, index)
            words_key = self._words_key(entry, part_hash)
            words[words_key] = _PartWords(words=part_words, statement=entry.statement)
            if part_hash is None:
                bookkeeping.append((index, words_key))
            else:
                hashes.append(part_hash)
        return _keys(message, hashes or None, bookkeeping), words

    def _keep(self, key: _PartKey, entry: _Part) -> _Part:
        """Keep a newly decoded part for the next version of its message, unless it is too large; return it.

        A large part, such as restored media or a long tool return, is decoded each time instead. A message that holds
        the same part twice keeps the first, so the part is counted once.
        """
        if (kept := self._parts.get(key)) is not None:
            return kept
        if entry.size <= _MAX_CACHED_PART_BYTES:
            self._parts[key] = entry
            self._parts_size += entry.size
        while self._parts_size > _MAX_PARTS_BYTES:
            self._parts_size -= self._parts.popitem(last=False)[1].size
        return entry

    @staticmethod
    def _part_keys(cached: _Part, message: ModelMessage, index: int) -> tuple[str | None, list[str]]:
        """The `part_hashes` entry (`None` for instruction bookkeeping) and document words of `message`'s part `index`.

        `cached` is that part's cache entry, which keeps them for a request's part, and keeps a statement's words on
        its `statement` instead.
        """
        if not isinstance(message, ModelRequest):
            if cached.words is None:
                cached.words = _text_words(replace(message, parts=[message.parts[index]]))
            # A response's part is hashed with the rest of its response, so its hash is not kept.
            return part_hash(message, index), cached.words
        if cached.words is None:
            # A statement's words are kept apart from its message's document.
            statement = cached.statement = _statement(message.parts[index])
            cached.words = [] if statement is not None else _text_words(ModelRequest(parts=[message.parts[index]]))
        if cached.hash is None:
            cached.hash = part_hash(message, index)
        return cached.hash, cached.words

    @staticmethod
    def _words_key(cached: _Part, part_hash: str | None) -> str:
        """The key the words of `cached`'s part are kept under, given its `part_hashes` entry, if it has one."""
        if part_hash is not None:
            return part_hash[:_PART_KEY_CHARS]
        if cached.words_key is None:
            assert isinstance(cached.part, InstructionDeltaPart | InstructionBaselinePart), 'bookkeeping has no hash'
            cached.words_key = _bookkeeping_key(cached.part)
        return cached.words_key

    def materializer(self, conn: sqlite3.Connection, *, full: bool) -> Callable[[_Item], ModelMessage]:
        def materialize(item: _Item) -> ModelMessage:
            if item.message is None:
                if item.source is not None:
                    source = materialize(item.source)
                    item.message = replace(source, parts=[source.parts[position] for position in item.kept])
                else:
                    assert item.sha256 is not None, 'an inline message is decoded with its snapshot'
                    item.message = self.messages(conn, [item.sha256], full=full)[item.sha256]
            return item.message

        return materialize


async def _restore(value: object, media_store: MediaStore) -> object:
    return await restore_media(value, media_store=media_store)


def _searchable_spans(keys: Mapping[str, list[tuple[str, str]]]) -> dict[str, int]:
    """The position each run's searchable messages start at, given the `_row_keys` of each message.

    Runs arrive in `started_at` order, and the leading messages left out are those the scan leaves out. A run holding
    nothing else is left out.
    """
    seen: set[str] = set()
    spans: dict[str, int] = {}
    for run_id, messages in keys.items():
        inherited = inherited_count([f'{key} {deltas}'.split() for key, deltas in messages], seen)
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
        """Summed token count of the documents of the messages in `spans` (run id to the position its corpus starts at).

        Their statements' words are counted apart, as only those a later statement did not replace count.
        """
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
            (json.dumps(dict(spans)), _match_query(terms)),
        ).fetchall()

    def statement_candidates(self, terms: Sequence[str], spans: Mapping[str, int]) -> list[tuple[str, int, str]]:
        """`(run_id, position, record_id)` of each statement of a message in `spans` holding one of `terms`."""
        return self._conn.execute(
            'SELECT m.run_id, m.position, st.record_id FROM conversation_search_statement_fts f '
            'JOIN conversation_search_statements st ON st.id = f.rowid '
            'JOIN conversation_search_document_statements ds ON ds.statement = st.id '
            'JOIN conversation_search_documents d ON d.id = ds.document '
            'JOIN conversation_search_messages m ON m.hash = d.hash AND m.deltas = d.deltas '
            'JOIN json_each(?) s ON s.key = m.run_id '
            'WHERE conversation_search_statement_fts MATCH ? AND m.position >= s.value',
            (json.dumps(dict(spans)), _match_query(terms)),
        ).fetchall()

    def document_words(self, locations: Collection[tuple[str, int]]) -> dict[tuple[str, int], str]:
        """The document words of the message at each `(run_id, position)` of `locations`."""
        return {
            (run_id, position): words
            for run_id, position, words in self._conn.execute(
                'SELECT m.run_id, m.position, d.words FROM json_each(?) l '
                "JOIN conversation_search_messages m ON m.run_id = json_extract(l.value, '$[0]') "
                "AND m.position = json_extract(l.value, '$[1]') "
                'JOIN conversation_search_documents d ON d.hash = m.hash AND d.deltas = m.deltas',
                (json.dumps(list(locations)),),
            )
        }

    def statements(self, runs: Sequence[RunRecord]) -> list[tuple[str | None, StatementRecord]]:
        """Each statement of `runs`, given in conversation order, once per conversation, by where it first appears.

        A run's record repeats the statements it inherited, with their `record_id`: a repeated copy would read as a
        later statement that replaced the earlier one. A copy that differs, such as a redacted one, counts as the
        statement it first appeared as, as the scan counts it. A run no longer registered under its conversation has
        none.
        """
        return [
            (
                conversation,
                StatementRecord(
                    key=(kind, key),
                    on_change='rewrite' if on_change == 'rewrite' else 'append',
                    withdrawn=bool(withdrawn),
                    record_id=record_id,
                ),
            )
            for conversation, record_id, kind, key, on_change, withdrawn, _ in self._conn.execute(
                "SELECT json_extract(o.value, '$[1]') AS conversation, st.record_id, st.kind, st.key, st.on_change, "
                "st.withdrawn, MIN(printf('%010d %010d %010d', o.key, m.position, ds.ordinal)) AS first "
                'FROM json_each(?) o '
                "JOIN conversation_search_messages m ON m.run_id = json_extract(o.value, '$[0]') "
                "JOIN runs r ON r.run_id = m.run_id AND r.conversation_id IS json_extract(o.value, '$[1]') "
                'JOIN conversation_search_documents d ON d.hash = m.hash AND d.deltas = m.deltas '
                'JOIN conversation_search_document_statements ds ON ds.document = d.id '
                'JOIN conversation_search_statements st ON st.id = ds.statement '
                # The other columns come from the row `MIN` picks, the first appearance.
                'GROUP BY conversation, st.record_id ORDER BY first',
                (json.dumps([[run.run_id, run.conversation_id] for run in runs]),),
            )
        ]

    def statement_length(self, spans: Mapping[str, int], replaced: Mapping[str, frozenset[str]]) -> float:
        """Summed token count of the statements the messages in `spans` keep, given each run's `replaced` ones.

        Summed per run and `record_id` in SQL, then each sum is checked against its run's replaced set with one set
        lookup, so the work is linear in the statements in scope rather than re-reading the replaced set per row.
        """
        rows = self._conn.execute(
            'SELECT m.run_id, st.record_id, TOTAL(st.length) FROM conversation_search_messages m '
            'JOIN json_each(?) s ON s.key = m.run_id '
            'JOIN conversation_search_documents d ON d.hash = m.hash AND d.deltas = m.deltas '
            'JOIN conversation_search_document_statements ds ON ds.document = d.id '
            'JOIN conversation_search_statements st ON st.id = ds.statement '
            'WHERE m.position >= s.value GROUP BY m.run_id, st.record_id',
            (json.dumps(dict(spans)),),
        )
        return sum((length for run_id, record_id, length in rows if record_id not in replaced[run_id]), 0.0)

    def message_statements(
        self, locations: Collection[tuple[str, int]]
    ) -> dict[tuple[str, int], list[tuple[str, str]]]:
        """The `(record_id, words)` of each statement of the message at each `(run_id, position)`, in part order."""
        statements: dict[tuple[str, int], list[tuple[str, str]]] = {}
        for run_id, position, record_id, words in self._conn.execute(
            'SELECT m.run_id, m.position, st.record_id, st.words FROM json_each(?) l '
            "JOIN conversation_search_messages m ON m.run_id = json_extract(l.value, '$[0]') "
            "AND m.position = json_extract(l.value, '$[1]') "
            'JOIN conversation_search_documents d ON d.hash = m.hash AND d.deltas = m.deltas '
            'JOIN conversation_search_document_statements ds ON ds.document = d.id '
            'JOIN conversation_search_statements st ON st.id = ds.statement '
            'ORDER BY m.run_id, m.position, ds.ordinal',
            (json.dumps(list(locations)),),
        ):
            statements.setdefault((run_id, position), []).append((record_id, words))
        return statements

    def registrations(self, run_ids: Sequence[str]) -> dict[str, str]:
        """Each still-registered run's registration."""
        return {
            run_id: registration for run_id, registration, _, _ in self._conn.execute(_CURRENT_STATE, (_ids(run_ids),))
        }


@dataclass(frozen=True, kw_only=True)
class _Loaded:
    """A stale run's record as the index stores it, and the keys and words derived for it that are not stored yet."""

    messages: list[_IndexedMessage]
    stored: list[tuple[str, _Keys, dict[str, _PartWords]]]


def _store_derived(
    conn: sqlite3.Connection, derived: Sequence[tuple[str, _Keys, Mapping[str, _PartWords]]], format_version: str
) -> None:
    """Keep each stored message's keys and parts' words, unless another process did or the store released it.

    Nothing is kept once a process on a release that serializes messages differently took the index over, so the
    tables never mix keys of two serializations.
    """
    by_sha = {sha256: (keys, held) for sha256, keys, held in derived}
    # A message released since it was read would leave keys behind that its delete trigger already missed.
    new = [
        (sha256, *by_sha[sha256])
        for (sha256,) in conn.execute(
            'SELECT value FROM json_each(?) WHERE value IN (SELECT sha256 FROM snapshot_messages) '
            'AND value NOT IN (SELECT sha256 FROM conversation_search_stored) '
            "AND EXISTS (SELECT 1 FROM conversation_search_meta WHERE key = 'format' AND value = ?)",
            (json.dumps(list(by_sha)), format_version),
        )
    ]
    conn.executemany(
        'INSERT INTO conversation_search_stored '
        '(sha256, hash, rest, parts, deltas, consumed, artifacts, bookkeeping, bookkeeping_words) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
        [(sha256, *_stored_row(keys)) for sha256, keys, _ in new],
    )
    # Each part counts the stored messages naming it, as the trigger that releases them counts them down.
    named = Counter(chain.from_iterable({*keys.parts, *(key for _, key in keys.bookkeeping)} for _, keys, _ in new))
    parts = {key: words for _, _, held in new for key, words in held.items()}
    conn.executemany(
        'INSERT INTO conversation_search_parts (key, refs, words, statement) VALUES (?, ?, ?, ?) '
        'ON CONFLICT (key) DO UPDATE SET refs = refs + excluded.refs',
        [(key, named[key], *words.row) for key, words in parts.items()],
    )


def _stored_row(keys: _Keys) -> tuple[str, str, str, str, int, str, str, str]:
    """`keys` as their `conversation_search_stored` row holds them, but its `sha256`; see `_stored_keys`."""
    return (
        keys.hash,
        keys.rest,
        ' '.join(keys.parts),
        ' '.join(keys.deltas),
        keys.consumed,
        ' '.join(map(str, keys.artifacts)),
        ' '.join(str(position) for position, _ in keys.bookkeeping),
        ' '.join(key for _, key in keys.bookkeeping),
    )


def _indexed(row: tuple[str, str], words: _Words | None) -> _IndexedMessage:
    """The index row of a message with the `_row_keys` `row`, and its words when its document must be written."""
    if words is None:
        return _IndexedMessage(hash=row[0], deltas=row[1], words=None, length=0)
    return _IndexedMessage(
        hash=row[0],
        deltas=row[1],
        words=' '.join(words.document),
        length=len(words.document),
        statements=words.statements,
    )


def _store_statements(conn: sqlite3.Connection, messages: Sequence[_IndexedMessage]) -> None:
    """Keep the statements of each document `messages` write, after the documents themselves.

    A document written again, as a format change does, holds the statements it holds now. Its rows are dropped before
    the statements are written, so the trigger that drops a statement no document holds leaves the new ones alone.
    """
    documents = {(m.hash, m.deltas): m.statements for m in messages if m.words is not None}
    conn.executemany(
        'DELETE FROM conversation_search_document_statements WHERE document = '
        '(SELECT id FROM conversation_search_documents WHERE hash = ? AND deltas = ?)',
        list(documents),
    )
    statements = {s.identity: s for held in documents.values() for s in held}
    conn.executemany(
        'INSERT OR IGNORE INTO conversation_search_statements '
        '(identity, record_id, kind, key, on_change, withdrawn, length, words) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
        [(identity, *s.row) for identity, s in statements.items()],
    )
    conn.executemany(
        'INSERT INTO conversation_search_document_statements (document, ordinal, statement) '
        'SELECT d.id, ?, s.id FROM conversation_search_documents d, conversation_search_statements s '
        'WHERE d.hash = ? AND d.deltas = ? AND s.identity = ?',
        [
            (ordinal, key, deltas, s.identity)
            for (key, deltas), held in documents.items()
            for ordinal, s in enumerate(held)
        ],
    )


class _SqliteSearchIndex:
    """The FTS5 index in a `SqliteStepStore`'s database."""

    def __init__(self, store: SqliteStepStore) -> None:
        self._store = store
        self._ready = False
        self._format_version = f'{_FORMAT_VERSION}-{_keys_fingerprint()}'
        self._run_format = f'{self._format_version}.{_RECORD_VERSION}'
        self._workers = anyio.CapacityLimiter(_INDEX_WORKERS)
        """The worker threads this index's SQLite work runs on, apart from the default pool.

        Concurrent searches start their own refreshes and reloads, so their number is bounded here. Restoring
        externalized media from inside one of them takes a thread from the default pool, which they then never hold.
        """
        self._every_run = anyio.Lock()
        """Held by a refresh of every run, so two of them on one source do not index the whole store twice at once."""

    async def _in_worker(self, func: Callable[[Unpack[_Args]], T], *args: *_Args) -> T:
        return await anyio.to_thread.run_sync(func, *args, limiter=self._workers)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        with self._store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            if not self._ready:
                (present,) = conn.execute(
                    'SELECT COUNT(*) FROM sqlite_master WHERE name IN (SELECT value FROM json_each(?))',
                    (_ids(_SCHEMA_OBJECTS),),
                ).fetchone()
                # Checked first so a reader takes no write lock once the index exists.
                if present != len(_SCHEMA_OBJECTS) or self._format(conn) != self._format_version:
                    with _transaction(conn, 'BEGIN IMMEDIATE'):
                        self._set_up(conn)
                self._ready = True
            yield conn

    def _set_up(self, conn: sqlite3.Connection) -> None:
        """Create the index's tables, and take the index over from another format."""
        conn.execute(_TABLES[0])
        taken_over = self._format(conn) != self._format_version
        if taken_over:
            # Derived by another format, maybe with other columns; runs re-index on their own `format_version`.
            for table in _DERIVED_TABLES:
                conn.execute(f'DROP TABLE IF EXISTS {table}')
        for statement in (*_TABLES, _CREATE_FTS_TABLE, _CREATE_STATEMENT_FTS_TABLE, *_TRIGGERS):
            conn.execute(statement)
        if taken_over:
            conn.execute(
                "INSERT OR REPLACE INTO conversation_search_meta (key, value) VALUES ('format', ?)",
                (self._format_version,),
            )

    @staticmethod
    def _format(conn: sqlite3.Connection) -> str | None:
        """The format the index was built in; only called once `conversation_search_meta` exists."""
        row = conn.execute("SELECT value FROM conversation_search_meta WHERE key = 'format'").fetchone()
        return None if row is None else row[0]

    async def refresh(self, run_ids: Sequence[str], *, every_run: bool) -> None:
        """Re-index each of `run_ids` whose registration or `complete` snapshots changed since it was indexed.

        Each run is written in its own short transaction, so indexing a large database does not hold the write
        lock other processes' snapshot saves wait on, and indexing cut short resumes where it stopped.
        `every_run` says `run_ids` are all the store's runs, so reading the whole store first pays off.

        Each refresh keeps what it decodes to itself, so refreshes on one source run side by side: a search of one
        conversation is not held up behind a refresh of every run, such as a first index of a large database built in
        the background. Two refreshes that both find a run stale both load it; the second write sees the first and
        leaves it. Refreshes of every run still take turns.
        """
        if every_run:
            async with self._every_run:
                await self._refresh(run_ids, every_run=True)
        else:
            await self._refresh(run_ids, every_run=False)

    async def _refresh(self, run_ids: Sequence[str], *, every_run: bool) -> None:
        # Check the format again: a process on another release may have taken the index over since.
        self._ready = False
        stale = await self._in_worker(self._sync_stale, list(run_ids))
        records = _StoredRecords(self._store)
        # Documents a format change re-rendered in this refresh, so each is rendered once, not once per run holding it.
        rendered = set[tuple[str, str]]()
        # A search of one conversation would otherwise derive every other conversation's messages first.
        if every_run and len(stale) >= _PREPARE_FROM_RUNS:
            await self._prepare(records)
        for run_id, (state, rerender) in stale.items():
            await self._refresh_run(records, run_id, state, rendered if rerender else None)

    async def _refresh_run(
        self, records: _StoredRecords, run_id: str, state: _State, rendered: set[tuple[str, str]] | None
    ) -> None:
        """Re-index one stale run; `rendered` collects what a format change re-rendered, when it applies to the run."""
        try:
            redo = None if rendered is None else set(rendered)
            loaded = await self._in_worker(self._sync_load, records, run_id, redo)
        except _Undecodable:
            # A stored message whose keys were kept no longer decodes, as the scan logs and skips one.
            _logger.warning('Run %s left stale: a stored message it holds does not decode', run_id, exc_info=True)
            return
        try:
            written = await self._in_worker(self._sync_replace, run_id, state, loaded)
        except _MissingDocument:
            _logger.debug('Run %s left stale: a document it needs was dropped meanwhile', run_id)
            return
        # A skipped or rolled-back write leaves shared documents for the next run to refresh.
        if written and rendered is not None:
            rendered.update((m.hash, m.deltas) for m in loaded.messages if m.words is not None)
        for sha256, *_ in loaded.stored:
            records.unsaved.pop(sha256, None)

    async def _prepare(self, records: _StoredRecords) -> None:
        """Derive every stored message the index lacks, front to back, a batch per short write transaction."""
        after = ''
        while True:
            next_after = await self._in_worker(self._sync_prepare, records, after)
            if next_after is None:
                return
            after = next_after

    def _sync_prepare(self, records: _StoredRecords, after: str) -> str | None:
        with self._connect() as conn:
            with _transaction(conn, 'BEGIN'):
                prepared, next_after = records.prepare(conn, after, _PREPARE_BATCH)
            if prepared:
                with _transaction(conn, 'BEGIN IMMEDIATE'):
                    _store_derived(conn, prepared, self._format_version)
        return next_after

    def _sync_stale(self, run_ids: list[str]) -> dict[str, tuple[_State, bool]]:
        """Stale runs, and whether their documents must be rendered again because another format indexed them."""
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
        return {
            run_id: (state, run_id in indexed and indexed[run_id][3].partition('.')[0] != self._format_version)
            for run_id, state in current.items()
            if indexed.get(run_id) != (*state, self._run_format)
        }

    def _sync_load(self, records: _StoredRecords, run_id: str, rendered: set[tuple[str, str]] | None) -> _Loaded:
        """The run's record as index rows, with the words of each document that may not be stored when it is written.

        Those are documents no run holds yet and documents only this run holds, which replacing its rows drops.
        `rendered`, when another format indexed the run, holds the documents this refresh already rendered again;
        every other document is rendered.
        """
        records.fresh_parts.clear()
        # One read transaction, so the words are read from the snapshots the record was built from,
        # even when another process prunes their messages meanwhile.
        with self._connect() as conn, _transaction(conn, 'BEGIN'):
            snapshots = records.items(conn, run_id, full=False)
            record = _rebuild(snapshots)
            rows = [item.keys.row for item in record]
            held = _held_elsewhere(conn, rows, run_id, self._format_version)
            # A document held elsewhere is not dropped by replacing this run's rows; a format change renders all again.
            words = self._document_words(conn, records, record, rows, held if rendered is None else rendered)
        records.fresh_parts.clear()
        referenced = {item.sha256 for snapshot in snapshots for item in snapshot}
        stored = [(sha256, *derived) for sha256, derived in records.unsaved.items() if sha256 in referenced]
        messages = [_indexed(row, words.get(row)) for row in rows]
        return _Loaded(messages=messages, stored=stored)

    @staticmethod
    def _document_words(
        conn: sqlite3.Connection,
        records: _StoredRecords,
        record: list[_Item],
        rows: list[tuple[str, str]],
        skip: set[tuple[str, str]],
    ) -> dict[tuple[str, str], _Words]:
        """The words of each document of `record` outside `skip`, put together from its parts' words once each.

        A message is only decoded and rendered when the index no longer holds some of its parts' words, as when
        another process released them meanwhile.
        """
        wanted: dict[tuple[str, str], _Item] = {}
        for item, row in zip(record, rows):
            if row not in skip:
                wanted.setdefault(row, item)
        found = records.part_words(conn, list(wanted.values()))
        materialize = records.materializer(conn, full=False)
        return {row: _assembled_words(item.keys, found) or _words(materialize(item)) for row, item in wanted.items()}

    def _sync_replace(self, run_id: str, state: _State, loaded: _Loaded) -> bool:
        """Write the run's loaded record, unless it changed or was indexed meanwhile; return whether it was written."""
        with self._connect() as conn, _transaction(conn, 'BEGIN IMMEDIATE'):
            # Another process may have indexed this state, or a newer one that is now current,
            # while the run loaded; or deleted the run, whose text must not come back, even
            # under a new run that reuses its id.
            indexed = conn.execute(
                'SELECT registration, snapshot_seq, snapshot_count, format_version '
                'FROM conversation_search_runs WHERE run_id = ?',
                (run_id,),
            ).fetchone()
            current = conn.execute(_CURRENT_STATE, (_ids([run_id]),)).fetchone()
            if current is None or current[1] != state[0]:
                return False
            if indexed in ((*state, self._run_format), (*current[1:], self._run_format)):
                return False
            # A process on a release that serializes messages differently took the index over while the run loaded,
            # so its record may be built from that release's keys: it stays stale for the next search to rebuild.
            if self._format(conn) != self._format_version:
                return False
            _store_derived(conn, loaded.stored, self._format_version)
            conn.execute('DELETE FROM conversation_search_messages WHERE run_id = ?', (run_id,))
            conn.executemany(
                # A document other runs hold keeps its row, so a rebuild after a format change refreshes its words.
                'INSERT INTO conversation_search_documents (hash, deltas, length, words) VALUES (?, ?, ?, ?) '
                'ON CONFLICT (hash, deltas) DO UPDATE SET words = excluded.words, length = excluded.length '
                'WHERE words IS NOT excluded.words OR length IS NOT excluded.length',
                list(
                    {
                        (m.hash, m.deltas): (m.hash, m.deltas, m.length, m.words)
                        for m in loaded.messages
                        if m.words is not None
                    }.values()
                ),
            )
            _store_statements(conn, loaded.messages)
            conn.executemany(
                'INSERT INTO conversation_search_messages (run_id, position, hash, deltas) VALUES (?, ?, ?, ?)',
                [(run_id, position, m.hash, m.deltas) for position, m in enumerate(loaded.messages)],
            )
            (missing,) = conn.execute(
                'SELECT COUNT(*) FROM conversation_search_messages m LEFT JOIN conversation_search_documents d '
                'ON d.hash = m.hash AND d.deltas = m.deltas WHERE m.run_id = ? AND d.id IS NULL',
                (run_id,),
            ).fetchone()
            if missing:
                raise _MissingDocument(run_id)
            conn.execute(
                'INSERT OR REPLACE INTO conversation_search_runs '
                '(run_id, registration, snapshot_seq, snapshot_count, format_version) VALUES (?, ?, ?, ?, ?)',
                (run_id, *state, self._run_format),
            )
        return True

    async def read(self, query: Callable[[_IndexReader], T]) -> T:
        """Run `query` against the index in one read transaction, on a worker thread."""
        return await anyio.to_thread.run_sync(self._sync_read, query, limiter=self._workers)

    def _sync_read(self, query: Callable[[_IndexReader], T]) -> T:
        with self._connect() as conn, _transaction(conn, 'BEGIN'):
            return query(_IndexReader(conn))

    async def windows(
        self, run_id: str, spans: Sequence[tuple[int, int]]
    ) -> list[tuple[list[tuple[str, str]], list[ModelMessage]]]:
        """The keys and the decoded messages of each `(start, end)` span of the run's record, on a worker thread."""
        return await self._in_worker(self._sync_windows, run_id, list(spans))

    def _sync_windows(
        self, run_id: str, spans: list[tuple[int, int]]
    ) -> list[tuple[list[tuple[str, str]], list[ModelMessage]]]:
        records = _StoredRecords(self._store)
        with self._connect() as conn, _transaction(conn, 'BEGIN'):
            materialize = records.materializer(conn, full=True)
            record = _rebuild(records.items(conn, run_id, full=True))
            return [
                ([item.keys.row for item in record[start:end]], [materialize(item) for item in record[start:end]])
                for start, end in spans
            ]


@dataclass(frozen=True, kw_only=True)
class _Window:
    """Where a match and its context sit, and what identifies them when the run is reloaded."""

    run: RunRecord
    registration: str
    start: int
    match_offset: int
    """The index of the matched message inside the window."""
    keys: list[tuple[str, str]]
    """The `_row_keys` of each message in the window."""
    replaced: frozenset[str]
    """The `record_id`s of the statements a later statement of the run's conversation replaced, which it leaves out."""


@dataclass(frozen=True, kw_only=True)
class _Corpus:
    """The in-scope messages one search ranks."""

    keys: dict[str, list[tuple[str, str]]]
    """Each run's `_row_keys` per message."""
    spans: dict[str, int]
    """The position each run's searchable messages start at, as `_searchable_spans` gives it."""
    replaced: dict[str, frozenset[str]]
    """By run id, the `record_id`s of the statements a later statement of its conversation replaced."""


def _match_query(terms: Sequence[str]) -> str:
    """An FTS5 query for any of `terms`, each an FTS5 string, so query syntax in it is matched as text."""
    return ' OR '.join('"' + term.replace('"', '""') + '"' for term in terms)


def _split(words: str) -> list[str]:
    """Space-separated words as stored, none for an empty string."""
    return words.split(' ') if words else []


def _replaced(reader: _IndexReader, runs: list[RunRecord], stated: list[RunRecord]) -> dict[str, frozenset[str]]:
    """By run id in `runs`, the statements a later statement replaced, decided against its conversation's `stated` runs.

    Runs with no conversation id count as one conversation, as the scan counts them.
    """
    records: dict[str | None, list[StatementRecord]] = {}
    for conversation, record in reader.statements(stated):
        records.setdefault(conversation, []).append(record)
    replaced = {conversation: frozenset(rewritten_record_ids(held)) for conversation, held in records.items()}
    return {run.run_id: replaced.get(run.conversation_id, frozenset()) for run in runs}


def _term_counts(reader: _IndexReader, terms: list[str], corpus: _Corpus) -> list[tuple[tuple[str, int], Counter[str]]]:
    """Each searchable message holding one of `terms`, with its words counted, in corpus order.

    A message's words are its document's and those of each statement it keeps, so a replaced value neither matches
    nor counts.
    """
    found = {(run_id, position): words for run_id, position, words in reader.candidates(terms, corpus.spans)}
    stated = {
        (run_id, position)
        for run_id, position, record_id in reader.statement_candidates(terms, corpus.spans)
        if record_id not in corpus.replaced[run_id]
    }
    found.update(reader.document_words(stated - found.keys()))
    held = reader.message_statements(found)
    kept = {
        (run_id, position): [
            words for record_id, words in held.get((run_id, position), []) if record_id not in corpus.replaced[run_id]
        ]
        for run_id, position in found
    }
    order = {run_id: index for index, run_id in enumerate(corpus.spans)}
    return [
        (location, Counter(chain(_split(found[location]), *(_split(words) for words in kept[location]))))
        for location in sorted(found, key=lambda location: (order[location[0]], location[1]))
    ]


def _windows(
    reader: _IndexReader,
    runs: list[RunRecord],
    corpus: _Corpus,
    ranked: list[tuple[str, int]],
    limit: int,
    context_lines: int,
) -> list[_Window]:
    """The windows around the best `limit` of the `ranked` `(run_id, position)` matches, best first."""
    by_run = {run.run_id: run for run in runs}
    registrations = reader.registrations(list(corpus.spans))
    windows: list[_Window] = []
    shown: set[tuple[str, int]] = set()
    for run_id, position in ranked:
        if len(windows) == limit:
            break
        if (run_id, position) in shown:
            continue
        start = max(corpus.spans[run_id], position - context_lines)
        end = min(len(corpus.keys[run_id]), position + context_lines + 1)
        # A later match inside this window would repeat the same lines.
        shown.update((run_id, shown_position) for shown_position in range(start, end))
        windows.append(
            _Window(
                run=by_run[run_id],
                registration=registrations[run_id],
                start=start,
                match_offset=position - start,
                keys=corpus.keys[run_id][start:end],
                replaced=corpus.replaced[run_id],
            )
        )
    return windows


def _ranked_candidates(
    reader: _IndexReader,
    runs: list[RunRecord],
    stated: list[RunRecord],
    terms: list[str],
) -> tuple[_Corpus, list[tuple[str, int]], dict[str, str]] | None:
    """Score every in-scope message holding one of `terms`, returning `(corpus, ranked_locations, registrations)`."""
    keys = reader.message_keys({run.run_id: run.conversation_id for run in runs})
    spans = _searchable_spans(keys)
    n = sum(len(keys[run_id]) - start for run_id, start in spans.items())
    if n == 0:
        return None
    replaced = _replaced(reader, runs, stated)
    corpus = _Corpus(keys=keys, spans=spans, replaced=replaced)
    total = reader.total_length(spans) + reader.statement_length(spans, replaced)
    candidates = _term_counts(reader, terms, corpus)
    ranked = bm25_scores(
        terms,
        [counts for _, counts in candidates],
        n,
        total / n,
        Bm25Params(k1=DEFAULT_BM25_K1, b=DEFAULT_BM25_B),
    )
    registrations = reader.registrations(list(corpus.spans))
    return corpus, [candidates[index][0] for index, _ in ranked], registrations


def _matches(
    reader: _IndexReader,
    runs: list[RunRecord],
    stated: list[RunRecord],
    terms: list[str],
    limit: int,
    context_lines: int,
) -> list[_Window]:
    """Rank the in-scope messages holding one of `terms` and return the windows around the best.

    `stated` are the runs of the conversations of `runs` whose statements decide which values were replaced.
    """
    scored = _ranked_candidates(reader, runs, stated, terms)
    if scored is None:
        return []
    corpus, ranked, _ = scored
    return _windows(reader, runs, corpus, ranked, limit, context_lines)


def _is_replaced(part: ModelRequestPart, replaced: frozenset[str]) -> bool:
    """Whether `part` is a statement, of a `StatePart` kind this process imported or not, of `replaced`."""
    return isinstance(part, StatePart | UnknownCapabilityPart) and part.record_id in replaced


def _collect_window_winners(
    reloaded: Sequence[SearchHit],
    corpus: _Corpus,
    shown: set[tuple[str, int]],
    winning: list[tuple[str, int, int, int]],
    *,
    window: TimeWindow,
    limit: int,
    context_lines: int,
) -> bool:
    for hit in reloaded:
        orig = hit.original_match_message
        pos = hit.match.first_index
        rid = hit.match.run_id
        if orig is None or pos is None or rid is None or (rid, pos) in shown or not message_in_window(orig, window):
            continue
        start = max(corpus.spans[rid], pos - context_lines)
        end = min(len(corpus.keys[rid]), pos + context_lines + 1)
        shown.update((rid, p) for p in range(start, end))
        winning.append((rid, pos, start, end))
        if len(winning) == limit:
            return True
    return False


def _has_visible_in_window(
    messages: Sequence[ModelMessage],
    window: TimeWindow,
    shown: Callable[[ModelRequestPart | ModelResponsePart], bool],
) -> bool:
    return any(message_in_window(m, window) and any(shown(p) for p in m.parts) for m in messages)


def _browse_meta(
    reader: _IndexReader, selected: list[RunRecord], stated: list[RunRecord]
) -> tuple[dict[str, frozenset[str]], dict[str, int], dict[str, int], dict[str, str]]:
    ordered_asc = sorted(selected, key=lambda r: (r.started_at, r.run_id))
    keys = reader.message_keys({run.run_id: run.conversation_id for run in ordered_asc})
    spans = _searchable_spans(keys)
    # Runs whose messages are all inherited are omitted by `_searchable_spans`; map them to `len(items)` so they skip cleanly.
    spans.update({run_id: len(items) for run_id, items in keys.items() if run_id not in spans})
    replaced = _replaced(reader, selected, stated)
    registrations = reader.registrations([run.run_id for run in selected])
    return replaced, spans, {run_id: len(items) for run_id, items in keys.items()}, registrations


def _locate_meta(
    reader: _IndexReader, run: RunRecord, stated: list[RunRecord]
) -> tuple[frozenset[str], int, str | None]:
    """Return `(replaced_record_ids, run_length, registration)` for `run` directly from the SQLite index."""
    keys = reader.message_keys({run.run_id: run.conversation_id}).get(run.run_id, [])
    replaced = _replaced(reader, [run], stated)[run.run_id]
    registration = reader.registrations([run.run_id]).get(run.run_id)
    return replaced, len(keys), registration


def _without_replaced(messages: list[ModelMessage], replaced: frozenset[str]) -> list[ModelMessage]:
    """`messages` without the statements of `replaced`, one message for each, so positions in the run still hold."""
    return [
        replace(message, parts=[part for part in message.parts if not _is_replaced(part, replaced)])
        if isinstance(message, ModelRequest) and any(_is_replaced(part, replaced) for part in message.parts)
        else message
        for message in messages
    ]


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
        if not _FTS5_AVAILABLE:
            raise UserError('`SqliteIndexedHistorySource` needs SQLite built with FTS5, which this Python lacks.')
        self._store = store
        self._index = _SqliteSearchIndex(store)

    @property
    def _keeps_whole_history(self) -> bool:
        """Whether the store keeps every snapshot, so a search can find anything said in a run it still holds."""
        return self._store._max_snapshots_per_run is None  # pyright: ignore[reportPrivateUsage]

    async def search(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
        conversation_ids: Collection[str] | None = None,
    ) -> list[HistoryMatch]:
        """Return up to `limit` BM25-ranked matches for `query`, indexing runs that changed first.

        `conversation_ids`, when given, limits the search to the runs of those conversations before history they
        share is told apart, so a fork is not hidden behind history it shares with a conversation left out, as it
        would be if the matches were filtered afterwards. It replaces `conversation_id`, which must then be `None`.
        It is not part of `SearchableHistorySource`, so `ConversationSearch` never passes it.
        """
        hits = await self._search_hits(
            query,
            conversation_id=conversation_id,
            run_id=run_id,
            limit=limit,
            context_lines=context_lines,
            conversation_ids=conversation_ids,
        )
        return [hit.match for hit in hits]

    async def _search_hits(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
        conversation_ids: Collection[str] | None = None,
    ) -> list[SearchHit]:
        if isinstance(conversation_ids, str):
            raise TypeError('`conversation_ids` takes a collection of conversation ids, not one id as a string.')
        if conversation_ids is not None and conversation_id is not None:
            raise UserError(
                'Pass either `conversation_id` or `conversation_ids` to `SqliteIndexedHistorySource.search`, not both.'
            )
        runs, stated = await self._scoped_runs(conversation_id, run_id, conversation_ids)
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms:
            return []
        every_run = conversation_id is None and run_id is None and conversation_ids is None
        # The statement that replaces a value is usually in a later run than the one searched, so those are indexed too.
        await self._index.refresh([run.run_id for run in stated], every_run=every_run)
        windows = await self._index.read(lambda reader: _matches(reader, runs, stated, terms, limit, context_lines))
        return await self._reload(windows)

    def _read_backend(self) -> ReadableBackend | None:
        if type(self) is not SqliteIndexedHistorySource:
            return None
        return BoundReadBackend(self._search_hits_with_counts, self._locate_ref)

    def _timeline_backend(self) -> TimelineBackend | None:
        if type(self) is not SqliteIndexedHistorySource:
            return None
        return BoundTimelineBackend(self._search_hits_window, self._browse_turns)

    async def _search_hits_window(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
        window: TimeWindow,
    ) -> tuple[list[SearchHit], int | None, int | None, str | None]:
        runs, stated = await self._scoped_runs(conversation_id, run_id, None)
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms or not runs or limit == 0:
            return [], None, None, None
        every_run = conversation_id is None and run_id is None
        await self._index.refresh([run.run_id for run in stated], every_run=every_run)
        scored = await self._index.read(lambda reader: _ranked_candidates(reader, runs, stated, terms))
        if scored is None:
            return [], None, None, None
        corpus, ranked, registrations = scored
        by_run = {run.run_id: run for run in runs}
        winning = await self._filter_ranked_in_window(
            by_run, corpus, ranked, registrations, window=window, limit=limit, context_lines=context_lines
        )
        if not winning:
            return [], None, None, None
        final_windows = [
            _Window(
                run=by_run[rid],
                registration=registrations[rid],
                start=start,
                match_offset=pos - start,
                keys=corpus.keys[rid][start:end],
                replaced=corpus.replaced[rid],
            )
            for rid, pos, start, end in winning
        ]
        return await self._reload(final_windows), None, None, None

    async def _filter_ranked_in_window(
        self,
        by_run: dict[str, RunRecord],
        corpus: _Corpus,
        ranked: list[tuple[str, int]],
        registrations: dict[str, str],
        *,
        window: TimeWindow,
        limit: int,
        context_lines: int,
    ) -> list[tuple[str, int, int, int]]:
        """Select up to `limit` in-window matches from the top ranked candidates in one grouped reload per run."""
        shown: set[tuple[str, int]] = set()
        winning: list[tuple[str, int, int, int]] = []
        probes = [
            _Window(
                run=by_run[rid],
                registration=registrations[rid],
                start=pos,
                match_offset=0,
                keys=corpus.keys[rid][pos : pos + 1],
                replaced=corpus.replaced[rid],
            )
            for rid, pos in ranked[:_MAX_WINDOW_CANDIDATE_RELOADS]
        ]
        reloaded = await self._reload(probes)
        _collect_window_winners(
            reloaded, corpus, shown, winning, window=window, limit=limit, context_lines=context_lines
        )
        return winning

    async def _drop_reregistered_runs(
        self,
        loaded_ids: list[str],
        expected_regs: Mapping[str, str],
        raw_histories: dict[str, list[ModelMessage]],
        kept_histories: dict[str, list[ModelMessage]],
    ) -> None:
        if not loaded_ids:
            return
        after_regs = await self._index.read(lambda reader: reader.registrations(loaded_ids))
        for run_id in loaded_ids:
            if after_regs.get(run_id) != expected_regs.get(run_id):  # pragma: no cover
                raw_histories.pop(run_id, None)
                kept_histories.pop(run_id, None)

    async def _load_browse_histories(
        self,
        selected: list[RunRecord],
        all_runs: list[RunRecord],
        *,
        stop_window: TimeWindow | None,
        shown: Callable[[ModelRequestPart | ModelResponsePart], bool],
    ) -> tuple[dict[str, list[ModelMessage]], dict[str, list[ModelMessage]], dict[str, int], bool]:
        selected_convs = {r.conversation_id for r in selected}
        stated = [r for r in all_runs if r.conversation_id in selected_convs]
        await self._index.refresh([r.run_id for r in stated], every_run=False)
        replaced_by_run, spans, lengths, expected_regs = await self._index.read(
            lambda reader: _browse_meta(reader, selected, stated)
        )
        raw_histories: dict[str, list[ModelMessage]] = {}
        kept_histories: dict[str, list[ModelMessage]] = {}
        loaded_ids: list[str] = []
        decoded_total = 0
        truncated = False
        for run in selected:
            start, end = spans.get(run.run_id, 0), lengths.get(run.run_id, 0)
            if start >= end or expected_regs.get(run.run_id) is None:
                continue
            if decoded_total > 0 and decoded_total + (end - start) > _MAX_BROWSE_DECODED_MESSAGES:
                truncated = True
                break
            try:
                [(_, raw)] = await self._index.windows(run.run_id, [(start, end)])
            except _Undecodable:
                _logger.warning('Browse skipped run %s: a stored message it holds does not decode', run.run_id)
                continue
            decoded_total += len(raw)
            kept = _without_replaced(raw, replaced_by_run[run.run_id])
            raw_histories[run.run_id] = raw
            kept_histories[run.run_id] = kept
            loaded_ids.append(run.run_id)
            if stop_window is not None and _has_visible_in_window(kept, stop_window, shown):
                break
        await self._drop_reregistered_runs(loaded_ids, expected_regs, raw_histories, kept_histories)
        return raw_histories, kept_histories, spans, truncated

    async def _browse_turns(
        self,
        *,
        conversation_id: str | None,
        window: TimeWindow,
        before: TurnKey | None,
        limit: int,
        shown: Callable[[ModelRequestPart | ModelResponsePart], bool],
        mint_refs: bool,
    ) -> BrowseResult:
        all_runs = await self._store.list_runs(conversation_id=conversation_id)
        selected, partial_runs = select_browse_runs(all_runs, window=window, before=before)
        if not selected:
            return BrowseResult(turns=[], has_more=False, partial=partial_runs, unindexed_partial=False)
        stop_window = window if (limit == 1 and before is None and not mint_refs) else None
        raw_histories, kept_histories, spans, truncated = await self._load_browse_histories(
            selected, all_runs, stop_window=stop_window, shown=shown
        )
        return await anyio.to_thread.run_sync(
            partial(
                build_run_browse_result,
                selected,
                raw_histories,
                kept_histories,
                window,
                before,
                limit,
                shown,
                mint_refs,
                partial_runs or truncated,
                offsets=spans,
                unindexed_partial=False,
            )
        )

    async def _search_hits_with_counts(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> tuple[list[SearchHit], int | None, int | None]:
        hits = await self._search_hits(
            query, conversation_id=conversation_id, run_id=run_id, limit=limit, context_lines=context_lines
        )
        return hits, None, None

    async def _locate_ref(self, ref: StoreRef | RunRef, conversation_id: str | None) -> LocatedHistory | None:
        if not isinstance(ref, RunRef):
            return None
        return await self._locate(ref, conversation_id=conversation_id)

    async def _locate(self, ref: RunRef, *, conversation_id: str | None) -> LocatedHistory | None:
        """Authorize and locate `ref` via the index without merging full snapshots across conversation runs."""
        runs, stated = await self._scoped_runs(conversation_id, ref.r, None)
        if not runs:
            return None
        run = runs[0]
        await self._index.refresh([r.run_id for r in stated], every_run=False)
        replaced, run_len, registration = await self._index.read(lambda reader: _locate_meta(reader, run, stated))
        if registration is None or ref.i >= run_len:
            return None
        # Load at most 11 messages around `ref.i` (covering max +/-4 directional window plus +/-1 neighbor for nav refs).
        start = max(0, ref.i - 5)
        end = min(run_len, ref.i + 6)
        try:
            [(_, raw_messages)] = await self._index.windows(run.run_id, [(start, end)])
        except _Undecodable:
            _logger.warning('Read in run %s left out: a stored message it shows does not decode', run.run_id)
            return None
        # Recheck the run's registration after loading (as `_reload` does) so a run deleted and reused under another
        # conversation between metadata lookup and window load cannot leak neighboring messages.
        after_registration = await self._index.read(lambda reader: reader.registrations([run.run_id]).get(run.run_id))
        local_target = ref.i - start
        if (
            after_registration != registration
            or local_target >= len(raw_messages)
            or message_fingerprint(raw_messages[local_target]) != ref.h
        ):
            return None
        kept_messages = _without_replaced(raw_messages, replaced)
        located_messages = [
            LocatedMessage(original=orig, kept=kept) for orig, kept in zip(raw_messages, kept_messages, strict=True)
        ]
        return LocatedHistory(
            messages=located_messages,
            target_index=local_target,
            index_offset=start,
            direction=ref.d,
            conversation_id=run.conversation_id,
            run_id=run.run_id,
            target_timestamp=kept_messages[local_target].timestamp,
            title=None,
            boundary_label='run',
            mint_ref=lambda idx, direction: encode_run_ref(run.run_id, start + idx, raw_messages[idx], direction),
        )

    async def _scoped_runs(
        self, conversation_id: str | None, run_id: str | None, conversation_ids: Collection[str] | None
    ) -> tuple[list[RunRecord], list[RunRecord]]:
        """The runs to search, and every run of their conversations in scope, which decide what was replaced."""
        scope = await self._store.list_runs(conversation_id=conversation_id)
        if conversation_ids is not None:
            allowed = set(conversation_ids)
            scope = [run for run in scope if run.conversation_id in allowed]
        runs = scope if run_id is None else [run for run in scope if run.run_id == run_id]
        conversations = {run.conversation_id for run in runs}
        stated = [run for run in scope if run.conversation_id in conversations]
        # SQLite before 3.42 cuts a JSON string at a NUL, which would let one run id select another's rows.
        if any('\x00' in run.run_id for run in stated):
            raise ValueError('`SqliteIndexedHistorySource` cannot search a run id holding a NUL character.')
        return runs, stated

    async def _reload(self, windows: list[_Window]) -> list[SearchHit]:
        """Load each window's messages from the store, dropping a window whose run changed since it was ranked."""
        by_run: dict[str, list[_Window]] = {}
        for window in windows:
            by_run.setdefault(window.run.run_id, []).append(window)
        loaded: dict[int, tuple[list[tuple[str, str]], list[ModelMessage]]] = {}
        for run_id, run_windows in by_run.items():
            spans = [(window.start, window.start + len(window.keys)) for window in run_windows]
            try:
                found_windows = await self._index.windows(run_id, spans)
            except _Undecodable:
                _logger.warning('Matches in run %s left out: a stored message they show does not decode', run_id)
                continue
            for window, found in zip(run_windows, found_windows):
                loaded[id(window)] = found
        # Read after the histories, so a run id reused before or during the reload is caught.
        registrations = await self._index.read(lambda reader: reader.registrations(list(by_run)))
        hits: list[SearchHit] = []
        for window in windows:
            if (found := loaded.get(id(window))) is None:
                continue
            keys, messages = found
            if keys != window.keys or registrations.get(window.run.run_id) != window.registration:
                continue
            # Filtered after the keys check, which compares the record as indexed.
            cleaned = _without_replaced(messages, window.replaced)
            orig_match = messages[window.match_offset]
            hits.append(
                SearchHit(
                    match=HistoryMatch(
                        messages=cleaned,
                        conversation_id=window.run.conversation_id,
                        run_id=window.run.run_id,
                        first_index=window.start,
                        timestamp=orig_match.timestamp,
                    ),
                    ref=encode_run_ref(window.run.run_id, window.start + window.match_offset, orig_match),
                    match_offset=window.match_offset,
                    original_match_message=orig_match,
                )
            )
        return hits
