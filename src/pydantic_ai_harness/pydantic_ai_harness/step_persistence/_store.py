"""Storage backends for step events, snapshots, and tool-effect records."""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol, TypeVar, runtime_checkable
from uuid import uuid4

import anyio.lowlevel
import anyio.to_thread
from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
from pydantic_ai_harness.media import (
    FileMediaStore,
    MediaStore,
    SqliteMediaStore,
    externalize_media,
    restore_media,
)
from pydantic_ai_harness.step_persistence._context import incremental_save_hint
from pydantic_ai_harness.step_persistence._messages import (
    INSTRUCTIONS_THRESHOLD_BYTES,
    extract_instructions,
    instruction_ref,
    instruction_refs,
    keyed_messages,
    restore_instructions,
)
from pydantic_ai_harness.step_persistence._types import (
    ContinuableSnapshot,
    EventKind,
    RunRecord,
    SnapshotState,
    StepEvent,
    ToolEffectRecord,
    ToolEffectStatus,
)

_logger = logging.getLogger(__name__)

_BUSY_TIMEOUT_SECONDS = 30.0
"""How long a connection `SqliteStepStore` opens waits for another writer before `database is locked`.

SQLite allows one writer at a time, and on a database shared by several processes a snapshot
write can hold the lock for seconds, longer than the 5 second `sqlite3.connect` default.
"""


def _atomic_write_text(path: Path, text: str) -> os.stat_result:
    """Write `text` to `path` so a concurrent reader sees either the old file or the new one.

    Run and snapshot files are read while a run is still writing -- by a resuming
    worker, or by the `conversation_search` corpus reader. A plain `write_text`
    truncates first, so a reader can observe a half-written file. Writing to a
    uniquely-named temporary sibling and `os.replace`-ing it into position makes
    the swap atomic on POSIX and Windows; the unique name keeps two concurrent
    writers from sharing a temporary. The suffix is `.tmp`, not `.json`, so a
    partial file never enters a `*.json` scan.

    Returns the written file's stat, taken from the temporary: the swap keeps its
    inode and modification time.
    """
    tmp = path.with_name(f'{path.name}.{uuid4().hex}.tmp')
    try:
        tmp.write_text(text, encoding='utf-8')
        stat = tmp.stat()
        os.replace(tmp, path)
        return stat
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


_DEFAULT_MEDIA_THRESHOLD_BYTES = 64 * 1024
_AutoMedia = Literal['auto']

_VALID_ID_RE = re.compile(r'^[A-Za-z0-9_.-]{1,200}$')

_EVENT_KIND_TABLE: dict[str, EventKind] = {
    'run_started': 'run_started',
    'run_completed': 'run_completed',
    'run_failed': 'run_failed',
    'model_request_started': 'model_request_started',
    'model_request_completed': 'model_request_completed',
    'model_request_failed': 'model_request_failed',
    'tool_call_started': 'tool_call_started',
    'tool_call_completed': 'tool_call_completed',
    'tool_call_failed': 'tool_call_failed',
}

_TOOL_STATUS_TABLE: dict[str, ToolEffectStatus] = {
    'started': 'started',
    'completed': 'completed',
    'failed': 'failed',
}


def _validate_id(value: str, *, field: str) -> None:
    r"""Reject identifiers that would let a caller escape the store directory.

    `FileStepStore` interpolates `run_id` into a path. Allowing `..`, `/`,
    `\`, empty input, or oversized values would enable path traversal.
    """
    if not _VALID_ID_RE.fullmatch(value) or '..' in value:
        raise ValueError(f'invalid {field}: {value!r}')


def _validate_max_snapshots(value: object) -> None:
    """Reject a retention bound below the correctness floor or of the wrong type.

    `None` keeps every snapshot. `1` is the smallest bound the retain
    invariant still serves both read modes at; `0` or negatives cannot. A
    non-`int` (e.g. `1.5`) passes the `< 1` check but breaks pruning later
    with a slice `TypeError` or a bad SQL bind, so reject it at construction.
    """
    if value is None:
        return
    if not isinstance(value, int):
        raise ValueError(f'max_snapshots_per_run must be an int >= 1 or None, got {value!r}')
    if value < 1:
        raise ValueError(f'max_snapshots_per_run must be >= 1 or None, got {value!r}')


def _snapshot_key_sequence(key: str) -> int | None:
    """Return the monotonic prefix used by `StepPersistence` snapshot keys."""
    prefix, separator, _ = key.partition(':')
    if not separator:
        return None
    try:
        value = int(prefix)
    except ValueError:
        return None
    return value if value >= 0 else None


def _retained_seqs(entries: list[tuple[int, SnapshotState]], keep: int) -> set[int]:
    """Return the `seq` values to keep when bounding a run to `keep` snapshots.

    The retain set is the newest `keep` by `seq`, plus the newest snapshot
    overall and the newest `complete` snapshot. The last two hold the
    invariant that both read modes stay served:
    `latest_snapshot(include_interrupted=True)` needs the newest overall, and
    the default read needs the newest `complete`. They survive the case where
    the newest `keep` snapshots are all `interrupted` and the newest resumable
    `complete` sits below that window. `entries` need not be sorted.
    """
    if not entries:  # pragma: no cover
        return set()
    by_seq = sorted(entries, key=lambda entry: entry[0])
    retained = {seq for seq, _ in by_seq[-keep:]}
    retained.add(by_seq[-1][0])
    complete_seqs = [seq for seq, state in by_seq if state == 'complete']
    if complete_seqs:
        retained.add(complete_seqs[-1])
    return retained


@runtime_checkable
class StepStore(Protocol):
    """Async protocol for step-persistence backends.

    All methods are async so the same protocol covers in-memory stores and
    file/database stores that would otherwise block the event loop.

    `latest_snapshot` returns the newest snapshot whose `state` is
    `complete`; with `include_interrupted=True` it returns the newest
    snapshot regardless of state (see `SnapshotState`).
    """

    async def register_run(self, record: RunRecord) -> None: ...  # pragma: no cover

    async def get_run(self, *, run_id: str) -> RunRecord | None: ...  # pragma: no cover

    async def list_runs(
        self,
        *,
        parent_run_id: str | None = None,
        conversation_id: str | None = None,
    ) -> list[RunRecord]:
        """Return matching `RunRecord`s sorted by `started_at` ascending.

        Both filters are optional and AND-combine when both are set. The
        chronological ordering is part of the protocol -- callers may pick
        the most recent run with `[-1]`.
        """
        ...  # pragma: no cover

    async def append_event(self, event: StepEvent) -> None: ...  # pragma: no cover

    async def list_events(self, *, run_id: str) -> list[StepEvent]: ...  # pragma: no cover

    async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None: ...  # pragma: no cover

    async def latest_snapshot(
        self, *, run_id: str, include_interrupted: bool = False
    ) -> ContinuableSnapshot | None: ...  # pragma: no cover

    async def record_tool_effect(self, record: ToolEffectRecord) -> None: ...  # pragma: no cover

    async def get_tool_effect(
        self, *, run_id: str, tool_call_id: str
    ) -> ToolEffectRecord | None: ...  # pragma: no cover

    async def list_unresolved_tool_effects(self, *, run_id: str) -> list[ToolEffectRecord]: ...  # pragma: no cover


class InMemoryStepStore:
    """Process-local store, suitable for tests and single-process orchestrators.

    Pass `max_snapshots_per_run` to bound per-run snapshot growth (see
    `save_snapshot`). `None` keeps every snapshot.
    """

    def __init__(self, *, max_snapshots_per_run: int | None = None) -> None:
        _validate_max_snapshots(max_snapshots_per_run)
        self._max_snapshots_per_run = max_snapshots_per_run
        self._runs: dict[str, RunRecord] = {}
        self._events: dict[str, list[StepEvent]] = defaultdict(list)
        self._snapshots: dict[str, list[ContinuableSnapshot]] = defaultdict(list)
        self._snapshot_key_high_water: dict[str, tuple[int, set[str]]] = {}
        self._tool_effects: dict[tuple[str, str], ToolEffectRecord] = {}

    async def register_run(self, record: RunRecord) -> None:
        self._runs[record.run_id] = record

    async def get_run(self, *, run_id: str) -> RunRecord | None:
        return self._runs.get(run_id)

    async def list_runs(
        self,
        *,
        parent_run_id: str | None = None,
        conversation_id: str | None = None,
    ) -> list[RunRecord]:
        records = [
            r
            for r in self._runs.values()
            if (parent_run_id is None or r.parent_run_id == parent_run_id)
            and (conversation_id is None or r.conversation_id == conversation_id)
        ]
        return sorted(records, key=lambda r: r.started_at)

    async def append_event(self, event: StepEvent) -> None:
        events = self._events[event.run_id]
        if event.idempotency_key is not None:
            for prior in events:
                if prior.idempotency_key == event.idempotency_key:
                    return
        events.append(event)

    async def list_events(self, *, run_id: str) -> list[StepEvent]:
        return list(self._events.get(run_id, ()))

    async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
        snaps = self._snapshots[snapshot.run_id]
        if snapshot.idempotency_key is not None and not self._admit_snapshot_key(
            snapshot.run_id, snapshot.idempotency_key, snaps
        ):
            return
        snaps.append(snapshot)
        if self._max_snapshots_per_run is None or len(snaps) <= self._max_snapshots_per_run:
            return
        entries: list[tuple[int, SnapshotState]] = [(index, snap.state) for index, snap in enumerate(snaps)]
        retained = _retained_seqs(entries, self._max_snapshots_per_run)
        self._snapshots[snapshot.run_id] = [snap for index, snap in enumerate(snaps) if index in retained]

    def _admit_snapshot_key(self, run_id: str, key: str, snaps: list[ContinuableSnapshot]) -> bool:
        """Record `key` as saved for `run_id`, or return `False` when it replays an earlier or already-saved write."""
        sequence = _snapshot_key_sequence(key)
        high_water = self._snapshot_key_high_water.get(run_id)
        if sequence is not None and high_water is not None:
            prior_sequence, keys_at_high_water = high_water
            if sequence < prior_sequence or (sequence == prior_sequence and key in keys_at_high_water):
                return False
        if any(prior.idempotency_key == key for prior in snaps):
            return False
        if sequence is not None:
            # Only keys at the highest sequence are retained, bounding replay suppression
            # independently of snapshot retention while rejecting every older operation.
            if high_water is None or sequence > high_water[0]:
                self._snapshot_key_high_water[run_id] = (sequence, {key})
            else:
                high_water[1].add(key)
        return True

    async def latest_snapshot(self, *, run_id: str, include_interrupted: bool = False) -> ContinuableSnapshot | None:
        snaps = self._snapshots.get(run_id)
        if not snaps:
            return None
        for snap in reversed(snaps):
            if include_interrupted or snap.state == 'complete':
                return snap
        return None

    async def list_snapshots(self, *, run_id: str, include_interrupted: bool = False) -> list[ContinuableSnapshot]:
        """Return retained snapshots for `run_id` in write order.

        Mirrors the `latest_snapshot` gate: `interrupted` snapshots are skipped
        unless `include_interrupted=True`. Not part of the `StepStore` protocol:
        the `conversation_search` capability consumes it through its narrower
        `SnapshotStore` protocol.
        """
        snaps = self._snapshots.get(run_id, ())
        return [snap for snap in snaps if include_interrupted or snap.state == 'complete']

    async def record_tool_effect(self, record: ToolEffectRecord) -> None:
        self._tool_effects[(record.run_id, record.tool_call_id)] = record

    async def get_tool_effect(self, *, run_id: str, tool_call_id: str) -> ToolEffectRecord | None:
        return self._tool_effects.get((run_id, tool_call_id))

    async def list_unresolved_tool_effects(self, *, run_id: str) -> list[ToolEffectRecord]:
        return [r for r in self._tool_effects.values() if r.run_id == run_id and r.status == 'started']


def _opt_str(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f'expected str|None, got {type(value).__name__}')
    return value


def _snapshot_state(value: object) -> SnapshotState:
    """Parse a persisted snapshot `state`, defaulting missing values to `complete`.

    Rows and files written before the field existed were all gate-checked
    provider-valid, so `complete` is the correct reading for them.
    """
    if value is None or value == 'complete':
        return 'complete'
    if value == 'interrupted':
        return 'interrupted'
    raise ValueError(f'unknown snapshot state: {value!r}')


def _snapshot_fields_ok(data: dict[str, object]) -> bool:
    """Whether a parsed snapshot file has the fields the loader reads.

    Checks presence of `messages`, `timestamp`, and `step_index` -- the fields
    `_sync_load_latest_snapshot` needs to rebuild a `ContinuableSnapshot`. A
    file that is valid JSON but omits them (e.g. `{"state": "complete"}`) is not
    a snapshot; the prune and the read path skip it so it is never retained
    over, nor returned instead of, a valid snapshot -- matching how they skip a
    file that fails to parse. A file that has the fields but with wrong types is
    a distinct corruption the loader still rejects loudly.
    """
    return 'messages' in data and 'timestamp' in data and 'step_index' in data


_STR_STR_DICT_ADAPTER: TypeAdapter[dict[str, str]] = TypeAdapter(dict[str, str])
_OBJECT_DICT_ADAPTER: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])
_STRING_ADAPTER: TypeAdapter[str] = TypeAdapter(str)
_OBJECT_LIST_ADAPTER: TypeAdapter[list[object]] = TypeAdapter(list[object])
# How many runs' last snapshots a `SqliteStepStore` remembers, so a long-lived store doesn't grow with its runs.
_LAST_SAVED_RUNS = 64


class _StoredMessages(TypedDict):
    """What a snapshot row's `messages` column holds when its history is in `snapshot_message_refs`."""

    stored_messages: int


_STORED_MESSAGES_ADAPTER: TypeAdapter[_StoredMessages] = TypeAdapter(_StoredMessages)


def _store_messages(conn: sqlite3.Connection, snapshot_seq: int, messages: list[object], offset: int = 0) -> None:
    """Store the messages `snapshot_messages` lacks and reference each from the snapshot, in order.

    `messages` start at position `offset`; the snapshot's earlier references are written separately.
    Long request `instructions` are stored once in `snapshot_instructions` and linked from each
    referencing message so snapshot pruning and deletion release them with the messages.
    """
    extracted, instructions = extract_instructions(messages)
    keyed = keyed_messages(extracted)
    if instructions:
        conn.executemany(
            'INSERT OR IGNORE INTO snapshot_instructions (sha256, instructions) VALUES (?, ?)',
            instructions.items(),
        )
    conn.executemany('INSERT OR IGNORE INTO snapshot_messages (sha256, message) VALUES (?, ?)', keyed)
    if instructions:
        message_instructions = [
            (message_sha256, instructions_sha256)
            for (message_sha256, _), message in zip(keyed, extracted)
            if (instructions_sha256 := instruction_ref(message)) is not None
        ]
        conn.executemany(
            'INSERT OR IGNORE INTO snapshot_message_instructions (message_sha256, instructions_sha256) VALUES (?, ?)',
            message_instructions,
        )
    conn.executemany(
        'INSERT INTO snapshot_message_refs (snapshot_seq, position, sha256) VALUES (?, ?, ?)',
        [(snapshot_seq, offset + position, sha256) for position, (sha256, _) in enumerate(keyed)],
    )


def _has_message_refs(conn: sqlite3.Connection, run_id: str, parent_seq: int, count: int) -> bool:
    """Whether the run's `parent_seq` snapshot still references at least `count` messages."""
    row = conn.execute(
        'SELECT COUNT(*) FROM snapshot_message_refs r JOIN snapshots s ON s.seq = r.snapshot_seq '
        'WHERE r.snapshot_seq = ? AND s.run_id = ? AND r.position < ?',
        (parent_seq, run_id, count),
    ).fetchone()
    return row[0] == count


def _copy_message_refs(conn: sqlite3.Connection, seq: int, run_id: str, parent_seq: int, count: int) -> None:
    """Reference from `seq` the first `count` messages of the run's `parent_seq` snapshot."""
    conn.execute(
        'INSERT INTO snapshot_message_refs (snapshot_seq, position, sha256) '
        'SELECT ?, r.position, r.sha256 FROM snapshot_message_refs r '
        'JOIN snapshots s ON s.seq = r.snapshot_seq WHERE r.snapshot_seq = ? AND s.run_id = ? AND r.position < ?',
        (seq, parent_seq, run_id, count),
    )


_INLINE_INSTRUCTIONS = (
    "json_extract(message, '$.kind') = 'request' AND json_type(message, '$.instructions') = 'text' "
    f"AND length(CAST(json_extract(message, '$.instructions') AS BLOB)) >= {INSTRUCTIONS_THRESHOLD_BYTES}"
)
"""Matches the stored messages written before long instructions were stored once, which hold them inline.

SQL measures text in the database's encoding, so in a UTF-16 database it also matches instructions
too short to store apart; `_compact_message` leaves those as they are.
"""


def _compact_message(conn: sqlite3.Connection, sha256: str, message: str) -> bool:
    """Store stored message `sha256`'s long inline `instructions` once, and point its references at the result.

    The message's key is the hash of its JSON, so the message without its instructions is stored
    under a new key, every snapshot reference moves to it, and the old row is deleted. Returns whether
    the instructions were long enough to store apart.
    """
    (extracted,), instructions = extract_instructions([json.loads(message)])
    if not instructions:
        return False
    ((new_sha256, text),) = keyed_messages([extracted])
    conn.executemany(
        'INSERT OR IGNORE INTO snapshot_instructions (sha256, instructions) VALUES (?, ?)', instructions.items()
    )
    conn.execute('INSERT OR IGNORE INTO snapshot_messages (sha256, message) VALUES (?, ?)', (new_sha256, text))
    conn.execute(
        'INSERT OR IGNORE INTO snapshot_message_instructions (message_sha256, instructions_sha256) VALUES (?, ?)',
        (new_sha256, instruction_ref(extracted)),
    )
    conn.execute('UPDATE snapshot_message_refs SET sha256 = ? WHERE sha256 = ?', (new_sha256, sha256))
    conn.execute('DELETE FROM snapshot_messages WHERE sha256 = ?', (sha256,))
    return True


def _share_prefix(conn: sqlite3.Connection, seq: int, run_id: str, parent_seq: int, shared: int) -> None:
    """Reference from `seq` the first `shared` messages of the run's `parent_seq` snapshot, keeping one copy.

    The new snapshot gets every reference, and the parent becomes a delta of it: `base_seq` and
    `prefix_len` say its first `shared` messages are `seq`'s, and it keeps references only from
    there on. So a run's references grow with its history, not with snapshots times history.

    The newest snapshot and the newest `complete` one keep all their references, so a build that
    predates deltas still reads `latest_snapshot` in both modes. A parent that is still the newest
    `complete` snapshot is marked as a delta but keeps its references until a newer `complete`
    snapshot is saved. Deleting a snapshot that others are deltas of gives them the references they
    took from it, by the `snapshots_rebase_dependents` trigger, so pruning keeps every history whole.
    """
    conn.execute('UPDATE snapshots SET base_seq = ?, prefix_len = ? WHERE seq = ?', (seq, shared, parent_seq))
    complete = [
        row[0]
        for row in conn.execute(
            "SELECT seq FROM snapshots WHERE run_id = ? AND state = 'complete' ORDER BY seq DESC LIMIT 2", (run_id,)
        )
    ]
    if complete[:1] == [parent_seq]:
        _copy_message_refs(conn, seq, run_id, parent_seq, shared)
        return
    conn.execute(
        'UPDATE snapshot_message_refs SET snapshot_seq = ? WHERE snapshot_seq = ? AND position < ?',
        (seq, parent_seq, shared),
    )
    if complete[:1] == [seq] and len(complete) == 2 and complete[1] != parent_seq:
        # The new snapshot takes over as the newest `complete` one, so the previous one becomes its delta.
        conn.execute(
            'DELETE FROM snapshot_message_refs WHERE snapshot_seq = ? AND position < '
            '(SELECT prefix_len FROM snapshots WHERE seq = ? AND base_seq IS NOT NULL)',
            (complete[1], complete[1]),
        )


_INLINE_HISTORY = "substr(messages, 1, 1) != '{'"
"""Matches the snapshot rows written before messages were stored once, which hold the history's JSON list."""


def _compact_snapshot(conn: sqlite3.Connection, seq: int, history: str) -> bool:
    """Move snapshot `seq`'s inline `history` to stored messages; whether it did."""
    try:
        messages = _OBJECT_LIST_ADAPTER.validate_json(history)
    except ValidationError:
        _logger.warning('Skipping snapshot %d, whose history is not a JSON list', seq)
        return False
    _store_messages(conn, seq, messages)
    conn.execute(
        'UPDATE snapshots SET messages = ? WHERE seq = ?',
        (json.dumps(_StoredMessages(stored_messages=len(messages))), seq),
    )
    return True


@contextmanager
def _atomically(conn: sqlite3.Connection, *, store_owned: bool, begin: str = 'BEGIN') -> Generator[None]:
    """Run the statements inside as one transaction, so they apply, and are read, all together.

    On a connection the store opened, `begin` starts the transaction, and an exception
    leaves it for closing the connection to roll back. On a caller's connection, a
    savepoint joins any transaction the caller has open, so committing that stays theirs.
    """
    if store_owned:
        conn.execute(begin)
        yield
        conn.execute('COMMIT')
        return
    conn.execute('SAVEPOINT step_store')
    try:
        yield
    except BaseException:
        conn.execute('ROLLBACK TO step_store')
        conn.execute('RELEASE step_store')
        raise
    conn.execute('RELEASE step_store')


def _referenced_messages(
    conn: sqlite3.Connection, seqs_sql: str, params: tuple[object, ...]
) -> dict[int, list[str | None]]:
    """Each snapshot's referenced message JSON in order, `None` for a message that is missing."""
    histories: dict[int, list[str | None]] = {}
    for seq, message in conn.execute(
        'SELECT r.snapshot_seq, m.message FROM snapshot_message_refs r '
        'LEFT JOIN snapshot_messages m ON m.sha256 = r.sha256 '
        f'WHERE r.snapshot_seq IN ({seqs_sql}) ORDER BY r.snapshot_seq, r.position',
        params,
    ):
        histories.setdefault(seq, []).append(message)
    return histories


_Ref = TypeVar('_Ref')


def _resolve_deltas(
    conn: sqlite3.Connection,
    seqs_sql: str,
    params: tuple[object, ...],
    read: Callable[[str, tuple[object, ...]], dict[int, list[_Ref]]],
) -> dict[int, list[_Ref]]:
    """Each snapshot's full history of what `read` returns per reference, in order.

    A snapshot stored as a delta (see `_share_prefix`) lacks the references before its `prefix_len`
    and takes those messages from its `base_seq` snapshot, so the bases it needs are read too, even
    ones `seqs_sql` leaves out. A snapshot whose `prefix_len` is set but which still references its
    first message is whole.
    """
    histories: dict[int, list[_Ref]] = {}
    deltas: dict[int, tuple[int, int]] = {}
    seen: set[int] = set()
    while True:
        for seq, base_seq, prefix_len, whole in conn.execute(
            'SELECT seq, base_seq, prefix_len, EXISTS ('
            'SELECT 1 FROM snapshot_message_refs r WHERE r.snapshot_seq = s.seq AND r.position = 0'
            f') FROM snapshots s WHERE seq IN ({seqs_sql})',
            params,
        ):
            seen.add(seq)
            if base_seq is not None and prefix_len and not whole:
                deltas[seq] = (base_seq, prefix_len)
        histories.update(read(seqs_sql, params))
        missing = sorted({base_seq for base_seq, _ in deltas.values()} - seen)
        if not missing:
            break
        seen.update(missing)
        seqs_sql, params = ','.join('?' * len(missing)), tuple(missing)
    # A base is always newer than its delta, so resolving newest first finds every base already whole.
    for seq in sorted(deltas, reverse=True):
        base_seq, prefix_len = deltas[seq]
        histories[seq] = histories.get(base_seq, [])[:prefix_len] + histories.get(seq, [])
    return histories


def _snapshot_histories(
    conn: sqlite3.Connection, seqs_sql: str, params: tuple[object, ...]
) -> tuple[dict[int, list[str | None]], dict[str, str]]:
    """Each snapshot's full referenced history, and the stored `instructions` it references."""
    instructions: dict[str, str] = {}

    def read(sql: str, values: tuple[object, ...]) -> dict[int, list[str | None]]:
        instructions.update(_referenced_instructions(conn, sql, values))
        return _referenced_messages(conn, sql, values)

    return _resolve_deltas(conn, seqs_sql, params, read), instructions


def snapshot_references(conn: sqlite3.Connection, seqs: list[int]) -> dict[int, list[str]]:
    """Each snapshot's stored message keys (SHA-256) in history order, put together as the store's own reads do.

    For `SqliteIndexedHistorySource`, which keeps its index in the store's database.
    """

    def read(sql: str, values: tuple[object, ...]) -> dict[int, list[str]]:
        references: dict[int, list[str]] = {}
        for seq, sha256 in conn.execute(
            f'SELECT snapshot_seq, sha256 FROM snapshot_message_refs WHERE snapshot_seq IN ({sql}) '
            'ORDER BY snapshot_seq, position',
            values,
        ):
            references.setdefault(seq, []).append(sha256)
        return references

    return _resolve_deltas(conn, 'SELECT value FROM json_each(?)', (json.dumps(seqs),), read)


def _shared_prefix(parent: list[str], child: list[str]) -> int:
    """How many leading messages `parent` and `child` reference in common, by SHA-256."""
    shared = 0
    for left, right in zip(parent, child):
        if left != right:
            break
        shared += 1
    return shared


def _rewrite_run_deltas(conn: sqlite3.Connection, run_id: str) -> int:
    """Rewrite `run_id`'s full-reference snapshots as deltas of the next one sharing a prefix; how many it did.

    Reproduces the layout `_share_prefix` leaves when a run is saved incrementally, for rows a build that
    predates deltas wrote whole: each snapshot but the newest becomes a delta of its immediate successor,
    keeping references only for the messages the successor doesn't share. The newest `complete` one keeps
    them all, marked as a delta so the next `complete` save trims it, as `_share_prefix` would. A
    snapshot already stored as a delta, or one sharing no prefix with its successor (after a mid-run
    compaction, say), is left as it is. One marked as a delta but still whole, which is no longer the newest
    `complete` one, is trimmed: the `complete` save after it had no incremental hint, so `_share_prefix`
    never trimmed it. The full histories are read once, before any row changes, so the shared prefixes
    don't depend on the rewrite order.
    """
    snapshots = conn.execute(
        'SELECT seq, state, base_seq, prefix_len, EXISTS ('
        'SELECT 1 FROM snapshot_message_refs r WHERE r.snapshot_seq = s.seq AND r.position = 0'
        ') FROM snapshots s WHERE run_id = ? ORDER BY seq',
        (run_id,),
    )
    rows = snapshots.fetchall()
    seqs = [row[0] for row in rows]
    # Empty when the run was pruned since it was found.
    keep = {*seqs[-1:], *[row[0] for row in rows if row[1] == 'complete'][-1:]}
    histories = snapshot_references(conn, seqs)
    rewritten = 0
    for index, (seq, _state, base_seq, prefix_len, whole) in enumerate(rows[:-1]):
        if base_seq is not None:
            if whole and seq not in keep:
                conn.execute(
                    'DELETE FROM snapshot_message_refs WHERE snapshot_seq = ? AND position < ?', (seq, prefix_len)
                )
                rewritten += 1
            continue
        successor = seqs[index + 1]
        shared = _shared_prefix(histories.get(seq, []), histories.get(successor, []))
        if not shared:
            continue
        conn.execute('UPDATE snapshots SET base_seq = ?, prefix_len = ? WHERE seq = ?', (successor, shared, seq))
        if seq in keep:
            # Marked as a delta but whole, as `_share_prefix` leaves it, so the next `complete` save trims it.
            continue
        conn.execute('DELETE FROM snapshot_message_refs WHERE snapshot_seq = ? AND position < ?', (seq, shared))
        rewritten += 1
    return rewritten


def _referenced_instructions(conn: sqlite3.Connection, seqs_sql: str, params: tuple[object, ...]) -> dict[str, str]:
    """Distinct stored `instructions` referenced by the snapshots in `seqs_sql`, by SHA-256."""
    return {
        str(sha256): str(instructions)
        for sha256, instructions in conn.execute(
            'SELECT DISTINCT i.sha256, i.instructions '
            'FROM snapshot_message_refs r '
            'JOIN snapshot_message_instructions mi ON mi.message_sha256 = r.sha256 '
            'JOIN snapshot_instructions i ON i.sha256 = mi.instructions_sha256 '
            f'WHERE r.snapshot_seq IN ({seqs_sql})',
            params,
        )
    }


def _read_file_instructions(run_dir: Path, refs: set[str], *, skip_unreadable: bool = False) -> dict[str, str]:
    """Read the `<run_dir>/instructions/<sha256>.json` files named in `refs` that exist."""
    if not refs:
        return {}
    instructions_dir = run_dir / 'instructions'
    stored: dict[str, str] = {}
    for sha256 in refs:
        path = instructions_dir / f'{sha256}.json'
        try:
            stored[sha256] = path.read_text(encoding='utf-8')
        except FileNotFoundError:
            pass
        except (OSError, UnicodeDecodeError):
            if not skip_unreadable:
                raise
            _logger.warning('Skipping unreadable instruction file %s', path, exc_info=True)
    return stored


def _history_json(messages: object, referenced: list[str | None]) -> object:
    """Rebuild the JSON list of a snapshot whose history is referenced; return a row written inline as stored.

    Raises `ValueError` when the snapshot's references or messages are incomplete.
    """
    # Rows written before messages were stored once hold the JSON list itself.
    if not (isinstance(messages, str) and messages.startswith('{')):
        return messages
    expected = _STORED_MESSAGES_ADAPTER.validate_json(messages)['stored_messages']
    found = [message for message in referenced if message is not None]
    if len(found) != expected:
        raise ValueError(f'snapshot is missing {expected - len(found)} of its {expected} stored message(s)')
    return '[' + ','.join(found) + ']'


def _str_str_dict(value: object) -> dict[str, str]:
    if value is None:
        return {}
    return _STR_STR_DICT_ADAPTER.validate_python(value)


def _load_json_object(text: str) -> dict[str, object]:
    return _OBJECT_DICT_ADAPTER.validate_json(text)


def _event_to_dict(event: StepEvent) -> dict[str, object]:
    return {
        'run_id': event.run_id,
        'kind': event.kind,
        'step_index': event.step_index,
        'timestamp': event.timestamp.isoformat(),
        'conversation_id': event.conversation_id,
        'parent_run_id': event.parent_run_id,
        'agent_name': event.agent_name,
        'tool_call_id': event.tool_call_id,
        'tool_name': event.tool_name,
        'error': event.error,
        'metadata': dict(event.metadata),
        'idempotency_key': event.idempotency_key,
    }


def _event_from_dict(data: dict[str, object]) -> StepEvent:
    run_id = data['run_id']
    kind_raw = data['kind']
    step_raw = data['step_index']
    timestamp_raw = data['timestamp']
    if not (
        isinstance(run_id, str)
        and isinstance(kind_raw, str)
        and isinstance(step_raw, int)
        and isinstance(timestamp_raw, str)
    ):
        raise ValueError('event payload has wrong types')
    kind = _EVENT_KIND_TABLE.get(kind_raw)
    if kind is None:
        raise ValueError(f'unknown event kind: {kind_raw!r}')
    return StepEvent(
        run_id=run_id,
        kind=kind,
        step_index=step_raw,
        timestamp=datetime.fromisoformat(timestamp_raw),
        conversation_id=_opt_str(data.get('conversation_id')),
        parent_run_id=_opt_str(data.get('parent_run_id')),
        agent_name=_opt_str(data.get('agent_name')),
        tool_call_id=_opt_str(data.get('tool_call_id')),
        tool_name=_opt_str(data.get('tool_name')),
        error=_opt_str(data.get('error')),
        metadata=_str_str_dict(data.get('metadata')),
        idempotency_key=_opt_str(data.get('idempotency_key')),
    )


def _run_to_dict(record: RunRecord) -> dict[str, object]:
    return {
        'run_id': record.run_id,
        'conversation_id': record.conversation_id,
        'parent_run_id': record.parent_run_id,
        'agent_name': record.agent_name,
        'metadata': dict(record.metadata),
        'started_at': record.started_at.isoformat(),
        'registration_id': record.registration_id,
    }


def _run_from_dict(data: dict[str, object]) -> RunRecord:
    run_id = data['run_id']
    started_at_raw = data['started_at']
    if not (isinstance(run_id, str) and isinstance(started_at_raw, str)):
        raise ValueError('run record has wrong types')
    return RunRecord(
        run_id=run_id,
        conversation_id=_opt_str(data.get('conversation_id')),
        parent_run_id=_opt_str(data.get('parent_run_id')),
        agent_name=_opt_str(data.get('agent_name')),
        metadata=_str_str_dict(data.get('metadata')),
        started_at=datetime.fromisoformat(started_at_raw),
        registration_id=_opt_str(data.get('registration_id')),
    )


def _tool_effect_to_dict(record: ToolEffectRecord) -> dict[str, object]:
    return {
        'tool_call_id': record.tool_call_id,
        'tool_name': record.tool_name,
        'run_id': record.run_id,
        'status': record.status,
        'started_at': record.started_at.isoformat(),
        'ended_at': record.ended_at.isoformat() if record.ended_at is not None else None,
        'idempotency_key': record.idempotency_key,
        'effect_summary': record.effect_summary,
    }


_KEY_INDEX_RUNS = 64
"""How many runs `FileStepStore` keeps a `_RunKeyIndex` for; a run evicted reads its files again once."""


@dataclass
class _LogTail:
    """The idempotency keys the lines of an append-only JSONL log held up to `offset`, when last read."""

    offset: int = 0
    last_line: bytes = b''
    """The line that ends at `offset`, so a log rewritten since is read again from the start."""
    keys: set[str | None] = field(default_factory=set[str | None])


@dataclass
class _RunKeyIndex:
    """What keyed writes of one `FileStepStore` run already read, so they read only what was written since."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    """Held while the index is read or updated: worker threads share it."""
    logs: dict[Path, _LogTail] = field(default_factory=dict[Path, _LogTail])
    snapshot_keys: dict[tuple[str, int, int], object] = field(default_factory=dict[tuple[str, int, int], object])
    """The `idempotency_key` of each snapshot file by its name, inode and modification time."""


def _line_keys(data: bytes, line_key: Callable[[str], str | None]) -> set[str | None]:
    """The key `line_key` parses from each non-blank line of `data`."""
    return {line_key(raw) for raw in data.decode('utf-8').splitlines() if raw.strip()}


def _log_has_key(tails: dict[Path, _LogTail], path: Path, key: str, line_key: Callable[[str], str | None]) -> bool:
    """Whether a line of the append-only log at `path` carries `key`, parsing only lines new since the last call.

    `line_key` validates a line as a full read would and returns its key, so a corrupt line still
    raises. A log is read again from the start once it was removed, truncated, or rewritten so the
    last line read is no longer where it was. A last line without its newline, which a writer is still
    appending or a crash cut short, is parsed on every call but not remembered.
    """
    try:
        file = path.open('rb')
    except FileNotFoundError:
        tails.pop(path, None)
        return False
    with file:
        tail = tails.get(path)
        if tail is not None:
            file.seek(tail.offset - len(tail.last_line))
            if file.read(len(tail.last_line)) != tail.last_line:
                tail = None
        if tail is None:
            tail = tails[path] = _LogTail()
        file.seek(tail.offset)
        complete, newline, partial = file.read().rpartition(b'\n')
        tail.keys |= _line_keys(complete, line_key)
        if newline:
            tail.offset += len(complete) + 1
            tail.last_line = complete.rpartition(b'\n')[2] + newline
        return key in _line_keys(partial, line_key) or key in tail.keys


def _tool_effect_from_dict(data: dict[str, object]) -> ToolEffectRecord:
    tool_call_id = data['tool_call_id']
    tool_name = data['tool_name']
    run_id = data['run_id']
    status_raw = data['status']
    started_at_raw = data['started_at']
    if not (
        isinstance(tool_call_id, str)
        and isinstance(tool_name, str)
        and isinstance(run_id, str)
        and isinstance(status_raw, str)
        and isinstance(started_at_raw, str)
    ):
        raise ValueError('tool effect record has wrong types')
    status = _TOOL_STATUS_TABLE.get(status_raw)
    if status is None:
        raise ValueError(f'unknown tool effect status: {status_raw!r}')
    ended_at_raw = data.get('ended_at')
    ended_at = datetime.fromisoformat(ended_at_raw) if isinstance(ended_at_raw, str) else None
    return ToolEffectRecord(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        run_id=run_id,
        status=status,
        started_at=datetime.fromisoformat(started_at_raw),
        ended_at=ended_at,
        idempotency_key=_opt_str(data.get('idempotency_key')),
        effect_summary=_opt_str(data.get('effect_summary')),
    )


class FileStepStore:
    """Filesystem-backed store using JSONL for events/tool effects and JSON for snapshots.

    Layout under the configured root directory:

    ```text
    <root>/
      <run_id>/
        run.json
        events.jsonl
        tool_effects.jsonl
        snapshots/
          <seq>.json
        instructions/
          <sha256>.json
    ```

    Snapshot filenames are a per-run monotonic counter assigned at write
    time (see `_next_snapshot_seq`), not `step_index` -- `ctx.run_step`
    resets each `Agent.run` so a reused `run_id` would otherwise clash.
    The actual `step_index` is preserved as a field inside the JSON.

    `run_id` is validated against `[A-Za-z0-9_.-]{1,200}` (with `..` rejected)
    to prevent path traversal. Blocking I/O is dispatched to a worker thread
    via `anyio.to_thread`, so capability hooks do not stall the event loop.

    `BinaryContent` payloads and text parts at or above
    `media_threshold_bytes` (default 64 KiB) are externalized through the
    configured `MediaStore` to keep snapshot JSON small. The default backs
    onto `<root>/media/<sha256>.bin`. Pass `media_store=None` to keep
    payloads inline, or pass a custom `MediaStore` to redirect (e.g.
    `S3MediaStore(...)`). Snapshots written before text externalization
    existed still restore: `restore_media` recognizes the older marker shape.

    `max_snapshots_per_run` (default `None`, unbounded) bounds per-run
    snapshot growth: after each write, `{seq}.json` files outside the retain
    set are unlinked (see `_sync_prune_snapshots`).
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        media_store: MediaStore | None | _AutoMedia = 'auto',
        media_threshold_bytes: int = _DEFAULT_MEDIA_THRESHOLD_BYTES,
        max_snapshots_per_run: int | None = None,
    ) -> None:
        _validate_max_snapshots(max_snapshots_per_run)
        self._max_snapshots_per_run = max_snapshots_per_run
        self._root = Path(directory)
        resolved: MediaStore | None
        if media_store == 'auto':
            resolved = FileMediaStore(self._root / 'media')
        else:
            resolved = media_store
        self._media_store: MediaStore | None = resolved
        self._media_threshold_bytes = media_threshold_bytes
        # By run directory, least recently used first.
        self._key_indexes: dict[Path, _RunKeyIndex] = {}
        self._key_indexes_lock = threading.Lock()

    def _run_dir(self, run_id: str) -> Path:
        _validate_id(run_id, field='run_id')
        return self._root / run_id

    def _key_index(self, run_dir: Path) -> _RunKeyIndex:
        """The key index of `run_dir`, keeping those of the `_KEY_INDEX_RUNS` most recently used runs only."""
        with self._key_indexes_lock:
            index = self._key_indexes.pop(run_dir, None) or _RunKeyIndex()
            self._key_indexes[run_dir] = index
            if len(self._key_indexes) > _KEY_INDEX_RUNS:
                del self._key_indexes[next(iter(self._key_indexes))]
            return index

    async def register_run(self, record: RunRecord) -> None:
        await anyio.to_thread.run_sync(self._sync_register_run, record)

    def _sync_register_run(self, record: RunRecord) -> None:
        run_dir = self._run_dir(record.run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / 'snapshots').mkdir(exist_ok=True)
        _atomic_write_text(run_dir / 'run.json', json.dumps(_run_to_dict(record)))

    async def get_run(self, *, run_id: str) -> RunRecord | None:
        return await anyio.to_thread.run_sync(self._sync_get_run, run_id)

    def _sync_get_run(self, run_id: str) -> RunRecord | None:
        path = self._run_dir(run_id) / 'run.json'
        if not path.exists():
            return None
        return _run_from_dict(_load_json_object(path.read_text(encoding='utf-8')))

    async def list_runs(
        self,
        *,
        parent_run_id: str | None = None,
        conversation_id: str | None = None,
    ) -> list[RunRecord]:
        return await anyio.to_thread.run_sync(self._sync_list_runs, parent_run_id, conversation_id)

    def _sync_list_runs(
        self,
        parent_run_id: str | None,
        conversation_id: str | None,
    ) -> list[RunRecord]:
        if not self._root.exists():
            return []
        records: list[RunRecord] = []
        for sub in self._root.iterdir():
            run_file = sub / 'run.json'
            if not run_file.exists():
                continue
            record = _run_from_dict(_load_json_object(run_file.read_text(encoding='utf-8')))
            if parent_run_id is not None and record.parent_run_id != parent_run_id:
                continue
            if conversation_id is not None and record.conversation_id != conversation_id:
                continue
            records.append(record)
        return sorted(records, key=lambda r: r.started_at)

    async def append_event(self, event: StepEvent) -> None:
        await anyio.to_thread.run_sync(self._sync_append_event, event)

    def _sync_append_event(self, event: StepEvent) -> None:
        run_dir = self._run_dir(event.run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        if event.idempotency_key is not None:
            index = self._key_index(run_dir)
            with index.lock:
                if _log_has_key(
                    index.logs,
                    run_dir / 'events.jsonl',
                    event.idempotency_key,
                    lambda raw: _event_from_dict(_load_json_object(raw)).idempotency_key,
                ):
                    return
        line = json.dumps(_event_to_dict(event))
        with (run_dir / 'events.jsonl').open('a', encoding='utf-8') as file:
            file.write(line + '\n')

    async def list_events(self, *, run_id: str) -> list[StepEvent]:
        return await anyio.to_thread.run_sync(self._sync_list_events, run_id)

    def _sync_list_events(self, run_id: str) -> list[StepEvent]:
        path = self._run_dir(run_id) / 'events.jsonl'
        if not path.exists():
            return []
        events: list[StepEvent] = []
        for raw in path.read_text(encoding='utf-8').splitlines():
            if raw.strip():
                events.append(_event_from_dict(_load_json_object(raw)))
        return events

    async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
        messages_json: object = ModelMessagesTypeAdapter.dump_python(snapshot.messages, mode='json')
        if self._media_store is not None:
            messages_json = await externalize_media(
                messages_json,
                media_store=self._media_store,
                threshold_bytes=self._media_threshold_bytes,
            )
        await anyio.to_thread.run_sync(self._sync_save_snapshot, snapshot, messages_json)

    def _sync_save_snapshot(self, snapshot: ContinuableSnapshot, messages_json: object) -> None:
        run_dir = self._run_dir(snapshot.run_id)
        snap_dir = run_dir / 'snapshots'
        snap_dir.mkdir(parents=True, exist_ok=True)
        key_path = run_dir / 'snapshot-keys.jsonl'
        if snapshot.idempotency_key is not None and self._snapshot_key_saved(
            self._key_index(run_dir), key_path, snap_dir, snapshot.idempotency_key
        ):
            return
        messages, instructions = extract_instructions(_OBJECT_LIST_ADAPTER.validate_python(messages_json))
        if instructions:
            instructions_dir = run_dir / 'instructions'
            instructions_dir.mkdir(exist_ok=True)
            for sha256, dumped in instructions.items():
                instructions_path = instructions_dir / f'{sha256}.json'
                if not instructions_path.exists():
                    _atomic_write_text(instructions_path, dumped)
        payload: dict[str, object] = {
            'run_id': snapshot.run_id,
            'step_index': snapshot.step_index,
            'conversation_id': snapshot.conversation_id,
            'parent_run_id': snapshot.parent_run_id,
            'agent_name': snapshot.agent_name,
            'timestamp': snapshot.timestamp.isoformat(),
            'state': snapshot.state,
            'messages': messages,
            'idempotency_key': snapshot.idempotency_key,
        }
        seq = self._next_snapshot_seq(snap_dir)
        stat = _atomic_write_text(snap_dir / f'{seq}.json', json.dumps(payload))
        if snapshot.idempotency_key is not None:
            # Only keyed saves are indexed: they also drop the entries of pruned files, which keeps the index bounded.
            index = self._key_index(run_dir)
            with index.lock:
                index.snapshot_keys[(f'{seq}.json', stat.st_ino, stat.st_mtime_ns)] = snapshot.idempotency_key
            with key_path.open('a', encoding='utf-8') as file:
                file.write(json.dumps(snapshot.idempotency_key) + '\n')
        self._sync_prune_snapshots(snap_dir)

    @staticmethod
    def _snapshot_key_saved(index: _RunKeyIndex, key_path: Path, snap_dir: Path, key: str) -> bool:
        """Whether a snapshot with idempotency `key` was saved: in the key log, or in a snapshot file.

        The snapshot files cover a save whose file was written but whose key-log line was not.
        Nothing orders saves of one run, so that file need not be the newest one: a crash before
        the key-log line, followed by a later save, leaves an older file unlogged. Every file is
        therefore checked, but a file that parses is read once while the index holds it: the key of
        a file the store wrote or read is kept under its name, inode and modification time.
        """
        with index.lock:
            if _log_has_key(index.logs, key_path, key, _STRING_ADAPTER.validate_json):
                return True
            paths: dict[tuple[str, int, int], Path] = {}
            for path in snap_dir.glob('*.json'):
                try:
                    stat = path.stat()
                except FileNotFoundError:  # pragma: no cover -- pruned by another writer since the listing
                    continue
                paths[(path.name, stat.st_ino, stat.st_mtime_ns)] = path
            known = index.snapshot_keys = {file: k for file, k in index.snapshot_keys.items() if file in paths}
            if key in known.values():
                return True
            for file, path in paths.items():
                if file in known:
                    continue
                try:
                    prior = _load_json_object(path.read_text(encoding='utf-8'))
                except (FileNotFoundError, ValueError, ValidationError):
                    continue
                known[file] = prior.get('idempotency_key')
                if known[file] == key:
                    return True
        return False

    def _sync_prune_snapshots(self, snap_dir: Path) -> None:
        """Drop snapshot files outside the retain set when bounded.

        No-op when `max_snapshots_per_run` is `None`. Externalized media and
        per-run `<run_id>/instructions/<sha256>.json` files are content-addressed
        and may be shared with concurrent saves of the same run, so a dropped
        `{seq}.json` never unlinks them; instruction files are removed with the
        run directory (and orphaned media GC is a separate concern; see the
        capability README non-goals).

        A sibling file that fails to parse, or that parses but lacks the fields
        a snapshot needs (`_snapshot_fields_ok`), is skipped: not retained and
        not deleted. The newly-written snapshot has already landed, so a corrupt
        or structurally-incomplete older file must neither turn a bounded save
        into a failure nor be trusted as the newest `complete` snapshot and
        retained over a valid one. The read path skips the same files.

        A concurrent bounded save pruning on another worker thread can unlink a
        non-retained candidate between this enumeration and either the parse or
        the unlink below. Both tolerate the vanished file (skip / `missing_ok`),
        mirroring how `_sync_load_latest_snapshot` skips a candidate that
        disappears mid-read: the new snapshot has already landed, so a raced
        delete must not fail the save.
        """
        if self._max_snapshots_per_run is None:
            return
        paths_by_seq: dict[int, Path] = {}
        entries: list[tuple[int, SnapshotState]] = []
        for path in snap_dir.glob('*.json'):
            try:
                seq = int(path.stem)
            except ValueError:
                continue
            try:
                data = _load_json_object(path.read_text(encoding='utf-8'))
                state = _snapshot_state(data.get('state'))
            except FileNotFoundError:
                continue
            except (ValueError, ValidationError):
                continue
            if not _snapshot_fields_ok(data):
                continue
            entries.append((seq, state))
            paths_by_seq[seq] = path
        if len(entries) <= self._max_snapshots_per_run:
            return
        retained = _retained_seqs(entries, self._max_snapshots_per_run)
        for seq, path in paths_by_seq.items():
            if seq not in retained:
                path.unlink(missing_ok=True)

    @staticmethod
    def _next_snapshot_seq(snap_dir: Path) -> int:
        """Append-only monotonic counter per run directory.

        Using the snapshot's `step_index` as the filename would collide when
        the same `run_id` is reused across `Agent.run` calls -- `ctx.run_step`
        resets to 0 each call. The physical sequence is independent of
        `step_index`, which lives inside the JSON payload.
        """
        max_seq = -1
        for path in snap_dir.glob('*.json'):
            try:
                seq = int(path.stem)
            except ValueError:
                continue
            if seq > max_seq:
                max_seq = seq
        return max_seq + 1

    async def latest_snapshot(self, *, run_id: str, include_interrupted: bool = False) -> ContinuableSnapshot | None:
        loaded = await anyio.to_thread.run_sync(self._sync_load_latest_snapshot, run_id, include_interrupted)
        if loaded is None:
            return None
        data, messages_json = loaded
        if self._media_store is not None:
            messages_json = await restore_media(messages_json, media_store=self._media_store)
        messages: list[ModelMessage] = ModelMessagesTypeAdapter.validate_python(messages_json)
        timestamp_raw = data['timestamp']
        step_raw = data['step_index']
        if not (isinstance(timestamp_raw, str) and isinstance(step_raw, int)):
            raise ValueError('snapshot has wrong types')
        return ContinuableSnapshot(
            run_id=run_id,
            step_index=step_raw,
            messages=messages,
            conversation_id=_opt_str(data.get('conversation_id')),
            parent_run_id=_opt_str(data.get('parent_run_id')),
            agent_name=_opt_str(data.get('agent_name')),
            timestamp=datetime.fromisoformat(timestamp_raw),
            state=_snapshot_state(data.get('state')),
            idempotency_key=_opt_str(data.get('idempotency_key')),
        )

    def _sync_load_latest_snapshot(
        self, run_id: str, include_interrupted: bool
    ) -> tuple[dict[str, object], object] | None:
        run_dir = self._run_dir(run_id)
        snap_dir = run_dir / 'snapshots'
        if not snap_dir.exists():
            return None
        candidates: list[tuple[int, Path]] = []
        for path in snap_dir.glob('*.json'):
            try:
                candidates.append((int(path.stem), path))
            except ValueError:
                continue
        for _, path in sorted(candidates, key=lambda c: c[0], reverse=True):
            # A bounded save pruning on another worker thread can unlink a
            # non-retained candidate between this enumeration and the read.
            # The newest overall and newest `complete` are always retained, so
            # skipping a vanished candidate still reaches the right snapshot (or
            # a correct `None`).
            try:
                data = _load_json_object(path.read_text(encoding='utf-8'))
            except FileNotFoundError:
                continue
            # Skip a JSON-valid but structurally-incomplete file so it never
            # masks the newest loadable snapshot below it (see the prune).
            if not _snapshot_fields_ok(data):
                continue
            if include_interrupted or _snapshot_state(data.get('state')) == 'complete':
                messages = data['messages']
                stored = _read_file_instructions(run_dir, instruction_refs(messages))
                return data, restore_instructions(messages, stored)
        return None

    async def list_snapshots(self, *, run_id: str, include_interrupted: bool = False) -> list[ContinuableSnapshot]:
        """Return retained snapshots for `run_id` in write order.

        Mirrors the `latest_snapshot` gate: `interrupted` snapshots are skipped
        unless `include_interrupted=True`. Snapshots that fail to read or parse
        are skipped and logged, so one damaged file does not hide the rest of
        the run's history. Not part of the `StepStore` protocol: the
        `conversation_search` capability consumes it through its narrower
        `SnapshotStore` protocol.
        """
        parsed, stored_instructions = await anyio.to_thread.run_sync(self._sync_read_snapshot_texts, run_id)
        snapshots: list[ContinuableSnapshot] = []
        for data in parsed:
            # Decoding a large run takes a while: let a deadline, such as a search's, end it between snapshots.
            await anyio.lowlevel.checkpoint()
            try:
                state = _snapshot_state(data.get('state'))
                if state == 'interrupted' and not include_interrupted:
                    continue
                messages_json = restore_instructions(data.get('messages'), stored_instructions)
                if self._media_store is not None:
                    messages_json = await restore_media(messages_json, media_store=self._media_store)
                messages: list[ModelMessage] = ModelMessagesTypeAdapter.validate_python(messages_json)
                timestamp_raw = data['timestamp']
                step_raw = data['step_index']
                if not (isinstance(timestamp_raw, str) and isinstance(step_raw, int)):
                    raise ValueError('snapshot has wrong types')
                snapshots.append(
                    ContinuableSnapshot(
                        run_id=run_id,
                        step_index=step_raw,
                        messages=messages,
                        conversation_id=_opt_str(data.get('conversation_id')),
                        parent_run_id=_opt_str(data.get('parent_run_id')),
                        agent_name=_opt_str(data.get('agent_name')),
                        timestamp=datetime.fromisoformat(timestamp_raw),
                        state=state,
                        idempotency_key=_opt_str(data.get('idempotency_key')),
                    )
                )
            except Exception:
                _logger.warning('Skipping unparsable snapshot for run %s', run_id, exc_info=True)
        return snapshots

    def _sync_read_snapshot_texts(self, run_id: str) -> tuple[list[dict[str, object]], dict[str, str]]:
        run_dir = self._run_dir(run_id)
        snap_dir = run_dir / 'snapshots'
        if not snap_dir.exists():
            return [], {}
        candidates: list[tuple[int, Path]] = []
        for path in snap_dir.glob('*.json'):
            try:
                candidates.append((int(path.stem), path))
            except ValueError:
                continue
        parsed: list[dict[str, object]] = []
        refs: set[str] = set()
        for _, path in sorted(candidates, key=lambda c: c[0]):
            try:
                text = path.read_text(encoding='utf-8')
            except OSError:
                _logger.warning('Skipping unreadable snapshot file %s', path, exc_info=True)
                continue
            try:
                data = _load_json_object(text)
            except (ValueError, ValidationError):
                continue
            parsed.append(data)
            try:
                refs |= instruction_refs(data.get('messages'))
            except (ValueError, ValidationError):
                continue
        return parsed, _read_file_instructions(run_dir, refs, skip_unreadable=True)

    async def record_tool_effect(self, record: ToolEffectRecord) -> None:
        await anyio.to_thread.run_sync(self._sync_record_tool_effect, record)

    def _sync_record_tool_effect(self, record: ToolEffectRecord) -> None:
        run_dir = self._run_dir(record.run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps(_tool_effect_to_dict(record))
        with (run_dir / 'tool_effects.jsonl').open('a', encoding='utf-8') as file:
            file.write(line + '\n')

    async def get_tool_effect(self, *, run_id: str, tool_call_id: str) -> ToolEffectRecord | None:
        return await anyio.to_thread.run_sync(self._sync_get_tool_effect, run_id, tool_call_id)

    def _sync_get_tool_effect(self, run_id: str, tool_call_id: str) -> ToolEffectRecord | None:
        path = self._run_dir(run_id) / 'tool_effects.jsonl'
        if not path.exists():
            return None
        latest: ToolEffectRecord | None = None
        for raw in path.read_text(encoding='utf-8').splitlines():
            if not raw.strip():
                continue
            record = _tool_effect_from_dict(_load_json_object(raw))
            if record.tool_call_id == tool_call_id:
                latest = record
        return latest

    async def list_unresolved_tool_effects(self, *, run_id: str) -> list[ToolEffectRecord]:
        return await anyio.to_thread.run_sync(self._sync_list_unresolved_tool_effects, run_id)

    def _sync_list_unresolved_tool_effects(self, run_id: str) -> list[ToolEffectRecord]:
        path = self._run_dir(run_id) / 'tool_effects.jsonl'
        if not path.exists():
            return []
        latest_by_call: dict[str, ToolEffectRecord] = {}
        for raw in path.read_text(encoding='utf-8').splitlines():
            if not raw.strip():
                continue
            record = _tool_effect_from_dict(_load_json_object(raw))
            latest_by_call[record.tool_call_id] = record
        return [r for r in latest_by_call.values() if r.status == 'started']


_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    conversation_id TEXT,
    parent_run_id TEXT,
    agent_name TEXT,
    metadata TEXT NOT NULL,
    started_at TEXT NOT NULL,
    registration_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_conv ON runs(conversation_id);
CREATE INDEX IF NOT EXISTS idx_runs_parent ON runs(parent_run_id);
CREATE INDEX IF NOT EXISTS idx_runs_started ON runs(started_at);

CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    conversation_id TEXT,
    parent_run_id TEXT,
    agent_name TEXT,
    tool_call_id TEXT,
    tool_name TEXT,
    error TEXT,
    metadata TEXT NOT NULL,
    idempotency_key TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id, seq);

CREATE TABLE IF NOT EXISTS snapshots (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    conversation_id TEXT,
    parent_run_id TEXT,
    agent_name TEXT,
    timestamp TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'complete',
    messages TEXT NOT NULL,
    idempotency_key TEXT,
    base_seq INTEGER,
    prefix_len INTEGER
);
CREATE INDEX IF NOT EXISTS idx_snapshots_run ON snapshots(run_id, seq);

CREATE TABLE IF NOT EXISTS snapshot_idempotency_keys (
    run_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    PRIMARY KEY (run_id, idempotency_key)
);
CREATE TABLE IF NOT EXISTS tool_effects (
    run_id TEXT NOT NULL,
    tool_call_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    idempotency_key TEXT,
    effect_summary TEXT,
    PRIMARY KEY (run_id, tool_call_id)
);
"""

# Created after `_ensure_schema`'s column migrations, which must reach existing tables first.
_SQLITE_MESSAGES_SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshot_messages (
    sha256 TEXT PRIMARY KEY,
    message TEXT NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS snapshot_message_refs (
    snapshot_seq INTEGER NOT NULL,
    position INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    PRIMARY KEY (snapshot_seq, position)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_snapshot_message_refs_sha256 ON snapshot_message_refs(sha256);
CREATE TABLE IF NOT EXISTS snapshot_instructions (
    sha256 TEXT PRIMARY KEY,
    instructions TEXT NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS snapshot_message_instructions (
    message_sha256 TEXT PRIMARY KEY,
    instructions_sha256 TEXT NOT NULL
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_snapshot_message_instructions_inst
    ON snapshot_message_instructions(instructions_sha256);
CREATE INDEX IF NOT EXISTS idx_snapshots_base ON snapshots(base_seq) WHERE base_seq IS NOT NULL;
CREATE TRIGGER IF NOT EXISTS snapshots_rebase_dependents
BEFORE DELETE ON snapshots
WHEN EXISTS (SELECT 1 FROM snapshots WHERE base_seq = OLD.seq)
BEGIN
    INSERT OR IGNORE INTO snapshot_message_refs (snapshot_seq, position, sha256)
    SELECT d.seq, r.position, r.sha256 FROM snapshots d
    JOIN snapshot_message_refs r ON r.snapshot_seq = OLD.seq AND r.position < d.prefix_len
    WHERE d.base_seq = OLD.seq;
    UPDATE snapshots SET
        prefix_len = CASE WHEN OLD.base_seq IS NULL THEN NULL ELSE MIN(prefix_len, OLD.prefix_len) END,
        base_seq = OLD.base_seq
    WHERE base_seq = OLD.seq;
END;
CREATE TRIGGER IF NOT EXISTS snapshots_release_messages
AFTER DELETE ON snapshots
BEGIN
    DELETE FROM snapshot_message_refs WHERE snapshot_seq = OLD.seq;
END;
CREATE TRIGGER IF NOT EXISTS snapshot_message_refs_release
AFTER DELETE ON snapshot_message_refs
WHEN NOT EXISTS (SELECT 1 FROM snapshot_message_refs WHERE sha256 = OLD.sha256)
BEGIN
    DELETE FROM snapshot_messages WHERE sha256 = OLD.sha256;
END;
CREATE TRIGGER IF NOT EXISTS snapshot_messages_release_instructions
AFTER DELETE ON snapshot_messages
BEGIN
    DELETE FROM snapshot_message_instructions WHERE message_sha256 = OLD.sha256;
END;
CREATE TRIGGER IF NOT EXISTS snapshot_message_instructions_release
AFTER DELETE ON snapshot_message_instructions
WHEN NOT EXISTS (
    SELECT 1 FROM snapshot_message_instructions WHERE instructions_sha256 = OLD.instructions_sha256
)
BEGIN
    DELETE FROM snapshot_instructions WHERE sha256 = OLD.instructions_sha256;
END;
"""


class SqliteStepStore:
    """SQLite-backed store. Single file holds runs, events, snapshots, tool effects + media.

    Pass either `database=` (path; connections opened short-lived per call) or
    `connection=` (caller-owned `sqlite3.Connection`). When `database=` is
    used, the default `media_store` is a `SqliteMediaStore` against the same
    file (sibling `media` table), so a single-file deployment is the default.

    `BinaryContent` payloads and text parts at or above
    `media_threshold_bytes` (default 64 KiB) are externalized through that
    store, leaving a URI reference in the stored message JSON. Pass
    `media_store=None` to keep payloads inline. Snapshots written before text
    externalization existed still restore: `restore_media` recognizes the
    older marker shape.

    A caller-owned `connection=` **must** be created with
    `check_same_thread=False`. Store methods dispatch SQL onto worker threads
    via `anyio.to_thread`, so the stdlib default (`check_same_thread=True`)
    raises `sqlite3.ProgrammingError` on first use. The `database=` path sets
    this internally; `connection=` cannot, so it is the caller's responsibility.

    Concurrency: WAL mode is enabled on connections opened from a `database=`
    path (a caller-owned `connection=` keeps whatever journal mode the caller
    set). Concurrent readers + a single writer are safe; this matches the
    access pattern of one capability per `Agent.run`. Those connections wait up
    to 30 seconds for another writer, such as another process sharing the file,
    before raising `sqlite3.OperationalError: database is locked`.

    Schema:

    - `runs(run_id PK, conversation_id, parent_run_id, agent_name, metadata, started_at, registration_id)`
    - `events(seq PK AUTOINCREMENT, run_id, kind, step_index, timestamp, ..., idempotency_key)`
    - `snapshots(seq PK AUTOINCREMENT, run_id, step_index, ..., messages)` --
      the `AUTOINCREMENT` `seq` mirrors `FileStepStore._next_snapshot_seq`
      so `ctx.run_step` resets across `Agent.run` cannot collide. `messages`
      holds `{"stored_messages": N}`; rows written before messages were
      stored once hold the history's JSON list, and still read. `base_seq`
      and `prefix_len` mark a snapshot whose first `prefix_len` messages are
      those of the run's newer `base_seq` snapshot.
    - `snapshot_messages(sha256 PK, message)` -- each message's JSON once,
      keyed by its SHA-256.
    - `snapshot_message_refs(snapshot_seq, position PK, sha256)` -- each
      snapshot's history, in order, from `prefix_len` on for a snapshot that
      takes the rest from its `base_seq` one. Deleting a snapshot row deletes
      its references, and a message no snapshot references any more, by
      trigger, so pruning and deleting runs release messages without the
      caller's help. Snapshots built on a deleted one get the references they
      took from it first, by trigger too.
    - `snapshot_instructions(sha256 PK, instructions)` and
      `snapshot_message_instructions(message_sha256 PK, instructions_sha256)` --
      each distinct `ModelRequest.instructions` >= 1 KiB once, linked from its
      messages and released by trigger when the last referencing message goes.
    - `snapshot_idempotency_keys(run_id, idempotency_key PK)` -- survives pruning.
    - `tool_effects(run_id, tool_call_id PK)` -- upsert per
      `(run_id, tool_call_id)`, matching `InMemoryStepStore` semantics.
    - `media(sha256 PK, media_type, bytes, size_bytes)` -- `INSERT OR IGNORE`
      for content-addressed dedup.

    The `runs.run_id` PK enforces the "explicit `run_id` is single-shot"
    contract -- `register_run` raises `sqlite3.IntegrityError` on reuse,
    which `StepPersistence.before_run` converts to a friendlier
    `ValueError` via its own pre-check.

    `max_snapshots_per_run` (default `None`, unbounded) bounds per-run
    snapshot growth: after each write, one indexed `DELETE` prunes rows
    outside the retain set (see `_sync_prune_snapshots`).

    Every snapshot repeats the history before it, so each message's content is
    stored once and a snapshot keeps only a short reference row per message.
    When `StepPersistence` saves a snapshot that extends the run's previous one,
    the previous one keeps references only for the messages the new one
    doesn't share, so a run's references grow with its history rather than
    with snapshots times history. The newest snapshot and the newest
    `complete` one keep all their references, which builds without this
    format read through `latest_snapshot`.

    A snapshot's row, messages and references are written together: in a
    transaction on a connection the store opened, and in a savepoint on a
    caller-owned `connection=`, which commits only when the caller has no
    transaction open. Setting up the schema on first use commits the
    caller's connection regardless.
    """

    def __init__(
        self,
        *,
        database: str | Path | None = None,
        connection: sqlite3.Connection | None = None,
        media_store: MediaStore | None | _AutoMedia = 'auto',
        media_threshold_bytes: int = _DEFAULT_MEDIA_THRESHOLD_BYTES,
        max_snapshots_per_run: int | None = None,
    ) -> None:
        if (database is None) == (connection is None):
            raise ValueError('provide exactly one of `database=` or `connection=`')
        _validate_max_snapshots(max_snapshots_per_run)
        self._max_snapshots_per_run = max_snapshots_per_run
        self._database = Path(database) if database is not None else None
        self._connection = connection
        self._schema_ready = False
        resolved: MediaStore | None
        if media_store == 'auto':
            if self._database is not None:
                resolved = SqliteMediaStore(database=self._database)
            else:
                assert connection is not None
                resolved = SqliteMediaStore(connection=connection)
        else:
            resolved = media_store
        self._media_store: MediaStore | None = resolved
        self._media_threshold_bytes = media_threshold_bytes
        self._text_in_database = media_store in ('auto', None)
        """Whether restored message text already lives in this database, so `SqliteIndexedHistorySource` may index it here."""
        # Per run, the committed `seq` and idempotency key of the last incremental save, whose refs the next may copy.
        self._last_saved: OrderedDict[str, tuple[int, str | None]] = OrderedDict()

    def _open(self) -> sqlite3.Connection:
        if self._connection is not None:
            return self._connection
        assert self._database is not None
        self._database.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._database, isolation_level=None, timeout=_BUSY_TIMEOUT_SECONDS)
        try:
            # Fails while another connection holds a new database locked, as concurrent first writers can.
            conn.execute('PRAGMA journal_mode=WAL')
        except BaseException:
            conn.close()
            raise
        return conn

    def _maybe_close(self, conn: sqlite3.Connection) -> None:
        if self._connection is None:
            conn.close()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        """A connection to the store's database with the schema in place, closed afterwards if the store opened it.

        `SqliteIndexedHistorySource` keeps its full-text index in the same database through this.
        """
        conn = self._open()
        try:
            self._ensure_schema(conn)
            yield conn
        finally:
            self._maybe_close(conn)

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        if self._schema_ready:
            return
        conn.executescript(_SQLITE_SCHEMA)
        # Databases created before the `state` column existed: `CREATE TABLE
        # IF NOT EXISTS` keeps their old shape, so add the column here. The
        # default backfills existing rows as `complete`, which is correct --
        # the gated design only ever wrote provider-valid snapshots.
        # Attempt-and-catch rather than a `PRAGMA table_info` pre-check: two
        # store instances migrating the same old file concurrently would both
        # pass the pre-check and the loser's `ALTER` would raise. Only a column
        # that is already there is benign, so confirm that is what happened --
        # a locked or readonly database raises the same `OperationalError`, and
        # swallowing it would mark the schema ready while `state` is still
        # missing, with every later snapshot read failing on `no such column:
        # state` and `_schema_ready` never letting the migration retry.
        try:
            conn.execute("ALTER TABLE snapshots ADD COLUMN state TEXT NOT NULL DEFAULT 'complete'")
        except sqlite3.OperationalError:
            if 'state' not in self._snapshot_columns(conn):
                raise
        # `base_seq` and `prefix_len` store a snapshot as a delta of a newer one; see `_share_prefix`.
        for table, column, column_type in (
            ('events', 'idempotency_key', 'TEXT'),
            ('snapshots', 'idempotency_key', 'TEXT'),
            ('snapshots', 'base_seq', 'INTEGER'),
            ('snapshots', 'prefix_len', 'INTEGER'),
        ):
            try:
                conn.execute(f'ALTER TABLE {table} ADD COLUMN {column} {column_type}')
            except sqlite3.OperationalError:
                if column not in self._table_columns(conn, table):
                    raise  # pragma: no cover
        try:
            conn.execute('ALTER TABLE runs ADD COLUMN registration_id TEXT')
        except sqlite3.OperationalError:
            if 'registration_id' not in self._table_columns(conn, 'runs'):
                raise  # pragma: no cover
        conn.execute(
            'CREATE UNIQUE INDEX IF NOT EXISTS idx_events_idempotency '
            'ON events(run_id, idempotency_key) WHERE idempotency_key IS NOT NULL'
        )
        conn.executescript(
            """
            CREATE TRIGGER IF NOT EXISTS snapshots_idempotency_ignore
            BEFORE INSERT ON snapshots
            WHEN NEW.idempotency_key IS NOT NULL AND EXISTS (
                SELECT 1 FROM snapshot_idempotency_keys
                WHERE run_id = NEW.run_id AND idempotency_key = NEW.idempotency_key
            )
            BEGIN
                SELECT RAISE(IGNORE);
            END;
            CREATE TRIGGER IF NOT EXISTS snapshots_idempotency_record
            AFTER INSERT ON snapshots
            WHEN NEW.idempotency_key IS NOT NULL
            BEGIN
                INSERT OR IGNORE INTO snapshot_idempotency_keys (run_id, idempotency_key)
                VALUES (NEW.run_id, NEW.idempotency_key);
            END;
            """
        )
        conn.executescript(_SQLITE_MESSAGES_SCHEMA)
        conn.commit()
        self._schema_ready = True

    @staticmethod
    def _snapshot_columns(conn: sqlite3.Connection) -> set[str]:
        return {row[1] for row in conn.execute('PRAGMA table_info(snapshots)')}

    @staticmethod
    def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
        return {row[1] for row in conn.execute(f'PRAGMA table_info({table})')}

    async def register_run(self, record: RunRecord) -> None:
        await anyio.to_thread.run_sync(self._sync_register_run, record)

    def _sync_register_run(self, record: RunRecord) -> None:
        conn = self._open()
        try:
            self._ensure_schema(conn)
            conn.execute(
                'INSERT INTO runs ('
                'run_id, conversation_id, parent_run_id, agent_name, metadata, started_at, registration_id'
                ') VALUES (?, ?, ?, ?, ?, ?, ?)',
                (
                    record.run_id,
                    record.conversation_id,
                    record.parent_run_id,
                    record.agent_name,
                    json.dumps(dict(record.metadata)),
                    record.started_at.isoformat(),
                    record.registration_id,
                ),
            )
        finally:
            self._maybe_close(conn)

    async def get_run(self, *, run_id: str) -> RunRecord | None:
        return await anyio.to_thread.run_sync(self._sync_get_run, run_id)

    def _sync_get_run(self, run_id: str) -> RunRecord | None:
        conn = self._open()
        try:
            self._ensure_schema(conn)
            row = conn.execute(
                'SELECT run_id, conversation_id, parent_run_id, agent_name, metadata, started_at, registration_id '
                'FROM runs WHERE run_id = ?',
                (run_id,),
            ).fetchone()
        finally:
            self._maybe_close(conn)
        if row is None:
            return None
        return _run_from_row(row)

    async def list_runs(
        self,
        *,
        parent_run_id: str | None = None,
        conversation_id: str | None = None,
    ) -> list[RunRecord]:
        return await anyio.to_thread.run_sync(self._sync_list_runs, parent_run_id, conversation_id)

    def _sync_list_runs(
        self,
        parent_run_id: str | None,
        conversation_id: str | None,
    ) -> list[RunRecord]:
        conn = self._open()
        try:
            self._ensure_schema(conn)
            clauses: list[str] = []
            params: list[object] = []
            if parent_run_id is not None:
                clauses.append('parent_run_id = ?')
                params.append(parent_run_id)
            if conversation_id is not None:
                clauses.append('conversation_id = ?')
                params.append(conversation_id)
            sql = (
                'SELECT run_id, conversation_id, parent_run_id, agent_name, metadata, started_at, registration_id '
                'FROM runs'
            )
            if clauses:
                sql += ' WHERE ' + ' AND '.join(clauses)
            sql += ' ORDER BY started_at ASC'
            rows = conn.execute(sql, params).fetchall()
        finally:
            self._maybe_close(conn)
        return [_run_from_row(row) for row in rows]

    async def append_event(self, event: StepEvent) -> None:
        await anyio.to_thread.run_sync(self._sync_append_event, event)

    def _sync_append_event(self, event: StepEvent) -> None:
        conn = self._open()
        try:
            self._ensure_schema(conn)
            conn.execute(
                'INSERT INTO events ('
                'run_id, kind, step_index, timestamp, conversation_id, parent_run_id, '
                'agent_name, tool_call_id, tool_name, error, metadata, idempotency_key'
                ') VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) '
                'ON CONFLICT(run_id, idempotency_key) WHERE idempotency_key IS NOT NULL DO NOTHING',
                (
                    event.run_id,
                    event.kind,
                    event.step_index,
                    event.timestamp.isoformat(),
                    event.conversation_id,
                    event.parent_run_id,
                    event.agent_name,
                    event.tool_call_id,
                    event.tool_name,
                    event.error,
                    json.dumps(dict(event.metadata)),
                    event.idempotency_key,
                ),
            )
        finally:
            self._maybe_close(conn)

    async def list_events(self, *, run_id: str) -> list[StepEvent]:
        return await anyio.to_thread.run_sync(self._sync_list_events, run_id)

    def _sync_list_events(self, run_id: str) -> list[StepEvent]:
        conn = self._open()
        try:
            self._ensure_schema(conn)
            rows = conn.execute(
                'SELECT run_id, kind, step_index, timestamp, conversation_id, parent_run_id, '
                'agent_name, tool_call_id, tool_name, error, metadata, idempotency_key '
                'FROM events WHERE run_id = ? ORDER BY seq ASC',
                (run_id,),
            ).fetchall()
        finally:
            self._maybe_close(conn)
        return [_event_from_row(row) for row in rows]

    async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
        """Save `snapshot`.

        Its messages are shared with the run, so an override that changes them must pass a copy
        (`dataclasses.replace`) rather than edit them in place.
        """
        hint = incremental_save_hint.get()
        if (
            hint is not None
            and hint.store is self
            and hint.snapshot is snapshot
            and len(snapshot.messages) == len(hint.messages)
            and all(actual is expected for actual, expected in zip(snapshot.messages, hint.messages))
        ):
            parent = self._last_saved.get(snapshot.run_id)
            if parent is not None and parent[1] == hint.parent_idempotency_key:
                await self._save(snapshot, hint.unchanged_prefix, parent[0])
            else:
                await self._save(snapshot, 0, 0)
            return
        await self._save(snapshot, 0, 0)
        # Only a hinted save's snapshot may be built on, as `StepPersistence` knows its prefix.
        self._last_saved.pop(snapshot.run_id, None)

    async def _save(self, snapshot: ContinuableSnapshot, shared: int, parent_seq: int) -> None:
        run_id = snapshot.run_id
        try:
            messages_json = await self._serialize(snapshot.messages[shared:])
            seq = await anyio.to_thread.run_sync(self._sync_save_snapshot, snapshot, messages_json, shared, parent_seq)
            if seq == 'parent_gone':
                # Pruned or deleted elsewhere: store the prefix afresh, serialized like any other save.
                messages_json = await self._serialize(snapshot.messages)
                seq = await anyio.to_thread.run_sync(self._sync_save_snapshot, snapshot, messages_json, 0, 0)
        except BaseException:
            # The next save's unchanged prefix is relative to this one, which isn't saved: build on nothing.
            self._last_saved.pop(run_id, None)
            raise
        if seq is None or seq == 'parent_gone':
            self._last_saved.pop(run_id, None)
            return
        self._last_saved[run_id] = (seq, snapshot.idempotency_key)
        self._last_saved.move_to_end(run_id)
        while len(self._last_saved) > _LAST_SAVED_RUNS:
            self._last_saved.popitem(last=False)

    async def _serialize(self, messages: list[ModelMessage]) -> object:
        messages_json: object = ModelMessagesTypeAdapter.dump_python(messages, mode='json')
        if self._media_store is not None:
            messages_json = await externalize_media(
                messages_json,
                media_store=self._media_store,
                threshold_bytes=self._media_threshold_bytes,
            )
        return messages_json

    def _sync_save_snapshot(
        self, snapshot: ContinuableSnapshot, messages_json: object, shared: int, parent_seq: int
    ) -> int | Literal['parent_gone'] | None:
        messages = _OBJECT_LIST_ADAPTER.validate_python(messages_json)
        conn = self._open()
        try:
            self._ensure_schema(conn)
            with _atomically(conn, store_owned=self._connection is None, begin='BEGIN IMMEDIATE'):
                seq = self._sync_insert_snapshot(conn, snapshot, messages, shared, parent_seq)
            # Only cache a committed `AUTOINCREMENT` seq: a rolled-back outer transaction can free it for reuse.
            return None if conn.in_transaction and isinstance(seq, int) else seq
        finally:
            self._maybe_close(conn)

    def _sync_insert_snapshot(
        self,
        conn: sqlite3.Connection,
        snapshot: ContinuableSnapshot,
        messages: list[object],
        shared: int,
        parent_seq: int,
    ) -> int | Literal['parent_gone'] | None:
        if shared and not _has_message_refs(conn, snapshot.run_id, parent_seq, shared):
            return 'parent_gone'
        cursor = conn.execute(
            'INSERT INTO snapshots ('
            'run_id, step_index, conversation_id, parent_run_id, agent_name, timestamp, state, messages, '
            'idempotency_key) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                snapshot.run_id,
                snapshot.step_index,
                snapshot.conversation_id,
                snapshot.parent_run_id,
                snapshot.agent_name,
                snapshot.timestamp.isoformat(),
                snapshot.state,
                json.dumps(_StoredMessages(stored_messages=shared + len(messages))),
                snapshot.idempotency_key,
            ),
        )
        seq: int | None = None
        # The idempotency trigger ignores a retried save's row, leaving `lastrowid` at an earlier one.
        if cursor.rowcount == 1:
            assert cursor.lastrowid is not None
            seq = cursor.lastrowid
            if shared:
                _share_prefix(conn, seq, snapshot.run_id, parent_seq, shared)
            _store_messages(conn, seq, messages, shared)
        # After the references are shared: pruning the parent would release the messages they share.
        self._sync_prune_snapshots(conn, snapshot.run_id)
        return seq

    def _sync_prune_snapshots(self, conn: sqlite3.Connection, run_id: str) -> None:
        """Delete this run's snapshot rows outside the retain set when bounded.

        No-op when `max_snapshots_per_run` is `None`. Externalized media in the
        sibling `media` table is content-addressed and may be shared across
        snapshots and runs, so a deleted snapshot row never removes a media row
        -- orphaned-blob GC is a separate concern (see the capability README
        non-goals). Stored messages no remaining snapshot references are
        deleted with the rows, by the `snapshots_release_messages` trigger.

        The retain set is computed inside SQL rather than enumerated as bound
        parameters: the newest `keep` by `seq` (which subsumes the newest
        overall, since `keep >= 1`) plus the newest `complete`, mirroring
        `_retained_seqs`. Binding one parameter per retained `seq` would trip
        SQLite's variable limit once `keep` grows large.
        """
        if self._max_snapshots_per_run is None:
            return
        conn.execute(
            'DELETE FROM snapshots WHERE run_id = ? AND seq NOT IN ('
            'SELECT seq FROM (SELECT seq FROM snapshots WHERE run_id = ? ORDER BY seq DESC LIMIT ?) '
            'UNION '
            "SELECT seq FROM (SELECT seq FROM snapshots WHERE run_id = ? AND state = 'complete' "
            'ORDER BY seq DESC LIMIT 1))',
            (run_id, run_id, self._max_snapshots_per_run, run_id),
        )

    async def compact_inline_snapshots(self) -> int:
        """Store what older releases kept inline once, as newer snapshots do; return how many rows it rewrote.

        That is the history of snapshots written before pydantic-ai-harness 0.58, and the long
        `instructions` of messages stored before 0.81. Each row is rewritten in its own short
        transaction, so other writers keep going, and a row whose history doesn't parse is left as
        it is. SQLite keeps the freed space until `VACUUM`.
        """
        return await anyio.to_thread.run_sync(self._sync_compact_inline_snapshots)

    def _sync_compact_inline_snapshots(self) -> int:
        compacted = seq = 0
        next_sql = f'SELECT seq FROM snapshots WHERE seq > ? AND {_INLINE_HISTORY} ORDER BY seq LIMIT 1'
        with self._connect() as conn:
            # Found outside the write transaction, so scanning for rows doesn't hold up other writers.
            while (row := conn.execute(next_sql, (seq,)).fetchone()) is not None:
                (seq,) = row
                with _atomically(conn, store_owned=self._connection is None, begin='BEGIN IMMEDIATE'):
                    # Unless it was pruned or compacted since.
                    if (
                        inline := conn.execute(
                            f'SELECT messages FROM snapshots WHERE seq = ? AND {_INLINE_HISTORY}', (seq,)
                        ).fetchone()
                    ) is not None:
                        compacted += _compact_snapshot(conn, seq, inline[0])
            compacted += self._sync_compact_messages(conn)
        return compacted

    def _sync_compact_messages(self, conn: sqlite3.Connection) -> int:
        compacted = 0
        sha256 = ''
        next_sql = (
            f'SELECT sha256 FROM snapshot_messages WHERE sha256 > ? AND {_INLINE_INSTRUCTIONS} ORDER BY sha256 LIMIT 1'
        )
        # Found outside the write transaction, like the snapshots above; a rewritten message no longer matches.
        while (row := conn.execute(next_sql, (sha256,)).fetchone()) is not None:
            (sha256,) = row
            with _atomically(conn, store_owned=self._connection is None, begin='BEGIN IMMEDIATE'):
                # Unless it was released or compacted since.
                if (
                    inline := conn.execute(
                        f'SELECT message FROM snapshot_messages WHERE sha256 = ? AND {_INLINE_INSTRUCTIONS}', (sha256,)
                    ).fetchone()
                ) is not None and _compact_message(conn, sha256, inline[0]):
                    compacted += 1
        return compacted

    async def compact_snapshot_deltas(self) -> int:
        """Rewrite a run's earlier full-reference snapshots as deltas of later ones; return how many it rewrote.

        Each message's content is stored once, but earlier releases wrote a reference row for the whole
        history of every snapshot, so a run with N snapshots kept about N times its history in references.
        `SqliteStepStore` now stores each earlier snapshot of a run as a delta of the next one that shares a
        prefix, keeping references only for the messages they don't share (see `_share_prefix`), so a run's
        references grow with its history rather than with snapshots times history. Snapshots written before
        deltas keep their full references until the run is pruned; this rewrites them into the same deltas.

        Each run is rewritten in its own short transaction, so other writers keep going, and a run already
        stored as deltas is left as it is. A snapshot that was the newest `complete` one when the next was saved
        without an incremental hint (in a new process, say, or by an older build) is still whole; this trims it
        too. The newest snapshot and the newest `complete` one keep every
        reference, so a build that predates deltas still resumes from them through `latest_snapshot`, and
        deleting a snapshot others are deltas of hands them its references by trigger. SQLite keeps the freed
        space until `VACUUM`.
        """
        return await anyio.to_thread.run_sync(self._sync_compact_snapshot_deltas)

    def _sync_compact_snapshot_deltas(self) -> int:
        compacted = 0
        # `None` until the first run is found, so a run whose ID is empty isn't skipped.
        run_id: str | None = None
        next_sql = (
            'SELECT run_id FROM snapshots s WHERE (?1 IS NULL OR run_id > ?1) '
            'AND (base_seq IS NULL OR EXISTS ('
            'SELECT 1 FROM snapshot_message_refs r WHERE r.snapshot_seq = s.seq AND r.position = 0)) '
            'AND seq <> (SELECT MAX(seq) FROM snapshots WHERE run_id = s.run_id) '
            'ORDER BY run_id LIMIT 1'
        )
        with self._connect() as conn:
            # Found outside the write transaction, so scanning for runs doesn't hold up other writers.
            while (row := conn.execute(next_sql, (run_id,)).fetchone()) is not None:
                found: str = row[0]
                run_id = found
                with _atomically(conn, store_owned=self._connection is None, begin='BEGIN IMMEDIATE'):
                    compacted += _rewrite_run_deltas(conn, found)
        return compacted

    async def latest_snapshot(self, *, run_id: str, include_interrupted: bool = False) -> ContinuableSnapshot | None:
        row = await anyio.to_thread.run_sync(self._sync_load_latest_snapshot, run_id, include_interrupted)
        if row is None:
            return None
        (
            step_index,
            conv_id,
            parent_id,
            agent_name,
            timestamp_iso,
            state,
            messages_json_text,
            idempotency_key,
            instructions,
        ) = row
        messages_json: object = restore_instructions(json.loads(messages_json_text), instructions)
        if self._media_store is not None:
            messages_json = await restore_media(messages_json, media_store=self._media_store)
        messages: list[ModelMessage] = ModelMessagesTypeAdapter.validate_python(messages_json)
        return ContinuableSnapshot(
            run_id=run_id,
            step_index=step_index,
            messages=messages,
            conversation_id=conv_id,
            parent_run_id=parent_id,
            agent_name=agent_name,
            timestamp=datetime.fromisoformat(timestamp_iso),
            state=state,
            idempotency_key=idempotency_key,
        )

    def _sync_load_latest_snapshot(
        self, run_id: str, include_interrupted: bool
    ) -> tuple[int, str | None, str | None, str | None, str, SnapshotState, str, str | None, dict[str, str]] | None:
        conn = self._open()
        try:
            self._ensure_schema(conn)
            sql = (
                'SELECT step_index, conversation_id, parent_run_id, agent_name, timestamp, state, messages, '
                'idempotency_key, seq '
                'FROM snapshots WHERE run_id = ?'
            )
            if not include_interrupted:
                sql += " AND state = 'complete'"
            # One read transaction, so a concurrent prune can't remove the references between the queries.
            with _atomically(conn, store_owned=self._connection is None):
                row = conn.execute(sql + ' ORDER BY seq DESC LIMIT 1', (run_id,)).fetchone()
                referenced, instructions = _snapshot_histories(conn, '?', (row[8],)) if row is not None else ({}, {})
            if row is not None:
                row = (*row[:6], _history_json(row[6], referenced.get(row[8], [])), row[7])
        finally:
            self._maybe_close(conn)
        if row is None:
            return None
        step_index, conv_id, parent_id, agent_name, timestamp_iso, state_raw, messages_json_text, key = row
        if not (isinstance(step_index, int) and isinstance(timestamp_iso, str) and isinstance(messages_json_text, str)):
            raise ValueError('snapshot row has wrong types')
        return (
            step_index,
            _opt_str(conv_id),
            _opt_str(parent_id),
            _opt_str(agent_name),
            timestamp_iso,
            _snapshot_state(state_raw),
            messages_json_text,
            _opt_str(key),
            instructions,
        )

    async def list_snapshots(self, *, run_id: str, include_interrupted: bool = False) -> list[ContinuableSnapshot]:
        """Return retained snapshots for `run_id` in write order.

        Mirrors the `latest_snapshot` gate: `interrupted` snapshots are skipped
        unless `include_interrupted=True`. Rows that fail to parse are skipped
        and logged, so one damaged row does not hide the rest of the run's
        history. Not part of the `StepStore` protocol: the `conversation_search`
        capability consumes it through its narrower `SnapshotStore` protocol.
        """
        rows, instructions = await anyio.to_thread.run_sync(self._sync_load_snapshot_rows, run_id, include_interrupted)
        snapshots: list[ContinuableSnapshot] = []
        for row in rows:
            # Decoding a large run takes a while: let a deadline, such as a search's, end it between snapshots.
            await anyio.lowlevel.checkpoint()
            try:
                step_index, conv_id, parent_id, agent_name, timestamp_iso, state_raw, messages_json_text, key = row
                if not (
                    isinstance(step_index, int)
                    and isinstance(timestamp_iso, str)
                    and isinstance(messages_json_text, str)
                ):
                    raise ValueError('snapshot row has wrong types')
                messages_json: object = restore_instructions(json.loads(messages_json_text), instructions)
                if self._media_store is not None:
                    messages_json = await restore_media(messages_json, media_store=self._media_store)
                messages: list[ModelMessage] = ModelMessagesTypeAdapter.validate_python(messages_json)
                snapshots.append(
                    ContinuableSnapshot(
                        run_id=run_id,
                        step_index=step_index,
                        messages=messages,
                        conversation_id=_opt_str(conv_id),
                        parent_run_id=_opt_str(parent_id),
                        agent_name=_opt_str(agent_name),
                        timestamp=datetime.fromisoformat(timestamp_iso),
                        state=_snapshot_state(state_raw),
                        idempotency_key=_opt_str(key),
                    )
                )
            except Exception:
                _logger.warning('Skipping unparsable snapshot row for run %s', run_id, exc_info=True)
        return snapshots

    def _sync_load_snapshot_rows(
        self, run_id: str, include_interrupted: bool
    ) -> tuple[list[tuple[object, ...]], dict[str, str]]:
        conn = self._open()
        try:
            self._ensure_schema(conn)
            where = 'FROM snapshots WHERE run_id = ?'
            if not include_interrupted:
                where += " AND state = 'complete'"
            # One read transaction, so a concurrent prune can't remove the references between the queries.
            with _atomically(conn, store_owned=self._connection is None):
                referenced, instructions = _snapshot_histories(conn, f'SELECT seq {where}', (run_id,))
                snapshot_rows = conn.execute(
                    'SELECT step_index, conversation_id, parent_run_id, agent_name, timestamp, state, messages, '
                    f'idempotency_key, seq {where} ORDER BY seq ASC',
                    (run_id,),
                ).fetchall()
            rows: list[tuple[object, ...]] = []
            for row in snapshot_rows:
                try:
                    messages = _history_json(row[6], referenced.get(row[8], []))
                except ValueError:
                    # Kept as stored, so `list_snapshots` skips and logs it like any unparsable row.
                    messages = row[6]
                rows.append((*row[:6], messages, row[7]))
        finally:
            self._maybe_close(conn)
        return rows, instructions

    async def record_tool_effect(self, record: ToolEffectRecord) -> None:
        await anyio.to_thread.run_sync(self._sync_record_tool_effect, record)

    def _sync_record_tool_effect(self, record: ToolEffectRecord) -> None:
        conn = self._open()
        try:
            self._ensure_schema(conn)
            conn.execute(
                'INSERT INTO tool_effects ('
                'run_id, tool_call_id, tool_name, status, started_at, ended_at, idempotency_key, effect_summary'
                ') VALUES (?, ?, ?, ?, ?, ?, ?, ?) '
                'ON CONFLICT(run_id, tool_call_id) DO UPDATE SET '
                'tool_name=excluded.tool_name, status=excluded.status, started_at=excluded.started_at, '
                'ended_at=excluded.ended_at, idempotency_key=excluded.idempotency_key, '
                'effect_summary=excluded.effect_summary',
                (
                    record.run_id,
                    record.tool_call_id,
                    record.tool_name,
                    record.status,
                    record.started_at.isoformat(),
                    record.ended_at.isoformat() if record.ended_at is not None else None,
                    record.idempotency_key,
                    record.effect_summary,
                ),
            )
        finally:
            self._maybe_close(conn)

    async def get_tool_effect(self, *, run_id: str, tool_call_id: str) -> ToolEffectRecord | None:
        return await anyio.to_thread.run_sync(self._sync_get_tool_effect, run_id, tool_call_id)

    def _sync_get_tool_effect(self, run_id: str, tool_call_id: str) -> ToolEffectRecord | None:
        conn = self._open()
        try:
            self._ensure_schema(conn)
            row = conn.execute(
                'SELECT run_id, tool_call_id, tool_name, status, started_at, ended_at, '
                'idempotency_key, effect_summary FROM tool_effects '
                'WHERE run_id = ? AND tool_call_id = ?',
                (run_id, tool_call_id),
            ).fetchone()
        finally:
            self._maybe_close(conn)
        if row is None:
            return None
        return _tool_effect_from_row(row)

    async def list_unresolved_tool_effects(self, *, run_id: str) -> list[ToolEffectRecord]:
        return await anyio.to_thread.run_sync(self._sync_list_unresolved_tool_effects, run_id)

    def _sync_list_unresolved_tool_effects(self, run_id: str) -> list[ToolEffectRecord]:
        conn = self._open()
        try:
            self._ensure_schema(conn)
            rows = conn.execute(
                'SELECT run_id, tool_call_id, tool_name, status, started_at, ended_at, '
                'idempotency_key, effect_summary FROM tool_effects '
                "WHERE run_id = ? AND status = 'started'",
                (run_id,),
            ).fetchall()
        finally:
            self._maybe_close(conn)
        return [_tool_effect_from_row(row) for row in rows]


def _run_from_row(row: tuple[object, ...]) -> RunRecord:
    run_id, conv_id, parent_id, agent_name, metadata_text, started_at_iso, registration_id = row
    if not (isinstance(run_id, str) and isinstance(metadata_text, str) and isinstance(started_at_iso, str)):
        raise ValueError('run row has wrong types')
    return RunRecord(
        run_id=run_id,
        conversation_id=_opt_str(conv_id),
        parent_run_id=_opt_str(parent_id),
        agent_name=_opt_str(agent_name),
        metadata=_str_str_dict(json.loads(metadata_text)),
        started_at=datetime.fromisoformat(started_at_iso),
        registration_id=_opt_str(registration_id),
    )


def _event_from_row(row: tuple[object, ...]) -> StepEvent:
    (
        run_id,
        kind_raw,
        step_raw,
        timestamp_raw,
        conv_id,
        parent_id,
        agent_name,
        tool_call_id,
        tool_name,
        error,
        metadata_text,
        idempotency_key,
    ) = row
    if not (
        isinstance(run_id, str)
        and isinstance(kind_raw, str)
        and isinstance(step_raw, int)
        and isinstance(timestamp_raw, str)
        and isinstance(metadata_text, str)
    ):
        raise ValueError('event row has wrong types')
    kind = _EVENT_KIND_TABLE.get(kind_raw)
    if kind is None:
        raise ValueError(f'unknown event kind: {kind_raw!r}')
    return StepEvent(
        run_id=run_id,
        kind=kind,
        step_index=step_raw,
        timestamp=datetime.fromisoformat(timestamp_raw),
        conversation_id=_opt_str(conv_id),
        parent_run_id=_opt_str(parent_id),
        agent_name=_opt_str(agent_name),
        tool_call_id=_opt_str(tool_call_id),
        tool_name=_opt_str(tool_name),
        error=_opt_str(error),
        metadata=_str_str_dict(json.loads(metadata_text)),
        idempotency_key=_opt_str(idempotency_key),
    )


def _tool_effect_from_row(row: tuple[object, ...]) -> ToolEffectRecord:
    (
        run_id,
        tool_call_id,
        tool_name,
        status_raw,
        started_at_raw,
        ended_at_raw,
        idempotency_key,
        effect_summary,
    ) = row
    if not (
        isinstance(run_id, str)
        and isinstance(tool_call_id, str)
        and isinstance(tool_name, str)
        and isinstance(status_raw, str)
        and isinstance(started_at_raw, str)
    ):
        raise ValueError('tool effect row has wrong types')
    status = _TOOL_STATUS_TABLE.get(status_raw)
    if status is None:
        raise ValueError(f'unknown tool effect status: {status_raw!r}')
    return ToolEffectRecord(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        run_id=run_id,
        status=status,
        started_at=datetime.fromisoformat(started_at_raw),
        ended_at=datetime.fromisoformat(ended_at_raw) if isinstance(ended_at_raw, str) else None,
        idempotency_key=_opt_str(idempotency_key),
        effect_summary=_opt_str(effect_summary),
    )
