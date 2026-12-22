"""Revision-checked conversation heads, separate from per-run step snapshots."""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import subprocess
import sys
from collections import OrderedDict
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from hashlib import blake2b
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from anyio.to_thread import run_sync
from pydantic import ConfigDict, TypeAdapter
from pydantic_core import PydanticSerializationError

from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai_harness._message_text import user_prompt_texts
from pydantic_ai_harness._warn import warn_class_renamed
from pydantic_ai_harness.media import SqliteMediaStore, externalize_media, restore_media
from pydantic_ai_harness.media._walker import may_externalize
from pydantic_ai_harness.step_persistence._helpers import ensure_private_file
from pydantic_ai_harness.step_persistence._store import _BUSY_TIMEOUT_SECONDS  # pyright: ignore[reportPrivateUsage]


class SessionConflict(ValueError):
    """Another writer changed or deleted this session, or another process is using it. Reload before writing.

    Called `ConversationConflict` before `pydantic_ai.conversation_store.ConversationConflict`
    took that name.
    """


@dataclass(frozen=True, kw_only=True)
class GitCheckout:
    """The Git checkout a conversation's workspace was in, so a browser can group it after the folder is gone."""

    repository: str
    """The repository's common Git directory, the same for each of its worktrees."""
    name: str
    """The repository's display name."""
    root: str
    """The checkout's top-level folder."""
    branch: str = ''
    """The checked-out branch, or a label for a detached checkout."""


ConversationOrder = Literal['updated_at', 'created_at']
"""How `SqliteSessionStore.listing` orders conversations: by last activity, or by creation."""


@dataclass(frozen=True, kw_only=True)
class ConversationSummary:
    """Browser metadata. Naming and archiving do not change activity or content revision."""

    schema_version: Literal[1] = 1
    id: str = field(default_factory=lambda: str(uuid4()))
    workspace: str
    checkout: GitCheckout | None = None
    """The Git checkout `workspace` was in when saved; `None` outside Git or when the application records none."""
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    created_at: datetime | None = None
    """When the conversation was first saved, which saving more content keeps; `None` until then.

    A conversation saved before this field existed reads `None` until its next save, which sets it to the
    conversation's previous `updated_at`.
    """
    revision: int = 0
    title: str = 'New session'
    subtitle: str = ''
    tags: tuple[str, ...] = ()
    title_source: Literal['fallback', 'generated', 'user'] = 'fallback'
    naming_version: int = 0
    named_revision: int = 0
    model: str | None = None
    outcome: Literal['ready', 'running', 'completed', 'failed', 'cancelled'] = 'ready'
    run_id: str | None = None
    owner_pid: int | None = None
    message_count: int = 0
    total_tokens: int = 0
    naming_tokens: int = 0
    archived_at: datetime | None = None
    """When the conversation was archived, which `listing(archived=False)` leaves out; `None` when it is not.

    A content save of an existing conversation clears it.
    """
    forked_from: str | None = None
    """The `id` of the saved conversation this one was copied from; `None` when the application recorded none.

    It names the whole source conversation, not a message in it. The store only saves it; the application
    decides which copies record it, and `listing(forked_from=...)` finds those.
    """


_CLOCK_SLACK = timedelta(seconds=2)
"""How much later than a save its own process may seem to start: Linux times processes in whole seconds and ticks."""


def ensure_inactive(summary: ConversationSummary) -> None:
    """Local SQLite sessions cannot be resumed while their recorded process is running.

    The check is `process_running`'s, with the conversation's last save as the time its process ran it.
    """
    if summary.outcome != 'running' or summary.owner_pid is None:
        return
    if process_running(summary.owner_pid, since=summary.updated_at):
        raise SessionConflict(f'Session is busy in process {summary.owner_pid}.')


def process_running(pid: int, *, since: datetime) -> bool:
    """Whether process `pid` may still be the process that was running something at `since`.

    On Linux, a process that started after `since` reuses the PID, so the one that ran it has gone; elsewhere PID
    reuse is conservatively treated as running. Linux times a start from the current wall clock, so a forward clock
    jump larger than the owner's age at `since` makes a running process read as gone. This is not a distributed
    lease; do not share the state it guards between hosts. A naive `since` is taken as UTC, as the store's own
    times are.
    """
    if sys.platform == 'win32':
        system_root = PureWindowsPath(os.environ['SystemRoot'])
        if not system_root.is_absolute():
            raise ValueError('SystemRoot must be an absolute Windows path')
        result = subprocess.run(
            [str(system_root / 'System32' / 'tasklist.exe'), '/FI', f'PID eq {pid}', '/FO', 'CSV', '/NH'],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return any(len(row) > 1 and row[1] == str(pid) for row in csv.reader(result.stdout.splitlines()))
    started = _process_started(pid)
    saved = _aware(since)
    if started is not None and started > saved + _CLOCK_SLACK:
        return False
    return _posix_process_exists(pid)


_CREATED = "coalesce(json_extract(metadata, '$.created_at'), json_extract(metadata, '$.updated_at'))"
"""A conversation's creation time, or its last activity when saved before `created_at` existed.

Both come from the metadata, so both are in its one timestamp format and compare as text.
"""

_ORDERS: dict[ConversationOrder, str] = {'updated_at': 'updated_at', 'created_at': _CREATED}
"""The SQL each `listing(order_by=...)` sorts by."""


def _process_started(pid: int) -> datetime | None:
    """When process `pid` started, from Linux's `/proc`; `None` elsewhere or when it cannot be read."""
    if sys.platform != 'linux':  # pragma: no cover
        return None
    try:
        stat = Path(f'/proc/{pid}/stat').read_text(encoding='utf-8', errors='replace')
        boot = next(
            int(line.split()[1])
            for line in Path('/proc/stat').read_text(encoding='utf-8').splitlines()
            if line.startswith('btime ')
        )
    except (OSError, StopIteration):
        return None
    # The command name, in parentheses, may hold spaces and parentheses of its own, so the fields after it start at
    # the last `)`; `starttime` is the 22nd field, the 20th after it.
    ticks = int(stat.rpartition(')')[2].split()[19])
    return datetime.fromtimestamp(boot + ticks / os.sysconf('SC_CLK_TCK'), UTC)


def ensure_posix_inactive(*, pid: int) -> None:
    """Signal zero probes existence without delivering a signal on POSIX."""
    if _posix_process_exists(pid):
        raise SessionConflict(f'Session is busy in process {pid}.')


def _posix_process_exists(pid: int) -> bool:
    """Whether a process `pid` exists, probed with signal zero, which delivers no signal; one we may not signal exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


@dataclass(kw_only=True)
class SavedConversation:
    """An authoritative history plus its separately editable metadata."""

    summary: ConversationSummary
    messages: list[ModelMessage]


def conversation_text(messages: Sequence[ModelMessage]) -> str:
    """Searchable user/assistant text, excluding tool output and reasoning."""
    lines: list[str] = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, TextPart):
                lines.append(f'assistant: {part.content}')
            elif isinstance(part, UserPromptPart):
                lines.extend(f'user: {text}' for text in user_prompt_texts(part))
    return '\n'.join(lines)


_MEDIA_THRESHOLD = 64 * 1024
_MESSAGE = TypeAdapter(ModelMessage, config=ConfigDict(ser_json_bytes='base64'))
_WRITTEN_MESSAGES = 100_000
"""How many messages, plus one per conversation, a store remembers the last writes of, oldest forgotten first."""


def _digest(data: bytes) -> bytes:
    return blake2b(data, digest_size=16).digest()


def _digests(messages: Sequence[ModelMessage]) -> list[bytes]:
    return [_digest(_message_json(message)) for message in messages]


def _message_json(message: ModelMessage) -> bytes:
    """`message` as UTF-8 JSON, or ASCII JSON if it holds lone surrogates."""
    try:
        return _MESSAGE.dump_json(message)
    except PydanticSerializationError:
        return json.dumps(_MESSAGE.dump_python(message, mode='json')).encode()


def _extend_search_text(texts: Sequence[str], ends: list[int]) -> tuple[str, int]:
    """The search text appending messages whose own texts are `texts` to the first `len(ends)`, adding their ends to `ends`.

    Also returns the index of the first message whose search text holds a NUL, or the message count.
    """
    tail: list[str] = []
    clean = len(ends) + len(texts)
    for index, text in enumerate(texts, len(ends)):
        end = ends[-1] if ends else 0
        if text:
            tail.append(('\n' if end else '') + text)
            end += len(tail[-1])
        ends.append(end)
        if '\0' in text:
            clean = min(clean, index)
    return ''.join(tail), clean


@dataclass(frozen=True)
class _Written:
    """A conversation as a store last wrote it: per message, a digest of its JSON and where it ends in each column.

    `text_ends` stops before the first message whose search text holds a NUL, where SQLite's `substr` would stop.
    """

    token: str
    """The write's ID in `conversation_writes`, which any later write replaces."""
    revision: int
    digests: tuple[bytes, ...]
    message_ends: tuple[int, ...]
    text_ends: tuple[int, ...]


class SqliteSessionStore:
    """Local conversation heads with atomic compare-and-swap writes.

    Messages share the step store's media format. Deletion removes its runs, delegated ones included, and their checkpoints but leaves shared blobs; only explicitly catalogued conversations are browsable.
    Connections are short-lived and all SQL runs off the caller's event loop.
    """

    def __init__(self, *, database: Path) -> None:
        """Defer database creation until the first operation."""
        self.database = database
        self.media = SqliteMediaStore(database=database)
        self._summary = TypeAdapter(ConversationSummary)
        self._written: OrderedDict[str, _Written] = OrderedDict()
        self._written_size = 0

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        ensure_private_file(self.database)
        # As long as the step store waits, so several agents sharing one database rarely see it locked.
        conn = sqlite3.connect(self.database, timeout=_BUSY_TIMEOUT_SECONDS)
        try:
            conn.create_function('casefold', 1, str.casefold, deterministic=True)
            conn.execute('PRAGMA journal_mode=WAL')
            conn.execute(
                'CREATE TABLE IF NOT EXISTS conversations ('
                'id TEXT PRIMARY KEY, revision INTEGER NOT NULL, metadata TEXT NOT NULL, '
                'messages TEXT NOT NULL, search_text TEXT NOT NULL, updated_at TEXT NOT NULL)'
            )
            conn.execute('CREATE TABLE IF NOT EXISTS conversation_writes (id TEXT PRIMARY KEY, token TEXT NOT NULL)')
            # Any other write of a conversation, also by a version of this store without tokens, drops its token.
            for event, row in (('INSERT', 'new'), ('UPDATE OF messages, search_text', 'old'), ('DELETE', 'old')):
                conn.execute(
                    f'CREATE TRIGGER IF NOT EXISTS "conversation_writes {event}" AFTER {event} ON conversations '
                    f'BEGIN DELETE FROM conversation_writes WHERE id = {row}.id; END'
                )
            # `updated_at` is stored after the transcript, so ordering by it without an index reads every transcript.
            conn.execute('CREATE INDEX IF NOT EXISTS conversations_updated_at ON conversations (updated_at DESC, id)')
            # As `listing(order_by='created_at')` sorts, so it reads no more of the table than the default order does.
            conn.execute(f'CREATE INDEX IF NOT EXISTS conversations_created_at ON conversations ({_CREATED} DESC, id)')
            with conn:
                yield conn
        finally:
            conn.close()

    def _initialize(self) -> None:
        with self._connection():
            pass

    async def save(self, *, summary: ConversationSummary, messages: Sequence[ModelMessage]) -> ConversationSummary:
        """Commit content only if its expected revision is still current.

        Messages unchanged since this store's last write of the conversation are kept as stored, not rewritten.
        """
        updated = replace(
            summary,
            revision=summary.revision + 1,
            updated_at=datetime.now(UTC),
            message_count=len(messages),
            total_tokens=sum(m.usage.total_tokens for m in messages if isinstance(m, ModelResponse)),
        )
        await run_sync(self._initialize)
        written = self._forget(summary.id)
        if written is not None and written.revision != summary.revision:
            written = None
        result = await self._write(summary.revision, updated, messages, written)
        if result is None:
            # The row changed since this store wrote it, so its stored prefix can't be kept.
            result = await self._write(summary.revision, updated, messages, None)
            assert result is not None
        saved, written = result
        if len(written.digests) < _WRITTEN_MESSAGES:
            self._written[summary.id] = written
            self._written_size += len(written.digests) + 1
            while self._written_size > _WRITTEN_MESSAGES:
                self._forget(next(iter(self._written)))
        return saved

    def _forget(self, conversation_id: str) -> _Written | None:
        written = self._written.pop(conversation_id, None)
        if written is not None:
            self._written_size -= len(written.digests) + 1
        return written

    async def _write(
        self, expected: int, summary: ConversationSummary, messages: Sequence[ModelMessage], written: _Written | None
    ) -> tuple[ConversationSummary, _Written] | None:
        """Write `messages`, keeping the stored JSON and search text of the prefix unchanged since `written`.

        Returns `None` when the row is no longer the one `written` describes.
        """
        # The prefix stops before a message whose search text holds a NUL, as `substr` can't keep text past it.
        kept = written.text_ends if written else ()
        digests = await run_sync(_digests, messages[: len(kept)])
        shared = 0
        for new, old in zip(digests, written.digests if written else ()):
            if new != old:
                break
            shared += 1
        del digests[shared:]
        text_ends = list(kept[:shared])
        fragments: list[str] = []
        texts: list[str] = []
        for index in range(shared, len(messages)):
            # Snapshot the message before any await, so its stored JSON, digest and search text agree.
            texts.append(conversation_text([messages[index]]))
            digest, fragment = await self._fragment(messages[index])
            digests.append(digest)
            fragments.append(fragment)
        message_ends = list(written.message_ends[:shared]) if written else []
        prefix = (message_ends[-1] if message_ends else 0, text_ends[-1] if text_ends else 0)
        message_tail: list[str] = []
        for index, fragment in enumerate(fragments, shared):
            message_tail.append(('[' if index == 0 else ',') + fragment)
            message_ends.append((message_ends[-1] if message_ends else 0) + len(message_tail[-1]))
        text_tail, clean = _extend_search_text(texts, text_ends)
        token = uuid4().hex
        saved = await run_sync(
            self._save,
            expected,
            summary,
            prefix,
            ''.join(message_tail) + ('' if messages else '[') + ']',
            text_tail,
            written.token if written and shared else None,
            token,
        )
        if saved is None:
            return None
        return saved, _Written(
            token=token,
            revision=saved.revision,
            digests=tuple(digests),
            message_ends=tuple(message_ends),
            text_ends=tuple(text_ends[:clean]),
        )

    async def _fragment(self, message: ModelMessage) -> tuple[bytes, str]:
        """The digest of `message`'s JSON, and the ASCII JSON, which SQLite keeps unchanged in any encoding, to store.

        Large media and text go to the media store first, from a fresh dump that matches the digested JSON as
        nothing awaits in between, so a large payload is never held twice.
        """
        data = _message_json(message)
        digest = _digest(data)
        if not may_externalize(data, threshold_bytes=_MEDIA_THRESHOLD):
            return digest, data.decode() if data.isascii() else json.dumps(json.loads(data))
        del data
        tree = _MESSAGE.dump_python(message, mode='json')
        return digest, json.dumps(
            await externalize_media(tree, media_store=self.media, threshold_bytes=_MEDIA_THRESHOLD)
        )

    def _save(
        self,
        expected: int,
        summary: ConversationSummary,
        prefix: tuple[int, int],
        messages: str,
        text: str,
        kept_token: str | None,
        token: str,
    ) -> ConversationSummary | None:
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute(
                'SELECT metadata, token FROM conversations LEFT JOIN conversation_writes USING (id) WHERE id = ?',
                (summary.id,),
            ).fetchone()
            if row is None and expected != 0:
                raise SessionConflict('Session was deleted. Start a new session before saving.')
            if row is not None and kept_token is not None and row[1] != kept_token:
                return None
            if row is None:
                summary = replace(summary, created_at=summary.created_at or summary.updated_at)
                conn.execute(
                    'INSERT INTO conversations VALUES (?, ?, ?, ?, ?, ?)',
                    (
                        summary.id,
                        summary.revision,
                        self._summary.dump_json(summary).decode(),
                        messages,
                        text,
                        summary.updated_at.isoformat(),
                    ),
                )
                conn.execute('INSERT OR REPLACE INTO conversation_writes VALUES (?, ?)', (summary.id, token))
                return summary
            prior = self._summary.validate_json(row[0])
            if prior.revision != expected:
                raise SessionConflict('Session changed in another process. Resume it again before continuing.')
            # Preserve a background naming commit which raced with this content save. New content is activity,
            # so it lists an archived conversation again.
            summary = replace(
                summary,
                title=prior.title,
                subtitle=prior.subtitle,
                tags=prior.tags,
                title_source=prior.title_source,
                naming_version=prior.naming_version,
                named_revision=prior.named_revision,
                naming_tokens=prior.naming_tokens,
                archived_at=None,
                created_at=prior.created_at or prior.updated_at,
            )
            conn.execute(
                'UPDATE conversations SET revision=?, metadata=?, messages=substr(messages, 1, ?) || ?, '
                'search_text=substr(search_text, 1, ?) || ?, updated_at=? WHERE id=?',
                (
                    summary.revision,
                    self._summary.dump_json(summary).decode(),
                    prefix[0],
                    messages,
                    prefix[1],
                    text,
                    summary.updated_at.isoformat(),
                    summary.id,
                ),
            )
            conn.execute('INSERT OR REPLACE INTO conversation_writes VALUES (?, ?)', (summary.id, token))
            return summary

    async def get(self, *, conversation_id: str) -> SavedConversation:
        """Load exactly one ID, rejecting missing or malformed data."""
        summary, payload = await run_sync(self._get, conversation_id)
        restored = await restore_media(json.loads(payload), media_store=self.media)
        return SavedConversation(summary=summary, messages=ModelMessagesTypeAdapter.validate_python(restored))

    def _get(self, conversation_id: str) -> tuple[ConversationSummary, str]:
        with self._connection() as conn:
            row = conn.execute('SELECT metadata, messages FROM conversations WHERE id=?', (conversation_id,)).fetchone()
            if row is None:
                raise LookupError(f'No saved session: {conversation_id}')
            return self._summary.validate_json(row[0]), str(row[1])

    async def listing(
        self,
        *,
        query: str = '',
        limit: int = 200,
        offset: int = 0,
        archived: bool | None = None,
        forked_from: str | None = None,
        order_by: ConversationOrder = 'updated_at',
    ) -> list[ConversationSummary]:
        """Page summaries without loading transcripts. Search includes title, tags and conversation text.

        `archived=False` leaves archived conversations out, `True` lists only those, and `None` lists both.
        `forked_from` lists only conversations whose `forked_from` is that ID. Pages are newest first by last
        activity, or with `order_by='created_at'` by creation, so a page holds the same conversations however
        recently each was active; one saved before `created_at` existed sorts by its last activity.
        """
        if limit < 1 or offset < 0:
            raise ValueError('limit must be positive and offset nonnegative')
        return await run_sync(self._listing, query, limit, offset, archived, forked_from, order_by)

    def _listing(
        self,
        query: str,
        limit: int,
        offset: int,
        archived: bool | None,
        forked_from: str | None,
        order_by: ConversationOrder,
    ) -> list[ConversationSummary]:
        # Every row matches an empty query, and searching reads each transcript, so only a real query searches.
        search = 'instr(casefold(search_text || metadata), casefold(?)) > 0 AND ' if query else ''
        fork = "json_extract(metadata, '$.forked_from') = ? AND " if forked_from is not None else ''
        with self._connection() as conn:
            rows = conn.execute(
                f'SELECT metadata FROM conversations WHERE {search}{fork}'
                "(? IS NULL OR (json_extract(metadata, '$.archived_at') IS NOT NULL) = ?) "
                f'ORDER BY {_ORDERS[order_by]} DESC, id LIMIT ? OFFSET ?',
                (
                    *([query] if query else []),
                    *([forked_from] if forked_from is not None else []),
                    archived,
                    archived,
                    limit,
                    offset,
                ),
            ).fetchall()
        return [self._summary.validate_json(row[0]) for row in rows]

    async def name(
        self,
        *,
        source: ConversationSummary,
        title: str,
        subtitle: str = '',
        tags: tuple[str, ...] = (),
        manual: bool = False,
        tokens: int = 0,
    ) -> bool:
        """Apply naming only to the input revision and naming version; never resurrect deleted rows."""
        return await run_sync(self._name, source, title, subtitle, tags, manual, tokens)

    def _name(
        self, source: ConversationSummary, title: str, subtitle: str, tags: tuple[str, ...], manual: bool, tokens: int
    ) -> bool:
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute('SELECT metadata FROM conversations WHERE id=?', (source.id,)).fetchone()
            if row is None:
                return False
            current = self._summary.validate_json(row[0])
            if tokens:
                current = replace(current, naming_tokens=current.naming_tokens + tokens)
                conn.execute(
                    'UPDATE conversations SET metadata=? WHERE id=?',
                    (self._summary.dump_json(current).decode(), source.id),
                )
            if (current.revision, current.naming_version) != (source.revision, source.naming_version):
                return False
            if current.title_source == 'user' and not manual:
                return False
            updated = replace(
                current,
                title=title,
                subtitle=subtitle,
                tags=tags,
                title_source='user' if manual else 'generated',
                naming_version=current.naming_version + 1,
                named_revision=current.revision,
                naming_tokens=current.naming_tokens,
            )
            conn.execute(
                'UPDATE conversations SET metadata=? WHERE id=?', (self._summary.dump_json(updated).decode(), source.id)
            )
            return True

    async def set_archived(self, *, conversation_id: str, archived: bool) -> ConversationSummary:
        """Archive or unarchive a conversation, keeping its messages, revision, and activity time; return its summary.

        Archiving one already archived keeps the first time. Raises `LookupError` for an unknown ID.
        """
        return await run_sync(self._set_archived, conversation_id, archived)

    def _set_archived(self, conversation_id: str, archived: bool) -> ConversationSummary:
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute('SELECT metadata FROM conversations WHERE id=?', (conversation_id,)).fetchone()
            if row is None:
                raise LookupError(f'No saved session: {conversation_id}')
            current = self._summary.validate_json(row[0])
            if archived == (current.archived_at is not None):
                return current
            updated = replace(current, archived_at=datetime.now(UTC) if archived else None)
            conn.execute(
                'UPDATE conversations SET metadata=? WHERE id=?',
                (self._summary.dump_json(updated).decode(), current.id),
            )
            return updated

    async def delete(self, *, source: ConversationSummary) -> None:
        """Delete the expected content revision; concurrent writers cannot be silently erased."""
        await run_sync(self._delete, source)
        self._forget(source.id)

    def _delete(self, source: ConversationSummary) -> None:
        ensure_inactive(source)
        with self._connection() as conn:
            deleted = conn.execute('DELETE FROM conversations WHERE id=? AND revision=?', (source.id, source.revision))
            if deleted.rowcount != 1:
                raise SessionConflict('Session changed or was deleted. Refresh the browser.')
            if 'runs' in _tables(conn):
                # Its runs and the delegated runs below them, which are saved under their task's ID;
                # not a run below them that another saved conversation owns.
                runs = conn.execute(
                    'WITH RECURSIVE tree(run_id) AS (SELECT run_id FROM runs WHERE conversation_id=? '
                    'UNION SELECT runs.run_id FROM runs JOIN tree ON runs.parent_run_id = tree.run_id '
                    'WHERE runs.conversation_id IS NULL OR runs.conversation_id NOT IN (SELECT id FROM conversations)) '
                    'SELECT run_id FROM tree',
                    (source.id,),
                ).fetchall()
                _delete_runs(conn, runs)

    async def prune_runs(self, *, finished_before: datetime) -> int:
        """Delete the step data of runs, delegated ones included, whose latest event is a finish before `finished_before`.

        Conversation heads are kept, and so are the runs a head may still recover from (its `run_id` while its
        outcome is `running`, `failed` or `cancelled`) and every run with a kept run below it, so deleting the
        conversation later still finds them. Runs are deleted in small transactions, so other processes keep writing.
        A `SnapshotHistorySource` then no longer finds the pruned runs' snapshots, such as messages compaction dropped.
        A naive `finished_before`, or event timestamp, is taken as UTC. Returns how many runs were deleted.
        """
        return await run_sync(self._prune_runs, finished_before)

    def _prune_runs(self, finished_before: datetime) -> int:
        cutoff = _aware(finished_before)
        with self._connection() as conn:
            if not {'runs', 'events'} <= _tables(conn):
                return 0
            finished = {
                run_id
                for run_id, timestamp in conn.execute(
                    'SELECT e.run_id, e.timestamp '
                    'FROM events e '
                    'JOIN (SELECT run_id, MAX(seq) AS max_seq FROM events GROUP BY run_id) latest '
                    'ON e.run_id = latest.run_id AND e.seq = latest.max_seq '
                    "WHERE e.kind IN ('run_completed', 'run_failed')"
                )
                if _aware(datetime.fromisoformat(timestamp)) < cutoff
            }
            finished -= {
                row[0]
                for row in conn.execute(
                    "SELECT json_extract(metadata, '$.run_id') FROM conversations "
                    "WHERE json_extract(metadata, '$.outcome') IN ('running', 'failed', 'cancelled')"
                )
            }
            parents: dict[str, str | None] = dict(conn.execute('SELECT run_id, parent_run_id FROM runs'))
        for kept in parents.keys() - finished:
            # A kept run keeps the runs above it, so deleting the conversation later still finds it.
            above = parents[kept]
            while above is not None and above in finished:
                finished.discard(above)
                above = parents.get(above)
        # Deepest first, so a prune stopped between batches never leaves a run whose parent is gone.
        runs = [(run_id,) for run_id in sorted(finished, key=lambda run_id: _depth(parents, run_id), reverse=True)]
        deleted = 0
        for start in range(0, len(runs), _PRUNE_BATCH):
            with self._connection() as conn:
                deleted += _delete_runs(conn, runs[start : start + _PRUNE_BATCH])
        return deleted


_PRUNE_BATCH = 100
"""Runs `prune_runs` deletes per transaction."""


def _aware(moment: datetime) -> datetime:
    """`moment`, taken as UTC when naive."""
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _depth(parents: dict[str, str | None], run_id: str) -> int:
    """How many runs are above `run_id`; a cycle counts once."""
    seen = {run_id}
    above = parents.get(run_id)
    while above is not None and above not in seen:
        seen.add(above)
        above = parents.get(above)
    return len(seen)


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _delete_runs(conn: sqlite3.Connection, runs: list[tuple[str]]) -> int:
    """Delete `runs` and their step data in the caller's transaction, returning how many run rows went."""
    tables = _tables(conn)
    for table in ('events', 'snapshots', 'snapshot_idempotency_keys', 'tool_effects'):
        if table in tables:
            # Fixed internal table names, never user input.
            conn.executemany(f'DELETE FROM {table} WHERE run_id=?', runs)
    return conn.executemany('DELETE FROM runs WHERE run_id=?', runs).rowcount


if TYPE_CHECKING:
    # Deprecated aliases, resolved by `__getattr__` at runtime with a warning.
    SqliteConversationStore = SqliteSessionStore
    ConversationConflict = SessionConflict


def __getattr__(name: str) -> object:
    if name == 'SqliteConversationStore':
        warn_class_renamed(name, 'SqliteSessionStore', __name__)
        return SqliteSessionStore
    if name == 'ConversationConflict':
        warn_class_renamed(name, 'SessionConflict', __name__)
        return SessionConflict
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
