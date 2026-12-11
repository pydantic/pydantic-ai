"""Record announced write diffs by tool-call id for durable display state.

`WriteDiffs` records each announced write's diff so `Session` can persist it in the conversation
database. A fetched history never carries diffs in `ToolReturnPart.metadata`; web transcripts rebuild
that display state from the side store, while fetched histories and the model stay clean.
"""

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager as _contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

from typing_extensions import TypeIs

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import AgentStreamEvent, ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai.tools import AgentDepsT
from pydantic_ai_harness.file_system import FileChangeRequestedEvent
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore

WRITE_DIFF = 'pax_write_diff'
"""`ToolReturnPart.metadata` key holding a write's `{{'path', 'diff', 'truncated'}}` for transcript display."""


def _is_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


def saved_write_diff(metadata: object) -> tuple[str, str, bool] | None:
    """Read `(path, diff, truncated)` persisted by `WriteDiffs` from `ToolReturnPart.metadata`."""
    if not _is_dict(metadata):
        return None
    saved = metadata.get(WRITE_DIFF)
    if not _is_dict(saved):
        return None
    path = saved.get('path')
    diff = saved.get('diff')
    truncated = saved.get('truncated', False)
    if not isinstance(path, str) or not isinstance(diff, str) or not isinstance(truncated, bool):
        return None
    return path, diff, truncated


def _stamp_part(part: ToolReturnPart, saved: tuple[str, str, bool]) -> None:
    path, diff, truncated = saved
    payload: dict[str, str | bool] = {'path': path, 'diff': diff, 'truncated': truncated}
    existing: object = part.metadata
    if existing is None:
        part.metadata = {WRITE_DIFF: payload}
    elif _is_dict(existing):
        part.metadata = {**existing, WRITE_DIFF: payload}


def apply_saved_write_diffs(messages: list[ModelMessage], entries: dict[str, tuple[str, str, bool]]) -> None:
    """Attach `entries` to matching return parts in place, replacing any existing write-diff metadata."""
    if not entries:
        return
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if isinstance(part, ToolReturnPart):
                saved = entries.get(part.tool_call_id)
                if saved is not None:
                    _stamp_part(part, saved)


def unstamp_history(messages: list[ModelMessage]) -> None:
    """Remove `WRITE_DIFF` from every return part's metadata in place."""
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if not isinstance(part, ToolReturnPart) or not _is_dict(part.metadata):
                continue
            if WRITE_DIFF in part.metadata:
                part.metadata = {key: value for key, value in part.metadata.items() if key != WRITE_DIFF} or None


def stamped_history(messages: list[ModelMessage], entries: dict[str, tuple[str, str, bool]]) -> list[ModelMessage]:
    """Return a deep copy of `messages` with `entries` applied to matching return parts."""
    copied = deepcopy(messages)
    apply_saved_write_diffs(copied, entries)
    return copied


def unstamped_history(messages: list[ModelMessage]) -> list[ModelMessage]:
    """Return a deep copy of `messages` with any write-diff metadata removed."""
    copied = deepcopy(messages)
    unstamp_history(copied)
    return copied


class SqliteWriteDiffs:
    """Diff rows for one conversation in the conversation database, shared with `SqliteSessionStore`."""

    def __init__(self, *, database: Path, conversation_id: str) -> None:
        self.database = database
        self.conversation_id = conversation_id

    def _store(self) -> SqliteSessionStore:
        """Return a `SqliteSessionStore` bound to the same database by importing its private helper."""
        from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore

        return SqliteSessionStore(database=self.database)

    @_contextmanager
    def _open(self) -> Generator[sqlite3.Connection, None, None]:
        with self._store()._open_conversation_connection() as conn:  # type: ignore[attr-defined]
            yield conn

    def replace(self, entries: dict[str, tuple[str, str, bool]]) -> None:
        """Store `entries` as this conversation's complete set, removing rows for other tool calls."""
        with self._open() as conn:
            conn.execute('DELETE FROM write_diffs WHERE conversation_id = ?', (self.conversation_id,))
            conn.executemany(
                'INSERT INTO write_diffs (conversation_id, tool_call_id, path, diff, truncated) VALUES (?, ?, ?, ?, ?) '
                'ON CONFLICT(conversation_id, tool_call_id, path) DO UPDATE SET diff = excluded.diff, truncated = excluded.truncated',
                [
                    (self.conversation_id, tool_call_id, path, diff, truncated)
                    for tool_call_id, (path, diff, truncated) in entries.items()
                ],
            )

    def load(self) -> dict[str, tuple[str, str, bool]]:
        with self._open() as conn:
            rows = conn.execute(
                'SELECT tool_call_id, path, diff, truncated FROM write_diffs WHERE conversation_id = ?',
                (self.conversation_id,),
            ).fetchall()
        return {row[0]: (row[1], row[2], bool(row[3])) for row in rows}

    def delete(self) -> None:
        with self._open() as conn:
            conn.execute('DELETE FROM write_diffs WHERE conversation_id = ?', (self.conversation_id,))

    def copy_to(self, target: 'SqliteWriteDiffs') -> None:
        """Copy this conversation's rows into `target`'s store/conversation, replacing its rows."""
        if self.database == target.database and self.conversation_id == target.conversation_id:
            return
        target.replace(self.load())


@dataclass
class WriteDiffs(AbstractCapability[AgentDepsT]):
    """Record each announced `write_file` diff by call id for `Session` to persist and stamp on live turns.

    `FileSystem` announces a write's diff in `FileChangeRequestedEvent` (size-bounded with `truncated`)
    before writing, then discards the previous file content. The recorder holds the announced entries and,
    for a durable store, mirrors them into `SqliteWriteDiffs` when `Session` commits a turn. It stamps a
    display-only copy onto the live run's return parts for the prompt result; retained and fetched histories
    stay unstamped.
    """

    _writes: dict[str, FileChangeRequestedEvent] = field(
        default_factory=dict[str, FileChangeRequestedEvent], init=False, repr=False
    )
    """Announced writes not yet resolved at save time, keyed by `tool_call_id`."""
    _store: SqliteWriteDiffs | None = field(default=None, init=False, repr=False)
    """The durable side store mirroring `_committed`, when this recorder is bound to a saved conversation."""
    _committed: dict[str, tuple[str, str, bool]] = field(
        default_factory=dict[str, tuple[str, str, bool]], init=False, repr=False
    )
    """Writes committed by `Session` for this conversation, keyed by `tool_call_id`."""

    async def on_event(self, ctx: RunContext[AgentDepsT], *, event: AgentStreamEvent) -> None:
        if (
            isinstance(event, FileChangeRequestedEvent)
            and event.operation == 'write'
            and event.tool_call_id is not None
        ):
            self._writes[event.tool_call_id] = event

    def bind_store(self, store: SqliteWriteDiffs | None) -> None:
        """Mirror future commits into `store`; call before `load_store`/`sync_store` after rebinding."""
        self._store = store

    def load_store(self) -> dict[str, tuple[str, str, bool]]:
        """Load the bound store's entries into the in-memory committed cache and return them."""
        if self._store is None:
            return dict(self._committed)
        self._committed = self._store.load()
        return dict(self._committed)

    def sync_store(self) -> None:
        """Write the in-memory committed cache to the bound store, if any."""
        if self._store is not None:
            self._store.replace(dict(self._committed))

    def committed_entries(self) -> dict[str, tuple[str, str, bool]]:
        return dict(self._committed)

    def seed_committed(self, entries: dict[str, tuple[str, str, bool]]) -> None:
        self._committed = dict(entries)

    def commit(self, messages: list[ModelMessage]) -> None:
        """Drop entries for calls not in `messages` and record the kept successful writes as committed.

        The caller persists `_committed` (directly or via `sync_store()`) and stamps only the live return
        separately. A write a later listener cancelled still returns the refusal as a normal success, so
        `cancelled` is only settled once every listener has run and is checked here.
        """
        if not self._writes:
            return
        present: set[str] = set()
        for message in messages:
            if not isinstance(message, ModelRequest):
                continue
            for part in message.parts:
                if not isinstance(part, ToolReturnPart) or part.tool_call_id not in self._writes:
                    continue
                present.add(part.tool_call_id)
                self._commit_part(part)
        for tool_call_id in set(self._writes) - present:
            self._writes.pop(tool_call_id, None)

    def _commit_part(self, part: ToolReturnPart) -> None:
        request = self._writes.pop(part.tool_call_id)
        if part.outcome != 'success' or request.cancelled:
            return
        self._committed[part.tool_call_id] = (request.path, request.diff, request.truncated)

    def stamp(self, messages: list[ModelMessage]) -> None:
        """Stamp committed entries onto matching return parts in place, for the live prompt result only.

        Callers that retain or fetch `messages` must remove the stamp again with `unstamp`; the
        model request path builds from retained (unstamped) history, so it never sees diffs.
        """
        entries = dict(self._committed)
        if not entries:
            return
        apply_saved_write_diffs(messages, entries)

    def unstamp(self, messages: list[ModelMessage]) -> None:
        """Remove any stamped write diffs from `messages` in place."""
        unstamp_history(messages)
