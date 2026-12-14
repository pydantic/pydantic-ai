"""Record announced write diffs by tool-call id, in a side table of the conversation database.

Histories never carry the diffs: the web transcript passes them to `history_entries` by call ID.
"""

import sqlite3
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

from pydantic_ai.messages import AgentStreamEvent, ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai_harness.file_system import FileChangeRequestedEvent
from pydantic_ai_harness.step_persistence._helpers import ensure_private_file

WriteDiff = tuple[str, str, bool]
"""A write's `(path, diff, truncated)`."""


def _return_ids(messages: Sequence[ModelMessage]) -> set[str]:
    return {
        part.tool_call_id
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }


class SqliteWriteDiffs:
    """One conversation's write diffs, in a `write_diffs` table of the saved-history database."""

    def __init__(self, *, database: Path, conversation_id: str) -> None:
        self.database = database
        self.conversation_id = conversation_id

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection]:
        ensure_private_file(self.database)
        conn = sqlite3.connect(self.database, timeout=10)
        try:
            conn.execute('PRAGMA journal_mode=WAL')
            conn.execute(
                'CREATE TABLE IF NOT EXISTS write_diffs ('
                'conversation_id TEXT NOT NULL, tool_call_id TEXT NOT NULL, path TEXT NOT NULL, '
                'diff TEXT NOT NULL, truncated INTEGER NOT NULL, '
                'PRIMARY KEY (conversation_id, tool_call_id))'
            )
            with conn:
                yield conn
        finally:
            conn.close()

    def replace(self, entries: Mapping[str, WriteDiff]) -> None:
        """Store `entries` as this conversation's complete set."""
        with self._connection() as conn:
            conn.execute('DELETE FROM write_diffs WHERE conversation_id = ?', (self.conversation_id,))
            conn.executemany(
                'INSERT INTO write_diffs (conversation_id, tool_call_id, path, diff, truncated) VALUES (?, ?, ?, ?, ?)',
                [(self.conversation_id, call_id, *entry) for call_id, entry in entries.items()],
            )

    def copy_to(self, conversation_id: str, messages: Sequence[ModelMessage]) -> None:
        """Store this conversation's diffs whose call is still in `messages` as `conversation_id`'s set."""
        kept = _return_ids(messages)
        entries = {call_id: entry for call_id, entry in self.load().items() if call_id in kept}
        SqliteWriteDiffs(database=self.database, conversation_id=conversation_id).replace(entries)

    def delete(self) -> None:
        self.replace({})

    def load(self) -> dict[str, WriteDiff]:
        with self._connection() as conn:
            rows = conn.execute(
                'SELECT tool_call_id, path, diff, truncated FROM write_diffs WHERE conversation_id = ?',
                (self.conversation_id,),
            ).fetchall()
        return {row[0]: (row[1], row[2], bool(row[3])) for row in rows}


class WriteDiffs:
    """Each successful `write_file` call's announced diff, for `Session` to persist beside its history.

    `FileSystem` announces a write's bounded diff in `FileChangeRequestedEvent` and then discards the old
    content; `record` keeps it until `commit` settles it against the saved messages. With a bound store,
    `sync_store` writes the committed entries when they changed, first adding any rows a store bound without
    `load` already held, so a conversation rebound under its own ID keeps its earlier writes.
    """

    def __init__(self) -> None:
        self._writes: dict[str, FileChangeRequestedEvent] = {}
        self._committed: dict[str, WriteDiff] = {}
        self._store: SqliteWriteDiffs | None = None
        self._loaded = True
        self._dirty = False

    def record(self, event: AgentStreamEvent) -> None:
        """Keep an announced write until `commit`."""
        if isinstance(event, FileChangeRequestedEvent) and event.operation == 'write' and event.tool_call_id:
            self._writes[event.tool_call_id] = event

    def committed_entries(self) -> dict[str, WriteDiff]:
        return dict(self._committed)

    def seed_committed(self, entries: Mapping[str, WriteDiff]) -> None:
        self._committed = dict(entries)
        self._dirty = True

    def retain(self, messages: Sequence[ModelMessage]) -> None:
        """Keep only the committed entries whose call still has a return part in `messages`."""
        kept = _return_ids(messages)
        if any(call_id not in kept for call_id in self._committed):
            self.seed_committed({k: v for k, v in self._committed.items() if k in kept})

    def commit(self, messages: Sequence[ModelMessage]) -> None:
        """Commit the recorded writes that returned successfully in `messages`, and drop the rest.

        A listener can cancel a write after it was recorded, so `cancelled` is only read here.
        """
        returns = {
            part.tool_call_id: part
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        }
        writes, self._writes = self._writes, {}
        for call_id, request in writes.items():
            part = returns.get(call_id)
            if part is not None and part.outcome == 'success' and not request.cancelled:
                self._committed[call_id] = (request.path, request.diff, request.truncated)
                self._dirty = True

    def bind_store(self, store: SqliteWriteDiffs | None, *, load: bool = False) -> None:
        """Mirror the committed entries into `store`; `load` replaces them with its rows. Blocking."""
        self._store = store
        self._loaded = load
        if load:
            self._committed = store.load() if store is not None else {}
            self._dirty = False

    def sync_store(self) -> None:
        """Write the committed entries to the bound store if they changed since. Blocking."""
        if self._store is None or not self._dirty:
            return
        if not self._loaded:
            self._committed = {**self._store.load(), **self._committed}
            self._loaded = True
        self._store.replace(self._committed)
        self._dirty = False
