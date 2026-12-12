"""The reactions and replies a user made that the model has not seen yet, saved in `sessions.db` per conversation.

A pending annotation is not in the history, so it would be lost on exit if it lived only in memory. Delivery moves it
into the history and drops its row.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from contextlib import closing, contextmanager
from pathlib import Path

from anyio.to_thread import run_sync

from pydantic_ai.exceptions import UserError
from pydantic_ai_harness.annotations import Annotation, QuoteTarget
from pydantic_ai_harness.step_persistence._helpers import ensure_private_file


class PendingAnnotationStore:
    """Each conversation's pending annotations, read and changed off the event loop.

    The file and table are only made by the first `add`. A database that fails, as when locked by another Pax process
    past the timeout, read-only or corrupt, raises `UserError`: the annotation is not saved or delivered.
    """

    def __init__(self, database: Path) -> None:
        self.database = database

    async def add(self, conversation_id: str, annotation: Annotation) -> None:
        """Save `annotation` as pending in `conversation_id`."""
        await run_sync(self._add, conversation_id, annotation)

    async def pending(self, conversation_id: str) -> list[Annotation]:
        """The conversation's pending annotations, oldest first."""
        return await run_sync(self._pending, conversation_id)

    async def remove(self, conversation_id: str, ids: list[str]) -> None:
        """Drop the pending annotations `ids`."""
        await run_sync(self._remove, conversation_id, ids)

    async def delete(self, conversation_id: str) -> None:
        """Drop every pending annotation of a deleted conversation."""
        await run_sync(self._remove, conversation_id, None)

    @contextmanager
    def _connection(self, *, create: bool = False) -> Generator[sqlite3.Connection | None]:
        """A connection, or `None` when nothing was ever saved and `create` is not set."""
        try:
            if create:
                ensure_private_file(self.database)
            elif not self.database.exists():
                yield None
                return
            with closing(sqlite3.connect(self.database, timeout=30)) as connection, connection:
                if create:
                    connection.execute(
                        'CREATE TABLE IF NOT EXISTS pax_annotations_pending ('
                        'conversation_id TEXT NOT NULL, id TEXT NOT NULL, quote TEXT NOT NULL, reaction TEXT, '
                        'reply TEXT, run_id TEXT, response_index INTEGER, part_index INTEGER, start INTEGER, '
                        'stop INTEGER, PRIMARY KEY (conversation_id, id))'
                    )
                elif not connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'pax_annotations_pending'"
                ).fetchone():
                    yield None
                    return
                yield connection
        except (OSError, sqlite3.Error) as exc:
            raise UserError(f'Could not read or save pending annotations in {self.database}: {exc}') from exc

    def _add(self, conversation_id: str, annotation: Annotation) -> None:
        target = annotation.target
        with self._connection(create=True) as connection:
            assert connection is not None
            connection.execute(
                'INSERT INTO pax_annotations_pending (conversation_id, id, quote, reaction, reply, run_id, response_index, '
                'part_index, start, stop) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    conversation_id,
                    annotation.id,
                    annotation.quote,
                    annotation.reaction,
                    annotation.reply,
                    *(
                        (target.run_id, target.response_index, target.part_index, target.start, target.end)
                        if target
                        else (None,) * 5
                    ),
                ),
            )

    def _pending(self, conversation_id: str) -> list[Annotation]:
        with self._connection() as connection:
            if connection is None:
                return []
            rows = connection.execute(
                'SELECT id, quote, reaction, reply, run_id, response_index, part_index, start, stop '
                'FROM pax_annotations_pending WHERE conversation_id = ? ORDER BY rowid',
                (conversation_id,),
            ).fetchall()
        return [
            Annotation(
                id=id_,
                quote=quote,
                reaction=reaction,
                reply=reply,
                target=None
                if response_index is None
                else QuoteTarget(
                    run_id=run_id, response_index=response_index, part_index=part_index, start=start, end=stop
                ),
            )
            for id_, quote, reaction, reply, run_id, response_index, part_index, start, stop in rows
        ]

    def _remove(self, conversation_id: str, ids: list[str] | None) -> None:
        """Drop `ids`, or every row of the conversation when `ids` is `None`."""
        with self._connection() as connection:
            if connection is None:
                return
            if ids is None:
                connection.execute('DELETE FROM pax_annotations_pending WHERE conversation_id = ?', (conversation_id,))
            else:
                connection.executemany(
                    'DELETE FROM pax_annotations_pending WHERE conversation_id = ? AND id = ?',
                    [(conversation_id, id_) for id_ in ids],
                )
