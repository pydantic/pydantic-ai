"""Per-conversation auxiliary model usage stored beside the saved history in `sessions.db`.

Model requests that run beside the conversation -- compaction summaries, background session naming,
and future helper plugins -- are never placed in the retained message history, so they live in their
own table keyed by `(conversation_id, source)`. Older Pax builds ignore the table.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path

from anyio.to_thread import run_sync
from pydantic import TypeAdapter

from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.usage import RequestUsage, RunUsage

UNKNOWN_MODEL = 'unknown'
"""Fallback label for a response with no `model_name` and no price data."""

_RUN_USAGE = TypeAdapter(RunUsage)
_UNPRICED = TypeAdapter(list[str])
_LOCK_ERRORS = (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


@dataclass(kw_only=True)
class AuxiliaryUsage:
    """Aggregated usage of auxiliary model requests from one `source` (such as `compaction` or `naming`)."""

    source: str
    usage: RunUsage = field(default_factory=RunUsage)
    unpriced: tuple[str, ...] = ()


def response_unpriced(response: ModelResponse) -> tuple[str, ...]:
    """`(model_name,)` when `response` measured usage without price data, else `()`."""
    if response.usage.cost is None and not response.usage.unmeasured_requests:
        return (response.model_name or UNKNOWN_MODEL,)
    return ()


def unpriced_models(messages: Sequence[ModelMessage]) -> tuple[str, ...]:
    """Distinct model names without price data across the responses in `messages`, in first-seen order."""
    models: dict[str, None] = {}
    for message in messages:
        if isinstance(message, ModelResponse):
            for name in response_unpriced(message):
                models.setdefault(name, None)
    return tuple(models)


def normalize_usage(usage: RunUsage | RequestUsage) -> RunUsage:
    """Copy `usage` as a `RunUsage`; a single `RequestUsage` counts as one request."""
    if isinstance(usage, RequestUsage):
        run_usage = RunUsage(requests=1)
        run_usage.incr(usage)
        return run_usage
    return copy(usage)


def has_recorded_usage(usage: RunUsage) -> bool:
    """Whether `usage` records any requests, tokens, cost, details, or omitted-usage counts."""
    return bool(usage.requests or usage.unmeasured_requests or usage.has_values())


def merge_auxiliary_usage(
    existing: AuxiliaryUsage | None,
    source: str,
    usage: RunUsage,
    unpriced: Sequence[str] = (),
) -> AuxiliaryUsage:
    """Add `usage` and `unpriced` to `existing` (or a fresh entry) under `source`, without mutating inputs."""
    combined = copy(existing.usage) if existing is not None else RunUsage()
    combined.incr(usage)
    names: dict[str, None] = dict.fromkeys(existing.unpriced if existing is not None else ())
    for name in unpriced:
        names.setdefault(name, None)
    return AuxiliaryUsage(source=source, usage=combined, unpriced=tuple(names))


class AuxiliaryUsageStore:
    """SQLite persistence for per-conversation auxiliary usage in `sessions.db`.

    Connections are short-lived and all SQL runs off the caller's event loop. A write locked out by
    another Pax process is logged and skipped so auxiliary accounting never breaks a turn or command.
    """

    def __init__(self, *, database: Path) -> None:
        """Bind to `database` without creating it until usage is written."""
        self.database = database

    @contextmanager
    def _connection(self, *, create: bool) -> Generator[sqlite3.Connection | None]:
        if not create and not self.database.exists():
            yield None
            return
        if create:
            self.database.parent.mkdir(parents=True, exist_ok=True)
            try:
                descriptor = os.open(self.database, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(descriptor)
        conn = sqlite3.connect(self.database, timeout=10)
        try:
            if create:
                conn.execute('PRAGMA journal_mode=WAL')
                conn.execute(
                    'CREATE TABLE IF NOT EXISTS auxiliary_usage ('
                    'conversation_id TEXT NOT NULL, source TEXT NOT NULL, sort_order INTEGER NOT NULL, '
                    'usage_json TEXT NOT NULL, unpriced_json TEXT NOT NULL, '
                    'PRIMARY KEY (conversation_id, source))'
                )
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _has_table(conn: sqlite3.Connection, name: str) -> bool:
        return (
            conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone()
            is not None
        )

    async def get(self, conversation_id: str) -> tuple[AuxiliaryUsage, ...]:
        """Return persisted auxiliary usage for `conversation_id`, in first-recorded source order."""
        return await run_sync(self._get, conversation_id)

    def _get(self, conversation_id: str) -> tuple[AuxiliaryUsage, ...]:
        with self._connection(create=False) as conn:
            if conn is None or not self._has_table(conn, 'auxiliary_usage'):
                return ()
            rows = conn.execute(
                'SELECT source, usage_json, unpriced_json FROM auxiliary_usage '
                'WHERE conversation_id = ? ORDER BY sort_order, source',
                (conversation_id,),
            ).fetchall()
        return tuple(
            AuxiliaryUsage(
                source=str(source),
                usage=_RUN_USAGE.validate_json(usage_json),
                unpriced=tuple(_UNPRICED.validate_json(unpriced_json)),
            )
            for source, usage_json, unpriced_json in rows
        )

    async def record(
        self,
        conversation_id: str,
        source: str,
        usage: RunUsage,
        *,
        unpriced: Sequence[str] = (),
        only_if_saved: bool = False,
    ) -> AuxiliaryUsage | None:
        """Add `usage` under `(conversation_id, source)` and return the aggregated entry, or `None` if skipped.

        With `only_if_saved=True`, skips writing when `conversation_id` has no row in `conversations`, so
        deleted conversations and delegated task IDs leave no orphan rows.
        """
        return await run_sync(self._record, conversation_id, source, usage, tuple(unpriced), only_if_saved)

    def _record(
        self,
        conversation_id: str,
        source: str,
        usage: RunUsage,
        unpriced: tuple[str, ...],
        only_if_saved: bool,
    ) -> AuxiliaryUsage | None:
        if only_if_saved and not self.database.exists():
            return None
        try:
            with self._connection(create=True) as conn:
                assert conn is not None
                conn.execute('BEGIN IMMEDIATE')
                if only_if_saved and (
                    not self._has_table(conn, 'conversations')
                    or conn.execute('SELECT 1 FROM conversations WHERE id = ?', (conversation_id,)).fetchone() is None
                ):
                    return None
                row = conn.execute(
                    'SELECT sort_order, usage_json, unpriced_json FROM auxiliary_usage '
                    'WHERE conversation_id = ? AND source = ?',
                    (conversation_id, source),
                ).fetchone()
                if row is None:
                    max_order = conn.execute(
                        'SELECT COALESCE(MAX(sort_order) + 1, 0) FROM auxiliary_usage WHERE conversation_id = ?',
                        (conversation_id,),
                    ).fetchone()
                    sort_order = int(max_order[0])
                    existing = None
                else:
                    sort_order = int(row[0])
                    existing = AuxiliaryUsage(
                        source=source,
                        usage=_RUN_USAGE.validate_json(row[1]),
                        unpriced=tuple(_UNPRICED.validate_json(row[2])),
                    )
                merged = merge_auxiliary_usage(existing, source, usage, unpriced)
                conn.execute(
                    'INSERT OR REPLACE INTO auxiliary_usage '
                    '(conversation_id, source, sort_order, usage_json, unpriced_json) VALUES (?, ?, ?, ?, ?)',
                    (
                        conversation_id,
                        source,
                        sort_order,
                        _RUN_USAGE.dump_json(merged.usage).decode(),
                        json.dumps(list(merged.unpriced)),
                    ),
                )
                return merged
        except sqlite3.OperationalError as exc:
            code = getattr(exc, 'sqlite_errorcode', None)
            if code is None or code & 0xFF not in _LOCK_ERRORS:
                raise
            logging.getLogger(__name__).info('Skipped saving auxiliary usage for %s: %s', source, exc)
            return None

    async def delete(self, conversation_id: str) -> None:
        """Delete all auxiliary usage rows for `conversation_id`."""
        await run_sync(self._delete, conversation_id)

    def _delete(self, conversation_id: str) -> None:
        with self._connection(create=False) as conn:
            if conn is None or not self._has_table(conn, 'auxiliary_usage'):
                return
            conn.execute('DELETE FROM auxiliary_usage WHERE conversation_id = ?', (conversation_id,))
