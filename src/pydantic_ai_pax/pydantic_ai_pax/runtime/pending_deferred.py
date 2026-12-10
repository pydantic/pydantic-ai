"""Persist pending deferred approvals and questions across Pax restarts.

Stored in `sessions.db`'s `pending_deferred` table beside `conversations`, so older Pax builds ignore it.
When a run pauses at `DeferredToolRequestsEvent` and exits or crashes before `DeferredToolResultsEvent`,
the saved `DeferredToolRequests` and pause-time message history survive restart. On interactive resume,
Pax continues inside a real `agent.run(None, message_history=...)` so core's `CallToolsNode` re-asks
through the session's normal `Permissions` and `AskUser` capabilities. When a new prompt is given on top
of a pending pause (such as headless `--resume`), unanswered calls fail closed via `deferred_tool_results`.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anyio.to_thread import run_sync
from pydantic import ConfigDict, TypeAdapter
from pydantic_core import PydanticSerializationError

from pydantic_ai.exceptions import ToolFailed
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDenied
from pydantic_ai_pax.runtime.auxiliary_usage import is_lock_error
from pydantic_ai_pax.runtime.permissions import UNANSWERED

_REQUESTS_ADAPTER = TypeAdapter(DeferredToolRequests)
_MESSAGES_ADAPTER = TypeAdapter(list[ModelMessage], config=ConfigDict(ser_json_bytes='base64'))
_UNANSWERED_CALL = 'No one could be asked to answer this call here.'


def _dump_json(adapter: TypeAdapter[Any], value: object) -> str:
    """Serialize `value` to JSON, falling back to escaped ASCII if lone surrogates are present."""
    try:
        return adapter.dump_json(value).decode()
    except PydanticSerializationError:
        return json.dumps(adapter.dump_python(value, mode='json'))


def _ensure_private_file(path: Path) -> None:
    """Create `path` and its parent directories with owner-only `0o600` permissions when it does not yet exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        pass
    else:
        os.close(descriptor)


@dataclass(frozen=True, kw_only=True)
class PendingDeferred:
    """Saved pending deferred tool calls and the pause-time message history for one run."""

    run_id: str
    requests: DeferredToolRequests
    messages: list[ModelMessage]


def pending_notice(requests: DeferredToolRequests) -> str:
    """Short resume notice naming what was left pending when the session stopped."""
    approvals, calls = len(requests.approvals), len(requests.calls)
    if approvals and calls:
        return ' Pending approvals and questions will be re-asked.'
    if approvals:
        noun = 'approval' if approvals == 1 else 'approvals'
        return f' Pending {noun} will be re-asked.'
    noun = 'question' if calls == 1 else 'questions'
    return f' Pending {noun} will be re-asked.'


def unanswered_deferred_results(requests: DeferredToolRequests) -> DeferredToolResults:
    """Fail-closed `DeferredToolResults` denying every pending approval and failing every pending call."""
    return DeferredToolResults(
        approvals={call.tool_call_id: ToolDenied(UNANSWERED) for call in requests.approvals},
        calls={call.tool_call_id: ToolFailed(_UNANSWERED_CALL) for call in requests.calls},
    )


class PendingDeferredStore:
    """Per-conversation pending deferred requests stored in `sessions.db`'s `pending_deferred` table.

    Connections are short-lived and all SQL runs off the caller's event loop. A write locked out by
    another Pax process is logged and skipped so checkpointing never breaks a turn.
    """

    def __init__(self, *, database: Path) -> None:
        """Bind to `database` without creating it until a pending pause is written."""
        self.database = database

    @contextmanager
    def _connection(self, *, create: bool) -> Generator[sqlite3.Connection | None]:
        if not create and not self.database.exists():
            yield None
            return
        if create:
            _ensure_private_file(self.database)
        conn = sqlite3.connect(self.database, timeout=10)
        try:
            if create:
                conn.execute('PRAGMA journal_mode=WAL')
                conn.execute(
                    'CREATE TABLE IF NOT EXISTS pending_deferred ('
                    'conversation_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, '
                    'requests_json TEXT NOT NULL, messages_json TEXT NOT NULL)'
                )
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _has_table(conn: sqlite3.Connection) -> bool:
        return (
            conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'pending_deferred'").fetchone()
            is not None
        )

    async def save(
        self,
        conversation_id: str,
        *,
        run_id: str,
        requests: DeferredToolRequests,
        messages: Sequence[ModelMessage],
    ) -> None:
        """Record `requests` and pause-time `messages` for `conversation_id`, replacing any earlier row."""
        requests_json = await run_sync(_dump_json, _REQUESTS_ADAPTER, requests)
        messages_json = await run_sync(_dump_json, _MESSAGES_ADAPTER, list(messages))
        await run_sync(self._save, conversation_id, run_id, requests_json, messages_json)

    def _save(self, conversation_id: str, run_id: str, requests_json: str, messages_json: str) -> None:
        try:
            with self._connection(create=True) as conn:
                assert conn is not None
                conn.execute(
                    'INSERT OR REPLACE INTO pending_deferred '
                    '(conversation_id, run_id, requests_json, messages_json) VALUES (?, ?, ?, ?)',
                    (conversation_id, run_id, requests_json, messages_json),
                )
        except sqlite3.OperationalError as exc:
            if not is_lock_error(exc):
                raise
            logging.getLogger(__name__).info('Skipped saving pending deferred requests: %s', exc)

    async def get(self, conversation_id: str) -> PendingDeferred | None:
        """Load the saved pending pause for `conversation_id`, or `None` when none exists."""
        row = await run_sync(self._get, conversation_id)
        if row is None:
            return None
        run_id, requests_json, messages_json = row
        requests = await run_sync(_REQUESTS_ADAPTER.validate_python, json.loads(requests_json))
        messages = await run_sync(ModelMessagesTypeAdapter.validate_python, json.loads(messages_json))
        return PendingDeferred(run_id=run_id, requests=requests, messages=messages)

    def _get(self, conversation_id: str) -> tuple[str, str, str] | None:
        with self._connection(create=False) as conn:
            if conn is None or not self._has_table(conn):
                return None
            row = conn.execute(
                'SELECT run_id, requests_json, messages_json FROM pending_deferred WHERE conversation_id = ?',
                (conversation_id,),
            ).fetchone()
        if row is None:
            return None
        return str(row[0]), str(row[1]), str(row[2])

    async def delete(self, conversation_id: str) -> None:
        """Delete any pending pause row for `conversation_id`."""
        await run_sync(self._delete, conversation_id)

    def _delete(self, conversation_id: str) -> None:
        try:
            with self._connection(create=False) as conn:
                if conn is None or not self._has_table(conn):
                    return
                conn.execute('DELETE FROM pending_deferred WHERE conversation_id = ?', (conversation_id,))
        except sqlite3.OperationalError as exc:
            if not is_lock_error(exc):
                raise
            logging.getLogger(__name__).info('Skipped deleting pending deferred requests: %s', exc)
