"""Persist pending deferred approvals and questions across Pax restarts.

Stored in `sessions.db`'s `pending_deferred` table beside `conversations`, so older Pax builds ignore it.
When a run pauses at `DeferredToolRequestsEvent` and exits or crashes before `DeferredToolResultsEvent`,
the saved `DeferredToolRequests` and pause-time message history survive restart; a user interrupt (Esc, Ctrl+C)
instead settles the row (`state='cancelled'`) so restart falls back to interrupted history and never re-asks it. On interactive resume,
Pax continues inside a real `agent.run(None, message_history=...)` so core's `CallToolsNode` re-asks
through the session's normal `Permissions` and `AskUser` capabilities. When a new prompt is given on top
of a pending pause (such as headless `--resume`), unanswered calls fail closed via `deferred_tool_results`.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from anyio.to_thread import run_sync
from pydantic import TypeAdapter
from pydantic_core import PydanticSerializationError

from pydantic_ai.exceptions import ToolFailed
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDenied
from pydantic_ai_pax.runtime.auxiliary_usage import SessionsDb, is_lock_error
from pydantic_ai_pax.runtime.permissions import UNANSWERED

_REQUESTS_ADAPTER = TypeAdapter(DeferredToolRequests)
PAUSED_OUTCOMES = ('running', 'cancelled')
"""Saved outcomes of a turn that stopped at its pause: a crash leaves it `running`, closing the session `cancelled`."""
_UNANSWERED_CALL = 'No one could be asked to answer this call here.'


_T = TypeVar('_T')


def _dump_json(adapter: TypeAdapter[_T], value: _T) -> str:
    """Serialize `value` to JSON, falling back to escaped ASCII if lone surrogates are present."""
    try:
        return adapter.dump_json(value).decode()
    except PydanticSerializationError:
        return json.dumps(adapter.dump_python(value, mode='json'))


@dataclass(frozen=True, kw_only=True)
class PendingDeferred:
    """Saved pending deferred tool calls and the pause-time message history for one run."""

    run_id: str
    requests: DeferredToolRequests
    messages: list[ModelMessage]
    cancelled: bool = False
    """Whether the user already cancelled this pause, so restart must not re-ask it (see `settle`)."""


def pending_notice(requests: DeferredToolRequests, *, unattended: bool = False) -> str:
    """Short resume notice naming what was left pending when the session stopped.

    `unattended` (no one to ask, as in headless `-p --resume`) gets the fail-closed wording instead:
    the pending calls will be denied or failed, never re-asked.
    """
    approvals, calls = len(requests.approvals), len(requests.calls)
    verb = 'denied' if unattended else 're-asked'
    if approvals and calls:
        return f' Pending approvals and questions will be {verb}.'
    if approvals:
        noun = 'approval' if approvals == 1 else 'approvals'
        return f' Pending {noun} will be {verb}.'
    noun = 'question' if calls == 1 else 'questions'
    return f' Pending {noun} will be {verb}.'


def unanswered_deferred_results(requests: DeferredToolRequests) -> DeferredToolResults:
    """Fail-closed `DeferredToolResults` denying every pending approval and failing every pending call."""
    return DeferredToolResults(
        approvals={call.tool_call_id: ToolDenied(UNANSWERED) for call in requests.approvals},
        calls={call.tool_call_id: ToolFailed(_UNANSWERED_CALL) for call in requests.calls},
    )


class PendingDeferredStore:
    """Per-conversation pending deferred requests stored in `sessions.db`'s `pending_deferred` table.

    Connections are short-lived and all SQL runs off the caller's event loop. A locked save, settle or
    get degrades (logged and skipped) so checkpointing never breaks a turn; deletes raise, because a
    surviving row would re-ask an already-answered call after a crash.
    """

    def __init__(self, *, database: Path) -> None:
        """Bind to `database` without creating it until a pending pause is written."""
        self.database = database

    @contextmanager
    def _connection(self, *, create: bool) -> Generator[sqlite3.Connection | None]:
        with SessionsDb(self.database, create=create).connection(
            'CREATE TABLE IF NOT EXISTS pending_deferred (conversation_id TEXT PRIMARY KEY, '
            'run_id TEXT NOT NULL, requests_json TEXT NOT NULL, messages_json TEXT NOT NULL, '
            "state TEXT NOT NULL DEFAULT 'pending')"
        ) as conn:
            yield conn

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
        messages_json = await run_sync(_dump_json, ModelMessagesTypeAdapter, list(messages))
        await run_sync(self._save, conversation_id, run_id, requests_json, messages_json)

    def _save(self, conversation_id: str, run_id: str, requests_json: str, messages_json: str) -> None:
        try:
            with self._connection(create=True) as conn:
                assert conn is not None
                conn.execute(
                    'INSERT OR REPLACE INTO pending_deferred '
                    "(conversation_id, run_id, requests_json, messages_json, state) VALUES (?, ?, ?, ?, 'pending')",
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
        run_id, requests_json, messages_json, state = row
        requests = await run_sync(_REQUESTS_ADAPTER.validate_python, json.loads(requests_json))
        messages = await run_sync(ModelMessagesTypeAdapter.validate_python, json.loads(messages_json))
        return PendingDeferred(run_id=run_id, requests=requests, messages=messages, cancelled=state == 'cancelled')

    def _get(self, conversation_id: str) -> tuple[str, str, str, str] | None:
        # Like `_save`/`_settle`, a locked get only degrades: callers fall back to interrupted history
        # rather than failing the turn (see `_clear_pending_deferred`).
        try:
            with self._connection(create=False) as conn:
                if conn is None or not SessionsDb.has_table(conn, 'pending_deferred'):
                    return None
                row = conn.execute(
                    'SELECT run_id, requests_json, messages_json, state FROM pending_deferred WHERE conversation_id = ?',
                    (conversation_id,),
                ).fetchone()
        except sqlite3.OperationalError as exc:
            if not is_lock_error(exc):
                raise
            logging.getLogger(__name__).info('Skipped loading pending deferred requests: %s', exc)
            return None
        if row is None:
            return None
        return str(row[0]), str(row[1]), str(row[2]), str(row[3])

    async def delete(self, conversation_id: str) -> None:
        """Delete any pending pause row for `conversation_id`."""
        await run_sync(self._delete, conversation_id)

    def _delete(self, conversation_id: str) -> None:
        # Deletes never swallow lock errors: a surviving row would re-ask (and possibly re-run) an
        # already-answered call after a crash, so the caller must see the failure instead.
        with self._connection(create=False) as conn:
            if conn is None or not SessionsDb.has_table(conn, 'pending_deferred'):
                return
            conn.execute('DELETE FROM pending_deferred WHERE conversation_id = ?', (conversation_id,))

    async def settle(self, conversation_id: str) -> bool:
        """Mark the pending pause `cancelled` after a user cancel; `False` when a lock kept it pending."""
        return await run_sync(self._settle, conversation_id)

    def _settle(self, conversation_id: str) -> bool:
        # Like `_save`, a locked settle only degrades: the row stays re-askable rather than blocking the cancel.
        try:
            with self._connection(create=False) as conn:
                if conn is None or not SessionsDb.has_table(conn, 'pending_deferred'):
                    return True
                conn.execute(
                    "UPDATE pending_deferred SET state = 'cancelled' WHERE conversation_id = ?", (conversation_id,)
                )
            return True
        except sqlite3.OperationalError as exc:
            if not is_lock_error(exc):
                raise
            logging.getLogger(__name__).info('Skipped settling cancelled pending deferred requests: %s', exc)
            return False
