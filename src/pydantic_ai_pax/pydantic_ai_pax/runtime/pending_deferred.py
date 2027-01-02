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
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from anyio.to_thread import run_sync
from pydantic import TypeAdapter
from pydantic_core import PydanticSerializationError

from pydantic_ai.exceptions import ToolFailed
from pydantic_ai.messages import (
    AgentStreamEvent,
    DeferredToolRequestsEvent,
    DeferredToolResultsEvent,
    EnqueuedMessagesEvent,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelResponse,
    ToolCallPart,
)
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDenied
from pydantic_ai_harness.permissions import permission_requests
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary
from pydantic_ai_pax.runtime.permissions import UNANSWERED
from pydantic_ai_pax.runtime.sessions_db import SessionsDb, is_lock_error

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

    The resumed turn starts at once: it checks approvals again under the current permissions (which may allow them
    without asking) and asks questions again, and Esc declines it. `unattended` (no one to ask, as in headless
    `-p --resume`, where the new prompt denies them) gets the fail-closed wording.
    """
    approvals, calls = len(requests.approvals), len(requests.calls)
    if approvals and calls:
        noun = 'approvals and questions'
    elif approvals:
        noun = 'approval' if approvals == 1 else 'approvals'
    else:
        noun = 'question' if calls == 1 else 'questions'
    if unattended:
        return f' Pending {noun} will be denied.'
    pronoun = 'it' if approvals + calls == 1 else 'them'
    again = 'checked again under the current permissions' if approvals else 'asked again'
    return f' Pending {noun} will be {again}; press Esc to decline {pronoun}.'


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
        # rather than failing the turn (see `PendingCheckpoint.clear`).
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


class PendingCheckpoint:
    """A session's saved pause: its current conversation's `pending_deferred` row, and what this process knows of it.

    Saves, settles and `delete` degrade on a locked database; `delete_strict` raises, as it is the barrier before a
    restored or inline-approved call runs. Without a `store` (no saved conversations) every operation is a no-op.
    """

    def __init__(self, store: PendingDeferredStore | None, conversation_id: Callable[[], str]) -> None:
        """Track pauses of the conversation `conversation_id` names now in `store`."""
        self.store = store
        self._conversation_id = conversation_id
        self.requests: DeferredToolRequests | None = None
        """A restored pause waiting to be re-asked, or failed closed by the next prompt."""
        self.tracking = False
        """Whether the running turn's events are watched for pauses."""
        self._run: str | None = None
        """The run whose row may exist for the current conversation, so clears skip the table or another run's row."""
        self._ids: frozenset[str] = frozenset()
        """Call IDs of the pause this turn saved."""
        self._requests: DeferredToolRequests | None = None
        """The requests of the pause this turn saved, to re-save the row when later content lands at the pause."""
        self._watched = False
        """Whether the running turn reports to `moved_on`."""
        self._answered: DeferredToolRequests | None = None
        """The last saved requests the run moved past, which `calls_not_run` no longer vouches for."""

    def reset(self) -> None:
        """Forget everything about the conversation left behind (cleared, forked or switched)."""
        self.requests = None
        self._run = None
        self._ids = frozenset()
        self._requests = None

    def end_turn(self) -> None:
        """Stop watching after a turn; a pause it saved is still flagged for the next clear."""
        self.tracking = self._watched = False
        self._ids = frozenset()

    def watch(self) -> None:
        """Note that the running turn calls `moved_on` before an approved call starts and before each model request."""
        self._watched = True

    def moved_on(self) -> None:
        """Stop vouching for the saved pause, whose row can still be there once its calls start."""
        self._answered = self._requests

    async def calls_not_run(self, run_id: str | None) -> frozenset[str]:
        """IDs of the calls `Permissions` holds in this turn's saved pause whose body is known never to have started.

        Empty unless this process saved the pause in `run_id`, the run has not moved past it, and its row is still
        there.
        """
        requests = self._requests
        if self.store is None or not self._watched or requests is None or requests is self._answered:
            return frozenset()
        try:
            pending = await self.store.get(self._conversation_id())
        except (sqlite3.Error, ValueError) as exc:
            # The type only: a `ValidationError`'s text shows its input, here the conversation.
            logging.getLogger(__name__).warning(
                "Could not read the stopped turn's pending pause: %s", type(exc).__name__
            )
            return frozenset()
        # Compared by call ID: metadata does not survive the JSON round trip unchanged.
        if (
            pending is None
            or pending.cancelled
            or pending.run_id != run_id
            or [c.tool_call_id for c in pending.requests.approvals] != [c.tool_call_id for c in requests.approvals]
        ):
            return frozenset()
        return frozenset(held.call.tool_call_id for held in permission_requests(requests))

    def take(self) -> DeferredToolRequests | None:
        """The restored pause, handed to the turn that answers or fails it."""
        requests, self.requests = self.requests, None
        return requests

    async def restore(self, summary: ConversationSummary, *, forking: bool, here: bool) -> PendingDeferred | None:
        """The pause `summary`'s interrupted run left, to re-ask; any other row of it is flagged for cleanup.

        A row of an earlier run, a settled row, a live one on a finished turn, or one continued outside its folder
        (not `here`) is never re-asked: the flag has the next clear delete it. A fork leaves the source's row alone.
        """
        self._run, self._ids, self._requests = None, frozenset(), None
        if forking or self.store is None:
            return None
        pending = await self.store.get(summary.id)
        if pending is None:
            return None
        self._run = pending.run_id
        if not here or pending.run_id != summary.run_id or pending.cancelled or summary.outcome not in PAUSED_OUTCOMES:
            return None
        return pending

    async def observe(self, run_id: str | None, messages: Sequence[ModelMessage], event: AgentStreamEvent) -> None:
        """Save a pause whose calls are all pending, and strictly delete it once an inline answer settles any of them.

        Core yields `DeferredToolResultsEvent` (and this awaits the delete) before running the settled calls, so the
        delete is the barrier that keeps a crash after a call runs from re-asking it. A batch where a sibling already
        ran saves nothing, since resuming would run that sibling again: it keeps the interrupted-history fallback.

        Core drains content enqueued at the pause (such as steering the run took as it paused) into history after it
        yields `DeferredToolRequestsEvent`, so the first save misses it. Each later `EnqueuedMessagesEvent` for the
        saved run re-saves the row with the current history, so a resume that takes the row's messages carries that
        content to the model with the pause, exactly once (#19972).
        """
        if self.store is None or not self.tracking:
            return
        if isinstance(event, DeferredToolResultsEvent):
            if self._run is not None and self._ids & {*event.results.approvals, *event.results.calls}:
                await self.delete_strict()
        elif isinstance(event, DeferredToolRequestsEvent) and run_id is not None:
            await self._save(run_id, messages, event.requests)
        elif (
            isinstance(event, EnqueuedMessagesEvent)
            and run_id is not None
            and self._run == run_id
            and self._requests is not None
        ):
            await self._save(run_id, messages, self._requests)

    async def _save(self, run_id: str, messages: Sequence[ModelMessage], requests: DeferredToolRequests) -> None:
        assert self.store is not None
        ids = {call.tool_call_id for call in (*requests.approvals, *requests.calls)}
        paused = next((m for m in reversed(messages) if isinstance(m, ModelResponse)), None)
        if paused is None or not all(p.tool_call_id in ids for p in paused.parts if isinstance(p, ToolCallPart)):
            return
        await self.store.save(self._conversation_id(), run_id=run_id, requests=requests, messages=messages)
        self._run, self._ids, self._requests = run_id, frozenset(ids), requests

    async def clear(self) -> None:
        """Drop the flagged row once a turn settles; a lock defers it to the next turn.

        A row another Pax saved for a later run since is left alone. A row still `pending` here (never settled, or its
        settle lost to a lock) is settled first, so a declined pause is never re-asked.
        """
        if self._run is None or self.store is None:
            return
        pending = await self.store.get(self._conversation_id())
        if pending is not None and pending.run_id != self._run:
            self._run = self._requests = None
            return
        if pending is None or pending.cancelled or await self.store.settle(self._conversation_id()):
            await self.delete()

    async def settle(self) -> None:
        """Record that the user declined the saved pause, so restart never re-asks it.

        Not for a session closing mid-wait: that pause stays re-askable. The row is kept as `cancelled` until the
        next clear, so a restart before then sees the settle.
        """
        if self._run is not None and self.store is not None and await self.store.settle(self._conversation_id()):
            self._run = self._requests = None

    async def drop(self) -> None:
        """Forget the pause after a history replacement, deleting its row when the database allows."""
        self.requests = None
        if self._run is not None:
            await self.delete()

    async def delete_strict(self) -> None:
        """Delete the row before a restored or approved call runs; a lock error propagates and stops it."""
        assert self.store is not None
        await self.store.delete(self._conversation_id())
        self._run, self._ids, self._requests = None, frozenset(), None

    async def delete(self) -> None:
        """Delete the row, logging and retrying on a later clear when another Pax holds the database."""
        assert self.store is not None
        try:
            await self.store.delete(self._conversation_id())
        except sqlite3.OperationalError as exc:
            if not is_lock_error(exc):
                raise
            logging.getLogger(__name__).info('Could not delete the answered pending pause yet; will retry: %s', exc)
        else:
            self._run = self._requests = None
