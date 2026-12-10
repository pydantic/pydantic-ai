"""Persist and resolve deferred approvals and questions across Pax restarts.

Stored in `sessions.db`'s `pending_deferred` table beside `conversations`, so older Pax builds ignore it.
When a run pauses at `DeferredToolRequestsEvent` and exits or crashes before `DeferredToolResultsEvent`,
the saved `DeferredToolRequests` and exact pause-time history (including completed sibling tool returns)
survive restart and are re-asked through the session's normal approval and question handlers before
continuing with core's `deferred_tool_results`.
"""

from __future__ import annotations

import inspect
import json
import logging
import sqlite3
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

from anyio.to_thread import run_sync
from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError
from pydantic_core import PydanticSerializationError
from typing_extensions import TypeIs

from pydantic_ai import AgentStreamEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, CombinedCapability
from pydantic_ai.exceptions import ModelRetry, ToolFailed, UserError
from pydantic_ai.external_events import ExternalEventError, wait_for_external_event
from pydantic_ai.messages import (
    DeferredToolRequestsEvent,
    DeferredToolResultsEvent,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ToolCallPart,
)
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDenied
from pydantic_ai_harness._callable import takes_context
from pydantic_ai_harness.ask_user import (
    TIMED_OUT,
    AskUser,
    AskUserAnsweredEvent,
    AskUserRequest,
    AskUserRequestedEvent,
    AskUserResponse,
    ContextAnswerer,
    ask_user_result,
)
from pydantic_ai_harness.ask_user._toolset import (
    OWNER_METADATA_KEY,
    QUESTIONS_METADATA_KEY,
    REQUEST_ID_METADATA_KEY,
)
from pydantic_ai_harness.ask_user._types import TOOL_NAME, AnyAnswerer, TokenAnswerer, rebuild_request
from pydantic_ai_harness.step_persistence._helpers import ensure_private_file
from pydantic_ai_pax.plugins.compatibility import parts
from pydantic_ai_pax.runtime.auxiliary_usage import is_lock_error
from pydantic_ai_pax.runtime.permissions import UNANSWERED, is_capability

DepsT = TypeVar('DepsT')

_REQUESTS_ADAPTER = TypeAdapter(DeferredToolRequests)
_MESSAGES_ADAPTER = TypeAdapter(list[ModelMessage], config=ConfigDict(ser_json_bytes='base64'))
_ASK_USER_RESPONSE_ADAPTER = TypeAdapter(AskUserResponse)
_UNANSWERED_CALL = 'No one could be asked to answer this call here.'


def _dump_json(adapter: TypeAdapter[Any], value: object) -> str:
    """Serialize `value` to JSON, falling back to escaped ASCII if lone surrogates are present."""
    try:
        return adapter.dump_json(value).decode()
    except PydanticSerializationError:
        return json.dumps(adapter.dump_python(value, mode='json'))


@dataclass(frozen=True, kw_only=True)
class PendingDeferred:
    """Saved pending deferred tool calls and the exact pause-time history for one run."""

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
            ensure_private_file(self.database)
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


async def _notify_deferred(
    combined: CombinedCapability[DepsT],
    ctx: RunContext[DepsT],
    event: AgentStreamEvent,
    emit: Callable[[AgentStreamEvent], Awaitable[None]] | None,
) -> None:
    if combined.listens_to(event):
        await combined.on_event(ctx, event=event)
    if emit is not None:
        await emit(event)


def _fail_closed_remaining(results: DeferredToolResults, remaining: DeferredToolRequests) -> None:
    for call in remaining.approvals:
        results.approvals[call.tool_call_id] = ToolDenied(UNANSWERED)
    for call in remaining.calls:
        results.calls[call.tool_call_id] = ToolFailed(_UNANSWERED_CALL)


async def resolve_pending_deferred(
    requests: DeferredToolRequests,
    capabilities: Sequence[AgentCapability[DepsT]],
    ctx: RunContext[DepsT],
    *,
    emit: Callable[[AgentStreamEvent], Awaitable[None]] | None = None,
) -> DeferredToolResults:
    """Resolve saved `requests` through `capabilities`' normal question and approval handlers.

    Answers `AskUser` questions directly via `AskUser.answerer` + `ask_user_result` (since `AskUser`'s
    capability hook calls `ctx.emit`, which requires a live agent event stream), then delegates remaining
    calls to `CombinedCapability.handle_deferred_tool_calls`. Any still-unanswered call fails closed
    (`ToolDenied` / `ToolFailed`) so an unapproved call never runs.
    """
    abstract = [capability for capability in capabilities if is_capability(capability)]
    combined = CombinedCapability(abstract)
    notify = partial(_notify_deferred, combined, ctx, emit=emit)
    await notify(DeferredToolRequestsEvent(requests))
    results = DeferredToolResults()
    remaining: DeferredToolRequests | None = requests

    if remaining.calls:
        answered_questions = await _answer_questions(remaining, abstract, ctx, notify=notify)
        if answered_questions.calls:
            results.update(answered_questions)
            remaining = remaining.remaining(answered_questions)

    if remaining is not None:
        handled = await combined.handle_deferred_tool_calls(ctx, requests=remaining)
        if handled is not None:
            results.update(handled)
            remaining = remaining.remaining(handled)

    if remaining is not None:
        _fail_closed_remaining(results, remaining)

    await notify(DeferredToolResultsEvent(results))
    return results


async def _answer_questions(
    requests: DeferredToolRequests,
    capabilities: Sequence[AbstractCapability[DepsT]],
    ctx: RunContext[DepsT],
    *,
    notify: Callable[[AgentStreamEvent], Awaitable[None]],
) -> DeferredToolResults:
    """Answer pending `ask_user_question` calls through matching `AskUser` capabilities."""
    ask_users = [
        leaf
        for capability in capabilities
        for leaf in parts(capability)
        if isinstance(leaf, AskUser) and leaf.answerer is not None
    ]
    if not ask_users:
        return DeferredToolResults()
    calls: dict[str, object] = {}
    for call in requests.calls:
        if requests.kind(call.tool_call_id) != 'question':
            continue
        meta = requests.metadata.get(call.tool_call_id, {})
        owner = next(
            (cap for cap in ask_users if OWNER_METADATA_KEY in meta and meta[OWNER_METADATA_KEY] == cap.id), None
        )
        if owner is not None:
            calls[call.tool_call_id] = await _answer_question(owner, call, meta, ctx, notify=notify)
    return DeferredToolResults(calls=calls)


async def _answer_question(
    owner: AskUser[DepsT],
    call: ToolCallPart,
    meta: Mapping[str, object],
    ctx: RunContext[DepsT],
    *,
    notify: Callable[[AgentStreamEvent], Awaitable[None]],
) -> object:
    request = rebuild_request(
        call, questions=meta.get(QUESTIONS_METADATA_KEY), request_id=meta.get(REQUEST_ID_METADATA_KEY)
    )
    await notify(AskUserRequestedEvent(request=request))
    call_ctx = replace(ctx, tool_name=call.tool_name, tool_call_id=call.tool_call_id)
    try:
        payload = await wait_for_external_event(
            TOOL_NAME,
            ask=partial(_invoke_answerer, owner, call_ctx, request),
            timeout=None if owner.timeout is None else timedelta(seconds=owner.timeout),
        )
        response = _ASK_USER_RESPONSE_ADAPTER.validate_python(payload)
    except ExternalEventError:
        await notify(
            AskUserAnsweredEvent(request_id=request.id, response=AskUserResponse(cancelled=True), timed_out=True)
        )
        return TIMED_OUT
    except Exception as error:
        await notify(AskUserAnsweredEvent(request_id=request.id, response=AskUserResponse(cancelled=True), failed=True))
        if isinstance(error, ModelRetry):
            return error
        if isinstance(error, ValidationError):
            raise UserError(
                f'The answer sent for question {request.id!r} is not an `AskUserResponse`: {error}'
            ) from error
        raise
    await notify(AskUserAnsweredEvent(request_id=request.id, response=response))
    return ask_user_result(request, response)


async def _invoke_answerer(
    owner: AskUser[DepsT], ctx: RunContext[DepsT], request: AskUserRequest, token: str
) -> JsonValue:
    """Invoke `owner.answerer` using the same signature dispatch as `AskUser`."""
    answerer = owner.answerer
    assert answerer is not None
    response: AskUserResponse | None
    if _takes_token(answerer):
        response = await answerer(ctx, request, token)
    elif _takes_context(answerer):
        response = await answerer(ctx, request)
    else:
        response = await answerer(request)
    return None if response is None else _ASK_USER_RESPONSE_ADAPTER.dump_python(response, mode='json')


def _takes_token(answerer: AnyAnswerer[DepsT]) -> TypeIs[TokenAnswerer[DepsT]]:
    try:
        parameters = tuple(inspect.signature(answerer).parameters.values())
    except ValueError:  # pragma: no cover
        return False
    positional = [
        p for p in parameters if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 3 and positional[2].default is inspect.Parameter.empty


def _takes_context(answerer: AnyAnswerer[DepsT]) -> TypeIs[ContextAnswerer[DepsT]]:
    return takes_context(answerer) is True
