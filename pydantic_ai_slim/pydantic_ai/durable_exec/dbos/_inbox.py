"""Fold external messages into a running DBOS workflow with an atomic closing-flag handshake.

Each `Inbox()` run opens a dedicated per-run DBOS notification topic and publishes its lifecycle
state via `DBOS.set_event_async`. Before exiting, the run publishes `phase='closing'` prior to its
final `DBOS.recv_async` check; `send_to_run` commits `DBOS.send_async` prior to re-reading the
state. Because each side writes before reading the other's write:

- If `send_to_run` reads `phase='open'`, its message was committed before `closing` and is
  guaranteed to be read before the run exits (`'accepted'` immediately, with zero waiting during
  LLM calls).
- If `send_to_run` reads `phase='closing'`, it waits only for the workflow's closing verdict
  (`'reopened'` -> `'accepted'`, or `'closed'` -> `'accepted'` iff `message_id` is in the recorded
  accepted IDs, else `'not_running'`).
- Rejected messages stay isolated on the finished run's per-run topic and never leak into a later
  run in the same workflow.
"""

from __future__ import annotations

import json
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from dbos import DBOS, DBOSClient, WorkflowSerializationFormat
from dbos._error import DBOSNonExistentWorkflowError
from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config
from typing_extensions import TypedDict

from pydantic_ai._inbox import InboxMessage, InboxTransport, SendToRunStatus
from pydantic_ai.exceptions import UserError

__all__ = (
    'DBOSInboxTransport',
    'SendToRunStatus',
    'send_to_run',
)

_TOPIC_PREFIX = 'pydantic_ai__inbox'
"""Base DBOS notification topic for per-run inbox delivery."""
_STATE_PREFIX = 'pydantic_ai__inbox_state'
"""DBOS workflow event key recording the active inbox phase (`open`, `closing`, `closed`)."""
_VERDICT_PREFIX = 'pydantic_ai__inbox_verdict'
"""DBOS workflow event key recording the outcome of each close attempt."""
_CLOSED_PREFIX = 'pydantic_ai__inbox_closed'
"""DBOS workflow event key recording the final accepted IDs for a completed run."""

_TERMINAL_STATUSES: frozenset[str] = frozenset({'SUCCESS', 'ERROR', 'CANCELLED', 'MAX_RECOVERY_ATTEMPTS_EXCEEDED'})
_VERDICT_POLL_INTERVAL_SECONDS = 0.2


@with_config(ConfigDict(extra='forbid'))
class _InboxPayload(TypedDict):
    """Portable JSON payload sent by `send_to_run`."""

    id: str
    text: str


_payload_adapter: TypeAdapter[_InboxPayload] = TypeAdapter(_InboxPayload)


def _scope(address: str | None) -> str:
    return json.dumps(address, separators=(',', ':'))


def _state_key(address: str | None) -> str:
    return f'{_STATE_PREFIX}:{_scope(address)}'


def _run_topic(workflow_id: str, run_id: str, address: str | None, generation: int = 0) -> str:
    return f'{_TOPIC_PREFIX}:{_scope(address)}:{workflow_id}:{run_id}:{generation}'


def _verdict_key(run_id: str, address: str | None, seq: int) -> str:
    return f'{_VERDICT_PREFIX}:{_scope(address)}:{run_id}:{seq}'


def _closed_key(run_id: str, address: str | None) -> str:
    return f'{_CLOSED_PREFIX}:{_scope(address)}:{run_id}'


@dataclass
class _DBOSRunState:
    workflow_id: str
    run_id: str
    address: str | None
    topic: str
    state_key: str
    closed_key: str
    close_seq: int = 0
    closed: bool = False
    accepted_ids: list[str] = field(default_factory=list[str])
    accepted_set: set[str] = field(default_factory=set[str])


class DBOSInboxTransport(InboxTransport):
    """Native DBOS transport for [`Inbox`][pydantic_ai.capabilities.Inbox]."""

    def __init__(self) -> None:
        self._runs: dict[tuple[str, str, str | None], _DBOSRunState] = {}

    def _get_run(self, run_id: str, address: str | None) -> _DBOSRunState | None:
        workflow_id = DBOS.workflow_id
        if workflow_id is None:
            return None
        return self._runs.get((workflow_id, run_id, address))

    def _pop_run(self, run_id: str, address: str | None) -> None:
        workflow_id = DBOS.workflow_id
        if workflow_id is not None:
            self._runs.pop((workflow_id, run_id, address), None)

    async def open_run(self, run_id: str, *, address: str | None) -> None:
        workflow_id = DBOS.workflow_id
        assert workflow_id is not None
        state_key = _state_key(address)
        for existing in self._runs.values():
            if existing.workflow_id == workflow_id and existing.state_key == state_key:
                raise UserError(
                    'Another active `Inbox` run in this DBOS workflow already uses the same address; '
                    'pass distinct `address=` values for nested runs.'
                )
        topic = _run_topic(workflow_id, run_id, address)
        run = _DBOSRunState(
            workflow_id=workflow_id,
            run_id=run_id,
            address=address,
            topic=topic,
            state_key=state_key,
            closed_key=_closed_key(run_id, address),
        )
        self._runs[(workflow_id, run_id, address)] = run
        await DBOS.set_event_async(
            state_key,
            {'phase': 'open', 'run_id': run_id, 'topic': topic},
        )

    async def _recv_batch(self, run: _DBOSRunState, *, max_messages: int | None) -> list[InboxMessage]:
        messages: list[InboxMessage] = []
        # Bound malformed-payload skips during mid-run reads so stray payloads cannot stall a turn.
        # When draining to close (`max_messages is None`), drain until empty so valid messages behind
        # malformed payloads are never stranded after closing.
        max_malformed = 16
        malformed = 0
        while max_messages is None or (len(messages) < max_messages and malformed <= max_malformed):
            raw: object = await DBOS.recv_async(run.topic, timeout_seconds=0)
            if raw is None:
                break
            try:
                payload = _payload_adapter.validate_python(raw)
                message = InboxMessage(id=payload['id'], content=payload['text'])
            except (ValidationError, UserError):
                malformed += 1
                warnings.warn(
                    'Ignoring malformed DBOS inbox payload not sent by `pydantic_ai.durable_exec.dbos.send_to_run`.',
                    UserWarning,
                    stacklevel=2,
                )
                continue
            if message.id not in run.accepted_set:
                run.accepted_set.add(message.id)
                run.accepted_ids.append(message.id)
                messages.append(message)
        return messages

    async def read(
        self,
        run_id: str,
        *,
        address: str | None,
        max_messages: int,
        at_end: bool,
    ) -> Sequence[InboxMessage]:
        run = self._get_run(run_id, address)
        if run is None or run.closed:
            return ()
        return await self._recv_batch(run, max_messages=max_messages)

    async def close_if_empty(self, run_id: str, *, address: str | None) -> Sequence[InboxMessage]:
        run = self._get_run(run_id, address)
        if run is None or run.closed:
            return ()
        run.close_seq += 1
        seq = run.close_seq
        await DBOS.set_event_async(
            run.state_key,
            {'phase': 'closing', 'run_id': run_id, 'topic': run.topic, 'n': seq},
        )
        leftovers = await self._recv_batch(run, max_messages=None)
        verdict_key = _verdict_key(run_id, run.address, seq)
        if leftovers:
            await DBOS.set_event_async(
                run.state_key,
                {'phase': 'open', 'run_id': run_id, 'topic': run.topic},
            )
            await DBOS.set_event_async(verdict_key, {'status': 'reopened'})
            return leftovers
        ids = list(run.accepted_ids)
        await DBOS.set_event_async(verdict_key, {'status': 'closed', 'ids': ids})
        await DBOS.set_event_async(run.closed_key, ids)
        await DBOS.set_event_async(
            run.state_key,
            {'phase': 'closed', 'run_id': run_id, 'ids': ids},
        )
        run.closed = True
        return ()

    async def reopen_run(self, run_id: str, *, address: str | None) -> None:
        run = self._get_run(run_id, address)
        if run is None or not run.closed:
            return
        # Rotate to a fresh generation topic so any message rejected after the previous close stays stranded
        # on the closed generation's topic and is never delivered after reopening.
        run.topic = _run_topic(run.workflow_id, run.run_id, run.address, generation=run.close_seq)
        run.closed = False
        await DBOS.set_event_async(
            run.state_key,
            {'phase': 'open', 'run_id': run_id, 'topic': run.topic},
        )

    async def drain_on_pause(self, run_id: str, *, address: str | None) -> Sequence[InboxMessage]:
        run = self._get_run(run_id, address)
        if run is None:
            return ()
        if run.closed:
            self._pop_run(run_id, address)
            return ()
        run.close_seq += 1
        seq = run.close_seq
        await DBOS.set_event_async(
            run.state_key,
            {'phase': 'closing', 'run_id': run_id, 'topic': run.topic, 'n': seq},
        )
        leftovers = await self._recv_batch(run, max_messages=None)
        ids = list(run.accepted_ids)
        await DBOS.set_event_async(_verdict_key(run_id, run.address, seq), {'status': 'closed', 'ids': ids})
        await DBOS.set_event_async(run.closed_key, ids)
        await DBOS.set_event_async(
            run.state_key,
            {'phase': 'closed', 'run_id': run_id, 'ids': ids},
        )
        self._pop_run(run_id, address)
        return leftovers

    def abort_run(self, run_id: str, *, address: str | None) -> None:
        self._pop_run(run_id, address)


def _as_event_dict(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return cast(dict[str, Any], value)
    return None


async def _get_event(workflow_id: str, key: str, timeout_seconds: float, *, client: DBOSClient | None) -> Any:
    if client is None:
        return await DBOS.get_event_async(workflow_id, key, timeout_seconds)
    return await client.get_event_async(workflow_id, key, timeout_seconds)


async def _get_workflow_status(workflow_id: str, *, client: DBOSClient | None) -> str:
    if client is None:
        status = await DBOS.get_workflow_status_async(workflow_id)
        if status is None:
            raise DBOSNonExistentWorkflowError('target', workflow_id)
        return str(status.status)
    handle: Any = await client.retrieve_workflow_async(workflow_id)
    status = await handle.get_status()
    return str(status.status)


async def _wait_for_verdict(
    workflow_id: str,
    verdict_key: str,
    *,
    timeout_seconds: float,
    client: DBOSClient | None,
) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout_seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f'Timed out waiting for DBOS workflow {workflow_id!r} inbox close verdict; '
                'retrying with the same `message_id` is safe.'
            )
        poll = min(remaining, _VERDICT_POLL_INTERVAL_SECONDS)
        verdict = _as_event_dict(await _get_event(workflow_id, verdict_key, poll, client=client))
        if verdict is not None:
            return verdict
        wf_status = await _get_workflow_status(workflow_id, client=client)
        if wf_status in _TERMINAL_STATUSES:
            # Re-check once after seeing terminal status in case the verdict committed right before completion.
            return _as_event_dict(await _get_event(workflow_id, verdict_key, 0, client=client))


def _status_from_closed_ids(message_id: str, ids: object) -> Literal['accepted', 'not_running']:
    if isinstance(ids, list) and message_id in ids:
        return 'accepted'
    return 'not_running'


async def _resolve_after_send(
    workflow_id: str,
    *,
    message_id: str,
    address: str | None,
    sent_run_id: str,
    topic: str,
    state_key: str,
    timeout_seconds: float,
    client: DBOSClient | None,
) -> SendToRunStatus:
    now = _as_event_dict(await _get_event(workflow_id, state_key, 0, client=client))
    if now is None:  # pragma: no cover
        return 'not_running'
    phase = now.get('phase')
    if now.get('run_id') == sent_run_id and phase == 'closed':
        return _status_from_closed_ids(message_id, now.get('ids'))
    if now.get('run_id') != sent_run_id or now.get('topic') != topic:
        closed_ids = await _get_event(workflow_id, _closed_key(sent_run_id, address), 0, client=client)
        return _status_from_closed_ids(message_id, closed_ids)
    if phase == 'open':
        return 'accepted'

    verdict_key = _verdict_key(sent_run_id, address, int(now['n']))
    verdict = await _wait_for_verdict(workflow_id, verdict_key, timeout_seconds=timeout_seconds, client=client)
    if verdict is None:
        return 'not_running'
    if verdict.get('status') == 'reopened':
        return 'accepted'
    return _status_from_closed_ids(message_id, verdict.get('ids'))


async def send_to_run(
    workflow_id: str,
    text: str,
    *,
    message_id: str,
    address: str | None = None,
    client: DBOSClient | None = None,
    timeout_seconds: float = 30.0,
) -> SendToRunStatus:
    """Send a message to an active agent run inside a DBOS workflow.

    The target agent must be configured with [`DBOSDurability`][pydantic_ai.durable_exec.dbos.DBOSDurability]
    and [`Inbox`][pydantic_ai.capabilities.Inbox].

    Uses a closing-flag handshake over DBOS events and per-run notification topics so the caller
    learns whether an active run accepted the message (`'accepted'`) or no matching run is currently
    accepting messages (`'not_running'`). Sends during normal execution return `'accepted'`
    immediately without waiting for in-flight model requests or tools; only a send racing with the
    run's end-of-run close waits briefly for the workflow's close verdict. If the run pauses on
    `DeferredToolRequests`, accepted messages are recorded in the paused history; if the run pauses
    on `PendingModelResponse`, exits a finalized `run_stream()`, or terminates with an error,
    buffered messages remain on the closed `AgentRun.pending_messages` (readable via `agent.iter()`,
    not via `agent.run()` or `run_stream()`), so use a custom `InboxSource` if you need
    application-level recovery across those exits.

    Args:
        workflow_id: ID of the DBOS workflow running the agent.
        text: Message text to fold into the active run.
        message_id: Caller-chosen non-empty identifier deduplicated within the target run and passed
            as `enqueue_id`.
        address: Optional address matching `Inbox(address=...)`. Omit when `Inbox()` has no custom
            `address`.
        client: Optional `DBOSClient` when sending from a process that did not launch DBOS.
        timeout_seconds: Maximum time to wait if the workflow is mid-close when this call lands.

    Returns:
        `'accepted'` if accepted by an active run, or `'not_running'` if no matching run is active.

    Raises:
        UserError: If `message_id` or `text` is empty, or `timeout_seconds` is not positive.
        DBOSNonExistentWorkflowError: If no workflow exists with `workflow_id`.
        TimeoutError: If the workflow does not publish a close verdict before `timeout_seconds`
            (retrying with the same `message_id` is safe).
    """
    if not message_id:
        raise UserError('`message_id` must be a non-empty string.')
    if not text:
        raise UserError('`text` must be a non-empty string.')
    if timeout_seconds <= 0:
        raise UserError('`timeout_seconds` must be positive.')

    wf_status = await _get_workflow_status(workflow_id, client=client)
    state_key = _state_key(address)
    state = _as_event_dict(await _get_event(workflow_id, state_key, 0, client=client))
    if state is None:
        return 'not_running'

    if state.get('phase') == 'closed':
        return _status_from_closed_ids(message_id, state.get('ids'))

    if wf_status in _TERMINAL_STATUSES:
        # Workflow ended while state was not yet 'closed' (for example, failed or cancelled mid-run).
        closed_ids = await _get_event(workflow_id, _closed_key(str(state['run_id']), address), 0, client=client)
        return _status_from_closed_ids(message_id, closed_ids)

    sent_run_id = str(state['run_id'])
    topic = str(state['topic'])
    payload: _InboxPayload = {'id': message_id, 'text': text}
    key = json.dumps([topic, message_id], separators=(',', ':'))
    portable = WorkflowSerializationFormat.PORTABLE
    if client is None:
        await DBOS.send_async(workflow_id, payload, topic, idempotency_key=key, serialization_type=portable)
    else:
        await client.send_async(workflow_id, payload, topic, idempotency_key=key, serialization_type=portable)

    return await _resolve_after_send(
        workflow_id,
        message_id=message_id,
        address=address,
        sent_run_id=sent_run_id,
        topic=topic,
        state_key=state_key,
        timeout_seconds=timeout_seconds,
        client=client,
    )
