"""Fold external messages into a running DBOS workflow via bounded zero-timeout `DBOS.recv_async`.

Each checkpoint drains up to `max_messages` queued DBOS messages in portable JSON format, stopping
as soon as `DBOS.recv_async(topic, timeout_seconds=0)` returns `None`. Because DBOS records every
`recv_async` call, replay reproduces the exact same batches at the exact same turns.

Note on late arrivals: `send_to_run` submits to DBOS's notifications table and returns `None`. A
message submitted after the run's final check may remain unread in DBOS's table. Applications that
need atomic handoff into a follow-up run (or UI inspection, cancellation, or tenant checks) should
pass an application-owned `IncomingMessages(source=...)` instead. When nesting multiple agents in
one DBOS workflow, give each agent a distinct `IncomingMessages(address=...)` so they do not share
the default topic.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence

from dbos import DBOS, DBOSClient, WorkflowSerializationFormat
from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config
from typing_extensions import TypedDict

from pydantic_ai._incoming_messages import IncomingMessage, IncomingMessageTransport
from pydantic_ai.exceptions import UserError

__all__ = (
    'DBOSIncomingMessageTransport',
    'send_to_run',
)

_TOPIC_PREFIX = 'pydantic_ai__incoming_message'
"""Base DBOS topic for incoming messages."""


@with_config(ConfigDict(extra='forbid'))
class _IncomingPayload(TypedDict):
    """Portable JSON payload sent by `send_to_run`."""

    id: str
    text: str


_payload_adapter: TypeAdapter[_IncomingPayload] = TypeAdapter(_IncomingPayload)


def _topic(address: str | None) -> str:
    return f'{_TOPIC_PREFIX}:{address}' if address is not None else _TOPIC_PREFIX


class DBOSIncomingMessageTransport(IncomingMessageTransport):
    """Native DBOS transport for [`IncomingMessages`][pydantic_ai.capabilities.IncomingMessages]."""

    async def read(
        self,
        run_id: str,
        *,
        address: str | None,
        max_messages: int,
        at_end: bool,
    ) -> Sequence[IncomingMessage]:
        topic = _topic(address)
        messages: list[IncomingMessage] = []
        # Bound malformed-payload skips so a flood of stray DBOS messages cannot loop indefinitely,
        # while ensuring malformed rows ahead of valid messages do not starve the `max_messages` budget.
        max_attempts = max_messages + 16
        attempts = 0
        while len(messages) < max_messages and attempts < max_attempts:
            attempts += 1
            raw: object = await DBOS.recv_async(topic, timeout_seconds=0)
            if raw is None:
                break
            try:
                payload = _payload_adapter.validate_python(raw)
                message = IncomingMessage(id=payload['id'], content=payload['text'])
            except (ValidationError, UserError):
                warnings.warn(
                    'Ignoring malformed DBOS incoming message payload not sent by '
                    '`pydantic_ai.durable_exec.dbos.send_to_run`.',
                    UserWarning,
                    stacklevel=2,
                )
                continue
            messages.append(message)
        return messages


async def send_to_run(
    workflow_id: str,
    text: str,
    *,
    message_id: str,
    address: str | None = None,
    client: DBOSClient | None = None,
) -> None:
    """Send an incoming message to an active agent run inside a DBOS workflow.

    The target agent must be configured with [`DBOSDurability`][pydantic_ai.durable_exec.dbos.DBOSDurability]
    and [`IncomingMessages`][pydantic_ai.capabilities.IncomingMessages].

    Messages are sent in DBOS's portable JSON format with an idempotency key derived unambiguously
    from `(topic, message_id)`, so retried sends with the same `message_id` are deduplicated both
    by DBOS and by the run's queue.

    This transport is best-effort with respect to run completion: returning `None` confirms DBOS
    accepted the notification, not that the workflow read it before exiting. For guaranteed handoff
    into a follow-up run, use a transactional [`IncomingMessageSource`][pydantic_ai.capabilities.IncomingMessageSource].
    When multiple agents run in one DBOS workflow, configure distinct `address=` values so they do
    not pull from the same default topic.

    Args:
        workflow_id: ID of the DBOS workflow running the agent.
        text: Message text to fold into the active run.
        message_id: Caller-chosen non-empty identifier used for idempotency and as `enqueue_id`.
        address: Optional address matching `IncomingMessages(address=...)`. Omit when `IncomingMessages()`
            has no custom `address`.
        client: Optional `DBOSClient` when sending from a process that did not launch DBOS.

    Raises:
        UserError: If `message_id` or `text` is empty.
        DBOSNonExistentWorkflowError: If no workflow exists with `workflow_id`.
    """
    if not message_id:
        raise UserError('`message_id` must be a non-empty string.')
    if not text:
        raise UserError('`text` must be a non-empty string.')
    topic = _topic(address)
    payload: _IncomingPayload = {'id': message_id, 'text': text}
    key = json.dumps([topic, message_id], separators=(',', ':'))
    portable = WorkflowSerializationFormat.PORTABLE
    if client is None:
        await DBOS.send_async(workflow_id, payload, topic, idempotency_key=key, serialization_type=portable)
    else:
        await client.send_async(workflow_id, payload, topic, idempotency_key=key, serialization_type=portable)
