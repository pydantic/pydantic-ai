"""Fold external messages into a running Temporal workflow via a run-scoped Workflow Update.

Each `IncomingMessages()` run registers itself with a per-workflow Update handler installed lazily on
first use. Because the Update handler is synchronous and `read()` / `close_run()` run without an
`await` between checking an empty buffer and closing acceptance, every `send_to_run()` call either
returns `'accepted'` (buffered into workflow history for the active run) or `'not_running'`, with
zero extra history events when no messages arrive.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

from temporalio import workflow
from temporalio.client import Client, WorkflowExecutionStatus, WorkflowUpdateFailedError
from temporalio.exceptions import ApplicationError
from temporalio.service import RPCError, RPCStatusCode

from pydantic_ai._incoming_messages import IncomingMessage, IncomingMessageTransport
from pydantic_ai.exceptions import UserError

__all__ = (
    'SendToRunStatus',
    'TemporalIncomingMessageTransport',
    'send_to_run',
)

SendToRunStatus = Literal['accepted', 'not_running']
"""Outcome of [`send_to_run`][pydantic_ai.durable_exec.temporal.send_to_run]: buffered for an active run, or no matching run is currently accepting messages."""

_UPDATE_NAME = 'pydantic_ai__incoming_message'
"""The Temporal Update name `send_to_run` invokes on workflows running an agent with `IncomingMessages()`."""


@dataclass
class _IncomingMessageUpdate:
    """Payload sent by `send_to_run` to the workflow's Update handler."""

    text: str
    message_id: str
    address: str | None = None


class _IncomingReceiver:
    """Workflow-scoped Update handler routing incoming messages to active `IncomingMessages()` runs."""

    def __init__(self) -> None:
        self.active_runs: dict[str, list[IncomingMessage]] = {}
        """Buffers of accepted messages awaiting drain, keyed by `run_id`."""
        self.by_address: dict[str, str] = {}
        """Custom `address -> run_id` index for runs configured with `IncomingMessages(address=...)`."""
        self.seen_ids: set[tuple[str, str]] = set()
        """Workflow-wide deduplication set of `(address_scope, message_id)` so retries never leak across sequential runs or consume buffer slots."""

    def open(self, run_id: str, *, address: str | None) -> None:
        if run_id in self.active_runs or run_id in self.by_address:
            raise UserError(f'An active `IncomingMessages` run already uses identifier {run_id!r}.')
        if address is not None:
            if address in self.by_address or (address in self.active_runs and address != run_id):
                raise UserError(
                    f'Another active `IncomingMessages` run in this workflow already uses address {address!r}.'
                )
            self.by_address[address] = run_id
        self.active_runs[run_id] = []

    def close(self, run_id: str, *, address: str | None) -> None:
        self.active_runs.pop(run_id, None)
        if address is not None and self.by_address.get(address) == run_id:
            del self.by_address[address]

    def drain(self, run_id: str, *, max_messages: int | None) -> list[IncomingMessage]:
        buf = self.active_runs.get(run_id)
        if not buf:
            return []
        if max_messages is None:
            batch = list(buf)
            buf.clear()
            return batch
        batch = buf[:max_messages]
        del buf[:max_messages]
        return batch

    def __call__(self, update: _IncomingMessageUpdate) -> SendToRunStatus:
        if update.address is not None:
            run_id = self.by_address.get(update.address)
            if run_id is None and update.address in self.active_runs:
                run_id = update.address
            if run_id is None:
                return 'not_running'
        else:
            if not self.active_runs:
                return 'not_running'
            if len(self.active_runs) > 1:
                raise ApplicationError(
                    'Multiple `IncomingMessages` runs are active in this workflow; pass `address=` to target one.',
                    non_retryable=True,
                )
            run_id = next(iter(self.active_runs))
        dedup_key = (update.address or '', update.message_id)
        if dedup_key not in self.seen_ids:
            message = IncomingMessage(id=update.message_id, content=update.text)
            self.seen_ids.add(dedup_key)
            self.active_runs[run_id].append(message)
        return 'accepted'

    @classmethod
    def for_current_workflow(cls) -> _IncomingReceiver:
        handler: object = workflow.get_update_handler(_UPDATE_NAME)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        if isinstance(handler, cls):
            return handler
        receiver = cls()
        workflow.set_update_handler(_UPDATE_NAME, receiver)  # pyright: ignore[reportUnknownMemberType]
        return receiver


class TemporalIncomingMessageTransport(IncomingMessageTransport):
    """Native Temporal transport for [`IncomingMessages`][pydantic_ai.capabilities.IncomingMessages]."""

    def open_run(self, run_id: str, *, address: str | None) -> None:
        _IncomingReceiver.for_current_workflow().open(run_id, address=address)

    async def read(
        self,
        run_id: str,
        *,
        address: str | None,
        max_messages: int,
        at_end: bool,
    ) -> Sequence[IncomingMessage]:
        return _IncomingReceiver.for_current_workflow().drain(run_id, max_messages=max_messages)

    def drain_on_pause(self, run_id: str, *, address: str | None) -> Sequence[IncomingMessage]:
        receiver = _IncomingReceiver.for_current_workflow()
        leftovers = receiver.drain(run_id, max_messages=None)
        receiver.close(run_id, address=address)
        return leftovers

    def close_if_empty(self, run_id: str, *, address: str | None) -> Sequence[IncomingMessage]:
        receiver = _IncomingReceiver.for_current_workflow()
        leftovers = receiver.drain(run_id, max_messages=None)
        if leftovers:
            return leftovers
        receiver.close(run_id, address=address)
        return ()


def _is_unregistered_update_error(error: WorkflowUpdateFailedError) -> bool:
    cause = error.__cause__
    return isinstance(cause, ApplicationError) and _UPDATE_NAME in str(cause) and 'not found' in str(cause).lower()


async def send_to_run(
    client: Client,
    workflow_id: str,
    text: str,
    *,
    message_id: str,
    address: str | None = None,
) -> SendToRunStatus:
    """Send an incoming message to an active agent run inside a Temporal workflow.

    The target agent must be configured with [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability]
    and [`IncomingMessages`][pydantic_ai.capabilities.IncomingMessages].

    Uses a Temporal Workflow Update so the caller learns immediately whether an active run accepted
    the message into its buffer (`'accepted'`) or no matching run is currently accepting messages
    (`'not_running'`, including when the run or workflow has already completed or has not yet entered
    `IncomingMessages`). `'accepted'` guarantees the message was buffered in workflow history; if the
    run pauses on `DeferredToolRequests`, accepted messages are recorded in the paused history, and
    on `PendingModelResponse` or finalized `run_stream()` exits they remain in the run's pending
    messages. It does not guarantee the model finished processing if the workflow fails or is cancelled.

    Args:
        client: Temporal client connected to the workflow's namespace.
        workflow_id: ID of the Temporal workflow running the agent.
        text: Message text to fold into the active run.
        message_id: Caller-chosen non-empty identifier deduplicated across the workflow and passed as
            `enqueue_id`.
        address: Optional target run address (matching `IncomingMessages(address=...)` or the run's
            `run_id`). When omitted, targets the workflow's single active `IncomingMessages` run.

    Returns:
        `'accepted'` if buffered for an active run, or `'not_running'` if no matching run is active.

    Raises:
        UserError: If `message_id` or `text` is empty.
        RPCError: If no workflow exists with `workflow_id` or a transport error occurs.
        WorkflowUpdateFailedError: If multiple runs are active in the workflow and `address` was omitted.
    """
    if not message_id:
        raise UserError('`message_id` must be a non-empty string.')
    if not text:
        raise UserError('`text` must be a non-empty string.')
    handle = client.get_workflow_handle(workflow_id)
    try:
        result = await handle.execute_update(  # pyright: ignore[reportUnknownMemberType]
            _UPDATE_NAME,
            _IncomingMessageUpdate(text=text, message_id=message_id, address=address),
        )
    except RPCError as error:
        if error.status == RPCStatusCode.NOT_FOUND:
            try:
                description = await handle.describe()
            except RPCError:
                raise error from None
            if description.status != WorkflowExecutionStatus.RUNNING:
                return 'not_running'
        raise  # pragma: no cover
    except WorkflowUpdateFailedError as error:
        if _is_unregistered_update_error(error):
            return 'not_running'
        raise
    return cast(SendToRunStatus, result)
