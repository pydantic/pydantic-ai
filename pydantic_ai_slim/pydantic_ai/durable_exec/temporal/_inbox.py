"""Fold external messages into a running Temporal workflow via a run-scoped Workflow Update.

Each `Inbox()` run registers itself with a per-workflow Update handler installed lazily on first
use. Because the Update handler is synchronous and `read()` / `close_if_empty_sync()` run without
an `await` between checking an empty buffer and closing acceptance, every `send_to_run()` call
either returns `'accepted'` (buffered into workflow history for the active run) or `'not_running'`,
with zero extra history events when no messages arrive.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from temporalio import workflow
from temporalio.client import Client, WorkflowExecutionStatus, WorkflowUpdateFailedError
from temporalio.exceptions import ApplicationError
from temporalio.service import RPCError, RPCStatusCode

from pydantic_ai._inbox import InboxMessage, InboxTransport, SendToRunStatus
from pydantic_ai.exceptions import UserError

__all__ = (
    'SendToRunStatus',
    'TemporalInboxTransport',
    'send_to_run',
)

_UPDATE_NAME = 'pydantic_ai__inbox'
"""The Temporal Update name `send_to_run` invokes on workflows running an agent with `Inbox()`."""


@dataclass
class _InboxUpdate:
    """Payload sent by `send_to_run` to the workflow's Update handler."""

    text: str
    message_id: str
    address: str | None = None


class _InboxReceiver:
    """Workflow-scoped Update handler routing inbox messages to active `Inbox()` runs."""

    def __init__(self) -> None:
        self.active_runs: dict[str, list[InboxMessage]] = {}
        """Buffers of accepted messages awaiting drain, keyed by `run_id`."""
        self.by_address: dict[str, str] = {}
        """Custom `address -> run_id` index for runs configured with `Inbox(address=...)`."""
        self.seen_ids: dict[str, set[str]] = {}
        """Per-run deduplication sets keyed by `run_id`, matching `enqueue_id` and DBOS semantics."""

    def open(self, run_id: str, *, address: str | None) -> None:
        if run_id in self.active_runs or run_id in self.by_address:
            raise UserError(f'An active `Inbox` run already uses identifier {run_id!r}.')
        if address is not None:
            if address in self.by_address or (address in self.active_runs and address != run_id):
                raise UserError(f'Another active `Inbox` run in this workflow already uses address {address!r}.')
            self.by_address[address] = run_id
        self.active_runs[run_id] = []
        self.seen_ids[run_id] = set()

    def close(self, run_id: str, *, address: str | None) -> None:
        self.active_runs.pop(run_id, None)
        self.seen_ids.pop(run_id, None)
        if address is not None and self.by_address.get(address) == run_id:
            del self.by_address[address]

    def drain(self, run_id: str, *, max_messages: int | None) -> list[InboxMessage]:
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

    def __call__(self, update: _InboxUpdate) -> SendToRunStatus:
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
                    'Multiple `Inbox` runs are active in this workflow; pass `address=` to target one.',
                    non_retryable=True,
                )
            run_id = next(iter(self.active_runs))
        run_seen = self.seen_ids[run_id]
        if update.message_id not in run_seen:
            message = InboxMessage(id=update.message_id, content=update.text)
            run_seen.add(update.message_id)
            self.active_runs[run_id].append(message)
        return 'accepted'

    @classmethod
    def for_current_workflow(cls) -> _InboxReceiver:
        handler: object = workflow.get_update_handler(_UPDATE_NAME)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        if isinstance(handler, cls):
            return handler
        receiver = cls()
        workflow.set_update_handler(_UPDATE_NAME, receiver)  # pyright: ignore[reportUnknownMemberType]
        return receiver


class TemporalInboxTransport(InboxTransport):
    """Native Temporal transport for [`Inbox`][pydantic_ai.capabilities.Inbox]."""

    async def open_run(self, run_id: str, *, address: str | None) -> None:
        _InboxReceiver.for_current_workflow().open(run_id, address=address)

    async def read(
        self,
        run_id: str,
        *,
        address: str | None,
        max_messages: int,
        at_end: bool,
    ) -> Sequence[InboxMessage]:
        return _InboxReceiver.for_current_workflow().drain(run_id, max_messages=max_messages)

    async def drain_on_pause(self, run_id: str, *, address: str | None) -> Sequence[InboxMessage]:
        receiver = _InboxReceiver.for_current_workflow()
        leftovers = receiver.drain(run_id, max_messages=None)
        receiver.close(run_id, address=address)
        return leftovers

    def abort_run(self, run_id: str, *, address: str | None) -> None:
        _InboxReceiver.for_current_workflow().close(run_id, address=address)

    def close_if_empty_sync(self, run_id: str, *, address: str | None) -> Sequence[InboxMessage]:
        receiver = _InboxReceiver.for_current_workflow()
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
    """Send a message to an active agent run inside a Temporal workflow.

    The target agent must be configured with [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability]
    and [`Inbox`][pydantic_ai.capabilities.Inbox].

    Uses a Temporal Workflow Update so the caller learns immediately whether an active run accepted
    the message into its buffer (`'accepted'`) or no matching run is currently accepting messages
    (`'not_running'`, including when the run or workflow has already completed or has not yet entered
    `Inbox`). `'accepted'` guarantees the message was buffered in workflow history for the active run;
    if the run pauses on `DeferredToolRequests`, accepted messages are recorded in the paused history.
    If the run pauses on `PendingModelResponse`, exits a finalized `run_stream()`, or terminates with
    an error, buffered messages remain on the closed `AgentRun.pending_messages` (readable via
    `agent.iter()`, not via `agent.run()` or `run_stream()`), so use a custom `InboxSource` if you
    need application-level recovery across those exits.

    Args:
        client: Temporal client connected to the workflow's namespace.
        workflow_id: ID of the Temporal workflow running the agent.
        text: Message text to fold into the active run.
        message_id: Caller-chosen non-empty identifier deduplicated within the target run and passed
            as `enqueue_id`.
        address: Optional target run address (matching `Inbox(address=...)` or the run's `run_id`).
            When omitted, targets the workflow's single active `Inbox` run.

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
            _InboxUpdate(text=text, message_id=message_id, address=address),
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
