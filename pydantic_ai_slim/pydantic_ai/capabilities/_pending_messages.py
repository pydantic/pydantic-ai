"""Auto-injected capability that drains the pending message queue at appropriate times."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic_ai._agent_graph import (
    ModelRequestNode,
    mark_deferred_pause,
    with_unload_withdrawals,
)
from pydantic_ai._appended_messages import append_to_history
from pydantic_ai._enqueue import (
    CapabilityLoadRecord,
    PendingMessage,
    PendingMessageQueue,
    all_already_held,
    deliver_asap_messages,
    resumes_suspended_response,
    run_queue,
    skip_already_held,
    stamped_messages,
)
from pydantic_ai._history_mirroring import keep_mirroring
from pydantic_ai._utils import now_utc
from pydantic_ai.capabilities.abstract import AbstractCapability, CapabilityOrdering
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import CapabilityLoadDeltaPart, EnqueuedMessagesEvent, ModelRequest, ToolAvailabilityDeltaPart
from pydantic_ai.output import PendingModelResponse
from pydantic_ai.tools import DeferredToolRequests, RunContext
from pydantic_graph import End

if TYPE_CHECKING:
    from pydantic_ai import _agent_graph
    from pydantic_ai.models import ModelRequestContext
    from pydantic_ai.result import FinalResult


class PendingMessageDrainCapability(AbstractCapability[Any]):
    """Drains the pending message queue at appropriate times.

    - `'asap'` messages drain at the earliest opportunity: into the next
      [`ModelRequest`][pydantic_ai.messages.ModelRequest] via `before_model_request`,
      or — if the agent would otherwise terminate — redirected through a new
      `ModelRequestNode` at the end of the run.
    - `'when_idle'` messages drain only when the agent would otherwise terminate
      and no `'asap'` messages remain, after any `'asap'` redirect.

    This capability is always auto-injected and placed outermost via
    [`CapabilityOrdering`][pydantic_ai.capabilities.abstract.CapabilityOrdering].
    Final draining happens at the graph-advancement seam after the full capability
    hook chain, so user ordering constraints cannot make the queue close before a
    hook has had a chance to redirect an apparent [`End`][pydantic_graph.End].
    """

    _telemetry_internal = True

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost')

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None  # not spec-constructible (internal, auto-injected)

    def _realtime_uncalled_hooks(self) -> tuple[str, ...]:
        # A realtime session drains the queue itself, at its own turn boundaries.
        # Measured against this class, so a subclass that adds its own hooks still warns.
        return self._realtime_uncalled_hooks_overriding(PendingMessageDrainCapability)

    @property
    def _has_process_history(self) -> bool:
        return True  # `_process_history_step` drains the queue ahead of every processor.

    async def _process_history_step(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Drain `'asap'` messages already queued, so every capability's `process_history` sees them.

        This capability is outermost, so its step runs first. Otherwise content a processor redacts or rewrites
        would reach the model, and the stored history, unprocessed, as it's delivered after the history pass.
        Content enqueued after this, by a processor, is drained in `before_model_request`.
        """
        if resumes_suspended_response(request_context):
            return request_context
        await run_queue(ctx).collect_incoming(ctx, at_end=False)
        previous = request_context.messages
        request_context = deliver_asap_messages(ctx, request_context)
        keep_mirroring(previous, request_context)
        return request_context

    async def before_model_request(
        self,
        ctx: RunContext[Any],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Drain `'asap'` messages into the upcoming model request.

        Each drained request is appended to both `request_context.messages` (so the model
        sees it this step) and `ctx.messages` (so it persists in the agent's message
        history). Stamps `timestamp`/`run_id`/`conversation_id` if the producer didn't —
        `ModelRequestNode.run()` only stamps `self.request` (the current node's request),
        and capabilities downstream of us might append more messages, so we can't rely on
        that fixup.

        Emits one [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent] per drained
        [`enqueue`][pydantic_ai.tools.RunContext.enqueue] call, in enqueue order, describing the
        messages exactly as delivered here. Not when the request resumes a suspended response, where the
        messages wait for the next request.
        """
        if resumes_suspended_response(request_context):
            return request_context
        return deliver_asap_messages(ctx, request_context)


def _record_at_pause(ctx: RunContext[Any], recorded: list[PendingMessage]) -> None:
    """Append what was queued to the history of a run pausing for deferred tools, marked as part of the pause.

    Resuming the history then pauses again rather than sending the recorded content to the model.
    """
    for pending in recorded:
        pending_messages = stamped_messages(
            pending, fallback_run_id=ctx.run_id, fallback_conversation_id=ctx.conversation_id
        )
        for message in pending_messages:
            assert isinstance(message, ModelRequest)  # `drain_at_pause` leaves a queued response queued.
            mark_deferred_pause(message)
        append_to_history(ctx, *pending_messages)
        ctx._emit_event(  # pyright: ignore[reportPrivateUsage]
            EnqueuedMessagesEvent(enqueue_id=pending.enqueue_id, messages=tuple(pending_messages))
        )


def _record_capability_unloads_at_end(
    ctx: RunContext[Any], records: list[CapabilityLoadRecord], *, pause: bool
) -> None:
    """Append the capability unloads queued during the step to the history of a run that ends, or pauses for deferred tools.

    A queued unload is otherwise lost with the closed queue, and a later or resumed run would call the capability's
    tools again, or load it again after a revocation. Recorded as the request that follows a model's would be, marked
    as part of the pause if `pause`, with the withdrawal of the instructions it takes out of scope. Queued loads
    aren't: they only reach history on the next model request, which an ended run never makes.
    """
    unloads = [
        record
        for record in records
        if (isinstance(record, CapabilityLoadDeltaPart) and record.unloaded)
        or (isinstance(record, ToolAvailabilityDeltaPart) and record.tools_removed)
    ]
    if not unloads:
        return
    request = ModelRequest(
        parts=with_unload_withdrawals(ctx.messages, unloads),
        run_id=ctx.run_id,
        conversation_id=ctx.conversation_id,
        timestamp=now_utc(),
    )
    if pause:
        mark_deferred_pause(request)
    append_to_history(ctx, request)


async def drain_pending_messages_at_end(
    ctx: RunContext[Any],
    result: _agent_graph.AgentNode[Any, Any] | End[FinalResult[Any]],
    *,
    can_continue: bool = True,
) -> _agent_graph.AgentNode[Any, Any] | End[FinalResult[Any]]:
    """Drain pending messages after all capability hooks if the agent would terminate.

    Drain `'asap'` messages first (anything that arrived after the most recent
    `before_model_request` and would otherwise be lost), then `'when_idle'` messages.
    Each priority is appended independently so the history keeps the priority split
    visible (matches pi-mono's separate steering / follow-up turns). On the wire,
    `_clean_message_history` re-merges adjacent requests with compatible instructions,
    so the model still sees one turn.

    The last resulting request becomes the redirect
    [`ModelRequestNode`][pydantic_ai._agent_graph.ModelRequestNode]'s request; any
    earlier ones are appended to `ctx.messages` so they appear in history before the
    redirect. A pause always ends the run: when it pauses for deferred tools, every resulting
    message is appended to `ctx.messages` instead, unless a queued message is a `ModelResponse` or an
    interrupted `ModelRequest`;
    then, and at a [`PendingModelResponse`][pydantic_ai.output.PendingModelResponse] pause, the
    messages stay queued, readable on [`AgentRun.pending_messages`][pydantic_ai.run.AgentRun.pending_messages].
    They stay queued too when the run can't continue (not `can_continue`), as when `run_stream()` already handed
    its output to the caller: they aren't delivered or recorded in history, and `run_stream()` doesn't expose them
    yet (#19683).
    Emits one [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent] per drained
    [`enqueue`][pydantic_ai.tools.RunContext.enqueue] call, in enqueue order.

    Content the history the run started from already holds (`skip_already_held`) doesn't continue the run. When that's
    all the final drain took, the run ends, unless it's a durable run recorded before that change
    (`SKIP_ALREADY_HELD_AT_END_PATCH`), which redirects with it as it did.
    """
    if not isinstance(result, End):
        return result

    # A pause hands control back to the caller and must stand: turning it into another model turn would
    # skip an approval or abandon a provider job. At a deferred-tool pause, queued requests are recorded
    # after the paused history, marked as part of the pause, so resuming it without `deferred_tool_results`
    # pauses again rather than closing the paused calls. A queued `ModelResponse` would read as the paused
    # response, and an interrupted request would close the paused calls, so then the messages stay queued,
    # as they do at a `PendingModelResponse` pause, whose history must end on the pending response.
    # Either way the queue is closed, so `enqueue` raises once the run has ended.
    if isinstance(result.data.output, PendingModelResponse):
        queue = run_queue(ctx)
        await queue.drain_incoming_on_pause(ctx)
        queue.close()
        return result
    if isinstance(result.data.output, DeferredToolRequests):
        queue = run_queue(ctx)
        await queue.drain_incoming_on_pause(ctx)
        recorded = skip_already_held(ctx, queue.drain_at_pause() or [])
        _record_capability_unloads_at_end(ctx, queue.pop_capability_loads(), pause=True)
        _record_at_pause(ctx, recorded)
        return result

    queue = run_queue(ctx)
    if not can_continue:
        # The redirect would never run, so the messages stay queued rather than being lost. The run ends.
        await queue.drain_incoming_on_pause(ctx)
        queue.close()
        _record_capability_unloads_at_end(ctx, queue.pop_capability_loads(), pause=False)
        return result

    # Pi-mono parity: drain `'asap'` first so anything that arrived during the
    # final step (e.g. a background task completing while the model produced
    # its final response) gets delivered before `'when_idle'` messages, and the
    # agent gets another turn rather than terminating with the message lost.
    return await _drain_end_loop(ctx, queue, result)


_MAX_EMPTY_END_DRAINS = 8
"""Cap consecutive duplicate-only or already-held end-of-run drains so a non-advancing source cannot spin forever."""


async def _drain_local_redirect(
    ctx: RunContext[Any],
    queue: PendingMessageQueue,
) -> tuple[bool, ModelRequestNode[Any, Any] | None]:
    """Drain locally queued messages without closing; return `(had_drained, redirect)`."""
    leftover_asap, when_idle = queue.drain_at_end(close_if_empty=False)
    drained = [*leftover_asap, *when_idle]
    if not drained:
        return False, None
    return True, await _resolve_end_redirect(ctx, drained, leftover_asap, when_idle)


async def _drain_end_loop(
    ctx: RunContext[Any],
    queue: PendingMessageQueue,
    result: End[FinalResult[Any]],
) -> ModelRequestNode[Any, Any] | End[FinalResult[Any]]:
    """Drain incoming and queued messages at run end, closing atomically once nothing continues the run."""
    empty_drains = 0
    while True:
        read_count = await queue.collect_incoming(ctx, at_end=True)
        # Drain locally queued items first (including `when_idle`) so async inbox transports like DBOS
        # are never closed while a local message is about to continue the run.
        had_local, redirect = await _drain_local_redirect(ctx, queue)
        if redirect is not None:
            return redirect
        if had_local or (read_count > 0 and empty_drains < _MAX_EMPTY_END_DRAINS):
            empty_drains += 1
            continue

        # Run async transport close handshakes (e.g. DBOS closing-flag barrier) before taking the queue lock.
        async_leftovers = await queue.close_incoming_if_empty_async(ctx)
        if async_leftovers > 0 and empty_drains < _MAX_EMPTY_END_DRAINS:
            empty_drains += 1
            continue

        leftover_asap, when_idle = queue.drain_at_end(
            close_if_empty=True,
            on_empty=lambda: queue.close_incoming_if_empty(ctx),
        )
        drained = [*leftover_asap, *when_idle]
        if not drained:
            # Such as from a tool the model called next to its output tool: the run ends, so it's recorded now.
            _record_capability_unloads_at_end(ctx, queue.pop_capability_loads(), pause=False)
            return result
        redirect = await _resolve_end_redirect(ctx, drained, leftover_asap, when_idle)
        if redirect is not None:
            await queue.reopen_incoming_async(ctx)
            return redirect
        empty_drains += 1  # pragma: no cover  # only if a late on_empty arrival is already held in starting history


async def _resolve_end_redirect(
    ctx: RunContext[Any],
    drained: list[PendingMessage],
    leftover_asap: list[PendingMessage],
    when_idle: list[PendingMessage],
) -> ModelRequestNode[Any, Any] | None:
    """Return a redirect node for `drained`, or `None` when every item was already held in starting history."""
    if all_already_held(ctx, drained):
        from pydantic_ai.durable_exec._base import SKIP_ALREADY_HELD_AT_END_PATCH
        from pydantic_ai.durable_exec._patches import replay_patched

        if not await replay_patched(ctx, SKIP_ALREADY_HELD_AT_END_PATCH):
            # A durable run recorded before this skip redirected with it, so its next recorded unit is that request.
            return _redirect_with(ctx, drained)
    kept = [*skip_already_held(ctx, leftover_asap), *skip_already_held(ctx, when_idle)]
    return _redirect_with(ctx, kept) if kept else None


def _redirect_with(ctx: RunContext[Any], drained: list[PendingMessage]) -> ModelRequestNode[Any, Any]:
    """Record the drained messages and give the run another model request with the last of them."""
    stamped = [
        (
            pending,
            stamped_messages(pending, fallback_run_id=ctx.run_id, fallback_conversation_id=ctx.conversation_id),
        )
        for pending in drained
    ]
    messages = [message for _, pending_messages in stamped for message in pending_messages]
    # `final` becomes the redirect node's request; `ModelRequestNode._prepare_request`
    # will re-stamp it during the graph lifecycle. `stamped_messages` already
    # stamped it, which is harmless (the lifecycle stamp overwrites). `from_content`
    # guarantees each `PendingMessage` ends in a `ModelRequest`, but a producer can
    # construct `PendingMessage` (or mutate `RunContext.pending_messages`) directly, so
    # we check rather than assert. Every message except `final` is appended to history
    # before the redirect.
    final = messages[-1]
    if not isinstance(final, ModelRequest):
        raise UserError(
            'Enqueued content must end with a `ModelRequest` so the agent has a request to respond to, '
            f'but the last queued message is a `{type(final).__name__}`.'
        )
    for pending, pending_messages in stamped:
        for message in pending_messages:
            if message is not final:
                append_to_history(ctx, message)
        ctx._emit_event(  # pyright: ignore[reportPrivateUsage]
            EnqueuedMessagesEvent(enqueue_id=pending.enqueue_id, messages=tuple(pending_messages))
        )
    return ModelRequestNode(request=final)
