"""Auto-injected capability that drains the pending message queue at appropriate times."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic_ai._agent_graph import ModelRequestNode, mark_deferred_pause
from pydantic_ai._appended_messages import append_to_history
from pydantic_ai._enqueue import (
    PendingMessage,
    deliver_asap_messages,
    resumes_suspended_response,
    run_queue,
    stamped_messages,
)
from pydantic_ai.capabilities.abstract import AbstractCapability, CapabilityOrdering
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import EnqueuedMessagesEvent, ModelRequest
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

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost')

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None  # not spec-constructible (internal, auto-injected)

    def _realtime_uncalled_hooks(self) -> tuple[str, ...]:
        # A realtime session drains the queue itself, at its own turn boundaries.
        # Measured against this class, so a subclass that adds its own hooks still warns.
        return self._realtime_uncalled_hooks_overriding(PendingMessageDrainCapability)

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
        run_queue(ctx).mark_request_started()
        if resumes_suspended_response(request_context):
            return request_context
        return deliver_asap_messages(ctx, request_context)


def _record_undelivered(ctx: RunContext[Any], recorded: list[PendingMessage], *, pause: bool) -> None:
    """Append what was queued to the history of a run that pauses or ends with its output, undelivered.

    At a deferred-tool pause the content is marked as part of the pause, so resuming the history pauses again
    rather than sending it to the model. After a final output it's left unmarked: the next run continuing the
    history sends it to the model with that run's first request.
    """
    for pending in recorded:
        pending_messages = stamped_messages(
            pending, fallback_run_id=ctx.run_id, fallback_conversation_id=ctx.conversation_id
        )
        for message in pending_messages:
            assert isinstance(message, ModelRequest)  # `drain_at_pause` leaves a queued response queued.
            if pause:
                mark_deferred_pause(message)
        append_to_history(ctx, *pending_messages)
        ctx._emit_event(  # pyright: ignore[reportPrivateUsage]
            EnqueuedMessagesEvent(enqueue_id=pending.enqueue_id, messages=tuple(pending_messages))
        )


def mark_step_output(ctx: RunContext[Any], result: _agent_graph.AgentNode[Any, Any] | End[FinalResult[Any]]) -> None:
    """Mark what's queued as arrived during the step, if the step produced the run's output.

    Called when the step returns, before `after_node_run`: what a hook queues after this, such as by waiting for
    background work before the run ends, continues the run instead of carrying over to the next one.
    """
    if isinstance(result, End):
        run_queue(ctx).mark_output_produced()


def drain_pending_messages_at_end(
    ctx: RunContext[Any],
    result: _agent_graph.AgentNode[Any, Any] | End[FinalResult[Any]],
) -> _agent_graph.AgentNode[Any, Any] | End[FinalResult[Any]]:
    """Drain pending messages after all capability hooks if the agent would terminate.

    An output tool's validated result ends the run when the only content queued is `'asap'` content that arrived
    during its final step, with no capability load queued: that's recorded after the output, undelivered, so the
    next run continuing the history delivers it. Content a hook queues after the step, such as by waiting for
    background work, continues the run. A text output doesn't: a model that ends its turn with text while background work runs expects
    that work's result in the same run.
    Otherwise the run continues with the queued messages, `'asap'` first, then `'when_idle'`. Each priority is
    appended independently so the history keeps the priority split visible. On the wire,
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
    Emits one [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent] per drained
    [`enqueue`][pydantic_ai.tools.RunContext.enqueue] call, in enqueue order.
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
        run_queue(ctx).close()
        return result
    if isinstance(result.data.output, DeferredToolRequests):
        _record_undelivered(ctx, run_queue(ctx).drain_at_pause() or [], pause=True)
        return result

    # An output tool's validated result ends the run: `'asap'` content that arrived during its final step is
    # recorded after it, undelivered, and the next run continuing the history delivers it. Content that asks to be
    # delivered before the run ends (`'when_idle'`, `'asap'` held from an earlier request, or queued by a hook after
    # the step, such as one that waits for background work) still continues the run, and so does a queued
    # capability load or anything queued at a text output, which is how a model waits for background work.
    carried, continuing = run_queue(ctx).drain_at_output(carry_over=result.data.tool_name is not None)
    if continuing:
        return _redirect_with(ctx, continuing)
    _record_undelivered(ctx, carried, pause=False)
    return result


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
