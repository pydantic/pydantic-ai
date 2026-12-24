"""Shared run-attached report delivery helpers for background sub-agents and shell jobs."""

from __future__ import annotations

from typing import Any, TypeVar

from pydantic_ai import ModelRequestNode, RunContext
from pydantic_ai._agent_graph import AgentNode, SetFinalResult
from pydantic_ai._enqueue import PendingMessagePriority
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelRequestPart, ModelResponse

_KeyT = TypeVar('_KeyT')
_ItemT = TypeVar('_ItemT')


def enqueue_while_open(
    ctx: RunContext[object], part: ModelRequestPart, *, priority: PendingMessagePriority
) -> str | None:
    """Queue `part` on the run of `ctx`, or return `None` once that run takes no more messages.

    A run closes its queue when it reads its last queued messages, but its capabilities still receive until it
    returns. What it no longer takes stays with the owner, which queues it on the conversation's next run.
    """
    try:
        return ctx.enqueue(part, priority=priority)
    except UserError:
        # The only `UserError` a running agent's `enqueue` raises for a part: the run has ended.
        return None


def answers_request(node: AgentNode[Any]) -> bool:
    """Whether `node` completing means the model answered the request it sent, confirming what was delivered into it.

    An owner counts its queued content delivered only then, or when the run ends without failing: content recorded at a
    pause goes into a request no model answers in that run. A run that fails first leaves the content with its owner,
    which queues it on the next run. Content the history a run started from already holds
    ([`already_in_history`][pydantic_ai.messages.EnqueuedMessagesEvent.already_in_history]) is confirmed on arrival:
    the history a host retries from holds its copy.

    `ModelRequestNode` completes after every capability's `after_model_request` accepts the response. `SetFinalResult`
    covers `agent.run_stream()`, which skips `after_node_run` for its `ModelRequestNode` and runs `SetFinalResult` once
    the stream finishes.
    """
    return isinstance(node, (ModelRequestNode, SetFinalResult))


def position_in_response(ctx: RunContext[Any], tool_call_id: str | None) -> int:
    """The call's position among the tool calls of the response being executed, the last one in the history."""
    response = next((message for message in reversed(ctx.messages) if isinstance(message, ModelResponse)), None)
    call_ids = [part.tool_call_id for part in response.tool_calls] if response else []
    # A call the model didn't make, such as one a capability builds and runs itself, sorts after the step's own.
    return call_ids.index(tool_call_id) if tool_call_id in call_ids else len(call_ids)


def unregister_from_stack(stacks: dict[_KeyT, list[_ItemT]], key: _KeyT, item: _ItemT) -> None:
    """Remove `item`, by identity, from the stack under `key`, and the stack once it is empty."""
    stack = stacks[key]
    del stack[max(index for index, registered in enumerate(stack) if registered is item)]
    if not stack:
        del stacks[key]
