"""Shared run-attached report delivery helpers for background sub-agents and shell jobs."""

from __future__ import annotations

from typing import Any, TypeVar

from pydantic_ai import RunContext
from pydantic_ai._enqueue import PendingMessagePriority
from pydantic_ai.durable_exec._patches import replay_patched
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelRequestPart, ModelResponse

CALL_ORDER_PATCH = 'pydantic_ai_harness.call_order_delivery'
"""The durable replay patch for delivering background results and task reports in the order the model made the calls.

A run a durable engine recorded before that change delivered each one as soon as it finished, so its replay keeps
first-completion delivery: holding a result back would leave out a model request its history recorded.
`BackgroundTools` and `SubAgents` declare it, so a run that can hold one back on an engine that replays its code asks
it as it starts (see `delivers_in_call_order`).
"""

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


def position_in_response(ctx: RunContext[Any], tool_call_id: str | None) -> int:
    """The call's position among the tool calls of the response being executed, the last one in the history."""
    response = next((message for message in reversed(ctx.messages) if isinstance(message, ModelResponse)), None)
    call_ids = [part.tool_call_id for part in response.tool_calls] if response else []
    # A call the model didn't make, such as one a capability builds and runs itself, sorts after the step's own.
    return call_ids.index(tool_call_id) if tool_call_id in call_ids else len(call_ids)


async def delivers_in_call_order(ctx: RunContext[Any], *, can_hold: bool) -> bool:
    """Whether this run holds a finished result or report back until the calls the model made before it have finished.

    Not a run an engine that replays its code recorded before that change (see `CALL_ORDER_PATCH`). `can_hold` says
    whether the run can have more than one call running at once, so that one could be held back; it must give the same
    answer for the whole run, as the patch is asked as the run starts only when it's `True`. An engine that runs the
    code once, like Prefect, never asks: holding a result back changes no unit it recorded.
    """
    return not (can_hold and ctx.durability.replays_code) or await replay_patched(ctx, CALL_ORDER_PATCH)


def unregister_from_stack(stacks: dict[_KeyT, list[_ItemT]], key: _KeyT, item: _ItemT) -> None:
    """Remove `item`, by identity, from the stack under `key`, and the stack once it is empty."""
    stack = stacks[key]
    del stack[max(index for index, registered in enumerate(stack) if registered is item)]
    if not stack:
        del stacks[key]
