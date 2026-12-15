"""Shared run-attached report delivery helpers for background sub-agents and shell jobs."""

from __future__ import annotations

from typing import TypeVar

from pydantic_ai import RunContext
from pydantic_ai._enqueue import PendingMessagePriority
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelRequestPart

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


def unregister_from_stack(stacks: dict[_KeyT, list[_ItemT]], key: _KeyT, item: _ItemT) -> None:
    """Remove `item`, by identity, from the stack under `key`, and the stack once it is empty."""
    stack = stacks[key]
    del stack[max(index for index, registered in enumerate(stack) if registered is item)]
    if not stack:
        del stacks[key]
