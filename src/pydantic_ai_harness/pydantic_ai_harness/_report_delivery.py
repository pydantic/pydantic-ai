"""Shared run-attached report delivery machinery for background sub-agents and shell jobs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

from pydantic_ai import RunContext
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelRequestPart

EnqueuePriority = Literal['asap', 'when_idle']

_KeyT = TypeVar('_KeyT')
_ItemT = TypeVar('_ItemT')
_ReceiverT = TypeVar('_ReceiverT')


def enqueue_while_open(ctx: RunContext[object], part: ModelRequestPart, *, priority: EnqueuePriority) -> str | None:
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


@dataclass(frozen=True, kw_only=True)
class _InFlight(Generic[_KeyT, _ItemT, _ReceiverT]):
    key: _KeyT
    item: _ItemT
    receiver: _ReceiverT


class DeliveryTracker(Generic[_KeyT, _ItemT, _ReceiverT]):
    """Track active run receivers and in-flight enqueued items keyed by conversation/parent."""

    def __init__(self) -> None:
        self._receivers: dict[_KeyT, list[_ReceiverT]] = {}
        self._in_flight: dict[str, _InFlight[_KeyT, _ItemT, _ReceiverT]] = {}

    def register(self, key: _KeyT, receiver: _ReceiverT) -> None:
        """Push `receiver` onto the active stack for `key`."""
        self._receivers.setdefault(key, []).append(receiver)

    def unregister(self, key: _KeyT, receiver: _ReceiverT) -> list[tuple[_KeyT, _ItemT]]:
        """Remove `receiver` from `key` and pop all unacknowledged items it held in flight."""
        unregister_from_stack(self._receivers, key, receiver)
        remaining = [(enqueue_id, entry) for enqueue_id, entry in self._in_flight.items() if entry.receiver is receiver]
        for enqueue_id, _ in remaining:
            del self._in_flight[enqueue_id]
        return [(entry.key, entry.item) for _, entry in remaining]

    def active(self, key: _KeyT) -> _ReceiverT | None:
        """The latest active receiver for `key`, or `None` when none is attached."""
        receivers = self._receivers.get(key)
        return receivers[-1] if receivers else None

    def has_receivers(self, key: _KeyT) -> bool:
        """Whether at least one run receiver is attached for `key`."""
        return bool(self._receivers.get(key))

    def record(self, enqueue_id: str, *, key: _KeyT, item: _ItemT, receiver: _ReceiverT) -> None:
        """Record `item` as in-flight under `enqueue_id` until acknowledged, dropped, or re-pended."""
        self._in_flight[enqueue_id] = _InFlight(key=key, item=item, receiver=receiver)

    def has_in_flight(self, item: _ItemT) -> bool:
        """Whether an item equal to `item` is currently in flight."""
        return any(entry.item == item for entry in self._in_flight.values())

    def in_flight_items(self, key: _KeyT | None = None) -> list[_ItemT]:
        """Items currently in flight, optionally filtered to `key`."""
        return [entry.item for entry in self._in_flight.values() if key is None or entry.key == key]

    def acknowledge(self, enqueue_id: str) -> tuple[_KeyT, _ItemT] | None:
        """Pop `enqueue_id` once core confirms delivery into message history."""
        entry = self._in_flight.pop(enqueue_id, None)
        return None if entry is None else (entry.key, entry.item)

    def drop(self, predicate: Callable[[_KeyT, _ItemT], bool]) -> list[tuple[str, _KeyT, _ItemT, _ReceiverT]]:
        """Pop and return every in-flight entry matching `predicate`."""
        matching = [
            (enqueue_id, entry) for enqueue_id, entry in self._in_flight.items() if predicate(entry.key, entry.item)
        ]
        for enqueue_id, _ in matching:
            del self._in_flight[enqueue_id]
        return [(enqueue_id, entry.key, entry.item, entry.receiver) for enqueue_id, entry in matching]
