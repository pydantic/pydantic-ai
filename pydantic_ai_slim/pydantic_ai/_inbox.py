"""Engine-facing transport abstraction for [`Inbox`][pydantic_ai.capabilities.Inbox]."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelRequest, ModelRequestPart, ModelResponse, UserContent

__all__ = (
    'InboxMessage',
    'InboxTransport',
    'SendToRunStatus',
)

SendToRunStatus = Literal['accepted', 'not_running']
"""Outcome of `send_to_run`: buffered/accepted by an active run, or no matching run is currently accepting messages."""


@dataclass(frozen=True, kw_only=True)
class InboxMessage:
    """One external message folded into a running agent by [`Inbox`][pydantic_ai.capabilities.Inbox].

    `id` is chosen by the sender (or source) and passed as `enqueue_id` to
    [`RunContext.enqueue`][pydantic_ai.tools.RunContext.enqueue], so a retried delivery with the
    same `id` is folded into the run at most once.
    """

    id: str
    """Sender- or source-chosen identifier, deduplicated across the run."""

    content: str | Sequence[UserContent | ModelRequestPart]
    """Message content: plain text, or a non-empty sequence of user content and/or request parts."""

    def __post_init__(self) -> None:
        if not self.id:
            raise UserError('`InboxMessage.id` must be a non-empty string.')
        if isinstance(self.content, str):
            if not self.content:
                raise UserError('`InboxMessage.content` must not be empty.')
            return
        if not isinstance(self.content, Sequence) or isinstance(self.content, (bytes, bytearray)):
            raise UserError(
                '`InboxMessage.content` must be a `str` or a non-empty sequence of `UserContent` / `ModelRequestPart`.'
            )
        if not self.content:
            raise UserError('`InboxMessage.content` must not be empty.')
        for item in self.content:
            if isinstance(item, (ModelRequest, ModelResponse)):
                raise UserError(
                    '`InboxMessage.content` cannot contain complete `ModelRequest` or `ModelResponse` objects; '
                    'pass `UserContent` or `ModelRequestPart` items instead.'
                )


class InboxTransport(ABC):
    """What a durable execution engine implements so [`Inbox`][pydantic_ai.capabilities.Inbox] can read messages without a custom source.

    An engine returns one from its durability capability's
    [`inbox_transport()`][pydantic_ai.durable_exec.BaseDurabilityCapability.inbox_transport].
    """

    async def open_run(self, run_id: str, *, address: str | None) -> None:
        """Register `run_id` (and optional custom `address`) as accepting inbox messages."""

    @abstractmethod
    async def read(
        self,
        run_id: str,
        *,
        address: str | None,
        max_messages: int,
        at_end: bool,
    ) -> Sequence[InboxMessage]:
        """Read up to `max_messages` arrived messages for `run_id` in arrival order.

        Must be deterministic on workflow replay (either recorded by the engine or drained from
        workflow history).
        """

    async def drain_on_pause(self, run_id: str, *, address: str | None) -> Sequence[InboxMessage]:
        """Drain any already-accepted messages and close acceptance on pause, stream exit, unload, or error."""
        return ()

    def abort_run(self, run_id: str, *, address: str | None) -> None:
        """Drop in-memory run state without recording durable engine I/O when a `BaseException` unwinds the run."""

    def close_if_empty_sync(self, run_id: str, *, address: str | None) -> Sequence[InboxMessage] | None:
        """Close `run_id` synchronously under the queue lock if supported, returning any late leftovers.

        Return `None` when closing requires awaiting durable engine I/O (in which case
        [`close_if_empty`][pydantic_ai._inbox.InboxTransport.close_if_empty] is awaited before closing
        the local queue).
        """
        return None

    async def close_if_empty(self, run_id: str, *, address: str | None) -> Sequence[InboxMessage]:
        """Close `run_id` asynchronously if no messages remain, or return late arrivals without closing."""
        return ()

    async def reopen_run(self, run_id: str, *, address: str | None) -> None:
        """Reopen `run_id` if a local arrival redirected the run after `close_if_empty` closed it."""
