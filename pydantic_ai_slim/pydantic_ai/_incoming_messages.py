"""Engine-facing transport abstraction for [`IncomingMessages`][pydantic_ai.capabilities.IncomingMessages]."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelRequest, ModelRequestPart, ModelResponse, UserContent

__all__ = (
    'IncomingMessage',
    'IncomingMessageTransport',
)


@dataclass(frozen=True, kw_only=True)
class IncomingMessage:
    """One external message folded into a running agent by [`IncomingMessages`][pydantic_ai.capabilities.IncomingMessages].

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
            raise UserError('`IncomingMessage.id` must be a non-empty string.')
        if isinstance(self.content, str):
            if not self.content:
                raise UserError('`IncomingMessage.content` must not be empty.')
            return
        if not isinstance(self.content, Sequence) or isinstance(self.content, (bytes, bytearray)):
            raise UserError(
                '`IncomingMessage.content` must be a `str` or a non-empty sequence of `UserContent` / `ModelRequestPart`.'
            )
        if not self.content:
            raise UserError('`IncomingMessage.content` must not be empty.')
        for item in self.content:
            if isinstance(item, (ModelRequest, ModelResponse)):
                raise UserError(
                    '`IncomingMessage.content` cannot contain complete `ModelRequest` or `ModelResponse` objects; '
                    'pass `UserContent` or `ModelRequestPart` items instead.'
                )


class IncomingMessageTransport(ABC):
    """What a durable execution engine implements so [`IncomingMessages`][pydantic_ai.capabilities.IncomingMessages] can read messages without a custom source.

    An engine returns one from its durability capability's
    [`incoming_message_transport()`][pydantic_ai.durable_exec.BaseDurabilityCapability.incoming_message_transport].
    """

    def open_run(self, run_id: str, *, address: str | None) -> None:
        """Register `run_id` (and optional custom `address`) as accepting incoming messages."""

    @abstractmethod
    async def read(
        self,
        run_id: str,
        *,
        address: str | None,
        max_messages: int,
        at_end: bool,
    ) -> Sequence[IncomingMessage]:
        """Read up to `max_messages` arrived messages for `run_id` in arrival order.

        Must be deterministic on workflow replay (either recorded by the engine or drained from
        workflow history).
        """

    def drain_on_pause(self, run_id: str, *, address: str | None) -> Sequence[IncomingMessage]:
        """Synchronously drain any already-accepted in-memory messages and close acceptance on pause/stream/unload."""
        return ()

    def close_if_empty(self, run_id: str, *, address: str | None) -> Sequence[IncomingMessage]:
        """Close `run_id` synchronously if no buffered messages remain, else drain and return them without closing."""
        return ()
