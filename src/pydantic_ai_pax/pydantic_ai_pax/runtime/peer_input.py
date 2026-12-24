"""Messages another local process sends a live session, which harness `Peers` delivers as data with no user authority."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Self
from uuid import uuid4

from pydantic_ai.messages import ModelMessage, ModelRequest
from pydantic_ai_harness.peers import (
    MAX_MESSAGE_BYTES,
    MAX_PENDING,
    PeerDelivery,
    PeerInfo,
    PeerMessage,
    PeerMessageBatch,
    PeerSender,
    read_peer_message,
)

NO_MESSAGES = 'This session takes no messages from other processes.'


@dataclass
class PeerInbox:
    """One session's unread peer messages, as the receive-only `PeerNetwork` its runs' `Peers` reads.

    Unlike `InMemoryPeerNetwork`, the host adds, lists and drops messages synchronously. Messages a run took but
    never delivered wait for the next.
    """

    _messages: dict[str, PeerMessage] = field(default_factory=dict[str, PeerMessage])
    _taken: dict[str, str] = field(default_factory=dict[str, str])
    """The run that took each message it has not acknowledged yet."""

    @property
    def pending(self) -> list[PeerMessage]:
        """Messages no run has taken, oldest first."""
        return [message for message in self._messages.values() if message.id not in self._taken]

    def put(self, text: str, *, sender: str, recipient: str, steer: bool) -> None:
        """Hold `text` from `sender` for the session's run: at its next request when steered, else once it would end."""
        if not text.strip():
            raise ValueError('A message needs text.')
        if len(text.encode()) > MAX_MESSAGE_BYTES:
            raise ValueError(f'A message is at most {MAX_MESSAGE_BYTES} UTF-8 bytes.')
        if len(self._messages) >= MAX_PENDING:
            raise ValueError(f'This session already holds {MAX_PENDING} unread messages.')
        message = PeerMessage(
            id=uuid4().hex,
            sender=PeerSender(id=sender, handle=sender),
            recipient=recipient,
            text=text,
            sent_at=datetime.now(UTC),
            priority='asap' if steer else 'when_idle',
        )
        self._messages[message.id] = message

    def clear(self) -> None:
        self._messages.clear()
        self._taken.clear()

    def _forget(self, message_id: str) -> None:
        self._messages.pop(message_id, None)
        self._taken.pop(message_id, None)

    def drop_read(self, history: Sequence[ModelMessage]) -> None:
        """Drop messages `history` holds: `Peers` acknowledges none from a request that failed or was cancelled."""
        if not self._messages:
            return
        for message in history:
            for part in message.parts if isinstance(message, ModelRequest) else ():
                if (read := read_peer_message(part)) is not None:
                    self._forget(read.id)

    def endpoint(self, address: str) -> Self:
        return self

    async def list_peers(self) -> list[PeerInfo]:
        return []

    async def send(
        self, recipient: str, text: str, *, idempotency_key: str, reply_to: str | None = None
    ) -> PeerDelivery:
        raise LookupError(f'No peer {recipient!r}.')

    async def take(self, run_id: str, *, read_key: str, limit: int | None = None) -> PeerMessageBatch:
        batch = self.pending[:limit]
        self._taken.update((message.id, run_id) for message in batch)
        return PeerMessageBatch(messages=batch)

    async def acknowledge(self, run_id: str, message_ids: Sequence[str], *, claim_token: str | None = None) -> None:
        for message_id in message_ids:
            self._forget(message_id)

    async def release(self, run_id: str, *, claim_token: str | None = None) -> None:
        self._taken = {message_id: run for message_id, run in self._taken.items() if run != run_id}
