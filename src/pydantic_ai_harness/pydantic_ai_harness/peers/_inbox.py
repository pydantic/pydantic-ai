"""Per-address mailbox store backing `InMemoryPeerNetwork`: accept once by message ID, remove on acknowledgement."""

from __future__ import annotations

from pydantic_ai_harness.peers._types import PeerDelivery, PeerMessage


class _LocalPeerInbox:
    """One address's pending messages on an `InMemoryPeerNetwork`, which holds the mailbox lock around every call."""

    accepting: bool
    """Whether new messages are accepted. Changing this flag does not discard pending messages."""

    def __init__(self, *, max_pending: int, max_message_bytes: int, accepting: bool = True) -> None:
        self._max_pending = max_pending
        self._max_message_bytes = max_message_bytes
        self.accepting = accepting
        self._messages: dict[str, PeerMessage] = {}

    async def receive(self, message: PeerMessage) -> PeerDelivery:
        """Accept once by message id; refuse oversized messages or a full or disabled inbox."""
        if message.id in self._messages:
            return PeerDelivery(message_id=message.id, status='queued', pending=len(self._messages))
        reason = (
            'does not accept messages'
            if not self.accepting
            else 'too long'
            if len(message.text.encode('utf-8')) > self._max_message_bytes
            else 'inbox full'
            if len(self._messages) >= self._max_pending
            else ''
        )
        if reason:
            return PeerDelivery(message_id=message.id, status='refused', reason=reason, pending=len(self._messages))
        self._messages[message.id] = message
        return PeerDelivery(message_id=message.id, status='queued', pending=len(self._messages))

    async def pending(self) -> list[PeerMessage]:
        """Unacknowledged messages, oldest first."""
        return list(self._messages.values())

    async def acknowledge(self, message_id: str) -> None:
        """Remove a message once it entered the conversation history."""
        self._messages.pop(message_id, None)
