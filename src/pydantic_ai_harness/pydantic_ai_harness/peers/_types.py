"""The data peers exchange, and the network and endpoint protocols a host implements to connect them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol, runtime_checkable

PeerStatus = Literal['idle', 'running', 'waiting']
"""Host-reported activity: no run, an active run, or a run waiting for user input or approval."""

DeliveryStatus = Literal['delivered', 'queued', 'refused']
"""Accepted by an active run, queued for the next run, or rejected without delivery."""

MAX_MESSAGE_BYTES = 16_384
"""Default UTF-8 text limit, shared with transports that reject oversized messages before inbox delivery."""

MAX_PENDING = 50
"""Default inbox capacity, shared with transports that bound their incoming queues."""


@dataclass(frozen=True, kw_only=True)
class PeerInfo:
    """A peer visible to the agent. `id` addresses it; `handle` is its short display name."""

    id: str
    """Address accepted by `PeerEndpoint.send`, unique among reachable peers."""
    handle: str
    """Short host-assigned name, also accepted by the agent's `send_message` tool."""
    title: str = ''
    """A human-readable description of the peer's current work."""
    workspace: str = ''
    """The directory the peer works in, if known."""
    branch: str = ''
    """Its Git branch, if known."""
    status: PeerStatus = 'idle'
    """The peer's current activity, independent of whether it accepts messages."""
    waiting_for: str = ''
    """With `status='waiting'`, what the peer is waiting for."""
    status_since: datetime | None = None
    """When the current status began, or `None` if unknown."""
    pending: int = 0
    """Messages awaiting delivery acknowledgement in this peer's inbox."""
    accepts_messages: bool = True
    """Whether the peer accepts messages, independently of its activity status."""


@dataclass(frozen=True, kw_only=True)
class PeerSender:
    """Identity supplied by the network, not the agent's tool arguments."""

    id: str
    """The sender's `PeerInfo.id`, assigned by the host."""
    handle: str
    """The sender's short display name at send time."""
    workspace: str = ''
    """The sender's working directory, if known."""


@dataclass(frozen=True, kw_only=True)
class PeerMessage:
    """One message; `TypeAdapter(PeerMessage)` is its JSON wire format."""

    id: str
    """Host-generated identifier, derived from the send's key so a retried send keeps it."""
    sender: PeerSender
    recipient: str
    """Recipient's `PeerInfo.id`."""
    text: str
    """Untrusted peer-authored content, bounded by its UTF-8 byte length."""
    sent_at: datetime
    """The sending host's timestamp."""
    reply_to: str | None = None
    """Identifier of an earlier message this one answers, if any."""


@dataclass(frozen=True, kw_only=True)
class PeerSendRequest:
    """One outbound send request delivered to `PeerOutbox.send`.

    Sender identity, message id, and timestamp remain under host control rather than caller input.
    """

    recipient: str
    """Recipient's `PeerInfo.id`."""
    text: str
    """Untrusted peer-authored content, bounded by its UTF-8 byte length."""
    idempotency_key: str
    """Deterministic key (`run_id:run_step:tool_call_id`) so retried sends never deliver a second message."""
    reply_to: str | None = None
    """Identifier of an earlier message this one answers, if any."""


@dataclass(frozen=True, kw_only=True)
class PeerDelivery:
    """Result reported by the receiving inbox."""

    message_id: str
    """The handled `PeerMessage.id`."""
    status: DeliveryStatus
    """Enqueued to an active run, held for the next run, or refused."""
    reason: str = ''
    """Explanation of a refusal or a note about queued delivery."""
    pending: int = 0
    """Messages awaiting acknowledgement in the recipient's inbox after this operation."""


@dataclass(frozen=True, kw_only=True)
class PeerMessageBatch:
    """One recorded batch returned by `PeerEndpoint.take`, with an optional claim fencing token."""

    messages: Sequence[PeerMessage] = ()
    """The ordered messages for this read key."""
    claim_token: str | None = None
    """Opaque fencing token (such as `run_id:epoch`) verified on `acknowledge` and `release`."""


@runtime_checkable
class PeerOutbox(Protocol):
    """One authenticated address's outbound handle for bounded peer lookup and sending, without inbox reading.

    Used with `Peers.send_only(outbox_network, ...)` for scalable multi-tenant servers or hosts that
    drain incoming messages through their own unified inbox. Unlike `PeerEndpoint`, implementations do
    not need to load all peers via `list_peers()` or implement inbox methods (`take`, `acknowledge`,
    `release`).
    """

    async def search(self, query: str, *, limit: int) -> Sequence[PeerInfo]:
        """Return up to `limit` other reachable peers (never this address) matching `query`.

        Enforce discovery authorization before applying `limit`.
        """
        ...

    async def resolve(self, to: str, *, limit: int) -> Sequence[PeerInfo]:
        """Resolve a model-supplied target `to` (id, handle, or alias) to up to `limit` other reachable peers.

        Never return this address. Return an empty sequence if no reachable peer matches, a single-element
        sequence if resolved unambiguously, or multiple matches (up to `limit`) to ask the model to
        disambiguate. Prioritize an exact `PeerInfo.id` match and return it alone so the model can always
        disambiguate by id.
        """
        ...

    async def send(self, request: PeerSendRequest) -> PeerDelivery:
        """Build a message from this outbox's authenticated sender for `request` and deliver it.

        Check authorization before looking up `request.recipient` so unauthorized callers cannot probe
        existence or queue depth. Deduplicate retries with `request.idempotency_key`, return the delivery
        result, and raise `LookupError` if an authorized recipient has disappeared. Hosts that wake idle
        recipients should commit wake signals atomically with the message write so crashes cannot drop a
        wakeup.
        """
        ...


@runtime_checkable
class PeerOutboxNetwork(Protocol):
    """A shared outbound-only peer network returning one bound `PeerOutbox` per authenticated address.

    Pass to `Peers.send_only(outbox_network, address=...)` for scalable servers or hosts that drain
    incoming peer messages through their own unified inbox (and deliver them with
    `PeerMessagePart.from_message`). A network can also implement `PeerNetwork` alongside
    `PeerOutboxNetwork` without method collision.
    """

    def outbox(self, address: str) -> PeerOutbox:
        """Return a `PeerOutbox` bound to `address` (sender identity, bounded lookup, and sending)."""
        ...


@runtime_checkable
class PeerEndpoint(Protocol):
    """One authenticated address's bound handle for peer discovery, sending, and inbox reading.

    The host constructs an endpoint through `PeerNetwork.endpoint(address)` (using
    `Peers(network, address=lambda ctx: ...)` when addresses vary per run), binding sender identity
    and recipient mailbox together so a run can only read its own inbox and send as itself.
    Delivery is at-least-once: if a worker crashes, loses its claim after `claim_ttl_seconds`, or
    exits before `acknowledge`, unacknowledged messages may be delivered again to a later run.
    """

    async def list_peers(self) -> Sequence[PeerInfo]:
        """Other reachable peers, never this one, most relevant first."""
        ...

    async def send(
        self, recipient: str, text: str, *, idempotency_key: str, reply_to: str | None = None
    ) -> PeerDelivery:
        """Build a message from this endpoint's authenticated sender to `recipient` and deliver it.

        `idempotency_key` identifies this send: a retried send with the same key must not deliver a
        second message. `Peers` passes `run_id:run_step:tool_call_id` of the tool call that sends it.
        Return the recipient's result. Raise `LookupError` if the recipient has disappeared.
        """
        ...

    async def take(self, run_id: str, *, read_key: str, limit: int | None = None) -> PeerMessageBatch:
        """Claim this address's inbox for `run_id` and return the recorded batch for `(run_id, read_key)`.

        The first call for a given `(run_id, read_key)` selects up to `limit` untaken, unacknowledged
        messages (oldest first) and atomically records that batch, including an empty batch. Retrying
        the same `(run_id, read_key)` while the claim and batch remain live and unacknowledged returns
        the exact same ordered messages. While another run holds an unexpired claim, return an empty batch.
        """
        ...

    async def acknowledge(self, run_id: str, message_ids: Sequence[str], *, claim_token: str | None = None) -> None:
        """Mark `message_ids` acknowledged if `run_id` and `claim_token` still own the inbox."""
        ...

    async def release(self, run_id: str, *, claim_token: str | None = None) -> None:
        """End `run_id`'s claim if `claim_token` still owns the inbox; unacknowledged messages stay pending.

        Hosts that wake idle recipients must check for remaining pending messages after `release`
        (and sweep expired claims after crashes): a message arriving after a run's final `take`
        and before `release` still sees the held claim and is not read by the ending run.
        """
        ...


@runtime_checkable
class PeerNetwork(Protocol):
    """A shared peer network that returns one bound `PeerEndpoint` per authenticated address.

    One `Agent` can serve many conversations or tenants concurrently by resolving each run's
    address through `Peers(network, address=...)` and calling `network.endpoint(address)`.
    """

    def endpoint(self, address: str) -> PeerEndpoint:
        """Return a `PeerEndpoint` bound to `address` (sender identity, discovery, send, and inbox)."""
        ...
