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
    expect_reply: bool = False
    """Whether the sender asked the recipient to answer with a later message whose `reply_to` is this message's `id`."""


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
    """Outbound-only peer handle for discovery and sending, without inbox reading.

    Hosts that drain inbound messages through their own unified inbox (using `Peers(network,
    receive=False)`) only need to implement `PeerOutbox` and `PeerOutboxNetwork`. Full peer
    transports implement `PeerEndpoint`, which extends `PeerOutbox` with `take`, `acknowledge`,
    and `release`.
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

        Hosts that enable `Peers(..., expect_reply=True)` also implement `PeerReplyOutbox`. Hosts
        that wake idle recipients should commit any wake signal atomically with the message write
        so crashes cannot drop a wakeup.
        """
        ...


# Defined as a standalone method protocol so runtime `isinstance` checks stay accurate and `PeerOutbox.send`
# keeps its v1.0.0 signature unchanged.
@runtime_checkable
class PeerReplyOutbox(Protocol):
    """Implement alongside `PeerOutbox` or `PeerEndpoint` to support `Peers(expect_reply=True)`.

    `send_expecting_reply` delivers a message whose `PeerMessage.expect_reply` is `True` so the
    recipient knows an asynchronous reply is requested.
    """

    async def send_expecting_reply(
        self, recipient: str, text: str, *, idempotency_key: str, reply_to: str | None = None
    ) -> PeerDelivery:
        """Deliver a message with `expect_reply=True` so the recipient knows an async reply is requested."""
        ...


@runtime_checkable
class PeerLookup(Protocol):
    """Optional scalable lookup protocol implemented alongside `PeerOutbox` or `PeerEndpoint`.

    When an endpoint implements `PeerLookup`, `Peers` calls `search` for `list_peers` and `resolve`
    for `send_message` instead of loading all reachable peers through `list_peers()`. Backends
    must enforce discovery authorization before applying `limit`.
    """

    async def search(self, query: str, *, limit: int) -> Sequence[PeerInfo]:
        """Return up to `limit` other reachable peers (never this address) matching `query`."""
        ...

    async def resolve(self, to: str, *, limit: int) -> Sequence[PeerInfo]:
        """Resolve a model-supplied target `to` (handle, id, or host-defined alias) to up to `limit` other peers.

        Never return this address. Return an empty sequence if no reachable peer matches, a single-element
        sequence if resolved unambiguously, or multiple matches (up to `limit`) to ask the model to
        disambiguate. Prioritize an exact `PeerInfo.id` match and return it alone so the model can always
        disambiguate by id.
        """
        ...


@runtime_checkable
class PeerEndpoint(PeerOutbox, Protocol):
    """One authenticated address's bound handle for peer discovery, sending, and inbox reading.

    The host constructs an endpoint through `PeerNetwork.endpoint(address)` (using
    `Peers(network, address=lambda ctx: ...)` when addresses vary per run), binding sender identity
    and recipient mailbox together so a run can only read its own inbox and send as itself.
    Delivery is at-least-once: if a worker crashes, loses its claim after `claim_ttl_seconds`, or
    exits before `acknowledge`, unacknowledged messages may be delivered again to a later run.
    """

    async def take(self, run_id: str, *, read_key: str, limit: int | None = None) -> PeerMessageBatch:
        """Claim this address's inbox for `run_id` and return the recorded batch for `(run_id, read_key)`.

        The first call for a given `(run_id, read_key)` selects up to `limit` untaken, unacknowledged
        messages (oldest first) and atomically records that batch, including an empty batch. Retrying
        the same `(run_id, read_key)` after a crash returns the exact same ordered messages. While
        another run holds an unexpired claim, return an empty batch.
        """
        ...  # pragma: no cover

    async def acknowledge(self, run_id: str, message_ids: Sequence[str], *, claim_token: str | None = None) -> None:
        """Mark `message_ids` acknowledged if `run_id` and `claim_token` still own the inbox."""
        ...  # pragma: no cover

    async def release(self, run_id: str, *, claim_token: str | None = None) -> None:
        """End `run_id`'s claim if `claim_token` still owns the inbox; unacknowledged messages stay pending.

        Hosts that wake idle recipients must check for remaining pending messages after `release`
        (and sweep expired claims after crashes): a message arriving after a run's final `take`
        and before `release` still sees the held claim and is not read by the ending run.
        """
        ...  # pragma: no cover


@runtime_checkable
class PeerOutboxNetwork(Protocol):
    """A shared peer network that returns one bound `PeerOutbox` per authenticated address.

    Sufficient for send-only `Peers(network, receive=False)`; full peer networks implement
    `PeerNetwork`, which extends `PeerOutboxNetwork`.
    """

    def endpoint(self, address: str) -> PeerOutbox:
        """Return a `PeerOutbox` bound to `address` (sender identity, discovery, and send).

        Called in workflow/container code during runs; implementations must be pure, deterministic,
        and non-blocking.
        """
        ...


@runtime_checkable
class PeerNetwork(PeerOutboxNetwork, Protocol):
    """A shared peer network that returns one bound `PeerEndpoint` per authenticated address.

    One `Agent` can serve many conversations or tenants concurrently by resolving each run's
    address through `Peers(network, address=...)` and calling `network.endpoint(address)`.
    """

    def endpoint(self, address: str) -> PeerEndpoint:
        """Return a `PeerEndpoint` bound to `address` (sender identity, discovery, send, and inbox).

        Called in workflow/container code during runs; implementations must be pure, deterministic,
        and non-blocking.
        """
        ...  # pragma: no cover
