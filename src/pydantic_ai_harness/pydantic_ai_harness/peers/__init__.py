"""Discover and message peer agents without giving them control of one another's runs."""

from pydantic_ai_harness.peers._capability import Peers
from pydantic_ai_harness.peers._inbox import LocalPeerInbox
from pydantic_ai_harness.peers._message import PeerMessagePart, read_peer_message
from pydantic_ai_harness.peers._network import InMemoryPeerNetwork
from pydantic_ai_harness.peers._sqlite import SQLitePeerNetwork
from pydantic_ai_harness.peers._types import (
    MAX_MESSAGE_BYTES,
    MAX_PENDING,
    DeliveryStatus,
    PeerBusyError,
    PeerConnection,  # pyright: ignore[reportDeprecated]
    PeerDelivery,
    PeerEndpoint,
    PeerInbox,  # pyright: ignore[reportDeprecated]
    PeerInfo,
    PeerMessage,
    PeerNetwork,
    PeerSender,
    PeerStatus,
    PeerTakeResult,
)

__all__ = [
    'MAX_MESSAGE_BYTES',
    'MAX_PENDING',
    'DeliveryStatus',
    'InMemoryPeerNetwork',
    'LocalPeerInbox',
    'PeerBusyError',
    'PeerConnection',
    'PeerDelivery',
    'PeerEndpoint',
    'PeerInbox',
    'PeerInfo',
    'PeerMessage',
    'PeerMessagePart',
    'PeerNetwork',
    'PeerSender',
    'PeerStatus',
    'PeerTakeResult',
    'Peers',
    'SQLitePeerNetwork',
    'read_peer_message',
]
