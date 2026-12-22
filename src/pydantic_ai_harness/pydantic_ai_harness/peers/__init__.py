"""Discover and message peer agents without giving them control of one another's runs."""

from pydantic_ai_harness.peers._capability import PEER_TOOL_NAMES, Peers
from pydantic_ai_harness.peers._inbox import LocalPeerInbox  # pyright: ignore[reportDeprecated]
from pydantic_ai_harness.peers._message import PeerMessagePart, read_peer_message
from pydantic_ai_harness.peers._network import InMemoryPeerNetwork
from pydantic_ai_harness.peers._socket import LocalSocketPeerNetwork
from pydantic_ai_harness.peers._sqlite import SqlitePeerNetwork
from pydantic_ai_harness.peers._types import (
    MAX_MESSAGE_BYTES,
    MAX_PENDING,
    DeliveryStatus,
    PeerConnection,  # pyright: ignore[reportDeprecated]
    PeerDelivery,
    PeerEndpoint,
    PeerInbox,  # pyright: ignore[reportDeprecated]
    PeerInfo,
    PeerMessage,
    PeerMessageBatch,
    PeerNetwork,
    PeerSender,
    PeerStatus,
)

__all__ = [
    'MAX_MESSAGE_BYTES',
    'MAX_PENDING',
    'PEER_TOOL_NAMES',
    'DeliveryStatus',
    'InMemoryPeerNetwork',
    'LocalPeerInbox',
    'LocalSocketPeerNetwork',
    'PeerConnection',
    'PeerDelivery',
    'PeerEndpoint',
    'PeerInbox',
    'PeerInfo',
    'PeerMessage',
    'PeerMessageBatch',
    'PeerMessagePart',
    'PeerNetwork',
    'PeerSender',
    'PeerStatus',
    'Peers',
    'SqlitePeerNetwork',
    'read_peer_message',
]
