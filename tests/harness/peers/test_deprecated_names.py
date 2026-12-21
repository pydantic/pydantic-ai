"""Deprecation warnings for V0 peer APIs scheduled for removal in V1."""

# pyright: reportDeprecated=false

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness._warn import HarnessDeprecationWarning
from pydantic_ai_harness.peers import (
    InMemoryPeerNetwork,
    LocalPeerInbox,
    PeerBusyError,
    PeerEndpoint,
    PeerNetwork,
    Peers,
    PeerTakeResult,
    SQLitePeerNetwork,
)


async def test_legacy_join_and_connection_inbox_emit_deprecation_warnings() -> None:
    network = InMemoryPeerNetwork()
    inbox = LocalPeerInbox()

    with pytest.warns(HarnessDeprecationWarning, match=r'InMemoryPeerNetwork\.join\(\)'):
        connection = network.join(handle='alice', inbox=inbox)

    with pytest.warns(HarnessDeprecationWarning, match='PeerConnection'):
        peers_cap = Peers(connection, inbox=inbox)

    agent = Agent(TestModel(call_tools=[]), name='alice', capabilities=[peers_cap])
    result = await agent.run('hello')
    assert result.output


async def test_deprecated_handle_and_inbox_kwargs_on_network_warn() -> None:
    network = InMemoryPeerNetwork()

    with pytest.warns(HarnessDeprecationWarning, match=r'Peers\(handle=\.\.\.\)'):
        cap = Peers(network, handle='alice')
    assert cap.address == 'alice'

    with pytest.warns(HarnessDeprecationWarning, match=r'Peers\(network, inbox=\.\.\.\)'):
        Peers(network, inbox=LocalPeerInbox())

    with pytest.raises(UserError, match='not both'):
        Peers(network, address='a', handle='b')


def test_new_public_exports() -> None:
    assert PeerNetwork is not None
    assert PeerEndpoint is not None
    assert PeerTakeResult is not None
    assert PeerBusyError is not None
    assert SQLitePeerNetwork is not None
