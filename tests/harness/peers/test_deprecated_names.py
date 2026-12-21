"""Deprecation warnings for legacy peer APIs scheduled for removal in a future major release."""

from __future__ import annotations

import re

import pytest

from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness._warn import HarnessDeprecationWarning
from pydantic_ai_harness.peers import (
    InMemoryPeerNetwork,
    LocalPeerInbox,  # pyright: ignore[reportDeprecated]
    Peers,
)


async def test_legacy_join_and_connection_inbox_emit_deprecation_warnings() -> None:
    network = InMemoryPeerNetwork()

    with pytest.warns(
        HarnessDeprecationWarning,
        match=re.escape(
            '`LocalPeerInbox` is deprecated; use `InMemoryPeerNetwork` or `SqlitePeerNetwork` instead. '
            'It will be removed in a future major release.'
        ),
    ):
        inbox = LocalPeerInbox()  # pyright: ignore[reportDeprecated]

    with pytest.warns(
        HarnessDeprecationWarning,
        match=re.escape(
            '`InMemoryPeerNetwork.join()` is deprecated; use `Peers(network, address=...)` or '
            '`network.register()` / `network.endpoint()` instead. It will be removed in a future major release.'
        ),
    ):
        connection = network.join(handle='alice', inbox=inbox)  # pyright: ignore[reportDeprecated]

    with pytest.warns(
        HarnessDeprecationWarning,
        match=re.escape(
            'Passing a `PeerConnection` and `inbox=` to `Peers` is deprecated; pass a `PeerNetwork` '
            'implementing `endpoint(address) -> PeerEndpoint` instead. '
            'It will be removed in a future major release.'
        ),
    ):
        peers_cap = Peers(connection, inbox=inbox)  # pyright: ignore[reportDeprecated]

    agent = Agent(TestModel(call_tools=[]), name='alice', capabilities=[peers_cap])
    result = await agent.run('hello')
    assert result.output


async def test_deprecated_handle_and_inbox_kwargs_on_network_warn() -> None:
    network = InMemoryPeerNetwork()

    with pytest.warns(
        HarnessDeprecationWarning,
        match=re.escape(
            '`Peers(handle=...)` is deprecated; use `Peers(network, address=...)` instead. '
            'It will be removed in a future major release.'
        ),
    ):
        cap = Peers(network, handle='alice')  # pyright: ignore[reportDeprecated]
    assert cap.address == 'alice'

    with pytest.warns(HarnessDeprecationWarning, match='LocalPeerInbox'):
        inbox = LocalPeerInbox()  # pyright: ignore[reportDeprecated]

    with pytest.warns(
        HarnessDeprecationWarning,
        match=re.escape(
            '`Peers(network, inbox=...)` is deprecated; use a `PeerNetwork` implementation '
            '(such as `SqlitePeerNetwork`) directly. It will be removed in a future major release.'
        ),
    ):
        Peers(network, inbox=inbox)  # pyright: ignore[reportDeprecated]

    with pytest.raises(UserError, match='not both'):
        Peers(network, address='a', handle='b')  # pyright: ignore[reportDeprecated]
