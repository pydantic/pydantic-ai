"""Test that runs of a hosted MCP capability given one `fastmcp.Client` each open their own session."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from functools import partial
from typing import Protocol

import anyio
import pytest
from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport, StdioTransport
from fastmcp.client.transports.base import SessionKwargs
from mcp import ClientSession
from typing_extensions import Unpack

from pydantic_ai.mcp import MCPToolsetClient
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai_harness.logfire_mcp import LogfireMCP
from pydantic_ai_harness.posthog import PostHog
from pydantic_ai_harness.stackone import StackOne

from ._hosted_mcp import mcp_connection
from ._mcp_server import MCPServer


class DroppingTransport(FastMCPTransport):
    """An in-memory server whose `drop()` ends every open session, as a server that drops its connections does."""

    def __init__(self, server: MCPServer) -> None:
        super().__init__(server)
        self._open: list[tuple[anyio.Event, anyio.Event]] = []

    async def drop(self) -> None:
        for dropped, ended in self._open:
            dropped.set()
            await ended.wait()
        self._open.clear()

    @staticmethod
    async def _close_on(dropped: anyio.Event, session: anyio.CancelScope) -> None:
        await dropped.wait()
        session.cancel()

    @asynccontextmanager
    async def connect_session(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, **session_kwargs: Unpack[SessionKwargs]
    ) -> AsyncGenerator[ClientSession]:
        # Forwards whatever the client passes: FastMCP 4 adds `transport_options`, which FastMCP 3 doesn't take.
        dropped, ended = anyio.Event(), anyio.Event()
        self._open.append((dropped, ended))

        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(self._close_on, dropped, tg.cancel_scope)
                async with super().connect_session(**session_kwargs) as session:
                    yield session
                tg.cancel_scope.cancel()
        finally:
            ended.set()


@pytest.fixture
def server() -> MCPServer:
    server = MCPServer('provider')

    @server.tool()
    def read() -> str:
        return 'read'  # pragma: no cover

    return server


class Hosted(Protocol):
    def get_toolset(self) -> AbstractToolset[None]: ...


class HostedMCP(Protocol):
    def __call__(self, *, client: MCPToolsetClient) -> Hosted: ...


CAPABILITIES: dict[str, HostedMCP] = {
    'logfire_mcp': LogfireMCP[None],
    'posthog': PostHog[None],
    'stackone': partial(StackOne[None], account_id='45320'),
}


@pytest.mark.parametrize('capability', CAPABILITIES.values(), ids=CAPABILITIES.keys())
async def test_a_run_connects_while_another_holds_a_dropped_session(server: MCPServer, capability: HostedMCP) -> None:
    """A sub-agent starting while its parent's session has dropped connects on its own (#18864).

    In-memory rather than VCR: the failure is in the local FastMCP session, not a recorded provider HTTP exchange.
    """
    transport = DroppingTransport(server)
    hosted = capability(client=Client(transport))
    parent, child = (mcp_connection(hosted.get_toolset()) for _ in range(2))
    async with parent:
        await transport.drop()
        async with child:
            assert [tool.name for tool in await child.client.list_tools()] == ['read']


@pytest.mark.parametrize('capability', CAPABILITIES.values(), ids=CAPABILITIES.keys())
async def test_a_client_that_cannot_open_a_session_of_its_own_is_kept(server: MCPServer, capability: HostedMCP) -> None:
    """Stdio and connected clients connect as given; in-memory, as no provider HTTP exchange is recorded."""
    stdio = Client(StdioTransport('python', []))
    assert mcp_connection(capability(client=stdio).get_toolset()).client is stdio
    async with Client(server) as connected:
        assert mcp_connection(capability(client=connected).get_toolset()).client is connected
