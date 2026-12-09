"""In-process ACP *wire* harness: drive a `PydanticAIACPAgent` through the real SDK router and codec.

The direct-call tests invoke adapter methods straight -- below the JSON-RPC router and JSON
serialization. That boundary cannot see two whole classes of bug: a method the SDK router rejects
before it reaches the adapter (e.g. an unstable method without `use_unstable_protocol`), and a
frame whose *serialized bytes* differ from the Python object the adapter handed over (e.g. an
`ensure_ascii` expansion that overruns the client's read buffer).

`wire_agent` closes that gap without a subprocess: it connects a real `ClientSideConnection` to
`acp.run_agent` over an in-memory `socket.socketpair()`, in one event loop. Every request crosses
the SDK's method routing and serialization, and every `session/update` arrives as bytes the client
re-parses -- exactly as an editor would drive it. The client-side `StreamReader` keeps asyncio's
default 64 KiB line limit, so an oversized frame fails the read just as it would over stdio.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
from collections.abc import Callable
from types import TracebackType
from typing import Generic, TypeVar, cast, overload

import acp
from acp.client.connection import ClientSideConnection
from acp.experimental import v2
from acp.experimental.negotiation import AgentProtocolRouter
from acp.experimental.v2 import schema as v2_schema
from acp.experimental.v2.client import ClientSideConnection as V2ClientSideConnection

from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness.experimental.acp._acp_clients import RecordingClientBase


class WireClient(RecordingClientBase):
    """A real ACP client reached over the wire, recording the `session/update`s it receives.

    The protocol-level conformance tests in this batch do not drive permission, filesystem, or
    terminal methods; those stay stubbed by `RecordingClientBase`.
    """

    def texts(self) -> str:
        """The concatenated agent message text received over the wire (other update kinds skipped)."""
        out: list[str] = []
        for update in self.updates:
            if getattr(update, 'session_update', '') == 'agent_message_chunk':
                out.append(getattr(getattr(update, 'content', None), 'text', ''))
        return ''.join(out)


ClientT = TypeVar('ClientT', bound=RecordingClientBase)


class wire_agent(Generic[ClientT]):
    """Serve `adapter` over an in-memory socket pair; `async with` yields a connected client connection.

    The agent runs as a background task for the lifetime of the context; on exit the task is
    cancelled and both stream ends are closed. Set `unstable=False` to drive the agent without
    `use_unstable_protocol`, the configuration in which the SDK router rejects unstable methods.
    Pass `client` to answer permission, filesystem or terminal requests; it defaults to a `WireClient`.

    A class rather than an `@asynccontextmanager` generator only because the bundled type stubs
    flag that decorator as deprecated under strict checking.
    """

    @overload
    def __init__(
        self: wire_agent[WireClient], adapter: acp.Agent, client: None = None, *, unstable: bool = True
    ) -> None: ...

    @overload
    def __init__(self, adapter: acp.Agent, client: ClientT, *, unstable: bool = True) -> None: ...

    def __init__(self, adapter: acp.Agent, client: ClientT | None = None, *, unstable: bool = True) -> None:
        self._adapter = adapter
        # Only the first overload omits `client`, and it pins `ClientT` to `WireClient`.
        self._client = client if client is not None else cast(ClientT, WireClient())
        self._unstable = unstable
        self._server: asyncio.Task[None] | None = None
        self._writers: tuple[asyncio.StreamWriter, asyncio.StreamWriter] | None = None

    async def __aenter__(self) -> tuple[ClientSideConnection, ClientT]:
        agent_sock, client_sock = socket.socketpair()
        # Each side's `input_stream` is the writer it sends to the peer with; `output_stream` is
        # the reader it receives on -- the order both SDK connection constructors require.
        agent_reader, agent_writer = await asyncio.open_connection(sock=agent_sock)
        client_reader, client_writer = await asyncio.open_connection(sock=client_sock)
        self._writers = (client_writer, agent_writer)
        self._server = asyncio.ensure_future(
            acp.run_agent(
                self._adapter,
                input_stream=agent_writer,
                output_stream=agent_reader,
                use_unstable_protocol=self._unstable,
            )
        )
        conn = acp.connect_to_agent(
            self._client, input_stream=client_writer, output_stream=client_reader, use_unstable_protocol=self._unstable
        )
        return conn, self._client

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        assert self._server is not None and self._writers is not None
        self._server.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._server
        for writer in self._writers:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()


class V2WireClient:
    """In-memory ACP v2 client recording `session/update`s and answering permission requests."""

    def __init__(
        self,
        decider: Callable[[v2_schema.RequestPermissionRequest], v2_schema.RequestPermissionResponse] | None = None,
        on_update: Callable[[v2_schema.SessionUpdate], None] | None = None,
    ) -> None:
        self.updates: list[v2_schema.SessionUpdate] = []
        self.permission_requests: list[v2_schema.RequestPermissionRequest] = []
        self._decider = decider
        self._on_update = on_update
        self._idle_event = asyncio.Event()
        self._idle_count = 0

    async def session_update(self, session_id: str, update: v2_schema.SessionUpdate, **kwargs: object) -> None:
        self.updates.append(update)
        if self._on_update is not None:
            self._on_update(update)
        if isinstance(update, v2_schema.IdleSessionStateUpdate):
            self._idle_count += 1
            self._idle_event.set()

    async def request_permission(
        self,
        session_id: str,
        title: str,
        options: list[v2_schema.PermissionOption],
        description: str | None = None,
        subject: (
            v2_schema.ToolCallPermissionSubjectVariant
            | v2_schema.CommandPermissionSubjectVariant
            | v2_schema.OtherPermissionSubject
            | None
        ) = None,
        **kwargs: object,
    ) -> v2_schema.RequestPermissionResponse:
        req = v2_schema.RequestPermissionRequest(
            session_id=session_id, title=title, options=options, description=description, subject=subject
        )
        self.permission_requests.append(req)
        if self._decider is not None:
            return self._decider(req)
        return v2_schema.RequestPermissionResponse(
            outcome=v2_schema.SelectedPermissionOutcomeVariant(option_id='allow_once')
        )

    async def wait_for_idle(
        self, *, count: int = 1, timeout: float = READINESS_WAIT_TIMEOUT
    ) -> v2_schema.IdleSessionStateUpdate:
        async with asyncio.timeout(timeout):
            while self._idle_count < count:
                self._idle_event.clear()
                if self._idle_count >= count:
                    break
                await self._idle_event.wait()
        idles = [u for u in self.updates if isinstance(u, v2_schema.IdleSessionStateUpdate)]
        return idles[count - 1]

    def texts(self) -> str:
        return ''.join(
            u.content.text
            for u in self.updates
            if isinstance(u, v2_schema.AgentMessageChunk) and isinstance(u.content, v2_schema.TextContentBlock)
        )

    def thoughts(self) -> str:
        return ''.join(
            u.content.text
            for u in self.updates
            if isinstance(u, v2_schema.AgentThoughtChunk) and isinstance(u.content, v2_schema.TextContentBlock)
        )


V2ClientT = TypeVar('V2ClientT', bound=V2WireClient)


class wire_v2_agent(Generic[V2ClientT]):
    """Serve an ACP v2 agent over an in-memory socket pair through the real v2 SDK router and codec."""

    @overload
    def __init__(self: wire_v2_agent[V2WireClient], adapter: object, client: None = None) -> None: ...

    @overload
    def __init__(self, adapter: object, client: V2ClientT) -> None: ...

    def __init__(self, adapter: object, client: V2ClientT | None = None) -> None:
        self._adapter = adapter
        self._client = client if client is not None else cast(V2ClientT, V2WireClient())
        self._server: asyncio.Task[None] | None = None
        self._writers: tuple[asyncio.StreamWriter, asyncio.StreamWriter] | None = None

    async def __aenter__(self) -> tuple[V2ClientSideConnection, V2ClientT]:
        agent_sock, client_sock = socket.socketpair()
        agent_reader, agent_writer = await asyncio.open_connection(sock=agent_sock)
        client_reader, client_writer = await asyncio.open_connection(sock=client_sock)
        self._writers = (client_writer, agent_writer)
        self._server = asyncio.ensure_future(
            v2.run_agent(self._adapter, input_stream=agent_writer, output_stream=agent_reader)
        )
        conn = v2.connect_to_agent(self._client, input_stream=client_writer, output_stream=client_reader)
        return conn, self._client

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        assert self._server is not None and self._writers is not None
        self._server.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._server
        for writer in self._writers:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()


class wire_router_v1(Generic[ClientT]):
    """Connect a v1 client to a dual-stack `AgentProtocolRouter` over an in-memory socket pair."""

    @overload
    def __init__(self: wire_router_v1[WireClient], router: AgentProtocolRouter, client: None = None) -> None: ...

    @overload
    def __init__(self, router: AgentProtocolRouter, client: ClientT) -> None: ...

    def __init__(self, router: AgentProtocolRouter, client: ClientT | None = None) -> None:
        self._router = router
        self._client = client if client is not None else cast(ClientT, WireClient())
        self._server: asyncio.Task[None] | None = None
        self._writers: tuple[asyncio.StreamWriter, asyncio.StreamWriter] | None = None

    async def __aenter__(self) -> tuple[ClientSideConnection, ClientT]:
        agent_sock, client_sock = socket.socketpair()
        agent_reader, agent_writer = await asyncio.open_connection(sock=agent_sock)
        client_reader, client_writer = await asyncio.open_connection(sock=client_sock)
        self._writers = (client_writer, agent_writer)
        self._server = asyncio.ensure_future(self._router.run(input_stream=agent_writer, output_stream=agent_reader))
        conn = acp.connect_to_agent(self._client, input_stream=client_writer, output_stream=client_reader)
        return conn, self._client

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        assert self._server is not None and self._writers is not None
        self._server.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._server
        for writer in self._writers:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()


class wire_router_v2(Generic[V2ClientT]):
    """Connect a v2 client to a dual-stack `AgentProtocolRouter` over an in-memory socket pair."""

    @overload
    def __init__(self: wire_router_v2[V2WireClient], router: AgentProtocolRouter, client: None = None) -> None: ...

    @overload
    def __init__(self, router: AgentProtocolRouter, client: V2ClientT) -> None: ...

    def __init__(self, router: AgentProtocolRouter, client: V2ClientT | None = None) -> None:
        self._router = router
        self._client = client if client is not None else cast(V2ClientT, V2WireClient())
        self._server: asyncio.Task[None] | None = None
        self._writers: tuple[asyncio.StreamWriter, asyncio.StreamWriter] | None = None

    async def __aenter__(self) -> tuple[V2ClientSideConnection, V2ClientT]:
        agent_sock, client_sock = socket.socketpair()
        agent_reader, agent_writer = await asyncio.open_connection(sock=agent_sock)
        client_reader, client_writer = await asyncio.open_connection(sock=client_sock)
        self._writers = (client_writer, agent_writer)
        self._server = asyncio.ensure_future(self._router.run(input_stream=agent_writer, output_stream=agent_reader))
        conn = v2.connect_to_agent(self._client, input_stream=client_writer, output_stream=client_reader)
        return conn, self._client

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        assert self._server is not None and self._writers is not None
        self._server.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._server
        for writer in self._writers:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
