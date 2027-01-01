"""Helpers for egress tests.

A local HTTP proxy and origin: the proxy records what it is asked and forwards to the origin. And the proxy of the
run a model is answering, for tests that an agent the framework runs on a run's behalf takes that run's route.
"""

from __future__ import annotations

import asyncio
import ssl
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from pydantic_ai._run_context import get_current_run_context
from pydantic_ai.capabilities import EgressProxy


def current_run_proxy() -> EgressProxy | None:
    """The egress proxy of the run that is current, called from a model function.

    A model request makes its own run's context current, so for an internal agent, such as a judge or a summarizer,
    this is the internal agent's own route, not the route of the run it works for.
    """
    run = get_current_run_context()
    assert run is not None
    return run.network.proxy


@dataclass(frozen=True)
class Recorded:
    """One request line and header set the local proxy received."""

    method: str
    target: str
    headers: dict[str, str]

    @property
    def host(self) -> str:
        return self.headers.get('host', '')


@dataclass
class ProxyServer:
    """A local HTTP proxy that records every request and forwards it to a mapped origin.

    `origins` maps the `(host, port)` a request names to the `(host, port)` actually serving it, so a test can use a
    name nothing resolves. A `connect_status` other than 200 refuses every `CONNECT`, which is how a proxy that
    denies a destination answers. With an `ssl_context` the proxy itself is reached over TLS, as an `https://` proxy.
    """

    origins: dict[tuple[str, int], tuple[str, int]]
    connect_status: int = 200
    ssl_context: ssl.SSLContext | None = None
    requests: list[Recorded] = field(default_factory=list[Recorded])
    connections: set[asyncio.Task[None]] = field(default_factory=set[asyncio.Task[None]])
    server: asyncio.Server | None = None
    port: int = 0

    @property
    def url(self) -> str:
        return f'{"http" if self.ssl_context is None else "https"}://127.0.0.1:{self.port}'

    async def start(self) -> ProxyServer:
        self.server = await asyncio.start_server(self._accepted, '127.0.0.1', 0, ssl=self.ssl_context)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def stop(self) -> None:
        assert self.server is not None
        self.server.close()
        await asyncio.gather(*self.connections, return_exceptions=True)
        self.connections.clear()
        await self.server.wait_closed()
        self.server = None

    def _accepted(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.create_task(self._handle(reader, writer), name='local-proxy-connection')
        self.connections.add(task)
        task.add_done_callback(self.connections.discard)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            method, target, headers = _parse_head(await _read_head(reader))
            self.requests.append(Recorded(method, target, headers))
            if method == 'CONNECT':
                writer.write(f'HTTP/1.1 {self.connect_status} Denied\r\n\r\n'.encode())
                await writer.drain()
            else:
                await self._forward(writer, method, target, headers)
        # `ValueError`: a request target the proxy cannot parse, which it drops like any real proxy would.
        except (ConnectionResetError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ValueError):
            pass
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    async def _forward(self, writer: asyncio.StreamWriter, method: str, target: str, headers: dict[str, str]) -> None:
        parsed = urlsplit(target)
        port = parsed.port or 80
        upstream_reader, upstream_writer = await asyncio.open_connection(*self.origins[(parsed.hostname or '', port)])
        path = parsed.path or '/'
        forwarded = {
            name: value for name, value in headers.items() if name not in ('proxy-authorization', 'proxy-connection')
        }
        forwarded['host'] = f'{parsed.hostname}:{port}' if port != 80 else str(parsed.hostname)
        head = f'{method} {path} HTTP/1.1\r\n' + ''.join(f'{name}: {value}\r\n' for name, value in forwarded.items())
        upstream_writer.write(head.encode('latin-1') + b'\r\n')
        await upstream_writer.drain()
        try:
            while chunk := await upstream_reader.read(65_536):
                writer.write(chunk)
                await writer.drain()
        finally:
            upstream_writer.close()


async def _read_head(reader: asyncio.StreamReader) -> bytes:
    return await reader.readuntil(b'\r\n\r\n')


def _parse_head(head: bytes) -> tuple[str, str, dict[str, str]]:
    lines = head.decode('latin-1').split('\r\n')
    method, target, _ = lines[0].split(' ', 2)
    headers: dict[str, str] = {}
    for line in lines[1:]:
        name, separator, value = line.partition(':')
        if separator:
            key, value = name.strip().lower(), value.strip()
            # A repeated header is joined, as HTTP combines it, so a test sees a header sent twice.
            headers[key] = f'{headers[key]}, {value}' if key in headers else value
    return method, target, headers


@dataclass
class Origin:
    """An HTTP server standing in for the remote end, with the pages it serves and the paths it was asked for."""

    pages: dict[str, bytes] = field(
        default_factory=lambda: {'/hello': b'<html><body><p>proxied hello</p></body></html>'}
    )
    redirects: dict[str, str] = field(default_factory=dict[str, str])
    hits: list[str] = field(default_factory=list[str])
    received_headers: list[dict[str, str]] = field(default_factory=list[dict[str, str]])
    server: asyncio.Server | None = None
    port: int = 0

    async def start(self) -> Origin:
        self.server = await asyncio.start_server(self._handle, '127.0.0.1', 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def stop(self) -> None:
        assert self.server is not None
        self.server.close()
        await self.server.wait_closed()
        self.server = None

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            _, target, headers = _parse_head(await _read_head(reader))
            self.hits.append(target)
            self.received_headers.append(headers)
            if location := self.redirects.get(target):
                writer.write(
                    f'HTTP/1.1 302 Found\r\nlocation: {location}\r\ncontent-length: 0\r\n\r\n'.encode('latin-1')
                )
            else:
                body = self.pages.get(target, b'<html><body><p>default</p></body></html>')
                writer.write(
                    b'HTTP/1.1 200 OK\r\ncontent-type: text/html\r\n'
                    + f'content-length: {len(body)}\r\n\r\n'.encode()
                    + body
                )
            await writer.drain()
        except (ConnectionResetError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()


@asynccontextmanager
async def proxied_origin(
    *,
    connect_status: int = 200,
    origin_host: str = 'origin.internal',
    proxy_ssl_context: ssl.SSLContext | None = None,
) -> AsyncGenerator[tuple[ProxyServer, Origin]]:
    """Start an origin and a proxy that reaches it under `origin_host`, and yield both."""
    origin = await Origin().start()
    proxy = ProxyServer(
        {(origin_host, 80): ('127.0.0.1', origin.port), (origin_host, 443): ('127.0.0.1', origin.port)},
        connect_status=connect_status,
        ssl_context=proxy_ssl_context,
    )
    await proxy.start()
    try:
        yield proxy, origin
    finally:
        await proxy.stop()
        await origin.stop()
