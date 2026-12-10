"""Tests for routing launched `PlaywrightBrowser` and `CDPBrowser` sessions through an `EgressProxy`.

Every test exercises the public capability, session, and toolset surface (`PlaywrightBrowser`,
`PlaywrightBrowserSession`, `CDPBrowser`, `CDPBrowserToolset`, and `Agent(..., capabilities=[Egress(...), ...])`),
intercepting the external browser drivers (`playwright.async_api.PlaywrightContextManager` and `anyio.open_process`) so
no browser binary starts while the real loopback SOCKS5 tunnels and upstream HTTP `CONNECT` / SOCKS5 proxy handshakes
run end to end.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import ipaddress
import ssl
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from typing import get_args

import anyio
import pytest

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai._egress import set_current_egress_proxy
from pydantic_ai.capabilities import Egress, EgressProxy
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from tests.conftest import try_import

with try_import():
    # Module level: a first import inside a test would block the event loop.
    from pydantic_ai_harness.playwright import PlaywrightBrowserSession as SharedPlaywrightSession

PLAYWRIGHT_INSTALLED = importlib.util.find_spec('playwright') is not None
WEBSOCKETS_INSTALLED = importlib.util.find_spec('websockets') is not None

SOCKS5_CONNECTED = b'\x05\x00\x00\x01\x00\x00\x00\x00\x00\x00'
SOCKS5_NOT_ALLOWED = b'\x05\x02\x00\x01\x00\x00\x00\x00\x00\x00'
PRIVATE_ADDRESS_BLOCKED = 'blocked private or link-local address'
MAX_INTERIM_HEADS = 5


async def _read_head(reader: asyncio.StreamReader) -> bytes:
    return await reader.readuntil(b'\r\n\r\n')


def _parse_head(head: bytes) -> tuple[str, str, dict[str, str]]:
    lines = head.decode('latin-1').split('\r\n')
    method, target, _ = lines[0].split(' ', 2)
    headers: dict[str, str] = {}
    for line in lines[1:]:
        name, separator, value = line.partition(':')
        if separator:
            headers[name.strip().lower()] = value.strip()
    return method, target, headers


async def _pipe(source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
    with suppress(OSError):
        while chunk := await source.read(65_536):
            sink.write(chunk)
            await sink.drain()


async def _relay(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, route: tuple[str, int]) -> None:
    upstream_reader, upstream_writer = await asyncio.open_connection(*route)
    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(_pipe(reader, upstream_writer))
            group.create_task(_pipe(upstream_reader, writer))
    finally:
        upstream_writer.close()


class Server:
    """Shared lifecycle for the local upstream proxy and origin stand-ins."""

    scheme = 'http'

    def __init__(self) -> None:
        self.connections: set[asyncio.Task[None]] = set()
        self.server: asyncio.Server | None = None
        self.port = 0

    @property
    def url(self) -> str:
        return f'{self.scheme}://127.0.0.1:{self.port}'

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._accepted, '127.0.0.1', 0)
        self.port = self.server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        assert self.server is not None
        self.server.close()
        for task in list(self.connections):
            task.cancel()
        await asyncio.gather(*self.connections, return_exceptions=True)
        self.connections.clear()
        await self.server.wait_closed()
        self.server = None

    def _accepted(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.create_task(self._handle(reader, writer), name=type(self).__name__)
        self.connections.add(task)
        task.add_done_callback(self.connections.discard)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:  # pragma: no cover
        raise NotImplementedError


@dataclass
class EchoServer(Server):
    """Reads bytes and echoes them back."""

    received: list[bytes] = field(default_factory=list[bytes])

    def __post_init__(self) -> None:
        Server.__init__(self)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while chunk := await reader.read(65_536):
                self.received.append(chunk)
                writer.write(chunk)
                await writer.drain()
        except (ConnectionResetError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()


@dataclass
class ConnectProxy(Server):
    """Local `http://` `CONNECT` proxy that records requests and opens or refuses the tunnel."""

    route: tuple[str, int]
    status: int = 200
    interim_heads: bytes = b''
    requests: list[tuple[str, dict[str, str]]] = field(default_factory=list[tuple[str, dict[str, str]]])

    def __post_init__(self) -> None:
        Server.__init__(self)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            method, target, headers = _parse_head(await _read_head(reader))
            assert method == 'CONNECT'
            self.requests.append((target, headers))
            if self.interim_heads:
                writer.write(self.interim_heads)
                await writer.drain()
            if not 200 <= self.status < 300:
                writer.write(f'HTTP/1.1 {self.status} Denied\r\n\r\n'.encode())
                await writer.drain()
                return
            writer.write(f'HTTP/1.1 {self.status} Connection established\r\n\r\n'.encode())
            await writer.drain()
            await _relay(reader, writer, self.route)
        except (ConnectionResetError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()


@dataclass
class Socks5Proxy(Server):
    """Local `socks5://` proxy that records `(address_type, host, port)` and opens or refuses the tunnel."""

    route: tuple[str, int]
    credentials: tuple[str, str] | None = None
    reply: int = 0
    scheme = 'socks5'
    requests: list[tuple[int, str, int]] = field(default_factory=list[tuple[int, str, int]])
    authenticated: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])

    def __post_init__(self) -> None:
        Server.__init__(self)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await self._greet(reader, writer)
            await self._connect(reader, writer)
        except (ConnectionResetError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    async def _greet(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        version, count = await reader.readexactly(2)
        assert version == 5
        methods = await reader.readexactly(count)
        if self.credentials is None:
            assert list(methods) == [0]
            writer.write(b'\x05\x00')
            await writer.drain()
            return
        assert list(methods) == [2]
        writer.write(b'\x05\x02')
        await writer.drain()
        _, user_length = await reader.readexactly(2)
        user = (await reader.readexactly(user_length)).decode()
        password_length = (await reader.readexactly(1))[0]
        password = (await reader.readexactly(password_length)).decode()
        self.authenticated.append((user, password))
        assert (user, password) == self.credentials
        writer.write(b'\x01\x00')
        await writer.drain()

    async def _connect(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        _, command, _, address_type = await reader.readexactly(4)
        assert command == 1
        host = await _read_socks5_host(reader, address_type)
        port = int.from_bytes(await reader.readexactly(2))
        self.requests.append((address_type, host, port))
        if self.reply != 0:
            writer.write(bytes((5, self.reply, 0, 1)) + bytes(6))
            await writer.drain()
            return
        writer.write(bytes((5, 0, 0, 1)) + bytes(6))
        await writer.drain()
        await _relay(reader, writer, self.route)


async def _read_socks5_host(reader: asyncio.StreamReader, address_type: int) -> str:
    if address_type == 1:
        return str(ipaddress.IPv4Address(await reader.readexactly(4)))
    if address_type == 3:
        return (await reader.readexactly((await reader.readexactly(1))[0])).decode()
    assert address_type == 4
    return str(ipaddress.IPv6Address(await reader.readexactly(16)))


@dataclass
class ScriptedProxy(Server):
    """Answers every connection with one scripted byte reply or an EOF hangup."""

    reply: bytes = b''
    hangup: bool = False

    def __post_init__(self) -> None:
        Server.__init__(self)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            if self.hangup:
                await reader.readuntil(b'\r\n\r\n')
                return
            writer.write(self.reply)
            await writer.drain()
            await reader.read()
        except (ConnectionResetError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()


@asynccontextmanager
async def scripted_proxy(reply: bytes = b'', *, hangup: bool = False) -> AsyncGenerator[ScriptedProxy]:
    server = ScriptedProxy(reply=reply, hangup=hangup)
    await server.start()
    try:
        yield server
    finally:
        await server.stop()


@asynccontextmanager
async def echo() -> AsyncGenerator[EchoServer]:
    server = EchoServer()
    await server.start()
    try:
        yield server
    finally:
        await server.stop()


@asynccontextmanager
async def connect_proxy(
    route: tuple[str, int], *, status: int = 200, interim_heads: bytes = b''
) -> AsyncGenerator[ConnectProxy]:
    server = ConnectProxy(route, status=status, interim_heads=interim_heads)
    await server.start()
    try:
        yield server
    finally:
        await server.stop()


@asynccontextmanager
async def socks5_proxy(
    route: tuple[str, int], *, credentials: tuple[str, str] | None = None, reply: int = 0
) -> AsyncGenerator[Socks5Proxy]:
    server = Socks5Proxy(route, credentials=credentials, reply=reply)
    await server.start()
    try:
        yield server
    finally:
        await server.stop()


async def socks5_connect(
    port: int, host: str, target_port: int, *, atyp: int = 3
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, bytes]:
    """Ask the loopback SOCKS5 listener on `port` for `host`:`target_port`, and return its streams and reply."""
    reader, writer = await asyncio.open_connection('127.0.0.1', port)
    writer.write(b'\x05\x01\x00')
    await writer.drain()
    assert await reader.readexactly(2) == b'\x05\x00'
    if atyp == 1:
        address = b'\x01' + ipaddress.IPv4Address(host).packed
    elif atyp == 4:
        address = b'\x04' + ipaddress.IPv6Address(host).packed
    else:
        name = host.encode('ascii')
        address = b'\x03' + bytes((len(name),)) + name
    writer.write(b'\x05\x01\x00' + address + target_port.to_bytes(2, 'big'))
    await writer.drain()
    reply = await reader.readexactly(10)
    return reader, writer, reply


def _tunnel_ports(flags: Sequence[str]) -> tuple[int, int]:
    (proxy_flag,) = [flag for flag in flags if flag.startswith('--proxy-server=')]
    http_port = int(proxy_flag.split('http=socks5://127.0.0.1:')[1].split(';')[0])
    ws_port = int(proxy_flag.split('socks=socks5://127.0.0.1:')[1])
    return http_port, ws_port


class FakeCDPSession:
    def on(self, event: str, handler: object) -> None:
        return None

    async def send(self, method: str, params: object = None) -> dict[str, object]:
        replies: dict[str, dict[str, object]] = {
            'Target.getTargetInfo': {'targetInfo': {'targetId': 'page', 'browserContextId': 'context'}},
            'Page.getFrameTree': {'frameTree': {'frame': {'id': 'frame'}}},
        }
        return replies.get(method, {})


def _install_fake_playwright(
    monkeypatch: pytest.MonkeyPatch, *, fail_launch: bool = False
) -> tuple[list[list[str]], list[str], list[str]]:
    import playwright.async_api as playwright_api

    attempts: list[list[str]] = []
    installed_routes: list[str] = []
    installed_ws_routes: list[str] = []

    class FakePage:
        url = 'about:blank'
        frames: Sequence[object] = ()

        def on(self, event: str, handler: object) -> None:
            return None

    class FakeContext:
        pages: Sequence[FakePage] = ()

        async def new_cdp_session(self, page: object) -> FakeCDPSession:
            return FakeCDPSession()

        async def route(self, pattern: str, handler: object) -> None:
            installed_routes.append(pattern)

        async def route_web_socket(self, pattern: str, handler: object) -> None:
            installed_ws_routes.append(pattern)

        async def add_init_script(self, *, script: str) -> None:
            return None

        async def new_page(self) -> FakePage:
            return FakePage()

    class FakeBrowser:
        contexts: Sequence[FakeContext] = ()

        async def new_context(self, **kwargs: object) -> FakeContext:
            return FakeContext()

        async def new_browser_cdp_session(self) -> FakeCDPSession:
            return FakeCDPSession()

        async def close(self) -> None:
            return None

    class FakeChromium:
        executable_path = __file__

        async def launch(self, *, args: Sequence[str] = (), **kwargs: object) -> FakeBrowser:
            attempts.append(list(args))
            if fail_launch:
                raise RuntimeError('stop here: launch failed')
            return FakeBrowser()

    class FakeDriver:
        chromium = FakeChromium()

    async def fake_aenter(self: object) -> object:
        return FakeDriver()

    async def fake_aexit(self: object, *args: object) -> None:
        return None

    monkeypatch.setattr(playwright_api.PlaywrightContextManager, '__aenter__', fake_aenter)
    monkeypatch.setattr(playwright_api.PlaywrightContextManager, '__aexit__', fake_aexit)
    return attempts, installed_routes, installed_ws_routes


@pytest.mark.skipif(not PLAYWRIGHT_INSTALLED, reason='playwright is not installed')
class TestPlaywrightBrowser:
    def test_cdp_url_rejects_proxy_unless_opted_out_with_false(self) -> None:
        from pydantic_ai_harness.playwright import PlaywrightBrowser

        with pytest.raises(UserError, match='cdp_url'):
            PlaywrightBrowser(cdp_url='http://localhost:9222', proxy='http://127.0.0.1:4750')

        browser = PlaywrightBrowser(cdp_url='http://localhost:9222', proxy=False)
        assert browser.proxy is False
        positional = PlaywrightBrowser(False, ['example.com'])
        assert positional.headless is False
        assert positional.allowed_domains == ['example.com']

    async def test_run_egress_proxy_rejects_attached_cdp_url_at_session_start(self) -> None:
        from pydantic_ai_harness.playwright import PlaywrightBrowserSession

        agent = Agent(TestModel(), capabilities=[Egress('http://127.0.0.1:1')])

        @agent.tool_plain
        async def attach() -> str:
            async with PlaywrightBrowserSession(cdp_url='http://localhost:9222') as session:
                await session.ensure_page()
            return 'unreachable'  # pragma: no cover

        with pytest.raises(UserError, match='cdp_url'):
            await agent.run('open')

    async def test_launched_session_routes_http_and_websocket_tunnels_and_enforces_domain_and_metadata_rules(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pydantic_ai_harness.playwright import EgressPolicy, EgressRequest, PlaywrightBrowserSession, RequestKind

        attempts, installed_routes, installed_ws_routes = _install_fake_playwright(monkeypatch)
        early_hints = b'HTTP/1.1 103 Early Hints\r\nLink: </a.css>; rel=preload\r\n\r\n'

        async with (
            echo() as origin,
            connect_proxy(('127.0.0.1', origin.port), status=204, interim_heads=early_hints) as upstream,
        ):
            proxy = EgressProxy(
                f'http://user:p%40ss@127.0.0.1:{upstream.port}',
                headers={'X-Egress-Token': 'secret'},
            )
            policy = EgressPolicy(allowed_domains=['allowed.internal'], blocked_domains=['blocked.internal'])
            async with PlaywrightBrowserSession(policy=policy, proxy=proxy) as session:
                assert await session.decide(EgressRequest(url='http://allowed.internal/x', kind='navigation')) is None
                assert (
                    await session.decide(EgressRequest(url='http://cdn.internal/x', kind='navigation'))
                    == 'domain not in allowed_domains'
                )
                assert await session.decide(EgressRequest(url='http://cdn.internal/app.js', kind='subresource')) is None
                assert (
                    await session.decide(EgressRequest(url='http://169.254.169.254/x', kind='navigation'))
                    == PRIVATE_ADDRESS_BLOCKED
                )
                assert (
                    await session.decide(EgressRequest(url='http://[fd00:ec2::254%25eth0]/x', kind='navigation'))
                    == PRIVATE_ADDRESS_BLOCKED
                )
                await session.ensure_page()
                assert installed_routes == ['**/*']
                assert installed_ws_routes == []

                (launch_flags,) = attempts
                assert '--proxy-bypass-list=<-loopback>' in launch_flags
                assert '--force-webrtc-ip-handling-policy=disable_non_proxied_udp' in launch_flags
                assert '--webrtc-ip-handling-policy=disable_non_proxied_udp' in launch_flags
                assert '--disable-quic' in launch_flags
                assert '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1' in launch_flags
                http_port, ws_port = _tunnel_ports(launch_flags)

                for metadata_host in (
                    '169.254.169.254',
                    '2852039166',
                    '0xa9fea9fe',
                    '100.100.100.200',
                    'fd00:ec2::254',
                    '::ffff:169.254.169.254',
                ):
                    _, meta_writer, meta_reply = await socks5_connect(http_port, metadata_host, 80)
                    assert meta_reply == SOCKS5_NOT_ALLOWED
                    meta_writer.close()
                    await meta_writer.wait_closed()

                for bad_host, bad_port in (('', 443), ('bad/path', 443), ('bad host.test', 443), ('ok.test', 0)):
                    bad_reader, bad_writer, bad_reply = await socks5_connect(http_port, bad_host, bad_port)
                    assert bad_reply == SOCKS5_NOT_ALLOWED
                    bad_writer.close()
                    await bad_writer.wait_closed()
                    assert await bad_reader.read() == b''

                _, offlist_ws, offlist_ws_reply = await socks5_connect(ws_port, 'cdn.internal', 443)
                assert offlist_ws_reply == SOCKS5_NOT_ALLOWED
                offlist_ws.close()
                await offlist_ws.wait_closed()

                ws_reader, ws_writer, ws_reply = await socks5_connect(ws_port, 'allowed.internal', 443)
                assert ws_reply == SOCKS5_CONNECTED
                ws_writer.write(b'ws-ping')
                await ws_writer.drain()
                assert await ws_reader.readexactly(7) == b'ws-ping'
                ws_writer.close()
                await ws_writer.wait_closed()

                _, blocked_http, blocked_http_reply = await socks5_connect(http_port, 'blocked.internal', 80)
                assert blocked_http_reply == SOCKS5_NOT_ALLOWED
                blocked_http.close()
                await blocked_http.wait_closed()

                cdn_reader, cdn_writer, cdn_reply = await socks5_connect(http_port, 'cdn.internal', 80)
                assert cdn_reply == SOCKS5_CONNECTED
                cdn_writer.write(b'http-ping')
                await cdn_writer.drain()
                assert await cdn_reader.readexactly(9) == b'http-ping'
                cdn_writer.close()
                await cdn_writer.wait_closed()

                _, ipv6_writer, ipv6_reply = await socks5_connect(http_port, '::1', 443, atyp=4)
                assert ipv6_reply == SOCKS5_CONNECTED
                ipv6_writer.close()
                await ipv6_writer.wait_closed()

            # Full `allowlist_reach` locks down the HTTP tunnel to `allowed_domains` as well.
            attempts.clear()
            locked_policy = EgressPolicy(
                allowed_domains=['allowed.internal'],
                allowlist_reach=frozenset(get_args(RequestKind)),
            )
            async with PlaywrightBrowserSession(policy=locked_policy, proxy=upstream.url) as locked_session:
                await locked_session.ensure_page()
                locked_http_port, _ = _tunnel_ports(attempts[0])

                _, refused_cdn, refused_cdn_reply = await socks5_connect(locked_http_port, 'cdn.internal', 80)
                assert refused_cdn_reply == SOCKS5_NOT_ALLOWED
                refused_cdn.close()
                await refused_cdn.wait_closed()

                _, allowed_http, allowed_http_reply = await socks5_connect(locked_http_port, 'allowed.internal', 80)
                assert allowed_http_reply == SOCKS5_CONNECTED
                allowed_http.close()
                await allowed_http.wait_closed()

        assert [target for target, _ in upstream.requests] == [
            'allowed.internal:443',
            'cdn.internal:80',
            '[::1]:443',
            'allowed.internal:80',
        ]
        first_headers = upstream.requests[0][1]
        assert first_headers['x-egress-token'] == 'secret'
        assert first_headers['proxy-authorization'] == 'Basic ' + base64.b64encode(b'user:p@ss').decode()
        assert origin.received == [b'ws-ping', b'http-ping']

    async def test_connect_and_socks5_upstream_handshakes_and_failure_modes_fail_closed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pydantic_ai_harness.playwright import PlaywrightBrowserSession

        attempts, _, _ = _install_fake_playwright(monkeypatch)

        async def probe_once(proxy: EgressProxy | str, host: str = 'origin.internal', *, atyp: int = 3) -> bytes:
            attempts.clear()
            async with PlaywrightBrowserSession(proxy=proxy) as session:
                await session.ensure_page()
                http_port, _ = _tunnel_ports(attempts[0])
                _, writer, reply = await socks5_connect(http_port, host, 443, atyp=atyp)
                writer.close()
                await writer.wait_closed()
                return reply

        # Explicit `Proxy-Authorization` header overrides URL userinfo.
        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as http_proxy:
            assert (
                await probe_once(
                    EgressProxy(
                        f'http://user:pw@127.0.0.1:{http_proxy.port}',
                        headers={'Proxy-Authorization': 'Bearer tok'},
                    )
                )
                == SOCKS5_CONNECTED
            )
        assert http_proxy.requests[0][1]['proxy-authorization'] == 'Bearer tok'

        # Upstream HTTP `CONNECT` 403 refusal, hangup, oversized head, malformed status, and >5 interim 1xx heads.
        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port), status=403) as denied_proxy:
            assert await probe_once(denied_proxy.url) == SOCKS5_NOT_ALLOWED
        async with scripted_proxy(hangup=True) as hangup_proxy:
            assert await probe_once(hangup_proxy.url) == SOCKS5_NOT_ALLOWED
        oversized = b'HTTP/1.1 200 OK\r\n' + (b'X-Pad: ' + b'a' * 200 + b'\r\n') * 200
        async with scripted_proxy(oversized) as huge_proxy:
            assert await probe_once(huge_proxy.url) == SOCKS5_NOT_ALLOWED
        async with scripted_proxy(b'HTTP/1.1 bad\r\n\r\n') as malformed_proxy:
            assert await probe_once(malformed_proxy.url) == SOCKS5_NOT_ALLOWED
        async with scripted_proxy(b'HTTP/1.1 103 Early Hints\r\n\r\n' * (MAX_INTERIM_HEADS + 1)) as loop_1xx_proxy:
            assert await probe_once(loop_1xx_proxy.url) == SOCKS5_NOT_ALLOWED

        # Upstream SOCKS5: domain names (`ATYP=3`), IPv4 (`ATYP=1`), IPv6 (`ATYP=4`), multi-byte UTF-8 auth, and refusals.
        async with (
            echo() as origin,
            socks5_proxy(('127.0.0.1', origin.port), credentials=('üser', 'p@ss')) as authed_socks,
        ):
            auth_url = f'socks5h://%C3%BCser:p%40ss@127.0.0.1:{authed_socks.port}'
            assert await probe_once(auth_url, 'origin.internal', atyp=3) == SOCKS5_CONNECTED
        assert authed_socks.authenticated == [('üser', 'p@ss')]
        assert authed_socks.requests == [(3, 'origin.internal', 443)]

        async with echo() as origin, socks5_proxy(('127.0.0.1', origin.port)) as plain_socks:
            assert await probe_once(plain_socks.url, '192.0.2.1', atyp=1) == SOCKS5_CONNECTED
            assert await probe_once(plain_socks.url, '::1', atyp=4) == SOCKS5_CONNECTED
        assert plain_socks.requests == [(1, '192.0.2.1', 443), (4, '::1', 443)]

        async with echo() as origin, socks5_proxy(('127.0.0.1', origin.port), reply=2) as refused_socks:
            assert await probe_once(refused_socks.url) == SOCKS5_NOT_ALLOWED

        # SOCKS5 protocol errors: non-SOCKS5 greeting, auth downgrade (`\x05\x00` when credentials set),
        # unexpected auth request (`\x05\x02` when no credentials set), >255-byte UTF-8 credentials, and bad credentials.
        for raw_reply, creds in (
            (b'\x04\x00', ''),
            (b'\x05\x00', 'user:pw@'),
            (b'\x05\x02', ''),
            (b'\x05\x02', f'{"ü" * 200}:pw@'),
            (b'\x05\x02\x01\x01', 'user:pw@'),
        ):
            async with scripted_proxy(raw_reply) as bad_socks:
                assert await probe_once(f'socks5://{creds}127.0.0.1:{bad_socks.port}') == SOCKS5_NOT_ALLOWED

        # SOCKS5 CONNECT reply address forms (IPv4=1, domain=3, IPv6=4, unknown=7).
        for reply_bytes, expected in (
            (b'\x05\x00\x05\x00\x00\x01' + bytes(6), SOCKS5_CONNECTED),
            (b'\x05\x00\x05\x00\x00\x03\x05hello\x00\x50', SOCKS5_CONNECTED),
            (b'\x05\x00\x05\x00\x00\x04' + bytes(18), SOCKS5_CONNECTED),
            (b'\x05\x00\x05\x00\x00\x07', SOCKS5_NOT_ALLOWED),
        ):
            async with scripted_proxy(reply_bytes) as addr_socks:
                assert await probe_once(f'socks5://127.0.0.1:{addr_socks.port}') == expected

    async def test_https_proxy_tls_verification_uts46_host_and_default_port(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pydantic_ai_harness.playwright import PlaywrightBrowserSession

        attempts, _, _ = _install_fake_playwright(monkeypatch)
        real_open = asyncio.open_connection
        dialed: list[tuple[str, int, object, object]] = []

        async def intercept_upstream(
            host: str, port: int, *, ssl: object = None, server_hostname: object = None
        ) -> object:
            if host == '127.0.0.1':
                return await real_open(host, port)
            dialed.append((host, port, ssl, server_hostname))
            raise OSError('stop upstream dial')

        monkeypatch.setattr(asyncio, 'open_connection', intercept_upstream)

        async def trigger(proxy: EgressProxy) -> bytes:
            attempts.clear()
            async with PlaywrightBrowserSession(proxy=proxy) as session:
                await session.ensure_page()
                http_port, _ = _tunnel_ports(attempts[0])
                _, writer, reply = await socks5_connect(http_port, 'a.test', 443)
                writer.close()
                await writer.wait_closed()
                return reply

        custom_ctx = ssl.create_default_context()
        assert await trigger(EgressProxy('https://faß.example:3128', verify=custom_ctx)) == SOCKS5_NOT_ALLOWED
        assert dialed[-1] == ('xn--fa-hia.example', 3128, custom_ctx, 'xn--fa-hia.example')

        assert await trigger(EgressProxy('https://proxy.internal:3128', verify=True)) == SOCKS5_NOT_ALLOWED
        true_ctx = dialed[-1][2]
        assert isinstance(true_ctx, ssl.SSLContext)
        assert true_ctx.verify_mode is ssl.CERT_REQUIRED and true_ctx.check_hostname is True

        assert await trigger(EgressProxy('https://proxy.internal:3128', verify=False)) == SOCKS5_NOT_ALLOWED
        false_ctx = dialed[-1][2]
        assert isinstance(false_ctx, ssl.SSLContext)
        assert false_ctx.verify_mode is ssl.CERT_NONE and false_ctx.check_hostname is False

        assert (
            await trigger(EgressProxy('https://proxy.internal:3128', verify='/nonexistent/missing-ca-bundle'))
            == SOCKS5_NOT_ALLOWED
        )

        assert await trigger(EgressProxy('socks5h://proxy.internal')) == SOCKS5_NOT_ALLOWED
        assert dialed[-1] == ('proxy.internal', 1080, None, None)

    async def test_run_egress_inheritance_proxy_false_opt_out_custom_policy_and_retried_launch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pydantic_ai_harness.playwright import (
            EgressPolicy,
            EgressRequest,
            PlaywrightBrowser,
            PlaywrightBrowserSession,
            PlaywrightBrowserToolset,
        )

        class StatefulPathPolicy(EgressPolicy):
            denied_path: str

            def __init__(self, denied_path: str) -> None:
                super().__init__(allowed_domains=['internal.corp'], block_private_addresses=True)
                object.__setattr__(self, 'denied_path', denied_path)

            def refuse(self, request: EgressRequest) -> str | None:
                if self.denied_path in request.url:
                    return 'denied path'
                return super().refuse(request)

        class NoWebSocketsPolicy(EgressPolicy):
            def refuse(self, request: EgressRequest) -> str | None:
                if request.resource_type == 'websocket':
                    return 'websockets disabled'
                return super().refuse(request)

        # Direct-mode `EgressPolicy` stays untouched when no proxy is configured.
        assert (
            EgressPolicy(block_private_addresses=False).refuse(
                EgressRequest(url='http://169.254.169.254/', kind='navigation')
            )
            is None
        )

        attempts, installed_routes, installed_ws_routes = _install_fake_playwright(monkeypatch)
        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as upstream:
            agent = Agent(TestModel(), capabilities=[Egress(upstream.url)])

            @agent.tool_plain
            async def exercise() -> str:
                async with PlaywrightBrowserSession(policy=StatefulPathPolicy('/private')) as inherited:
                    assert await inherited.decide(EgressRequest(url='about:blank', kind='navigation')) is None
                    assert await inherited.decide(EgressRequest(url='data:text/plain,ok', kind='subresource')) is None
                    assert (
                        await inherited.decide(EgressRequest(url='http://internal.corp/private', kind='navigation'))
                        == 'denied path'
                    )
                    assert (
                        await inherited.decide(EgressRequest(url='http://10.0.0.5/asset.js', kind='subresource'))
                        is None
                    )
                    assert (
                        await inherited.decide(EgressRequest(url='http://169.254.169.254/x', kind='navigation'))
                        == PRIVATE_ADDRESS_BLOCKED
                    )

                # Custom `refuse()` rejecting `resource_type='websocket'` runs on the WebSocket tunnel only, not HTTP.
                attempts.clear()
                async with PlaywrightBrowserSession(policy=NoWebSocketsPolicy()) as ws_scoped:
                    await ws_scoped.ensure_page()
                    http_port, ws_port = _tunnel_ports(attempts[0])
                    _, http_w, http_r = await socks5_connect(http_port, 'example.com', 80)
                    assert http_r == SOCKS5_CONNECTED
                    http_w.close()
                    await http_w.wait_closed()

                    _, ws_w, ws_r = await socks5_connect(ws_port, 'example.com', 443)
                    assert ws_r == SOCKS5_NOT_ALLOWED
                    ws_w.close()
                    await ws_w.wait_closed()

                # `proxy=False` opts out of the run's `Egress`, restoring direct private-IP blocking and WS route guard.
                attempts.clear()
                installed_routes.clear()
                installed_ws_routes.clear()
                async with PlaywrightBrowserSession(proxy=False) as opted_out:
                    assert (
                        await opted_out.decide(EgressRequest(url='http://10.0.0.5/x', kind='navigation'))
                        == PRIVATE_ADDRESS_BLOCKED
                    )
                    await opted_out.ensure_page()
                    assert not any(arg.startswith('--proxy-server=') for arg in attempts[0])
                    assert installed_ws_routes == ['**/*']
                return 'ok'

            await agent.run('check')

            # A session already launched without a proxy keeps its direct-mode policy and refuses reuse under `Egress`
            # across both page-acquiring (`ensure_page`) and session-only (`console_messages`) operations.
            async with PlaywrightBrowserSession() as prelaunched:
                await prelaunched.ensure_page()
                prelaunched_toolset: PlaywrightBrowserToolset[None] = PlaywrightBrowserToolset(session=prelaunched)
                reuse_agent = Agent(TestModel(), capabilities=[Egress(upstream.url)])

                @reuse_agent.tool_plain
                async def reuse() -> str:
                    assert (
                        await prelaunched.decide(EgressRequest(url='http://10.0.0.5/x', kind='navigation'))
                        == PRIVATE_ADDRESS_BLOCKED
                    )
                    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
                    tools = await prelaunched_toolset.get_tools(ctx)
                    with pytest.raises(UserError, match='already bound to a different egress proxy'):
                        await prelaunched_toolset.call_tool('console_messages', {}, ctx, tools['console_messages'])
                    await prelaunched.ensure_page()
                    return 'unreachable'  # pragma: no cover

                with pytest.raises(UserError, match='already bound to a different egress proxy'):
                    await reuse_agent.run('reuse')

        # Instructions omit `(private/internal addresses blocked)` in proxy mode and retain it in direct mode.
        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
        proxied_instructions = PlaywrightBrowser(proxy='http://127.0.0.1:4750').get_instructions()(ctx)
        assert proxied_instructions is not None and '(private/internal addresses blocked)' not in proxied_instructions
        direct_instructions = PlaywrightBrowser().get_instructions()(ctx)
        assert direct_instructions is not None and '(private/internal addresses blocked)' in direct_instructions

        # A retried launch reuses the already-opened tunnel ports instead of leaking a second pair.
        failed_attempts, _, _ = _install_fake_playwright(monkeypatch, fail_launch=True)
        async with PlaywrightBrowserSession(proxy='http://127.0.0.1:4750') as failing_session:
            for _ in range(2):
                with pytest.raises(RuntimeError, match='launch failed'):
                    await failing_session.ensure_page()
        assert len(failed_attempts) == 2
        assert {flag for flags in failed_attempts for flag in flags if flag.startswith('--proxy-server=')} and (
            len({flag for flags in failed_attempts for flag in flags if flag.startswith('--proxy-server=')}) == 1
        )

    async def test_a_shared_session_refuses_a_concurrent_first_use_on_another_egress_route(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Both callers pass the first route check before a page exists, so the one that waits is checked again."""
        attempts, _, _ = _install_fake_playwright(monkeypatch)
        refused: list[str] = []

        async with SharedPlaywrightSession() as session:

            async def use(proxy: EgressProxy | None) -> None:
                with set_current_egress_proxy(proxy) if proxy is not None else nullcontext():
                    try:
                        await session.ensure_page()
                    except UserError as e:
                        refused.append(str(e))

            async with anyio.create_task_group() as tg:
                tg.start_soon(use, EgressProxy('http://127.0.0.1:4750'))
                tg.start_soon(use, None)

        assert len(attempts) == 1
        assert len(refused) == 1 and 'already bound to a different egress proxy' in refused[0]


@pytest.mark.skipif(not WEBSOCKETS_INSTALLED, reason='websockets is not installed')
class TestCDPBrowser:
    def test_proxy_url_coercion_and_invalid_scheme_validation(self) -> None:
        from pydantic_ai_harness.cdp_browser import CDPBrowser

        browser = CDPBrowser(proxy='socks5://127.0.0.1:1080')
        assert isinstance(browser.proxy, EgressProxy)
        assert browser.proxy.url == 'socks5://127.0.0.1:1080'

        with pytest.raises(UserError, match='scheme'):
            CDPBrowser(proxy='ftp://127.0.0.1:21')

    async def test_cdp_browser_http_and_websocket_tunnels_enforce_policy_and_upstream_refusals(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pydantic_ai_harness.cdp_browser import CDPBrowser, EgressPolicy

        def intercept_chrome(on_launch: Callable[[list[str]], Awaitable[None]]) -> list[str]:
            launched: list[str] = []

            async def fake_open_process(args: list[str], **kwargs: object) -> object:
                launched.extend(args)
                await on_launch(args)
                raise OSError('stop here: tunnels verified')

            monkeypatch.setattr(anyio, 'open_process', fake_open_process)
            return launched

        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as upstream:

            async def verify_both_tunnels(args: list[str]) -> None:
                http_port, ws_port = _tunnel_ports(args)

                _, offlist_ws, offlist_ws_reply = await socks5_connect(ws_port, 'cdn.internal', 443)
                assert offlist_ws_reply == SOCKS5_NOT_ALLOWED
                offlist_ws.close()
                await offlist_ws.wait_closed()

                _, blocked_ws, blocked_ws_reply = await socks5_connect(ws_port, 'blocked.internal', 443)
                assert blocked_ws_reply == SOCKS5_NOT_ALLOWED
                blocked_ws.close()
                await blocked_ws.wait_closed()

                _, meta_http, meta_reply = await socks5_connect(http_port, '169.254.169.254', 80)
                assert meta_reply == SOCKS5_NOT_ALLOWED
                meta_http.close()
                await meta_http.wait_closed()

                ws_reader, ws_writer, ws_reply = await socks5_connect(ws_port, 'allowed.internal', 443)
                assert ws_reply == SOCKS5_CONNECTED
                ws_writer.write(b'ws')
                await ws_writer.drain()
                assert await ws_reader.readexactly(2) == b'ws'
                ws_writer.close()
                await ws_writer.wait_closed()

                _, blocked_http, blocked_http_reply = await socks5_connect(http_port, 'blocked.internal', 80)
                assert blocked_http_reply == SOCKS5_NOT_ALLOWED
                blocked_http.close()
                await blocked_http.wait_closed()

                http_reader, http_writer, http_reply = await socks5_connect(http_port, 'cdn.internal', 80)
                assert http_reply == SOCKS5_CONNECTED
                http_writer.write(b'http')
                await http_writer.drain()
                assert await http_reader.readexactly(4) == b'http'
                http_writer.close()
                await http_writer.wait_closed()

            launched = intercept_chrome(verify_both_tunnels)
            capability = CDPBrowser(
                chrome_path=__file__,
                policy=EgressPolicy(allowed_domains=['allowed.internal'], blocked_domains=['blocked.internal']),
                proxy=EgressProxy(upstream.url),
            )
            toolset = capability.get_toolset()
            ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
            parts = await toolset.get_instructions(ctx)
            assert parts is not None and '(private/internal addresses blocked)' not in parts[0].content
            with pytest.raises(OSError, match='stop here'):
                async with toolset:
                    pass  # pragma: no cover

        assert [target for target, _ in upstream.requests] == ['allowed.internal:443', 'cdn.internal:80']
        assert origin.received == [b'ws', b'http']
        assert '--force-webrtc-ip-handling-policy=disable_non_proxied_udp' in launched
        assert '--webrtc-ip-handling-policy=disable_non_proxied_udp' in launched
        assert '--disable-quic' in launched
        assert '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1' in launched

        # Upstream 403 refusal and unreachable proxy on CDPBrowser's WebSocket proxy both fail closed.
        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port), status=403) as denying_upstream:
            for proxy_url in (denying_upstream.url, 'http://127.0.0.1:1'):

                async def verify_ws_fail_closed(args: list[str]) -> None:
                    _, ws_port = _tunnel_ports(args)
                    _, writer, reply = await socks5_connect(ws_port, 'origin.internal', 443)
                    assert reply == SOCKS5_NOT_ALLOWED
                    writer.close()
                    await writer.wait_closed()

                intercept_chrome(verify_ws_fail_closed)
                with pytest.raises(OSError, match='stop here'):
                    async with CDPBrowser(chrome_path=__file__, proxy=proxy_url).get_toolset():
                        pass  # pragma: no cover

    async def test_deferred_cdp_browser_navigation_precheck_and_proxy_false_opt_out_under_run_egress(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pydantic_ai_harness.cdp_browser import CDPBrowser

        launched_args: list[list[str]] = []

        async def fake_open_process(args: list[str], **kwargs: object) -> object:
            launched_args.append(list(args))
            raise OSError('chrome launch reached')

        monkeypatch.setattr(anyio, 'open_process', fake_open_process)

        agent = Agent(TestModel(), capabilities=[Egress('http://127.0.0.1:4750')])

        @agent.tool
        async def check_cdp(ctx: RunContext[object]) -> str:
            proxied_toolset = CDPBrowser(chrome_path=__file__, defer_loading=True).get_toolset()
            async with proxied_toolset:
                proxied_parts = await proxied_toolset.get_instructions(ctx)
                assert (
                    proxied_parts is not None and '(private/internal addresses blocked)' not in proxied_parts[0].content
                )
                with pytest.raises(ModelRetry, match=PRIVATE_ADDRESS_BLOCKED):
                    await proxied_toolset.browser_cdp(
                        'Page.navigate', {'url': 'http://169.254.169.254/latest/meta-data/'}
                    )
                assert launched_args == []

                with pytest.raises(ModelRetry, match='Could not start Chrome: chrome launch reached'):
                    await proxied_toolset.browser_cdp('Page.navigate', {'url': 'http://origin.internal/'})
                assert len(launched_args) == 1
                assert any('http=socks5://' in arg for arg in launched_args[0])

            launched_args.clear()
            direct_toolset = CDPBrowser(chrome_path=__file__, proxy=False, defer_loading=True).get_toolset()
            async with direct_toolset:
                direct_parts = await direct_toolset.get_instructions(ctx)
                assert direct_parts is not None and '(private/internal addresses blocked)' in direct_parts[0].content
                with pytest.raises(ModelRetry, match=PRIVATE_ADDRESS_BLOCKED):
                    await direct_toolset.browser_cdp('Page.navigate', {'url': 'http://10.0.0.5/'})
                assert launched_args == []

                with pytest.raises(ModelRetry, match='Could not start Chrome: chrome launch reached'):
                    await direct_toolset.browser_cdp('Page.navigate', {'url': 'http://93.184.215.14/'})
                assert len(launched_args) == 1
                assert not any(arg.startswith('--host-resolver-rules=') for arg in launched_args[0])
            return 'ok'

        result = await agent.run('verify')
        assert result.output == '{"check_cdp":"ok"}'
