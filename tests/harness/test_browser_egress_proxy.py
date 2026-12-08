"""Tests for routing a launched browser through an `EgressProxy`.

Chrome's proxy flags cannot carry a proxy credential, a header or a TLS setting, so a launched browser connects to a
loopback SOCKS5 listener instead, which makes the hop to the proxy. These tests run that listener against local
stand-ins for both upstream proxy protocols, and check that the browser capabilities launch with the flags that point
them at it. No Chromium runs: the driver chain is faked, so what a real Chrome does with the flags is left to
`scripts/playwright_smoke.py` and `scripts/cdp_browser_smoke.py`.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import ipaddress
import ssl
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field

import pytest

from pydantic_ai import ModelRetry
from pydantic_ai._egress import set_current_egress_proxy
from pydantic_ai.capabilities import EgressProxy
from pydantic_ai.exceptions import UserError
from pydantic_ai_harness._browser_egress import PRIVATE_ADDRESS_REASON, EgressPolicy, EgressRequest, RequestKind
from pydantic_ai_harness._egress_tunnel import (
    MAX_INTERIM_CONNECT_HEADS,
    REPLY_CONNECTED,
    REPLY_NOT_ALLOWED,
    egress_proxy_tunnel,
    open_via_egress_proxy,
    proxied_chromium_args,
)

PLAYWRIGHT_INSTALLED = importlib.util.find_spec('playwright') is not None
WEBSOCKETS_INSTALLED = importlib.util.find_spec('websockets') is not None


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
    """Shared lifecycle for the local stand-ins below."""

    def __init__(self) -> None:
        self.connections: set[asyncio.Task[None]] = set()
        self.server: asyncio.Server | None = None
        self.port = 0

    @property
    def url(self) -> str:
        return f'{self.scheme}://127.0.0.1:{self.port}'

    scheme = 'http'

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
    """Reads what reaches it and sends it straight back."""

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
    """An `http://` proxy: records every `CONNECT`, then opens the tunnel or refuses it."""

    route: tuple[str, int]
    status: int = 200
    requests: list[tuple[str, dict[str, str]]] = field(default_factory=list[tuple[str, dict[str, str]]])

    def __post_init__(self) -> None:
        Server.__init__(self)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            method, target, headers = _parse_head(await _read_head(reader))
            assert method == 'CONNECT'
            self.requests.append((target, headers))
            if self.status != 200:
                writer.write(f'HTTP/1.1 {self.status} Denied\r\n\r\n'.encode())
                await writer.drain()
                return
            writer.write(b'HTTP/1.1 200 Connection established\r\n\r\n')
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
    """A `socks5://` proxy: records what it is asked to reach, then opens the tunnel or refuses it."""

    route: tuple[str, int]
    credentials: tuple[str, str] | None = None
    reply: int = 0
    scheme = 'socks5'
    requests: list[tuple[int, str, int]] = field(default_factory=list[tuple[int, str, int]])
    """Every `CONNECT` as `(address type, host, port)`, so a test can see a name was sent as a name."""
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
            writer.write(b'\x05\x00')
            await writer.drain()
            return
        assert 2 in methods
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
    """Answers every connection with one scripted reply, for the handshake's failure paths."""

    reply: bytes = b''
    hangup: bool = False

    def __post_init__(self) -> None:
        Server.__init__(self)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            if self.hangup:
                # Read the request first, so closing sends a FIN rather than a reset with its data unread.
                await reader.readuntil(b'\r\n\r\n')
                return
            writer.write(self.reply)
            await writer.drain()
            # Hold the connection until the client gives up, so a reply is never cut short.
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
async def connect_proxy(route: tuple[str, int], *, status: int = 200) -> AsyncGenerator[ConnectProxy]:
    server = ConnectProxy(route, status=status)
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
    port: int, host: str, target_port: int
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, bytes]:
    """Ask the listener on `port` for `host`, and return its streams and its reply."""
    reader, writer = await asyncio.open_connection('127.0.0.1', port)
    writer.write(b'\x05\x01\x00')
    await writer.drain()
    assert await reader.readexactly(2) == b'\x05\x00'
    name = host.encode()
    writer.write(b'\x05\x01\x00\x03' + bytes((len(name),)) + name + target_port.to_bytes(2, 'big'))
    await writer.drain()
    reply = await reader.readexactly(10)
    return reader, writer, reply


def _record_hop_context(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Make the next `https://` proxy hop record the context it would use, then fail instead of dialing."""
    used: list[object] = []

    async def stop(host: str, port: int, **kwargs: object) -> object:
        used.append(kwargs.get('ssl'))
        raise OSError('stop here: the context is what this test is about')

    monkeypatch.setattr(asyncio, 'open_connection', stop)
    return used


class TestOpenViaEgressProxy:
    async def test_a_connect_proxy_gets_auth_and_the_configured_headers(self) -> None:
        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as proxy:
            reader, writer = await open_via_egress_proxy(
                EgressProxy(
                    f'http://user:p%40ss@127.0.0.1:{proxy.port}',
                    headers={'X-Egress-Token': 'secret'},
                ),
                'origin.internal',
                443,
            )
            writer.write(b'ping')
            await writer.drain()
            assert await reader.readexactly(4) == b'ping'
            writer.close()
            await writer.wait_closed()

        ((target, headers),) = proxy.requests
        assert target == 'origin.internal:443'
        assert headers['x-egress-token'] == 'secret'
        assert headers['proxy-authorization'] == 'Basic ' + base64.b64encode(b'user:p@ss').decode()
        assert origin.received == [b'ping']

    async def test_a_proxy_authorization_header_overrides_the_url_credentials(self) -> None:
        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as proxy:
            _, writer = await open_via_egress_proxy(
                EgressProxy(f'http://user:pw@127.0.0.1:{proxy.port}', headers={'Proxy-Authorization': 'Bearer t'}),
                'origin.internal',
                443,
            )
            writer.close()
            await writer.wait_closed()

        ((_, headers),) = proxy.requests
        assert headers['proxy-authorization'] == 'Bearer t'

    async def test_a_refused_connect_is_an_error(self) -> None:
        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port), status=403) as proxy:
            with pytest.raises(OSError, match='refused CONNECT'):
                await open_via_egress_proxy(EgressProxy(proxy.url), 'origin.internal', 443)

    async def test_connect_skips_interim_1xx_and_accepts_any_2xx_while_refusing_malformed_or_excessive_1xx(
        self,
    ) -> None:
        early_hints_then_204 = (
            b'HTTP/1.1 103 Early Hints\r\nLink: </a.css>; rel=preload\r\n\r\nHTTP/1.1 204 No Content\r\n\r\n'
        )
        async with scripted_proxy(early_hints_then_204) as ok_proxy:
            _, writer = await open_via_egress_proxy(EgressProxy(ok_proxy.url), 'origin.internal', 443)
            writer.close()
            await writer.wait_closed()

        too_many_1xx = b'HTTP/1.1 103 Early Hints\r\n\r\n' * (MAX_INTERIM_CONNECT_HEADS + 1)
        async with scripted_proxy(too_many_1xx) as loop_proxy:
            with pytest.raises(OSError, match='refused CONNECT'):
                await open_via_egress_proxy(EgressProxy(loop_proxy.url), 'origin.internal', 443)

        async with scripted_proxy(b'HTTP/1.1 bad\r\n\r\n') as bad_proxy:
            with pytest.raises(OSError, match='refused CONNECT'):
                await open_via_egress_proxy(EgressProxy(bad_proxy.url), 'origin.internal', 443)

    async def test_a_socks5_proxy_receives_the_name_and_the_credentials(self) -> None:
        async with echo() as origin, socks5_proxy(('127.0.0.1', origin.port), credentials=('user', 'p@ss')) as proxy:
            reader, writer = await open_via_egress_proxy(
                EgressProxy(f'socks5h://user:p%40ss@127.0.0.1:{proxy.port}'), 'origin.internal', 443
            )
            writer.write(b'ping')
            await writer.drain()
            assert await reader.readexactly(4) == b'ping'
            writer.close()
            await writer.wait_closed()

        assert proxy.authenticated == [('user', 'p@ss')]
        # ATYP 3: a name, sent as a name, so the proxy resolves it rather than this process.
        assert proxy.requests == [(3, 'origin.internal', 443)]
        assert origin.received == [b'ping']

    async def test_a_socks5_literal_is_sent_as_an_address(self) -> None:
        async with echo() as origin, socks5_proxy(('127.0.0.1', origin.port)) as proxy:
            _, writer = await open_via_egress_proxy(EgressProxy(f'socks5://127.0.0.1:{proxy.port}'), '192.0.2.1', 80)
            writer.close()
            await writer.wait_closed()

        assert proxy.requests == [(1, '192.0.2.1', 80)]

    async def test_a_refused_socks5_connect_is_an_error(self) -> None:
        async with echo() as origin, socks5_proxy(('127.0.0.1', origin.port), reply=2) as proxy:
            with pytest.raises(OSError, match='refused CONNECT'):
                await open_via_egress_proxy(EgressProxy(f'socks5://127.0.0.1:{proxy.port}'), 'origin.internal', 443)

    @pytest.mark.parametrize('host', ['bad\0host', 'bad\r\nhost', ''])
    async def test_a_host_that_would_split_the_handshake_is_refused(self, host: str) -> None:
        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as proxy:
            with pytest.raises(OSError, match='not a valid hostname'):
                await open_via_egress_proxy(EgressProxy(proxy.url), host, 443)

        assert proxy.requests == []

    @pytest.mark.parametrize('port', [0, 65_536, -1])
    async def test_a_destination_port_out_of_range_is_an_error(self, port: int) -> None:
        with pytest.raises(OSError, match='out of range'):
            await open_via_egress_proxy(EgressProxy('http://127.0.0.1:3128'), 'origin.internal', port)

    async def test_a_proxy_url_naming_no_host_is_an_error(self) -> None:
        with pytest.raises(OSError, match='names no host') as exc_info:
            await open_via_egress_proxy(EgressProxy('http://u:top-secret@:3128'), 'origin.internal', 443)
        assert 'top-secret' not in str(exc_info.value)

    async def test_a_proxy_port_that_is_not_a_number_is_an_error(self) -> None:
        with pytest.raises(OSError, match='not a valid URL') as exc_info:
            await open_via_egress_proxy(EgressProxy('http://u:top-secret@127.0.0.1:not-a-port'), 'origin.internal', 443)
        assert 'top-secret' not in str(exc_info.value)
        assert exc_info.value.__cause__ is None

    async def test_a_unicode_proxy_host_dials_and_verifies_the_uts46_ascii_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dialed: list[tuple[str, int, object]] = []

        async def stop(host: str, port: int, **kwargs: object) -> object:
            dialed.append((host, port, kwargs.get('server_hostname')))
            raise OSError('stop here: the wire host is what this test is about')

        monkeypatch.setattr(asyncio, 'open_connection', stop)
        with pytest.raises(OSError, match='stop here'):
            await open_via_egress_proxy(EgressProxy('https://faß.example:3128'), 'origin.internal', 443)

        assert dialed == [('xn--fa-hia.example', 3128, 'xn--fa-hia.example')]

    async def test_a_proxy_url_without_a_port_gets_the_scheme_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        dialed: list[tuple[str, int]] = []

        async def stop(host: str, port: int, **kwargs: object) -> object:
            dialed.append((host, port))
            raise OSError('stop here: the port is what this test is about')

        monkeypatch.setattr(asyncio, 'open_connection', stop)
        with pytest.raises(OSError, match='stop here'):
            await open_via_egress_proxy(EgressProxy('socks5h://proxy.internal'), 'origin.internal', 443)

        assert dialed == [('proxy.internal', 1080)]

    @pytest.mark.parametrize('hangup', [True, False])
    async def test_a_connect_proxy_that_never_answers_is_an_error(self, hangup: bool) -> None:
        padding = b'X-Padding: ' + b'a' * 200 + b'\r\n'
        oversized = b'HTTP/1.1 200 OK\r\n' + padding * 200
        async with scripted_proxy(b'' if hangup else oversized, hangup=hangup) as proxy:
            expected = 'closed the connection during CONNECT' if hangup else 'oversized CONNECT response'
            with pytest.raises(OSError, match=expected):
                await open_via_egress_proxy(EgressProxy(proxy.url), 'origin.internal', 443)

    async def test_a_proxy_that_is_not_a_socks5_server_is_an_error(self) -> None:
        async with scripted_proxy(b'\x04\x00') as proxy:
            with pytest.raises(OSError, match='not a SOCKS5 server'):
                await open_via_egress_proxy(EgressProxy(f'socks5://127.0.0.1:{proxy.port}'), 'origin.internal', 443)

    async def test_credentials_the_proxy_did_not_ask_for_are_an_error(self) -> None:
        async with scripted_proxy(b'\x05\x02') as proxy:
            with pytest.raises(OSError, match='asked for credentials that were not configured'):
                await open_via_egress_proxy(EgressProxy(f'socks5://127.0.0.1:{proxy.port}'), 'origin.internal', 443)

    async def test_an_authentication_method_that_was_not_offered_is_an_error(self) -> None:
        async with scripted_proxy(b'\x05\xff') as proxy:
            with pytest.raises(OSError, match='no acceptable SOCKS5 authentication method'):
                await open_via_egress_proxy(EgressProxy(f'socks5://127.0.0.1:{proxy.port}'), 'origin.internal', 443)

    @pytest.mark.parametrize('credentials', ['u:pw', f'{"u" * 300}:pw'])
    async def test_credentials_the_proxy_refuses_or_that_do_not_fit_are_an_error(self, credentials: str) -> None:
        # The reply after the method choice is the credentials verdict, which the over-long case never sends.
        async with scripted_proxy(b'\x05\x02\x01\x01') as proxy:
            error = 'longer than 255 bytes' if len(credentials) > 255 else 'rejected the SOCKS5 credentials'
            with pytest.raises(OSError, match=error):
                await open_via_egress_proxy(
                    EgressProxy(f'socks5://{credentials}@127.0.0.1:{proxy.port}'), 'a.test', 443
                )

    @pytest.mark.parametrize(
        ('reply', 'expected'),
        [
            (b'\x05\x00\x05\x00\x00\x01' + bytes(4) + bytes(2), None),
            (b'\x05\x00\x05\x00\x00\x03\x05hello\x00\x50', None),
            (b'\x05\x00\x05\x00\x00\x04' + bytes(16) + bytes(2), None),
            (b'\x05\x00\x05\x00\x00\x07', 'unknown address type'),
        ],
    )
    async def test_a_socks5_reply_carries_the_address_form_the_proxy_chose(
        self, reply: bytes, expected: str | None
    ) -> None:
        async with scripted_proxy(reply) as proxy:
            if expected is None:
                _, writer = await open_via_egress_proxy(EgressProxy(f'socks5://127.0.0.1:{proxy.port}'), 'a.test', 443)
                writer.close()
                await writer.wait_closed()
            else:
                with pytest.raises(OSError, match=expected):
                    await open_via_egress_proxy(EgressProxy(f'socks5://127.0.0.1:{proxy.port}'), 'a.test', 443)

    async def test_an_ipv6_name_goes_out_as_an_address(self) -> None:
        async with echo() as origin, socks5_proxy(('127.0.0.1', origin.port)) as proxy:
            _, writer = await open_via_egress_proxy(EgressProxy(proxy.url), '::1', 443)
            writer.close()
            await writer.wait_closed()

        assert proxy.requests == [(4, '::1', 443)]

    @pytest.mark.parametrize(
        ('host', 'expected'),
        [
            ('bücher.test', 'not a valid hostname'),
            ('bad host.test', 'not a valid hostname'),
            ('a' * 300, 'not a valid name'),
        ],
    )
    async def test_a_name_that_does_not_fit_the_socks5_field_is_refused(self, host: str, expected: str) -> None:
        async with scripted_proxy(b'\x05\x00') as proxy:
            with pytest.raises(OSError, match=expected):
                await open_via_egress_proxy(EgressProxy(f'socks5://127.0.0.1:{proxy.port}'), host, 443)

    async def test_multibyte_utf8_socks5_credentials_use_byte_lengths(self) -> None:
        """Multi-byte UTF-8 credentials frame SOCKS5 auth by byte length and reject >255 UTF-8 bytes."""
        async with echo() as origin, socks5_proxy(('127.0.0.1', origin.port), credentials=('üser', 'päss')) as proxy:
            auth_url = f'socks5://%C3%BCser:p%C3%A4ss@127.0.0.1:{proxy.port}'
            _, writer = await open_via_egress_proxy(EgressProxy(auth_url), 'origin.internal', 443)
            writer.close()
            await writer.wait_closed()
        assert proxy.requests == [(3, 'origin.internal', 443)]

        # 200 two-byte UTF-8 chars = 400 bytes (> 255 byte SOCKS5 field limit while < 255 codepoints).
        overlong_user = 'ü' * 200
        async with scripted_proxy(b'\x05\x02') as scripted:
            with pytest.raises(OSError, match='255 bytes'):
                await open_via_egress_proxy(
                    EgressProxy(f'socks5://{overlong_user}:pw@127.0.0.1:{scripted.port}'), 'a.test', 443
                )

    @pytest.mark.parametrize(
        'headers',
        [
            {'X-Egress-Token': 'a\r\nX-Injected: b'},
            {'Bad Name': 'v'},
            {'X-Non-Latin1': '☃'},
        ],
    )
    async def test_a_proxy_header_that_would_split_or_fail_the_handshake_is_an_error(
        self, headers: dict[str, str]
    ) -> None:
        # `EgressProxy.validate` refuses these too, so the handshake checks them again for a value built without it.
        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as proxy:
            with pytest.raises(OSError, match=r'invalid HTTP/1\.1 header'):
                await open_via_egress_proxy(EgressProxy(proxy.url, headers=headers), 'origin.internal', 443)

    async def test_an_unsupported_proxy_scheme_built_without_validate_is_an_error(self) -> None:
        with pytest.raises(OSError, match='unsupported scheme'):
            await open_via_egress_proxy(EgressProxy('ftp://127.0.0.1:21'), 'origin.internal', 80)

    async def test_a_verify_context_is_the_one_the_hop_uses(self, monkeypatch: pytest.MonkeyPatch) -> None:
        context = ssl.create_default_context()
        used = _record_hop_context(monkeypatch)
        with pytest.raises(OSError, match='stop here'):
            await open_via_egress_proxy(EgressProxy('https://proxy.internal:3128', verify=context), 'a.test', 443)

        assert used[0] is context

    @pytest.mark.parametrize(('verify', 'verifying'), [(True, True), (False, False)])
    async def test_a_verify_setting_decides_the_hop_context(
        self, monkeypatch: pytest.MonkeyPatch, verify: bool, verifying: bool
    ) -> None:
        used = _record_hop_context(monkeypatch)
        with pytest.raises(OSError, match='stop here'):
            await open_via_egress_proxy(EgressProxy('https://proxy.internal:3128', verify=verify), 'a.test', 443)

        context = used[0]
        assert isinstance(context, ssl.SSLContext)
        assert context.verify_mode is (ssl.CERT_REQUIRED if verifying else ssl.CERT_NONE)
        assert context.check_hostname is verifying

    async def test_a_verify_bundle_that_cannot_be_loaded_is_an_error(self) -> None:
        with pytest.raises(FileNotFoundError):
            await open_via_egress_proxy(
                EgressProxy('https://proxy.internal:3128', verify='/nonexistent/missing-ca-bundle'), 'a.test', 443
            )


class TestEgressProxyTunnel:
    async def test_an_allowed_socket_is_relayed_and_a_refused_one_is_not(self) -> None:
        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port), status=403) as upstream:
            async with egress_proxy_tunnel(EgressProxy(upstream.url)) as port:
                reader, writer, reply = await socks5_connect(port, 'origin.internal', 443)
                assert reply == REPLY_NOT_ALLOWED
                writer.close()
                await writer.wait_closed()
                assert await reader.read() == b''

        assert origin.received == []

    async def test_a_tunnel_relays_bytes_both_ways(self) -> None:
        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as upstream:
            async with egress_proxy_tunnel(EgressProxy(upstream.url)) as port:
                reader, writer, reply = await socks5_connect(port, 'origin.internal', 443)
                assert reply == REPLY_CONNECTED
                writer.write(b'ping')
                await writer.drain()
                assert await reader.readexactly(4) == b'ping'
                writer.close()
                await writer.wait_closed()

        assert origin.received == [b'ping']

    async def test_a_blocked_domain_never_reaches_the_proxy(self) -> None:
        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as upstream:
            policy = EgressPolicy(blocked_domains=['blocked.test'])
            async with egress_proxy_tunnel(EgressProxy(upstream.url), policy, enforce_policy_on_all=True) as port:
                _, writer, reply = await socks5_connect(port, 'blocked.test', 443)
                assert reply == REPLY_NOT_ALLOWED
                writer.close()
                await writer.wait_closed()

        assert upstream.requests == []

    async def test_the_allowlist_bounds_http_sockets_only_when_allowlist_reach_covers_subresources_and_subframes(
        self,
    ) -> None:
        """Default `allowlist_reach` leaves HTTP subresource/subframe sockets open while full reach locks them down."""
        from typing import get_args

        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as upstream:
            policy = EgressPolicy(allowed_domains=['allowed.test'], blocked_domains=['blocked.test'])
            async with egress_proxy_tunnel(EgressProxy(upstream.url), policy) as port:
                _, writer, reply = await socks5_connect(port, 'other.test', 443)
                assert reply == REPLY_CONNECTED
                writer.close()
                await writer.wait_closed()

                _, writer, reply = await socks5_connect(port, 'blocked.test', 443)
                assert reply == REPLY_NOT_ALLOWED
                writer.close()
                await writer.wait_closed()

            full_reach_policy = EgressPolicy(
                allowed_domains=['allowed.test'],
                allowlist_reach=frozenset(get_args(RequestKind)),
            )
            async with egress_proxy_tunnel(EgressProxy(upstream.url), full_reach_policy) as port:
                _, writer, reply = await socks5_connect(port, 'other.test', 443)
                assert reply == REPLY_NOT_ALLOWED
                writer.close()
                await writer.wait_closed()

                _, writer, reply = await socks5_connect(port, 'allowed.test', 443)
                assert reply == REPLY_CONNECTED
                writer.close()
                await writer.wait_closed()

            async with egress_proxy_tunnel(EgressProxy(upstream.url), policy, enforce_policy_on_all=True) as port:
                _, writer, reply = await socks5_connect(port, 'other.test', 443)
                assert reply == REPLY_NOT_ALLOWED
                writer.close()
                await writer.wait_closed()

                _, writer, reply = await socks5_connect(port, 'allowed.test', 443)
                assert reply == REPLY_CONNECTED
                writer.close()
                await writer.wait_closed()

    async def test_cloud_metadata_ip_literals_are_refused_in_proxy_mode(self) -> None:
        """Cloud-metadata IP literals fail closed in `proxied_egress_policy` and `egress_proxy_tunnel` even with private-IP blocking off."""
        from pydantic_ai_harness._egress_tunnel import proxied_egress_policy

        relaxed = proxied_egress_policy(EgressPolicy(block_private_addresses=False))
        assert relaxed.refuse(EgressRequest(url='http://10.0.0.5/', kind='navigation')) is None
        assert relaxed.refuse(EgressRequest(url='http://169.254.169.254/', kind='navigation')) == PRIVATE_ADDRESS_REASON
        assert (
            relaxed.refuse(EgressRequest(url='http://[fd00:ec2::254%25eth0]/', kind='navigation'))
            == PRIVATE_ADDRESS_REASON
        )

        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as upstream:
            async with egress_proxy_tunnel(EgressProxy(upstream.url)) as port:
                for metadata_host in (
                    '169.254.169.254',
                    '2852039166',
                    '0xa9fea9fe',
                    '100.100.100.200',
                    'fd00:ec2::254',
                    '::ffff:169.254.169.254',
                ):
                    _, writer, reply = await socks5_connect(port, metadata_host, 80)
                    assert reply == REPLY_NOT_ALLOWED
                    writer.close()
                    await writer.wait_closed()

                assert upstream.requests == []

                _, writer, reply = await socks5_connect(port, '10.0.0.5', 80)
                assert reply == REPLY_CONNECTED
                writer.close()
                await writer.wait_closed()

        assert [target for target, _ in upstream.requests] == ['10.0.0.5:80']

    async def test_a_socket_that_asks_for_no_name_is_refused(self) -> None:
        """The policy check reads the same host that would be dialed, so a nameless socket never reaches the proxy."""
        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as upstream:
            async with egress_proxy_tunnel(EgressProxy(upstream.url), EgressPolicy()) as port:
                reader, writer, reply = await socks5_connect(port, '', 443)
                assert reply == REPLY_NOT_ALLOWED
                writer.close()
                await writer.wait_closed()
                assert await reader.read() == b''

        assert upstream.requests == []

    async def test_an_ipv6_name_is_a_url_with_brackets(self) -> None:
        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as upstream:
            async with egress_proxy_tunnel(EgressProxy(upstream.url), EgressPolicy(allowed_domains=['::1'])) as port:
                _, writer, reply = await socks5_connect(port, '::1', 443)
                assert reply == REPLY_CONNECTED
                writer.close()
                await writer.wait_closed()

        ((target, _),) = upstream.requests
        assert target == '[::1]:443'

    def test_a_launched_browser_gets_the_proxy_flags(self) -> None:
        assert proxied_chromium_args(4321) == [
            '--proxy-server=socks5://127.0.0.1:4321',
            '--proxy-bypass-list=<-loopback>',
            '--force-webrtc-ip-handling-policy=disable_non_proxied_udp',
            '--webrtc-ip-handling-policy=disable_non_proxied_udp',
            '--disable-quic',
            '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1',
        ]

    def test_a_two_tunnel_browser_splits_http_from_sockets(self) -> None:
        assert proxied_chromium_args(4321, 8765) == [
            '--proxy-server=http=socks5://127.0.0.1:4321;https=socks5://127.0.0.1:4321;socks=socks5://127.0.0.1:8765',
            '--proxy-bypass-list=<-loopback>',
            '--force-webrtc-ip-handling-policy=disable_non_proxied_udp',
            '--webrtc-ip-handling-policy=disable_non_proxied_udp',
            '--disable-quic',
            '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1',
        ]


@pytest.mark.skipif(not PLAYWRIGHT_INSTALLED, reason='playwright is not installed')
class TestPlaywrightBrowserEgressProxy:
    def test_a_cdp_browser_cannot_be_routed_and_says_so_when_it_is_built(self) -> None:
        from pydantic_ai_harness.playwright import PlaywrightBrowser

        with pytest.raises(UserError, match='cdp_url'):
            PlaywrightBrowser(cdp_url='http://localhost:9222', proxy='http://127.0.0.1:4750')

    def test_a_cdp_browser_opts_out_with_proxy_false(self) -> None:
        from pydantic_ai_harness.playwright import PlaywrightBrowser

        browser = PlaywrightBrowser(cdp_url='http://localhost:9222', proxy=False)
        assert browser.proxy is False
        # Positional parameter order prior to `proxy` stays backward-compatible.
        positional = PlaywrightBrowser(False, ['example.com'])
        assert positional.headless is False
        assert positional.allowed_domains == ['example.com']

    async def test_a_run_egress_proxy_cannot_route_a_cdp_browser(self) -> None:
        """The refusal reaches a run that attaches a browser while `Egress` is active, not just the constructor."""
        from pydantic_ai_harness.playwright import PlaywrightBrowserSession

        session = PlaywrightBrowserSession(cdp_url='http://localhost:9222')
        await session.__aenter__()
        try:
            with set_current_egress_proxy(EgressProxy('http://127.0.0.1:1')), pytest.raises(UserError, match='cdp_url'):
                await session.ensure_page()
        finally:
            await session.__aexit__(None)

    async def test_a_launched_browser_gets_the_proxy_flags_and_stops_resolving(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pydantic_ai_harness.playwright import PlaywrightBrowserSession, _toolset as playwright_toolset

        launch_flags: list[str] = []
        installed_routes: list[str] = []
        installed_ws_routes: list[str] = []

        class FakePage:
            url = 'about:blank'
            frames: Sequence[object] = ()

            def on(self, event: str, handler: object) -> None:
                return None

        class FakeContext:
            pages: Sequence[FakePage] = ()

            async def route(self, pattern: str, handler: object) -> None:
                installed_routes.append(pattern)

            async def route_web_socket(self, pattern: str, handler: object) -> None:
                installed_ws_routes.append(pattern)  # pragma: no cover

            async def add_init_script(self, *, script: str) -> None:
                return None

            async def new_page(self) -> FakePage:
                return FakePage()

        class FakeBrowser:
            contexts: Sequence[FakeContext] = ()

            async def new_context(self, **kwargs: object) -> FakeContext:
                return FakeContext()

            async def close(self) -> None:
                return None

        class Chromium:
            executable_path = __file__

            async def launch(self, *, args: Sequence[str] = (), **kwargs: object) -> FakeBrowser:
                launch_flags.extend(args)
                return FakeBrowser()

        class Driver:
            chromium = Chromium()

        class DriverCM:
            async def __aenter__(self) -> Driver:
                return Driver()

            async def __aexit__(self, *args: object) -> None:
                return None

        monkeypatch.setattr(playwright_toolset, 'async_playwright', DriverCM)
        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as upstream:
            session = PlaywrightBrowserSession(
                policy=EgressPolicy(allowed_domains=['allowed.internal'], blocked_domains=['blocked.internal']),
                proxy=upstream.url,
            )
            await session.__aenter__()
            try:
                # Before `ensure_page()` launches Chromium, `decide()` already honors the proxy policy.
                assert await session.decide(EgressRequest(url='http://allowed.internal/x', kind='navigation')) is None
                assert (
                    await session.decide(EgressRequest(url='http://cdn.internal/x', kind='navigation'))
                    == 'domain not in allowed_domains'
                )
                assert await session.decide(EgressRequest(url='http://cdn.internal/app.js', kind='subresource')) is None
                assert (
                    await session.decide(EgressRequest(url='http://169.254.169.254/x', kind='navigation'))
                    == PRIVATE_ADDRESS_REASON
                )
                await session.ensure_page()
                assert installed_routes == ['**/*']
                # `route_web_socket` is deliberately omitted under proxy mode so `connect_to_server()` never dials direct.
                assert installed_ws_routes == []

                (proxy_flag,) = [flag for flag in launch_flags if flag.startswith('--proxy-server=')]
                http_port = int(proxy_flag.split('http=socks5://127.0.0.1:')[1].split(';')[0])
                ws_port = int(proxy_flag.split('socks=socks5://127.0.0.1:')[1])

                _, offlist_ws, offlist_ws_reply = await socks5_connect(ws_port, 'cdn.internal', 443)
                assert offlist_ws_reply == REPLY_NOT_ALLOWED
                offlist_ws.close()
                await offlist_ws.wait_closed()

                _, meta_ws, meta_reply = await socks5_connect(ws_port, '169.254.169.254', 80)
                assert meta_reply == REPLY_NOT_ALLOWED
                meta_ws.close()
                await meta_ws.wait_closed()

                ws_reader, ws_writer, ws_reply = await socks5_connect(ws_port, 'allowed.internal', 443)
                assert ws_reply == REPLY_CONNECTED
                ws_writer.write(b'ws-ping')
                await ws_writer.drain()
                assert await ws_reader.readexactly(7) == b'ws-ping'
                ws_writer.close()
                await ws_writer.wait_closed()

                _, blocked_http, blocked_http_reply = await socks5_connect(http_port, 'blocked.internal', 80)
                assert blocked_http_reply == REPLY_NOT_ALLOWED
                blocked_http.close()
                await blocked_http.wait_closed()

                # Passive subresources on un-blocked third-party CDNs remain reachable over the HTTP tunnel
                # under default `allowlist_reach`.
                cdn_reader, cdn_writer, cdn_reply = await socks5_connect(http_port, 'cdn.internal', 80)
                assert cdn_reply == REPLY_CONNECTED
                cdn_writer.write(b'http-ping')
                await cdn_writer.drain()
                assert await cdn_reader.readexactly(9) == b'http-ping'
                cdn_writer.close()
                await cdn_writer.wait_closed()
            finally:
                await session.__aexit__(None)

        assert [target for target, _ in upstream.requests] == ['allowed.internal:443', 'cdn.internal:80']
        assert origin.received == [b'ws-ping', b'http-ping']
        assert '--proxy-bypass-list=<-loopback>' in launch_flags
        assert '--webrtc-ip-handling-policy=disable_non_proxied_udp' in launch_flags
        assert '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1' in launch_flags

    async def test_lazy_decide_honors_run_egress_proxy_before_launch(self) -> None:
        from pydantic_ai_harness.playwright import PlaywrightBrowserSession

        session = PlaywrightBrowserSession()
        with set_current_egress_proxy(EgressProxy('http://127.0.0.1:4750')):
            assert await session.decide(EgressRequest(url='http://10.0.0.5/x', kind='navigation')) is None
            assert await session.decide(EgressRequest(url='http://origin.internal/x', kind='navigation')) is None
            assert (
                await session.decide(EgressRequest(url='http://169.254.169.254/x', kind='navigation'))
                == PRIVATE_ADDRESS_REASON
            )

        opted_out = PlaywrightBrowserSession(proxy=False)
        with set_current_egress_proxy(EgressProxy('http://127.0.0.1:4750')):
            assert (
                await opted_out.decide(EgressRequest(url='http://10.0.0.5/x', kind='navigation'))
                == PRIVATE_ADDRESS_REASON
            )
            await opted_out._ensure_egress_tunnel()  # pyright: ignore[reportPrivateUsage]
            assert not any(arg.startswith('--proxy-server=') for arg in opted_out._launch_args())  # pyright: ignore[reportPrivateUsage]

    async def test_a_retried_launch_reuses_the_tunnel(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A launch that failed is retried on the next call, and a second tunnel would leak the first."""
        from pydantic_ai_harness.playwright import PlaywrightBrowserSession, _toolset as playwright_toolset

        attempts: list[list[str]] = []

        class Chromium:
            executable_path = __file__

            async def launch(self, *, args: Sequence[str] = (), **kwargs: object) -> object:
                attempts.append(list(args))
                raise RuntimeError('stop here: the launch never completes')

        class Driver:
            chromium = Chromium()

        class DriverCM:
            async def __aenter__(self) -> Driver:
                return Driver()

            async def __aexit__(self, *args: object) -> None:
                return None

        monkeypatch.setattr(playwright_toolset, 'async_playwright', DriverCM)
        session = PlaywrightBrowserSession(proxy=EgressProxy('http://127.0.0.1:4750'))
        await session.__aenter__()
        try:
            for _ in range(2):
                with pytest.raises(RuntimeError, match='stop here'):
                    await session.ensure_page()
        finally:
            await session.__aexit__(None)

        assert len(attempts) == 2
        tunnel_flags = {flag for flags in attempts for flag in flags if flag.startswith('--proxy-server=')}
        assert len(tunnel_flags) == 1


@pytest.mark.skipif(not WEBSOCKETS_INSTALLED, reason='websockets is not installed')
class TestCDPBrowserEgressProxy:
    async def test_a_socket_through_the_proxy_sends_the_name_and_leaves_the_address_rules_to_it(self) -> None:
        from pydantic_ai_harness.cdp_browser._websocket_proxy import open_destination

        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as upstream:
            # A policy that would refuse the address still lets the socket through: the proxy decides.
            policy = EgressPolicy(block_private_addresses=True)
            connection = await open_destination(policy, 'origin.internal', 443, EgressProxy(upstream.url))
            assert connection is not None
            reader, writer = connection
            writer.write(b'ping')
            await writer.drain()
            assert await reader.readexactly(4) == b'ping'
            writer.close()
            await writer.wait_closed()

        ((target, _),) = upstream.requests
        assert target == 'origin.internal:443'
        assert origin.received == [b'ping']

    async def test_a_socket_the_policy_refuses_never_reaches_the_proxy(self) -> None:
        from pydantic_ai_harness.cdp_browser._websocket_proxy import open_destination

        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as upstream:
            policy = EgressPolicy(blocked_domains=['blocked.test'])
            connection = await open_destination(policy, 'blocked.test', 443, EgressProxy(upstream.url))

        assert connection is None
        assert upstream.requests == []

    async def test_a_proxy_that_refuses_the_socket_is_no_connection(self) -> None:
        from pydantic_ai_harness.cdp_browser._websocket_proxy import open_destination

        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port), status=403) as upstream:
            connection = await open_destination(EgressPolicy(), 'origin.internal', 443, EgressProxy(upstream.url))

        assert connection is None
        assert [target for target, _ in upstream.requests] == ['origin.internal:443']

    async def test_an_unreachable_proxy_is_no_connection(self) -> None:
        from pydantic_ai_harness.cdp_browser._websocket_proxy import open_destination

        assert await open_destination(EgressPolicy(), 'origin.internal', 443, EgressProxy('http://127.0.0.1:1')) is None

    async def test_the_http_and_socket_tunnels_reach_the_proxy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from pydantic_ai_harness.cdp_browser import _toolset as cdp_toolset

        async with echo() as origin, connect_proxy(('127.0.0.1', origin.port)) as upstream:
            launched: list[str] = []

            @asynccontextmanager
            async def probe_tunnels_then_stop(
                *, extra_args: Sequence[str] = (), **kwargs: object
            ) -> AsyncGenerator[object]:
                launched.extend(extra_args)
                (proxy_flag,) = [flag for flag in extra_args if flag.startswith('--proxy-server=')]
                http_port = int(proxy_flag.split('http=socks5://127.0.0.1:')[1].split(';')[0])
                ws_port = int(proxy_flag.split('socks=socks5://127.0.0.1:')[1])

                _, offlist_ws, offlist_ws_reply = await socks5_connect(ws_port, 'cdn.internal', 443)
                assert offlist_ws_reply == REPLY_NOT_ALLOWED
                offlist_ws.close()
                await offlist_ws.wait_closed()

                _, meta_http, meta_reply = await socks5_connect(http_port, '169.254.169.254', 80)
                assert meta_reply == REPLY_NOT_ALLOWED
                meta_http.close()
                await meta_http.wait_closed()

                ws_reader, ws_writer, ws_reply = await socks5_connect(ws_port, 'allowed.internal', 443)
                assert ws_reply == REPLY_CONNECTED
                ws_writer.write(b'ws')
                await ws_writer.drain()
                assert await ws_reader.readexactly(2) == b'ws'
                ws_writer.close()
                await ws_writer.wait_closed()

                _, blocked_http, blocked_http_reply = await socks5_connect(http_port, 'blocked.internal', 80)
                assert blocked_http_reply == REPLY_NOT_ALLOWED
                blocked_http.close()
                await blocked_http.wait_closed()

                http_reader, http_writer, http_reply = await socks5_connect(http_port, 'cdn.internal', 80)
                assert http_reply == REPLY_CONNECTED
                http_writer.write(b'http')
                await http_writer.drain()
                assert await http_reader.readexactly(4) == b'http'
                http_writer.close()
                await http_writer.wait_closed()

                raise OSError('stop here: tunnels verified')
                yield  # pragma: no cover

            monkeypatch.setattr(cdp_toolset, 'launch_chrome', probe_tunnels_then_stop)
            toolset = cdp_toolset.CDPBrowserToolset[None](
                policy=EgressPolicy(allowed_domains=['allowed.internal'], blocked_domains=['blocked.internal']),
                proxy=EgressProxy(upstream.url),
            )
            assert '(private/internal addresses blocked)' not in toolset._describe_tool()  # pyright: ignore[reportPrivateUsage]
            with pytest.raises(OSError, match='stop here'):
                async with toolset:
                    pass  # pragma: no cover

        assert [target for target, _ in upstream.requests] == ['allowed.internal:443', 'cdn.internal:80']
        assert origin.received == [b'ws', b'http']
        assert '--force-webrtc-ip-handling-policy=disable_non_proxied_udp' in launched
        assert '--webrtc-ip-handling-policy=disable_non_proxied_udp' in launched
        assert '--disable-quic' in launched
        assert '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1' in launched

    async def test_lazy_cdp_browser_navigation_precheck_honors_run_egress_proxy_before_start(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pydantic_ai_harness.cdp_browser import _toolset as cdp_toolset

        launch_calls = 0

        @asynccontextmanager
        async def fail_on_launch(**kwargs: object) -> AsyncGenerator[object]:
            nonlocal launch_calls
            launch_calls += 1
            raise OSError('chrome launch reached')
            yield  # pragma: no cover

        monkeypatch.setattr(cdp_toolset, 'launch_chrome', fail_on_launch)
        toolset = cdp_toolset.CDPBrowserToolset[None]()
        toolset._lazy = True  # pyright: ignore[reportPrivateUsage]
        async with toolset:
            with set_current_egress_proxy(EgressProxy('http://127.0.0.1:4750')):
                with pytest.raises(ModelRetry, match=PRIVATE_ADDRESS_REASON):
                    await toolset.browser_cdp('Page.navigate', {'url': 'http://169.254.169.254/latest/meta-data/'})
                assert launch_calls == 0

                with pytest.raises(ModelRetry, match='Could not start Chrome: chrome launch reached'):
                    await toolset.browser_cdp('Page.navigate', {'url': 'http://origin.internal/'})
                assert launch_calls == 1

        direct_args: list[str] = []

        @asynccontextmanager
        async def capture_direct_launch(*, extra_args: Sequence[str] = (), **kwargs: object) -> AsyncGenerator[object]:
            direct_args.extend(extra_args)
            raise OSError('direct chrome launch reached')
            yield  # pragma: no cover

        monkeypatch.setattr(cdp_toolset, 'launch_chrome', capture_direct_launch)
        opted_out_cdp = cdp_toolset.CDPBrowserToolset[None](proxy=False)
        opted_out_cdp._lazy = True  # pyright: ignore[reportPrivateUsage]
        async with opted_out_cdp:
            with set_current_egress_proxy(EgressProxy('http://127.0.0.1:4750')):
                assert '(private/internal addresses blocked)' in opted_out_cdp._describe_tool()  # pyright: ignore[reportPrivateUsage]
                with pytest.raises(ModelRetry, match=PRIVATE_ADDRESS_REASON):
                    await opted_out_cdp.browser_cdp('Page.navigate', {'url': 'http://10.0.0.5/'})
                assert direct_args == []

                with pytest.raises(ModelRetry, match='Could not start Chrome: direct chrome launch reached'):
                    await opted_out_cdp.browser_cdp('Page.navigate', {'url': 'http://93.184.215.14/'})
                assert not any('http=socks5://' in arg for arg in direct_args)


@pytest.mark.skipif(not WEBSOCKETS_INSTALLED, reason='websockets is not installed')
class TestBrowserCapabilityProxy:
    def test_a_proxy_url_becomes_an_egress_proxy_where_it_is_written(self) -> None:
        from pydantic_ai_harness.cdp_browser import CDPBrowser

        browser = CDPBrowser(proxy='socks5://127.0.0.1:1080')
        assert isinstance(browser.proxy, EgressProxy)
        assert browser.proxy.url == 'socks5://127.0.0.1:1080'

    def test_a_malformed_proxy_url_fails_where_it_is_written(self) -> None:
        from pydantic_ai_harness.cdp_browser import CDPBrowser

        with pytest.raises(UserError, match='scheme'):
            CDPBrowser(proxy='ftp://127.0.0.1:21')


@pytest.mark.skipif(not PLAYWRIGHT_INSTALLED, reason='playwright is not installed')
def test_playwright_instructions_and_proxied_custom_policy_preserve_subclass_state_without_changing_direct_mode() -> (
    None
):
    from pydantic_ai import RunContext
    from pydantic_ai.models.test import TestModel
    from pydantic_ai.usage import RunUsage
    from pydantic_ai_harness._egress_tunnel import proxied_egress_policy
    from pydantic_ai_harness.playwright import PlaywrightBrowser

    class StatefulPathPolicy(EgressPolicy):
        denied_path: str

        def __init__(self, denied_path: str) -> None:
            super().__init__(allowed_domains=['internal.corp'], block_private_addresses=True)
            object.__setattr__(self, 'denied_path', denied_path)

        def refuse(self, request: EgressRequest) -> str | None:
            if self.denied_path in request.url:
                return 'denied path'
            return super().refuse(request)

    class BareCustomPolicy(EgressPolicy):
        def refuse(self, request: EgressRequest) -> str | None:
            return 'custom'

    # Direct-mode `EgressPolicy` stays untouched when no proxy is configured.
    bare_direct = BareCustomPolicy(block_private_addresses=False)
    assert bare_direct.enforced() is False
    assert (
        bare_direct.refuse(
            EgressRequest(url='http://example.com/', kind='navigation', resource_type='document', top_level=True)
        )
        == 'custom'
    )
    assert (
        EgressPolicy(block_private_addresses=False).refuse(
            EgressRequest(url='http://169.254.169.254/', kind='navigation', resource_type='document', top_level=True)
        )
        is None
    )

    # Proxy-mode wrapping preserves extra subclass attributes/overrides, disables local DNS/private-IP blocking,
    # and blocks cloud-metadata IP literals unconditionally.
    proxied = proxied_egress_policy(StatefulPathPolicy('/private'))
    assert proxied.enforced() is True
    assert (
        proxied.needs_resolution(
            EgressRequest(url='http://internal.corp/ok', kind='navigation', resource_type='document', top_level=True)
        )
        is False
    )
    assert (
        proxied.refuse(EgressRequest(url='about:blank', kind='navigation', resource_type='document', top_level=True))
        is None
    )
    assert (
        proxied.refuse(
            EgressRequest(url='data:text/plain,ok', kind='subresource', resource_type='image', top_level=False)
        )
        is None
    )
    assert (
        proxied.refuse(
            EgressRequest(
                url='http://internal.corp/private', kind='navigation', resource_type='document', top_level=True
            )
        )
        == 'denied path'
    )
    assert (
        proxied.refuse(
            EgressRequest(url='http://169.254.169.254/', kind='navigation', resource_type='document', top_level=True)
        )
        == 'blocked private or link-local address'
    )
    assert (
        proxied.refuse(
            EgressRequest(url='http://10.0.0.5/asset.js', kind='subresource', resource_type='script', top_level=False)
        )
        is None
    )

    # `_tunnel_policy` keeps `allowed_domains` on the HTTP tunnel only when `allowlist_reach` covers all request kinds.
    from typing import get_args

    from pydantic_ai_harness._egress_tunnel import (
        _tunnel_policy,  # pyright: ignore[reportPrivateUsage]
    )

    default_reach = EgressPolicy(allowed_domains=['allowed.corp'])
    default_tunnel = _tunnel_policy(default_reach, enforce_policy_on_all=False)
    assert default_tunnel is not None and default_tunnel.allowed_domains is None

    full_reach = EgressPolicy(
        allowed_domains=['allowed.corp'],
        allowlist_reach=frozenset(get_args(RequestKind)),
    )
    full_tunnel = _tunnel_policy(full_reach, enforce_policy_on_all=False)
    assert full_tunnel is not None and full_tunnel.allowed_domains == ['allowed.corp']
    assert (
        full_tunnel.refuse(EgressRequest(url='ws://other.corp:443/', kind='data', resource_type='websocket'))
        == 'domain not in allowed_domains'
    )

    # The HTTP/HTTPS tunnel (`enforce_policy_on_all=False`) does not feed synthetic `resource_type='websocket'`
    # requests into a custom `refuse()` override, while the WebSocket tunnel (`enforce_policy_on_all=True`) does.
    class NoWebSocketsPolicy(EgressPolicy):
        def refuse(self, request: EgressRequest) -> str | None:
            if request.resource_type == 'websocket':
                return 'websockets disabled'
            return super().refuse(request)

    http_tunnel_pol = _tunnel_policy(NoWebSocketsPolicy(), enforce_policy_on_all=False)
    ws_tunnel_pol = _tunnel_policy(NoWebSocketsPolicy(), enforce_policy_on_all=True)
    ws_req = EgressRequest(url='ws://example.com:443/', kind='data', resource_type='websocket', top_level=False)
    doc_req = EgressRequest(url='http://example.com/', kind='navigation', resource_type='document', top_level=True)
    assert http_tunnel_pol is not None and http_tunnel_pol.refuse(ws_req) is None
    assert ws_tunnel_pol is not None and ws_tunnel_pol.refuse(ws_req) == 'websockets disabled'
    assert ws_tunnel_pol.refuse(doc_req) is None

    browser = PlaywrightBrowser(proxy='http://127.0.0.1:4750')
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    instructions = browser.get_instructions()(ctx)
    assert instructions is not None
    assert '(private/internal addresses blocked)' not in instructions
    direct = PlaywrightBrowser().get_instructions()(ctx)
    assert direct is not None and '(private/internal addresses blocked)' in direct
