"""A loopback SOCKS5 listener that relays a browser's connections to an upstream egress proxy.

Chrome's `--proxy-server` flags carry a URL, and nothing else: no custom headers, no credentials without an
interactive auth prompt, and no way to use a Python `ssl.SSLContext` for the proxy hop. So a launched browser
connects to this listener instead, which makes the hop to the [`EgressProxy`][pydantic_ai.capabilities.EgressProxy] itself and
passes the destination's hostname through unchanged, leaving the proxy to resolve it and apply its own ACL.

`--proxy-bypass-list=<-loopback>` removes Chrome's implicit exemption for loopback and link-local destinations,
`--force-webrtc-ip-handling-policy=disable_non_proxied_udp` keeps WebRTC from sending UDP outside the proxy, and
`--host-resolver-rules` disables browser-side hostname resolution so names only leave over the tunnel.
Chrome has no fallback to a direct connection, so a connection the listener does not relay fails.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import ipaddress
import ssl
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from typing import get_args

import anyio
import httpx2

from pydantic_ai._ssrf import (
    _decode_zone_id,  # pyright: ignore[reportPrivateUsage]
    is_cloud_metadata_ip,
)
from pydantic_ai._utils import run_in_executor
from pydantic_ai.capabilities.egress import EgressProxy
from pydantic_ai_harness._browser_egress import (
    BLANK_PAGE,
    PRIVATE_ADDRESS_REASON,
    EgressPolicy,
    EgressRequest,
    RequestKind,
    url_host,
)

SETUP_TIMEOUT_SECONDS = 10.0
"""How long a connection gets to name its destination and reach it."""
CLOSE_GRACE_SECONDS = 1.0
"""How long a closed connection's unsent data gets to reach its peer before it is dropped."""
READ_SIZE = 65_536
REPLY_CONNECTED = b'\x05\x00\x00\x01\x00\x00\x00\x00\x00\x00'
REPLY_NOT_ALLOWED = b'\x05\x02\x00\x01\x00\x00\x00\x00\x00\x00'
MAX_RESPONSE_HEAD_BYTES = 16_384
"""Largest `CONNECT` response head a proxy may send before the tunnel is refused."""
MAX_INTERIM_CONNECT_HEADS = 5
"""Most interim `1xx` response heads accepted before a final `CONNECT` status."""
_FULL_ALLOWLIST_REACH: frozenset[RequestKind] = frozenset(get_args(RequestKind))

Connection = tuple[asyncio.StreamReader, asyncio.StreamWriter]
"""A connected stream, as `asyncio.open_connection` returns it."""
Dialer = Callable[[str, int], Awaitable[Connection | None]]
"""Opens a connection to a host and port, or returns `None` when the destination is refused."""


def proxied_chromium_args(http_socks_port: int, ws_socks_port: int | None = None) -> list[str]:
    """The Chrome flags that send a launched browser's traffic through the listener on `http_socks_port`.

    With `ws_socks_port` (`CDPBrowser` and `PlaywrightBrowser`, whose WebSocket listeners apply the full egress policy),
    `http` and `https` go to `http_socks_port` and `ws` and `wss` to `ws_socks_port`. Without it, every scheme goes to
    `http_socks_port`.
    """
    if ws_socks_port is None:
        proxy_server = f'socks5://127.0.0.1:{http_socks_port}'
    else:
        http_socks = f'socks5://127.0.0.1:{http_socks_port}'
        proxy_server = f'http={http_socks};https={http_socks};socks=socks5://127.0.0.1:{ws_socks_port}'
    return [
        f'--proxy-server={proxy_server}',
        # Chrome exempts loopback and link-local destinations from a proxy by default, and a page's script can
        # reach an internal service on 127.0.0.1 that way. `<-loopback>` removes the exemption, so those
        # destinations are relayed too. The proxy's own address is never proxied.
        '--proxy-bypass-list=<-loopback>',
        '--force-webrtc-ip-handling-policy=disable_non_proxied_udp',
        '--webrtc-ip-handling-policy=disable_non_proxied_udp',
        '--disable-quic',
        '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1',
    ]


@asynccontextmanager
async def egress_proxy_tunnel(
    egress_proxy: EgressProxy,
    policy: EgressPolicy | None = None,
    *,
    enforce_policy_on_all: bool = False,
) -> AsyncGenerator[int]:
    """Serve a SOCKS5 listener on a loopback port that dials `egress_proxy`, and yield the port.

    With a `policy`, each connection is checked against `blocked_domains` (plus `allowed_domains` under
    `enforce_policy_on_all`, or on the HTTP tunnel when `allowlist_reach` covers all request kinds including
    `subresource` and `subframe`) before it is dialed. Under `enforce_policy_on_all`, a custom `EgressPolicy.refuse`
    override also runs against the socket's `ws://host:port/` view, which is what WebSocket listeners
    (`CDPBrowser`'s and `PlaywrightBrowser`'s) need.

    The policy's address rules never apply here: the hostname goes to the upstream proxy, which resolves it and
    decides whether it may be reached (while literal cloud-metadata IP addresses remain blocked client-side).
    """
    checked_policy = _tunnel_policy(policy, enforce_policy_on_all=enforce_policy_on_all)

    async def dial(host: str, port: int) -> Connection | None:
        if not _allows_tunnel_destination(checked_policy, host, port):
            return None
        try:
            return await open_via_egress_proxy(egress_proxy, host, port)
        except OSError:
            # A refused or unreachable proxy fails the connection closed: there is no direct fallback.
            return None

    async with socks5_relay(dial, name='egress-proxy-relay') as port:
        yield port


class _ProxiedEgressPolicy(EgressPolicy):
    """Proxy-mode view of an `EgressPolicy`: preserves subclass overrides and state, skips local lookups, blocks metadata literals."""

    _inner: EgressPolicy

    def __init__(self, policy: EgressPolicy) -> None:
        cloned = copy.copy(policy)
        object.__setattr__(cloned, 'block_private_addresses', False)
        super().__init__(
            allowed_domains=policy.allowed_domains,
            blocked_domains=policy.blocked_domains,
            include_subdomains=policy.include_subdomains,
            block_private_addresses=False,
            allowlist_reach=policy.allowlist_reach,
            resolved_kinds=policy.resolved_kinds,
        )
        object.__setattr__(self, '_inner', cloned)

    def refuse(self, request: EgressRequest) -> str | None:
        if request.url != BLANK_PAGE:
            host = url_host(request.url)
            if host is not None and is_cloud_metadata_ip(_decode_zone_id(host.rstrip('.'))):
                return PRIVATE_ADDRESS_REASON
        return self._inner.refuse(request)

    def needs_resolution(self, request: EgressRequest) -> bool:
        return False

    def enforced(self) -> bool:
        return True

    def describe(self) -> str:
        return self._inner.describe()


def proxied_egress_policy(policy: EgressPolicy) -> EgressPolicy:
    """Return a proxy-mode wrapper around `policy` that preserves subclass state and overrides."""
    return _ProxiedEgressPolicy(policy)


def _tunnel_policy(policy: EgressPolicy | None, *, enforce_policy_on_all: bool) -> EgressPolicy | None:
    """Return the policy enforced at the tunnel's socket layer, or `None` when none is."""
    if policy is None:
        return None
    if enforce_policy_on_all:
        return proxied_egress_policy(policy)
    full_reach = _FULL_ALLOWLIST_REACH <= set(policy.allowlist_reach)
    return proxied_egress_policy(
        EgressPolicy(
            allowed_domains=policy.allowed_domains if full_reach else None,
            blocked_domains=policy.blocked_domains,
            include_subdomains=policy.include_subdomains,
            block_private_addresses=False,
            allowlist_reach=frozenset({'data'}) if full_reach else frozenset(),
            resolved_kinds=frozenset(),
        )
    )


def _allows_tunnel_destination(checked_policy: EgressPolicy | None, host: str, port: int) -> bool:
    """Whether `host`:`port` clears the unconditional metadata check and any socket-layer `checked_policy`."""
    if is_cloud_metadata_ip(_decode_zone_id(host.rstrip('.'))):
        return False
    if checked_policy is None:
        return True
    request = EgressRequest(url=_websocket_url(host, port), kind='data', resource_type='websocket', top_level=False)
    host_name = url_host(request.url)
    return host_name is not None and host_name == host.lower() and checked_policy.refuse(request) is None


def _websocket_url(host: str, port: int) -> str:
    """A URL naming `host` and `port`, for the policy's host parsing."""
    authority = f'[{host}]' if ':' in host else host
    return f'ws://{authority}:{port}/'


@asynccontextmanager
async def socks5_relay(dial: Dialer, *, name: str) -> AsyncGenerator[int]:
    """Serve a SOCKS5 `CONNECT` proxy on a loopback port for the lifetime of the block, and yield the port."""
    connections: set[asyncio.Task[None]] = set()
    stopping = False

    def accepted(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if stopping:
            writer.close()
            return
        task = asyncio.create_task(relay(dial, reader, writer), name=name)
        connections.add(task)
        task.add_done_callback(connections.discard)
        task.add_done_callback(lambda _: writer.is_closing() or writer.transport.abort())

    server = await asyncio.start_server(accepted, '127.0.0.1', 0)
    try:
        yield server.sockets[0].getsockname()[1]
    finally:
        stopping = True
        server.close()
        for task in connections:
            task.cancel()
        with anyio.CancelScope(shield=True):
            await asyncio.gather(*connections, return_exceptions=True)


async def relay(dial: Dialer, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Relay one connection to the destination it asks for; anything malformed closes it unrelayed."""
    writers = [writer]
    try:
        with suppress(OSError, EOFError, ValueError):
            with anyio.fail_after(SETUP_TIMEOUT_SECONDS):
                host, port = await read_destination(reader, writer)
                destination = await dial(host, port)
            if destination is None:
                writer.write(REPLY_NOT_ALLOWED)
                await writer.drain()
                return
            upstream_reader, upstream_writer = destination
            writers.append(upstream_writer)
            writer.write(REPLY_CONNECTED)
            await writer.drain()
            async with anyio.create_task_group() as tg:

                async def pipe(source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
                    with suppress(OSError):
                        while data := await source.read(READ_SIZE):
                            sink.write(data)
                            await sink.drain()
                    tg.cancel_scope.cancel()

                tg.start_soon(pipe, reader, upstream_writer)
                tg.start_soon(pipe, upstream_reader, writer)
    finally:
        # A transport with unsent data stays open until its peer reads it, which a stalled peer never does.
        for open_writer in writers:
            open_writer.close()
        unclosed = list(writers)
        try:
            with anyio.move_on_after(CLOSE_GRACE_SECONDS, shield=True):
                for open_writer in writers:
                    with suppress(OSError):
                        await open_writer.wait_closed()
                    unclosed.remove(open_writer)
        finally:
            # On Python 3.13 and older, aborting a transport whose close has finished raises `AttributeError`.
            for open_writer in unclosed:
                open_writer.transport.abort()


async def read_destination(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> tuple[str, int]:
    """Answer the SOCKS5 greeting and return the host and port asked for, raising `ValueError` on anything else."""
    version, method_count = await reader.readexactly(2)
    methods = await reader.readexactly(method_count)
    if version != 5 or 0 not in methods:
        raise ValueError('not a SOCKS5 client offering no authentication')
    writer.write(b'\x05\x00')
    await writer.drain()
    _, command, _, address_type = await reader.readexactly(4)
    if command != 1:
        raise ValueError('only CONNECT is supported')
    match address_type:
        case 1:
            host = str(ipaddress.IPv4Address(await reader.readexactly(4)))
        case 3:
            size = (await reader.readexactly(1))[0]
            host = (await reader.readexactly(size)).decode('ascii')
        case 4:
            host = str(ipaddress.IPv6Address(await reader.readexactly(16)))
        case _:
            raise ValueError('unknown address type')
    return host, int.from_bytes(await reader.readexactly(2))


async def open_via_egress_proxy(egress_proxy: EgressProxy, host: str, port: int) -> Connection:
    """Connect to `host`:`port` through `egress_proxy`, raising `OSError` when the proxy refuses.

    The hostname is sent as written, so the proxy resolves it: nothing is looked up here, and a name that only
    resolves on the proxy's network works.
    """
    if not host or any(ord(character) <= 0x20 or ord(character) >= 0x7F for character in host):
        # A host that would split the `CONNECT` request line, fail ASCII/latin-1 encoding, or carry control bytes.
        raise OSError('destination host is not a valid hostname')
    if not 0 < port < 65_536:
        raise OSError(f'destination port {port} is out of range')
    scheme, proxy_host, proxy_port, credentials = _proxy_parts(egress_proxy.url)
    if scheme in ('socks5', 'socks5h'):
        reader, writer = await asyncio.open_connection(proxy_host, proxy_port)
        try:
            await _socks5_handshake(reader, writer, host, port, credentials)
        except BaseException:
            writer.close()
            raise
        return reader, writer
    context = await _proxy_ssl_context(egress_proxy) if scheme == 'https' else None
    if context is None:
        reader, writer = await asyncio.open_connection(proxy_host, proxy_port)
    else:
        reader, writer = await asyncio.open_connection(proxy_host, proxy_port, ssl=context, server_hostname=proxy_host)
    try:
        await _connect_handshake(reader, writer, egress_proxy, host, port, credentials)
    except BaseException:
        writer.close()
        raise
    return reader, writer


def _proxy_parts(url: str) -> tuple[str, str, int, tuple[str, str] | None]:
    """Split a proxy URL into its scheme, ASCII wire host, port and percent-decoded credentials."""
    try:
        parsed = httpx2.URL(url)
    except httpx2.InvalidURL:
        raise OSError('proxy URL is not a valid URL') from None
    scheme = parsed.scheme
    default_port = {'http': 80, 'https': 443, 'socks5': 1080, 'socks5h': 1080}.get(scheme)
    if default_port is None:
        raise OSError('proxy URL has an unsupported scheme')
    raw_host = parsed.raw_host
    if not raw_host:
        raise OSError('proxy URL names no host')
    host = raw_host.decode('ascii').strip('[]')
    port = parsed.port if parsed.port is not None else default_port
    credentials = (parsed.username, parsed.password) if parsed.userinfo else None
    return scheme, host, port, credentials


async def _proxy_ssl_context(egress_proxy: EgressProxy) -> ssl.SSLContext:
    """The context for a `https://` proxy hop, loaded off the event loop when it reads CA files."""
    verify = egress_proxy.verify
    if isinstance(verify, ssl.SSLContext):
        return verify
    if verify is False:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        return context
    cafile = verify if isinstance(verify, str) else None
    return await run_in_executor(ssl.create_default_context, ssl.Purpose.SERVER_AUTH, cafile=cafile)


def _proxy_header_lines(headers: dict[str, str], credentials: tuple[str, str] | None) -> list[str]:
    """The `Proxy-Authorization` and configured header lines of a `CONNECT` request."""
    lines: list[str] = []
    if credentials is not None and not any(name.lower() == 'proxy-authorization' for name in headers):
        user, password = credentials
        token = base64.b64encode(f'{user}:{password}'.encode()).decode()
        lines.append(f'Proxy-Authorization: Basic {token}')
    for name, value in headers.items():
        if (
            not name
            or any(ord(c) <= 0x20 or ord(c) >= 0x7F or c == ':' for c in name)
            or any(c in '\r\n\0' or ord(c) > 0xFF for c in value)
        ):
            raise OSError('proxy header contains an invalid HTTP/1.1 header character')
        lines.append(f'{name}: {value}')
    return lines


async def _read_response_head(reader: asyncio.StreamReader) -> bytes:
    """Read a proxy's response head line by line, so the reader is left at the tunnel's first byte rather than past it."""
    head = bytearray()
    while not head.endswith(b'\r\n\r\n'):
        line = await reader.readline()
        if not line:
            raise OSError('upstream proxy closed the connection during CONNECT')
        head.extend(line)
        if len(head) > MAX_RESPONSE_HEAD_BYTES:
            raise OSError('upstream proxy sent an oversized CONNECT response')
    return bytes(head)


async def _connect_handshake(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    egress_proxy: EgressProxy,
    host: str,
    port: int,
    credentials: tuple[str, str] | None,
) -> None:
    """`CONNECT` through an `http://` or `https://` proxy, raising `OSError` unless it opens the tunnel."""
    authority = f'[{host}]:{port}' if ':' in host else f'{host}:{port}'
    lines = [f'CONNECT {authority} HTTP/1.1', f'Host: {authority}']
    lines.extend(_proxy_header_lines(dict(egress_proxy.headers or {}), credentials))
    writer.write('\r\n'.join(lines).encode('latin-1') + b'\r\n\r\n')
    await writer.drain()
    for _ in range(MAX_INTERIM_CONNECT_HEADS + 1):
        status = (await _read_response_head(reader)).partition(b'\r\n')[0].split(b' ', 2)
        if len(status) < 2 or len(status[1]) != 3 or not status[1].isdigit():
            raise OSError('upstream proxy refused CONNECT')
        code = int(status[1])
        if 100 <= code < 200:
            continue
        if 200 <= code < 300:
            return
        raise OSError('upstream proxy refused CONNECT')
    raise OSError('upstream proxy refused CONNECT')


async def _socks5_handshake(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    host: str,
    port: int,
    credentials: tuple[str, str] | None,
) -> None:
    """`CONNECT` through a `socks5://` or `socks5h://` proxy, raising `OSError` unless it opens the tunnel."""
    writer.write(b'\x05\x02\x00\x02' if credentials is not None else b'\x05\x01\x00')
    await writer.drain()
    version, method = await reader.readexactly(2)
    if version != 5:
        raise OSError('upstream proxy is not a SOCKS5 server')
    if method == 2:
        await _socks5_authenticate(reader, writer, credentials)
    elif method != 0:
        raise OSError('upstream proxy offered no acceptable SOCKS5 authentication method')
    writer.write(b'\x05\x01\x00' + _socks5_address(host) + port.to_bytes(2, 'big'))
    await writer.drain()
    version, reply, _, address_type = await reader.readexactly(4)
    if version != 5 or reply != 0:
        raise OSError('upstream proxy refused CONNECT')
    await _read_socks5_reply_address(reader, address_type)


async def _socks5_authenticate(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, credentials: tuple[str, str] | None
) -> None:
    """Answer the SOCKS5 username/password exchange the proxy asked for, raising `OSError` unless it is accepted."""
    if credentials is None:
        raise OSError('upstream proxy asked for credentials that were not configured')
    user, password = credentials
    user_bytes = user.encode()
    password_bytes = password.encode()
    if len(user_bytes) > 255 or len(password_bytes) > 255:
        raise OSError('SOCKS5 credentials are longer than 255 bytes')
    writer.write(bytes((1, len(user_bytes))) + user_bytes + bytes((len(password_bytes),)) + password_bytes)
    await writer.drain()
    _, status = await reader.readexactly(2)
    if status != 0:
        raise OSError('upstream proxy rejected the SOCKS5 credentials')


async def _read_socks5_reply_address(reader: asyncio.StreamReader, address_type: int) -> None:
    """Consume the address and port a successful SOCKS5 reply carries."""
    match address_type:
        case 1:
            await reader.readexactly(4)
        case 3:
            await reader.readexactly((await reader.readexactly(1))[0])
        case 4:
            await reader.readexactly(16)
        case _:
            raise OSError('upstream proxy replied with an unknown address type')
    await reader.readexactly(2)


def _socks5_address(host: str) -> bytes:
    """Encode `host` as a SOCKS5 address, sending a name as a name so the proxy resolves it."""
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if isinstance(literal, ipaddress.IPv4Address):
        return b'\x01' + literal.packed
    if isinstance(literal, ipaddress.IPv6Address):
        return b'\x04' + literal.packed
    name = host.encode('ascii')
    if len(name) >= 256:
        raise OSError(f'destination host {host!r} is not a valid name')
    return b'\x03' + bytes((len(name),)) + name
