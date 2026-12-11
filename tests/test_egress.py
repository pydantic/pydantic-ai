"""Integration tests for run-scoped egress: `Egress`, and the fetch surfaces it routes.

Every destination here is a name this process cannot resolve (`origin.internal`), and the only thing that resolves it
is the local proxy each test starts, which records what reached it. That is the claim: in proxy mode the hostname
travels to the proxy untouched, nothing is looked up locally, and a proxy that refuses is an error rather than a
direct connection.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import ssl
import threading
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from importlib.machinery import ModuleSpec
from urllib.parse import urlsplit

import certifi
import httpx2
import pytest

import pydantic_ai
import pydantic_ai._ssrf
import pydantic_ai.capabilities.egress as egress_module
from pydantic_ai import Agent
from pydantic_ai._egress import (
    check_construction_egress,
    coerce_egress_proxy,
    current_egress_proxy,
    egress_proxy_endpoint_id,
    restore_run_egress_proxy,
    root_egress_endpoint_id,
    set_current_egress_proxy,
    to_httpx2_proxy,
)
from pydantic_ai.capabilities import (
    CapabilityOrdering,
    CombinedCapability,
    Egress,
    EgressProxy,
    EgressProxyParam,
    WebFetch,
    WrapperCapability,
)
from pydantic_ai.common_tools.web_fetch import WebFetchLocalTool, web_fetch_tool
from pydantic_ai.durable_exec import DurabilityEngineSpec, DurableRunContext
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import (
    ImageUrl,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import (
    _open_request_download_budget,  # pyright: ignore[reportPrivateUsage]
    download_item,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext, Tool
from pydantic_ai.usage import RunUsage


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
    denies a destination answers.
    """

    origins: dict[tuple[str, int], tuple[str, int]]
    connect_status: int = 200
    requests: list[Recorded] = field(default_factory=list[Recorded])
    connections: set[asyncio.Task[None]] = field(default_factory=set[asyncio.Task[None]])
    server: asyncio.Server | None = None
    port: int = 0

    @property
    def url(self) -> str:
        return f'http://127.0.0.1:{self.port}'

    async def start(self) -> ProxyServer:
        self.server = await asyncio.start_server(self._accepted, '127.0.0.1', 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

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


async def _pipe(source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
    with suppress(OSError):
        while chunk := await source.read(65_536):
            sink.write(chunk)
            await sink.drain()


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
    *, connect_status: int = 200, origin_host: str = 'origin.internal'
) -> AsyncGenerator[tuple[ProxyServer, Origin]]:
    """Start an origin and a proxy that reaches it under `origin_host`, and yield both."""
    origin = await Origin().start()
    proxy = ProxyServer(
        {(origin_host, 80): ('127.0.0.1', origin.port), (origin_host, 443): ('127.0.0.1', origin.port)},
        connect_status=connect_status,
    )
    await proxy.start()
    try:
        yield proxy, origin
    finally:
        await proxy.stop()
        await origin.stop()


def calls_then_replies(name: str, args: dict[str, object]) -> FunctionModel:
    """A model that calls `name` once with `args`, then replies."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart(name, args)])

    return FunctionModel(respond)


class TestEgressProxyRouting:
    async def test_a_local_web_fetch_sends_the_original_hostname_to_the_proxy(self) -> None:
        """`Egress(proxy)` routes the bundled local fetch tool, and the proxy sees the name the URL spelled."""
        async with proxied_origin() as (proxy, origin):
            agent = Agent(
                calls_then_replies('web_fetch', {'url': 'http://origin.internal/hello'}),
                capabilities=[Egress(proxy.url), WebFetch(native=False, local=True)],
            )
            result = await agent.run('fetch it')

        (recorded,) = proxy.requests
        assert recorded.method == 'GET'
        assert recorded.target == 'http://origin.internal/hello'
        assert recorded.host == 'origin.internal'
        assert origin.hits == ['/hello']
        assert 'proxied hello' in str(result.all_messages())

    async def test_explicit_web_fetch_proxy_routes_and_overrides_run_egress(self) -> None:
        """An explicit `WebFetch(proxy=...)` routes through its own proxy with or without a run-level `Egress`."""
        async with proxied_origin() as (proxy, origin):
            standalone = Agent(
                calls_then_replies('web_fetch', {'url': 'http://origin.internal/hello'}),
                capabilities=[WebFetch(native=False, local=True, proxy=proxy.url)],
            )
            overriding = Agent(
                calls_then_replies('web_fetch', {'url': 'http://origin.internal/hello'}),
                capabilities=[Egress('http://127.0.0.1:1'), WebFetch(native=False, local=True, proxy=proxy.url)],
            )
            res_a = await standalone.run('fetch standalone')
            res_b = await overriding.run('fetch overriding')

        assert [r.host for r in proxy.requests] == ['origin.internal', 'origin.internal']
        assert origin.hits == ['/hello', '/hello']
        assert 'proxied hello' in str(res_a.all_messages())
        assert 'proxied hello' in str(res_b.all_messages())

    async def test_domain_lists_canonicalize_ip_literal_spellings_in_proxy_mode(self) -> None:
        """`blocked_domains` entries for IP literals block `inet_aton` IPv4 and expanded/zoned IPv6 spellings before the proxy."""
        async with proxied_origin() as (proxy, _):
            for alternate_url in (
                'http://0xa000005/x',
                'http://167772165/x',
                'http://012.0.0.5/x',
                'http://10.5/x',
                'http://[fd00:0:0:0:0:0:0:5]/x',
                'http://[fe80::1%25eth0]/x',
            ):
                with pytest.raises(ValueError, match='is blocked'):
                    await pydantic_ai._ssrf.safe_download(
                        alternate_url,
                        proxy=proxy.url,
                        blocked_domains=['10.0.0.5', '[fd00::5]', 'fe80::1%eth0'],
                    )
        assert proxy.requests == []

    async def test_a_file_url_download_goes_through_the_run_proxy(self) -> None:
        """A `FileUrl` download is routed by the proxy the run bound, hostname unchanged.

        `download_item` is the call every model adapter makes for a URL in a prompt, inside the request's download
        budget. It is driven directly here because the adapter's own SDK request is not what this claim is about.
        """
        async with proxied_origin() as (proxy, origin):
            with set_current_egress_proxy(EgressProxy(proxy.url)):
                with _open_request_download_budget():
                    downloaded = await download_item(
                        ImageUrl(url='http://origin.internal/hello', media_type='text/plain'), data_format='text'
                    )

        (recorded,) = proxy.requests
        assert recorded.host == 'origin.internal'
        assert origin.hits == ['/hello']
        assert 'proxied hello' in downloaded['data']

    async def test_https_connects_to_the_proxy_with_the_original_authority(self) -> None:
        """An `https://` hop is a `CONNECT` naming the URL's host, not a locally resolved address."""
        async with proxied_origin(connect_status=403) as (proxy, _):
            with pytest.raises(httpx2.RequestError, match='403'):
                await pydantic_ai._ssrf.safe_download('https://origin.internal/hello', proxy=proxy.url)

        (recorded,) = proxy.requests
        assert recorded.method == 'CONNECT'
        assert recorded.target == 'origin.internal:443'

    async def test_an_ipv6_zone_id_stays_bracketed_and_encoded_in_the_proxied_host_header(self) -> None:
        """A `%25` zone ID is decoded only for a socket lookup, which proxy mode never makes.

        httpx2 writes the request target of an IPv6 literal without brackets, which the local proxy cannot forward.
        """
        async with proxied_origin() as (proxy, _):
            with pytest.raises(httpx2.RequestError):
                await pydantic_ai._ssrf.safe_download('http://[fe80::1%25eth0]/hello', proxy=proxy.url)

        assert [request.host for request in proxy.requests] == ['[fe80::1%25eth0]']

    async def test_an_unreachable_proxy_fails_closed(self) -> None:
        """With the proxy down the request fails, though the origin is reachable directly."""
        async with proxied_origin() as (_, origin):
            with pytest.raises(httpx2.RequestError, match='All connection attempts failed'):
                await pydantic_ai._ssrf.safe_download(
                    f'http://127.0.0.1:{origin.port}/hello', proxy='http://127.0.0.1:1', allow_local=True
                )

        assert origin.hits == []

    async def test_a_refusing_proxy_fails_closed(self) -> None:
        """A refused `CONNECT` is an error, and nothing is fetched directly afterwards."""
        async with proxied_origin(connect_status=403) as (proxy, origin):
            with pytest.raises(httpx2.RequestError, match='403'):
                await pydantic_ai._ssrf.safe_download('https://origin.internal/hello', proxy=proxy.url)

        assert origin.hits == []

    async def test_no_proxy_in_the_environment_cannot_bypass_the_egress_proxy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`NO_PROXY` and the other environment proxy settings have no say in proxy mode."""
        monkeypatch.setenv('NO_PROXY', '*')
        monkeypatch.setenv('no_proxy', '*')
        async with proxied_origin() as (proxy, origin):
            response = await pydantic_ai._ssrf.safe_download('http://origin.internal/hello', proxy=proxy.url)

        assert response.status_code == 200
        assert [request.host for request in proxy.requests] == ['origin.internal']
        assert origin.hits == ['/hello']

    async def test_proxy_headers_and_basic_auth_reach_the_proxy(self) -> None:
        """`EgressProxy.headers` and URL credentials stay on the proxy hop: custom headers work on `CONNECT` (`https://`) and refuse plain `http://`."""
        async with proxied_origin() as (proxy, origin):
            url = proxy.url.replace('http://', 'http://user:p%40ss@')
            # URL Basic auth on plain `http://` reaches the proxy and is stripped before `Origin`.
            response = await pydantic_ai._ssrf.safe_download('http://origin.internal/hello', proxy=EgressProxy(url))
            assert response.status_code == 200

            # Custom non-`Proxy-Authorization` headers refuse plain `http://` fail-closed before touching the network.
            custom_proxy = EgressProxy(url, headers={'X-Egress-Token': 'secret'})
            with pytest.raises(httpx2.RequestError, match='Plain `http://` destinations cannot be requested'):
                await pydantic_ai._ssrf.safe_download('http://origin.internal/hello', proxy=custom_proxy)

        expected_auth = 'Basic ' + base64.b64encode(b'user:p@ss').decode()
        (http_recorded,) = proxy.requests
        assert http_recorded.method == 'GET'
        assert http_recorded.headers['proxy-authorization'] == expected_auth
        assert origin.hits == ['/hello']
        assert 'proxy-authorization' not in origin.received_headers[0]

        async with proxied_origin(connect_status=403) as (refusing_proxy, refusing_origin):
            auth_url = refusing_proxy.url.replace('http://', 'http://user:p%40ss@')
            custom_https_proxy = EgressProxy(auth_url, headers={'X-Egress-Token': 'secret'})
            with pytest.raises(httpx2.RequestError, match='403'):
                await pydantic_ai._ssrf.safe_download('https://origin.internal/hello', proxy=custom_https_proxy)

        (connect_recorded,) = refusing_proxy.requests
        assert connect_recorded.method == 'CONNECT'
        assert connect_recorded.target == 'origin.internal:443'
        assert connect_recorded.headers['x-egress-token'] == 'secret'
        assert connect_recorded.headers['proxy-authorization'] == expected_auth
        assert refusing_origin.hits == []

    async def test_nothing_is_resolved_locally_in_proxy_mode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A name only the proxy can resolve is exactly the case this covers, so no lookup happens here."""

        async def never(hostname: str) -> list[str]:  # pragma: no cover
            raise AssertionError(f'resolved {hostname} locally')

        monkeypatch.setattr(pydantic_ai._ssrf, 'resolve_hostname', never)
        async with proxied_origin() as (proxy, origin):
            await pydantic_ai._ssrf.safe_download('http://origin.internal/hello', proxy=proxy.url)

        assert origin.hits == ['/hello']

    async def test_the_domain_lists_still_apply_before_the_proxy_is_asked(self) -> None:
        """A host the allowlist or blocklist refuses never reaches the proxy, including percent-encoded spellings."""
        async with proxied_origin() as (proxy, origin):
            with pytest.raises(ValueError, match='not in the allowed domains list'):
                await pydantic_ai._ssrf.safe_download(
                    'http://origin.internal/hello', proxy=proxy.url, allowed_domains=['other.internal']
                )
            with pytest.raises(ValueError, match='is blocked'):
                await pydantic_ai._ssrf.safe_download(
                    'http://%65vil.internal/hello', proxy=proxy.url, blocked_domains=['evil.internal']
                )
            with pytest.raises(ValueError, match='is blocked'):
                await pydantic_ai._ssrf.safe_download(
                    'http://%45vil.internal/hello', proxy=proxy.url, blocked_domains=['evil.internal']
                )
            for bad_url in ('http://evil.internal%2f/', 'http://evil.internal%25x/', 'http://evil.internal%00/'):
                with pytest.raises(ValueError, match='invalid hostname'):
                    await pydantic_ai._ssrf.safe_download(bad_url, proxy=proxy.url)
            for bad_bracketed in ('http://[v1.evil.internal:80]/', 'http://[127.0.0.1]/'):
                with pytest.raises(ValueError, match=r'invalid IPv6 literal|cannot be in brackets'):
                    await pydantic_ai._ssrf.safe_download(
                        bad_bracketed, proxy=proxy.url, blocked_domains=['evil.internal']
                    )

        assert proxy.requests == []
        assert origin.hits == []

        async with proxied_origin() as (proxy, origin):
            origin.redirects['/to-blocked'] = 'http://%65vil.internal/hello'
            with pytest.raises(ValueError, match='is blocked'):
                await pydantic_ai._ssrf.safe_download(
                    'http://origin.internal/to-blocked', proxy=proxy.url, blocked_domains=['evil.internal']
                )

        assert [r.target for r in proxy.requests] == ['http://origin.internal/to-blocked']
        assert origin.hits == ['/to-blocked']

    async def test_cloud_metadata_ip_literals_stay_blocked_in_proxy_mode_while_private_ips_route_to_proxy(self) -> None:
        """Cloud-metadata IP literals fail closed client-side in proxy mode; private IP literals route to the proxy."""
        async with proxied_origin() as (proxy, origin):
            for metadata_url in (
                'http://169.254.169.254/latest/meta-data/',
                'http://169.254.%31%36%39.254/latest/meta-data/',
                'http://2852039166/latest/meta-data/',
                'http://0xa9fea9fe/latest/meta-data/',
                'http://0251.0376.0251.0376/latest/meta-data/',
                'http://169.254.43518/latest/meta-data/',
                'http://100.6579400/latest/meta-data/',
                'http://100.100.100.200/latest/meta-data/',
                'http://[::ffff:169.254.169.254]/latest/meta-data/',
                'http://[fd00:ec2::254%25eth0]/latest/meta-data/',
            ):
                with pytest.raises(ValueError, match='Access to cloud metadata service'):
                    await pydantic_ai._ssrf.safe_download(metadata_url, proxy=proxy.url)

            assert proxy.requests == []

            origin.redirects['/to-imds'] = 'http://169.254.169.254/latest/meta-data/'
            origin.redirects['/to-imds-dec'] = 'http://2852039166/latest/meta-data/'
            origin.redirects['/to-imds-hex'] = 'http://0xa9fea9fe/latest/meta-data/'
            for hop_path in ('/to-imds', '/to-imds-dec', '/to-imds-hex'):
                with pytest.raises(ValueError, match='Access to cloud metadata service'):
                    await pydantic_ai._ssrf.safe_download(f'http://origin.internal{hop_path}', proxy=proxy.url)
            assert [r.target for r in proxy.requests] == [
                'http://origin.internal/to-imds',
                'http://origin.internal/to-imds-dec',
                'http://origin.internal/to-imds-hex',
            ]

            for non_ip in ('169..1.1', '1.2.3.4.5', '0x', '08.1.1.1', '300.1.1.1', '169.254.70000', '4294967296'):
                assert pydantic_ai._ssrf.is_cloud_metadata_ip(non_ip) is False

            proxy.origins[('10.0.0.5', 80)] = ('127.0.0.1', origin.port)
            proxy.origins[('127.0.0.1', 80)] = ('127.0.0.1', origin.port)
            private_resp = await pydantic_ai._ssrf.safe_download('http://10.0.0.5/hello', proxy=proxy.url)
            loopback_resp = await pydantic_ai._ssrf.safe_download('http://127.0.0.1/hello', proxy=proxy.url)

        assert private_resp.status_code == 200
        assert loopback_resp.status_code == 200


class TestEgressOptOut:
    async def test_proxy_false_opts_a_tool_out_of_the_run_proxy(self) -> None:
        """`WebFetch(proxy=False)` connects directly while the run still has an `Egress(proxy)`."""
        async with proxied_origin() as (proxy, origin):
            direct = web_fetch_tool(allow_local_urls=True, proxy=False)
            agent = Agent(
                calls_then_replies('web_fetch', {'url': f'http://127.0.0.1:{origin.port}/hello'}),
                capabilities=[Egress(proxy.url), WebFetch(native=False, local=direct, proxy=False)],
            )
            await agent.run('fetch it')

        assert proxy.requests == []
        assert origin.hits == ['/hello']

    def test_the_run_binding_is_restored_after_the_block(self) -> None:
        assert current_egress_proxy() is None
        with set_current_egress_proxy(EgressProxy('http://127.0.0.1:1')):
            assert current_egress_proxy() == EgressProxy('http://127.0.0.1:1')
        assert current_egress_proxy() is None


class TestEgressDurableRestoration:
    def test_restore_run_egress_proxy_rebuilds_the_active_proxy_in_a_fresh_context(self) -> None:
        """Out-of-context durable units (e.g. Temporal activities) restore `Egress` from `ctx.root_capability`."""
        agent = Agent(
            TestModel(),
            capabilities=[
                WebFetch(native=False, local=True),
                WrapperCapability(Egress('http://127.0.0.1:4750')),
            ],
        )
        ctx = RunContext(
            deps=None,
            model=TestModel(),
            usage=RunUsage(),
            agent=agent,
            root_capability=agent.root_capability,
        )
        assert current_egress_proxy() is None
        with restore_run_egress_proxy(None):
            assert current_egress_proxy() is None
        with restore_run_egress_proxy(ctx):
            assert current_egress_proxy() == EgressProxy('http://127.0.0.1:4750')
            # Already-bound contexts keep their active proxy untouched.
            with set_current_egress_proxy(EgressProxy('http://127.0.0.1:4751')):
                with restore_run_egress_proxy(ctx):
                    assert current_egress_proxy() == EgressProxy('http://127.0.0.1:4751')
        assert current_egress_proxy() is None

        # An agent without `Egress`, a single non-egress leaf, or a raw deferred bundle resolves to `None`:
        no_egress_agent = Agent(TestModel())
        no_egress_ctx = RunContext(
            deps=None, model=TestModel(), usage=RunUsage(), root_capability=no_egress_agent.root_capability
        )
        with restore_run_egress_proxy(no_egress_ctx):
            assert current_egress_proxy() is None

        leaf_ctx = RunContext(
            deps=None, model=TestModel(), usage=RunUsage(), root_capability=WebFetch(native=False, local=True)
        )
        with restore_run_egress_proxy(leaf_ctx):
            assert current_egress_proxy() is None

        deferred = CombinedCapability(
            [Egress('http://127.0.0.1:4750')], id='deferred_egress', description='deferred', defer_loading=True
        )
        deferred_ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), root_capability=deferred)
        with restore_run_egress_proxy(deferred_ctx):
            assert current_egress_proxy() is None

        # When an unrelated deferred group keeps `capabilities` in input order while `_dispatch` sorts by
        # `CapabilityOrdering`, `restore_run_egress_proxy` matches `CombinedCapability.wrap_run`'s innermost winner:
        @dataclass
        class _InnermostWrapper(WrapperCapability[object]):
            def get_ordering(self) -> CapabilityOrdering:
                return CapabilityOrdering(position='innermost')

        observed_in_run: list[EgressProxy | None] = []

        def check_tool() -> str:
            observed_in_run.append(current_egress_proxy())
            return 'ok'

        ordered_agent = Agent(
            TestModel(call_tools=['check_tool']),
            tools=[check_tool],
            capabilities=[
                _InnermostWrapper(Egress('http://127.0.0.1:4759', id='egress_inner')),
                Egress('http://127.0.0.1:4750', id='egress_outer'),
                CombinedCapability(
                    [WebFetch(native=False, local=True)],
                    id='deferred_tools',
                    description='deferred tools',
                    defer_loading=True,
                ),
            ],
        )
        ordered_agent.run_sync('go')
        assert observed_in_run == [EgressProxy('http://127.0.0.1:4759')]
        ordered_ctx = RunContext(
            deps=None, model=TestModel(), usage=RunUsage(), root_capability=ordered_agent.root_capability
        )
        with restore_run_egress_proxy(ordered_ctx):
            assert current_egress_proxy() == EgressProxy('http://127.0.0.1:4759')

        fallback_ctx = DurableRunContext.deserialize_run_context({}, deps=None)
        fallback_ctx.__dict__['root_capability'] = agent.root_capability
        with restore_run_egress_proxy(fallback_ctx):
            assert current_egress_proxy() == EgressProxy('http://127.0.0.1:4750')


class TestEgressConstruction:
    def test_defer_loading_egress_is_rejected(self) -> None:
        with pytest.raises(UserError, match="can't be deferred"):
            Agent(
                TestModel(),
                capabilities=[
                    CombinedCapability(
                        [Egress('http://127.0.0.1:4750')],
                        id='deferred_egress',
                        description='deferred',
                        defer_loading=True,
                    )
                ],
            )

        mutated = Egress('http://127.0.0.1:4750')
        mutated.defer_loading = True
        with pytest.raises(UserError, match="can't be deferred"):
            Agent(TestModel(), capabilities=[WrapperCapability(mutated, id='wrapped_egress')])

        dynamic_agent = Agent(
            TestModel(),
            capabilities=[
                lambda _ctx: CombinedCapability(
                    [Egress('http://127.0.0.1:4750')],
                    id='deferred_egress',
                    description='deferred',
                    defer_loading=True,
                )
            ],
        )
        with pytest.raises(UserError, match="can't be deferred"):
            dynamic_agent.run_sync('hi')

    def test_a_bad_proxy_url_fails_where_it_is_written(self) -> None:
        with pytest.raises(UserError, match='scheme'):
            Egress('ftp://proxy.internal:21')
        with pytest.raises(UserError, match='scheme'):
            web_fetch_tool(proxy='ftp://proxy.internal:21')

    def test_a_proxy_url_that_does_not_parse_fails_where_it_is_written(self) -> None:
        with pytest.raises(UserError, match='not a valid URL') as exc_info:
            Egress('http://admin:top-secret@proxy.internal:not-a-port')
        assert 'top-secret' not in str(exc_info.value)
        assert exc_info.value.__cause__ is None

    def test_a_proxy_url_that_names_no_host_fails_where_it_is_written(self) -> None:
        with pytest.raises(UserError, match='name a host') as exc_info:
            Egress('http://admin:top-secret@:3128')
        assert 'top-secret' not in str(exc_info.value)

    def test_headers_are_refused_on_a_socks_proxy(self) -> None:
        with pytest.raises(UserError, match='headers'):
            Egress(EgressProxy('socks5://proxy.internal:1080', headers={'X-A': '1'}))

    def test_socks_proxy_requires_socksio_for_httpx2(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real_find_spec = importlib.util.find_spec

        def missing_socksio(name: str, package: str | None = None) -> ModuleSpec | None:
            return None if name == 'socksio' else real_find_spec(name, package)

        monkeypatch.setattr(importlib.util, 'find_spec', missing_socksio)
        with pytest.raises(UserError, match=r'httpx2\[socks\]'):
            to_httpx2_proxy(EgressProxy('socks5h://proxy.internal:1080'))

    def test_public_egress_module_exports_only_egress_types(self) -> None:
        assert egress_module.__all__ == ('Egress', 'EgressProxy', 'EgressProxyParam')
        assert EgressProxyParam is not None
        assert 'EgressProxy' not in pydantic_ai.__all__
        assert [name for name in dir(EgressProxy('http://proxy.internal:3128')) if not name.startswith('_')] == [
            'headers',
            'url',
            'verify',
        ]

    @pytest.mark.skipif(importlib.util.find_spec('socksio') is None, reason='socksio is not installed')
    async def test_socks5h_proxy_routes_safe_download_with_remote_hostname(self) -> None:
        """`safe_download` sends the original hostname over a `socks5h://` `EgressProxy`."""
        origin = await Origin().start()
        seen_hosts: list[tuple[int, str, int]] = []

        async def handle_socks(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            upstream_writer: asyncio.StreamWriter | None = None
            try:
                _, nmethods = await reader.readexactly(2)
                await reader.readexactly(nmethods)
                writer.write(b'\x05\x00')
                await writer.drain()
                _, _, _, atyp = await reader.readexactly(4)
                assert atyp == 3
                length = (await reader.readexactly(1))[0]
                host = (await reader.readexactly(length)).decode('ascii')
                port = int.from_bytes(await reader.readexactly(2), 'big')
                seen_hosts.append((atyp, host, port))
                upstream_reader, upstream_writer = await asyncio.open_connection('127.0.0.1', origin.port)
                writer.write(b'\x05\x00\x00\x01\x7f\x00\x00\x01\x00\x00')
                await writer.drain()
                async with asyncio.TaskGroup() as group:
                    group.create_task(_pipe(reader, upstream_writer))
                    group.create_task(_pipe(upstream_reader, writer))
            except (ConnectionResetError, asyncio.IncompleteReadError):  # pragma: no cover
                pass
            finally:
                if upstream_writer is not None:
                    upstream_writer.close()
                writer.close()
                with suppress(OSError):
                    await writer.wait_closed()

        socks_server = await asyncio.start_server(handle_socks, '127.0.0.1', 0)
        socks_port = socks_server.sockets[0].getsockname()[1]
        try:
            response = await pydantic_ai._ssrf.safe_download(
                'http://origin.internal/hello', proxy=f'socks5h://127.0.0.1:{socks_port}'
            )
        finally:
            socks_server.close()
            await socks_server.wait_closed()
            await origin.stop()

        assert response.status_code == 200
        assert b'proxied hello' in response.content
        assert seen_hosts == [(3, 'origin.internal', 80)]
        assert origin.hits == ['/hello']

    def test_verify_is_refused_below_https(self) -> None:
        with pytest.raises(UserError, match='verify'):
            Egress(EgressProxy('http://proxy.internal:3128', verify=False))

    def test_a_header_that_would_split_the_handshake_is_refused(self) -> None:
        with pytest.raises(UserError, match='not a valid HTTP header value'):
            Egress(EgressProxy('http://proxy.internal:3128', headers={'X-A': 'bad\r\nX-B: c'}))
        with pytest.raises(UserError, match='not a valid HTTP header value'):
            Egress(EgressProxy('http://proxy.internal:3128', headers={'X-A': '☃'}))
        with pytest.raises(UserError, match='not a valid HTTP header name'):
            Egress(EgressProxy('http://proxy.internal:3128', headers={'Bad Name': '1'}))

    def test_a_native_only_web_fetch_cannot_take_a_proxy(self) -> None:
        """Native fetching runs on the provider's servers, so an explicit `WebFetch(proxy=...)` requires `native=False` and `local=True`."""
        with pytest.raises(UserError, match='requires `native=False` and `local=True`'):
            WebFetch(proxy='http://127.0.0.1:4750')
        with pytest.raises(UserError, match='requires `native=False` and `local=True`'):
            WebFetch(local=False, proxy='http://127.0.0.1:4750')
        with pytest.raises(UserError, match='requires `native=False` and `local=True`'):
            WebFetch(local=True, proxy='http://127.0.0.1:4750')
        with pytest.raises(UserError, match='only configures the bundled local web fetch tool'):
            WebFetch(proxy=False)
        with pytest.raises(UserError, match='only configures the bundled local web fetch tool'):
            WebFetch(local=False, proxy=False)

    def test_web_fetch_proxy_rejects_unconfigured_or_mismatched_local_tool(self) -> None:
        """`WebFetch(proxy=...)` rejects a custom local callable or a `web_fetch_tool` with a different `proxy`."""

        def custom_fetch(url: str) -> str:
            return url

        assert custom_fetch('ok') == 'ok'
        with pytest.raises(UserError, match=r'does not receive `WebFetch\.proxy`'):
            WebFetch(native=False, local=custom_fetch, proxy='http://127.0.0.1:4750')
        with pytest.raises(UserError, match=r'does not receive `WebFetch\.proxy`'):
            WebFetch(native=False, local=Tool(custom_fetch), proxy='http://127.0.0.1:4750')
        with pytest.raises(UserError, match=r'does not receive `WebFetch\.proxy`'):
            WebFetch(
                native=False,
                local=web_fetch_tool(proxy='http://127.0.0.1:4751'),
                proxy='http://127.0.0.1:4750',
            )
        with pytest.raises(UserError):
            WebFetch(native=False, local=None, proxy='http://127.0.0.1:4750')
        with_bundled = WebFetch(native=False, local=True, proxy='http://127.0.0.1:4750')
        assert with_bundled.proxy == EgressProxy('http://127.0.0.1:4750')
        matching = WebFetch(
            native=False,
            local=web_fetch_tool(proxy='http://127.0.0.1:4750'),
            proxy='http://127.0.0.1:4750',
        )
        assert matching.proxy == EgressProxy('http://127.0.0.1:4750')

    def test_from_spec_round_trips_the_proxy(self) -> None:
        capability = Egress.from_spec('https://proxy.internal:8443', headers={'X-A': '1'}, verify='ca.pem')
        assert capability.proxy == EgressProxy('https://proxy.internal:8443', headers={'X-A': '1'}, verify='ca.pem')
        assert capability.id == 'egress'

    def test_to_httpx2_proxy_verify_variants(self) -> None:
        """`to_httpx2_proxy` handles `verify=True`, `False`, `SSLContext` and a CA bundle path without deprecation."""
        assert to_httpx2_proxy(EgressProxy('https://proxy.internal:8443', verify=True)).ssl_context is not None
        unverified = to_httpx2_proxy(EgressProxy('https://proxy.internal:8443', verify=False)).ssl_context
        assert unverified is not None and unverified.verify_mode == ssl.CERT_NONE
        custom_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        assert to_httpx2_proxy(EgressProxy('https://proxy.internal:8443', verify=custom_ctx)).ssl_context is custom_ctx
        ca_ctx = to_httpx2_proxy(EgressProxy('https://proxy.internal:8443', verify=certifi.where())).ssl_context
        assert isinstance(ca_ctx, ssl.SSLContext) and ca_ctx.verify_mode == ssl.CERT_REQUIRED

    async def test_safe_download_loads_ca_bundle_off_the_event_loop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """`safe_download` loads a `verify=<path>` CA bundle on a worker thread so the event loop never blocks."""
        real_create = ssl.create_default_context
        loader_threads: list[int] = []
        ca_path = certifi.where()

        def tracked_create(
            purpose: ssl.Purpose = ssl.Purpose.SERVER_AUTH,
            *,
            cafile: str | None = None,
            capath: str | None = None,
            cadata: str | bytes | None = None,
        ) -> ssl.SSLContext:
            assert cafile == ca_path
            loader_threads.append(threading.get_ident())
            return real_create(purpose, cafile=cafile, capath=capath, cadata=cadata)

        monkeypatch.setattr(ssl, 'create_default_context', tracked_create)
        loop_thread = threading.get_ident()
        with pytest.raises(httpx2.RequestError):
            await pydantic_ai._ssrf.safe_download(
                'http://origin.internal/hello',
                proxy=EgressProxy('https://127.0.0.1:1', verify=ca_path),
                timeout=1,
            )

        assert loader_threads
        assert all(tid != loop_thread for tid in loader_threads)

    def test_egress_proxy_endpoint_id_is_deterministic_and_scopes_capability_ids(self) -> None:
        assert coerce_egress_proxy(None) is None
        assert coerce_egress_proxy(False) is False
        assert coerce_egress_proxy('http://proxy.internal:3128') == EgressProxy('http://proxy.internal:3128')
        assert coerce_egress_proxy({'url': 'http://proxy.internal:3128', 'headers': {'X-A': '1'}}) == EgressProxy(
            'http://proxy.internal:3128', headers={'X-A': '1'}
        )
        with pytest.raises(UserError, match='Invalid `EgressProxy` configuration'):
            coerce_egress_proxy({'headers': 'not-a-dict'})

        base = EgressProxy('http://user:secret-pass@proxy.internal:3128', headers={'X-Token': 'alpha'})
        same = EgressProxy('HTTP://user:other-pass@proxy.internal:3128', headers={'x-token': 'beta'})
        no_pass = EgressProxy('http://user@proxy.internal:3128', headers={'X-Token': 'alpha'})
        diff_hdr = EgressProxy('http://user:secret-pass@proxy.internal:3128', headers={'X-Other': 'alpha'})
        ctx_a = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        tls_a = EgressProxy('https://proxy.internal:8443', verify=ctx_a)
        tls_ca = EgressProxy('https://proxy.internal:8443', verify='ca.pem')
        tls_default = EgressProxy('https://proxy.internal:8443', verify=True)

        key_base = egress_proxy_endpoint_id(base)
        # Cross-process deterministic and secret-free across worker restarts.
        assert key_base == egress_proxy_endpoint_id(same)
        assert 'secret-pass' not in key_base
        assert 'alpha' not in key_base
        assert key_base != egress_proxy_endpoint_id(no_pass)
        assert key_base != egress_proxy_endpoint_id(diff_hdr)
        # Explicit authorization-scope `id` separates multi-tenant proxy configurations deterministically.
        assert egress_proxy_endpoint_id(base, capability_id='tenant-a') != egress_proxy_endpoint_id(
            base, capability_id='tenant-b'
        )
        assert egress_proxy_endpoint_id(tls_ca) != egress_proxy_endpoint_id(tls_default)
        assert root_egress_endpoint_id(None) is None
        # Live `ssl.SSLContext` cannot be verified or fingerprinted across durable runs/workers.
        with pytest.raises(UserError, match=r'cannot be an `ssl\.SSLContext` under durable execution'):
            egress_proxy_endpoint_id(tls_a)

    async def test_proxy_header_validation_and_web_fetch_sanitize_proxy_errors(self) -> None:
        """Trailing-whitespace or control-byte header values are rejected without echoing secrets, and `web_fetch_tool` hides raw proxy errors."""
        for bad_value in ('Bearer super-secret-token ', ' leading-secret', 'secret\x01val'):
            with pytest.raises(UserError, match='is not a valid HTTP header value') as exc_info:
                Egress(EgressProxy('https://proxy.internal:8443', headers={'Proxy-Authorization': bad_value}))
            assert 'secret' not in str(exc_info.value)

        tool = WebFetchLocalTool(
            max_content_length=None,
            allow_local_urls=False,
            timeout=1,
            proxy=EgressProxy('http://127.0.0.1:1', headers={'X-Custom-Gate': 'gate-token'}),
        )
        with pytest.raises(ModelRetry, match='proxy request failed') as retry_info:
            await tool('http://origin.internal/hello')
        assert 'gate-token' not in str(retry_info.value)
        assert '127.0.0.1' not in str(retry_info.value)

    def test_durable_run_context_fails_closed_when_worker_lacks_matching_egress(self) -> None:
        """`DurableRunContext.restore` rejects an activity whose worker agent lacks or disagrees with the workflow's `Egress`."""
        spec = DurabilityEngineSpec(
            engine_name='Temporal',
            durable_unit_noun='activity',
            durable_unit_plural='activities',
            durable_container_noun='workflow',
        )
        workflow_agent = Agent(TestModel(), capabilities=[Egress('http://proxy-a.internal:3128')])
        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), root_capability=workflow_agent.root_capability)
        serialized = DurableRunContext.serialize_run_context(ctx)

        restored = DurableRunContext.restore(serialized, deps=None, agent=workflow_agent, engine_spec=spec)
        assert restored.root_capability is workflow_agent.root_capability

        plain_worker_agent = Agent(TestModel())
        with pytest.raises(UserError, match='Cannot restore the `Egress` proxy required by this Temporal activity'):
            DurableRunContext.restore(serialized, deps=None, agent=plain_worker_agent, engine_spec=spec)

        mismatched_worker_agent = Agent(TestModel(), capabilities=[Egress('http://proxy-b.internal:3128')])
        with pytest.raises(UserError, match='Cannot restore the `Egress` proxy required by this Temporal activity'):
            DurableRunContext.restore(serialized, deps=None, agent=mismatched_worker_agent, engine_spec=spec)

        mismatched_scope_worker = Agent(
            TestModel(), capabilities=[Egress('http://proxy-a.internal:3128', id='other-scope')]
        )
        with pytest.raises(UserError, match='Cannot restore the `Egress` proxy required by this Temporal activity'):
            DurableRunContext.restore(serialized, deps=None, agent=mismatched_scope_worker, engine_spec=spec)

        with pytest.raises(UserError, match='Cannot restore the `Egress` proxy required by this Temporal activity'):
            DurableRunContext.restore(serialized, deps=None, agent=None, engine_spec=spec)

        check_construction_egress(
            workflow_agent.root_capability,
            workflow_agent.root_capability,
            engine_name='Temporal',
            durable_unit_noun='activity',
        )
        check_construction_egress(
            plain_worker_agent.root_capability,
            None,
            engine_name='Prefect',
            durable_unit_noun='task',
        )
        with pytest.raises(UserError, match='Under Temporal, `Egress` comes from the capabilities'):
            check_construction_egress(
                workflow_agent.root_capability,
                None,
                engine_name='Temporal',
                durable_unit_noun='activity',
            )
        # Nested durable sub-agents inheriting a parent run's ContextVar proxy without explicit `Egress` fail closed.
        with set_current_egress_proxy(EgressProxy('http://proxy-a.internal:3128')):
            with pytest.raises(UserError, match='selected or inherited a different egress proxy'):
                check_construction_egress(
                    plain_worker_agent.root_capability,
                    None,
                    engine_name='Temporal',
                    durable_unit_noun='activity',
                )
        tls_agent = Agent(
            TestModel(),
            capabilities=[
                Egress(EgressProxy('https://proxy.internal:8443', verify=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)))
            ],
        )
        with pytest.raises(UserError, match=r'cannot be an `ssl\.SSLContext` under durable execution'):
            check_construction_egress(
                tls_agent.root_capability,
                tls_agent.root_capability,
                engine_name='Prefect',
                durable_unit_noun='task',
            )

    @pytest.mark.skipif(importlib.util.find_spec('prefect') is None, reason='prefect is not installed')
    def test_prefect_run_context_projection_includes_egress_proxy_digest(self) -> None:
        from pydantic_ai.durable_exec.prefect._cache_policies import (
            _project_run_context,  # pyright: ignore[reportPrivateUsage]
        )

        plain_agent = Agent(TestModel())
        proxy_a_agent = Agent(TestModel(), capabilities=[Egress('http://user:secret@proxy-a.internal:3128')])
        proxy_b_agent = Agent(TestModel(), capabilities=[Egress('http://user:secret@proxy-b.internal:3128')])

        plain_proj = _project_run_context(
            RunContext(deps=None, model=TestModel(), usage=RunUsage(), root_capability=plain_agent.root_capability)
        )
        proj_a = _project_run_context(
            RunContext(deps=None, model=TestModel(), usage=RunUsage(), root_capability=proxy_a_agent.root_capability)
        )
        proj_b = _project_run_context(
            RunContext(deps=None, model=TestModel(), usage=RunUsage(), root_capability=proxy_b_agent.root_capability)
        )

        assert 'egress_proxy' not in plain_proj
        assert 'egress_proxy' in proj_a
        assert 'secret' not in proj_a['egress_proxy']
        assert proj_a['egress_proxy'] != proj_b['egress_proxy']

    def test_egress_proxy_repr_redacts_secrets_and_explicit_header_overrides_userinfo(self) -> None:
        assert repr(EgressProxy('http://proxy.internal:3128')) == (
            "EgressProxy(url='http://proxy.internal:3128', headers=None, verify=True)"
        )
        redacted_repr = repr(
            EgressProxy('http://user:s3cr3t@proxy.internal:3128', headers={'X-Proxy-Token': 'h-s3cr3t'})
        )
        assert 's3cr3t' not in redacted_repr and 'user' not in redacted_repr
        assert "url='http://***@proxy.internal:3128'" in redacted_repr
        assert "headers={'X-Proxy-Token': '***'}" in redacted_repr
        token_only_repr = repr(EgressProxy('http://tok-s3cr3t@proxy.internal:3128'))
        assert 'tok-s3cr3t' not in token_only_repr
        assert "url='http://***@proxy.internal:3128'" in token_only_repr

        override_proxy = to_httpx2_proxy(
            EgressProxy('http://user:pw@proxy.internal:3128', headers={'Proxy-Authorization': 'Bearer tok'})
        )
        assert override_proxy.auth is None
        assert override_proxy.headers['proxy-authorization'] == 'Bearer tok'
