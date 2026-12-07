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
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from importlib.machinery import ModuleSpec
from urllib.parse import urlsplit

import certifi
import httpx2
import pytest

import pydantic_ai._ssrf
from pydantic_ai import Agent, EgressProxy
from pydantic_ai.capabilities import CapabilityOrdering, CombinedCapability, Egress, WebFetch, WrapperCapability
from pydantic_ai.capabilities.egress import (
    current_egress_proxy,
    restore_run_egress_proxy,
    set_current_egress_proxy,
)
from pydantic_ai.common_tools.web_fetch import web_fetch_tool
from pydantic_ai.durable_exec import DurableRunContext
from pydantic_ai.exceptions import UserError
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

MAX_HEAD_BYTES = 64 * 1024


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
        if self.server is not None:
            self.server.close()
        for task in self.connections:
            task.cancel()
        await asyncio.gather(*self.connections, return_exceptions=True)
        self.connections.clear()
        if self.server is not None:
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
                await self._tunnel(reader, writer, target)
            else:
                await self._forward(writer, method, target, headers)
        except (ConnectionResetError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    async def _tunnel(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, target: str) -> None:
        if self.connect_status != 200:
            writer.write(f'HTTP/1.1 {self.connect_status} Denied\r\n\r\n'.encode())
            await writer.drain()
            return
        host, _, port = target.rpartition(':')
        upstream_reader, upstream_writer = await asyncio.open_connection(*self.origins[(host.strip('[]'), int(port))])
        writer.write(b'HTTP/1.1 200 Connection established\r\n\r\n')
        await writer.drain()
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(_pipe(upstream_reader, writer))
                group.create_task(_pipe(reader, upstream_writer))
        finally:
            upstream_writer.close()

    async def _forward(self, writer: asyncio.StreamWriter, method: str, target: str, headers: dict[str, str]) -> None:
        parsed = urlsplit(target)
        port = parsed.port or 80
        upstream_reader, upstream_writer = await asyncio.open_connection(*self.origins[(parsed.hostname or '', port)])
        path = parsed.path or '/'
        if parsed.query:
            path = f'{path}?{parsed.query}'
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
    head = bytearray()
    while not head.endswith(b'\r\n\r\n'):
        line = await reader.readline()
        if not line:
            raise ConnectionResetError
        head.extend(line)
        if len(head) > MAX_HEAD_BYTES:
            raise ValueError('oversized request head')
    return bytes(head)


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
    hits: list[str] = field(default_factory=list[str])
    connections: set[asyncio.Task[None]] = field(default_factory=set[asyncio.Task[None]])
    server: asyncio.Server | None = None
    port: int = 0

    async def start(self) -> Origin:
        self.server = await asyncio.start_server(self._accepted, '127.0.0.1', 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def stop(self) -> None:
        if self.server is not None:
            self.server.close()
        for task in self.connections:
            task.cancel()
        await asyncio.gather(*self.connections, return_exceptions=True)
        self.connections.clear()
        if self.server is not None:
            await self.server.wait_closed()
            self.server = None

    def _accepted(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.create_task(self._handle(reader, writer), name='origin-request')
        self.connections.add(task)
        task.add_done_callback(self.connections.discard)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            _, target, _ = _parse_head(await _read_head(reader))
            self.hits.append(target)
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
        """`EgressProxy.headers` and URL credentials are sent to the proxy, to the proxy alone."""
        async with proxied_origin() as (proxy, _):
            url = proxy.url.replace('http://', 'http://user:p%40ss@')
            await pydantic_ai._ssrf.safe_download(
                'http://origin.internal/hello', proxy=EgressProxy(url, headers={'X-Egress-Token': 'secret'})
            )

        (recorded,) = proxy.requests
        assert recorded.headers['x-egress-token'] == 'secret'
        assert recorded.headers['proxy-authorization'] == 'Basic ' + base64.b64encode(b'user:p@ss').decode()

    async def test_nothing_is_resolved_locally_in_proxy_mode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A name only the proxy can resolve is exactly the case this covers, so no lookup happens here."""

        async def never(hostname: str) -> list[str]:  # pragma: no cover
            raise AssertionError(f'resolved {hostname} locally')

        monkeypatch.setattr(pydantic_ai._ssrf, 'resolve_hostname', never)
        async with proxied_origin() as (proxy, origin):
            await pydantic_ai._ssrf.safe_download('http://origin.internal/hello', proxy=proxy.url)

        assert origin.hits == ['/hello']

    async def test_the_domain_lists_still_apply_before_the_proxy_is_asked(self) -> None:
        """A host the allowlist refuses never reaches the proxy."""
        async with proxied_origin() as (proxy, origin):
            with pytest.raises(ValueError, match='not in the allowed domains list'):
                await pydantic_ai._ssrf.safe_download(
                    'http://origin.internal/hello', proxy=proxy.url, allowed_domains=['other.internal']
                )

        assert proxy.requests == []
        assert origin.hits == []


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
        with pytest.raises(UserError, match='not a valid URL'):
            Egress('http://proxy.internal:not-a-port')

    def test_a_proxy_url_that_names_no_host_fails_where_it_is_written(self) -> None:
        with pytest.raises(UserError, match='name a host'):
            Egress('http://:3128')

    def test_headers_are_refused_on_a_socks_proxy(self) -> None:
        with pytest.raises(UserError, match='headers'):
            Egress(EgressProxy('socks5://proxy.internal:1080', headers={'X-A': '1'}))

    def test_socks_proxy_requires_socksio_for_httpx2(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real_find_spec = importlib.util.find_spec

        def missing_socksio(name: str, package: str | None = None) -> ModuleSpec | None:
            return None if name == 'socksio' else real_find_spec(name, package)

        monkeypatch.setattr(importlib.util, 'find_spec', missing_socksio)
        with pytest.raises(UserError, match=r'httpx2\[socks\]'):
            EgressProxy('socks5h://proxy.internal:1080').to_httpx2_proxy()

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
        with pytest.raises(UserError, match='CR, LF, NUL or non-latin-1'):
            Egress(EgressProxy('http://proxy.internal:3128', headers={'X-A': 'bad\r\nX-B: c'}))
        with pytest.raises(UserError, match='CR, LF, NUL or non-latin-1'):
            Egress(EgressProxy('http://proxy.internal:3128', headers={'X-A': '☃'}))
        with pytest.raises(UserError, match='not a valid HTTP header name'):
            Egress(EgressProxy('http://proxy.internal:3128', headers={'Bad Name': '1'}))

    def test_a_native_only_web_fetch_cannot_take_a_proxy(self) -> None:
        """Native fetching runs on the provider's servers, where a local proxy cannot apply."""
        with pytest.raises(UserError, match='local=True'):
            WebFetch(proxy='http://127.0.0.1:4750')
        with pytest.raises(UserError, match='local=True'):
            WebFetch(local=False, proxy='http://127.0.0.1:4750')

    def test_web_fetch_proxy_rejects_unconfigured_or_mismatched_local_tool(self) -> None:
        """`WebFetch(proxy=...)` rejects a custom local callable or a `web_fetch_tool` with a different `proxy`."""

        def custom_fetch(url: str) -> str:
            return url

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
        assert EgressProxy('https://proxy.internal:8443', verify=True).to_httpx2_proxy().ssl_context is not None
        unverified = EgressProxy('https://proxy.internal:8443', verify=False).to_httpx2_proxy().ssl_context
        assert unverified is not None and unverified.verify_mode == ssl.CERT_NONE
        custom_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        assert EgressProxy('https://proxy.internal:8443', verify=custom_ctx).to_httpx2_proxy().ssl_context is custom_ctx
        ca_ctx = EgressProxy('https://proxy.internal:8443', verify=certifi.where()).to_httpx2_proxy().ssl_context
        assert isinstance(ca_ctx, ssl.SSLContext) and ca_ctx.verify_mode == ssl.CERT_REQUIRED

    async def test_safe_download_loads_ca_bundle_off_the_event_loop(self) -> None:
        """`safe_download` loads a `verify=<path>` CA bundle in an executor so the event loop never blocks."""
        prepared = await EgressProxy('https://proxy.internal:8443', verify=certifi.where()).prepare_for_async()
        assert isinstance(prepared.verify, ssl.SSLContext)
