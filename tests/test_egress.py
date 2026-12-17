"""Integration tests for run-scoped egress: `Egress`, `Network`, and the fetches they route.

Every destination here is a name this process cannot resolve (`origin.internal`), and the only thing that resolves it
is the local proxy each test starts, which records what reached it. That is the claim: under `Egress` the hostname
travels to the proxy untouched, nothing is looked up locally, and a proxy that refuses is an error rather than a
direct connection.

Not VCR tests: no model provider is involved. A `FunctionModel` or `TestModel` drives the run, and the exchanges under
test are with a local proxy and origin this module starts, or are pure in-process behavior (validation, a durable
unit's rebuild), so there is nothing a cassette could record.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import ipaddress
import ssl
import threading
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from importlib.machinery import ModuleSpec
from pathlib import Path
from urllib.parse import urlsplit

import certifi
import httpx2
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

import pydantic_ai._ssrf
from pydantic_ai import Agent
from pydantic_ai._run_context import get_current_run_context
from pydantic_ai.capabilities import (
    AbstractCapability,
    CombinedCapability,
    Egress,
    EgressProxy,
    FileUnderstanding,
    WebFetch,
    WrapperCapability,
)
from pydantic_ai.common_tools.web_fetch import web_fetch_tool
from pydantic_ai.durable_exec import DurabilityEngineSpec, DurableRunContext
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    DocumentUrl,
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
    safe_download,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.network import Network
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import RunContext
from pydantic_ai.toolsets import FunctionToolset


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


def calls_then_replies(name: str, args: dict[str, object]) -> FunctionModel:
    """A model that calls `name` once with `args`, then replies."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart(name, args)])

    return FunctionModel(respond)


async def download_under_egress(
    url: str,
    proxy: EgressProxy | str,
    *,
    timeout: int = 30,
    allow_local: bool = False,
    allowed_domains: list[str] | None = None,
    blocked_domains: list[str] | None = None,
) -> httpx2.Response:
    """Run `safe_download(url)` from a tool of an agent under `Egress(proxy)`, and return its response."""
    responses: list[httpx2.Response] = []

    async def download(ctx: RunContext[None]) -> str:
        responses.append(
            await safe_download(
                url,
                timeout=timeout,
                allow_local=allow_local,
                allowed_domains=allowed_domains,
                blocked_domains=blocked_domains,
            )
        )
        return 'downloaded'

    agent = Agent(calls_then_replies('download', {}), capabilities=[Egress(proxy)], tools=[download])
    await agent.run('download it')
    return responses[0]


class TestEgressRouting:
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
        """`download_item`, the call every model adapter makes for a URL in a prompt, follows the run's `Network`."""
        async with proxied_origin() as (proxy, origin):

            async def download(ctx: RunContext[None]) -> str:
                with _open_request_download_budget():
                    item = ImageUrl(url='http://origin.internal/hello', media_type='text/plain')
                    return (await download_item(item, data_format='text'))['data']

            agent = Agent(calls_then_replies('download', {}), capabilities=[Egress(proxy.url)], tools=[download])
            result = await agent.run('download it')

        (recorded,) = proxy.requests
        assert recorded.host == 'origin.internal'
        assert origin.hits == ['/hello']
        assert 'proxied hello' in str(result.all_messages())

    async def test_without_egress_the_network_is_the_default_and_downloads_go_direct(self) -> None:
        networks: list[Network] = []

        async def download(ctx: RunContext[None], url: str) -> str:
            networks.append(ctx.network)
            return str((await safe_download(url, allow_local=True)).status_code)

        async with proxied_origin() as (proxy, origin):
            agent = Agent(
                calls_then_replies('download', {'url': f'http://127.0.0.1:{origin.port}/hello'}),
                deps_type=type(None),
                tools=[download],
            )
            await agent.run('download it')

        assert networks == [Network()]
        assert proxy.requests == []
        assert origin.hits == ['/hello']

    async def test_https_connects_to_the_proxy_with_the_original_authority(self) -> None:
        """An `https://` hop is a `CONNECT` naming the URL's host, not a locally resolved address."""
        async with proxied_origin(connect_status=403) as (proxy, _):
            with pytest.raises(httpx2.RequestError, match='403'):
                await download_under_egress('https://origin.internal/hello', proxy.url)

        (recorded,) = proxy.requests
        assert recorded.method == 'CONNECT'
        assert recorded.target == 'origin.internal:443'

    async def test_an_unreachable_proxy_fails_closed(self) -> None:
        """With the proxy down the request fails, though the origin is reachable directly."""
        async with proxied_origin() as (_, origin):
            with pytest.raises(httpx2.RequestError) as exc_info:
                await download_under_egress(
                    f'http://127.0.0.1:{origin.port}/hello', 'http://127.0.0.1:1', allow_local=True
                )

        assert isinstance(exc_info.value.__cause__, httpx2.ConnectError)
        assert origin.hits == []

    async def test_a_failure_on_the_proxy_hop_names_neither_the_proxy_nor_its_credentials(self) -> None:
        """Any download under `Egress`, not only `WebFetch`'s, raises an error that leaves the proxy out of its message.

        Its message can reach whoever is shown the run's errors, such as a UI client, and a proxy URL can carry a
        credential; the original error stays its cause, for the application's own logs.
        """
        with pytest.raises(httpx2.RequestError) as exc_info:
            await download_under_egress(
                'http://origin.internal/hello', EgressProxy('http://gate-user:gate-pass@127.0.0.1:1/route?key=k')
            )

        message = str(exc_info.value)
        assert message == 'The request through the egress proxy failed.'
        assert exc_info.value.__cause__ is not None

    async def test_a_refusing_proxy_fails_closed(self) -> None:
        """A refused `CONNECT` is an error, and nothing is fetched directly afterwards."""
        async with proxied_origin(connect_status=403) as (proxy, origin):
            with pytest.raises(httpx2.RequestError, match='403'):
                await download_under_egress('https://origin.internal/hello', proxy.url)

        assert origin.hits == []

    async def test_no_proxy_in_the_environment_cannot_bypass_the_egress_proxy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`NO_PROXY` and the other environment proxy settings have no say under `Egress`."""
        monkeypatch.setenv('NO_PROXY', '*')
        monkeypatch.setenv('no_proxy', '*')
        async with proxied_origin() as (proxy, origin):
            response = await download_under_egress('http://origin.internal/hello', proxy.url)

        assert response.status_code == 200
        assert [request.host for request in proxy.requests] == ['origin.internal']
        assert origin.hits == ['/hello']

    async def test_proxy_headers_and_basic_auth_reach_the_proxy(self) -> None:
        """`EgressProxy.headers` and URL credentials stay on the proxy hop: custom headers go on `CONNECT`, never `http://`."""
        async with proxied_origin() as (proxy, origin):
            url = proxy.url.replace('http://', 'http://user:p%40ss@')
            response = await download_under_egress('http://origin.internal/hello', EgressProxy(url))
            assert response.status_code == 200

            custom_proxy = EgressProxy(url, headers={'X-Egress-Token': 'secret'})
            with pytest.raises(httpx2.RequestError, match='Plain `http://` destinations cannot be requested'):
                await download_under_egress('http://origin.internal/hello', custom_proxy)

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
                await download_under_egress('https://origin.internal/hello', custom_https_proxy)

        (connect_recorded,) = refusing_proxy.requests
        assert connect_recorded.method == 'CONNECT'
        assert connect_recorded.headers['x-egress-token'] == 'secret'
        assert connect_recorded.headers['proxy-authorization'] == expected_auth
        assert refusing_origin.hits == []

    async def test_a_proxy_authorization_header_alone_reaches_a_plain_http_destination(self) -> None:
        """Only other proxy headers refuse `http://`: `Proxy-Authorization` is the proxy's to consume."""
        async with proxied_origin() as (proxy, origin):
            response = await download_under_egress(
                'http://origin.internal/hello', EgressProxy(proxy.url, headers={'Proxy-Authorization': 'Bearer tok'})
            )

        assert response.status_code == 200
        (recorded,) = proxy.requests
        assert recorded.headers['proxy-authorization'] == 'Bearer tok'
        assert origin.hits == ['/hello']

    async def test_nothing_is_resolved_locally_under_egress(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A name only the proxy can resolve is exactly the case this covers, so no lookup happens here."""

        async def never(hostname: str) -> list[str]:  # pragma: no cover
            raise AssertionError(f'resolved {hostname} locally')

        monkeypatch.setattr(pydantic_ai._ssrf, 'resolve_hostname', never)
        async with proxied_origin() as (proxy, origin):
            await download_under_egress('http://origin.internal/hello', proxy.url)

        assert origin.hits == ['/hello']

    async def test_the_domain_lists_still_apply_before_the_proxy_is_asked(self) -> None:
        """A host the allowlist or blocklist refuses never reaches the proxy, on the first hop or after a redirect."""
        async with proxied_origin() as (proxy, origin):
            with pytest.raises(ValueError, match='not in the allowed domains list'):
                await download_under_egress(
                    'http://origin.internal/hello', proxy.url, allowed_domains=['other.internal']
                )
            with pytest.raises(ValueError, match='not a plain name'):
                await download_under_egress(
                    'http://%65vil.internal/hello', proxy.url, blocked_domains=['evil.internal']
                )

            assert proxy.requests == []

            origin.redirects['/to-blocked'] = 'http://%65vil.internal/hello'
            with pytest.raises(ValueError, match='not a plain name'):
                await download_under_egress(
                    'http://origin.internal/to-blocked', proxy.url, blocked_domains=['evil.internal']
                )

        assert [r.target for r in proxy.requests] == ['http://origin.internal/to-blocked']
        assert origin.hits == ['/to-blocked']

    async def test_cloud_metadata_ip_literals_stay_blocked_while_private_ips_route_to_the_proxy(self) -> None:
        """Cloud-metadata IP literals fail closed here, also after a redirect; other addresses are the proxy's to judge."""
        async with proxied_origin() as (proxy, origin):
            for metadata_url in (
                'http://169.254.169.254/latest/meta-data/',
                'http://[::ffff:169.254.169.254]/latest/meta-data/',
                'http://[fd00:ec2::254%25eth0]/latest/meta-data/',
            ):
                with pytest.raises(ValueError, match='Access to cloud metadata service'):
                    await download_under_egress(metadata_url, proxy.url)

            for numeric_url in (
                'http://2852039166/x',
                'http://0xa9fea9fe/x',
                'http://169.254.43518/x',
                'http://10.5/x',
            ):
                with pytest.raises(ValueError, match='not a plain name or a canonical IP literal'):
                    await download_under_egress(numeric_url, proxy.url)

            assert proxy.requests == []

            origin.redirects['/to-imds'] = 'http://169.254.169.254/latest/meta-data/'
            with pytest.raises(ValueError, match='Access to cloud metadata service'):
                await download_under_egress('http://origin.internal/to-imds', proxy.url)
            assert [r.target for r in proxy.requests] == ['http://origin.internal/to-imds']

            proxy.origins[('10.0.0.5', 80)] = ('127.0.0.1', origin.port)
            private = await download_under_egress('http://10.0.0.5/hello', proxy.url)

        assert private.status_code == 200

    @pytest.mark.parametrize(
        'host_url',
        [
            'http://169.254.169.254 x/',
            'http://evil.example\\x/',
            'http://a<b/',
            'http://a>b/',
            'http://a|b/',
            'http://a"b/',
            "http://a'b/",
            'http://a;b/',
            'http://a`b/',
        ],
    )
    async def test_a_host_with_characters_a_name_cannot_hold_never_reaches_the_proxy(self, host_url: str) -> None:
        """The proxy reads the host as written, so what this side did not recognize as a name is refused."""
        async with proxied_origin() as (proxy, _):
            with pytest.raises(ValueError):
                await download_under_egress(host_url, proxy.url, blocked_domains=['evil.example'])

        assert proxy.requests == []

    async def test_an_agent_a_tool_runs_has_its_own_network(self) -> None:
        """An agent the application's own tool runs is the application's: its run doesn't take the caller's route."""
        networks: list[Network] = []
        child = Agent(TestModel(), deps_type=type(None))

        @child.tool
        async def inner(ctx: RunContext[None]) -> str:
            networks.append(ctx.network)
            return 'inner'

        async def outer(ctx: RunContext[None]) -> str:
            networks.append(ctx.network)
            await child.run('go')
            return 'outer'

        parent = Agent(
            calls_then_replies('outer', {}),
            deps_type=type(None),
            capabilities=[Egress('http://127.0.0.1:4750')],
            tools=[outer],
        )
        await parent.run('go')

        assert networks == [Network(proxy=EgressProxy('http://127.0.0.1:4750')), Network()]

    @pytest.mark.parametrize('egress', [True, False])
    async def test_an_internal_agent_takes_the_route_of_the_run_it_works_for(self, egress: bool) -> None:
        """`FileUnderstanding` describes a file with an agent it builds, whose own run gets the parent's route."""
        networks: list[Network] = []

        def describe(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            run = get_current_run_context()
            assert run is not None
            networks.append(run.network)
            return ModelResponse(parts=[TextPart('a description')])

        text_only = FunctionModel(
            lambda messages, info: ModelResponse(parts=[TextPart('ok')]),
            profile=ModelProfile(supports_document_input=False),
        )
        agent = Agent(
            text_only,
            capabilities=[
                *([Egress('http://127.0.0.1:4750')] if egress else []),
                FileUnderstanding(fallback_subagent_model=FunctionModel(describe)),
            ],
        )
        await agent.run(['Read this:', DocumentUrl('https://example.com/report.pdf')])

        assert networks == [Network(proxy=EgressProxy('http://127.0.0.1:4750')) if egress else Network()]

    async def test_a_proxy_failure_does_not_name_the_proxy_to_the_model(self) -> None:
        """The error a model reads says the request through the proxy failed, and leaves out its address and headers."""
        agent = Agent(
            calls_then_replies('web_fetch', {'url': 'https://origin.internal/hello'}),
            capabilities=[
                Egress(EgressProxy('http://127.0.0.1:1', headers={'X-Custom-Gate': 'gate-token'})),
                WebFetch(native=False, local=True),
            ],
        )
        result = await agent.run('fetch it')

        assert retry_messages(result.all_messages()) == [
            'Failed to fetch https://origin.internal/hello: The request through the egress proxy failed.'
        ]

    async def test_without_egress_the_fetch_error_keeps_its_text(self) -> None:
        """Without a proxy the model reads the connection failure itself, not the proxy message."""
        agent = Agent(
            calls_then_replies('web_fetch', {'url': 'http://127.0.0.1:1/hello'}),
            capabilities=[WebFetch(native=False, local=web_fetch_tool(allow_local_urls=True))],
        )
        result = await agent.run('fetch it')

        (message,) = retry_messages(result.all_messages())
        assert message.startswith('Failed to fetch http://127.0.0.1:1/hello: ')
        assert 'egress proxy' not in message
        assert 'All connection attempts failed' in message


def retry_messages(messages: list[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.outcome == 'retried'
    ]


class TestEgressCapability:
    def test_the_same_proxy_stated_twice_is_one_route(self) -> None:
        merged = Egress.combine([Egress('http://127.0.0.1:4750'), Egress(EgressProxy('http://127.0.0.1:4750'))])
        assert isinstance(merged, Egress)
        assert merged.proxy == EgressProxy('http://127.0.0.1:4750')

    async def test_two_different_proxies_on_one_run_are_refused_without_naming_either(self) -> None:
        """Whether the two share an `id` (combined), don't (each configures the run's network), or one is passed for
        the run in place of the agent's, neither replaces the other."""
        first = Egress(EgressProxy('http://user:secret@127.0.0.1:4750', headers={'X-First': '1'}))
        with pytest.raises(UserError) as same_id:
            Egress.combine([first, Egress('http://127.0.0.1:4751')])
        with pytest.raises(UserError) as two_ids:
            await Agent(TestModel(), capabilities=[first, Egress('http://127.0.0.1:4751', id='second')]).run('go')
        with pytest.raises(UserError) as run_level:
            await Agent(TestModel(), capabilities=[first]).run('go', capabilities=[Egress('http://127.0.0.1:4751')])
        with pytest.raises(UserError) as from_function:
            await Agent(TestModel(), capabilities=[lambda ctx: first]).run(
                'go', capabilities=[Egress('http://127.0.0.1:4751')]
            )

        message = 'Two `Egress` capabilities on one run name different proxies. Give the run one proxy.'
        assert [str(e.value) for e in (same_id, two_ids, run_level, from_function)] == [message] * 4

    async def test_the_agents_proxy_passed_again_for_a_run_is_one_route(self) -> None:
        networks: list[Network] = []

        async def read_network(ctx: RunContext[None]) -> str:
            networks.append(ctx.network)
            return 'read'

        agent = Agent(
            calls_then_replies('read_network', {}),
            deps_type=type(None),
            capabilities=[Egress('http://127.0.0.1:4750')],
            tools=[read_network],
        )
        await agent.run('go', capabilities=[Egress('HTTP://127.0.0.1:4750')])

        # Spelled with another scheme case, it's still the agent's proxy, so the run passes it on as given.
        assert networks == [Network(proxy=EgressProxy('HTTP://127.0.0.1:4750'))]

    @pytest.mark.parametrize('wrap', ['plain', 'wrapper', 'combined'])
    async def test_every_tool_sees_the_network_egress_derived(self, wrap: str) -> None:
        """`Egress` reaches the run's `Network` also inside a wrapper capability or a combined group."""
        networks: list[Network] = []

        async def read_network(ctx: RunContext[None]) -> str:
            networks.append(ctx.network)
            return 'read'

        egress = Egress('http://127.0.0.1:4750')
        capability: AbstractCapability[None] = {
            'plain': egress,
            'wrapper': WrapperCapability(egress),
            'combined': CombinedCapability([WebFetch(native=False, local=True), egress]),
        }[wrap]
        agent = Agent(
            calls_then_replies('read_network', {}),
            deps_type=type(None),
            capabilities=[capability],
            tools=[read_network],
        )
        await agent.run('go')

        assert networks == [Network(proxy=EgressProxy('http://127.0.0.1:4750'))]

    def test_from_spec_round_trips_the_proxy(self) -> None:
        capability = Egress.from_spec('https://proxy.internal:8443', headers={'X-A': '1'}, verify='ca.pem')
        assert capability.proxy == EgressProxy('https://proxy.internal:8443', headers={'X-A': '1'}, verify='ca.pem')
        assert capability.id == 'egress'


def self_signed_loopback_tls(directory: Path) -> tuple[Path, ssl.SSLContext]:
    """Write a self-signed certificate for `127.0.0.1` into `directory`, and return its path and a server context."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'egress test proxy')])
    now = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address('127.0.0.1'))]), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(key.public_key()), critical=False)
        .sign(key, hashes.SHA256())
    )
    certificate_path = directory / 'proxy.pem'
    certificate_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path = directory / 'proxy-key.pem'
    key_path.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(certificate_path, key_path)
    return certificate_path, server_context


class TestEgressProxy:
    def test_a_bad_proxy_url_fails_where_it_is_written(self) -> None:
        with pytest.raises(UserError, match='scheme'):
            Egress('ftp://proxy.internal:21')

    def test_a_proxy_url_that_does_not_parse_fails_without_echoing_its_credentials(self) -> None:
        with pytest.raises(UserError, match='not a valid URL') as exc_info:
            Egress('http://admin:top-secret@proxy.internal:not-a-port')
        assert 'top-secret' not in str(exc_info.value)

    def test_a_proxy_url_that_names_no_host_fails_where_it_is_written(self) -> None:
        with pytest.raises(UserError, match='name a host') as exc_info:
            Egress('http://admin:top-secret@:3128')
        assert 'top-secret' not in str(exc_info.value)

    def test_headers_are_refused_on_a_socks_proxy(self) -> None:
        with pytest.raises(UserError, match='headers'):
            Egress(EgressProxy('socks5://proxy.internal:1080', headers={'X-A': '1'}))

    def test_verify_is_refused_below_https(self) -> None:
        with pytest.raises(UserError, match='verify'):
            Egress(EgressProxy('http://proxy.internal:3128', verify=False))

    def test_a_header_that_would_split_the_handshake_is_refused(self) -> None:
        with pytest.raises(UserError, match='not a valid HTTP header value'):
            Egress(EgressProxy('http://proxy.internal:3128', headers={'X-A': 'bad\r\nX-B: c'}))
        with pytest.raises(UserError, match='not a valid HTTP header name'):
            Egress(EgressProxy('http://proxy.internal:3128', headers={'Bad Name': '1'}))

    async def test_a_socks_proxy_requires_socksio(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real_find_spec = importlib.util.find_spec

        def missing_socksio(name: str, package: str | None = None) -> ModuleSpec | None:
            return None if name == 'socksio' else real_find_spec(name, package)

        monkeypatch.setattr(importlib.util, 'find_spec', missing_socksio)
        with pytest.raises(UserError, match=r'httpx2\[socks\]'):
            await download_under_egress('http://origin.internal/hello', 'socks5h://127.0.0.1:1')

    @pytest.mark.parametrize('verify', ['off', 'ca-bundle', 'ssl-context'])
    async def test_an_https_proxy_is_reached_when_verify_trusts_its_certificate(
        self, verify: str, tmp_path: Path
    ) -> None:
        """`verify=False` skips the check; a CA bundle path or an `ssl.SSLContext` trusts the proxy's certificate."""
        certificate, server_context = self_signed_loopback_tls(tmp_path)
        verify_value: ssl.SSLContext | str | bool = {
            'off': False,
            'ca-bundle': str(certificate),
            'ssl-context': ssl.create_default_context(cafile=certificate),
        }[verify]
        async with proxied_origin(proxy_ssl_context=server_context) as (proxy, origin):
            response = await download_under_egress(
                'http://origin.internal/hello', EgressProxy(proxy.url, verify=verify_value)
            )

        assert response.text == '<html><body><p>proxied hello</p></body></html>'
        assert [(r.method, r.target) for r in proxy.requests] == [('GET', 'http://origin.internal/hello')]
        assert origin.hits == ['/hello']

    async def test_an_https_proxy_with_an_untrusted_certificate_fails_closed(self, tmp_path: Path) -> None:
        """Under the default `verify=True` a self-signed proxy fails the TLS handshake, and nothing is fetched."""
        _, server_context = self_signed_loopback_tls(tmp_path)
        async with proxied_origin(proxy_ssl_context=server_context) as (proxy, origin):
            with pytest.raises(httpx2.RequestError, match='through the egress proxy failed') as exc_info:
                await download_under_egress('http://origin.internal/hello', EgressProxy(proxy.url))

        assert isinstance(cause := exc_info.value.__cause__, httpx2.ConnectError)
        assert 'CERTIFICATE_VERIFY_FAILED' in str(cause)
        assert proxy.requests == []
        assert origin.hits == []

    async def test_a_ca_bundle_path_is_loaded_off_the_event_loop(self, monkeypatch: pytest.MonkeyPatch) -> None:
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
        with pytest.raises(httpx2.RequestError):
            await download_under_egress(
                'http://origin.internal/hello', EgressProxy('https://127.0.0.1:1', verify=ca_path), timeout=1
            )

        assert loader_threads
        assert all(tid != threading.get_ident() for tid in loader_threads)

    def test_the_repr_redacts_secrets(self) -> None:
        assert repr(EgressProxy('http://proxy.internal:3128')) == (
            "EgressProxy(url='http://proxy.internal:3128', headers=None, verify=True)"
        )
        redacted = repr(EgressProxy('http://user:s3cr3t@proxy.internal:3128', headers={'X-Proxy-Token': 'h-s3cr3t'}))
        assert 's3cr3t' not in redacted and 'user' not in redacted
        assert "url='http://***@proxy.internal:3128'" in redacted
        assert "headers={'X-Proxy-Token': '***'}" in redacted
        assert 'tok-s3cr3t' not in repr(EgressProxy('http://tok-s3cr3t@proxy.internal:3128'))
        assert 'gateway-token' not in repr(EgressProxy('https://proxy.internal/gateway?token=gateway-token'))

    async def test_an_explicit_proxy_authorization_header_overrides_the_url_credentials(self) -> None:
        """The proxy receives the header as given, once, and no `Basic` credentials built from the URL."""
        async with proxied_origin() as (proxy, origin):
            response = await download_under_egress(
                'http://origin.internal/hello',
                EgressProxy(
                    proxy.url.replace('http://', 'http://user:pw@'), headers={'Proxy-Authorization': 'Bearer tok'}
                ),
            )

        assert response.status_code == 200
        (recorded,) = proxy.requests
        assert recorded.headers['proxy-authorization'] == 'Bearer tok'
        assert origin.hits == ['/hello']


@pytest.mark.skipif(importlib.util.find_spec('socksio') is None, reason='socksio is not installed')
@pytest.mark.parametrize('scheme', ['socks5', 'socks5h'])
async def test_a_socks5_proxy_receives_the_hostname_unresolved(scheme: str) -> None:
    hostnames: list[str] = []

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        methods_count = (await reader.readexactly(2))[1]
        await reader.readexactly(methods_count)
        writer.write(b'\x05\x00')
        await writer.drain()
        atyp = (await reader.readexactly(4))[3]
        assert atyp == 3
        hostnames.append((await reader.readexactly((await reader.readexactly(1))[0])).decode())
        await reader.readexactly(2)
        writer.write(b'\x05\x00\x00\x01\x00\x00\x00\x00\x00\x00')
        await reader.readuntil(b'\r\n\r\n')
        writer.write(b'HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok')
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_server(serve, '127.0.0.1', 0)
    port = server.sockets[0].getsockname()[1]
    try:
        response = await download_under_egress('http://origin.internal/hello', f'{scheme}://127.0.0.1:{port}')
    finally:
        server.close()
        await server.wait_closed()

    assert response.text == 'ok'
    assert hostnames == ['origin.internal']


DURABLE_RUN_PROXY = EgressProxy(
    'https://egress-login:run-secret@proxy.internal:8443/gateway', headers={'X-Role': 'reader-token'}
)


class TestDurableEgress:
    spec = DurabilityEngineSpec(
        engine_name='Temporal',
        durable_unit_noun='activity',
        durable_unit_plural='activities',
        durable_container_noun='workflow',
    )

    async def serialized(self, agent: Agent[None, str]) -> dict[str, object]:
        """Serialize the context a tool of a real run under `agent` holds."""
        captured: list[dict[str, object]] = []

        async def capture(ctx: RunContext[None]) -> str:
            captured.append(DurableRunContext.serialize_run_context(ctx))
            return 'captured'

        await agent.run('go', toolsets=[FunctionToolset([capture])])
        return captured[0]

    async def test_the_worker_rebuilds_the_network_from_its_agents_capabilities(self) -> None:
        agent = Agent(TestModel(), capabilities=[Egress('http://user:pw@proxy-a.internal:3128')])
        serialized = await self.serialized(agent)
        assert 'pw' not in str(serialized['_egress_fingerprint'])

        restored = DurableRunContext.restore(serialized, deps=None, agent=agent, engine_spec=self.spec)
        assert restored.network.proxy == EgressProxy('http://user:pw@proxy-a.internal:3128')

    async def test_a_run_without_egress_restores_the_default_network(self) -> None:
        agent = Agent(TestModel())
        restored = DurableRunContext.restore(
            await self.serialized(agent), deps=None, agent=agent, engine_spec=self.spec
        )
        assert restored.network == Network()
        assert restored.agent is agent

    async def test_a_run_without_egress_restores_the_default_network_when_no_agent_is_attached(self) -> None:
        restored = DurableRunContext.restore(
            await self.serialized(Agent(TestModel())), deps=None, agent=None, engine_spec=self.spec
        )
        assert restored.network == Network()

    async def test_a_worker_without_the_matching_egress_refuses_the_unit(self) -> None:
        serialized = await self.serialized(Agent(TestModel(), capabilities=[Egress('http://proxy-a.internal:3128')]))
        for worker in (
            Agent(TestModel()),
            Agent(TestModel(), capabilities=[Egress('http://proxy-b.internal:3128')]),
            None,
        ):
            with pytest.raises(UserError, match='Under Temporal, `Egress` comes from the capabilities'):
                DurableRunContext.restore(dict(serialized), deps=None, agent=worker, engine_spec=self.spec)

    async def test_a_worker_with_the_same_proxy_runs_every_unit_and_the_payload_holds_no_credentials(self) -> None:
        """The unit carries a digest, not the proxy: the login, password and header value stay out of its payload."""
        serialized = await self.serialized(Agent(TestModel(), capabilities=[Egress(DURABLE_RUN_PROXY)]))
        for secret in ('egress-login', 'run-secret', 'reader-token'):
            assert secret not in str(serialized)

        worker = Agent(TestModel(), capabilities=[Egress(replace(DURABLE_RUN_PROXY))])
        for _ in range(2):
            restored = DurableRunContext.restore(dict(serialized), deps=None, agent=worker, engine_spec=self.spec)
            assert restored.network.proxy == DURABLE_RUN_PROXY

    async def test_the_same_proxy_spelled_differently_runs_the_unit(self) -> None:
        """The scheme and header names compare without case, as a proxy reads them."""
        serialized = await self.serialized(Agent(TestModel(), capabilities=[Egress(DURABLE_RUN_PROXY)]))
        respelled = EgressProxy(
            'HTTPS://egress-login:run-secret@proxy.internal:8443/gateway', headers={'x-role': 'reader-token'}
        )
        worker = Agent(TestModel(), capabilities=[Egress(respelled)])
        restored = DurableRunContext.restore(dict(serialized), deps=None, agent=worker, engine_spec=self.spec)
        assert restored.network.proxy == respelled

    @pytest.mark.parametrize(
        'worker_proxy',
        [
            pytest.param(
                replace(DURABLE_RUN_PROXY, url='https://egress-login:run-secret@other.internal:8443/gateway'), id='host'
            ),
            pytest.param(
                replace(DURABLE_RUN_PROXY, url='https://egress-login:run-secret@proxy.internal:8444/gateway'), id='port'
            ),
            pytest.param(
                replace(DURABLE_RUN_PROXY, url='https://egress-login:run-secret@proxy.internal:8443/other'), id='path'
            ),
            pytest.param(
                replace(DURABLE_RUN_PROXY, url='https://egress-login:worker-secret@proxy.internal:8443/gateway'),
                id='password',
            ),
            pytest.param(
                replace(DURABLE_RUN_PROXY, url='https://egress-login:run-secret@proxy.internal:8443/gateway?scope=a'),
                id='query',
            ),
            pytest.param(
                replace(DURABLE_RUN_PROXY, url='http://egress-login:run-secret@proxy.internal:8443/gateway'),
                id='scheme',
            ),
            pytest.param(
                replace(DURABLE_RUN_PROXY, url='https://egress-login@proxy.internal:8443/gateway'), id='no-password'
            ),
            pytest.param(
                replace(DURABLE_RUN_PROXY, url='https://other-login:run-secret@proxy.internal:8443/gateway'),
                id='username',
            ),
            pytest.param(replace(DURABLE_RUN_PROXY, headers={'X-Role': 'admin-token'}), id='header-value'),
            pytest.param(replace(DURABLE_RUN_PROXY, headers={'X-Other': 'reader-token'}), id='header-name'),
            pytest.param(replace(DURABLE_RUN_PROXY, verify=False), id='verify'),
            pytest.param(replace(DURABLE_RUN_PROXY, verify='other-ca-bundle'), id='ca-bundle-path'),
        ],
    )
    async def test_a_worker_whose_proxy_differs_in_any_part_refuses_the_unit(self, worker_proxy: EgressProxy) -> None:
        """The digest covers the whole proxy, so a worker can't fetch through another one or with other credentials."""
        serialized = await self.serialized(Agent(TestModel(), capabilities=[Egress(DURABLE_RUN_PROXY)]))
        worker = Agent(TestModel(), capabilities=[Egress(worker_proxy)])
        with pytest.raises(UserError, match='Under Temporal, `Egress` comes from the capabilities'):
            DurableRunContext.restore(serialized, deps=None, agent=worker, engine_spec=self.spec)

    async def test_a_proxy_verified_by_an_ssl_context_is_refused(self) -> None:
        """A live context's trust store can't be compared across processes, so no unit can check it."""
        proxy = EgressProxy('https://proxy.internal:8443', verify=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT))
        with pytest.raises(UserError, match=r'cannot be an `ssl.SSLContext` under durable execution'):
            await self.serialized(Agent(TestModel(), capabilities=[Egress(proxy)]))

    async def test_a_worker_with_egress_refuses_a_run_that_had_none(self) -> None:
        serialized = await self.serialized(Agent(TestModel()))
        worker = Agent(TestModel(), capabilities=[Egress('http://proxy-a.internal:3128')])
        with pytest.raises(UserError, match='Under Temporal, `Egress` comes from the capabilities'):
            DurableRunContext.restore(serialized, deps=None, agent=worker, engine_spec=self.spec)

    async def test_an_egress_a_capability_function_returns_refuses_the_unit(self) -> None:
        """A worker rebuilds the network from the agent's own capabilities, so it can't reproduce this route."""
        agent = Agent(TestModel(), capabilities=[lambda ctx: Egress('http://proxy-a.internal:3128')])
        serialized = await self.serialized(agent)
        with pytest.raises(UserError, match='returned by a capability function'):
            DurableRunContext.restore(serialized, deps=None, agent=agent, engine_spec=self.spec)


@dataclass
class _OwnNetwork(AbstractCapability[None]):
    """A capability of the application's own that derives the run's network, as `Egress` does."""

    id: str | None = 'own_network'

    def _configure_network(self, ctx: RunContext[None], network: Network) -> Network:
        return network


async def test_any_deferred_capability_that_configures_the_network_is_refused() -> None:
    """Whatever its class, a capability that derives the run's network runs only when loaded with the run."""
    await Agent(TestModel(), deps_type=type(None), capabilities=[_OwnNetwork()]).run('go')

    capability = _OwnNetwork()
    capability.defer_loading = True
    with pytest.raises(UserError, match="`_OwnNetwork` configures the run's network"):
        Agent(TestModel(), deps_type=type(None), capabilities=[capability])


@pytest.mark.parametrize('container', ['plain', 'wrapper', 'group'])
def test_a_deferred_egress_is_refused(container: str) -> None:
    """`Egress` configures the whole run, also when a deferred wrapper or group holds it."""
    egress = Egress('http://127.0.0.1:4750')
    deferred: AbstractCapability[None] = {
        'plain': egress,
        'wrapper': WrapperCapability(egress),
        'group': CombinedCapability([egress], id='group'),
    }[container]
    deferred.defer_loading = True
    with pytest.raises(UserError, match="can't be deferred"):
        Agent(TestModel(), deps_type=type(None), capabilities=[deferred])
