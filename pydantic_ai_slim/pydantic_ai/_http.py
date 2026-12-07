"""Shared HTTP client types and helpers for the HTTPX2 clients Pydantic AI creates and owns."""

from __future__ import annotations

import sys
import warnings
from typing import TYPE_CHECKING, TypeAlias, TypeVar

import httpx2

# Import httpcore2 eagerly: httpx2 defers it to first client construction, which performs blocking
# I/O if that happens inside the event loop. Since 2.10, httpx2 does not install httpcore2 on
# Emscripten (Pyodide), where it sends requests through the browser's `fetch` instead, so the
# preload is skipped there. The check is on the platform rather than on `ImportError` so that a
# broken install elsewhere still fails loudly here.
if sys.platform != 'emscripten':
    import httpcore2  # noqa: F401  # pyright: ignore[reportUnusedImport]

from ._warnings import PydanticAIDeprecationWarning
from .exceptions import UserError

__all__ = (
    'DEFAULT_HTTP_LIMITS',
    'DEFAULT_HTTP_TIMEOUT',
    'DEFAULT_MAX_CONNECTIONS',
    'DEFAULT_MAX_KEEPALIVE_CONNECTIONS',
    'AsyncHTTPClient',
    'ConnectPoolTimeoutCap',
    'HTTPAuth',
    'HTTPTimeout',
    'create_async_httpx2_client',
    'legacy_httpx',
    'to_httpx2_timeout',
    'warn_if_legacy_httpx_client',
)

DEFAULT_HTTP_TIMEOUT: int = 600
"""Default HTTP timeout in seconds for API requests.

This matches the default timeout used by OpenAI's Python client.
See https://github.com/openai/openai-python/blob/v1.54.4/src/openai/_constants.py#L9
"""

try:
    import httpx as legacy_httpx
except ImportError:
    legacy_httpx = None

if TYPE_CHECKING:
    import httpx

    from .capabilities.egress import EgressProxy

    AsyncHTTPClient: TypeAlias = httpx.AsyncClient | httpx2.AsyncClient
    HTTPAuth: TypeAlias = httpx.Auth | httpx2.Auth
    HTTPTimeout: TypeAlias = httpx.Timeout | httpx2.Timeout
    LegacyTimeout: TypeAlias = httpx.Timeout
elif legacy_httpx is not None:
    AsyncHTTPClient = legacy_httpx.AsyncClient | httpx2.AsyncClient
    HTTPAuth = legacy_httpx.Auth | httpx2.Auth
    HTTPTimeout = legacy_httpx.Timeout | httpx2.Timeout
    LegacyTimeout = legacy_httpx.Timeout
else:
    AsyncHTTPClient = httpx2.AsyncClient
    HTTPAuth = httpx2.Auth
    HTTPTimeout = httpx2.Timeout
    # Without legacy HTTPX no `ModelSettings.timeout` can hold one of its `Timeout` objects, so the
    # `isinstance` check in `to_httpx2_timeout` falls back to the type the SDKs already accept and
    # the conversion just rebuilds an equivalent value.
    LegacyTimeout = httpx2.Timeout

_NotGivenT = TypeVar('_NotGivenT')


# The OpenAI and Anthropic SDKs' own connection pool limits, rather than HTTPX's 100 and 20.
DEFAULT_MAX_CONNECTIONS = 1000
DEFAULT_MAX_KEEPALIVE_CONNECTIONS = 100
DEFAULT_HTTP_LIMITS = httpx2.Limits(
    max_connections=DEFAULT_MAX_CONNECTIONS, max_keepalive_connections=DEFAULT_MAX_KEEPALIVE_CONNECTIONS
)


def create_async_httpx2_client(
    *,
    timeout: float | httpx2.Timeout = httpx2.Timeout(DEFAULT_HTTP_TIMEOUT, connect=5),
    limits: httpx2.Limits = DEFAULT_HTTP_LIMITS,
    transport: httpx2.AsyncBaseTransport | None = None,
    proxy: EgressProxy | str | None = None,
) -> httpx2.AsyncClient:
    """Create an `httpx2.AsyncClient` with Pydantic AI's default timeouts, connection limits and user agent.

    This is the client a provider creates when you don't pass your own `http_client`; the Google
    providers create it with a 20-minute timeout instead. Call it yourself to adjust the timeouts or
    connection pool limits, or to send requests through your own transport, such as a
    [retrying transport](../retries.md#transport-retries), and pass the result to the provider as
    `http_client`. A client you create this way is yours to close.

    Args:
        timeout: The client's timeout, in seconds or as an `httpx2.Timeout` that sets each phase
            separately. Defaults to 600 seconds, with a 5-second connect timeout.
        limits: The connection pool limits. Defaults to 1000 connections, of which up to 100 are kept
            alive while idle, matching the OpenAI and Anthropic SDKs' own clients. Not used with
            `transport`, whose own pool limits apply.
        transport: The transport to send requests through, such as an
            [`AsyncHTTPX2TenacityTransport`][pydantic_ai.retries.AsyncHTTPX2TenacityTransport]. It replaces
            the transport the client would otherwise build, so it owns the connection pool: set pool limits
            on it, or on the transport it wraps (an `AsyncHTTPX2TenacityTransport` without `wrapped` uses
            these defaults). With a transport, HTTPX also stops reading proxies from the
            `HTTP_PROXY`, `HTTPS_PROXY` and `ALL_PROXY` environment variables; give the transport a `proxy`
            to use one, and its `limits` too, since an `httpx2.AsyncHTTPTransport` you build has HTTPX's
            default pool of 100 connections, 20 kept alive. The timeouts and user agent still apply.
        proxy: An [`EgressProxy`][pydantic_ai.capabilities.EgressProxy] or proxy URL every request goes through, with
            `limits` applied to its connection pool. Proxy mode fails closed: the environment's proxy
            variables, `NO_PROXY` and `.netrc` are not consulted, and a proxy that refuses or cannot be
            reached is an error rather than a direct connection. Not used together with `transport`.

    A request timeout whose phases are all equal, such as a number of seconds, can shorten the
    client's connect and pool timeouts but never lengthen them; see
    [`ModelSettings.timeout`][pydantic_ai.settings.ModelSettings.timeout].
    """
    from .models import get_user_agent

    if proxy is not None:
        if sys.platform == 'emscripten':
            raise UserError('Explicit egress proxies are not supported on Emscripten.')
        if transport is not None:
            raise UserError('Cannot specify both `transport` and `proxy` in `create_async_httpx2_client`.')
        # Imported here: this module is imported while `pydantic_ai` itself is still initializing.
        from ._egress import to_httpx2_proxy
        from .capabilities.egress import EgressProxy

        egress_proxy = EgressProxy(proxy) if isinstance(proxy, str) else proxy
        httpx_proxy = to_httpx2_proxy(egress_proxy)
        # The transport keeps `trust_env` on for the destination's own TLS settings, such as
        # `SSL_CERT_FILE`; an explicit `proxy` is the only route it can take. `trust_env=False` on the
        # client then drops the `.netrc` credentials HTTPX would otherwise apply by itself.
        if httpx_proxy.url.scheme in ('http', 'https') and any(
            name.lower() != b'proxy-authorization' for name, _ in httpx_proxy.headers.raw
        ):
            transport = _build_tunnel_only_http_proxy_transport(httpx_proxy, limits=limits)
        else:
            transport = httpx2.AsyncHTTPTransport(proxy=httpx_proxy, limits=limits)

    client_timeout = httpx2.Timeout(timeout)
    return httpx2.AsyncClient(
        timeout=client_timeout,
        limits=limits,
        transport=transport,
        trust_env=proxy is None,
        headers={'User-Agent': get_user_agent()},
        event_hooks={'request': [ConnectPoolTimeoutCap(connect=client_timeout.connect, pool=client_timeout.pool)]},
    )


def _build_tunnel_only_http_proxy_transport(
    httpx_proxy: httpx2.Proxy, *, limits: httpx2.Limits
) -> httpx2.AsyncHTTPTransport:
    """Build an HTTP proxy transport that tunnels plain `http://` via `CONNECT` so custom proxy headers stay on the proxy hop."""
    from collections.abc import Mapping

    import httpcore2 as _hc
    from httpcore2._async.http_proxy import AsyncTunnelHTTPConnection, merge_headers

    def _extensions(message: _hc.Request | _hc.Response) -> Mapping[str, object]:
        return message.extensions  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]

    class _AsyncPlainTunnelHTTPConnection(AsyncTunnelHTTPConnection):
        async def handle_async_request(self, request: _hc.Request) -> _hc.Response:
            async with self._connect_lock:
                if not self._connected:
                    target = b'%b:%d' % (self._remote_origin.host, self._remote_origin.port)
                    connect_url = _hc.URL(
                        scheme=self._proxy_origin.scheme,
                        host=self._proxy_origin.host,
                        port=self._proxy_origin.port,
                        target=target,
                    )
                    connect_headers = merge_headers([(b'Host', target), (b'Accept', b'*/*')], self._proxy_headers)
                    connect_request = _hc.Request(
                        method=b'CONNECT',
                        url=connect_url,
                        headers=connect_headers,
                        extensions={k: v for k, v in _extensions(request).items() if k != 'sni_hostname'},
                    )
                    connect_response = await self._connection.handle_async_request(connect_request)
                    resp_ext = _extensions(connect_response)
                    if connect_response.status < 200 or connect_response.status > 299:
                        raw_reason = resp_ext.get('reason_phrase', b'')
                        assert isinstance(raw_reason, bytes)
                        reason = raw_reason.decode('ascii', errors='ignore')
                        await self._connection.aclose()
                        raise _hc.ProxyError(f'{connect_response.status} {reason}'.strip())
                    stream = resp_ext['network_stream']
                    assert isinstance(stream, _hc.AsyncNetworkStream)
                    self._connection = _hc.AsyncHTTP11Connection(
                        origin=self._remote_origin,
                        stream=stream,
                        keepalive_expiry=self._keepalive_expiry,
                    )
                    self._connected = True
            return await self._connection.handle_async_request(request)

    class _TunnelOnlyHTTPProxy(_hc.AsyncHTTPProxy):
        def create_connection(self, origin: _hc.Origin) -> _hc.AsyncConnectionInterface:
            if origin.scheme == b'http':
                return _AsyncPlainTunnelHTTPConnection(
                    proxy_origin=self._proxy_url.origin,
                    proxy_headers=self._proxy_headers,
                    remote_origin=origin,
                    proxy_ssl_context=self._proxy_ssl_context,
                    keepalive_expiry=self._keepalive_expiry,
                    http1=self._http1,
                    http2=False,
                    network_backend=self._network_backend,
                )
            return super().create_connection(origin)

    transport = httpx2.AsyncHTTPTransport(proxy=httpx_proxy, limits=limits)
    transport._pool = _TunnelOnlyHTTPProxy(  # pyright: ignore[reportPrivateUsage]
        proxy_url=_hc.URL(
            scheme=httpx_proxy.url.raw_scheme,
            host=httpx_proxy.url.raw_host,
            port=httpx_proxy.url.port,
            target=httpx_proxy.url.raw_path,
        ),
        proxy_auth=httpx_proxy.raw_auth,
        proxy_headers=httpx_proxy.headers.raw,
        proxy_ssl_context=httpx_proxy.ssl_context,
        ssl_context=httpx2.create_ssl_context(verify=True, trust_env=True),
        max_connections=limits.max_connections,
        max_keepalive_connections=limits.max_keepalive_connections,
        keepalive_expiry=limits.keepalive_expiry,
        http1=True,
        http2=False,
    )
    return transport


class ConnectPoolTimeoutCap:
    """Request hook that keeps a per-request timeout from lengthening a client's connect and pool timeouts.

    Provider SDKs send a timeout with every request: their own default, a number of seconds from
    [`ModelSettings.timeout`][pydantic_ai.settings.ModelSettings.timeout], or (for google-genai) the
    scalar the provider pins on `HttpOptions`. A scalar sets every phase, so a 600-second read
    timeout would also allow 600 seconds to connect or to wait for a pooled connection. Installed on
    the clients Pydantic AI creates, this hook takes the shorter of the requested and the client's own
    connect and pool timeouts when all four phases of the requested timeout are equal, as a scalar or
    `None` makes them. A timeout whose phases differ was set phase by phase and is left as it is, and
    a client phase without a timeout (`None`) caps nothing.

    It is a request event hook rather than a custom transport because passing `transport=` to an HTTPX
    client turns off the proxies it would otherwise pick up from the environment. Event hooks run for
    every redirect hop, after the client has applied its default timeout to the request.
    """

    def __init__(self, *, connect: float | None, pool: float | None) -> None:
        self._connect = connect
        self._pool = pool

    async def __call__(self, request: httpx2.Request | httpx.Request) -> None:
        requested: dict[str, float | None] | None = request.extensions.get('timeout')
        if requested is None:
            # `AsyncClient.send` sets one before hooks run; only a request handed to the hook directly lacks it.
            return
        # A hand-built request may carry a partial mapping; HTTPX treats a missing phase as no limit.
        phases = {requested.get(phase) for phase in ('connect', 'read', 'write', 'pool')}
        if len(phases) > 1:
            # Phases set separately, e.g. `httpx.Timeout(60, connect=30)`, are what the caller asked for.
            return
        (scalar,) = phases
        request.extensions = {
            **request.extensions,
            'timeout': {
                **requested,
                'connect': _shorter_timeout(scalar, self._connect),
                'pool': _shorter_timeout(scalar, self._pool),
            },
        }


def _shorter_timeout(requested: float | None, cap: float | None) -> float | None:
    # `None` disables a timeout, so any other value is shorter.
    if requested is None:
        return cap
    if cap is None:
        return requested
    return min(requested, cap)


def to_httpx2_timeout(timeout: float | LegacyTimeout | _NotGivenT) -> float | httpx2.Timeout | _NotGivenT:
    """Rebuild a legacy `httpx.Timeout` as the `httpx2.Timeout` that migrated SDKs accept.

    Anything else — a plain number, or the SDK's own not-given sentinel — passes through unchanged,
    so callers can hand [`ModelSettings.timeout`][pydantic_ai.settings.ModelSettings.timeout] straight
    to a client whose HTTPX family no longer matches the one the setting is typed against.
    """
    if isinstance(timeout, LegacyTimeout):
        return httpx2.Timeout(connect=timeout.connect, read=timeout.read, write=timeout.write, pool=timeout.pool)
    return timeout


# TODO(v3): remove, along with the legacy `httpx.AsyncClient` support it warns about.
def warn_if_legacy_httpx_client(http_client: object, *, consumer: str, stacklevel: int) -> None:
    """Warn when a caller-owned HTTP client is a legacy `httpx.AsyncClient` rather than an `httpx2.AsyncClient`.

    Does nothing when legacy `httpx` isn't installed, since no client can then be an instance of it.

    Args:
        http_client: The client the caller was handed; only legacy `httpx.AsyncClient` instances warn.
        consumer: Name of the surface accepting the client, interpolated into the warning message.
        stacklevel: The stacklevel the caller would pass to its own `warnings.warn` call — this helper
            adds 1 to account for its own frame. Callers pick the value that lands the warning on the
            user's provider-constructor call site.
    """
    if legacy_httpx is None:
        return

    if isinstance(http_client, legacy_httpx.AsyncClient):
        warnings.warn(
            f'`httpx.AsyncClient` support for {consumer} is deprecated and will be removed in v3; '
            'use `httpx2.AsyncClient` instead.',
            PydanticAIDeprecationWarning,
            stacklevel=stacklevel + 1,
        )
