"""Internal proxy validation and the HTTP client a proxied download uses."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import ssl
import sys
from dataclasses import replace
from typing import NamedTuple
from urllib.parse import urlsplit

import httpx2

from ._http import create_async_httpx2_client
from ._utils import run_in_executor
from .exceptions import UserError
from .network import EgressProxy

_PROXY_SCHEMES = ('http', 'https', 'socks5', 'socks5h')
_SOCKS_SCHEMES = ('socks5', 'socks5h')
_HTTP_HEADER_NAME_RE = re.compile(r"^[-!#$%&'*+.^_`|~0-9a-zA-Z]+$")
_HTTP_HEADER_VALUE_RE = re.compile(r'^(?:[\x21-\x7e\x80-\xff]+(?:[ \t]+[\x21-\x7e\x80-\xff]+)*)?$')


def _parse_proxy_url(url: str) -> httpx2.URL:
    """Parse a proxy URL, raising `UserError` without echoing credentials on malformed inputs."""
    try:
        parsed = httpx2.URL(url)
    except httpx2.InvalidURL:
        raise UserError('`EgressProxy.url` is not a valid URL.') from None
    if parsed.scheme not in _PROXY_SCHEMES:
        raise UserError(f'`EgressProxy.url` scheme must be one of {", ".join(_PROXY_SCHEMES)}, got {parsed.scheme!r}.')
    if not parsed.host:
        raise UserError('`EgressProxy.url` must name a host.')
    return parsed


def validate_egress_proxy(proxy: EgressProxy) -> None:
    """Raise `UserError` unless `proxy` can carry requests as written."""
    scheme = _parse_proxy_url(proxy.url).scheme
    if scheme in _SOCKS_SCHEMES and proxy.headers:
        raise UserError('`EgressProxy.headers` is only supported for `http://` and `https://` proxies.')
    if scheme != 'https' and proxy.verify is not True:
        raise UserError('`EgressProxy.verify` is only supported for `https://` proxies.')
    for name, value in (proxy.headers or {}).items():
        if not _HTTP_HEADER_NAME_RE.fullmatch(name):
            raise UserError(f'`EgressProxy.headers` name {name!r} is not a valid HTTP header name.')
        if not _HTTP_HEADER_VALUE_RE.fullmatch(value):
            raise UserError(f'`EgressProxy.headers` entry {name!r} is not a valid HTTP header value.')


def check_same_proxy(proxy: EgressProxy | None, other: EgressProxy) -> None:
    """Refuse a run whose `Egress` capabilities name two different proxies.

    Two spellings of one proxy are one route, as `egress_fingerprint` counts them. The message names neither proxy:
    a proxy URL or header can carry a credential.
    """
    if proxy is None or _proxy_identity(proxy) != _proxy_identity(other):
        raise UserError('Two `Egress` capabilities on one run name different proxies. Give the run one proxy.')


class _ProxyIdentity(NamedTuple):
    """What makes two proxies one route.

    The URL parts, credentials, headers and TLS verification, with the scheme and header names compared without
    case, as a proxy reads them.
    """

    scheme: str
    hostname: str | None
    port: int | None
    path: str
    query: str
    username: str | None
    password: str | None
    headers: tuple[tuple[str, str], ...]
    verify: ssl.SSLContext | str | bool


def _proxy_identity(proxy: EgressProxy) -> _ProxyIdentity:
    parsed = urlsplit(proxy.url)
    return _ProxyIdentity(
        scheme=parsed.scheme.lower(),
        hostname=parsed.hostname,
        port=parsed.port,
        path=parsed.path,
        query=parsed.query,
        username=parsed.username,
        password=parsed.password,
        headers=tuple(sorted((name.lower(), value) for name, value in (proxy.headers or {}).items())),
        verify=proxy.verify,
    )


def coerce_egress_proxy(proxy: EgressProxy | str) -> EgressProxy:
    """Convert a proxy URL to an `EgressProxy` and validate the result."""
    resolved = EgressProxy(proxy) if isinstance(proxy, str) else proxy
    validate_egress_proxy(resolved)
    return resolved


async def prepare_egress_proxy_for_async(proxy: EgressProxy) -> EgressProxy:
    """Validate `proxy` and load any CA bundle path off the event loop."""
    validate_egress_proxy(proxy)
    if isinstance(proxy.verify, str):
        context = await run_in_executor(ssl.create_default_context, ssl.Purpose.SERVER_AUTH, cafile=proxy.verify)
        return replace(proxy, verify=context)
    return proxy


def to_httpx2_proxy(proxy: EgressProxy) -> httpx2.Proxy:
    """Build the `httpx2.Proxy` that sends a client's requests through `proxy`."""
    validate_egress_proxy(proxy)
    parsed = _parse_proxy_url(proxy.url)
    scheme = parsed.scheme
    if scheme in _SOCKS_SCHEMES and importlib.util.find_spec('socksio') is None:
        raise UserError('SOCKS5 egress proxies require `socksio`: install `httpx2[socks]`.')
    ssl_context: ssl.SSLContext | None = None
    if scheme == 'https':
        if isinstance(proxy.verify, ssl.SSLContext):
            ssl_context = proxy.verify
        elif proxy.verify is False:
            ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE
        else:
            # A CA bundle path never gets here: `prepare_egress_proxy_for_async` loads it into an `ssl.SSLContext`.
            assert not isinstance(proxy.verify, str)
            ssl_context = httpx2.create_ssl_context(verify=True)
    proxy_url: httpx2.URL | str = (
        parsed.copy_with(username=None, password=None)
        if parsed.userinfo and any(name.lower() == 'proxy-authorization' for name in (proxy.headers or ()))
        else proxy.url
    )
    return httpx2.Proxy(
        proxy_url,
        headers=dict(proxy.headers) if proxy.headers else None,
        ssl_context=ssl_context,
    )


async def create_proxied_client(timeout: httpx2.Timeout, proxy: EgressProxy) -> httpx2.AsyncClient:
    """Build the client a proxied download uses: every request goes through `proxy`, and nothing else is consulted.

    Proxy mode fails closed: the environment's proxy variables, `NO_PROXY` and `.netrc` are not consulted, and a
    proxy that refuses or cannot be reached is an error rather than a direct connection.
    """
    if sys.platform == 'emscripten':  # pragma: no cover
        raise UserError('Explicit egress proxies are not supported on Emscripten.')
    httpx_proxy = to_httpx2_proxy(await prepare_egress_proxy_for_async(proxy))
    # An explicit transport already ignores the proxy variables; its `trust_env` stays on for the destination's
    # own TLS settings, such as `SSL_CERT_FILE`.
    transport: httpx2.AsyncBaseTransport = httpx2.AsyncHTTPTransport(proxy=httpx_proxy)
    if httpx_proxy.url.scheme in ('http', 'https') and any(
        name.lower() != b'proxy-authorization' for name, _ in httpx_proxy.headers.raw
    ):
        transport = _CustomHeaderHTTPProxyTransport(transport)
    client = create_async_httpx2_client(timeout=timeout, transport=transport)
    # An explicit `auth` keeps HTTPX from applying `.netrc` credentials to the destination by itself.
    client.auth = httpx2.Auth()
    return client


class _CustomHeaderHTTPProxyTransport(httpx2.AsyncBaseTransport):
    """Reject plain `http://` requests when `EgressProxy.headers` carries non-`Proxy-Authorization` headers.

    `httpcore2`'s forward-HTTP proxy connection merges `proxy_headers` into the forwarded `GET http://...`
    request, which HTTP proxies forward to the `http://` origin. Failing closed on plain `http://` keeps custom
    proxy headers strictly on `https://` `CONNECT` handshakes.
    """

    def __init__(self, wrapped: httpx2.AsyncBaseTransport) -> None:
        self._wrapped = wrapped

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.scheme == 'http':
            raise httpx2.ProxyError(
                'Plain `http://` destinations cannot be requested when `EgressProxy.headers` sets custom headers '
                '(other than `Proxy-Authorization`); use `https://` destinations or `Proxy-Authorization`.'
            )
        return await self._wrapped.handle_async_request(request)

    async def aclose(self) -> None:
        await self._wrapped.aclose()


def egress_fingerprint(proxy: EgressProxy) -> str:
    """An identifier a durable unit compares to check that its worker rebuilt the same proxy, credentials included.

    It covers the URL (path and query too), the password, every header name and value, and the TLS verification:
    a bool or a CA bundle path (not its contents). A live `ssl.SSLContext` is refused: what its trust store holds
    cannot be compared across processes, so two contexts that trust different CAs would match.

    The identifier carries no secret as such: the password and header values go through a slow, salted hash, so
    a strong secret cannot be recovered from it, though a guessable one could be tried offline.
    """
    if (cached := proxy.__dict__.get('_fingerprint')) is not None:
        return cached
    if isinstance(proxy.verify, ssl.SSLContext):
        raise UserError(
            '`EgressProxy.verify` cannot be an `ssl.SSLContext` under durable execution: the trust store of a live '
            'context cannot be compared across processes. Pass `True`, `False` or a CA bundle path instead.'
        )
    identity = _proxy_identity(proxy)
    public = repr(
        (
            identity.scheme,
            identity.hostname,
            identity.port,
            identity.path,
            identity.query,
            identity.username,
            identity.password is not None,
            [name for name, _ in identity.headers],
            identity.verify,
        )
    )
    digest = hashlib.scrypt(
        repr((identity.password, list(identity.headers))).encode(), salt=public.encode(), n=2**14, r=8, p=1, dklen=32
    ).hex()
    # Kept on the proxy, which is a run's configuration, because a run asks for it before every durable unit and a
    # cache keyed on the secret would hold the plaintext for the life of the process.
    proxy.__dict__['_fingerprint'] = digest
    return digest
