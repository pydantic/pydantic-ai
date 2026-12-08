"""Internal run-scoped egress state, proxy validation, HTTPX2 conversion, and capability-tree helpers."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import ssl
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import httpx2

from ._utils import run_in_executor
from .capabilities.abstract import AbstractCapability
from .capabilities.combined import CombinedCapability, dispatch_capabilities
from .capabilities.egress import Egress, EgressProxy, EgressProxyParam
from .capabilities.wrapper import WrapperCapability
from .exceptions import UserError

if TYPE_CHECKING:
    from .tools import RunContext

_PROXY_SCHEMES = ('http', 'https', 'socks5', 'socks5h')
_SOCKS_SCHEMES = ('socks5', 'socks5h')
_HTTP_HEADER_NAME_RE = re.compile(r"^[-!#$%&'*+.^_`|~0-9a-zA-Z]+$")
_HTTP_HEADER_VALUE_RE = re.compile(r'^(?:[\x21-\x7e\x80-\xff]+(?:[ \t]+[\x21-\x7e\x80-\xff]+)*)?$')
EGRESS_PROXY_PAYLOAD_KEY = 'egress_proxy_key'

_CURRENT_EGRESS_PROXY: ContextVar[EgressProxy | None] = ContextVar(
    'pydantic_ai._egress._CURRENT_EGRESS_PROXY', default=None
)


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
    scheme = _parse_proxy_url(proxy.url).scheme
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
        elif isinstance(proxy.verify, str):
            ssl_context = ssl.create_default_context(cafile=proxy.verify)
        else:
            ssl_context = httpx2.create_ssl_context(verify=True)
    return httpx2.Proxy(
        proxy.url,
        headers=dict(proxy.headers) if proxy.headers else None,
        ssl_context=ssl_context,
    )


def current_egress_proxy() -> EgressProxy | None:
    """Return the proxy in effect for the running agent run, or `None` when none is."""
    return _CURRENT_EGRESS_PROXY.get()


@contextmanager
def set_current_egress_proxy(proxy: EgressProxy | None) -> Generator[None]:
    """Make `proxy` the one in effect for the duration of the block, in this context and those it starts."""
    token = _CURRENT_EGRESS_PROXY.set(proxy)
    try:
        yield
    finally:
        _CURRENT_EGRESS_PROXY.reset(token)


def resolve_egress_proxy(proxy: EgressProxyParam) -> EgressProxy | None:
    """Return the proxy a call with `proxy` uses, or `None` when it should connect directly."""
    if proxy is False:
        return None
    if proxy is None:
        return current_egress_proxy()
    if isinstance(proxy, str):
        return EgressProxy(proxy)
    return proxy


def root_egress_proxy(root: AbstractCapability[Any] | None) -> EgressProxy | None:
    """Return the active `EgressProxy` configured in `root`, unwrapping wrappers and combined groupings."""
    if root is None or root.defer_loading is True:
        return None
    if isinstance(root, Egress):
        return root.proxy
    if isinstance(root, WrapperCapability):
        return root_egress_proxy(root.wrapped)
    if isinstance(root, CombinedCapability):
        for child in reversed(dispatch_capabilities(root)):
            if (child_proxy := root_egress_proxy(child)) is not None:
                return child_proxy
    return None


def check_construction_egress(
    run_root: AbstractCapability[Any] | None,
    construction_proxy: EgressProxy | None,
    *,
    engine_name: str,
    durable_unit_noun: str,
) -> None:
    """Reject a run-level `Egress` proxy an out-of-context durable worker unit would not rebuild."""
    if root_egress_proxy(run_root) != construction_proxy:
        raise UserError(
            f'Under {engine_name}, `Egress` comes from the capabilities the agent is built with, '
            f'because each durable {durable_unit_noun} restores it from them on the worker. '
            'This run selected a different egress proxy; configure `Egress` directly on the agent '
            'instead of passing or resolving it per run.'
        )


@contextmanager
def restore_run_egress_proxy(ctx: RunContext[Any] | None) -> Generator[None]:
    """Restore the run's active `Egress` proxy inside an out-of-context durable unit (e.g. a Temporal activity)."""
    proxy = None if ctx is None or current_egress_proxy() is not None else root_egress_proxy(ctx.root_capability)
    if proxy is None:
        yield
        return
    with set_current_egress_proxy(proxy):
        yield


@lru_cache(maxsize=64)
def _derive_egress_proxy_cache_key(
    scheme: str,
    hostname: str | None,
    port: int | None,
    username: str | None,
    password: str | None,
    headers: tuple[tuple[str, str], ...],
    verify_tag: str,
) -> str:
    endpoint = repr((scheme, hostname, port, username, verify_tag)).encode()
    if password is None and not headers:
        return hashlib.sha256(endpoint).hexdigest()
    secret = repr((password, headers)).encode()
    return hashlib.pbkdf2_hmac('sha256', secret, endpoint, 100_000).hex()


def egress_proxy_cache_key(proxy: EgressProxy) -> str:
    """Return a cross-process deterministic digest scoping `proxy` without exposing raw or unsalted secrets."""
    parsed = urlsplit(proxy.url)
    headers = tuple(sorted((k.lower(), v) for k, v in (proxy.headers or {}).items()))
    verify_tag = 'ssl_context' if isinstance(proxy.verify, ssl.SSLContext) else f'val:{proxy.verify!r}'
    return _derive_egress_proxy_cache_key(
        parsed.scheme.lower(),
        parsed.hostname,
        parsed.port,
        parsed.username,
        parsed.password,
        headers,
        verify_tag,
    )
