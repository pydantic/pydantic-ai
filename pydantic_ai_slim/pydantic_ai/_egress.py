"""Internal run-scoped egress state, proxy validation, HTTPX2 conversion, and capability-tree helpers."""

from __future__ import annotations

import hashlib
import importlib.util
import ssl
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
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
        if not name or any(ord(c) <= 0x20 or ord(c) >= 0x7F or c == ':' for c in name):
            raise UserError(f'`EgressProxy.headers` name {name!r} is not a valid HTTP header name.')
        if any(c in '\r\n\0' or ord(c) > 0xFF for c in value):
            raise UserError(f'`EgressProxy.headers` entry {name!r} contains a CR, LF, NUL or non-latin-1 character.')


async def prepare_egress_proxy_for_async(proxy: EgressProxy) -> EgressProxy:
    """Validate `proxy` and load any CA bundle path off the event loop."""
    validate_egress_proxy(proxy)
    if isinstance(proxy.verify, str):
        context = await run_in_executor(ssl.create_default_context, ssl.Purpose.SERVER_AUTH, cafile=proxy.verify)
        return replace(proxy, verify=context)
    return proxy


def _build_proxy_ssl_context(verify: ssl.SSLContext | str | bool) -> ssl.SSLContext:
    """Build the `ssl.SSLContext` for a `https://` proxy hop without deprecated `httpx2` `verify=<str>` warnings."""
    if isinstance(verify, ssl.SSLContext):
        return verify
    if verify is False:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        return context
    if isinstance(verify, str):
        return ssl.create_default_context(cafile=verify)
    return httpx2.create_ssl_context(verify=True)


def to_httpx2_proxy(proxy: EgressProxy) -> httpx2.Proxy:
    """Build the `httpx2.Proxy` that sends a client's requests through `proxy`."""
    validate_egress_proxy(proxy)
    scheme = _parse_proxy_url(proxy.url).scheme
    if scheme in _SOCKS_SCHEMES and importlib.util.find_spec('socksio') is None:
        raise UserError('SOCKS5 egress proxies require `socksio`: install `httpx2[socks]`.')
    ssl_context = _build_proxy_ssl_context(proxy.verify) if scheme == 'https' else None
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


@contextmanager
def restore_run_egress_proxy(ctx: RunContext[Any] | None) -> Generator[None]:
    """Restore the run's active `Egress` proxy inside an out-of-context durable unit (e.g. a Temporal activity)."""
    proxy = None if ctx is None or current_egress_proxy() is not None else root_egress_proxy(ctx.root_capability)
    if proxy is None:
        yield
        return
    with set_current_egress_proxy(proxy):
        yield


def egress_proxy_cache_key(proxy: EgressProxy) -> str:
    """Return a cross-process deterministic SHA-256 digest scoping `proxy` without hashing secret values."""
    parsed = urlsplit(proxy.url)
    header_names = sorted({k.lower() for k in (proxy.headers or ())})
    verify_tag = 'ssl_context' if isinstance(proxy.verify, ssl.SSLContext) else f'val:{proxy.verify!r}'
    material = repr(
        (
            parsed.scheme.lower(),
            parsed.hostname,
            parsed.port,
            parsed.username,
            parsed.password is not None,
            header_names,
            verify_tag,
        )
    )
    return hashlib.sha256(material.encode()).hexdigest()
