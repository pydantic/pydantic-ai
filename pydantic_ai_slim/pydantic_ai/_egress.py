"""Internal run-scoped egress state, proxy validation, HTTPX2 conversion, and capability-tree helpers."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import ssl
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal, overload
from urllib.parse import urlsplit

import httpx2

from ._utils import is_str_dict, run_in_executor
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


def _coerce_mapping_proxy(data: Mapping[str, Any]) -> EgressProxy:
    url = data.get('url')
    raw_headers = data.get('headers')
    verify = data.get('verify', True)
    typed_headers: dict[str, str] | None = None
    headers_ok = raw_headers is None
    if is_str_dict(raw_headers) and all(isinstance(v, str) for v in raw_headers.values()):
        typed_headers = {k: str(v) for k, v in raw_headers.items()}
        headers_ok = True
    if (
        set(data) - {'url', 'headers', 'verify'}
        or not isinstance(url, str)
        or not headers_ok
        or not isinstance(verify, bool | str | ssl.SSLContext)
    ):
        raise UserError(
            'Invalid `EgressProxy` configuration: expected `url`, optional `headers`, and optional `verify`.'
        )
    return EgressProxy(url, headers=typed_headers, verify=verify)


@overload
def coerce_egress_proxy(proxy: EgressProxy | str | Mapping[str, Any]) -> EgressProxy: ...


@overload
def coerce_egress_proxy(proxy: Literal[False]) -> Literal[False]: ...


@overload
def coerce_egress_proxy(proxy: None) -> None: ...


@overload
def coerce_egress_proxy(proxy: EgressProxyParam | Mapping[str, Any]) -> EgressProxy | Literal[False] | None: ...


def coerce_egress_proxy(proxy: EgressProxyParam | Mapping[str, Any]) -> EgressProxy | Literal[False] | None:
    """Convert a string or spec mapping `proxy` to `EgressProxy` and validate any resulting `EgressProxy`."""
    if proxy is None or proxy is False:
        return proxy
    if isinstance(proxy, str):
        resolved = EgressProxy(proxy)
    elif isinstance(proxy, Mapping):
        resolved = _coerce_mapping_proxy(proxy)
    else:
        resolved = proxy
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
        elif isinstance(proxy.verify, str):
            ssl_context = ssl.create_default_context(cafile=proxy.verify)
        else:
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
    """Return the validated proxy a call with `proxy` uses, or `None` when it should connect directly."""
    coerced = coerce_egress_proxy(proxy)
    if coerced is False:
        return None
    if coerced is None:
        return current_egress_proxy()
    return coerced


def root_egress_node(root: AbstractCapability[Any] | None) -> Egress[Any] | None:
    """Return the active `Egress` capability configured in `root`, unwrapping wrappers and combined groupings."""
    if root is None or root.defer_loading is True:
        return None
    if isinstance(root, Egress):
        return root
    if isinstance(root, WrapperCapability):
        return root_egress_node(root.wrapped)
    if isinstance(root, CombinedCapability):
        for child in reversed(dispatch_capabilities(root)):
            if (child_node := root_egress_node(child)) is not None:
                return child_node
    return None


def root_egress_proxy(root: AbstractCapability[Any] | None) -> EgressProxy | None:
    """Return the active `EgressProxy` configured in `root`, unwrapping wrappers and combined groupings."""
    node = root_egress_node(root)
    return node.proxy if node is not None else None


def root_egress_endpoint_id(root: AbstractCapability[Any] | None) -> str | None:
    """Return the non-secret, deterministic endpoint & scope ID for `root`'s active `Egress`, or `None`."""
    node = root_egress_node(root)
    return egress_proxy_endpoint_id(node.proxy, capability_id=node.id) if node is not None else None


def _reject_unserializable_durable_verify(proxy: EgressProxy) -> None:
    if isinstance(proxy.verify, ssl.SSLContext):
        raise UserError(
            '`EgressProxy.verify` cannot be an `ssl.SSLContext` under durable execution because a live SSL context '
            'cannot be verified or fingerprinted across runs; pass a CA bundle path or boolean `verify` instead.'
        )


def check_construction_egress(
    run_root: AbstractCapability[Any] | None,
    construction_root: AbstractCapability[Any] | None,
    *,
    engine_name: str,
    durable_unit_noun: str,
) -> None:
    """Reject a run-level, inherited, or `SSLContext`-backed `Egress` proxy durable units cannot safely reconstruct."""
    run_node = root_egress_node(run_root)
    construction_node = root_egress_node(construction_root)
    effective_proxy = run_node.proxy if run_node is not None else current_egress_proxy()
    if effective_proxy is not None:
        _reject_unserializable_durable_verify(effective_proxy)
    run_identity = (run_node.id, run_node.proxy) if run_node is not None else (None, effective_proxy)
    construction_identity = (
        (construction_node.id, construction_node.proxy) if construction_node is not None else (None, None)
    )
    if run_identity != construction_identity:
        raise UserError(
            f'Under {engine_name}, `Egress` comes from the capabilities the agent is built with, '
            f'because each durable {durable_unit_noun} restores or keys it from them. '
            'This run selected or inherited a different egress proxy; configure `Egress` directly on the agent '
            'instead of passing, inheriting, or resolving it per run.'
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


def egress_proxy_endpoint_id(proxy: EgressProxy, *, capability_id: str | None = 'egress') -> str:
    """Return a non-secret, cross-process deterministic SHA-256 identifier for `proxy` and its authorization scope `id`."""
    _reject_unserializable_durable_verify(proxy)
    parsed = urlsplit(proxy.url)
    header_names = sorted({k.lower() for k in (proxy.headers or ())})
    material = repr(
        (
            capability_id,
            parsed.scheme.lower(),
            parsed.hostname,
            parsed.port,
            parsed.username,
            parsed.password is not None,
            header_names,
            proxy.verify,
        )
    )
    return hashlib.sha256(material.encode()).hexdigest()
