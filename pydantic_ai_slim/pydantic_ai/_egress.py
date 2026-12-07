"""Internal run-scoped egress state and capability-tree helpers."""

from __future__ import annotations

import hashlib
import ssl
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Literal, TypeAlias
from urllib.parse import urlsplit

from .capabilities.abstract import AbstractCapability
from .capabilities.combined import CombinedCapability, dispatch_capabilities
from .capabilities.egress import Egress, EgressProxy
from .capabilities.wrapper import WrapperCapability

if TYPE_CHECKING:
    from .tools import RunContext

EgressProxyParam: TypeAlias = EgressProxy | str | Literal[False] | None
"""A proxy argument of a surface that honors egress: a proxy, a proxy URL, `False` to opt out of the run's own,
or `None` to inherit it."""

_CURRENT_EGRESS_PROXY: ContextVar[EgressProxy | None] = ContextVar(
    'pydantic_ai._egress._CURRENT_EGRESS_PROXY', default=None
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


def has_deferred_egress(root: AbstractCapability[Any], *, deferred: bool = False) -> bool:
    """Whether `root` places an `Egress` capability under `defer_loading=True`."""
    is_deferred = deferred or root.defer_loading is True
    if isinstance(root, Egress):
        return is_deferred
    if isinstance(root, WrapperCapability):
        return has_deferred_egress(root.wrapped, deferred=is_deferred)
    if isinstance(root, CombinedCapability):
        return any(has_deferred_egress(child, deferred=is_deferred) for child in root.capabilities)
    return False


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
    """Return a deterministic SHA-256 digest identifying `proxy` without exposing raw credentials."""
    parsed = urlsplit(proxy.url)
    headers = sorted((k.lower(), v) for k, v in (proxy.headers or {}).items())
    verify_tag = f'ctx:{id(proxy.verify)}' if isinstance(proxy.verify, ssl.SSLContext) else f'val:{proxy.verify!r}'
    material = repr(
        (parsed.scheme.lower(), parsed.hostname, parsed.port, parsed.username, parsed.password, headers, verify_tag)
    )
    return hashlib.sha256(material.encode()).hexdigest()
