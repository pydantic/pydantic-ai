"""Run-scoped network egress: the proxy an agent's outbound fetches and browsers go through."""

from __future__ import annotations

import ssl
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import KW_ONLY, dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import httpx2

from pydantic_ai._run_context import AgentDepsT
from pydantic_ai._utils import run_in_executor
from pydantic_ai.exceptions import UserError

from .abstract import (
    AbstractCapability,
    ValidatedToolArgs,
    WrapModelRequestHandler,
    WrapRunHandler,
    WrapToolExecuteHandler,
)

if TYPE_CHECKING:
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models import ModelRequestContext
    from pydantic_ai.run import AgentRunResult
    from pydantic_ai.tools import RunContext, ToolDefinition

__all__ = ('Egress', 'EgressProxy', 'EgressProxyParam', 'current_egress_proxy', 'resolve_egress_proxy')

_PROXY_SCHEMES = ('http', 'https', 'socks5', 'socks5h')
_SOCKS_SCHEMES = ('socks5', 'socks5h')


@dataclass(frozen=True)
class EgressProxy:
    """An outbound proxy that enforces network egress policy for everything routed through it.

    Pydantic AI sends a covered request to this proxy and lets the proxy decide where it may go. That is the
    one place a destination allow/deny decision is made in proxy mode: the proxy sees the hostname the
    request was written for, so a name that only resolves on the proxy's network works, and a name the
    proxy's ACL refuses never reaches it.

    Pass one to [`Egress`][pydantic_ai.capabilities.Egress] to route a whole run, or to
    [`create_async_httpx2_client`][pydantic_ai.models.create_async_httpx2_client],
    [`WebFetch`][pydantic_ai.capabilities.WebFetch] and the browser capabilities to route one surface.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import Egress, EgressProxy, WebFetch

    agent = Agent(
        'anthropic:claude-sonnet-4-6',
        capabilities=[Egress(EgressProxy('http://smokescreen.internal:4750')), WebFetch(native=False, local=True)],
    )
    ```
    """

    url: str
    """Proxy URL, with scheme `http://`, `https://`, `socks5://` or `socks5h://`.

    Credentials in the URL (`http://user:pass@proxy:3128`) are sent to the proxy as Basic auth. A `socks5h://`
    proxy resolves the destination name itself; use it for names that only resolve on the proxy's network.
    """

    _: KW_ONLY

    headers: Mapping[str, str] | None = None
    """Extra headers sent to an `http://` or `https://` proxy, both on `CONNECT` and on forwarded requests.

    A credential belongs here when the proxy expects a header rather than Basic auth. Adjusting an
    existing destination header is not supported: the proxy sees these on the proxy connection, not on
    the request it forwards.
    """

    verify: ssl.SSLContext | str | bool = True
    """TLS verification for a `https://` proxy connection: `True`, a CA bundle path, or an `ssl.SSLContext`.

    It covers the hop to the proxy only. Destination TLS is the client's own `verify`, unchanged.
    """

    def __post_init__(self) -> None:
        # Only normalized here, not validated: a spec builds this object from its fields, and a validation error that
        # is not a `ValidationError` would escape the schema checks. Every surface that takes one calls `validate`.
        if self.headers is not None:
            object.__setattr__(self, 'headers', dict(self.headers))

    def validate(self) -> None:
        """Raise [`UserError`][pydantic_ai.exceptions.UserError] unless this proxy can carry requests as written.

        Every surface that takes an `EgressProxy` calls this where the proxy is written, so a typo fails there rather
        than on the first fetch.
        """
        scheme = _parse_proxy_url(self.url).scheme
        if scheme in _SOCKS_SCHEMES and self.headers:
            raise UserError('`EgressProxy.headers` is only supported for `http://` and `https://` proxies.')
        if scheme != 'https' and self.verify is not True:
            raise UserError('`EgressProxy.verify` is only supported for `https://` proxies.')
        for name, value in (self.headers or {}).items():
            # A header that would split the proxy handshake cannot be configured at all.
            if any(character in name or character in value for character in '\r\n\0'):
                raise UserError(f'`EgressProxy.headers` entry {name!r} contains a CR, LF or NUL character.')

    async def prepare_for_async(self) -> EgressProxy:
        """Validate this proxy and load any CA bundle path off the event loop."""
        self.validate()
        if isinstance(self.verify, str):
            context = await run_in_executor(ssl.create_default_context, ssl.Purpose.SERVER_AUTH, cafile=self.verify)
            return replace(self, verify=context)
        return self

    def to_httpx2_proxy(self) -> httpx2.Proxy:
        """Build the `httpx2.Proxy` that sends a client's requests through this proxy."""
        self.validate()
        is_https = _parse_proxy_url(self.url).scheme == 'https'
        ssl_context = _build_proxy_ssl_context(self.verify) if is_https else None
        return httpx2.Proxy(
            self.url,
            headers=dict(self.headers) if self.headers else None,
            ssl_context=ssl_context,
        )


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


def _parse_proxy_url(url: str) -> httpx2.URL:
    """Parse a proxy URL, raising `UserError` for anything that is not a usable `EgressProxy` URL."""
    try:
        parsed = httpx2.URL(url)
    except httpx2.InvalidURL as e:
        raise UserError(f'`EgressProxy.url` is not a valid URL: {url!r}') from e
    if parsed.scheme not in _PROXY_SCHEMES:
        raise UserError(f'`EgressProxy.url` scheme must be one of {", ".join(_PROXY_SCHEMES)}, got {parsed.scheme!r}.')
    if not parsed.host:
        raise UserError(f'`EgressProxy.url` must name a host: {url!r}')
    return parsed


_CURRENT_EGRESS_PROXY: ContextVar[EgressProxy | None] = ContextVar(
    'pydantic_ai.capabilities.egress._CURRENT_EGRESS_PROXY', default=None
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


EgressProxyParam: TypeAlias = EgressProxy | str | Literal[False] | None
"""A proxy argument of a surface that honors egress: a proxy, a proxy URL, `False` to opt out of the run's own,
or `None` to inherit it."""


def resolve_egress_proxy(proxy: EgressProxyParam) -> EgressProxy | None:
    """Return the proxy a call with `proxy` uses, or `None` when it should connect directly."""
    if proxy is False:
        return None
    if proxy is None:
        return current_egress_proxy()
    if isinstance(proxy, str):
        return EgressProxy(proxy)
    return proxy


@dataclass(init=False)
class Egress(AbstractCapability[AgentDepsT]):
    """Routes the run's outbound fetches and launched browsers through an egress proxy.

    What it covers: file downloads (`ImageUrl`, `DocumentUrl`, `AudioUrl`, `VideoUrl`), a local
    [`WebFetch`][pydantic_ai.capabilities.WebFetch] (`local=True`), and a launched browser. What it does not:
    provider-native web fetch and web search, which run on the model provider's servers, and local shell or
    sandbox workloads, which make their own connections. See [network egress](../egress.md) for every path.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import Egress

    agent = Agent('anthropic:claude-sonnet-4-6', capabilities=[Egress('http://smokescreen.internal:4750')])
    ```

    Coverage is the fetch surfaces' to honor: a covered surface sends the request to the proxy with the
    hostname it was written for, so nothing is resolved locally, and a refused or unreachable proxy is an
    error rather than a direct connection. Deciding which destinations are allowed belongs to the proxy.

    A fetch surface opts out with `proxy=False`, which is what an attached browser needs, since a browser
    already running elsewhere owns its own network configuration.
    """

    proxy: EgressProxy
    """The proxy every covered request goes through."""

    id: str | None = 'egress'
    """Fixed, so a later `Egress` replaces an earlier one whole; pass distinct ids to keep both."""

    def __init__(self, proxy: EgressProxy | str, *, id: str | None = 'egress') -> None:
        self.proxy = EgressProxy(proxy) if isinstance(proxy, str) else proxy
        self.proxy.validate()
        self.id = id

    @classmethod
    def from_spec(
        cls,
        proxy: str,
        *,
        headers: Mapping[str, str] | None = None,
        verify: str | bool = True,
        id: str | None = 'egress',
    ) -> Egress[Any]:
        """Construct the capability from the serializable parts of an [`EgressProxy`][pydantic_ai.capabilities.EgressProxy]."""
        return cls(EgressProxy(proxy, headers=headers, verify=verify), id=id)

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        # One egress route per run: the later configuration replaces the earlier one whole, so a header or a
        # credential stated only on the replaced one never carries over.
        return capabilities[-1]

    async def wrap_run(self, ctx: RunContext[AgentDepsT], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        """Route everything the run does through the proxy."""
        with set_current_egress_proxy(self.proxy):
            return await handler()

    async def wrap_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        handler: WrapModelRequestHandler,
    ) -> ModelResponse:
        """Route a model request's covered work through the proxy.

        A request runs as its own durable activity under Temporal, Prefect and DBOS, outside the workflow task
        whose context `wrap_run` set, so the proxy is bound here too.
        """
        with set_current_egress_proxy(self.proxy):
            return await handler(request_context)

    async def wrap_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        """Route a tool call's covered work through the proxy, for the same reason `wrap_model_request` does."""
        with set_current_egress_proxy(self.proxy):
            return await handler(args)
