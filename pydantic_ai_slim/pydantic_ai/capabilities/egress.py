"""Run-scoped network egress: the proxy an agent's outbound fetches and browsers go through."""

from __future__ import annotations

import ssl
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeAlias

from pydantic_ai._run_context import AgentDepsT

from .abstract import (
    AbstractCapability,
    WrapRunHandler,
)

if TYPE_CHECKING:
    from pydantic_ai.run import AgentRunResult
    from pydantic_ai.tools import RunContext

__all__ = (
    'Egress',
    'EgressProxy',
    'EgressProxyParam',
)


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

    Credentials in the URL (`http://user:pass@proxy:3128`) are sent to the proxy as Basic auth (or SOCKS5
    username/password auth). Both `socks5://` and `socks5h://` send the destination hostname to the proxy without
    local DNS resolution.
    """

    _: KW_ONLY

    headers: Mapping[str, str] | None = None
    """Extra headers sent to an `http://` or `https://` proxy on the proxy connection.

    A credential belongs here when the proxy expects a header rather than Basic auth. Because HTTP forward
    proxies forward non-`Proxy-Authorization` headers on plain `http://` requests to the origin, HTTP clients
    fail closed on plain `http://` destinations when custom headers are set; use `https://` destinations (which
    send custom headers only on the `CONNECT` handshake) or `Proxy-Authorization`.
    """

    verify: ssl.SSLContext | str | bool = True
    """TLS verification for a `https://` proxy connection: `True`, `False`, a CA bundle path, or an `ssl.SSLContext`.

    It covers the hop to the proxy only; destination TLS is the client's own `verify`, unchanged. Durable execution
    rejects an `ssl.SSLContext` because it cannot be serialized across workers; pass a CA bundle path or boolean
    `verify` instead.
    """

    def __post_init__(self) -> None:
        # Only normalized here, not validated: a spec builds this object from its fields, and a validation error that
        # is not a `ValidationError` would escape the schema checks. Every surface that takes one validates it.
        if self.headers is not None:
            object.__setattr__(self, 'headers', dict(self.headers))

    def __repr__(self) -> str:
        from urllib.parse import urlsplit, urlunsplit

        parts = urlsplit(self.url)
        if parts.password is not None:
            userinfo, _, host_port = parts.netloc.rpartition('@')
            user, _, _ = userinfo.partition(':')
            redacted_url = urlunsplit(parts._replace(netloc=f'{user}:***@{host_port}'))
        else:
            redacted_url = self.url
        redacted_headers = dict.fromkeys(self.headers, '***') if self.headers is not None else None
        return f'EgressProxy(url={redacted_url!r}, headers={redacted_headers!r}, verify={self.verify!r})'


EgressProxyParam: TypeAlias = EgressProxy | str | Literal[False] | None
"""A proxy argument of a surface that honors egress: an [`EgressProxy`][pydantic_ai.capabilities.EgressProxy], a proxy URL,
`False` to opt out of the run's own, or `None` to inherit it."""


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
    error rather than a direct connection. Deciding which destinations are allowed belongs to the proxy,
    while literal cloud-metadata IP addresses remain blocked client-side.

    A fetch surface opts out with `proxy=False`, which is what an attached browser needs, since a browser
    already running elsewhere owns its own network configuration.
    """

    _undeferrable_reason: ClassVar[str | None] = (
        "configures the run's network egress proxy, which applies for the whole run"
    )

    proxy: EgressProxy
    """The proxy every covered request goes through."""

    id: str | None = 'egress'
    """Capability identifier and durable proxy scope.

    A later `Egress` with the same `id` replaces an earlier one whole; distinct `id`s keep both instances, though
    only the last active `Egress` applies to a run. Under durable execution, `id` is also part of the non-secret
    proxy identity used for worker verification and Prefect cache keys, so runs sharing one proxy gateway URL under
    different credentials can set a distinct `id` per authorization scope.
    """

    def __init__(self, proxy: EgressProxy | str, *, id: str | None = 'egress') -> None:
        from pydantic_ai._egress import coerce_egress_proxy

        self.proxy = coerce_egress_proxy(proxy)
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
        from pydantic_ai._egress import set_current_egress_proxy

        with set_current_egress_proxy(self.proxy):
            return await handler()
