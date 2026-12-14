"""The network routes of an agent run: [`Network`][pydantic_ai.network.Network] and the proxy it carries."""

from __future__ import annotations

import ssl
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass
from urllib.parse import urlsplit, urlunsplit

__all__ = ('EgressProxy', 'Network')


@dataclass(frozen=True)
class EgressProxy:
    """An outbound proxy that enforces network egress policy for everything routed through it.

    Pydantic AI sends a covered request to this proxy and lets the proxy decide where it may go. The proxy sees
    the hostname the request was written for, so a name that only resolves on the proxy's network works, and a
    name the proxy's ACL refuses never reaches its destination.

    Pass one to [`Egress`][pydantic_ai.capabilities.Egress] to route a run's fetches through it.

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
    proxies forward non-`Proxy-Authorization` headers on plain `http://` requests to the origin, a request to a
    plain `http://` destination fails closed when custom headers are set; use `https://` destinations, which
    send custom headers only on the `CONNECT` handshake, or `Proxy-Authorization`.
    """

    verify: ssl.SSLContext | str | bool = True
    """TLS verification for a `https://` proxy connection: `True`, `False`, a CA bundle path, or an `ssl.SSLContext`.

    It covers the hop to the proxy only; destination TLS is unchanged.
    """

    def __post_init__(self) -> None:
        # Only normalized here, not validated: a spec builds this object from its fields, and a validation error that
        # is not a `ValidationError` would escape the schema checks. Every surface that takes one validates it.
        if self.headers is not None:
            object.__setattr__(self, 'headers', dict(self.headers))

    def __repr__(self) -> str:
        # Imported here: `_utils` is not yet importable while `RunContext` imports this module.
        from ._utils import redact_url

        # Without its user info and with every query value replaced; the user info is marked as there.
        parts = urlsplit(redact_url(self.url))
        if '@' in urlsplit(self.url).netloc:
            parts = parts._replace(netloc=f'***@{parts.netloc}')
        redacted_url = urlunsplit(parts)
        redacted_headers = dict.fromkeys(self.headers, '***') if self.headers is not None else None
        return f'EgressProxy(url={redacted_url!r}, headers={redacted_headers!r}, verify={self.verify!r})'


@dataclass(frozen=True)
class Network:
    """Where the requests a run makes go: the run's `ctx.network`.

    Without a capability that configures it, a run's `Network` is the default one, which changes nothing: every
    request goes where it would go without it. [`Egress`][pydantic_ai.capabilities.Egress] derives one that
    sends the run's fetches through a proxy.

    Egress covers the traffic the model initiates, or the user does through a URL the run is given, such as a file
    URL on a message: the downloads of file URLs, and the fetches of a local
    [`WebFetch`][pydantic_ai.capabilities.WebFetch]. A request your application's own code makes does not go
    through it.
    """

    proxy: EgressProxy | None = None
    """The proxy the run's fetches go through, or `None` to connect directly."""
