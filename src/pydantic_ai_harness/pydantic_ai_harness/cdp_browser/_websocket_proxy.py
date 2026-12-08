"""A loopback SOCKS5 proxy that applies the egress policy to every WebSocket Chrome opens.

CDP `Fetch` does not pause a WebSocket handshake, and Chrome has no command that does, so the guard sits on the
connection. Chrome's proxy rules send `ws` and `wss` to their `socks` entry while `http` and `https` go elsewhere,
and `<-loopback>` removes its implicit exemption for loopback and link-local hosts. Chrome has no fallback to a
direct connection, so a socket the proxy does not relay fails. `scripts/cdp_browser_smoke.py` checks this on a real
Chrome.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from dataclasses import replace

from pydantic_ai.capabilities.egress import EgressProxy
from pydantic_ai_harness._browser_egress import EgressPolicy, EgressRequest, resolve_host, url_host
from pydantic_ai_harness._egress_tunnel import Connection, open_via_egress_proxy, proxied_egress_policy, socks5_relay

__all__ = ['open_destination', 'proxy_args', 'websocket_proxy']


def proxy_args(port: int) -> list[str]:
    """The Chrome flags that send every WebSocket, and nothing else, through the proxy on `port`."""
    return [
        f'--proxy-server=http=direct://;https=direct://;socks=socks5://127.0.0.1:{port}',
        '--proxy-bypass-list=<-loopback>',
    ]


@asynccontextmanager
async def websocket_proxy(policy: EgressPolicy, upstream_proxy: EgressProxy | None = None) -> AsyncGenerator[int]:
    """Serve the proxy on a loopback port for the lifetime of the block, and yield the port.

    With an `upstream_proxy`, an allowed socket is dialed through it instead of directly, and the policy's address
    rules are left to the proxy: it resolves the name, and a lookup here would only decide on an address the proxy
    may never use.
    """

    async def dial(host: str, port: int) -> Connection | None:
        return await open_destination(policy, host, port, upstream_proxy)

    async with socks5_relay(dial, name='cdp-websocket-relay') as port:
        yield port


async def open_destination(
    policy: EgressPolicy, host: str, port: int, upstream_proxy: EgressProxy | None = None
) -> Connection | None:
    """Connect to `host` if the policy allows it, or return `None`.

    A socket is asked about as `data`, the kind `fetch` is. The lookup is made here rather than in `refusal_reason` so
    the connection goes to the addresses the policy checked. A host that holds a NUL or does not parse back to itself
    cannot be classified, so it is refused. Through an `upstream_proxy` there is no lookup and no address rule: the
    proxy receives the hostname, and its own ACL decides.
    """
    if '\0' in host:
        return None
    authority = f'[{host}]' if ':' in host else host
    request = EgressRequest(url=f'ws://{authority}:{port}/', kind='data', resource_type='websocket', top_level=False)
    parsed = url_host(request.url)
    if parsed is None or parsed != host.lower():
        return None
    if upstream_proxy is not None:
        if proxied_egress_policy(policy).refuse(request) is not None:
            return None
        try:
            return await open_via_egress_proxy(upstream_proxy, parsed, port)
        except OSError:
            return None
    needs_lookup = policy.needs_resolution(request)
    addresses = await resolve_host(parsed) if needs_lookup else None
    checked = replace(request, resolved_addresses=addresses or (), resolution_failed=needs_lookup and addresses is None)
    if policy.refuse(checked) is not None or (needs_lookup and not addresses):
        return None
    targets = addresses or (parsed,)
    for address in targets[:-1]:
        with suppress(OSError):
            return await asyncio.open_connection(address, port)
    return await asyncio.open_connection(targets[-1], port)
