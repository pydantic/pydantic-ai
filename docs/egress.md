---
description: "Route a Pydantic AI agent's outbound fetches and launched browsers through one egress proxy, and see which outbound paths it covers."
---

# Network Egress

An agent that fetches URLs or drives a browser makes outbound connections on your behalf. In a network that needs
every connection to pass through a policy enforcement point, the [`Egress`][pydantic_ai.capabilities.Egress]
capability gives a run one proxy to send them through, such as [Smokescreen](https://github.com/stripe/smokescreen),
an HTTP proxy a platform team may already run.

```python {title="egress.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import Egress, WebFetch

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[Egress('http://smokescreen.internal:4750'), WebFetch(native=False, local=True)],
)
```

In proxy mode the request goes to the proxy with the hostname the URL named, so nothing is resolved on the machine
the agent runs on, a name that only resolves on the proxy's network works, and the proxy makes the destination
decision. A proxy that refuses the request, or cannot be reached at all, fails it: there is no direct fallback, and
`NO_PROXY` and the environment's proxy variables have no say.

`Egress` takes a proxy URL or an [`EgressProxy`][pydantic_ai.capabilities.EgressProxy]:

```python {title="egress_proxy.py"}
from pydantic_ai.capabilities import Egress, EgressProxy

egress = Egress(
    EgressProxy(
        'https://user:password@proxy.example.com:8443',
        headers={'X-Proxy-Token': 'internal'},
        verify='/etc/ssl/certs/proxy-ca.pem',
    )
)
```

[`EgressProxy`][pydantic_ai.capabilities.EgressProxy] fields:

- `url`: `http://`, `https://`, `socks5://` or `socks5h://`. Credentials in the URL are sent as Basic auth (or SOCKS5
  username/password auth), and both `socks5://` and `socks5h://` send the destination hostname to the proxy without
  local DNS resolution. For `httpx2`-backed HTTP fetches and clients, `socks5://` and `socks5h://` require `socksio`
  (`pip install "httpx2[socks]"`).
- `headers`: extra headers sent to an `http://` or `https://` proxy on the proxy connection only. When any header
  other than `Proxy-Authorization` is set, HTTP clients refuse plain `http://` destinations so custom proxy headers are
  never forwarded to an `http://` origin (`https://` destinations send them on the `CONNECT` handshake only).
- `verify`: TLS verification for a `https://` proxy connection, as `True`, `False`, a CA bundle path or an
  `ssl.SSLContext` (durable execution rejects `ssl.SSLContext`; pass `True`, `False` or a CA bundle path instead). It
  covers the hop to the proxy, not the destination.

A `socks5://` or `socks5h://` proxy takes no headers, and only a `https://` proxy takes `verify`: a proxied TLS hop is
the only place one applies. Passing either elsewhere raises
[`UserError`][pydantic_ai.exceptions.UserError] where the proxy is written.

## What is covered

| Outbound path | Routed by `Egress(proxy)`? | Notes |
| --- | --- | --- |
| File URL downloads (`ImageUrl`, `DocumentUrl`, `AudioUrl`, `VideoUrl`) | Yes | The hostname goes to the proxy, so `force_download='allow-local'` no longer decides anything. |
| [`WebFetch`][pydantic_ai.capabilities.WebFetch] with `native=False, local=True`, and [`web_fetch_tool()`][pydantic_ai.common_tools.web_fetch.web_fetch_tool] | Yes | `proxy=` sets one per tool; `None` inherits the run's. |
| Provider-native [`WebFetch`][pydantic_ai.capabilities.WebFetch], [`WebSearch`][pydantic_ai.capabilities.WebSearch] and [`ImageGeneration`][pydantic_ai.capabilities.ImageGeneration] | No | The provider fetches on its own servers, outside your network entirely. |
| Local search tools (`WebSearch(local=...)`, `duckduckgo_search_tool`, `tavily_search_tool`, `exa_search_tool`) and Harness HTTP API integrations (`ExaSearch`, `YouSearch`, `KeenableSearch`, `FirecrawlSearch`, `PydanticAIDocs`, `S3MediaStore`) | No | Built on third-party search SDKs or dedicated API clients; pass an `http_client` where the integration accepts one, or enforce proxy routing at the container/network boundary. |
| Launched [`PlaywrightBrowser`][pydantic_ai_harness.playwright.PlaywrightBrowser] and [`CDPBrowser`][pydantic_ai_harness.cdp_browser.CDPBrowser] | Yes | `http`, `https`, `ws` and `wss`, with QUIC, non-proxied WebRTC UDP and browser-side hostname resolution disabled (`auto_install_chromium=True` runs `playwright install` as a host subprocess outside `Egress`). |
| [`PlaywrightBrowser`][pydantic_ai_harness.playwright.PlaywrightBrowser] attached with `cdp_url`, and [`BrowserUse`][pydantic_ai_harness.browser_use.BrowserUse] | No | That browser is already running under its own network configuration, which is where to configure the proxy. |
| `httpx2`-backed model providers and HTTP [`MCPToolset`][pydantic_ai.mcp.MCPToolset] servers | Only explicitly | Pass `http_client=create_async_httpx2_client(proxy=...)` to the provider or to `MCP(local=MCPToolset(url, http_client=...))`; providers on other SDK transports (Bedrock, Groq, Cohere, GitHub, HuggingFace) configure proxies on their own SDK clients. |
| Pydantic AI's [version check](network-requests.md#the-version-check), and [Pax](harness/pax.md)'s update lookups to PyPI and GitHub | No | |
| [Realtime](realtime/overview.md) WebSockets, local [`Shell`](harness/shell.md), stdio MCP servers, [`IPythonCodeMode`](harness/ipython-code-mode.md), and remote or VM sandboxes | No | They make their own connections; use OS, container or sandbox network policy. |

`Egress` applies for the whole run (so it cannot use `defer_loading=True`) and restores the proxy inside
out-of-process durable execution units (such as Temporal activities) from the agent's construction-time capabilities.
On durable engines, attach `Egress` to the `Agent` at construction time rather than passing or resolving it per run;
`Egress.id` forms part of the non-secret durable proxy identity (used for worker verification and Prefect cache keys)
when runs share one proxy URL under different credentials.

!!! note
    Native tools run where the model provider runs them, so no local proxy sees their traffic. For a `WebFetch`
    whose every fetch must pass through the proxy, pass `native=False` with `local=True`: the native tool removes the
    local one on a model that supports it.

## What the proxy decides

With a proxy, the destination is its call. Pydantic AI still applies what it knows without looking anything up:

- The scheme has to be `http` or `https`, and a redirect is resolved per
  [RFC 3986](https://www.rfc-editor.org/rfc/rfc3986.html#section-5) and checked again on every hop.
- `blocked_domains` still applies, to the percent-decoded hostname the URL named. So does `allowed_domains` for downloads and `WebFetch`, where both lists are exact match, ignoring case, a trailing dot and IDNA spelling: `example.com` does not cover `www.example.com`. A launched browser also matches subdomains unless its `EgressPolicy` sets `include_subdomains=False`, and applies `allowed_domains` to the request kinds in its `allowlist_reach` and to WebSockets, so under the default a page's passive subresources (images, stylesheets, scripts, fonts, media) and sub-frame documents can reach other hosts through the proxy.
- Literal cloud-metadata IP addresses (`169.254.169.254`, `fd00:ec2::254`, `100.100.100.200`, and IPv6 transition forms) remain blocked client-side.
- Credentials are still stripped from a redirect that crosses origins, and HTTP clients refuse plain `http://`
  destinations when custom non-`Proxy-Authorization` `EgressProxy.headers` are set so proxy headers never reach an
  origin.
- The size limit from `max_bytes` still applies.

`allow_local`, and the browsers' `block_private_addresses`, no longer decide anything: an address check needs a
lookup, and in proxy mode there is none to make. Whether an internal address may be reached is part of the proxy's
own ACL, which is what lets an agent behind the proxy reach an internal dashboard while the same rule set refuses it
everywhere else.

!!! warning
    A proxy is only as good as its policy. Pydantic AI sends a covered request to it and does not second-guess what it
    allows: configure the destination rules there, and treat the client-side checks above as a floor rather than the
    boundary.

## Per-surface proxies

A fetch surface takes a `proxy=` of its own. `None` (the default) inherits the run's, an
[`EgressProxy`][pydantic_ai.capabilities.EgressProxy] or URL sets one for that surface, and `False` connects directly whatever the
run uses.

```python {title="egress_per_surface.py"}
from pydantic_ai.capabilities import WebFetch
from pydantic_ai.common_tools.web_fetch import web_fetch_tool

# Fetches through a second proxy, whatever the run uses.
via_second_proxy = WebFetch(native=False, local=True, proxy='http://proxy2.internal:3128')

# Connects directly, whatever the run uses.
direct = WebFetch(native=False, local=True, proxy=False)
direct_tool = web_fetch_tool(proxy=False)
```

A browser that is already running cannot be routed from Python, so `PlaywrightBrowser(cdp_url=...)` refuses a proxy:
pass `proxy=False` to attach it under `Egress`, or configure the proxy on the browser itself. A launched browser
reaches the proxy through a loopback SOCKS5 tunnel, because Chromium's own `--proxy-server` flags cannot carry a
credential, a custom header or a TLS setting, and it connects there or not at all.

!!! warning
    The loopback tunnels a launched browser uses to reach the proxy take no authentication. While the browser is
    running, any local process can send traffic through them under the upstream proxy's credentials, so don't run it
    behind a proxy on a host shared with untrusted users, or alongside a tool that reaches the host's loopback.

## Agent specs

`Egress` can be declared in an [agent spec](agent-spec.md), which carries the proxy URL and its serializable options:

```yaml {title="agent.yaml" test="skip"}
model: {{ anthropic:medium }}
capabilities:
  - Egress:
      proxy: https://proxy.example.com:8443
      headers:
        X-Proxy-Token: internal
```

`verify` (as `bool` or a CA bundle path) and `id` are also accepted, and `WebFetch`, `PlaywrightBrowser` and
`CDPBrowser` take `proxy` (a URL or `false`) in specs too. A pre-built `EgressProxy` or `ssl.SSLContext` is Python-only,
so a `headers` mapping is the way to give a spec a proxy header.
