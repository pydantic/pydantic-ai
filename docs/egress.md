---
description: "Route the URLs an agent run fetches through one egress proxy, and see which outbound paths it covers."
---

# Network Egress

An agent that fetches URLs, such as the file URLs on a message or the pages a local `WebFetch` reads, makes outbound
connections on your behalf. The [`Egress`][pydantic_ai.capabilities.Egress] capability sends those fetches through one
proxy, such as [Smokescreen](https://github.com/stripe/smokescreen), an HTTP proxy a platform team may already run. It
doesn't cover every connection a run makes: [What is covered](#what-is-covered) lists which paths go through it.

```python {title="egress.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import Egress, WebFetch

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[Egress('http://smokescreen.internal:4750'), WebFetch(native=False, local=True)],
)
```

Under `Egress` the request goes to the proxy with the hostname the URL named, so nothing is resolved on the machine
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
  local DNS resolution. A SOCKS5 proxy requires `socksio` (`pip install "httpx2[socks]"`).
- `headers`: extra headers sent to an `http://` or `https://` proxy on the proxy connection. When any header other
  than `Proxy-Authorization` is set, a request to a plain `http://` destination fails, because an HTTP proxy forwards
  such a header to the origin on that request. An `https://` destination sends them on the `CONNECT` handshake only.
  `Proxy-Authorization` is still sent on a forwarded `http://` request, for the proxy to consume.
- `verify`: TLS verification for a `https://` proxy connection, as `True`, `False`, a CA bundle path or an
  `ssl.SSLContext`. It covers the hop to the proxy, not the destination.

A `socks5://` or `socks5h://` proxy takes no headers, and only a `https://` proxy takes `verify`: a proxied TLS hop is
the only place one applies. Passing either elsewhere raises
[`UserError`][pydantic_ai.exceptions.UserError] where the proxy is written.

## What is covered

`Egress` covers the downloads and local `WebFetch` fetches of the run it is attached to, and of the runs the framework
builds for it: a sub-agent the model creates, a disk-defined or built-in sub-agent (such as
[`Researcher`][pydantic_ai_harness.researcher.Researcher]'s default delegate), a delegation to the running agent itself,
an [`Advisor`][pydantic_ai_harness.advisor.Advisor] consult, and the agents that capabilities such as
[`FileUnderstanding`][pydantic_ai.capabilities.FileUnderstanding] or a judge run on the run's behalf. Their fetches go
through the run's proxy too, whichever model they run on. A child's own `Egress` may name the same proxy; a different
one raises [`UserError`][pydantic_ai.exceptions.UserError]. An agent your application supplies, as a
[`SubAgent`][pydantic_ai_harness.sub_agents.SubAgent], a judge's `agent=`, or one a tool runs, is yours to configure:
it has its own `Network` and connects directly unless it also has `Egress`. A delegation to a
[`RemoteSubAgent`][pydantic_ai_harness.sub_agents.RemoteSubAgent] raises
[`UserError`][pydantic_ai.exceptions.UserError] under `Egress`: its worker runs its own agent in another process,
outside the run's proxy.

It covers the traffic the model initiates, or the user does through a URL the run is given, such as an image URL on a
message. A request your application's own code makes does not go through it, such as a tool that calls an API with its
own HTTP client or a model provider's SDK client, except a call to [`safe_download`][pydantic_ai.models.safe_download]
made inside the run, which is covered like the downloads above.

[`Agent.override(capabilities=...)`][pydantic_ai.agent.Agent.override] replaces the agent's capabilities, `Egress`
included: list `Egress` in the override to keep the route. An `Egress` passed to a run may repeat the agent's proxy;
one that names a different proxy raises [`UserError`][pydantic_ai.exceptions.UserError] instead of replacing it.

Every run has a [`RunContext.network`][pydantic_ai.tools.RunContext.network], a [`Network`][pydantic_ai.network.Network]
that says where its requests go. `Egress` sets the proxy on it, and the paths below read it.

| Outbound path | Routed by `Egress`? | Notes |
| --- | --- | --- |
| File URL downloads (`ImageUrl`, `DocumentUrl`, `AudioUrl`, `VideoUrl`) and [`safe_download`][pydantic_ai.models.safe_download] | Yes | The hostname goes to the proxy, so `force_download='allow-local'` no longer decides anything. |
| [`WebFetch`][pydantic_ai.capabilities.WebFetch] with `native=False, local=True`, and [`web_fetch_tool()`][pydantic_ai.common_tools.web_fetch.web_fetch_tool] | Yes | Within a run under `Egress`. |
| Provider-native [`WebFetch`][pydantic_ai.capabilities.WebFetch], [`WebSearch`][pydantic_ai.capabilities.WebSearch] and [`ImageGeneration`][pydantic_ai.capabilities.ImageGeneration] | No | The provider fetches on its own servers, outside your network entirely. |
| Local search tools (`WebSearch(local=...)`, `duckduckgo_search_tool`, `tavily_search_tool`, `exa_search_tool`) and Harness HTTP API integrations (`ExaSearch`, `YouSearch`, `KeenableSearch`, `FirecrawlSearch`, `PydanticAIDocs`, `S3MediaStore`) | No | Built on third-party search SDKs or dedicated API clients; pass an `http_client` where the integration accepts one, or enforce proxy routing at the container or network boundary. |
| [`PlaywrightBrowser`][pydantic_ai_harness.playwright.PlaywrightBrowser], [`CDPBrowser`][pydantic_ai_harness.cdp_browser.CDPBrowser] and [`BrowserUse`][pydantic_ai_harness.browser_use.BrowserUse] | No | Raise [`UserError`][pydantic_ai.exceptions.UserError] under `Egress`: at the start of the run, when per-run configuration is resolved, and when their tools are listed, so a toolset passed to the agent directly, or a deferred capability, is refused too. A deferred `CDPBrowser`, or a deferred `BrowserUse` with per-run callable options, raises `UserError` when the model loads it, before its callables run or any browser starts. |
| Model providers and HTTP [`MCPToolset`][pydantic_ai.mcp.MCPToolset] servers | No | Each connects to the endpoint its configuration names. For an MCP server, that configuration can come from code, an [agent spec](agent-spec.md) or a [`load_mcp_toolsets()`][pydantic_ai.mcp.load_mcp_toolsets] file, so load those only from a source you trust. |
| Pydantic AI's [version check](network-requests.md#the-version-check), and [Pax](harness/pax.md)'s update lookups to PyPI and GitHub | No | |
| [Realtime](realtime/overview.md) WebSockets, local [`Shell`](harness/shell.md), stdio MCP servers, [`IPythonCodeMode`](harness/ipython-code-mode.md), and remote or VM sandboxes | No | They make their own connections; use OS, container or sandbox network policy. |

!!! note
    Native tools run where the model provider runs them, so no local proxy sees their traffic. For a `WebFetch`
    whose every fetch must pass through the proxy, pass `native=False` with `local=True`: the native tool removes the
    local one on a model that supports it.

## What the proxy decides

With a proxy, the destination is its call. Pydantic AI still applies what it knows without looking anything up:

- The scheme has to be `http` or `https`, and a redirect is resolved per
  [RFC 3986](https://www.rfc-editor.org/rfc/rfc3986.html#section-5) and checked again on every hop.
- `blocked_domains` and `allowed_domains` still apply, exact match, ignoring case, a trailing dot and IDNA spelling as
  browsers encode it: `example.com` does not cover `www.example.com`. A `blocked_domains` entry for an IP address
  matches every spelling of it, such as `127.1` or `[::ffff:127.0.0.1]` for `127.0.0.1`.
- Literal cloud-metadata IP addresses (`169.254.169.254`, `fd00:ec2::254`, `100.100.100.200`, and IPv6 transition forms)
  remain blocked here.
- A host that is not a canonical IP literal may hold only letters, digits, `-`, `.` and `_`, and may not be all numbers: a percent-encoded name, a space, a backslash, or `2852039166` for an IPv4 address is refused. The proxy would read the host as written, which the checks above cannot follow.
- Credentials are still stripped from a redirect that crosses origins.
- For an `http://` destination, the proxy reads the whole request, including the headers you pass to `safe_download`
  or return from `per_request_headers`. Send credentials only to `https://` destinations, where the proxy sees only
  the `CONNECT` request unless it intercepts TLS with a CA the application trusts. A `Proxy-Authorization` header
  among them raises [`UserError`][pydantic_ai.exceptions.UserError]: set the proxy's credential on
  [`EgressProxy`][pydantic_ai.capabilities.EgressProxy].
- The size limit from `max_bytes` still applies.

`allow_local` no longer decides anything: private IP literals and names alike are left to the proxy, which is what
lets an agent behind it reach an internal dashboard while the same rule set refuses it everywhere else.

!!! warning
    A proxy is only as good as its policy. Pydantic AI sends a covered request to it and does not second-guess what it
    allows: configure the destination rules there, and treat the checks above as a floor rather than the boundary.

## Durable execution

`Egress` applies to the whole run, so it cannot use `defer_loading=True`. A durable execution unit that runs outside the
run, such as a Temporal activity, rebuilds the run's `Network` from the capabilities the agent was built with. Attach
`Egress` to the `Agent` at construction time rather than passing it to a run. The unit compares a digest of the proxy it
rebuilt with the run's: the URL (path included), the password, every header name and value, and the TLS verification.
A unit whose agent has no `Egress`, or a different proxy, raises [`UserError`][pydantic_ai.exceptions.UserError] rather
than fetching directly, through another proxy, or with the worker's credentials. The digest is a slow, salted hash, so
it does not reveal a strong secret, but a guessable one could be tried offline. A CA bundle is compared by path, not by
contents. An `ssl.SSLContext` cannot be compared across processes, so durable execution refuses a proxy that uses one:
pass `True`, `False` or a CA bundle path.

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

`verify` (as `bool` or a CA bundle path) and `id` are also accepted. A pre-built `EgressProxy` or `ssl.SSLContext` is
Python-only, so a `headers` mapping is the way to give a spec a proxy header.
