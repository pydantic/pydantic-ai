---
title: Playwright Browser
description: "Give a Pydantic AI agent a real Chromium browser through Playwright to navigate, click, type, read, run JavaScript, and screenshot dynamic or logged-in pages."
---

# Playwright Browser

`PlaywrightBrowser` gives an agent a real, stateful Chromium browser via async
[Playwright](https://playwright.dev/python/): navigate, click, type, scroll,
move through history, extract page text, run JavaScript, and screenshot.

Reach for it when the lighter web tools fall short. A web search tool answers a
research question without loading a page, and a web-fetch tool handles a known
static URL. This capability covers what neither can reach: pages behind login or session cookies,
JavaScript-rendered SPAs, and interactive multi-step flows.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/playwright/)

!!! note "Which browser capability?"
    This page covers driving the browser from the host model: typed,
    deterministic actions, one tool call at a time. To hand an open-ended goal
    to an autonomous agent that drives the browser for you, see
    [Browser Use](browser-use.md). For one raw Chrome DevTools Protocol tool
    that code calls in loops, see [CDP Browser](cdp-browser.md). Give an agent
    one of them: each capability runs its own browser, so a session opened by
    one is not visible to the others.

```mermaid
flowchart TB
    accTitle: Playwright Browser: the model drives a real browser
    accDescr: The model calls PlaywrightBrowser tools (navigate, snapshot, click and 15 more), one call per action, for page text or screenshot. They run Chromium from the first call to run end. An egress guard passes every request to allowed sites, except navigation and data requests to other domains (allowed_domains) and loopback, private and metadata addresses (block_private_addresses).
    model(["model"])
    browser["PlaywrightBrowser()<br/>navigate, snapshot, click<br/>and 15 more tools"]:::capability
    chromium["Chromium<br/>starts on the first call,<br/>closes or disconnects<br/>at run end"]:::external
    guard["egress guard"]:::capability
    web["allowed sites<br/>on the web"]:::external
    offlist["navigation and<br/>data requests<br/>to other domains"]:::blocked
    private["loopback, private<br/>and metadata<br/>addresses"]:::blocked
    model <-->|"one tool call per action,<br/>page text or screenshot"| browser
    browser <--> chromium
    chromium -->|"every request"| guard
    guard --> web
    guard -.-x|"allowed_domains"| offlist
    guard -.-x|"block_private_addresses"| private
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Installation

The `playwright` extra pulls in Playwright, and Chromium is a separate binary
download:

```bash
pip/uv-add "pydantic-ai-harness[playwright]"
```

```bash
py-cli playwright install chromium
```

If the Chromium binary is missing at runtime, the browser tool returns the
`playwright install chromium` hint as its result rather than ending the run, so
an agent that can run a shell can install the browser and carry on; the failure
is not remembered, so the next call launches. The process also gets a
`BrowserUnavailableWarning`, since a developer watching a terminal sees neither
the tool result nor the trace. Set `auto_install_chromium=True` to fetch the
binary automatically on the first miss instead.

## Usage

```python
from pydantic_ai import Agent
from pydantic_ai_harness.playwright import PlaywrightBrowser

agent = Agent('{{ anthropic:medium }}', capabilities=[PlaywrightBrowser()])
result = await agent.run('Open https://example.com and tell me the page title.')
```

`PlaywrightBrowser` is a [capability](../capabilities/overview.md): it registers the
browser toolset, injects short when-to-use guidance into the system prompt, and
manages the Chromium lifecycle for the run.

## Tools

| Tool | Signature | Returns |
|---|---|---|
| `navigate` | `(url, timeout_ms=None)` | page URL, title, and visible text (truncated) |
| `snapshot` | `(timeout_ms=None)` | the accessibility tree with `aria-ref` handles (truncated) |
| `click` | `(selector, timeout_ms=None)` | page text after the click; `selector` is a CSS selector, an `aria-ref=` handle, or `'x,y'` pixel coordinates |
| `type_text` | `(selector, text, sequential=False, timeout_ms=None)` | page text after typing (replaces the field value, does not submit); `sequential=True` sends real key presses |
| `press_key` | `(key, selector=None, timeout_ms=None)` | page text after the key press; `key` is a Playwright key name (`Enter`, `Escape`, `Tab`, `Control+a`) |
| `select_option` | `(selector, values, timeout_ms=None)` | page text after choosing options in a `<select>` |
| `hover` | `(selector, timeout_ms=None)` | page text after hovering, revealing hover-only menus |
| `wait_for` | `(selector=None, text=None, gone=False, timeout_ms=None)` | page text once the element or text appears in the page or any frame (or, with `gone=True`, once it is gone); pass exactly one of `selector`/`text` |
| `screenshot` | `(full_page=False, timeout_ms=None)` | a note with the page URL, plus the PNG as image content |
| `get_text` | `(selector=None, timeout_ms=None)` | the element's text, or the full page's visible text |
| `scroll` | `(direction, x=None, y=None, timeout_ms=None)` | where the page now sits, and its text; `direction` is up/down/left/right (one screenful) or top/bottom |
| `go_back` | `(timeout_ms=None)` | the previous page's text |
| `go_forward` | `(timeout_ms=None)` | the next page's text |
| `execute_js` | `(script, timeout_ms=None)` | the JavaScript result (string as-is, objects as JSON, `null` as `undefined`) |
| `console_messages` | `(errors_only=False)` | console output and uncaught script errors, oldest first |
| `tabs` | `(action='list', index=None)` | the open tabs, or a confirmation plus the active tab's text; `action` is `list`/`select`/`close`/`new` |
| `handle_next_dialog` | `(accept, prompt_text=None)` | a confirmation of how the next `alert`/`confirm`/`prompt` will be answered |
| `network_requests` | `(url_contains=None, errors_only=False)` | requests the page made with their status, including ones the egress policy refused |

State-changing tools (`navigate`, `click`, `type_text`, `press_key`,
`select_option`, `hover`, `scroll`, `go_back`, `go_forward`, `execute_js`,
`tabs`, `handle_next_dialog`) are
[sequential](../tools-advanced.md#parallel-tool-calls-concurrency), so batched
calls run in emitted order. Read-only tools (`snapshot`, `get_text`,
`screenshot`, `wait_for`, `console_messages`, `network_requests`) stay
concurrent.

Every page action accepts an optional `timeout_ms` to override both defaults for
that one call. An override has to be greater than 0: `0` disables the deadline
entirely, which stays available as a capability default but not as an argument
the model picks.

A deadline bounds the whole tool call, not each Playwright call inside it. One
`navigate` waits on a goto, a load state, a title, a body read and possibly a
screenshot; each stage gets what is left of the budget rather than the whole
number again, so `timeout_ms` is the longest the call can take.

Two defaults rather than one, because the two failures differ. An action that
misses (`click`, `get_text`, `wait_for`) is normally a selector matching nothing,
and `action_timeout_ms` (5s) turns that into a fast, readable failure instead of
a wait long enough to read as a hung agent. A page load legitimately takes
longer, so navigation, load settling, and starting or attaching to the browser
use `navigation_timeout_ms` (60s).

`snapshot` returns the page's accessibility tree, the low-cost structured way for
the model to read the page and obtain `aria-ref=eN` handles. Targeting an element
by its `aria-ref=` handle (passed to `click` or `type_text`) is more reliable than
a model-authored CSS selector. The snapshot includes iframe content (see
[Embedded content](#embedded-content-iframes)). Reach for `screenshot` only when
a visual check is needed (charts, layout).

`type_text` fills a field but does not submit it; `press_key('Enter')` does. A
native `<select>` does not open as page content, so `select_option` operates it
rather than `click`. `type_text` sets the value in one step and dispatches no key
events, which is faster and enough for an ordinary form; pass `sequential=True`
for a field that reacts to each keystroke: autocomplete and type-ahead widgets,
masked or formatted inputs, and editors that ignore a value set directly.

`wait_for` waits for content to arrive; `wait_for(gone=True)` waits for it to go
away, which is how a spinner or an overlay is waited out when what replaces it is
not known in advance.

Every tool acts on the active tab. A `target="_blank"` link, a sign-in popup or a
payment step opens a second one, which stays open rather than being closed:
`tabs('list')` shows what is open and `tabs('select', index)` moves there. A
session keeps up to eight tabs: past that, a tab the page opens is closed and
recorded, while `tabs('new')` is refused and asks the model to close one first.
A page dialog (`alert`, `confirm`, `prompt`) blocks the page until it is
answered, and is dismissed unless `handle_next_dialog(accept=True)` was called
before the action that opened it; that call covers one dialog, not the rest of
the run. A `beforeunload` dialog is accepted automatically so the navigation
that raised it goes through, and does not consume the `handle_next_dialog`
decision.

`screenshot` (and the optional `screenshot_on_navigate` attachment) return the
image as [`BinaryContent`][pydantic_ai.messages.BinaryContent]
rather than a base64 string, so vision models see the image natively instead of
a wall of base64 in the text context. A capture over 5 MB (typically a full-page
screenshot of a long page) is returned as a bounded error instead of image
content, because model providers reject oversized images and the failure would
otherwise abort the run; capture the viewport or scroll and capture sections
instead.

Browser tool failures (a timeout, a selector that matches no element, a
navigation error, or a browser that closed mid-run) are returned to the model
as error strings it can act on (retry, try another selector, navigate again),
not raised to abort the agent run.

## Options

| Option | Default | Purpose |
|---|---|---|
| `headless` | `True` | Run Chromium without a visible window (suits servers and CI). |
| `allowed_domains` | `None` | Egress allowlist (or a function of the run context returning one) for navigation and data requests; `None` allows every public host (see [Egress](#egress-and-ssrf)). |
| `policy` | `None` | Full `EgressPolicy` (or a function of the run context returning one), for rules the two shorthands cannot express. Mutually exclusive with them. |
| `block_private_addresses` | `True` | Refuse private, loopback, link-local and other reserved addresses, whether written as an IP or reached through a hostname that resolves to one (see [Egress](#egress-and-ssrf)). |
| `screenshot_on_navigate` | `False` | Attach a screenshot to every `navigate` result. |
| `max_content_tokens` | `4000` | Approximate token budget for every textual tool result. |
| `action_timeout_ms` | `5000` | Default deadline for element actions (click, type, read, wait). `0` disables it. |
| `navigation_timeout_ms` | `60000` | Default deadline for navigation and load settling, and for starting or attaching to the browser. `0` disables it. |
| `chromium_sandbox` | `True` | Run the launched Chromium with its renderer sandbox. Turn it off only where the sandbox cannot start (a container without the kernel privileges it needs). Ignored when attaching over CDP (`cdp_url`). |
| `auto_install_chromium` | `False` | Fetch Chromium automatically when the binary is missing. |
| `storage_state` | `None` | Playwright storage state (cookies + localStorage), or a function of the run context returning one (or `None`), loaded at launch; see [Authenticated sites](#authenticated-sites). |
| `cdp_url` | `None` | Attach to a Chromium already running at this CDP endpoint, or at the one a function of the run context returns, instead of launching one; see [Attaching to a running browser](#attaching-to-a-running-browser). |
| `cdp_context` | `'new'` | Choose `'new'` for an isolated context or `'default'` for the default context's sign-ins and tabs. Only `'default'` requires a CDP endpoint and excludes `storage_state`. |

## Two of them

`PlaywrightBrowser` declares the default `id` `'playwright_browser'`. The `id` keys the capability's instructions, so they
can be addressed, and lets `defer_loading=True` work without one. Two `PlaywrightBrowser`s on one agent that
share it are one browser stated twice: they become one when they agree, and the agent raises a
`UserError` when it's built if they differ. Merging them instead could widen the egress one of them was given. To keep two, give each its own `id` and wrap them
in [PrefixTools](../capabilities/prefix-tools.md), since both register the same browser tools.

With `defer_loading=True`, a browser the model loads mid-run is closed when it's unloaded, or at run end, and loading
it again starts a new session. One loaded in an earlier run, and so in the history from the start of this one, stays
open until run end even if it's unloaded, and loading it again resumes the same session.

## Authenticated sites

Pass `storage_state` to start the browser already logged in. It is a Playwright
[storage state](https://playwright.dev/python/docs/auth) object (cookies plus
localStorage), loaded into the browser context at launch, so the first
navigation is already authenticated.

Capture it once, in your own code, by logging in with a visible browser:

```python
from playwright.async_api import async_playwright


async def capture_state() -> object:
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=False)
        context = await browser.new_context()
        page = await context.new_page()
        await page.goto('https://example.com/login')
        # Log in by hand in the window that opened. The capture waits for a page
        # only a signed-in session reaches, so it runs after the login rather than
        # racing it; the deadline is long because a person is typing.
        await page.wait_for_url('https://example.com/account', timeout=300_000)
        state = await context.storage_state()
        await browser.close()
        return state
```

`playwright codegen https://example.com --save-storage=auth.json` writes the same
structure to a file, which you load with `json.loads(Path('auth.json').read_text())`.
Either way, hand the object to the capability:

```python
from pydantic_ai import Agent
from pydantic_ai_harness.playwright import PlaywrightBrowser

state = ...  # captured above

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[
        PlaywrightBrowser(storage_state=state, allowed_domains=['example.com']),
    ],
)
```

The option takes an object rather than a path because agents commonly run in
shared environments where the local filesystem is not somewhere to put anything
durable: where the state lives is your decision, not the capability's. For the
same reason `PlaywrightBrowser.from_spec` does not accept `storage_state`:
a spec would carry the cookies into whatever stores it. Set it on the
constructed capability instead.

The capability runs headless by default and does not drive the login flow
itself: you capture the state out of band. The usual pattern is to log in once
with a visible browser, then reuse the state for headless runs.

Treat the state as credential material: it can impersonate the account. Keep it
out of source control and out of logs, store it with restrictive permissions if
you do persist it, and discard it when the session expires. This mirrors
Playwright's own [auth-guide](https://playwright.dev/python/docs/auth) warning.
Prefer a minimal-scope state (log in to only the target site when capturing it)
over reusing a full browser profile.

## Attaching to a running browser

Set `cdp_url` to connect to a Chromium that is already running at a
[Chrome DevTools Protocol](https://playwright.dev/python/docs/api/class-browsertype#browser-type-connect-over-cdp)
endpoint instead of launching one:

```python
from pydantic_ai import Agent
from pydantic_ai_harness.playwright import PlaywrightBrowser

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[PlaywrightBrowser(cdp_url='http://localhost:9222')],
)
```

No local Chromium binary is involved, so the install hint and
`auto_install_chromium` do not apply. This is what managed-browser providers and
benchmark harnesses expect: they start a browser and hand you its endpoint.

By default (`cdp_context='new'`), each run creates an isolated context with its
own `storage_state` and egress guards. Use a browser dedicated to the agent;
CDP endpoints can contain authentication tokens and must be kept secret.

### Reusing the default context

Set `cdp_context='default'` to reuse the browser's sign-ins, tabs, and in-memory
state. Pydantic AI selects the first page or opens one if none exists. A missing
default context, or one with more than eight tabs, returns a tool error, and
this mode cannot be combined with `storage_state`.

This is the higher-risk mode: the agent can act as every account signed in to
that browser, and one prompt injection reaches all of them. Attach it to a
profile dedicated to the agent, never your everyday browser, and set
`allowed_domains` when the agent reads pages you do not control.

Existing tab and frame URLs must pass the egress policy before the session uses
them. On refusal, Pydantic AI leaves the tab untouched; close or navigate the
blocked tab in the provider browser and retry. Only `http(s)` pages,
`about:blank`, and Chromium error pages are adopted. Non-web tabs (such as
`chrome://`, extension pages, `file:`, `data:`, or `blob:`) and tabs with
non-web frames other than inline `srcdoc`, `data:`, or `blob:` subframes are
ignored and do not count toward the eight-tab limit; if an adopted tab moves to
one while attached, the session stops using it and returns a tool error.

Extensions such as password managers inject UI as a non-web frame, so use a
profile whose extensions do not. A frame injected mid-call (such as an autofill
menu) can still appear in that call's `snapshot` or `screenshot_on_navigate`,
but in the default CDP context tools skip it: page text, `wait_for`, and
`network_requests` leave it out, and while a tab holds it, that tab's console
messages, page errors, and dialogs are omitted from `console_messages` and its
`alert`, `confirm`, and `prompt` dialogs are dismissed. Frame-switching
selectors (`internal:control`) are refused in this mode, and an `aria-ref`
selector must be the bare handle `snapshot` issues. The next call drops the tab.

While attached, the session refuses new service-worker registrations and leaves
download and emulation settings unchanged. Playwright routes service-worker
requests through the request guards, including pre-attachment workers, unless
`PLAYWRIGHT_DISABLE_SERVICE_WORKER_NETWORK` is set. Pre-attachment connections
bypass the request guards, as does a WebSocket opened through a constructor
reference saved before attachment. Pre-attachment pages can also register
service workers and keep page APIs removed under an enforced policy (see
[Egress and SSRF](#egress-and-ssrf)) until they navigate.

### Provisioning a browser per run

Pass a function of the run context, sync or async, as `cdp_url` to create or
resume a provider browser for each run, for example one per user:

```python
from dataclasses import dataclass, field

from pydantic_ai import Agent, RunContext
from pydantic_ai_harness.playwright import PlaywrightBrowser


@dataclass
class Deps:
    user_id: str
    browser_ids: list[str] = field(default_factory=list[str])


async def browser_for_user(ctx: RunContext[Deps]) -> str:
    # Create or resume the provider's browser for this user's profile here.
    browser_id = f'browser-{ctx.deps.user_id}'
    ctx.deps.browser_ids.append(browser_id)
    return f'wss://browsers.example.com/{browser_id}'


agent = Agent(
    '{{ anthropic:medium }}',
    deps_type=Deps,
    capabilities=[PlaywrightBrowser(cdp_url=browser_for_user, cdp_context='default')],
)


async def main():
    deps = Deps(user_id='alice')
    try:
        await agent.run('Check my open orders.', deps=deps)
    finally:
        for browser_id in deps.browser_ids:
            print(f'Delete or sleep {browser_id} here.')
```

The first browser tool call of a run calls the function, and its endpoint is
reused for the rest of that run, including connection retries; a run without
browser calls never calls it. `navigation_timeout_ms` bounds an async call: one
that times out is a tool error, and the next browser call tries again. An
exception the function raises ends the run. At run end the capability only
disconnects, so record what the function created on the run's deps as soon as
the provider returns it, and delete or sleep it once `agent.run` returns, as
above. A spec cannot carry a function, so `from_spec` takes only an endpoint
string.

### Multi-tenant per-run configuration

`storage_state` accepts a sync or async function of `RunContext[Deps]`, and
`allowed_domains` and `policy` accept a sync function of `RunContext[Deps]`,
so one shared `Agent` can serve concurrent tenants with isolated browsers,
cookies, and egress rules:

```python {run_agent="agent"}
from dataclasses import dataclass

from playwright.async_api import StorageState

from pydantic_ai import Agent, RunContext
from pydantic_ai_harness.playwright import PlaywrightBrowser


@dataclass
class TenantDeps:
    tenant_id: str
    cdp_url: str
    cookies: StorageState | None
    allowed_domains: list[str]


async def tenant_cdp_url(ctx: RunContext[TenantDeps]) -> str:
    return ctx.deps.cdp_url


async def tenant_storage_state(ctx: RunContext[TenantDeps]) -> StorageState | None:
    return ctx.deps.cookies


def tenant_domains(ctx: RunContext[TenantDeps]) -> list[str]:
    return ctx.deps.allowed_domains


agent = Agent(
    '{{ anthropic:medium }}',
    deps_type=TenantDeps,
    capabilities=[
        PlaywrightBrowser(
            cdp_url=tenant_cdp_url,
            storage_state=tenant_storage_state,
            allowed_domains=tenant_domains,
        ),
    ],
)
```

For rules beyond an allowlist, pass `policy=lambda ctx: EgressPolicy(...)`
instead of `allowed_domains`. `allowed_domains` and `policy` are sync-only and
resolve once per run in `for_run` from `ctx.deps` (with no I/O) so the
capability's system instructions reflect the run's actual egress policy upfront
(they also run when `defer_loading=True`). Values returned by `allowed_domains`
and `policy` appear in the model instructions, so they must come from
application-controlled data. `cdp_url` and `storage_state` resolve lazily on
the first browser tool call of a run under the session's launch lock
(`navigation_timeout_ms` bounds async calls; make `cdp_url` or `storage_state`
async if it performs I/O). A `storage_state` function may return `None` for an
unauthenticated context and fails closed with `UserError` on any non-`dict`
non-`None` value. `cdp_url`, `allowed_domains`, and `policy` functions all fail
closed with `UserError` if they return `None` or an invalid value (a blank
string for `cdp_url`; return `[]` from `allowed_domains` to deny all domains).

## Lifecycle

`PlaywrightBrowser` always uses one session per run (it has no `session_scope` parameter); see
[session scopes](browser-use.md#session-reuse) to compare with `CDPBrowser` and `BrowserUse`.

Each run gets a
[`PlaywrightBrowserSession`][pydantic_ai_harness.playwright.PlaywrightBrowserSession]
that starts or connects to Chromium on the first browser-tool call. A run with no browser use starts neither a
driver nor a browser. On success, error, or cancellation, a locally launched
browser is closed; a CDP connection is disconnected. The caller decides when to
retain, sleep, or delete the provider browser and save its profile.

Locally launched browsers and `cdp_context='new'` have an isolated context per
run. Runs using `'default'` against the same browser share its pages and state;
the caller must coordinate concurrent access.

Use `PlaywrightBrowserSession` directly for the same guards, tab tracking, and
dialog handling without an agent:

```python
from pydantic_ai_harness.playwright import PlaywrightBrowserSession

async with PlaywrightBrowserSession() as session:
    page = await session.ensure_page()  # Chromium starts here, not on entry
    await page.goto('https://example.com')
```

The session takes the same `cdp_url` and `cdp_context` options as the
capability, with the same checks. A `cdp_url` function passed to the session
takes no arguments, since the session has no run context.

`PlaywrightBrowserToolset` is exported on the same basis: pass it a session to
get the eighteen tools without the capability's hooks. The policy lives on the
session and only there, so the guard the session installs and the checks the
tools run cannot diverge: they are two layers of one decision, applied at
different moments.

## Embedded content (iframes)

Page-level selectors stop at the frame boundary, so an embedded schedule,
checkout step, or chat widget is not reachable through a CSS selector, and a page
that is mostly an embed can look almost empty. The capability closes that gap in
three places:

- Tools that return page text (`navigate`, `click`, `get_text` without a
  selector, and the rest) append the text of each child frame that has any,
  inside the same token budget.
- `wait_for` watches the page and every child frame at once; the first match
  wins.
- `snapshot` includes frame content, and its refs carry the frame they came
  from (`f1e4` rather than `e4`). Passing such a ref to `click`, `type_text`,
  `hover`, or `get_text` resolves inside that frame, the one handle that
  reaches embedded content.

Under `cdp_context='default'`, page text, `wait_for` child-frame waits, and
browser event logs skip non-web frames, and frame-switching selectors
(`internal:control`, produced by Playwright frame locators) are refused. Use a
bare `snapshot` ref to reach a frame there (see
[Reusing the default context](#reusing-the-default-context)).

The sweep over child frames is bounded, so one unresponsive embed cannot consume
the action's deadline; whatever the other frames returned is kept.

## Debugging a run

Three things make a browser agent hard to follow: the page is invisible, a
missing element looks the same as a slow one, and the interesting failures happen
between tool calls.

- Set `headless=False` to watch the run in a real window.
- Every browser operation opens an OpenTelemetry span named `browser <action>`
  (`browser click`, `browser navigate`), carrying `pydantic_ai.playwright.action`,
  `pydantic_ai.playwright.timeout_ms`, `pydantic_ai.playwright.outcome`, and, with content, the resulting
  `url.full`. What the page did during that operation is attached as span events:
  console output, uncaught script errors, responses, requests the egress policy
  refused, dialogs the page opened, and tabs it opened. Each event carries
  `pydantic_ai.playwright.event.kind`, `pydantic_ai.playwright.event.level`, and, for a request,
  `http.request.method` and `http.response.status_code` when it has them: a failed
  or refused request has no status. The page's URLs (`url.full`, on the span and its
  events) and an event's text (`pydantic_ai.playwright.event.message`) are recorded only when the
  run includes content in traces. The spans go to the run's own tracer, so an agent
  instrumented for [Logfire](../logfire.md) reports them with everything else. A
  browser tool called outside an agent run's tool call, such as on a session driven
  directly, reports to `PlaywrightBrowserSession.tracer` and records everything.
- The agent can read the same log through `console_messages` and
  `network_requests`, which is often how it recovers from a page that renders
  from an API rather than from HTML. Only what identifies a request is recorded,
  never a response body. A busy page produces more entries than fit the token
  budget, and it is the oldest that are dropped, so the failure that prompted the
  call survives; `network_requests(errors_only=True)` narrows it further.
  Recorded URLs keep their host, path and
  parameter names but lose `user:password@` credentials and the values of
  credential-bearing parameters (`token`, `code`, `signature`, and the rest),
  since those reach both the model and the telemetry backend.
- A wait that seems to hang is usually an action timeout. `action_timeout_ms`
  defaults to 5s so the failure arrives quickly; lower it further while
  debugging, and read the timeout value in the error string to tell a slow page
  from a wrong selector.

Logfire's default scrubbing redacts values matching patterns such as `session`,
`auth`, `cookie` and `credit card`, which match page content more often than you
would expect: a conference site whose every heading says "session" comes back
as `[Scrubbed due to 'session']`, and a pricing page as
`[Scrubbed due to 'credit card']`. Keep tool results readable by scrubbing them
selectively:

```python
import re

import logfire

# The words Logfire redacts on that are ordinary vocabulary on a public page.
page_words = {'session', 'cookie', 'credit card', 'auth'}


def keep_browser_results(match: logfire.ScrubMatch) -> str | None:
    # 'tool_response' is the same attribute under instrumentation version 2
    if match.path[:2] not in {('attributes', 'gen_ai.tool.call.result'), ('attributes', 'tool_response')}:
        return None
    matched = re.sub(r'[._\- ]+', ' ', match.pattern_match.group(0)).strip().lower()
    return match.value if matched in page_words else None


logfire.configure(scrubbing=logfire.ScrubbingOptions(callback=keep_browser_results))
```

Returning `match.value` keeps the original text; returning `None` leaves the
redaction in place. The callback is given the attribute, not the tool that
produced it, so it cannot be limited to the browser's results; narrowing on the
word that triggered the redaction is what keeps `password`, `api_key` and `jwt`
redacted whichever tool returned them.

## Limitations

- Uploads and downloads are not exposed: a new context refuses downloads (with
  `cdp_context='default'` the browser's own setting applies), and there is no tool
  to put a file into a page. Both need an artifact contract between the
  page and the host filesystem, tracked in
  [#590](https://github.com/pydantic/pydantic-ai-harness/issues/590).
- CSS selectors cannot reach content inside iframes; reading and acting there
  goes through `snapshot` refs (see
  [Embedded content](#embedded-content-iframes)).
- Durable execution is rejected at construction, whether through a durability
  capability (e.g. `TemporalDurability`) or a deprecated wrapper agent (e.g.
  `TemporalAgent`): a live Chromium page cannot survive activity replay or
  worker restart.
- The model targets elements by `aria-ref=` handle (from `snapshot`), CSS
  selector, or pixel coordinates.

## Egress and SSRF

Under [`Egress`](../egress.md), `PlaywrightBrowser` raises `UserError`, whether it is attached, deferred, or its toolset is passed to the agent directly: the browser's connections don't go through the run's proxy.

By default the browser refuses non-globally-routable addresses, even without an
allowlist: `169.254.169.254` (cloud metadata), `127.0.0.1`, `::1`, `localhost`
and `*.localhost`, and the RFC 1918 private ranges. A hostname is resolved
first, so pointing a name at one of those addresses does not get past it. Set
`block_private_addresses=False` when the agent should reach a local app or an
internal dashboard.

With `allowed_domains=None` (the default) the agent can reach any public URL.
When the agent may act on untrusted input, set `allowed_domains` to an explicit
allowlist. Each entry matches its exact host and any subdomain (`example.com`
reaches `api.example.com`), compared in the ASCII form Chromium itself uses, so
an internationalized host and its `xn--` spelling get the same verdict. An entry
written as a wildcard (`*.example.com`) raises at construction: it would match no
host at all, while reading like a configured allowlist.

How far the allowlist reaches depends on what the request is for:

| Request | Bounded by `allowed_domains` |
|---|---|
| Top-level navigation | yes |
| `fetch`, XHR, EventSource, WebSocket, `sendBeacon` | yes |
| Images, stylesheets, scripts, fonts, media | no |
| Sub-frame documents | no |

Data requests are included because a script on a permitted page can otherwise
read from, or post to, anywhere; passive subresources and sub-frame documents
are not, because a page whose assets are aborted renders as a broken page and a
permitted site's identity-provider and payment steps live in frames. The
private-address block ignores that split entirely: it applies to every frame and
every resource type. WebSocket connections, which a network route never sees,
get their own guard, applying the same policy the table above describes.

Some page APIs open connections or send requests that neither guard sees: WebRTC
(`RTCPeerConnection`), WebTransport, `WebSocketStream`, and FedCM. Under an
enforced policy (which `block_private_addresses=True` makes the default), the
session disables these APIs in every page it uses. Under an enforced policy, pages
lose `SharedWorker` and speculation rules, both `<script type="speculationrules">`
elements and the `Speculation-Rules` response header. Dedicated workers also lose
`WebSocket`, `WebSocketStream` and `WebTransport`, except in the cases listed under
**Workers** below, so a WebSocket that a worker opens can fail even to a permitted
host. Open it from the page instead, where the policy's guard checks it. A session
with nothing to enforce keeps them all.

These paths stay outside the policy:

- **Workers.** The removal can miss a dedicated or nested worker in these cases:
  the worker's own script runs before the removal; the worker is nested more than
  ten levels deep, counting any cross-site frames above it; a setup message to the
  worker fails; or, with `cdp_context='default'`, the worker started before the
  session attached. Such a worker can open a WebSocket or a WebTransport
  connection to a refused host, and in a browser reached over `cdp_url`, a
  `WebSocketStream` too. To block that, enforce egress at the network level.
- **Tabs a page opens.** Setup in such a tab can finish after its first scripts
  run.
- **Sandboxed iframes Chromium isolates.** The full Chromium binary runs a
  sandboxed iframe in a process of its own and gives it `WebTransport` back. This
  affects `headless=False` and `cdp_url` browsers, not the default headless
  launch.
- **Documents loaded before attachment** under `cdp_context='default'` keep these
  APIs until they navigate. A tab already open when the session attaches is checked
  only for each request's first URL until it loads a new document, so the browser
  follows a redirect from it to a refused host.
- **Speculation rules in declarative closed shadow DOM.** A `<template
  shadowrootmode="closed">` element carrying `<script type="speculationrules">`
  is attached by Chromium's HTML parser outside `Element.prototype.attachShadow`
  with `shadowRoot === null`, so the page observer does not reach it. Read-back
  remains blocked by the tool URL re-checks.
- **`103 Early Hints` and `<link rel="preconnect">`.** HTTP/2 `103 Early Hints`
  `Link` preloads and preconnects, and `<link rel="preconnect">` hints, bypass
  DevTools `Fetch` interception.
- **Browser-generated reports and payment manifests.** `PaymentRequest`
  method-manifest requests bypass DevTools `Fetch` interception, and so do
  `Reporting API` and Network Error Logging (NEL) reports in a browser reached
  over `cdp_url`. A browser the session launches under an enforced policy sends
  no such reports, unless the session cannot read Playwright's own
  `--disable-features` list from its installed driver.
- **Links to desktop apps**, such as `mailto:`, in a browser reached over
  `cdp_url`. The default headless launch opens no desktop apps. With
  `headless=False` and an enforced policy, a launched browser opens only `http`,
  `https`, `about`, `blob` and `data` URLs and its own `chrome://` pages, so such a
  link, or one to a `file://` page, leads to an error page. An administrator's
  `URLBlocklist` and `URLAllowlist` policies each replace only the session's list of
  the same name, so set both on a machine that has either. With only `URLBlocklist`,
  entries such as `*` or `http://*` no longer block web pages, while an entry naming
  a host does, and links to desktop apps open unless that list blocks them. With only
  `URLAllowlist`, every other URL is refused.

Where these paths matter, enforce egress outside the browser with a firewall or a
filtering proxy that also covers UDP.

A host that is not already an address is resolved before the private-address block
classifies it, so a name pointing at an internal address (`169.254.169.254.nip.io`
and similar wildcard DNS services) is refused rather than followed. That lookup runs
for every kind, matching the literal check, so a spelling does not decide the
verdict; answers are cached, which makes it a lookup per distinct host rather than
per request, and a lookup that does not answer in time is refused.
`resolved_kinds` sets which kinds are looked up. A host that `allowed_domains` or
`blocked_domains` already refuses by name is refused with that reason and not
looked up.

The policies are independent and deny wins: an allowlisted private address is
still refused until you opt out of `block_private_addresses`.

With the private-address block on, a browser the session launches, where no proxy is
already set, connects through a local SOCKS5 proxy, so Chromium does not resolve
names itself. The proxy resolves each name, reusing the answer the route guard
looked up, and connects only to addresses that pass the block, so a record that
changes between the guard's lookup and the connection (DNS rebinding) cannot reach a
private address. The proxy applies the address block alone: Chromium shares one
connection between requests of different kinds to a host, so the domain lists stay
with the route guard, which sees each request. It checks every name it connects to,
whatever `resolved_kinds` holds, and a custom `refuse` that admits a private address
does not reach it; set `block_private_addresses=False` for that.

A launched browser gets no local proxy when a proxy is already set: the
`http_proxy`, `https_proxy` or `all_proxy` environment variable, in either case, or
on macOS and Windows the system proxy. A proxy set any other way, such as a PAC
script, a Linux desktop setting, `socks_proxy` alone, or a SOCKS-only macOS system
setting under Python 3.11, isn't detected: the browser still connects through the
local proxy, so a host it can reach only through that proxy fails. Chromium keeps
its own proxy settings, so only the route guard applies the block and DNS rebinding
stays open there. A browser reached over `cdp_url` is already running with its own
network settings and gets no local proxy either, so DNS rebinding stays open there
too.

Enforcement is at three layers: a network route guard aborts a refused request
before it leaves (covering clicks, `execute_js`, and history moves, not just
`navigate`), and `get_text`, `snapshot`, `screenshot`, `tabs` and the navigation
and interaction tools re-check the resulting URL and bounce to `about:blank` so
disallowed content never reaches the model. Service workers are blocked in a new
browser context so their traffic cannot slip past the route guard; [Reusing the
default context](#reusing-the-default-context) covers what an inherited context
leaves outside it.
The third layer is the browser itself, which asks the policy about the HTTP
requests Chromium is about to load for documents loaded after attachment, in every
launch mode, including redirects and requests from workers that the route guard
does not see, and it removes the `Speculation-Rules` header from document
responses.
With `cdp_url`, an enforced policy also pauses requests from other windows of the
attached browser while the session checks whose they are. Requests that aren't the
session's are continued, and a request whose check fails is failed.

### Rules the two fields cannot express

`EgressPolicy` is the whole policy, and `PlaywrightBrowser(policy=...)` takes one
instead of the `allowed_domains` / `block_private_addresses` shorthands. Its
fields cover a denylist (`blocked_domains`, which wins over everything and reaches
every request kind), apex-only matching (`include_subdomains=False`), and which
kinds the allowlist bounds (`allowlist_reach`).

```python
from typing import get_args

from pydantic_ai_harness.playwright import EgressPolicy, PlaywrightBrowser, RequestKind

# Nothing leaves for a host outside the list, whatever the request is for.
locked_down = EgressPolicy(
    allowed_domains=['example.com'],
    allowlist_reach=frozenset(get_args(RequestKind)),
)

browser = PlaywrightBrowser(policy=locked_down)
```

For a decision the fields do not describe, subclass and override `refuse`. It is
given the URL, the kind, the `resource_type`, the method, and whether the request
is the main frame's own document:

```python
from pydantic_ai_harness.playwright import EgressPolicy, EgressRequest


class FontsFromAnywhere(EgressPolicy):
    def refuse(self, request: EgressRequest) -> str | None:
        if request.resource_type == 'font':
            return None
        return super().refuse(request)
```

Returning `None` allows the request; returning a string refuses it and records
that string as the reason, which the model can read through `network_requests`.
An override that narrows what `refuse` allows should override `describe` too:
`describe` is what the model is told about its reach, and it reads only the
fields.

Under an enforced policy, `refuse` can be asked about one request more than once:
by the route guard with Playwright's `resource_type`, and by the browser-level
layer with the browser's own type. A `refuse` with side effects therefore runs
more than once. The browser-level layer does not distinguish `xhr` from `fetch`:
it asks about either as `xhr` and then, if allowed, as `fetch`, so a rule that
refuses one of the two there refuses both.

The built-in policy does not look up a host its domain lists refuse, but an
override of `refuse` may permit such a host, so a policy that overrides `refuse`
has every host looked up as before. If your override refuses some hosts by name,
also override `needs_resolution` to return `False` for them, so they are not
looked up.

A policy blocks what this page says it blocks, and nothing more. A page can
still signal outward through the request kinds the allowlist leaves alone (an
image or script URL carries whatever the page puts in it). In a browser reached
over `cdp_url`, or launched where a proxy is already set, a hostname is classified
on the answer this process gets, while Chromium resolves it again before
connecting, so a record that changes in between (DNS rebinding) still wins there.

For untrusted-input scenarios, also run the browser in a container or VM with
an egress firewall, or front it with a proxy, and pair it with the harness's
tool-approval hooks for consequential actions, to cover what the policy
doesn't.

## Further reading

- [Browser automation with Pydantic-AI + Playwright](https://techcommunity.microsoft.com/blog/azuredevcommunityblog/browser-automation-with-pydantic-ai--playwright/4547971) (Microsoft): this
  capability driving a manual QA pass over a live site, wired to Microsoft
  Foundry models, with the run's OpenTelemetry traces.
- [Browser Use](browser-use.md) and [CDP Browser](cdp-browser.md): the other
  browser capabilities. Each runs its own browser, so give an agent one of them.
- [Playwright for Python](https://playwright.dev/python/): the automation
  library underneath, and the reference for selector syntax.
- [Capabilities](../capabilities/overview.md)

## API reference

::: pydantic_ai_harness.playwright.PlaywrightBrowser

::: pydantic_ai_harness.playwright.PlaywrightBrowserSession
